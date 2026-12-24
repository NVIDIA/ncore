# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The encoder of label videos (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import hashlib
import os

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from upath import UPath

from ncore.impl.data.camera_codecs.decoders import CameraDecoders, ImageForm, video_decoder
from ncore.impl.data.camera_codecs.label_video_mapping import (
    AnyArray,
    CompressedMask,
    Planes,
    ValueMapping,
    fill_invalid,
    pack_planes,
    raw_frames,
    to_numpy,
    unpack_planes,
)
from ncore.impl.data.camera_codecs.support import UndecodableError
from ncore.impl.data.camera_codecs.video import EncodedVideo, EncodedVideoClip, VideoPacket, _TimestampsKind
from ncore.impl.data.types import LabelSchema, VideoLabelEncoding


if TYPE_CHECKING:
    import numpy.typing as npt


class LabelVideoEncoder:
    """Encodes camera labels as video as their :class:`~ncore.data.LabelSchema` states (its
    :class:`~ncore.data.VideoLabelEncoding`, dtype and channels), with an encoder of the caller's (NCore contains none): maps the values to codes, fills invalid pixels, packs the planes, runs the
    encoder on the raw frames and returns the :class:`EncodedVideo` with the exact valid pixels of the labels, to store
    with ``CameraLabelsComponent.VideoWriter.store_labels`` (see :ref:`camera_labels_video`).

    .. code-block:: python

       video = LabelVideoEncoder(schema).encode(depths, timestamps_us, x265, valid_masks=[d > 0 for d in depths])
       writer.store_labels(video)

    :meth:`encode` is the normal path; :meth:`attach` makes label videos of other pipelines (e.g., pre-encoded, or cut
    to a sequence) storable.

    The encoder gets the raw frames (:class:`EncoderInput`, streamed: one frame in memory at a time, as produced) and
    returns the encoded video: the path of a container file (e.g., MP4 / MKV written by ffmpeg, demuxed with
    :meth:`EncodedVideo.create`: requires the ``nvdec`` or ``pyav`` extra, no GPU; the file is read again when stored and
    must stay unchanged until then: write each video to a path of its own), or an :class:`EncodedVideo` (e.g., of an
    encoder library's packets, :meth:`EncodedVideo.of_packets`). The video must be of the schema's chroma format (``MONO``:
    monochrome, ``YUV420``: 4:2:0, ``YUV444``: 4:4:4 video) and bit depth, of the labels' size, one packet per label
    (any codec, closed or open GOPs, B-frames: the packets are the labels in display order).

    Args:
        schema: The schema of the labels (of the ``VIDEO_ENCODED`` encoding, with its ``video``), as of the descriptor
            of the ``CameraLabelsComponent.VideoWriter`` storing them
    """

    @dataclass(frozen=True)
    class EncoderInput:
        """The raw frames of a label video, the input of an :attr:`~LabelVideoEncoder.Encoder`"""

        #: One raw frame per label, in label order (streamed), in the pixel format :attr:`pixel_format`
        frames: Iterator[bytes]
        width: int
        height: int
        #: The pixel format of the frames, as ffmpeg's ``-pix_fmt`` names it (e.g. ``"yuv420p12le"``)
        pixel_format: str
        #: The bit depth of the samples (8, 10 or 12)
        bit_depth: int
        #: Whether to encode losslessly (the labels' schema states lossless storage)
        lossless: bool

    #: An encoder of label videos: returns the path of a container file of the video, or the :class:`EncodedVideo`
    Encoder = Callable[[EncoderInput], Union[str, "os.PathLike[str]", UPath, EncodedVideo]]

    def __init__(self, schema: LabelSchema) -> None:
        if not isinstance(schema, LabelSchema):
            raise TypeError(f"LabelVideoEncoder takes the LabelSchema of the labels, got {type(schema).__name__}")
        video = schema.video
        # (schemas have a video exactly if VIDEO_ENCODED)
        if video is None:
            raise ValueError(
                f"LabelVideoEncoder encodes labels of VIDEO_ENCODED schemas (with their video), got {schema.encoding.name}"
            )
        if not video.is_known:
            raise ValueError("The schema's video is of a mapping / chroma format unknown to this version of NCore")
        self._schema: LabelSchema = schema
        self._video: VideoLabelEncoding = video
        self._mapping = ValueMapping.of(video.mapping)
        self._planes = Planes.of(video.chroma_format)

    def __repr__(self) -> str:
        return f"LabelVideoEncoder({self._schema!r})"

    def encode(
        self,
        values: Iterable[AnyArray],
        timestamps_us: Sequence[int],
        encoder: LabelVideoEncoder.Encoder,
        *,
        valid_masks: Optional[Iterable[Optional[AnyArray]]] = None,
        clip: bool = False,
        verify: bool = True,
        decoders: Optional[CameraDecoders] = None,
    ) -> EncodedVideo:
        """Encodes labels as video with ``encoder``: the returned video carries the labels' timestamps (the labels within
        the sequence time range of the writer storing it are stored, the others decode-only), their exact valid pixels
        and the label schema, ready for ``CameraLabelsComponent.VideoWriter.store_labels``.

        Args:
            values: The values of the labels in the order of their timestamps: [H, W] (single-channel labels) or
                [H, W, C] arrays (C: the schema's channels) of the schema's kind of dtype (float / integer; numpy arrays,
                or torch tensors on any device: copied to the CPU once per label, encoding runs on numpy)
            timestamps_us: The timestamp of each label, strictly ascending (labels have one timestamp: the end-of-frame
                timestamp of the camera frame they belong to)
            encoder: Encodes the raw frames (see :attr:`Encoder`)
            valid_masks: The valid pixels [H, W] bool of the labels (None, or None per label: the finite values). The
                returned video carries them exactly (``valid_masks``; invalid pixels need ``has_mask`` of the schema);
                the codes of invalid pixels are filled smoothly before encoding.
            clip: Store valid values outside of the mapping's range [lo, hi] (also ids of identity mappings) as the
                nearest end of the range (False: raise ValueError naming the label and the count, e.g., of a range of
                another unit than the values)
            verify: Lossless labels (``lossless`` of the schema): decode the encoded video once (with ``decoders``, by
                default the built-in decoder) and compare its codes with the codes of ``values`` at valid pixels
                (ignored for lossy labels). The packets are read for it and again when stored: encoders then return a
                container file or an :class:`EncodedVideo` of a re-iterable packet source (a sequence, or a callable
                returning the packets), not a one-shot iterator (ValueError).
            decoders: The decoders verifying lossless labels

        Raises ValueError for values not matching the schema (kind of dtype, channels, size; checked before the encoder
        runs for the first label, as each label is produced for the others), valid values outside of the mapping's range
        (unless ``clip``), invalid pixels of schemas without ``has_mask``,
        encoded videos not matching the schema or the labels (format, size, number of packets), and lossless labels
        whose video doesn't decode to their codes.
        """
        timestamps = [int(timestamp_us) for timestamp_us in timestamps_us]
        if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
            raise ValueError("The timestamps of the labels must be strictly ascending")
        labels = zip(iter(values), iter(valid_masks) if valid_masks is not None else _nones())
        # The first label is checked and mapped before the encoder runs (it also gives the size of the frames), the
        # others as the encoder consumes their frames
        first = next(labels, None)
        if first is None:
            raise ValueError("No labels to encode")
        height, width, channels = self._check_values(first[0], None)
        if self._planes is Planes.YUV420 and (height % 2 or width % 2):
            raise ValueError(f"Labels stored as 4:2:0 video need an even size, got {width}x{height}")
        to_verify = self._video.lossless and verify
        first_frame, first_mask, first_digest = self._raw_frame(first[0], first[1], 0, to_verify, clip)
        # (per label: its compressed mask, a few KB, and the digest of its codes: no frame-sized data is kept)
        masks: List[Optional[CompressedMask]] = [first_mask]
        digests: List[Optional[bytes]] = [first_digest]

        def frames() -> Iterator[bytes]:
            yield first_frame
            for index, (label_values, valid) in enumerate(labels, start=1):
                self._check_values(label_values, (height, width))
                frame, mask, digest = self._raw_frame(label_values, valid, index, to_verify, clip)
                masks.append(mask)
                digests.append(digest)
                yield frame

        source = frames()
        output = encoder(
            LabelVideoEncoder.EncoderInput(
                source,
                width,
                height,
                self._planes.ffmpeg_pixel_format(self._mapping.bits),
                self._mapping.bits,
                self._video.lossless,
            )
        )
        if next(source, None) is not None:
            raise ValueError(f"The encoder returned after consuming the frames of {len(masks) - 1} labels, not all")
        if isinstance(output, (str, os.PathLike, UPath)):
            output = EncodedVideo.create(output)
        if not isinstance(output, EncodedVideo):
            raise TypeError(f"Encoders return the path of a container file or an EncodedVideo, got {type(output)}")
        self._check_video(output, width, height)
        if len(timestamps) != len(masks):
            raise ValueError(f"Got the values of {len(masks)} labels, but {len(timestamps)} timestamps")
        try:
            video = output.with_label_timestamps(timestamps)
        except ValueError as error:
            raise ValueError(f"The encoded video doesn't have one packet per label: {error}") from error
        if to_verify:
            video = self._verify(video, digests, masks, channels, decoders)
        return self._labelled(video, masks)

    def attach(
        self,
        video: EncodedVideo,
        *,
        valid_masks: Optional[Iterable[Optional[AnyArray]]] = None,
        values: Optional[Iterable[AnyArray]] = None,
        clip: bool = False,
        verify: bool = True,
        decoders: Optional[CameraDecoders] = None,
    ) -> EncodedVideo:
        """Returns a label video of another pipeline (e.g., pre-encoded with an encoder of its own, or cut to a sequence)
        with the label schema and valid pixels attached, ready for ``CameraLabelsComponent.VideoWriter.store_labels``
        (:meth:`encode` is the normal path, it attaches them itself).

        .. code-block:: python

            # timestamps_us: one per frame of the video (labels within the writer's sequence time range are stored)
            video = EncodedVideo.create("ids.mkv").with_label_timestamps(timestamps_us)
            video = LabelVideoEncoder(schema).attach(video, values=ids)  # lossless: verified against ids

        Args:
            video: The label video, with label timestamps (:meth:`EncodedVideo.with_label_timestamps`): its frames in
                display order are the labels (decode-only ones aren't stored)
            valid_masks: The valid pixels [H, W] bool of all frames of the video in display order (None, or None per
                frame: all valid; invalid pixels need ``has_mask`` of the schema)
            values: The values of all frames of the video in display order (as of :meth:`encode`). Required for
                lossless schemas with ``verify`` (the default): the video is decoded once (with ``decoders``, by
                default the built-in decoder) and its codes compared with the codes of ``values`` at valid pixels.
                Ignored otherwise.
            clip: Values outside of the mapping's range of ``values`` (verified): as of :meth:`encode`
            verify: Verify lossless labels (ignored for lossy labels). The packets are read for it and again when stored:
                lossless videos to verify need a re-iterable packet source (:meth:`EncodedVideo.create`, or
                :meth:`EncodedVideo.of_packets` of a sequence or a callable returning the packets); videos of one-shot
                iterators raise ValueError (pass ``verify=False`` to store them unverified). Nothing is read before
                storing otherwise.
            decoders: The decoders verifying lossless labels

        Raises ValueError for videos not matching the schema (format), masks of another count or size, invalid pixels
        of schemas without ``has_mask``, and lossless videos (with ``verify``) without ``values``, of one-shot packet
        sources, or not decoding to their codes.
        """
        encoding = video.encoding
        self._check_video(video, encoding.width, encoding.height)
        if video._timestamps_kind is not _TimestampsKind.LABELS:
            raise ValueError(
                "The video has no label timestamps: attach them first, "
                "LabelVideoEncoder(schema).attach(EncodedVideo.with_label_timestamps(timestamps_us), ...)"
            )
        count = len(cast(Sequence[object], video._frame_timestamps_us))
        shape = (encoding.height, encoding.width)
        # (masks compressed one by one as read: the video carries a few KB per frame with invalid pixels)
        masks: List[Optional[CompressedMask]] = [None] * count
        if valid_masks is not None:
            read = 0
            for index, mask in enumerate(valid_masks):
                read += 1
                if index >= count or mask is None:
                    continue
                array = to_numpy(mask)
                if array.dtype != np.bool_ or array.shape != shape:
                    raise ValueError(
                        f"Mask {index} must be a bool array of the video's size {shape}, got {array.dtype} {array.shape}"
                    )
                masks[index] = CompressedMask.of(array)
                if masks[index] is not None and not self._video.has_mask:
                    raise ValueError(f"Frame {index} has invalid pixels, but its schema states none (has_mask=False)")
            if read != count:
                raise ValueError(f"Expected the masks of all {count} frames of the video, got {read}")
        if self._video.lossless and verify:
            if values is None:
                raise ValueError("Lossless label videos are verified (verify=True): pass their values")
            channels = 1
            digests: List[Optional[bytes]] = []
            for index, label_values in enumerate(values):
                if index >= count:
                    raise ValueError(f"Expected the values of all {count} frames of the video, got more")
                _, _, channels = self._check_values(label_values, shape)
                mask = masks[index]
                encoded = self._mapping.encode(label_values, None if mask is None else mask.unpacked())
                self._check_clipped(encoded.clipped, index, clip)
                digests.append(_codes_digest(encoded.codes, encoded.valid))
            if len(digests) != count:
                raise ValueError(f"Expected the values of all {count} frames of the video, got {len(digests)}")
            video = self._verify(video, digests, masks, channels, decoders)
        return self._labelled(video, masks)

    def _labelled(self, video: EncodedVideo, masks: List[Optional[CompressedMask]]) -> EncodedVideo:
        """The video with the label schema and masks (None without invalid pixels) attached"""
        stored_masks = None if all(mask is None for mask in masks) else masks
        return video._replace(label_schema=self._schema, valid_masks=stored_masks)

    def _check_clipped(self, clipped: int, index: int, clip: bool) -> None:
        """Raises ValueError for valid values outside of the mapping's range (unless ``clip``)"""
        if clipped and not clip:
            mapping = self._video.mapping
            raise ValueError(
                f"Label {index}: {clipped} valid values outside of the mapping's range [{mapping.lo}, {mapping.hi}] "
                "(pass clip=True to store them as the nearest end of the range, or mark them invalid)"
            )

    def _check_values(self, values: AnyArray, size: Optional[Tuple[int, int]]) -> Tuple[int, int, int]:
        """Raises ValueError for label values not of the schema's channels / dtype (or of another size); returns their
        size (H, W) and channels"""
        shape = tuple(int(extent) for extent in values.shape)
        suffix = tuple(self._schema.shape_suffix)
        if len(shape) != 2 + len(suffix) or shape[2:] != suffix:
            raise ValueError(
                f"Labels of the schema are [H, W{''.join(f', {c}' for c in suffix)}] arrays (shape_suffix {suffix}), got "
                f"shape {shape}"
            )
        dtype_name = str(values.dtype).replace("torch.", "")
        integer = dtype_name.startswith(("int", "uint"))
        floating = dtype_name.startswith(("float", "bfloat"))
        schema_kind = np.dtype(self._schema.dtype).kind
        if (schema_kind in "iu" and not integer) or (schema_kind == "f" and not floating):
            kind = "integer" if schema_kind in "iu" else "float"
            raise ValueError(f"Labels of the schema ({self._schema.dtype}) are {kind} arrays, got {dtype_name}")
        if size is not None and shape[:2] != size:
            raise ValueError(f"All labels have the same size, got {shape[:2]} after {size}")
        return shape[0], shape[1], 1 if len(shape) == 2 else shape[2]

    def _raw_frame(
        self, values: AnyArray, valid: Optional[AnyArray], index: int, digest: bool, clip: bool
    ) -> Tuple[bytes, Optional[CompressedMask], Optional[bytes]]:
        """The raw frame of a label, its compressed mask (None: all valid), and the digest of its codes at valid pixels
        (if ``digest``: of lossless labels to verify)"""
        encoded = self._mapping.encode(values, valid)
        self._check_clipped(encoded.clipped, index, clip)
        mask = encoded.valid if encoded.valid.ndim == 2 else encoded.valid.all(-1)  # (no mask: all channels finite)
        compressed = CompressedMask.of(mask)
        if compressed is not None and not self._video.has_mask:
            raise ValueError(f"Label {index} has invalid pixels, but its schema states none (has_mask=False)")
        filled = fill_invalid(encoded.codes, encoded.valid)
        planes = pack_planes(filled, self._planes, self._mapping.bits)
        frame = raw_frames(planes[None], self._planes, self._mapping.bits)
        return frame, compressed, _codes_digest(encoded.codes, mask) if digest else None

    def _check_video(self, video: EncodedVideo, width: int, height: int) -> None:
        """Raises ValueError for encoded videos not of the schema's format or the labels' size"""
        encoding, chroma_format = video.encoding, self._planes.chroma_format
        if (encoding.chroma_format, encoding.bit_depth) != (chroma_format, self._mapping.bits):
            raise ValueError(
                f"Labels of {self._planes.value} planes and {self._mapping.bits}-bit codes are {chroma_format.value} "
                f"{self._mapping.bits}-bit video, the encoder returned {encoding}"
            )
        if (encoding.width, encoding.height) != (width, height):
            raise ValueError(f"The labels are {width}x{height}, the encoder returned {encoding}")

    def _verify(
        self,
        video: EncodedVideo,
        digests: List[Optional[bytes]],
        masks: List[Optional[CompressedMask]],
        channels: int,
        decoders: Optional[CameraDecoders],
    ) -> EncodedVideo:
        """Raises ValueError unless the video decodes to the codes of the labels (their digests) at valid pixels;
        decodes clip by clip (runs of GOPs decodable on their own). The video's packets are read for the verification
        and again when stored: videos of one-shot packet iterators raise ValueError (nothing is buffered)."""
        if not video._reiterable:
            raise ValueError(
                "Verifying lossless labels reads the video's packets, and storing them reads them again: the video's "
                "packets are a one-shot iterator. Use a re-iterable source (EncodedVideo.create of a file, or "
                "EncodedVideo.of_packets of a sequence or a callable returning the packets), or verify=False."
            )
        try:
            decoder = video_decoder(video.encoding, decoders, ImageForm.NATIVE)
        except UndecodableError as error:
            raise UndecodableError(
                f"Verifying lossless labels decodes their video: {error} (pass a decoder of it, e.g. "
                "decoders={'video': PyAVDecoder()}, to encode / attach, or verify=False)"
            ) from error
        for clip in _clips(video, len(digests)):
            decoded = decoder.decode_clip(clip, form=ImageForm.NATIVE)
            for label, array in zip(clip.wanted_frame_indices, decoded):
                codes = unpack_planes(to_numpy(array), self._planes, channels)
                mask = masks[label]
                valid = np.ones(codes.shape[:2], bool) if mask is None else mask.unpacked()
                if _codes_digest(codes, valid) != digests[label]:
                    raise ValueError(
                        f"The lossless label video doesn't decode to the labels' codes: label {label} differs (the "
                        "encoder encoded lossy?)"
                    )
        return video


def _codes_digest(codes: npt.NDArray[np.generic], valid: npt.NDArray[np.generic]) -> bytes:
    """The digest of codes [H, W] / [H, W, C] at valid pixels (invalid ones as 0)"""
    mask = valid if valid.shape == codes.shape else valid[..., None]
    return hashlib.sha256(np.ascontiguousarray(np.where(mask, codes, 0).astype(np.int64)).tobytes()).digest()


def _clips(video: EncodedVideo, frame_count: int) -> Iterator[EncodedVideoClip]:
    """The clips decoding all frames of a video (frame index: the display rank), split before keyframes starting closed
    GOPs (open GOPs stay with the GOP before)"""
    packets = list(video._frames(range(frame_count)))
    suffix_min = [0] * len(packets)
    lowest = len(packets)
    for position in range(len(packets) - 1, -1, -1):
        lowest = min(lowest, packets[position][1])
        suffix_min[position] = lowest
    clips: List[List[Tuple[VideoPacket, int]]] = [[]]
    prefix_max = -1
    for position, (packet, label) in enumerate(packets):
        # (a keyframe displayed before all later packets: no leading frames of an open GOP reference the GOP before)
        if packet.is_keyframe and clips[-1] and prefix_max < label == suffix_min[position]:
            clips.append([])
        clips[-1].append((packet, label))
        prefix_max = max(prefix_max, label)
    for clip in clips:
        yield EncodedVideoClip(
            video.encoding,
            video.codec_config,
            tuple(EncodedVideoClip.Packet(label, packet.display_rank, packet.data) for packet, label in clip),
            tuple(sorted(label for _, label in clip)),
        )


def _nones() -> Iterator[None]:
    while True:
        yield None
