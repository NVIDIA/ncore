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

"""Video encodings, packets, encoded videos and encoded video clips of video cameras (documented in
:mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import collections.abc
import dataclasses
import enum
import itertools
import logging
import os

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs import bitstream, video_formats
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.json_types import JsonDocument
from ncore.impl.data.types import DLPackArray, LabelSchema


_logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    import numpy.typing as npt

    from ncore.impl.data.camera_codecs.label_video_mapping import CompressedMask


@dataclass(frozen=True)
class VideoEncoding:
    """The encoding of the video of a video camera"""

    #: Video codecs (stored by name)
    Codec = video_formats.Codec
    #: Chroma subsampling of video frames (stored by name; video cameras store 4:2:0 video)
    ChromaFormat = video_formats.ChromaFormat

    @dataclass(frozen=True)
    class Color:
        """The colour description of a video as stated by its stream (see :meth:`parse`)"""

        #: The YUV to RGB matrix (stored by name)
        Matrix = video_formats.Matrix
        #: The value range of the YUV samples (stored by name)
        Range = video_formats.Range

        matrix: VideoEncoding.Color.Matrix = Matrix.UNSPECIFIED
        sample_range: VideoEncoding.Color.Range = Range.UNSPECIFIED

    codec: VideoEncoding.Codec
    width: int
    height: int
    chroma_format: VideoEncoding.ChromaFormat = ChromaFormat.YUV420
    bit_depth: int = 8
    color: VideoEncoding.Color = field(default_factory=lambda: VideoEncoding.Color())

    def __str__(self) -> str:
        return f"{self.codec.value} {self.width}x{self.height} {self.chroma_format.value} {self.bit_depth}-bit"

    @staticmethod
    def _split_codec_config(codec: VideoEncoding.Codec, first_packet: bytes) -> Tuple[bytes, bytes]:
        """Splits the first packet of a video, as demuxed from containers (e.g., MP4) or output by encoders, into (codec
        configuration, packet) (see :meth:`EncodedVideo.of_packets`).

        H.264 / HEVC (Annex B): the parameter sets, wherever they are in the packet (encoders commonly place access
        unit delimiters or SEI units first, which stay in the packet, in order). AV1: the sequence header OBU (the
        packet stays complete). Raises ValueError for packets without parameter sets / sequence header, and AV1 OBUs
        without size fields.
        """
        if codec is VideoEncoding.Codec.AV1:
            for obu in bitstream.av1_obus(first_packet):
                if not obu.has_size_field:
                    raise ValueError("AV1 OBUs without size fields are not supported")
                if obu.type == bitstream.OBU_SEQUENCE_HEADER:
                    return obu.data, first_packet
            raise ValueError("The first packet of the av1 stream has no sequence header")
        h264 = codec is VideoEncoding.Codec.H264
        parameter_set_types = (
            {bitstream.H264_SPS, bitstream.H264_PPS}
            if h264
            else {bitstream.HEVC_VPS, bitstream.HEVC_SPS, bitstream.HEVC_PPS}
        )
        config, packet = [], []
        for unit in bitstream.nal_units(first_packet):
            is_parameter_set = bitstream.nal_unit_type(bitstream.nal_unit_payload(unit), h264) in parameter_set_types
            (config if is_parameter_set else packet).append(unit)
        if not config:
            raise ValueError(f"The first packet of the {codec.value} stream has no parameter sets")
        return b"".join(config), b"".join(packet)

    @staticmethod
    def parse(codec: VideoEncoding.Codec, codec_config: bytes) -> VideoEncoding:
        """Returns the encoding a codec configuration states (H.264 / HEVC: the SPS, AV1: the sequence header): the
        resolution (cropped), chroma format, bit depth and colour description. Raises ValueError for configurations
        without SPS / sequence header."""
        from ncore.impl.data.camera_codecs import codec_configs

        encoding = next(VideoEncoding._in_band_encodings(codec, codec_config), None)
        if encoding is None:
            raise ValueError(f"The {codec.value} codec configuration has no {codec_configs.FORMAT_UNITS[codec]}")
        return encoding

    @staticmethod
    def _in_band_encodings(codec: VideoEncoding.Codec, data: bytes) -> Iterator[VideoEncoding]:
        """Returns the encodings stated by the SPS NAL units (H.264 / HEVC, Annex B) / sequence header OBUs (AV1) of a
        codec configuration or packet (before its picture data), parsed lazily"""
        # The parsers' module imports this one
        from ncore.impl.data.camera_codecs import codec_configs

        return codec_configs.encodings(codec, data)

    #: The chroma formats of stored videos (4:2:2 isn't stored: no decoder output form takes it)
    _STORED_CHROMA_FORMATS = (ChromaFormat.MONO, ChromaFormat.YUV420, ChromaFormat.YUV444)

    def _check_supported(self) -> None:
        """Raises ValueError for encodings videos can't be stored in: monochrome, 4:2:0 or 4:4:4 video of 8, 10 or 12
        bits, of positive (4:2:0: even) resolution. Video cameras store 4:2:0 video only (see
        :meth:`_check_camera_supported`)."""
        if self.chroma_format not in VideoEncoding._STORED_CHROMA_FORMATS or self.bit_depth not in (8, 10, 12):
            raise ValueError(
                f"Unsupported {self.chroma_format.value} {self.bit_depth}-bit video, only mono, yuv420 or yuv444 video "
                "of 8, 10 or 12 bits"
            )
        # Even sizes of 4:2:0 video: its chroma covers 2x2 luma blocks, and the NV12 images of decoders (one chroma
        # sample pair per 2x2 block) need them. H.264 / HEVC 4:2:0 streams always have even sizes (cropping is in units
        # of 2), AV1 streams can state odd sizes (chroma rounded up): those aren't supported.
        even = self.chroma_format is VideoEncoding.ChromaFormat.YUV420
        if self.width <= 0 or self.height <= 0 or (even and (self.width % 2 or self.height % 2)):
            raise ValueError(f"Invalid resolution {self.width}x{self.height} of {self.chroma_format.value} video")

    def _check_camera_supported(self) -> None:
        """Raises ValueError for encodings video cameras can't store: as :meth:`_check_supported`, 4:2:0 only (their
        decoded reads convert it to RGB)"""
        self._check_supported()
        if self.chroma_format is not VideoEncoding.ChromaFormat.YUV420:
            raise ValueError(
                f"Unsupported {self.chroma_format.value} {self.bit_depth}-bit video of a video camera, only yuv420 video "
                "of 8, 10 or 12 bits"
            )

    def _to_attrs(self) -> JsonDocument:
        """Returns the encoding as stored (attributes of video cameras, see :ref:`data_formats`)"""
        return {
            "codec": self.codec.name,
            "width": self.width,
            "height": self.height,
            "chroma_format": self.chroma_format.name,
            "bit_depth": self.bit_depth,
            "color": {"matrix": self.color.matrix.name, "range": self.color.sample_range.name},
        }

    @staticmethod
    def _from_attrs(attrs: JsonDocument) -> VideoEncoding:
        """Returns the encoding of stored attributes (see :meth:`_to_attrs`)"""
        color = cast(JsonDocument, attrs["color"])
        return VideoEncoding(
            video_formats.resolve_name(VideoEncoding.Codec, cast(str, attrs["codec"])),
            cast(int, attrs["width"]),
            cast(int, attrs["height"]),
            video_formats.resolve_name(VideoEncoding.ChromaFormat, cast(str, attrs["chroma_format"])),
            cast(int, attrs["bit_depth"]),
            VideoEncoding.Color(
                video_formats.resolve_name(VideoEncoding.Color.Matrix, cast(str, color["matrix"])),
                video_formats.resolve_name(VideoEncoding.Color.Range, cast(str, color["range"])),
            ),
        )


@dataclass(frozen=True)
class VideoPacket:
    """A packet of a video: one compressed frame, in decode order"""

    #: The packet's data, in the container-free form of the codec (H.264 / HEVC: Annex B, AV1: OBUs)
    data: bytes = field(repr=False)
    #: True for packets starting a GOP (H.264 / HEVC: IDR / CRA, AV1: key frames)
    is_keyframe: bool
    #: The rank of the packet's frame in display order (unique within the video)
    display_rank: int


@dataclass(frozen=True)
class EncodedVideoClip:
    """An encoded video clip: a run of whole GOPs decodable on its own, and the frames to decode from it"""

    @dataclass(frozen=True)
    class Packet:
        """A packet of a clip (fields in the order of :class:`VideoPacket`: the data first, the display rank last)"""

        #: The packet's data, in the container-free form of the codec (H.264 / HEVC: Annex B, AV1: OBUs)
        data: bytes = field(repr=False)
        #: The camera frame index of the packet's frame (-1: decode-only)
        frame_index: int
        #: The rank of the packet's frame in display order: identifies decoded images (see :ref:`video_cameras`)
        display_rank: int

    encoding: VideoEncoding
    #: Parameter sets (H.264 / HEVC, Annex B) / sequence header (AV1) to feed before the first packet
    codec_config: bytes = field(repr=False)
    #: The packets in decode order
    packets: Tuple[EncodedVideoClip.Packet, ...] = field(repr=False)
    #: The frame indices of the frames to decode, ascending
    wanted_frame_indices: Tuple[int, ...]

    def __post_init__(self) -> None:
        wanted = self.wanted_frame_indices
        frames = {packet.frame_index for packet in self.packets if packet.frame_index >= 0}
        if list(wanted) != sorted(set(wanted)) or not frames.issuperset(wanted):
            raise ValueError(f"Wanted frames {wanted} are not ascending frames of the clip's packets")


class _TimestampsKind(enum.Enum):
    """The kind of the timestamps of an :class:`EncodedVideo`: of camera frames or of labels (see
    :meth:`EncodedVideo.with_frame_timestamps` / :meth:`EncodedVideo.with_label_timestamps`)"""

    #: Start / end timestamps of camera frames (stored by ``CameraSensorComponent.VideoWriter``)
    FRAMES = "with_frame_timestamps"
    #: One timestamp per label (stored by ``CameraLabelsComponent.VideoWriter``)
    LABELS = "with_label_timestamps"

    @property
    def noun(self) -> str:
        """The thing a timestamp is of (frame / label)"""
        return "frame" if self is _TimestampsKind.FRAMES else "label"


class _Packets:
    """The packets of a video of :meth:`EncodedVideo.of_packets`: the first one read up front (its codec configuration
    split off), the others as iterated. Sequences and callables are iterated anew per pass; other iterables (e.g.,
    generators) once."""

    def __init__(self, source: Any, codec_config: Optional[bytes]) -> None:
        self._factory: Optional[Callable[[], Iterator[VideoPacket]]]
        #: The number of packets, if known (sequences)
        self.count: Optional[int] = None
        if isinstance(source, collections.abc.Sequence):
            self._factory, self.count = (lambda: iter(source)), len(source)
        elif callable(source):
            self._factory = lambda: iter(source())
        else:
            self._factory = None
        iterator = self._factory() if self._factory is not None else iter(source)
        first = next(iterator, None)
        if first is None:
            raise ValueError("The video has no packets")
        if not first.is_keyframe:
            raise ValueError("The first packet of a video must be a keyframe")
        if codec_config is None:
            codec_config, data = _split_off_codec_config(first.data)
            first = dataclasses.replace(first, data=data)
        #: The codec configuration of the video
        self.codec_config: bytes = codec_config
        self._first = first
        self._pending: Optional[Iterator[VideoPacket]] = iterator

    def __call__(self) -> Iterator[VideoPacket]:
        iterator, self._pending = self._pending, None
        if iterator is None:
            if self._factory is None:
                raise ValueError(
                    "The packets of the video (a one-shot iterator) were read already: pass a sequence or a callable "
                    "returning the packets to read them more than once"
                )
            iterator = self._factory()
            next(iterator, None)  # (the first packet, read up front)
        return itertools.chain([self._first], iterator)


class EncodedVideo:
    """An encoded video stream: its encoding, codec configuration and packets (in decode order, with display ranks), as
    video cameras store it, without re-encoding.

    Created from a container file (:meth:`create`, e.g., an MP4 file) or the packets of an encoder or demuxer
    (:meth:`of_packets`); the timestamps of its frames (the packets in display order) and the frames to store are
    attached with :meth:`with_frame_timestamps`, and it is stored with ``CameraSensorComponent.VideoWriter.store_video``.
    :meth:`with_color` overrides the colour description the stream states (e.g., its sample range).

    .. code-block:: python

        # frames within the sequence time range are stored, the others decode-only
        video = EncodedVideo.create("camera_front.mp4").with_frame_timestamps(frame_timestamps_us)
        writer.store_video(video)

    The packets are read when iterated (:meth:`packets`, stores): container files and re-iterable packet sources per
    pass, one packet in memory at a time.
    """

    def __init__(
        self,
        encoding: VideoEncoding,
        codec_config: bytes,
        packets: Callable[[], Iterator[VideoPacket]],
        packet_count: Optional[int] = None,
        frame_timestamps_us: Optional[npt.NDArray[np.int64]] = None,
        keep: Optional[HalfClosedInterval] = None,
        timestamps_kind: Optional[_TimestampsKind] = None,
        label_schema: Optional[LabelSchema] = None,
        valid_masks: Optional[Sequence[Optional[CompressedMask]]] = None,
    ) -> None:
        """Internal: create encoded videos with :meth:`create` / :meth:`of_packets`"""
        #: The encoding of the video (of the format its codec configuration states)
        self.encoding = encoding
        #: Parameter sets (H.264 / HEVC, Annex B) / sequence header (AV1)
        self.codec_config = codec_config
        self._read_packets = packets
        #: The number of packets, if known before reading them (container files, sequences of packets)
        self._packet_count = packet_count
        #: The start / end timestamps [N, 2] int64 of the frames in display order, see :meth:`with_frame_timestamps`
        #: (None: not attached), and the frames to keep (None: the writer's sequence time range), resolved when stored
        #: (:meth:`_kept_timestamps`)
        self._frame_timestamps_us = frame_timestamps_us
        self._keep = keep
        #: The kind of the timestamps (None: not attached)
        self._timestamps_kind = timestamps_kind
        #: Label videos (``LabelVideoEncoder``): the schema of the labels, and the valid pixels of its frames in display
        #: order, compressed (a few KB per frame; None per frame / for all frames: all valid)
        self._label_schema = label_schema
        self._valid_masks = valid_masks

    def __repr__(self) -> str:
        count = "" if self._packet_count is None else f", {self._packet_count} packets"
        return f"EncodedVideo({self.encoding}{count})"

    @classmethod
    def create(cls, path: Union[str, os.PathLike, UPath]) -> EncodedVideo:
        """Returns the encoded video of a container file (e.g., MP4, MKV), demuxed with PyNvVideoCodec's demuxer (the
        ``nvdec`` extra, no GPU needed) or, without it, PyAV's (the ``pyav`` extra); both give the same packets byte for
        byte (raises :class:`~ncore.data.OptionalDependencyError`, an ImportError, without either). The container is
        read once for the encoding and the display order of the packets (the ranks of their presentation timestamps),
        and once per :meth:`packets` streaming the packets (one in memory at a time): the file must stay unchanged until
        the video is stored (e.g., encoders write each video to a path of its own).

        Args:
            path: The container file: a local file (str, ``pathlib`` or local ``UPath`` path)

        Raises ValueError for remote paths, streams of other codecs, without packets, or with packets without
        presentation timestamps (their display order is unknown); reading the packets raises ValueError if the file
        changed since (size, modification time, number of packets).
        """
        from ncore.impl.data.camera_codecs.demux import demux_file
        from ncore.impl.data.util import local_file_path

        return demux_file(local_file_path(path))

    @classmethod
    def of_packets(
        cls,
        packets: Union[Sequence[VideoPacket], Callable[[], Iterable[VideoPacket]], Iterable[VideoPacket]],
        *,
        codec_config: Optional[bytes] = None,
    ) -> EncodedVideo:
        """Returns the encoded video of the packets of an encoder or demuxer (e.g., of an encoder library). Only the
        first packet is read up front (the codec, encoding and codec configuration are the ones its configuration
        states); the others are read when iterated, i.e. while stored: they don't need to fit into memory.

        .. code-block:: python

            # packets of an encoder in decode order: data, keyframe flag, display rank: the frame's position in display
            # order (0 to N - 1). Presentation timestamps of any time base (e.g., 1/90000) rank by sorting:
            pts = [int(p.pts) for p in encoded]
            rank = {timestamp: index for index, timestamp in enumerate(sorted(pts))}
            video = EncodedVideo.of_packets([VideoPacket(bytes(p), p.is_keyframe, rank[int(p.pts)]) for p in encoded])

        Args:
            packets: The packets in decode order (H.264 / HEVC: Annex B, AV1: OBUs), each with the position of its frame
                in display order (``display_rank``: 0 to N - 1, each once; not a presentation timestamp). A sequence or a callable returning the packets
                is read once per pass (:meth:`packets`, stores); other iterables (e.g., generators) once only: the
                video is then stored once.
            codec_config: H.264 / HEVC parameter sets (Annex B), AV1 sequence header OBU (None: split off the first
                packet, which carries them as encoders and demuxers output it)

        Raises ValueError for streams of no H.264, HEVC or AV1 codec configuration, videos without packets, and first
        packets that aren't keyframes; stores raise for display ranks that aren't 0 to N - 1 once each.
        """
        source = _Packets(packets, codec_config)
        return cls(_stated_encoding(source.codec_config), source.codec_config, source, source.count)

    def packets(self) -> Iterator[VideoPacket]:
        """Returns the packets of the video in decode order, with their display ranks (read lazily, one packet in memory;
        videos of one-shot iterators: once only)"""
        return self._read_packets()

    def with_color(
        self,
        *,
        matrix: Optional[VideoEncoding.Color.Matrix] = None,
        sample_range: Optional[VideoEncoding.Color.Range] = None,
    ) -> EncodedVideo:
        """Returns the video with another colour description than the stream states (stored as the camera's), e.g., of
        streams of full range samples stating limited range:

        .. code-block:: python

            video = EncodedVideo.create("camera_front.mp4").with_color(sample_range=VideoEncoding.Color.Range.FULL)

        Args:
            matrix: The YUV matrix (None: unchanged)
            sample_range: The sample range (None: unchanged)
        """
        color = self.encoding.color
        color = dataclasses.replace(
            color,
            matrix=color.matrix if matrix is None else VideoEncoding.Color.Matrix(matrix),
            sample_range=color.sample_range if sample_range is None else VideoEncoding.Color.Range(sample_range),
        )
        return self._replace(encoding=dataclasses.replace(self.encoding, color=color))

    def with_frame_timestamps(
        self, frame_timestamps_us: npt.ArrayLike, *, keep: Optional[HalfClosedInterval] = None
    ) -> EncodedVideo:
        """Returns the video with the start / end timestamps of its frames (its packets in display order) and the frames
        to store.

        .. code-block:: python

            # all frames of the recording; frames not fully within the writer's sequence time range are decode-only
            video = video.with_frame_timestamps(frame_timestamps_us)

        Args:
            frame_timestamps_us: The start / end timestamps [N, 2] of all frames in display order, one row per packet.
                Integers of any dtype; the timestamps of frames not kept may be negative.
            keep: The frames to store: frames whose start and end lie in ``keep`` (a half-closed
                :class:`~ncore.geometry.HalfClosedInterval`) are kept, all others (also frames straddling its bounds) are
                decode-only packets, stored where needed to decode the kept frames. None (default): the sequence time
                range of the writer storing the video. Writers raise for kept frames outside of their sequence time
                range.

        Raises TypeError for ``keep`` of another type than ``HalfClosedInterval``, ValueError for timestamps of another
        shape or a non-integer dtype, and of another number of frames than packets (if known; else stores raise).
        Stores raise for kept frames of negative timestamps or ending before they start, and for videos of which they
        keep no frame.
        """
        timestamps = np.asarray(frame_timestamps_us)
        if timestamps.ndim != 2 or timestamps.shape[1] != 2:
            raise ValueError(f"frame_timestamps_us must have shape (N, 2), got shape {timestamps.shape}")
        return self._with_timestamps(timestamps, keep, _TimestampsKind.FRAMES)

    def with_label_timestamps(
        self, timestamps_us: npt.ArrayLike, *, keep: Optional[HalfClosedInterval] = None
    ) -> EncodedVideo:
        """Returns the label video with the timestamps of its labels (its frames, the packets in display order) and the
        labels to store (for label videos of other pipelines, see ``LabelVideoEncoder.attach``; ``encode`` attaches
        them itself).

        .. code-block:: python

            # labels within the writer's sequence time range are stored, the others decode-only
            video = EncodedVideo.create("depth.mkv").with_label_timestamps(timestamps_us)

        Args:
            timestamps_us: The timestamp [N] of each label in display order, one per packet: labels have one timestamp
                (the end-of-frame timestamp of the camera frame they belong to, for association only). Integers of any
                dtype; the timestamps of labels not kept may be negative.
            keep: The labels to store: labels whose timestamp lies in ``keep`` (a half-closed
                :class:`~ncore.geometry.HalfClosedInterval`) are kept, the others are decode-only packets. None
                (default): the sequence time range of the writer storing the labels.

        Raises TypeError / ValueError as :meth:`with_frame_timestamps` (for timestamps of another shape than [N]).
        """
        timestamps = np.asarray(timestamps_us)
        if timestamps.ndim != 1:
            raise ValueError(f"timestamps_us must have shape (N,), got shape {timestamps.shape}")
        return self._with_timestamps(np.stack([timestamps, timestamps], axis=1), keep, _TimestampsKind.LABELS)

    def _with_timestamps(
        self, timestamps: npt.NDArray[Any], keep: Optional[HalfClosedInterval], kind: _TimestampsKind
    ) -> EncodedVideo:
        """The video with start / end timestamps [N, 2] of a kind (see :meth:`with_frame_timestamps`)"""
        if not np.issubdtype(timestamps.dtype, np.integer):
            raise ValueError(f"The timestamps must be of an integer dtype, got {timestamps.dtype}")
        if keep is not None and not isinstance(keep, HalfClosedInterval):
            raise TypeError(f"keep must be a HalfClosedInterval (or None: the sequence time range), got {keep!r}")
        if self._packet_count is not None and len(timestamps) != self._packet_count:
            raise ValueError(f"The video has {self._packet_count} frames, got the timestamps of {len(timestamps)}")
        if timestamps.dtype == np.uint64 and len(timestamps) and int(timestamps.max()) > np.iinfo(np.int64).max:
            raise ValueError("The timestamps exceed the range of int64")
        return self._replace(frame_timestamps_us=timestamps.astype(np.int64), keep=keep, timestamps_kind=kind)

    def _kept_timestamps(
        self, kind: _TimestampsKind, sequence_range: HalfClosedInterval
    ) -> List[Optional[npt.NDArray[np.uint64]]]:
        """The timestamps [2] uint64 of the frames in display order to store (None per decode-only frame): of the
        frames whose start and end lie in ``keep`` (None: the sequence time range). ValueError without timestamps of
        the kind and for kept frames ending before they start. Videos keeping no frame are stored empty (e.g., of
        sequences shorter than a frame), with a warning naming the ranges (e.g., of timestamps in nanoseconds)."""
        timestamps = self._frame_timestamps_us
        if timestamps is None:
            raise ValueError(f"The video has no {kind.noun} timestamps: attach them with {kind.value}()")
        if self._timestamps_kind is not kind:
            other = self._timestamps_kind.noun if self._timestamps_kind is not None else "other"
            raise ValueError(
                f"The video has {other} timestamps, but {kind.noun} timestamps are stored: attach them with "
                f"{kind.value}()"
            )
        keep = sequence_range if self._keep is None else self._keep
        rows: List[Optional[npt.NDArray[np.uint64]]] = []
        for index, (start, end) in enumerate(timestamps.tolist()):
            if not (start in keep and end in keep):
                rows.append(None)
                continue
            if start < 0 or end < start:
                if kind is _TimestampsKind.LABELS:
                    raise ValueError(f"Label {index} (display order) has a negative timestamp {start}")
                raise ValueError(
                    f"Frame {index} (display order) has invalid timestamps [{start}, {end}] (negative, or ending "
                    "before it starts)"
                )
            rows.append(np.array([start, end], dtype=np.uint64))
        if all(row is None for row in rows):
            span = f"[{int(timestamps.min())}, {int(timestamps.max())}]" if len(timestamps) else "none"
            _logger.warning(
                f"No {kind.noun} of the video is kept, it is stored without {kind.noun}s: its timestamps span {span}, "
                f"keep is {keep} (the sequence time range {sequence_range}{'' if self._keep is None else ', keep given'}"
                "; timestamps in microseconds?)"
            )
        return rows

    @property
    def _reiterable(self) -> bool:
        """Whether the packets can be read more than once (not of a one-shot iterator)"""
        return not isinstance(self._read_packets, _Packets) or self._read_packets._factory is not None

    def _replace(self, **changes: Any) -> EncodedVideo:
        """The video with other attributes (encoding, timestamps, ...)"""
        attributes = {name.lstrip("_"): value for name, value in vars(self).items() if name != "_read_packets"}
        attributes["packets"] = self._read_packets
        attributes.update(changes)
        return type(self)(**attributes)

    def _timestamped_frames(
        self, rows: Sequence[Optional[npt.NDArray[np.uint64]]]
    ) -> Iterator[Tuple[VideoPacket, int, Optional[npt.NDArray[np.uint64]]]]:
        """The packets in decode order with the index of their frame (display order) and its start / end timestamps
        ``rows[index]`` (None: decode-only; see :meth:`_kept_timestamps`)"""
        return ((packet, index, rows[index]) for packet, index in self._frames(range(len(rows))))

    def _frames(self, timestamps: Sequence[_TimestampT]) -> Iterator[Tuple[VideoPacket, _TimestampT]]:
        """The packets of the video in decode order (read lazily), each with the timestamp(s) of its frame: the
        ``display_rank``-th frame displayed, ``timestamps[display_rank]``. Raises ValueError (as the packets are read)
        for display ranks outside of [0, N) or repeated, and videos of another number of packets than ``timestamps``."""
        frame_count, seen = len(timestamps), set()
        for packet in self.packets():
            rank = packet.display_rank
            if not 0 <= rank < frame_count:
                raise ValueError(
                    f"The display rank {rank} of a packet is outside of [0, {frame_count}): the display ranks of the "
                    f"packets are 0 to N - 1, one per frame, and the video has {frame_count} frame timestamps "
                    "(presentation timestamps aren't display ranks: rank them, see EncodedVideo.of_packets)"
                )
            if rank in seen:
                raise ValueError(f"The display rank {rank} is the rank of more than one packet")
            seen.add(rank)
            yield packet, timestamps[rank]
        if len(seen) != frame_count:
            raise ValueError(f"The video has {len(seen)} packets, but {frame_count} frame timestamps")


#: The timestamp(s) of the frames of :meth:`EncodedVideo._frames` (of any type)
_TimestampT = TypeVar("_TimestampT")


def _split_off_codec_config(first_packet: bytes) -> Tuple[bytes, bytes]:
    """(codec configuration, packet) of the first packet of a stream of any codec (ValueError for streams of no H.264,
    HEVC or AV1 configuration)"""
    for codec in (VideoEncoding.Codec.H264, VideoEncoding.Codec.HEVC, VideoEncoding.Codec.AV1):
        try:
            codec_config, packet = VideoEncoding._split_codec_config(codec, first_packet)
            VideoEncoding.parse(codec, codec_config)
            return codec_config, packet
        except ValueError:
            continue
    raise ValueError(
        "The first packet carries no H.264 / HEVC parameter sets or AV1 sequence header: pass the codec_config"
    )


def _stated_encoding(codec_config: bytes) -> VideoEncoding:
    """The encoding a codec configuration states, of the codec whose configuration it is"""
    for codec in VideoEncoding.Codec:
        try:
            return VideoEncoding.parse(codec, codec_config)
        except ValueError:
            continue
    raise ValueError("The codec configuration is of no H.264, HEVC or AV1 stream (no SPS / sequence header)")


class VideoDecoder(Protocol):
    """A decoder of encoded video clips (see :mod:`ncore.data.camera_codecs`): decodes to the forms of
    :class:`~ncore.data.camera_codecs.ImageForm`"""

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether the decoder decodes videos of the encoding to the form (true if it does), else why not
        (``DecoderSupport.no(reason)``, also for forms the decoder doesn't know), the reason of the
        :class:`~ncore.data.camera_codecs.UndecodableError` of reads"""
        raise NotImplementedError

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> Sequence[DLPackArray]:
        """Decodes the images of the wanted frames of a clip in exactly the requested form (RGB8: RGB [H, W, 3] uint8,
        e.g. via :class:`~ncore.data.camera_codecs.YuvToRgb`; NATIVE: the YUV samples, see
        :attr:`~ncore.data.camera_codecs.ImageForm.NATIVE`) in the decoder's device memory, in the order of the wanted
        frames. The arrays must be new ones, not reused by the decoder: reads cache them."""
        raise NotImplementedError
