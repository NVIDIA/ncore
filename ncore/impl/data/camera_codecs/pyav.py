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

"""The PyAV CPU video decoder (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from ncore.impl.common.optional_deps import PYAV, TORCH
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb, rgb8_support
from ncore.impl.data.types import DLPackArray


class PyAVDecoder(VideoDecoder):
    """Decodes video clips on the CPU with PyAV (FFmpeg's decoders; AV1: libdav1d) to numpy arrays (see
    :ref:`video_cameras`): RGB images [H, W, 3] uint8 (:attr:`~ncore.data.camera_codecs.ImageForm.RGB8`, of 4:2:0
    video of 8 to 12 bits), or the decoded samples (:attr:`~ncore.data.camera_codecs.ImageForm.NATIVE`, of
    monochrome, 4:2:0 and 4:4:4 video of 8 to 12 bits).

    Decodes the clip's packets directly (no demuxer), stops once the wanted images are out, and converts the wanted
    images only (with ``conversion``, as :class:`PyNvVideoCodecDecoder`). Decodes the codecs the installed FFmpeg
    decodes. Works in any process (also processes forked after CUDA use), decodes concurrently (a decoder context per
    clip), and pickles. RGB8 converts with torch's CPU thread pool, which isn't fork-safe: workers forked after the
    parent ran torch operations call ``torch.set_num_threads(1)`` first (torch's ``DataLoader`` workers do), or use the
    ``spawn`` / ``forkserver`` start methods.

    Requires the ``pyav`` extra (``pip install nvidia-ncore[pyav]``; see :ref:`installation` for its licence).

    Args:
        conversion: The YUV to RGB conversion of the decoded images (None: the default conversion)
    """

    #: The FFmpeg decoders of the codecs (AV1: libdav1d, FFmpeg's native AV1 decoder needs hardware acceleration)
    _DECODER_NAMES = {
        VideoEncoding.Codec.H264: "h264",
        VideoEncoding.Codec.HEVC: "hevc",
        VideoEncoding.Codec.AV1: "libdav1d",
    }
    #: The pixel formats of decoded frames, by chroma format and bit depth
    _PIXEL_FORMATS = {
        (VideoEncoding.ChromaFormat.MONO, 8): "gray",
        (VideoEncoding.ChromaFormat.MONO, 10): "gray10le",
        (VideoEncoding.ChromaFormat.MONO, 12): "gray12le",
        (VideoEncoding.ChromaFormat.YUV420, 8): "yuv420p",
        (VideoEncoding.ChromaFormat.YUV420, 10): "yuv420p10le",
        (VideoEncoding.ChromaFormat.YUV420, 12): "yuv420p12le",
        (VideoEncoding.ChromaFormat.YUV444, 8): "yuv444p",
        (VideoEncoding.ChromaFormat.YUV444, 10): "yuv444p10le",
        (VideoEncoding.ChromaFormat.YUV444, 12): "yuv444p12le",
    }

    def __init__(self, *, conversion: Optional[YuvToRgb] = None) -> None:
        self._conversion = conversion or YuvToRgb()
        PYAV.require("The PyAV video decoder")

    def __repr__(self) -> str:
        return "PyAVDecoder()"

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether the decoder decodes videos of the encoding to the form, else why not: RGB8 of 4:2:0 video of
        8 to 12 bits of a YUV matrix (with torch, the conversion's), NATIVE of monochrome, 4:2:0 and 4:4:4 video of 8
        to 12 bits, of codecs the installed FFmpeg has a decoder of"""
        if form is ImageForm.RGB8:
            support = rgb8_support(encoding)
            if not support:
                return support
            if not (torch_availability := TORCH.available()):
                return DecoderSupport.no(f"YUV to RGB conversion {torch_availability.reason}")
        elif form is ImageForm.NATIVE:
            if (encoding.chroma_format, encoding.bit_depth) not in PyAVDecoder._PIXEL_FORMATS:
                return DecoderSupport.no("only mono, yuv420 or yuv444 video of 8, 10 or 12 bits")
        else:
            return DecoderSupport.no(f"no {form!r} form")
        name = PyAVDecoder._DECODER_NAMES[encoding.codec]
        PYAV.require("The PyAV video decoder")
        import av

        if name not in av.codecs_available:
            return DecoderSupport.no(f"the installed FFmpeg has no {name} decoder")
        return DecoderSupport.yes()

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        """Decodes the wanted frames of a clip in the form (see :meth:`VideoDecoder.decode_clip`).

        Packets are fed with their display ranks as timestamps: decoders output frames in display order with the
        timestamps of their packets, so the ranks identify the images (frame indices, -1 of decode-only packets,
        wouldn't). Decoding stops once the wanted images are out or once the packets of all frames displayed up to
        the last wanted one are fed: the flush then outputs the frames fed so far, and the rest of the clip isn't
        decoded.
        """
        if not (support := self.supports(clip.encoding, form=form)):
            raise ValueError(f"PyAVDecoder doesn't decode {clip.encoding} video to {form.value}: {support.reason}")
        PYAV.require("The PyAV video decoder")
        import av
        import av.video.codeccontext

        codec = av.CodecContext.create(PyAVDecoder._DECODER_NAMES[clip.encoding.codec], "r")
        assert isinstance(codec, av.video.codeccontext.VideoCodecContext)  # (a video decoder of the codec name)
        wanted = set(clip.wanted_frame_indices)
        frame_of_rank = {packet.display_rank: packet.frame_index for packet in clip.packets}
        images: Dict[int, DLPackArray] = {}

        def convert_wanted(frames: List[Any]) -> None:
            for frame in frames:
                frame_index = frame_of_rank.get(frame.pts, -1)
                if frame_index in wanted:
                    planes = self._planes(frame, clip.encoding)
                    images[frame_index] = (
                        self._rgb(planes, clip.encoding)
                        if form is ImageForm.RGB8
                        else self._stack(planes, clip.encoding)
                    )

        last_wanted_rank = max(packet.display_rank for packet in clip.packets if packet.frame_index in wanted)
        ranks_to_feed = {packet.display_rank for packet in clip.packets if packet.display_rank <= last_wanted_rank}
        for index, clip_packet in enumerate(clip.packets):
            data, rank = clip_packet.data, clip_packet.display_rank
            packet = av.Packet(clip.codec_config + data if index == 0 else data)
            packet.pts = rank
            convert_wanted(codec.decode(packet))
            ranks_to_feed.discard(rank)
            if not ranks_to_feed or len(images) == len(wanted):
                break
        convert_wanted(codec.decode(None))
        if missing := [frame for frame in clip.wanted_frame_indices if frame not in images]:
            raise RuntimeError(f"PyAV didn't return the wanted frames {missing} of the clip")
        return [images[frame] for frame in clip.wanted_frame_indices]

    @staticmethod
    def _planes(frame: Any, encoding: VideoEncoding) -> List[np.ndarray]:
        """Returns the sample planes of a decoded frame (uint8 / uint16 samples of their bit depth, as decoded)"""
        expected_format = PyAVDecoder._PIXEL_FORMATS[encoding.chroma_format, encoding.bit_depth]
        # FFmpeg names 4:4:4 of the identity matrix (RGB coded as YUV) gbrp: its planes are the coded Y, U, V (G, B, R).
        # Its H.264 / HEVC decoders name 8-bit 4:2:0 / 4:4:4 of streams stating full range yuvj420p / yuvj444p (the
        # same samples: the range is the encoding's)
        aliases = (expected_format.replace("yuv444p", "gbrp"), expected_format.replace("yuv", "yuvj"))
        if frame.format.name not in (expected_format, *aliases) or (frame.width, frame.height) != (
            encoding.width,
            encoding.height,
        ):
            raise RuntimeError(
                f"PyAV decoded {frame.format.name} images of {frame.width}x{frame.height} of the {encoding} video"
            )
        sample_type = np.uint8 if encoding.bit_depth == 8 else np.uint16
        return [np.frombuffer(plane, sample_type).reshape(plane.height, -1)[:, : plane.width] for plane in frame.planes]

    @staticmethod
    def _stack(planes: List[np.ndarray], encoding: VideoEncoding) -> DLPackArray:
        """Returns the NATIVE image of a frame's planes (4:2:0: the luma plane), a new array [H, W, C]"""
        if encoding.chroma_format is VideoEncoding.ChromaFormat.YUV420:
            planes = planes[:1]
        return np.stack(planes, axis=-1)

    def _rgb(self, planes: List[np.ndarray], encoding: VideoEncoding) -> DLPackArray:
        """Returns the RGB image of a 4:2:0 frame's planes: packed as NV12 (8 bits) / P016 (more bits), converted"""
        TORCH.require("YUV to RGB conversion")
        import torch

        y, u, v = planes
        height, width = y.shape
        if encoding.bit_depth == 8:
            nv12 = np.empty((height * 3 // 2, width), dtype=np.uint8)
            nv12[:height], nv12[height:] = y, np.stack([u, v], axis=-1).reshape(height // 2, width)
            rgb = self._conversion.convert(torch.from_numpy(nv12), encoding)
        else:
            # P016: samples MSB-aligned, as int32 (torch < 2.3 has no uint16)
            p016 = np.empty((height * 3 // 2, width), dtype=np.int32)
            p016[:height], p016[height:] = y, np.stack([u, v], axis=-1).reshape(height // 2, width)
            p016 <<= 16 - encoding.bit_depth
            rgb = self._conversion.convert(torch.from_numpy(p016), encoding)
        return rgb.numpy()
