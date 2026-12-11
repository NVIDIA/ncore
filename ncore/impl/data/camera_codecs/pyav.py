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

import importlib

from typing import Any, Dict, List, Optional

import numpy as np

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray


class PyAVDecoder(VideoDecoder):
    """Decodes video clips on the CPU with PyAV (FFmpeg's decoders; AV1: libdav1d) to RGB images [H, W, 3] uint8, as
    numpy arrays (see :ref:`video_cameras`).

    Decodes the clip's packets directly (no demuxer), stops once the wanted images are out, and converts the wanted
    images only (with ``conversion``, as :class:`PyNvVideoCodecDecoder`). Decodes 4:2:0 video of 8 to 12 bits of the
    codecs the installed FFmpeg decodes. Works in any process (also processes forked after CUDA use), decodes
    concurrently (a decoder context per clip), and pickles.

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
    #: The pixel formats of decoded 4:2:0 frames, by bit depth
    _PIXEL_FORMATS = {8: "yuv420p", 10: "yuv420p10le", 12: "yuv420p12le"}

    def __init__(self, conversion: Optional[YuvToRgb] = None) -> None:
        self._conversion = conversion or YuvToRgb()
        self._av = PyAVDecoder._import_pyav()

    @staticmethod
    def _import_pyav() -> Any:
        """Returns the PyAV module (imported on use: an optional dependency)"""
        try:
            return importlib.import_module("av")
        except ImportError as error:
            raise ImportError("The PyAV video decoder requires PyAV: pip install nvidia-ncore[pyav]") from error

    def __getstate__(self) -> Dict[str, Any]:
        return {"_conversion": self._conversion}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._av = PyAVDecoder._import_pyav()

    def __repr__(self) -> str:
        return "PyAVDecoder()"

    def supports(self, encoding: VideoEncoding) -> bool:
        return self.unsupported_reason(encoding) is None

    def unsupported_reason(self, encoding: VideoEncoding) -> Optional[str]:
        """Returns why the decoder doesn't decode videos of the encoding (None: it does): 4:2:0 video of 8 to 12 bits,
        of codecs the installed FFmpeg has a decoder of"""
        if encoding.chroma_format is not VideoEncoding.ChromaFormat.YUV420 or encoding.bit_depth not in (8, 10, 12):
            return "only yuv420 video of 8, 10 or 12 bits"
        name = PyAVDecoder._DECODER_NAMES[encoding.codec]
        if name not in self._av.codecs_available:
            return f"the installed FFmpeg has no {name} decoder"
        return None

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        """Decodes the wanted frames of a clip (see :meth:`VideoDecoder.decode_clip`).

        Packets are fed with their display ranks as timestamps: decoders output frames in display order with the
        timestamps of their packets, so the ranks identify the images (frame indices, -1 of decode-only packets,
        wouldn't). Decoding stops once the wanted images are out or once the packets of all frames displayed up to
        the last wanted one are fed: the flush then outputs the frames fed so far, and the rest of the clip isn't
        decoded.
        """
        codec = self._av.CodecContext.create(PyAVDecoder._DECODER_NAMES[clip.encoding.codec], "r")
        wanted = set(clip.wanted_frame_indices)
        frame_of_rank = {packet.display_rank: packet.frame_index for packet in clip.packets}
        images: Dict[int, DLPackArray] = {}

        def convert_wanted(frames: List[Any]) -> None:
            for frame in frames:
                frame_index = frame_of_rank.get(frame.pts, -1)
                if frame_index in wanted:
                    images[frame_index] = self._rgb(frame, clip.encoding)

        last_wanted_rank = max(packet.display_rank for packet in clip.packets if packet.frame_index in wanted)
        ranks_to_feed = {packet.display_rank for packet in clip.packets if packet.display_rank <= last_wanted_rank}
        for index, (_, rank, data) in enumerate(clip.packets):
            packet = self._av.Packet(clip.codec_config + data if index == 0 else data)
            packet.pts = rank
            convert_wanted(codec.decode(packet))
            ranks_to_feed.discard(rank)
            if not ranks_to_feed or len(images) == len(wanted):
                break
        convert_wanted(codec.decode(None))
        if missing := [frame for frame in clip.wanted_frame_indices if frame not in images]:
            raise RuntimeError(f"PyAV didn't return the wanted frames {missing} of the clip")
        return [images[frame] for frame in clip.wanted_frame_indices]

    def _rgb(self, frame: Any, encoding: VideoEncoding) -> DLPackArray:
        """Returns the RGB image of a decoded frame: its planes packed as NV12 (8 bits) / P016 (more bits), converted"""
        import torch

        expected_format = PyAVDecoder._PIXEL_FORMATS[encoding.bit_depth]
        if (frame.format.name, frame.width, frame.height) != (expected_format, encoding.width, encoding.height):
            raise RuntimeError(
                f"PyAV decoded {frame.format.name} images of {frame.width}x{frame.height} of the {encoding} video"
            )
        sample_type = np.uint8 if encoding.bit_depth == 8 else np.uint16
        y, u, v = (
            np.frombuffer(plane, sample_type).reshape(plane.height, -1)[:, : plane.width] for plane in frame.planes
        )
        height, width = y.shape
        if encoding.bit_depth == 8:
            nv12 = np.empty((height * 3 // 2, width), dtype=np.uint8)
            nv12[:height], nv12[height:] = y, np.stack([u, v], axis=-1).reshape(height // 2, width)
            rgb = self._conversion.nv12(torch.from_numpy(nv12), encoding.color)
        else:
            # P016: samples MSB-aligned, as int32 (torch < 2.3 has no uint16)
            p016 = np.empty((height * 3 // 2, width), dtype=np.int32)
            p016[:height], p016[height:] = y, np.stack([u, v], axis=-1).reshape(height // 2, width)
            p016 <<= 16 - encoding.bit_depth
            rgb = self._conversion.p016(torch.from_numpy(p016), encoding.bit_depth, encoding.color)
        return rgb.numpy()
