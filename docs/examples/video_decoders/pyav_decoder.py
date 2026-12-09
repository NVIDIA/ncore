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

"""Example CPU video decoder plugin for video cameras, based on PyAV (FFmpeg's libavcodec).

Not part of NCore: an example of a decoder plugin, e.g., for decoding video cameras in data loader worker processes
without GPUs. Copy it into your project and install PyAV yourself. Note the licensing of the FFmpeg build PyAV links
against: PyAV's PyPI wheels bundle a GPL build of FFmpeg (with the x264 / x265 encoders); building PyAV from source
(``pip install --no-binary av av``) links against the system's FFmpeg instead (e.g., an LGPL build).

Usage::

    from ncore.data.camera_codecs import set_default_decoders
    from pyav_decoder import PyAVVideoDecoder

    # one decoder, created once and reused (the frame cache keeps the decoded images of each decoder apart: a new
    # decoder per read never finds cached images)
    decoder = PyAVVideoDecoder()

    # the default decoders of all reads (images keep their built-in decoders; merge with get_default_decoders() to
    # keep other configured defaults)
    set_default_decoders({"video": [decoder]})

    # or the video decoders of a read, e.g., of a camera of a sequence loader:
    #   video_camera = loader.get_any_camera_sensor(camera_id)
    #   i = 0  # (a frame index)
    image = video_camera.get_decoded_image(i, decoders={"video": [decoder]})
"""

from __future__ import annotations

from typing import Dict, List, Literal, cast

import av
import numpy as np

from ncore.data import Device, DLPackArray
from ncore.data.camera_codecs import EncodedVideoClip, VideoEncoding, YuvToRgb, video_decoders


# FFmpeg decoders of the codecs (dav1d: AV1 software decoding, FFmpeg's native AV1 decoder requires hardware)
_DECODERS = {VideoEncoding.Codec.H264: "h264", VideoEncoding.Codec.HEVC: "hevc", VideoEncoding.Codec.AV1: "libdav1d"}


class PyAVVideoDecoder:
    """Decodes video clips on the CPU with PyAV.

    Args:
        output: RGB images [H, W, 3] uint8 (converted with the reference conversion, see ``color``), or the decoded
            NV12 images [H * 3/2, W] uint8 (the luma plane followed by the interleaved chroma plane)
        color: YUV to RGB conversion options (the stream's colour description with fallbacks / overrides, rounding,
            arithmetic, see :class:`YuvToRgb.Options`)
        threads: Decoding threads per clip (0: FFmpeg's default)
    """

    def __init__(
        self,
        output: Literal["rgb", "nv12"] = "rgb",
        color: YuvToRgb.Options = YuvToRgb.Options(),
        threads: int = 0,
    ) -> None:
        self._output = output
        self._color = color
        self._threads = threads

    @property
    def device(self) -> Device:
        return Device.CPU

    def supports(self, encoding: VideoEncoding) -> bool:
        if encoding.codec not in _DECODERS or encoding.chroma_format is not VideoEncoding.ChromaFormat.YUV420:
            return False
        try:
            av.codec.Codec(_DECODERS[encoding.codec], "r")
        except av.codec.codec.UnknownCodecError:
            return False
        return encoding.bit_depth == 8

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        conversion = self._color.resolve(clip.encoding.color) if self._output == "rgb" else None

        # A decoder per clip: clips are self-contained, and decoder instances can then be shared across threads
        context = cast(av.VideoCodecContext, av.CodecContext.create(_DECODERS[clip.encoding.codec], "r"))
        if self._threads:
            context.thread_count = self._threads

        wanted = set(clip.wanted_frame_indices)
        # (the frame index of each packet's display rank: -1 for decode-only packets)
        frame_indices = {display_rank: frame_index for frame_index, display_rank, _ in clip.packets}
        images: Dict[int, DLPackArray] = {}

        def take(decoded: List[av.VideoFrame]) -> None:
            # (PyAV's frames are output in display order, which differs from the decode order of the packets)
            for frame in decoded:
                # (identified by the display rank of the frame's packet, passed as its presentation timestamp; images of
                # decode-only packets are decoded, but not returned)
                frame_index = frame_indices.get(frame.pts, -1) if frame.pts is not None else -1
                if frame_index in wanted:
                    planes = frame.to_ndarray(format="yuv420p")
                    height, width = frame.height, frame.width
                    y = planes[:height]
                    u = planes[height : height + height // 4].reshape(height // 2, width // 2)
                    v = planes[height + height // 4 :].reshape(height // 2, width // 2)
                    uv = np.stack([u, v], axis=-1)
                    if conversion is None:
                        images[frame_index] = np.concatenate([y, uv.reshape(height // 2, width)])
                    else:
                        images[frame_index] = conversion.yuv420(y, uv, arithmetic=self._color.arithmetic)

        for _, display_rank, data in clip.packets:
            packet = av.Packet(data)
            # (display ranks are unique and increase in display order, also of decode-only packets: codecs may assign
            # presentation timestamps to images in display order (NVDEC does), which frame indices, -1 for decode-only
            # packets, don't support)
            packet.pts = display_rank
            take(context.decode(packet))
        take(context.decode(None))

        # (in the order of the wanted frame indices)
        return [images[frame_index] for frame_index in clip.wanted_frame_indices]


video_decoders.register("pyav-example", PyAVVideoDecoder)
