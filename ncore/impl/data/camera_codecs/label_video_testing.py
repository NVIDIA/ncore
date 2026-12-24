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

"""Test helpers of camera labels stored as video (test-only): encoders of :class:`LabelVideoEncoder` with x265, as
PyAV's bundled FFmpeg has it: an encoder returning an :class:`EncodedVideo` (PyAV's encoder API) and a container file
encoder (PyAV muxing an MKV file, as ffmpeg would write it)"""

from __future__ import annotations

import fractions

from typing import Any, List, Optional

import numpy as np

from ncore.impl.data.camera_codecs.label_video import LabelVideoEncoder
from ncore.impl.data.camera_codecs.video import EncodedVideo, VideoPacket


def _x265_parameters(source: LabelVideoEncoder.EncoderInput, qp: Optional[int], gop: int, bframes: int) -> str:
    # (qp of lossless labels: an encoder ignoring the request, e.g., of tests of the verification of lossless labels)
    quality = "lossless=1" if source.lossless and qp is None else f"qp={qp}"
    return f"{quality}:log-level=error:keyint={gop}:min-keyint={gop}:bframes={bframes}:open-gop=0:scenecut=0"


def _lossy_qp(source: LabelVideoEncoder.EncoderInput, qp: Optional[int]) -> Optional[int]:
    return None if source.lossless and qp is None else (4 if qp is None else qp)


def _frames(source: LabelVideoEncoder.EncoderInput) -> Any:
    """The av.VideoFrames of the raw frames of the source"""
    import av

    sample = np.dtype(np.uint8) if source.bit_depth == 8 else np.dtype("<u2")
    for index, raw in enumerate(source.frames):
        frame = av.VideoFrame(source.width, source.height, source.pixel_format)
        samples = np.frombuffer(raw, sample)
        offset = 0
        for plane in frame.planes:
            plane_samples = samples[offset : offset + plane.width * plane.height].reshape(plane.height, plane.width)
            offset += plane.width * plane.height
            buffer = np.zeros((plane.height, plane.line_size // sample.itemsize), sample)
            buffer[:, : plane.width] = plane_samples
            plane.update(buffer.tobytes())
        frame.pts = index
        yield frame


def x265_stream_encoder(qp: Optional[int] = None, gop: int = 4, bframes: int = 2) -> LabelVideoEncoder.Encoder:
    """An encoder returning the :class:`EncodedVideo` of x265 (PyAV's encoder API): lossless for
    lossless labels, else constant QP ``qp`` (default 4; given: also of lossless labels); closed GOPs of ``gop`` frames
    with B-frames (decode order != display order)"""

    def encode(source: LabelVideoEncoder.EncoderInput) -> EncodedVideo:
        import av
        import av.video.codeccontext

        context = av.CodecContext.create("libx265", "w")
        assert isinstance(context, av.video.codeccontext.VideoCodecContext)
        context.width, context.height, context.pix_fmt = source.width, source.height, source.pixel_format
        context.time_base = fractions.Fraction(1, 30)
        context.options = {"x265-params": _x265_parameters(source, _lossy_qp(source, qp), gop, bframes)}
        packets: List[Any] = []
        for frame in _frames(source):
            packets += context.encode(frame)
        packets += context.encode(None)
        # (the codec configuration in the first packet, split off by of_packets)
        return EncodedVideo.of_packets(
            [VideoPacket(bytes(packet), bool(packet.is_keyframe), int(packet.pts)) for packet in packets]
        )

    return encode


def x265_file_encoder(path: str, qp: Optional[int] = None, gop: int = 4, bframes: int = 2) -> LabelVideoEncoder.Encoder:
    """An encoder writing x265 HEVC to the MKV file ``path`` (PyAV muxing, as ``ffmpeg -c:v libx265`` writes it),
    returning the path"""

    def encode(source: LabelVideoEncoder.EncoderInput) -> str:
        import av

        with av.open(path, "w", format="matroska") as container:
            stream: Any = container.add_stream("libx265", rate=30)
            stream.width, stream.height, stream.pix_fmt = source.width, source.height, source.pixel_format
            stream.options = {"x265-params": _x265_parameters(source, _lossy_qp(source, qp), gop, bframes)}
            for frame in _frames(source):
                container.mux(stream.encode(frame))
            container.mux(stream.encode(None))
        return path

    return encode
