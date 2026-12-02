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

"""Video decoder backed by PyNvVideoCodec (NVDEC hardware decoding on NVIDIA GPUs).

An optional dependency of NCore: install it with the ``video`` extra (``pip install nvidia-ncore[video]``).
"""

from __future__ import annotations

import os
import threading

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from ncore.impl.data.decoders import (
    CPU_DEVICE,
    ColorConversion,
    DecodeDevice,
    DLPackArray,
    register_video_decoder,
)
from ncore.impl.data.video import ChromaFormat, EncodedVideoClip, PacketTag, VideoCodec, VideoEncoding
from ncore.impl.data.yuv import YuvToRgb, nv12_to_rgb


try:
    import PyNvVideoCodec

    # (a native extension module without type stubs)
    nvc: Any = PyNvVideoCodec
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "The PyNvVideoCodec video decoder requires the PyNvVideoCodec package: pip install nvidia-ncore[video]"
    ) from error


_CODECS = {VideoCodec.H264: "H264", VideoCodec.HEVC: "HEVC", VideoCodec.AV1: "AV1"}

#: The process which initialized CUDA for decoding (CUDA can't be used in processes forked from it)
_cuda_initialized_pid: Optional[int] = None


def _check_cuda_process() -> None:
    """Raises RuntimeError in processes forked after the parent initialized CUDA"""
    if _cuda_initialized_pid is not None and _cuda_initialized_pid != os.getpid():
        raise RuntimeError(
            "GPU video decoding is not possible in processes forked after the parent used the GPU (e.g., data "
            "loader worker processes forked after decoding in the parent): use the 'spawn' / 'forkserver' "
            "start method for the processes, don't decode in the parent before forking, or decode with a CPU "
            "video decoder (see ncore.data.decoders)"
        )


def _mark_cuda_initialized() -> None:
    global _cuda_initialized_pid
    if _cuda_initialized_pid is None:
        _cuda_initialized_pid = os.getpid()


class PyNvVideoCodecDecoder:
    """Decodes video clips with NVDEC (via PyNvVideoCodec).

    Args:
        gpu: Index of the GPU to decode on
        output: The decoded frames returned:

            - ``"rgb"`` (default): RGB images [H, W, 3] uint8, converted from the decoded YUV samples with the
              reference conversion (see ``color``), identical to the ones of any decoder producing the same YUV samples
            - ``"native-rgb"``: RGB images [H, W, 3] uint8 converted by NVDEC itself (BT.709, limited range;
              for reference: within one of ``"rgb"`` for such streams)
            - ``"nv12"``: the decoded NV12 frames [H * 3/2, W] uint8 (the luma plane followed by the interleaved
              chroma plane, e.g., for custom conversions)
        color: YUV to RGB conversion options of ``"rgb"`` output (the stream's colour description with fallbacks /
            overrides, rounding and arithmetic)
        device_output: Return frames in the GPU's memory (as torch tensors), instead of CPU memory (numpy arrays).
            ``"rgb"`` frames are converted on the GPU (writing them to new tensors, decoders reuse a small pool of
            GPU surfaces for their decoded frames), other frames are copied out of the pool.
    """

    def __init__(
        self,
        gpu: int = 0,
        output: Literal["rgb", "native-rgb", "nv12"] = "rgb",
        color: ColorConversion = ColorConversion(),
        device_output: bool = False,
    ) -> None:
        if output not in ("rgb", "native-rgb", "nv12"):
            raise ValueError(f"Invalid output {output!r}")
        self._gpu = gpu
        self._output = output
        self._color = color
        self._device_output = device_output
        # Decoder sessions (per codec), and the lock serializing their use (decoders are stateful)
        self._sessions: Dict[VideoCodec, Any] = {}
        self._caps_cache: Dict[Tuple[VideoCodec, int], Dict[str, int]] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"PyNvVideoCodecDecoder(gpu={self._gpu}, output={self._output!r}, device_output={self._device_output})"

    @property
    def device(self) -> DecodeDevice:
        return DecodeDevice("cuda", self._gpu) if self._device_output else CPU_DEVICE

    def supports(self, encoding: VideoEncoding) -> bool:
        # (8-bit 4:2:0 only: decoded frames are handled as 8-bit NV12 / RGB)
        if (
            encoding.codec not in _CODECS
            or encoding.chroma_format is not ChromaFormat.YUV420
            or encoding.bit_depth != 8
        ):
            return False
        caps = self._caps(encoding.codec, encoding.bit_depth)
        return bool(caps.get("supported")) and (
            caps["width_min"] <= encoding.width <= caps["width_max"]
            and caps["height_min"] <= encoding.height <= caps["height_max"]
        )

    def _caps(self, codec: VideoCodec, bit_depth: int) -> Dict[str, int]:
        """The NVDEC capabilities of the GPU for 4:2:0 video of a codec and bit depth (cached)"""
        key = (codec, bit_depth)
        caps = self._caps_cache.get(key)
        if caps is None:
            _check_cuda_process()
            caps = self._caps_cache[key] = dict(
                nvc.GetDecoderCaps(
                    gpuid=self._gpu, codec=getattr(nvc.cudaVideoCodec, _CODECS[codec]), bitdepth=bit_depth
                )
            )
            _mark_cuda_initialized()
        return caps

    def _session(self, codec: VideoCodec) -> Any:
        _check_cuda_process()
        session = self._sessions.get(codec)
        if session is None:
            session = self._sessions[codec] = nvc.CreateDecoder(
                gpuid=self._gpu,
                codec=getattr(nvc.cudaVideoCodec, _CODECS[codec]),
                usedevicememory=self._device_output,
                outputColorType=nvc.OutputColorType.RGB if self._output == "native-rgb" else nvc.OutputColorType.NATIVE,
            )
            _mark_cuda_initialized()
        return session

    def _frame(self, frame: Any, encoding: VideoEncoding, conversion: Optional[YuvToRgb]) -> DLPackArray:
        shape = (
            (encoding.height, encoding.width, 3)
            if self._output == "native-rgb"
            else (encoding.height * 3 // 2, encoding.width)
        )
        if self._device_output:
            import torch

            device_samples = torch.from_dlpack(frame).reshape(shape)
            if conversion is not None:
                # (writes the converted frame to a new tensor)
                return nv12_to_rgb(device_samples, conversion, arithmetic=self._color.arithmetic)
            # (copies the frame out of the decoder's pool of surfaces)
            return device_samples.clone()
        host_samples = np.from_dlpack(frame).reshape(shape)
        if conversion is not None:
            return nv12_to_rgb(host_samples, conversion, arithmetic=self._color.arithmetic)
        return host_samples.copy()

    def decode(self, clip: EncodedVideoClip) -> Dict[PacketTag, DLPackArray]:
        conversion = self._color.resolve(clip.encoding.color) if self._output == "rgb" else None
        out: Dict[PacketTag, DLPackArray] = {}
        with self._lock:
            session = self._session(clip.encoding.codec)

            def take(frames: List[Any]) -> None:
                for frame in frames:
                    tag = PacketTag(frame.getPTS())
                    if tag in clip.wanted:
                        out[tag] = self._frame(frame, clip.encoding, conversion)

            # The buffers of the packets need to stay alive while the decoder may reference them
            buffers: List[np.ndarray] = []
            for tag, data in clip.packets:
                buffer = np.frombuffer(data, dtype=np.uint8)
                buffers.append(buffer)
                packet = nvc.PacketData()
                packet.bsl_data = buffer.ctypes.data
                packet.bsl = buffer.size
                packet.pts = int(tag)
                take(session.Decode(packet))
            # Flush the frames buffered for reordering (the session is reusable for the next clip)
            end_of_stream = nvc.PacketData()
            end_of_stream.bsl_data = 0
            end_of_stream.bsl = 0
            end_of_stream.decode_flag = int(nvc.VideoPacketFlag.ENDOFSTREAM)
            take(session.Decode(end_of_stream))
        return out


register_video_decoder("pynvvideocodec", PyNvVideoCodecDecoder)
