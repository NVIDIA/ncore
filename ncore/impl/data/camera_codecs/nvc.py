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

"""The built-in video decoder: NVDEC on NVIDIA GPUs via PyNvVideoCodec (the ``video`` extra of the package, imported
when constructing the decoder)"""

from __future__ import annotations

import importlib
import os
import threading

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray


#: The process which used CUDA for decoding (processes forked from it can't use CUDA)
_cuda_pid: Optional[int] = None


def _check_not_forked() -> None:
    """Raises RuntimeError in processes forked after their parent used CUDA (via this module or torch), where CUDA
    calls fail or crash"""
    import torch

    if (_cuda_pid is not None and _cuda_pid != os.getpid()) or torch.cuda._is_in_bad_fork():
        raise RuntimeError(
            "GPU video decoding is not possible in processes forked after the parent used the GPU (e.g., data loader "
            "workers): use the 'spawn' / 'forkserver' start method, or a CPU video decoder in them"
        )


class PyNvVideoCodecDecoder:
    """Decodes video clips with NVDEC to RGB images [H, W, 3] uint8 (the built-in video decoder, see
    :ref:`video_cameras`). Raises ImportError without the ``video`` extra (``pip install nvidia-ncore[video]``),
    RuntimeError without CUDA (e.g., CPU-only torch). Picklable (e.g., to spawned data loader workers): unpickled
    decoders start new NVDEC sessions.

    Args:
        gpu: The GPU to decode on (None: the current CUDA device at each decode)
        device_output: Return images in GPU memory (torch tensors) instead of CPU memory (numpy arrays)
        conversion: The YUV to RGB conversion of the decoded images
    """

    def __init__(
        self, gpu: Optional[int] = None, device_output: bool = False, conversion: YuvToRgb = YuvToRgb()
    ) -> None:
        self._gpu = gpu
        self._device_output = device_output
        self._conversion = conversion
        self._setup()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The NVDEC video decoder requires CUDA (a GPU and torch with CUDA support)")

    def _setup(self) -> None:
        try:
            # (a native module without type stubs)
            self._nvc: Any = importlib.import_module("PyNvVideoCodec")
        except ImportError as error:
            raise ImportError(
                "The NVDEC video decoder requires PyNvVideoCodec: pip install nvidia-ncore[video]"
            ) from error
        # (NVDEC sessions are limited to the resolution of their first stream: one per GPU, codec and resolution;
        # the lock serializes their use)
        self._sessions: Dict[Tuple[int, VideoEncoding.Codec, int, int], Any] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> Dict[str, Any]:
        return {"_gpu": self._gpu, "_device_output": self._device_output, "_conversion": self._conversion}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._setup()

    def __repr__(self) -> str:
        return f"PyNvVideoCodecDecoder(gpu={self._gpu}, device_output={self._device_output})"

    def supports(self, encoding: VideoEncoding) -> bool:
        return encoding.chroma_format is VideoEncoding.ChromaFormat.YUV420 and encoding.bit_depth == 8

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        global _cuda_pid
        import torch

        _check_not_forked()
        _nvc = self._nvc
        encoding = clip.encoding
        gpu = torch.cuda.current_device() if self._gpu is None else self._gpu
        key = (gpu, encoding.codec, encoding.width, encoding.height)
        with self._lock:
            try:
                session = self._sessions.get(key)
                if session is None:
                    session = self._sessions[key] = _nvc.CreateDecoder(
                        gpuid=gpu,
                        codec=getattr(_nvc.cudaVideoCodec, encoding.codec.name),
                        usedevicememory=True,
                        outputColorType=_nvc.OutputColorType.NATIVE,
                    )
                    _cuda_pid = _cuda_pid or os.getpid()
                decoded = self._decode(session, clip, gpu)
            except BaseException:
                # (a failed decode leaves state of the clip in the session, e.g., buffered frames)
                self._sessions.pop(key, None)
                raise
        if missing := [frame for frame in clip.wanted_frame_indices if frame not in decoded]:
            raise RuntimeError(f"NVDEC didn't return the wanted frames {missing} of the clip")
        return [decoded[frame] for frame in clip.wanted_frame_indices]

    def _decode(self, session: Any, clip: EncodedVideoClip, gpu: int) -> Dict[int, DLPackArray]:
        import torch

        _nvc = self._nvc
        wanted = set(clip.wanted_frame_indices)
        frame_of_rank = {rank: frame for frame, rank, _ in clip.packets}
        shape = (clip.encoding.height * 3 // 2, clip.encoding.width)
        decoded: Dict[int, DLPackArray] = {}

        def take(frames: List[Any]) -> None:
            for frame in frames:
                frame_index = frame_of_rank.get(frame.getPTS(), -1)
                if frame_index in wanted:
                    # (converted to a new tensor: the decoder reuses its surfaces)
                    rgb = self._conversion.nv12(torch.from_dlpack(frame).reshape(shape), clip.encoding.color)
                    decoded[frame_index] = rgb if self._device_output else rgb.cpu().numpy()

        # NVDEC outputs images in display order, assigning the timestamps it was given in increasing order: the display
        # ranks (unique and increasing in display order, also of decode-only packets) identify the images
        buffers = []  # (the packet buffers stay alive while the decoder may read them)
        for index, (_, rank, data) in enumerate(clip.packets):
            buffer = np.frombuffer(clip.codec_config + data if index == 0 else data, dtype=np.uint8)
            buffers.append(buffer)
            packet = _nvc.PacketData()
            packet.bsl_data, packet.bsl, packet.pts = buffer.ctypes.data, buffer.size, rank
            take(session.Decode(packet))
        end_of_stream = _nvc.PacketData()
        end_of_stream.bsl_data, end_of_stream.bsl = 0, 0
        end_of_stream.decode_flag = int(_nvc.VideoPacketFlag.ENDOFSTREAM)
        take(session.Decode(end_of_stream))
        return decoded
