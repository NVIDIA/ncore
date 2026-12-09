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
import sys
import threading

from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple

import numpy as np

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import video_decoders
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import Device, DLPackArray


try:
    import PyNvVideoCodec

    # (a native extension module without type stubs: its objects used here are typed by the protocols below)
    nvc: Any = PyNvVideoCodec
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "The PyNvVideoCodec video decoder requires the PyNvVideoCodec package: pip install nvidia-ncore[video]"
    ) from error


_CODECS = {VideoEncoding.Codec.H264: "H264", VideoEncoding.Codec.HEVC: "HEVC", VideoEncoding.Codec.AV1: "AV1"}


class _NvcDecodedFrame(DLPackArray, Protocol):
    """A frame decoded by a PyNvVideoCodec decoder (``PyNvVideoCodec.DecodedFrame``: its image in a surface of the
    decoder's pool, exported via DLPack)"""

    def getPTS(self) -> int:
        """The presentation timestamp of the frame (NVDEC assigns the timestamps it was given in increasing order to
        the images it outputs in display order: the timestamp of the frame's packet only if timestamps increase in
        display order)"""
        ...


class _DecoderSession(Protocol):
    """A PyNvVideoCodec decoder (``PyNvVideoCodec.CreateDecoder``)"""

    def Decode(self, packet: object) -> List[_NvcDecodedFrame]:
        """Decodes a packet (``PyNvVideoCodec.PacketData``), returning the images of the frames it completes"""
        ...


#: The process which initialized CUDA for decoding (CUDA can't be used in processes forked from it)
_cuda_initialized_pid: Optional[int] = None


def _forked_after_cuda_use() -> bool:
    """Signals if the process was forked after its parent used CUDA: through this module, or through torch (e.g., a
    training process forking its data loader worker processes)"""
    if _cuda_initialized_pid is not None and _cuda_initialized_pid != os.getpid():
        return True
    torch = sys.modules.get("torch")
    in_bad_fork = getattr(getattr(torch, "cuda", None), "_is_in_bad_fork", None)
    return bool(in_bad_fork is not None and in_bad_fork())


def _check_cuda_process() -> None:
    """Raises RuntimeError in processes forked after the parent used CUDA (CUDA can't be used in them: decoding would
    fail with CUDA errors, or crash the process)"""
    if _forked_after_cuda_use():
        raise RuntimeError(
            "GPU video decoding is not possible in processes forked after the parent used the GPU (e.g., data "
            "loader worker processes forked after training / decoding in the parent): use the 'spawn' / "
            "'forkserver' start method for the processes, don't use the GPU in the parent before forking, or decode "
            "with a CPU video decoder (see ncore.data.camera_codecs)"
        )


def _mark_cuda_initialized() -> None:
    global _cuda_initialized_pid
    if _cuda_initialized_pid is None:
        _cuda_initialized_pid = os.getpid()


def _current_cuda_device() -> int:
    """The current CUDA device of torch (if imported: training processes select their device with torch), else the
    first GPU"""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


class PyNvVideoCodecDecoder:
    """Decodes video clips with NVDEC (via PyNvVideoCodec).

    Args:
        gpu: Index of the GPU to decode on (default: the current CUDA device of torch at each decode, e.g., the device
            a training process selected with ``torch.cuda.set_device()``, else the first GPU; pass the GPU explicitly
            to decode on a fixed GPU whatever the current device is)
        output: The decoded images returned:

            - ``"rgb"`` (default): RGB images [H, W, 3] uint8, converted from the decoded YUV samples with the
              reference conversion (see ``color``), identical to the ones of any decoder producing the same YUV samples
            - ``"native-rgb"``: RGB images [H, W, 3] uint8 converted by NVDEC itself (BT.709, limited range;
              for reference: within one of ``"rgb"`` for such streams)
            - ``"nv12"``: the decoded NV12 images [H * 3/2, W] uint8 (the luma plane followed by the interleaved
              chroma plane, e.g., for custom conversions)
        color: YUV to RGB conversion options of ``"rgb"`` output (the stream's colour description with fallbacks /
            overrides, rounding and arithmetic, see :class:`YuvToRgb.Options`)
        device_output: Return frames in the GPU's memory (as torch tensors), instead of CPU memory (numpy arrays).
            ``"rgb"`` images are converted on the GPU (writing them to new tensors, decoders reuse a small pool of
            GPU surfaces for their decoded images), other images are copied out of the pool.
    """

    def __init__(
        self,
        gpu: Optional[int] = None,
        output: Literal["rgb", "native-rgb", "nv12"] = "rgb",
        color: YuvToRgb.Options = YuvToRgb.Options(),
        device_output: bool = False,
    ) -> None:
        if output not in ("rgb", "native-rgb", "nv12"):
            raise ValueError(f"Invalid output {output!r}")
        self._requested_gpu = gpu
        self._output = output
        self._color = color
        self._device_output = device_output
        # Decoder sessions per (GPU, codec, resolution): NVDEC sessions are limited to the resolution of their first
        # stream, so streams of other resolutions (e.g., of other cameras) decode in sessions of their own. The lock
        # serializes their use (decoders are stateful)
        self._sessions: Dict[Tuple[int, VideoEncoding.Codec, int, int], _DecoderSession] = {}
        self._caps_cache: Dict[Tuple[int, VideoEncoding.Codec, int], Dict[str, int]] = {}
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"PyNvVideoCodecDecoder(gpu={self._requested_gpu}, output={self._output!r}, "
            f"device_output={self._device_output})"
        )

    @property
    def _gpu(self) -> int:
        """The GPU to decode on (the requested GPU, else the current CUDA device)"""
        # (checked first: querying the current CUDA device fails with errors of torch in such processes)
        _check_cuda_process()
        return self._requested_gpu if self._requested_gpu is not None else _current_cuda_device()

    @property
    def device(self) -> Device:
        return Device("cuda", self._gpu) if self._device_output else Device.CPU

    def supports(self, encoding: VideoEncoding) -> bool:
        # (8-bit 4:2:0 only: decoded images are handled as 8-bit NV12 / RGB)
        if (
            encoding.codec not in _CODECS
            or encoding.chroma_format is not VideoEncoding.ChromaFormat.YUV420
            or encoding.bit_depth != 8
        ):
            return False
        caps = self._caps(encoding.codec, encoding.bit_depth)
        return bool(caps.get("supported")) and (
            caps["width_min"] <= encoding.width <= caps["width_max"]
            and caps["height_min"] <= encoding.height <= caps["height_max"]
        )

    def _caps(self, codec: VideoEncoding.Codec, bit_depth: int) -> Dict[str, int]:
        """The NVDEC capabilities of the GPU for 4:2:0 video of a codec and bit depth (cached)"""
        gpu = self._gpu
        key = (gpu, codec, bit_depth)
        caps = self._caps_cache.get(key)
        if caps is None:
            _check_cuda_process()
            caps = self._caps_cache[key] = dict(
                nvc.GetDecoderCaps(gpuid=gpu, codec=getattr(nvc.cudaVideoCodec, _CODECS[codec]), bitdepth=bit_depth)
            )
            _mark_cuda_initialized()
        return caps

    def _session(self, key: Tuple[int, VideoEncoding.Codec, int, int]) -> _DecoderSession:
        _check_cuda_process()
        session = self._sessions.get(key)
        if session is None:
            gpu, codec, _, _ = key
            session = self._sessions[key] = nvc.CreateDecoder(
                gpuid=gpu,
                codec=getattr(nvc.cudaVideoCodec, _CODECS[codec]),
                usedevicememory=self._device_output,
                outputColorType=nvc.OutputColorType.RGB if self._output == "native-rgb" else nvc.OutputColorType.NATIVE,
            )
            _mark_cuda_initialized()
        return session

    def _image(self, frame: _NvcDecodedFrame, encoding: VideoEncoding, conversion: Optional[YuvToRgb]) -> DLPackArray:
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
                return conversion.nv12(device_samples, arithmetic=self._color.arithmetic)
            # (copies the image out of the decoder's pool of surfaces)
            return device_samples.clone()
        host_samples = np.from_dlpack(frame).reshape(shape)
        if conversion is not None:
            return conversion.nv12(host_samples, arithmetic=self._color.arithmetic)
        return host_samples.copy()

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        conversion = self._color.resolve(clip.encoding.color) if self._output == "rgb" else None
        encoding = clip.encoding
        key = (self._gpu, encoding.codec, encoding.width, encoding.height)
        with self._lock:
            try:
                decoded = self._decode_clip(self._session(key), clip, conversion)
            except BaseException:
                # (a failed decode leaves the session with the state of the clip, e.g., buffered frames which a later
                # clip would return: it is replaced by a new session)
                self._sessions.pop(key, None)
                raise
        # (the session returns frames in display order, identified by the display rank of their packet: they are
        # returned in the order of the wanted frame indices)
        if missing := [frame_index for frame_index in clip.wanted_frame_indices if frame_index not in decoded]:
            raise RuntimeError(f"NVDEC didn't return the wanted frames {missing} of the clip")
        return [decoded[frame_index] for frame_index in clip.wanted_frame_indices]

    def _decode_clip(
        self, session: _DecoderSession, clip: EncodedVideoClip, conversion: Optional[YuvToRgb]
    ) -> Dict[int, DLPackArray]:
        """Decodes a clip in a session, returning the wanted frames by frame index"""
        wanted = set(clip.wanted_frame_indices)
        # (the frame index of each packet's display rank: -1 for decode-only packets)
        frame_indices = {display_rank: frame_index for frame_index, display_rank, _ in clip.packets}
        out: Dict[int, DLPackArray] = {}

        def take(frames: List[_NvcDecodedFrame]) -> None:
            for frame in frames:
                frame_index = frame_indices.get(frame.getPTS(), -1)
                if frame_index in wanted:
                    out[frame_index] = self._image(frame, clip.encoding, conversion)

        # The buffers of the packets need to stay alive while the decoder may reference them
        buffers: List[np.ndarray] = []
        for _, display_rank, data in clip.packets:
            buffer = np.frombuffer(data, dtype=np.uint8)
            buffers.append(buffer)
            packet = nvc.PacketData()
            packet.bsl_data = buffer.ctypes.data
            packet.bsl = buffer.size
            # (the packet's display rank as its presentation timestamp: NVDEC outputs images in display order, and
            # assigns them the timestamps it was given in increasing order, not the timestamp of their own packet.
            # Display ranks increase in display order, also of decode-only packets, so each image gets the timestamp
            # of its packet; frame indices don't, as decode-only packets carry -1)
            packet.pts = display_rank
            take(session.Decode(packet))
        # Flush the frames buffered for reordering (the session is reusable for the next clip)
        end_of_stream = nvc.PacketData()
        end_of_stream.bsl_data = 0
        end_of_stream.bsl = 0
        end_of_stream.decode_flag = int(nvc.VideoPacketFlag.ENDOFSTREAM)
        take(session.Decode(end_of_stream))
        return out


video_decoders.register("pynvvideocodec", PyNvVideoCodecDecoder)
