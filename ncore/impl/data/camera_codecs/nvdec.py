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

"""NVIDIA's video codec library PyNvVideoCodec (installed with the ``nvdec`` extra of the package, imported on use):
the built-in NVDEC video decoder (decodes on NVIDIA GPUs), and the demuxing of container files to the packets video
cameras store (no GPU needed)"""

from __future__ import annotations

import ctypes
import functools
import importlib
import os
import threading

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from upath import UPath

from ncore.impl.data.camera_codecs.cuda import FORK_GUARD
from ncore.impl.data.camera_codecs.support import DecoderSupport
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.util import local_file_path


def _import_pynvvideocodec(user: str) -> Any:
    """Imports PyNvVideoCodec (a native module without type stubs), raising ImportError naming the extra installing it"""
    try:
        return importlib.import_module("PyNvVideoCodec")
    except ImportError as error:
        raise ImportError(f"{user} requires PyNvVideoCodec: pip install nvidia-ncore[nvdec]") from error


class PyNvVideoCodecDecoder(VideoDecoder):
    """Decodes video clips with NVDEC to RGB images [H, W, 3] uint8 (the built-in video decoder, see
    :ref:`video_cameras`).

    Raises ImportError without the ``nvdec`` extra (``pip install nvidia-ncore[nvdec]``), RuntimeError without CUDA
    (e.g., CPU-only torch). Picklable (e.g., to spawned data loader workers): unpickled decoders start new NVDEC
    sessions.

    Decodes of concurrent threads run concurrently, each in an NVDEC session of its own (created on demand, reused):
    up to ``max_sessions`` per GPU and video resolution, further decodes wait for a free session. Each session holds a
    small pool of decoded surfaces in GPU memory (about 10 frames), and the GPU's NVDEC engines are shared by all of
    them: more sessions than the threads decoding concurrently don't help.

    Args:
        gpu: The GPU to decode on (None: the current CUDA device at each decode)
        device_output: Return images in GPU memory (torch tensors) instead of CPU memory (numpy arrays)
        conversion: The YUV to RGB conversion of the decoded images (None: the default conversion)
        max_sessions: The maximum number of concurrent decodes (NVDEC sessions) per GPU and stream format. Sessions
            are kept for reuse as long as the decoder lives (each holding GPU memory of its decode surfaces).
    """

    #: The NVDEC sessions of a GPU and stream format (codec, chroma format, bit depth, resolution): sessions can't
    #: switch these (NvDecoder reconfigures resolutions within limits only, bit depths not at all)
    _SessionKey = Tuple[int, VideoEncoding.Codec, VideoEncoding.ChromaFormat, int, int, int]

    def __init__(
        self,
        *,
        gpu: Optional[int] = None,
        device_output: bool = False,
        conversion: Optional[YuvToRgb] = None,
        max_sessions: int = 8,
    ) -> None:
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be positive, got {max_sessions}")
        self._gpu = gpu
        self._device_output = device_output
        self._conversion = conversion or YuvToRgb()
        self._max_sessions = max_sessions
        self._setup()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The NVDEC video decoder requires CUDA (a GPU and torch with CUDA support)")

    def _setup(self) -> None:
        self._pynvvideocodec = _import_pynvvideocodec("The NVDEC video decoder")
        # NVDEC sessions are limited to the format of their first stream: pools of sessions per GPU and stream format,
        # of idle sessions and a semaphore bounding the sessions in use; the lock guards the pools only. Sessions live
        # as long as the decoder (up to max_sessions per pool, each holding GPU memory of its decode surfaces).
        self._sessions: Dict[PyNvVideoCodecDecoder._SessionKey, List[Any]] = {}
        self._slots: Dict[PyNvVideoCodecDecoder._SessionKey, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()
        # The NVDEC capabilities of GPUs by GPU, codec and bit depth, queried once
        self._caps: Dict[Tuple[int, VideoEncoding.Codec, int], Dict[str, int]] = {}

    def __getstate__(self) -> Dict[str, Any]:
        state = ("_gpu", "_device_output", "_conversion", "_max_sessions")
        return {name: self.__dict__[name] for name in state}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._setup()

    def __repr__(self) -> str:
        return f"PyNvVideoCodecDecoder(gpu={self._gpu}, device_output={self._device_output})"

    def supports(self, encoding: VideoEncoding) -> DecoderSupport:
        """Returns whether the decoder decodes videos of the encoding on its GPU, else why not. Its YUV to RGB
        conversion takes 4:2:0 video of 8 to 12 bits, and the GPU's NVDEC states the codecs, bit depths and resolutions
        it decodes (e.g., GPUs decoding 10-bit HEVC and AV1, but not 10-bit H.264)."""
        reason = self._why_unsupported(encoding)
        return DecoderSupport.yes() if reason is None else DecoderSupport.no(reason)

    def _why_unsupported(self, encoding: VideoEncoding) -> Optional[str]:
        if encoding.chroma_format is not VideoEncoding.ChromaFormat.YUV420 or encoding.bit_depth not in (8, 10, 12):
            return "only yuv420 video of 8, 10 or 12 bits"
        import torch

        gpu = torch.cuda.current_device() if self._gpu is None else self._gpu
        key = (gpu, encoding.codec, encoding.bit_depth)
        with self._lock:
            caps = self._caps.get(key)
        if caps is None:
            caps = self._pynvvideocodec.GetDecoderCaps(
                gpuid=gpu,
                codec=getattr(self._pynvvideocodec.cudaVideoCodec, encoding.codec.name),
                bitdepth=encoding.bit_depth,
            )
            with self._lock:
                self._caps[key] = caps
        if not caps["supported"]:
            return f"NVDEC of GPU {gpu} doesn't decode {encoding.bit_depth}-bit {encoding.codec.value} video"
        if not (
            caps["width_min"] <= encoding.width <= caps["width_max"]
            and caps["height_min"] <= encoding.height <= caps["height_max"]
            and (encoding.width + 15) // 16 * ((encoding.height + 15) // 16) <= caps["mb_num_max"]
        ):
            return (
                f"NVDEC of GPU {gpu} decodes {encoding.codec.value} video of {caps['width_min']}x{caps['height_min']} "
                f"to {caps['width_max']}x{caps['height_max']}, not {encoding.width}x{encoding.height}"
            )
        return None

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        import torch

        FORK_GUARD.check_not_forked()
        encoding = clip.encoding
        gpu = torch.cuda.current_device() if self._gpu is None else self._gpu
        key = (gpu, encoding.codec, encoding.chroma_format, encoding.bit_depth, encoding.width, encoding.height)
        with self._lock:
            slots = self._slots.setdefault(key, threading.BoundedSemaphore(self._max_sessions))
            idle_sessions = self._sessions.setdefault(key, [])
        with slots:
            with self._lock:
                session = idle_sessions.pop() if idle_sessions else None
            if session is None:
                session = self._pynvvideocodec.CreateDecoder(
                    gpuid=gpu,
                    codec=getattr(self._pynvvideocodec.cudaVideoCodec, encoding.codec.name),
                    usedevicememory=True,
                    outputColorType=self._pynvvideocodec.OutputColorType.NATIVE,
                )
                FORK_GUARD.mark_cuda_used()
            # A failed decode leaves state of the clip in its session (e.g., buffered frames): the session is dropped
            images = self._decode(session, clip)
            with self._lock:
                idle_sessions.append(session)
        if missing := [frame for frame in clip.wanted_frame_indices if frame not in images]:
            raise RuntimeError(f"NVDEC didn't return the wanted frames {missing} of the clip")
        return [images[frame] for frame in clip.wanted_frame_indices]

    def _decode(self, session: Any, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
        """Decodes the wanted frames of a clip in a session, returning their RGB images by frame index.

        Packets are fed with their display ranks as timestamps: NVDEC outputs images in display order and assigns
        them the timestamps it was given in increasing order, so the ranks (unique and increasing in display order,
        also of decode-only packets) identify the images, while frame indices (-1 of decode-only packets) wouldn't.

        Decoding stops early, once the wanted images are out or once the packets of all frames displayed up to the
        last wanted one are fed: the flush at the end then outputs exactly the frames fed so far, keeping the
        timestamps right, and the rest of the clip isn't decoded.
        """
        wanted = set(clip.wanted_frame_indices)
        frame_of_rank = {packet.display_rank: packet.frame_index for packet in clip.packets}
        images: Dict[int, DLPackArray] = {}

        def convert_wanted(frames: List[Any]) -> None:
            for frame in frames:
                frame_index = frame_of_rank.get(frame.getPTS(), -1)
                if frame_index in wanted:
                    images[frame_index] = self._rgb(frame, clip.encoding)

        last_wanted_rank = max(packet.display_rank for packet in clip.packets if packet.frame_index in wanted)
        ranks_to_feed = {packet.display_rank for packet in clip.packets if packet.display_rank <= last_wanted_rank}
        buffers = []  # the packet buffers stay alive while the decoder may read them
        for index, (_, rank, data) in enumerate(clip.packets):
            buffer = np.frombuffer(clip.codec_config + data if index == 0 else data, dtype=np.uint8)
            buffers.append(buffer)
            packet = self._pynvvideocodec.PacketData()
            packet.bsl_data, packet.bsl, packet.pts = buffer.ctypes.data, buffer.size, rank
            convert_wanted(session.Decode(packet))
            ranks_to_feed.discard(rank)
            if not ranks_to_feed or len(images) == len(wanted):
                break
        end_of_stream = self._pynvvideocodec.PacketData()
        end_of_stream.bsl_data, end_of_stream.bsl = 0, 0
        end_of_stream.decode_flag = int(self._pynvvideocodec.VideoPacketFlag.ENDOFSTREAM)
        convert_wanted(session.Decode(end_of_stream))
        return images

    def _rgb(self, frame: Any, encoding: VideoEncoding) -> DLPackArray:
        """Returns the RGB image of a decoded frame: NV12 of 8-bit video, P016 (16-bit samples, MSB-aligned) of video of more
        bits (a new array: the decoder reuses its surfaces)"""
        import torch

        samples = torch.from_dlpack(frame)
        if samples.element_size() == 2 and samples.stride(1) != 1:
            # PyNvVideoCodec <= 3.0 exports P016 frames with byte strides as element strides: the samples are
            # contiguous rows nevertheless
            samples = torch.as_strided(samples, samples.shape, (samples.stride(0), 1))
        shape = (encoding.height * 3 // 2, encoding.width)
        if samples.numel() != shape[0] * shape[1]:  # e.g., the base layer of scalable AV1
            raise RuntimeError(
                f"NVDEC returned images of {samples.shape[-1]} x {samples.shape[0] * 2 // 3} samples for the "
                f"{encoding.width}x{encoding.height} video (scalable video isn't supported)"
            )
        if encoding.bit_depth == 8:
            rgb = self._conversion.nv12(samples.reshape(shape), encoding.color)
        else:
            rgb = self._conversion.p016(samples.reshape(shape), encoding.bit_depth, encoding.color)
        return rgb if self._device_output else rgb.cpu().numpy()


class DemuxedVideo:
    """The video stream of a container file (e.g., MP4), as video cameras store it, without re-encoding (see
    :meth:`create`).

    Reads the container once for the encoding and the display order of the frames (stable ranks of the presentation
    timestamps), and once per :meth:`packets` streaming the packets.
    """

    #: The codecs of PyNvVideoCodec's codec ids (cudaVideoCodec member names)
    _CODECS = {"H264": VideoEncoding.Codec.H264, "HEVC": VideoEncoding.Codec.HEVC, "AV1": VideoEncoding.Codec.AV1}
    #: FFmpeg's timestamp of packets without one (AV_NOPTS_VALUE)
    _AV_NOPTS_VALUE = -(2**63)

    @classmethod
    def create(cls, path: Union[str, os.PathLike, UPath]) -> DemuxedVideo:
        """Returns the demuxed video stream of a container file, demuxed with PyNvVideoCodec's demuxer, which needs no
        GPU (raises ImportError without the ``nvdec`` extra).

        Args:
            path: The container file: a local file (str, ``pathlib`` or local ``UPath`` path)

        .. code-block:: python

            video = DemuxedVideo.create("camera_front.mp4")
            frames = (
                VideoCameraSensorComponent.Writer.Frame(packet, timestamps_of_rank(packet.display_rank))
                for packet in video.packets()
            )
            writer.store_video(video.encoding, video.codec_config, frames)

        Raises ValueError for remote paths, streams of other codecs, without packets, or with packets without
        presentation timestamps (their display order is unknown).
        """
        return cls(local_file_path(path))

    def __init__(self, path: str) -> None:
        """Demuxes a local file (see :meth:`create`)"""
        self._pynvvideocodec = _import_pynvvideocodec("Demuxing videos")
        self._path = path
        # One pass over the container for the codec, the first packet and the presentation timestamps
        demuxer = self._pynvvideocodec.CreateDemuxer(path)
        codec_id = demuxer.GetNvCodecId()
        codec = DemuxedVideo._CODECS.get(str(codec_id).split(".")[-1])
        if codec is None:
            raise ValueError(f"Unsupported video codec {codec_id} of {path}")
        first: Optional[bytes] = None
        pts: List[int] = []
        for data, _, timestamp in self._demux(demuxer):
            first = data() if first is None else first
            pts.append(timestamp)
        # Closes the file (PyNvVideoCodec's demuxers have no close())
        del demuxer
        if first is None:
            raise ValueError(f"No video packets in {path}")
        #: Parameter sets (H.264 / HEVC, Annex B) / sequence header (AV1), split off the first packet
        self.codec_config: bytes
        self.codec_config, self._first_packet = VideoEncoding.split_codec_config(codec, first)
        #: The encoding the codec configuration states (PyNvVideoCodec's demuxer reports 8 bits also of 10-bit streams)
        self.encoding = VideoEncoding.parse(codec, self.codec_config)
        #: The display rank of each packet, in decode order
        self.display_ranks = np.empty(len(pts), dtype=np.int64)
        self.display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))

    @property
    def packet_count(self) -> int:
        """Returns the number of packets of the video (its frames, and decode-only packets)"""
        return len(self.display_ranks)

    def packets(self) -> Iterator[VideoPacket]:
        """Returns the packets of the video in decode order, with their display ranks (read lazily: one packet in
        memory)"""
        for index, (data, is_keyframe, _) in enumerate(self._demux(self._pynvvideocodec.CreateDemuxer(self._path))):
            packet_data = self._first_packet if index == 0 else data()
            yield VideoPacket(packet_data, is_keyframe, int(self.display_ranks[index]))

    def _demux(self, demuxer: Any) -> Iterator[Tuple[Callable[[], bytes], bool, int]]:
        """Returns the (data getter, is keyframe, presentation timestamp) of the packets of a demuxer of the container,
        in decode order (the data is valid until the next packet)"""
        for index, packet in enumerate(packet for packet in demuxer if packet.bsl):
            if packet.pts is None or int(packet.pts) == DemuxedVideo._AV_NOPTS_VALUE:
                raise ValueError(
                    f"Video packet {index} of {self._path} has no presentation timestamp: the display order of its "
                    "frames is unknown (remux the video into a container storing timestamps, e.g., MP4)"
                )
            # Bound now, not when called (the loop's packet changes)
            yield functools.partial(ctypes.string_at, packet.bsl_data, packet.bsl), bool(packet.key), int(packet.pts)
