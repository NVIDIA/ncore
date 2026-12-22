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
import os
import threading

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from upath import UPath

from ncore.impl.common.optional_deps import NVDEC, TORCH
from ncore.impl.data.camera_codecs.cuda import FORK_GUARD
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.yuv import YuvToRgb, rgb8_support
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.util import local_file_path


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
        TORCH.require("The NVDEC video decoder")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("The NVDEC video decoder requires CUDA (a GPU and torch with CUDA support)")

    def _setup(self) -> None:
        NVDEC.require("The NVDEC video decoder")
        # NVDEC sessions are limited to the format of their first stream: pools of sessions per GPU and stream format,
        # of idle sessions and a semaphore bounding the sessions in use; the lock guards the pools only. Sessions live
        # as long as the decoder (up to max_sessions per pool, each holding GPU memory of its decode surfaces).
        self._sessions: Dict[PyNvVideoCodecDecoder._SessionKey, List[Any]] = {}
        self._slots: Dict[PyNvVideoCodecDecoder._SessionKey, threading.BoundedSemaphore] = {}
        self._lock = threading.Lock()
        # The NVDEC capabilities of GPUs by GPU, codec, chroma format and bit depth, queried once
        self._caps: Dict[Tuple[int, VideoEncoding.Codec, VideoEncoding.ChromaFormat, int], Dict[str, int]] = {}

    def __getstate__(self) -> Dict[str, Any]:
        state = ("_gpu", "_device_output", "_conversion", "_max_sessions")
        return {name: self.__dict__[name] for name in state}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._setup()

    def __repr__(self) -> str:
        return f"PyNvVideoCodecDecoder(gpu={self._gpu}, device_output={self._device_output})"

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether the decoder decodes videos of the encoding to the form on its GPU, else why not. Its YUV to
        RGB conversion (RGB8) takes 4:2:0 video of 8 to 12 bits of a YUV matrix; NATIVE takes monochrome, 4:2:0 and
        4:4:4 video of 8 to 12 bits. The GPU's NVDEC states the codecs, chroma formats, bit depths and resolutions it
        decodes (e.g., GPUs decoding 10-bit HEVC and AV1, but not 10-bit H.264, or no monochrome video)."""
        return self._support(encoding, form)

    #: The chroma formats of NATIVE images
    _NATIVE_CHROMA_FORMATS = (
        VideoEncoding.ChromaFormat.MONO,
        VideoEncoding.ChromaFormat.YUV420,
        VideoEncoding.ChromaFormat.YUV444,
    )
    #: PyNvVideoCodec's chroma formats (cudaVideoChromaFormat member names)
    _CHROMA_FORMATS = {
        VideoEncoding.ChromaFormat.MONO: "Monochrome",
        VideoEncoding.ChromaFormat.YUV420: "420",
        VideoEncoding.ChromaFormat.YUV444: "444",
    }

    @staticmethod
    def _form_support(encoding: VideoEncoding, form: ImageForm) -> DecoderSupport:
        """Whether the form takes videos of the encoding (before the GPU's capabilities)"""
        if form is ImageForm.RGB8:
            return rgb8_support(encoding)
        if form is not ImageForm.NATIVE:
            return DecoderSupport.no(f"no {form!r} form")
        if encoding.chroma_format not in PyNvVideoCodecDecoder._NATIVE_CHROMA_FORMATS or encoding.bit_depth not in (
            8,
            10,
            12,
        ):
            return DecoderSupport.no("only mono or yuv420 or yuv444 video of 8, 10 or 12 bits decodes to native")
        return DecoderSupport.yes()

    def _support(self, encoding: VideoEncoding, form: ImageForm) -> DecoderSupport:
        if not (support := PyNvVideoCodecDecoder._form_support(encoding, form)):
            return support
        TORCH.require("The NVDEC video decoder")
        import torch

        gpu = torch.cuda.current_device() if self._gpu is None else self._gpu
        key = (gpu, encoding.codec, encoding.chroma_format, encoding.bit_depth)
        with self._lock:
            caps = self._caps.get(key)
        if caps is None:
            module = NVDEC.module()
            caps = module.GetDecoderCaps(
                gpuid=gpu,
                codec=getattr(module.cudaVideoCodec, encoding.codec.name),
                chromaformat=module.cudaVideoChromaFormat.__members__[
                    PyNvVideoCodecDecoder._CHROMA_FORMATS[encoding.chroma_format]
                ],
                bitdepth=encoding.bit_depth,
            )
            with self._lock:
                self._caps[key] = caps
        if not caps["supported"]:
            chroma = (
                ""
                if encoding.chroma_format is VideoEncoding.ChromaFormat.YUV420
                else f"{encoding.chroma_format.value} "
            )
            return DecoderSupport.no(
                f"NVDEC of GPU {gpu} doesn't decode {encoding.bit_depth}-bit {chroma}{encoding.codec.value} video"
            )
        if not (
            caps["width_min"] <= encoding.width <= caps["width_max"]
            and caps["height_min"] <= encoding.height <= caps["height_max"]
            and (encoding.width + 15) // 16 * ((encoding.height + 15) // 16) <= caps["mb_num_max"]
        ):
            return DecoderSupport.no(
                f"NVDEC of GPU {gpu} decodes {encoding.codec.value} video of {caps['width_min']}x{caps['height_min']} "
                f"to {caps['width_max']}x{caps['height_max']}, not {encoding.width}x{encoding.height}"
            )
        return DecoderSupport.yes()

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        """Decodes the wanted frames of a clip in the form (see :meth:`VideoDecoder.decode_clip`)"""
        if not (support := PyNvVideoCodecDecoder._form_support(clip.encoding, form)):
            raise ValueError(
                f"PyNvVideoCodecDecoder doesn't decode {clip.encoding} video to {form!r}: {support.reason}"
            )
        TORCH.require("The NVDEC video decoder")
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
                session = NVDEC.module().CreateDecoder(
                    gpuid=gpu,
                    codec=getattr(NVDEC.module().cudaVideoCodec, encoding.codec.name),
                    usedevicememory=True,
                    outputColorType=NVDEC.module().OutputColorType.NATIVE,
                )
                FORK_GUARD.mark_cuda_used()
            # A failed decode leaves state of the clip in its session (e.g., buffered frames): the session is dropped
            images = self._decode(session, clip, form)
            with self._lock:
                idle_sessions.append(session)
        if missing := [frame for frame in clip.wanted_frame_indices if frame not in images]:
            raise RuntimeError(f"NVDEC didn't return the wanted frames {missing} of the clip")
        return [images[frame] for frame in clip.wanted_frame_indices]

    def _decode(self, session: Any, clip: EncodedVideoClip, form: ImageForm) -> Dict[int, DLPackArray]:
        """Decodes the wanted frames of a clip in a session, returning their images in the form by frame index.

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
                    samples = self._samples(frame, clip.encoding)
                    images[frame_index] = (
                        self._rgb(samples, clip.encoding)
                        if form is ImageForm.RGB8
                        else self._planes(samples, clip.encoding)
                    )

        last_wanted_rank = max(packet.display_rank for packet in clip.packets if packet.frame_index in wanted)
        ranks_to_feed = {packet.display_rank for packet in clip.packets if packet.display_rank <= last_wanted_rank}
        buffers = []  # the packet buffers stay alive while the decoder may read them
        for index, (_, rank, data) in enumerate(clip.packets):
            buffer = np.frombuffer(clip.codec_config + data if index == 0 else data, dtype=np.uint8)
            buffers.append(buffer)
            packet = NVDEC.module().PacketData()
            packet.bsl_data, packet.bsl, packet.pts = buffer.ctypes.data, buffer.size, rank
            convert_wanted(session.Decode(packet))
            ranks_to_feed.discard(rank)
            if not ranks_to_feed or len(images) == len(wanted):
                break
        end_of_stream = NVDEC.module().PacketData()
        end_of_stream.bsl_data, end_of_stream.bsl = 0, 0
        end_of_stream.decode_flag = int(NVDEC.module().VideoPacketFlag.ENDOFSTREAM)
        convert_wanted(session.Decode(end_of_stream))
        return images

    @staticmethod
    def _samples(frame: Any, encoding: VideoEncoding) -> Any:
        """Returns the samples of a decoded frame (a view of the decoder's surface, torch): NV12 / P016 of 4:2:0
        video, YUV444 / YUV444_16Bit (planar) of 4:4:4 video, [H * rows, W] (16-bit samples MSB-aligned)"""
        TORCH.require("The NVDEC video decoder")
        import torch

        samples = torch.from_dlpack(frame)
        if samples.element_size() == 2 and samples.stride(1) != 1:
            # PyNvVideoCodec < 3.0 exports 16-bit frames with byte strides as element strides: the column stride of
            # P016 frames, both strides of 4:4:4 frames (YUV444_16Bit). The samples are contiguous rows nevertheless.
            row_stride = samples.stride(0)
            if encoding.chroma_format is VideoEncoding.ChromaFormat.YUV444:
                row_stride //= 2
            samples = torch.as_strided(samples, samples.shape, (row_stride, 1))
        height, width = encoding.height, encoding.width
        # Monochrome video: luma only, or NV12-shaped surfaces with constant chroma (its layout depends on the GPU's
        # NVDEC, untested: no monochrome decoding on the GPUs of the tests)
        candidates = {
            VideoEncoding.ChromaFormat.YUV420: (height * 3 // 2,),
            VideoEncoding.ChromaFormat.YUV444: (height * 3,),
            VideoEncoding.ChromaFormat.MONO: (height, height * 3 // 2),
        }[encoding.chroma_format]
        rows = next((rows for rows in candidates if samples.numel() == rows * width), None)
        if rows is None:  # e.g., the base layer of scalable AV1
            raise RuntimeError(
                f"NVDEC returned images of {samples.shape[-1]} x {samples.numel() // samples.shape[-1] * 2 // 3} "
                f"samples for the {width}x{height} video (scalable video isn't supported)"
            )
        return samples.reshape(rows, width)

    def _rgb(self, samples: Any, encoding: VideoEncoding) -> DLPackArray:
        """Returns the RGB image of a 4:2:0 frame's samples (a new array: the decoder reuses its surfaces)"""
        if encoding.bit_depth == 8:
            rgb = self._conversion.nv12(samples, encoding.color)
        else:
            rgb = self._conversion.p016(samples, encoding.bit_depth, encoding.color)
        return rgb if self._device_output else rgb.cpu().numpy()

    def _planes(self, samples: Any, encoding: VideoEncoding) -> DLPackArray:
        """Returns the NATIVE image of a frame's samples (a new array: the decoder reuses its surfaces): [H, W, C] of
        the samples' bit depth (uint8; uint16 of more bits, shifted from MSB-aligned; device output of torch < 2.3,
        which has no uint16: int16 of the same values)"""
        TORCH.require("The NVDEC video decoder")
        import torch

        height = encoding.height
        planes = 3 if encoding.chroma_format is VideoEncoding.ChromaFormat.YUV444 else 1
        image = samples[: height * planes].reshape(planes, height, encoding.width).permute(1, 2, 0)
        if encoding.bit_depth == 8:
            image = image.to(torch.uint8, copy=True).contiguous()
        else:
            # 16-bit samples as int32 (torch < 2.3 has no uint16 arithmetic), shifted to their bit depth
            shifted = (image.to(torch.int32) & 0xFFFF) >> (16 - encoding.bit_depth)
            if not self._device_output:
                return shifted.cpu().numpy().astype(np.uint16)
            image = shifted.to(getattr(torch, "uint16", torch.int16)).contiguous()
        return image if self._device_output else image.cpu().numpy()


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
                CameraSensorComponent.VideoWriter.Frame(packet, timestamps_of_rank(packet.display_rank))
                for packet in video.packets()
            )
            writer.store_video(video.encoding, video.codec_config, frames)

        Raises ValueError for remote paths, streams of other codecs, without packets, or with packets without
        presentation timestamps (their display order is unknown).
        """
        return cls(local_file_path(path))

    def __init__(self, path: str) -> None:
        """Demuxes a local file (see :meth:`create`)"""
        NVDEC.require("Demuxing videos")
        self._path = path
        # One pass over the container for the codec, the first packet and the presentation timestamps
        demuxer = NVDEC.module().CreateDemuxer(path)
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
        for index, (data, is_keyframe, _) in enumerate(self._demux(NVDEC.module().CreateDemuxer(self._path))):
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
