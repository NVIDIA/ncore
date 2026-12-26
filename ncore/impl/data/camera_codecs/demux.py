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

"""Demuxing of container files to encoded videos (:meth:`EncodedVideo.create`): with PyNvVideoCodec's demuxer (the
``nvdec`` extra, no GPU needed) if installed, else with PyAV (the ``pyav`` extra). Both give the same packets byte for
byte: H.264 / HEVC as Annex B (the parameter sets of MP4 / MKV prepended to the first packet), AV1 as OBUs."""

from __future__ import annotations

import ctypes
import functools
import os

from typing import Any, Callable, Iterator, List, Optional, Tuple

import numpy as np

from ncore.impl.common.optional_deps import NVDEC, PYAV, OptionalDependencyError
from ncore.impl.common.support import Support
from ncore.impl.data.camera_codecs.video import EncodedVideo, VideoEncoding, VideoPacket


#: A demuxed packet: a getter of its data (valid until the next packet), whether it is a keyframe, its presentation
#: timestamp (None if it has none)
_Packet = Tuple[Callable[[], bytes], bool, Optional[int]]


def demux_file(path: str) -> EncodedVideo:
    """The encoded video of a local container file (see :meth:`EncodedVideo.create`): with PyNvVideoCodec's demuxer if
    it is usable, else with PyAV's"""
    if nv_demuxer := _NvDemuxer.availability():
        return _DemuxedFile(path, _NvDemuxer()).video()
    if PYAV.available():
        return _DemuxedFile(path, _PyAvDemuxer()).video()
    raise OptionalDependencyError(
        f"Demuxing videos requires PyNvVideoCodec or PyAV: pip install nvidia-ncore[nvdec] or nvidia-ncore[pyav] "
        f"({nv_demuxer.reason}; {PYAV.available().reason})",
        name=PYAV.module_name,
    )


class _NvDemuxer:
    """PyNvVideoCodec's demuxer"""

    @staticmethod
    def availability() -> Support:
        """Whether PyNvVideoCodec's demuxer is usable: the module imports (e.g., not without the NVIDIA driver, whose
        libraries it loads on import) and has the demuxer (builds of it may leave it out)"""
        if not (available := NVDEC.available()):
            return available
        if not hasattr(NVDEC.module(), "CreateDemuxer"):
            return Support.no("the installed PyNvVideoCodec has no demuxer (CreateDemuxer)")
        return Support.yes()

    #: The codecs of PyNvVideoCodec's codec ids (cudaVideoCodec member names)
    _CODECS = {"H264": VideoEncoding.Codec.H264, "HEVC": VideoEncoding.Codec.HEVC, "AV1": VideoEncoding.Codec.AV1}
    #: FFmpeg's timestamp of packets without one (AV_NOPTS_VALUE)
    _AV_NOPTS_VALUE = -(2**63)

    def codec(self, path: str) -> Tuple[Optional[VideoEncoding.Codec], str]:
        codec_id = NVDEC.module().CreateDemuxer(path).GetNvCodecId()
        return _NvDemuxer._CODECS.get(str(codec_id).split(".")[-1]), str(codec_id)

    def packets(self, path: str) -> Iterator[_Packet]:
        for packet in NVDEC.module().CreateDemuxer(path):
            if not packet.bsl:
                continue
            pts = None if packet.pts is None or int(packet.pts) == _NvDemuxer._AV_NOPTS_VALUE else int(packet.pts)
            # Bound now, not when called (the loop's packet changes)
            yield functools.partial(ctypes.string_at, packet.bsl_data, packet.bsl), bool(packet.key), pts


class _PyAvDemuxer:
    """PyAV's demuxer, with FFmpeg's bitstream filters to Annex B (H.264 / HEVC), as PyNvVideoCodec's demuxer"""

    #: The codecs of FFmpeg's codec names
    _CODECS = {"h264": VideoEncoding.Codec.H264, "hevc": VideoEncoding.Codec.HEVC, "av1": VideoEncoding.Codec.AV1}

    def _codec(self, stream: Any) -> Tuple[Optional[VideoEncoding.Codec], str]:
        import av

        codec_id = stream.codec_context.codec.id
        for name, codec in _PyAvDemuxer._CODECS.items():
            if av.codec.Codec(name, "r").id == codec_id:
                return codec, name
        return None, stream.codec_context.codec.name

    def codec(self, path: str) -> Tuple[Optional[VideoEncoding.Codec], str]:
        import av

        with av.open(path) as container:
            return self._codec(container.streams.video[0])

    def packets(self, path: str) -> Iterator[_Packet]:
        import av
        import av.bitstream

        with av.open(path) as container:
            stream = container.streams.video[0]
            codec, _ = self._codec(stream)
            filters = {VideoEncoding.Codec.H264: "h264_mp4toannexb", VideoEncoding.Codec.HEVC: "hevc_mp4toannexb"}
            name = filters.get(codec) if codec is not None else None
            annex_b = av.bitstream.BitStreamFilterContext(name, stream) if name is not None else None
            # (the mp4toannexb filters convert packet by packet: nothing to flush)
            for packet in container.demux(stream):
                if packet.size == 0:
                    continue
                for filtered in annex_b.filter(packet) if annex_b is not None else [packet]:
                    yield _PyAvDemuxer._packet(filtered)

    @staticmethod
    def _packet(packet: Any) -> _Packet:
        data = bytes(packet)
        return (lambda: data), bool(packet.is_keyframe), None if packet.pts is None else int(packet.pts)


class _DemuxedFile:
    """A container file demuxed by a demuxer: read once for the encoding and the display order, and once per pass over
    the packets. The file must stay unchanged until the video is stored (its size and modification time are checked)."""

    def __init__(self, path: str, demuxer: Any) -> None:
        self._path, self._demuxer = path, demuxer

    def _identity(self) -> Tuple[int, int, int]:
        status = os.stat(self._path)
        return status.st_size, status.st_mtime_ns, status.st_ino

    def video(self) -> EncodedVideo:
        self._file = self._identity()
        # One pass over the container for the codec, the first packet and the presentation timestamps
        codec, codec_name = self._demuxer.codec(self._path)
        if codec is None:
            raise ValueError(f"Unsupported video codec {codec_name} of {self._path}")
        first: Optional[bytes] = None
        pts: List[int] = []
        for data, _, timestamp in self._checked(self._demuxer.packets(self._path)):
            first = data() if first is None else first
            pts.append(timestamp)
        if first is None:
            raise ValueError(f"No video packets in {self._path}")
        codec_config, self._first_packet = VideoEncoding._split_codec_config(codec, first)
        # The encoding the codec configuration states (demuxers may report 8 bits also of 10-bit streams)
        encoding = VideoEncoding.parse(codec, codec_config)
        self._display_ranks = display_ranks = np.empty(len(pts), dtype=np.int64)
        display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))
        return EncodedVideo(encoding, codec_config, self._packets, len(pts))

    def _packets(self) -> Iterator[VideoPacket]:
        if self._identity() != self._file:
            raise ValueError(
                f"{self._path} changed since EncodedVideo.create (size / modification time): re-create the video (and "
                "keep the files of encoded videos unchanged until they are stored, e.g., at unique paths)"
            )
        count, read = len(self._display_ranks), 0
        for data, is_keyframe, _ in self._checked(self._demuxer.packets(self._path)):
            if read == count:
                read += 1
                break
            packet_data = self._first_packet if read == 0 else data()
            yield VideoPacket(packet_data, is_keyframe, int(self._display_ranks[read]))
            read += 1
        if read != count:
            raise ValueError(f"{self._path} changed since EncodedVideo.create (its number of packets): re-create it")

    def _checked(self, packets: Iterator[_Packet]) -> Iterator[Tuple[Callable[[], bytes], bool, int]]:
        """The packets, ValueError for packets without presentation timestamps"""
        for index, (data, is_keyframe, timestamp) in enumerate(packets):
            if timestamp is None:
                raise ValueError(
                    f"Video packet {index} of {self._path} has no presentation timestamp: the display order of its "
                    "frames is unknown (remux the video into a container storing timestamps, e.g., MP4)"
                )
            yield data, is_keyframe, timestamp
