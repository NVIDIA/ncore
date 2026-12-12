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

"""Pass-through of camera videos (e.g., MP4 files) to video cameras, without re-encoding.

PyNvVideoCodec's demuxer (which needs no GPU) returns the packets of H.264 / HEVC streams as Annex B byte streams and
the packets of AV1 streams as OBUs, the forms video cameras store.
"""

from __future__ import annotations

import ctypes
import itertools

from typing import Any, Callable, Generator, Iterator, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import PyNvVideoCodec

from ncore.data import JsonDocumentLike
from ncore.data.camera_codecs import VideoEncoding, VideoPacket


# (a native module without type stubs)
_nvc: Any = PyNvVideoCodec

#: FFmpeg's timestamp of packets without one (AV_NOPTS_VALUE)
_AV_NOPTS_VALUE = -(2**63)

_CODECS = {"H264": VideoEncoding.Codec.H264, "HEVC": VideoEncoding.Codec.HEVC, "AV1": VideoEncoding.Codec.AV1}
_CHROMA_FORMATS = {
    "Monochrome": VideoEncoding.ChromaFormat.MONO,
    "420": VideoEncoding.ChromaFormat.YUV420,
    "422": VideoEncoding.ChromaFormat.YUV422,
    "444": VideoEncoding.ChromaFormat.YUV444,
}
_START_CODE = b"\x00\x00\x01"
#: NAL unit types of the parameter sets (H.264: SPS, PPS; HEVC: VPS, SPS, PPS)
_PARAMETER_SETS = {VideoEncoding.Codec.H264: {7, 8}, VideoEncoding.Codec.HEVC: {32, 33, 34}}


def _nal_units(data: bytes) -> List[bytes]:
    """The NAL units of an Annex B byte stream, each with its start code (3 or 4 bytes)"""
    starts = []
    position = data.find(_START_CODE)
    while position >= 0:
        starts.append(position - 1 if position > 0 and data[position - 1] == 0 else position)
        position = data.find(_START_CODE, position + len(_START_CODE))
    if not starts or starts[0] != 0:
        raise ValueError("The packet is not an Annex B byte stream")
    return [data[start:end] for start, end in zip(starts, [*starts[1:], len(data)])]


def _nal_unit_type(codec: VideoEncoding.Codec, nal_unit: bytes) -> int:
    header = nal_unit[nal_unit.find(_START_CODE) + len(_START_CODE) :][:1]
    if not header:
        raise ValueError("Empty NAL unit")
    return header[0] & 0x1F if codec is VideoEncoding.Codec.H264 else (header[0] >> 1) & 0x3F


def _split_codec_config(codec: VideoEncoding.Codec, data: bytes) -> Tuple[bytes, bytes]:
    """Splits the first packet of a stream into (codec configuration, packet).

    H.264 / HEVC: the parameter sets wherever they are in the packet (encoders commonly place access unit delimiters
    or SEI units first, which stay in the packet in order). AV1: the sequence header OBU (the packet stays complete).
    """
    if codec is VideoEncoding.Codec.AV1:
        offset = 0
        while offset < len(data):
            header = data[offset]
            if not header & 0x2:
                raise ValueError("AV1 OBUs without size fields are not supported")
            size, end, shift = 0, offset + 1 + (header >> 2 & 1), 0
            while True:  # (leb128 size)
                size |= (data[end] & 0x7F) << shift
                end, shift = end + 1, shift + 7
                if not data[end - 1] & 0x80:
                    break
            if (header >> 3) & 0xF == 1:
                return data[offset : end + size], data
            offset = end + size
        raise ValueError("The first packet of the av1 stream has no sequence header")
    config, packet = [], []
    for nal_unit in _nal_units(data):
        (config if _nal_unit_type(codec, nal_unit) in _PARAMETER_SETS[codec] else packet).append(nal_unit)
    if not config:
        raise ValueError(f"The first packet of the {codec.value} stream has no parameter sets")
    return b"".join(config), b"".join(packet)


def _packets(path: str) -> Iterator[Tuple[Callable[[], bytes], bool, int]]:
    """The (data getter, is keyframe, presentation timestamp) of the video packets of a container file, in decode
    order (the data is valid until the next packet)"""
    for index, packet in enumerate(packet for packet in _nvc.CreateDemuxer(path) if packet.bsl):
        if packet.pts is None or int(packet.pts) == _AV_NOPTS_VALUE:
            raise ValueError(
                f"Video packet {index} of {path} has no presentation timestamp: the display order of its frames is "
                "unknown (remux the video into a container storing timestamps, e.g., MP4)"
            )
        yield lambda: ctypes.string_at(packet.bsl_data, packet.bsl), bool(packet.key), int(packet.pts)


class PassthroughVideo:
    """The video stream of a container file, as packets for :meth:`VideoCameraSensorComponent.Writer.store_video`.

    Reads the container twice: once for the encoding and the display order of the frames (stable ranks of the
    presentation timestamps), once streaming the packets.
    """

    def __init__(self, path: str) -> None:
        self._path = str(path)
        demuxer = _nvc.CreateDemuxer(self._path)
        codec = _CODECS.get(str(demuxer.GetNvCodecId()).split(".")[-1])
        if codec is None:
            raise ValueError(f"Unsupported video codec {demuxer.GetNvCodecId()} of {path}")
        first: Optional[bytes] = None
        pts: List[int] = []
        for data, _, timestamp in _packets(self._path):
            first = data() if first is None else first
            pts.append(timestamp)
        if first is None:
            raise ValueError(f"No video packets in {path}")
        self.codec_config, self._first_packet = _split_codec_config(codec, first)
        self.encoding = VideoEncoding(
            codec,
            int(demuxer.Width()),
            int(demuxer.Height()),
            _CHROMA_FORMATS[str(demuxer.ChromaFormat()).split(".")[-1]],
            int(demuxer.BitDepth()),
            VideoEncoding.Color.parse(codec, self.codec_config),
        )
        #: The display rank of each packet, in decode order
        self.display_ranks = np.empty(len(pts), dtype=np.int64)
        self.display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))

    @property
    def frame_count(self) -> int:
        return len(self.display_ranks)

    def packets(
        self,
        frame_timestamps_us: Callable[[int], Optional[npt.NDArray[np.uint64]]],
        frame_meta_data: Optional[Callable[[int], JsonDocumentLike]] = None,
    ) -> Iterator[VideoPacket]:
        """The packets of the video in decode order (read lazily), with the frame timestamps / generic meta-data of
        their frames given by display rank (timestamps None: decode-only packet)"""
        for index, (data, is_keyframe, _) in enumerate(_packets(self._path)):
            rank = int(self.display_ranks[index])
            yield VideoPacket(
                self._first_packet if index == 0 else data(),
                is_keyframe,
                rank,
                frame_timestamps_us(rank),
                generic_meta_data=frame_meta_data(rank) if frame_meta_data else None,
            )


def decode_rgb_images(path: str, gpu: int = 0) -> Generator[npt.NDArray[np.uint8], None, None]:
    """Decodes the video stream of a container file with NVDEC to RGB images [H, W, 3] uint8 in CPU memory, in display
    order (packet by packet: the ``SimpleDecoder`` indexing of PyNvVideoCodec 2.2.x returns B-frame images out of
    place, and installs from pip aren't pinned to 2.1)"""
    demuxer = _nvc.CreateDemuxer(str(path))
    decoder = _nvc.CreateDecoder(
        gpuid=gpu,
        codec=demuxer.GetNvCodecId(),
        usedevicememory=False,
        outputColorType=_nvc.OutputColorType.RGB,
    )
    # (an empty packet flushes the images held back for reordering)
    for packet in itertools.chain(demuxer, [_nvc.PacketData()]):
        for image in decoder.Decode(packet):
            # (copied: the decoder reuses its output surfaces)
            yield np.array(np.from_dlpack(image))
