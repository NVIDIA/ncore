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

"""Pass-through conversion of camera videos (MP4 etc.) to video camera components, without re-encoding.

Demuxes the video stream of a container into its container-free packets (PyNvVideoCodec's demuxer converts H.264 /
HEVC to Annex B byte streams and keeps AV1 OBU streams, as video camera components store them).
"""

from __future__ import annotations

import ctypes

from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ncore.data import JsonDocumentLike
from ncore.data.decoders import ChromaFormat, VideoCodec, VideoEncoding
from ncore.data.v4 import CameraVideoSensorComponent
from ncore.impl.data.video import color_info_of_codec_config


try:
    import PyNvVideoCodec

    # (a native extension module without type stubs)
    nvc: Any = PyNvVideoCodec
except ImportError as error:  # pragma: no cover
    raise ImportError("Video pass-through conversion requires the PyNvVideoCodec package") from error


@dataclass(frozen=True)
class DemuxedPacket:
    """A packet of a demuxed video stream (in decode order)"""

    data: bytes
    is_keyframe: bool
    #: Rank of the packet's frame in display order
    display_rank: int


_CODECS = {"H264": VideoCodec.H264, "HEVC": VideoCodec.HEVC, "AV1": VideoCodec.AV1}
_CHROMA_FORMATS = {
    "Monochrome": ChromaFormat.MONO,
    "420": ChromaFormat.YUV420,
    "422": ChromaFormat.YUV422,
    "444": ChromaFormat.YUV444,
}

# Annex B start code, and the NAL unit types of parameter sets (prefixes of the first packets of H.264 / HEVC streams)
_START_CODE = b"\x00\x00\x01"
_H264_PARAMETER_SETS = {7, 8}  # SPS, PPS
_HEVC_PARAMETER_SETS = {32, 33, 34}  # VPS, SPS, PPS


def _split_parameter_sets(codec: VideoCodec, data: bytes) -> Tuple[bytes, bytes]:
    """Splits the leading parameter set NAL units off the first packet of a stream: (codec configuration, packet)"""
    if codec is VideoCodec.AV1:
        # the sequence header OBU (type 1) leads the first temporal unit (after an optional temporal delimiter)
        return _split_av1_sequence_header(data)
    end = 0
    position = data.find(_START_CODE)
    while position >= 0:
        header = data[position + len(_START_CODE)]
        nal_type = header & 0x1F if codec is VideoCodec.H264 else (header >> 1) & 0x3F
        if nal_type not in (_H264_PARAMETER_SETS if codec is VideoCodec.H264 else _HEVC_PARAMETER_SETS):
            break
        # (the end of the NAL unit: the start of the next one, including the leading zero of a 4-byte start code)
        next_position = data.find(_START_CODE, position + len(_START_CODE))
        end = len(data) if next_position < 0 else (next_position - 1 if data[next_position - 1] == 0 else next_position)
        position = next_position
    if end == 0:
        raise ValueError(f"The first packet of the {codec.value} stream doesn't start with its parameter sets")
    return data[:end], data[end:]


def _leb128(data: bytes, offset: int) -> Tuple[int, int]:
    value, shift = 0, 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7


def _split_av1_sequence_header(data: bytes) -> Tuple[bytes, bytes]:
    """The sequence header OBU of the first temporal unit of an AV1 stream, and the temporal unit"""
    offset = 0
    while offset < len(data):
        header = data[offset]
        obu_type = (header >> 3) & 0xF
        has_extension, has_size = bool(header & 0x4), bool(header & 0x2)
        if not has_size:
            raise ValueError("AV1 OBUs without size fields are not supported")
        size, payload = _leb128(data, offset + 1 + int(has_extension))
        end = payload + size
        if obu_type == 1:
            return data[offset:end], data
        offset = end
    raise ValueError("The first packet of the AV1 stream doesn't contain its sequence header")


def demux_to_packets(path: str) -> Tuple[VideoEncoding, Iterator[DemuxedPacket]]:
    """Demuxes the video stream of a container file into its encoding and its packets (in decode order)"""
    demuxer = nvc.CreateDemuxer(str(path))
    codec_name = str(demuxer.GetNvCodecId()).split(".")[-1]
    if codec_name not in _CODECS:
        raise ValueError(f"Unsupported video codec {codec_name}")
    codec = _CODECS[codec_name]

    # Packets in decode order, with their presentation timestamps (ranked to display ranks)
    raw: List[Tuple[bytes, bool, int]] = []
    for packet in demuxer:
        if packet.bsl == 0:
            continue
        raw.append((ctypes.string_at(packet.bsl_data, packet.bsl), bool(packet.key), int(packet.pts)))
    if not raw:
        raise ValueError(f"No video packets in {path}")

    codec_config, first = _split_parameter_sets(codec, raw[0][0])
    raw[0] = (first, raw[0][1], raw[0][2])

    encoding = VideoEncoding(
        codec=codec,
        codec_config=codec_config,
        width=int(demuxer.Width()),
        height=int(demuxer.Height()),
        chroma_format=_CHROMA_FORMATS[str(demuxer.ChromaFormat()).split(".")[-1]],
        bit_depth=int(demuxer.BitDepth()),
        # (the colour description as stated by the stream's parameter sets / sequence header, nothing assumed)
        color=color_info_of_codec_config(codec, codec_config),
    )

    pts = np.array([p for _, _, p in raw])
    display_ranks = np.empty(len(pts), dtype=np.int64)
    display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))

    return encoding, (
        DemuxedPacket(data, is_keyframe, int(rank)) for (data, is_keyframe, _), rank in zip(raw, display_ranks)
    )


def write_video_camera(
    camera_writer: CameraVideoSensorComponent.Writer,
    path: str,
    frame_end_timestamps_us: npt.NDArray[np.integer],
    *,
    shutter_delay_us: int,
    frame_meta_data: Optional[Callable[[int], JsonDocumentLike]] = None,
) -> int:
    """Stores the video stream of a container file as video camera (passed through without re-encoding).

    Args:
        camera_writer: Writer of the video camera component
        path: Container file of the video
        frame_end_timestamps_us: End-of-frame timestamps of the video's frames, in display order (frames whose
            start / end timestamps are outside of the sequence time range are stored as decode-only packets)
        shutter_delay_us: Rolling shutter delay (start-of-frame = end-of-frame - delay)
        frame_meta_data: Generic meta-data of a frame, by its index in display order within the video

    Returns:
        The number of frames stored (frames within the sequence time range)
    """
    encoding, packets = demux_to_packets(path)
    packets_list = list(packets)
    if len(packets_list) != len(frame_end_timestamps_us):
        raise ValueError(
            f"The video has {len(packets_list)} frames, but {len(frame_end_timestamps_us)} frame timestamps are given"
        )

    camera_writer.set_stream(encoding)
    interval = camera_writer.sequence_timestamp_interval_us
    stored = 0
    for packet in packets_list:
        end = int(frame_end_timestamps_us[packet.display_rank])
        start = end - shutter_delay_us
        in_range = start >= 0 and start in interval and end in interval
        camera_writer.store_packet(
            packet.data,
            is_keyframe=packet.is_keyframe,
            display_rank=packet.display_rank,
            frame_timestamps_us=np.array([start, end], dtype=np.uint64) if in_range else None,
            generic_meta_data=frame_meta_data(packet.display_rank) if in_range and frame_meta_data else None,
        )
        stored += int(in_range)
    return stored
