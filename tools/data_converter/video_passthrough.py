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
import dataclasses
import itertools

from dataclasses import dataclass
from typing import Any, Callable, Generator, Iterator, List, Optional, Protocol, Tuple

import numpy as np
import numpy.typing as npt

from ncore.data import JsonDocumentLike
from ncore.data.camera_codecs import VideoEncoding
from ncore.data.v4 import VideoCameraSensorComponent


try:
    import PyNvVideoCodec

    # (a native extension module without type stubs: its objects used here are typed by the protocols below)
    nvc: Any = PyNvVideoCodec
except ImportError as error:  # pragma: no cover
    raise ImportError("Video pass-through conversion requires the PyNvVideoCodec package") from error


class _DemuxedPacketData(Protocol):
    """A packet of a PyNvVideoCodec demuxer (``PyNvVideoCodec.PacketData``)"""

    bsl_data: int  # (address of the packet's data)
    bsl: int  # (size of the packet's data)
    key: int
    pts: int


class _Demuxer(Protocol):
    """A PyNvVideoCodec demuxer (``PyNvVideoCodec.CreateDemuxer``), iterating over its packets in decode order"""

    def __iter__(self) -> Iterator[_DemuxedPacketData]: ...
    def GetNvCodecId(self) -> object: ...
    def Width(self) -> int: ...
    def Height(self) -> int: ...
    def ChromaFormat(self) -> object: ...
    def BitDepth(self) -> int: ...


#: FFmpeg's presentation timestamp of packets without one (AV_NOPTS_VALUE: the minimum int64)
AV_NOPTS_VALUE = -(2**63)


@dataclass(frozen=True)
class DemuxedPacket:
    """A packet of a demuxed video stream (in decode order)"""

    data: bytes
    is_keyframe: bool
    #: Rank of the packet's frame in display order
    display_rank: int


_CODECS = {"H264": VideoEncoding.Codec.H264, "HEVC": VideoEncoding.Codec.HEVC, "AV1": VideoEncoding.Codec.AV1}
_CHROMA_FORMATS = {
    "Monochrome": VideoEncoding.ChromaFormat.MONO,
    "420": VideoEncoding.ChromaFormat.YUV420,
    "422": VideoEncoding.ChromaFormat.YUV422,
    "444": VideoEncoding.ChromaFormat.YUV444,
}

# Annex B start code, and the NAL unit types of parameter sets (in the first packets of H.264 / HEVC streams)
_START_CODE = b"\x00\x00\x01"
_H264_PARAMETER_SETS = {7, 8}  # SPS, PPS
_HEVC_PARAMETER_SETS = {32, 33, 34}  # VPS, SPS, PPS


def _annexb_nal_units(data: bytes) -> List[bytes]:
    """Splits an Annex B byte stream into its NAL units, each with its start code (3 or 4 bytes)"""
    starts = []
    position = data.find(_START_CODE)
    while position >= 0:
        # (4-byte start codes: a zero byte preceding the 3-byte start code)
        starts.append(position - 1 if position > 0 and data[position - 1] == 0 else position)
        position = data.find(_START_CODE, position + len(_START_CODE))
    if not starts or starts[0] != 0:
        raise ValueError("The packet is not an Annex B byte stream (it doesn't start with a start code)")
    return [data[start:end] for start, end in zip(starts, [*starts[1:], len(data)])]


def _nal_unit_type(codec: VideoEncoding.Codec, nal_unit: bytes) -> int:
    """The NAL unit type of a NAL unit with its start code"""
    header_position = nal_unit.find(_START_CODE) + len(_START_CODE)
    if header_position >= len(nal_unit):
        raise ValueError("Empty NAL unit")
    header = nal_unit[header_position]
    return header & 0x1F if codec is VideoEncoding.Codec.H264 else (header >> 1) & 0x3F


def _split_parameter_sets(codec: VideoEncoding.Codec, data: bytes) -> Tuple[bytes, bytes]:
    """Splits the parameter sets off the first packet of a stream: (codec configuration, packet).

    The codec configuration is the packet's parameter set NAL units (H.264: SPS / PPS, HEVC: VPS / SPS / PPS), the
    packet keeps all other NAL units in order (e.g., access unit delimiters and SEI units, which encoders commonly
    place before the parameter sets, and the slices). AV1: the sequence header OBU, the packet stays complete.
    """
    if codec is VideoEncoding.Codec.AV1:
        # the sequence header OBU (type 1) leads the first temporal unit (after an optional temporal delimiter)
        return _split_av1_sequence_header(data)
    parameter_sets = _H264_PARAMETER_SETS if codec is VideoEncoding.Codec.H264 else _HEVC_PARAMETER_SETS
    config, packet = [], []
    for nal_unit in _annexb_nal_units(data):
        (config if _nal_unit_type(codec, nal_unit) in parameter_sets else packet).append(nal_unit)
    if not config:
        raise ValueError(f"The first packet of the {codec.value} stream doesn't contain its parameter sets")
    return b"".join(config), b"".join(packet)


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
    demuxer: _Demuxer = nvc.CreateDemuxer(str(path))
    codec_name = str(demuxer.GetNvCodecId()).split(".")[-1]
    if codec_name not in _CODECS:
        raise ValueError(f"Unsupported video codec {codec_name}")
    codec = _CODECS[codec_name]

    # Packets in decode order, with their presentation timestamps (ranked to display ranks)
    raw: List[Tuple[bytes, bool, int]] = []
    for packet in demuxer:
        if packet.bsl == 0:
            continue
        if packet.pts is None or int(packet.pts) == AV_NOPTS_VALUE:
            # (the display order of the packets is only known from their presentation timestamps)
            raise ValueError(
                f"Video packet {len(raw)} of {path} has no presentation timestamp: the display order of its frames is "
                "unknown (remux the video into a container storing timestamps, e.g., MP4)"
            )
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
        # (the colour description as stated by the stream's parameter sets / sequence header)
        color=VideoEncoding.Color.of_codec_config(codec, codec_config),
    )

    pts = np.array([p for _, _, p in raw])
    display_ranks = np.empty(len(pts), dtype=np.int64)
    display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))

    return encoding, (
        DemuxedPacket(data, is_keyframe, int(rank)) for (data, is_keyframe, _), rank in zip(raw, display_ranks)
    )


def decode_rgb_images(path: str, gpu: int = 0) -> Generator[npt.NDArray[np.uint8], None, None]:
    """Decodes the video stream of a container file to RGB images [H, W, 3] uint8 (converted by NVDEC), in display
    order (decoding packet by packet: PyNvVideoCodec's ``SimpleDecoder`` indexing returns images out of place for
    streams with B-frames)"""
    demuxer: _Demuxer = nvc.CreateDemuxer(str(path))
    decoder = nvc.CreateDecoder(
        gpuid=gpu,
        codec=demuxer.GetNvCodecId(),
        usedevicememory=False,
        outputColorType=nvc.OutputColorType.RGB,
    )
    # (an empty packet flushes the frames buffered for reordering)
    for packet in itertools.chain(demuxer, [nvc.PacketData()]):
        for frame in decoder.Decode(packet):
            # (copied: the decoder reuses its output surfaces)
            yield np.array(np.from_dlpack(frame))


def write_video_camera(
    camera_writer: VideoCameraSensorComponent.Writer,
    path: str,
    frame_end_timestamps_us: npt.NDArray[np.integer],
    *,
    shutter_delay_us: int,
    frame_meta_data: Optional[Callable[[int], JsonDocumentLike]] = None,
    color_range: Optional[VideoEncoding.Color.Range] = None,
) -> int:
    """Stores the video stream of a container file as the video frames of a camera (passed through without re-encoding).

    Args:
        camera_writer: Writer of the camera component (storing video frames)
        path: Container file of the video
        frame_end_timestamps_us: End-of-frame timestamps of the video's frames, in display order (frames whose
            start / end timestamps are outside of the sequence time range are stored as decode-only packets)
        shutter_delay_us: Rolling shutter delay (start-of-frame = end-of-frame - delay)
        frame_meta_data: Generic meta-data of a frame, by its index in display order within the video
        color_range: Sample value range to store for the camera instead of the range stated by the stream (None: the
            stated range). Overrides only the stored colour description: the packets are stored unchanged, and the
            primaries, transfer characteristics and matrix stay as stated.

    The camera's generic meta-data records where its stored range came from::

        {"video": {"source": "passthrough",
                   "color_range": {"value": <stored range>, "source": "stated" | "override", "stated": <stated range>}}}

    Returns:
        The number of frames stored (frames within the sequence time range)
    """
    encoding, packets = demux_to_packets(path)
    packets_list = list(packets)
    if len(packets_list) != len(frame_end_timestamps_us):
        raise ValueError(
            f"The video has {len(packets_list)} frames, but {len(frame_end_timestamps_us)} frame timestamps are given"
        )

    stated_range = encoding.color.range
    if color_range is not None:
        encoding = dataclasses.replace(encoding, color=dataclasses.replace(encoding.color, range=color_range))
    camera_writer.set_generic_data(
        {},
        meta_data={
            "video": {
                "source": "passthrough",
                "color_range": {
                    "value": encoding.color.range.value,
                    "source": "stated" if color_range is None else "override",
                    "stated": stated_range.value,
                },
            }
        },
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
