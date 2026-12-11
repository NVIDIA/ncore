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

"""The bitstream structure of video packets: NAL units of H.264 / HEVC Annex B byte streams, OBUs of AV1 (shared by
the parsing of codec configurations and the splitting of the first packets of videos)"""

from __future__ import annotations

from typing import Iterator, List, NamedTuple, Tuple


#: The start code prefix of NAL units in Annex B byte streams (H.264 / HEVC Annex B), after an optional zero byte
START_CODE = b"\x00\x00\x01"

# H.264 NAL unit types (H.264 table 7-1)
#: Coded slices / slice data partitions
H264_PICTURE_DATA = range(1, 6)
H264_SPS = 7
H264_PPS = 8

# HEVC NAL unit types (HEVC table 7-1)
#: VCL NAL units (picture data) are below it
HEVC_FIRST_NON_VCL = 32
HEVC_VPS = 32
HEVC_SPS = 33
HEVC_PPS = 34

# AV1 OBU types (AV1 specification 6.2.2)
OBU_SEQUENCE_HEADER = 1
OBU_FRAME_HEADER = 3
OBU_FRAME = 6


def iter_nal_units(data: bytes) -> Iterator[bytes]:
    """The NAL units of an Annex B byte stream, each with its start code (3 or 4 bytes), found lazily (callers may stop
    before scanning the picture data). Bytes before the first start code are skipped."""
    position = data.find(START_CODE)
    start = _unit_start(data, position)
    while position >= 0:
        position = data.find(START_CODE, position + len(START_CODE))
        end = len(data) if position < 0 else _unit_start(data, position)
        yield data[start:end]
        start = end


def _unit_start(data: bytes, start_code_position: int) -> int:
    """The start of a NAL unit at a start code prefix: the leading zero byte of a 4-byte start code belongs to it"""
    has_leading_zero_byte = start_code_position > 0 and data[start_code_position - 1] == 0
    return start_code_position - 1 if has_leading_zero_byte else start_code_position


def nal_units(data: bytes) -> List[bytes]:
    """The NAL units of an Annex B byte stream, each with its start code. Raises ValueError for data not starting with a
    start code."""
    if not data or _unit_start(data, data.find(START_CODE)) != 0:
        raise ValueError("The packet is not an Annex B byte stream")
    return list(iter_nal_units(data))


def nal_unit_payload(nal_unit: bytes) -> bytes:
    """The NAL unit without its start code (and without trailing zero bytes: trailing_zero_8bits, or the leading zero
    of a following 4-byte start code)"""
    return nal_unit[nal_unit.find(START_CODE) + len(START_CODE) :].rstrip(b"\x00")


def nal_unit_type(payload: bytes, h264: bool) -> int:
    """The type of a NAL unit (without start code), from its header: H.264: 5 low bits of 1 byte, HEVC: 6 bits after the
    forbidden zero bit of 2 bytes"""
    if not payload:
        raise ValueError("Empty NAL unit")
    return payload[0] & 0x1F if h264 else (payload[0] >> 1) & 0x3F


def is_picture_data(nal_unit_type: int, h264: bool) -> bool:
    """Whether NAL units of a type hold picture data"""
    return nal_unit_type in H264_PICTURE_DATA if h264 else nal_unit_type < HEVC_FIRST_NON_VCL


class Obu(NamedTuple):
    """An AV1 OBU"""

    type: int
    #: Whether the OBU header states the OBU's size (obu_has_size_field)
    has_size_field: bool
    #: The OBU's bytes: header, size and payload
    data: bytes
    payload: bytes


def av1_obus(data: bytes) -> Iterator[Obu]:
    """The OBUs of AV1 data (AV1 specification 5.3: a last OBU without size field extends to the end of the data)"""
    offset = 0
    while offset < len(data):
        start, header = offset, data[offset]
        obu_type = (header >> 3) & 0xF
        has_extension, has_size_field = bool(header & 0x4), bool(header & 0x2)
        offset += 2 if has_extension else 1
        size = len(data) - offset
        if has_size_field:
            size, offset = _leb128(data, offset)
        yield Obu(obu_type, has_size_field, data[start : offset + size], data[offset : offset + size])
        offset += size


def _leb128(data: bytes, offset: int) -> Tuple[int, int]:
    """Reads a leb128() value (AV1 specification 4.10.5): 7 bits per byte, least significant first. Returns the value and
    the offset after it."""
    value, shift = 0, 0
    while True:
        if offset >= len(data):
            raise ValueError("Truncated av1 OBU")
        byte = data[offset]
        value |= (byte & 0x7F) << shift
        offset, shift = offset + 1, shift + 7
        if not byte & 0x80:
            return value, offset
