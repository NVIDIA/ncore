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

"""Video encodings of camera frames, and helpers for their container-free bitstreams.

Video cameras store the compressed video bitstream of their recording as is (passed through without re-encoding),
in the container-free form decoders consume:

- H.264 / HEVC: Annex B byte streams (NAL units prefixed with start codes). Video in MP4 containers prefixes NAL
  units with their lengths instead (and carries the parameter sets in the container's ``avcC`` / ``hvcC`` box);
  :func:`length_prefixed_to_annexb` / :func:`parse_avcc` / :func:`parse_hvcc` convert losslessly.
- AV1: low-overhead OBU streams, the form MP4 containers store AV1 in.
"""

from __future__ import annotations

import enum
import struct

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, NewType, Sequence, Tuple, cast

from ncore.impl.data.json_types import JsonDocument


class VideoCodec(str, enum.Enum):
    """Video codecs of video cameras (values as stored)"""

    H264 = "h264"
    HEVC = "hevc"
    AV1 = "av1"


class ChromaFormat(str, enum.Enum):
    """Chroma subsampling formats of video frames (values as stored)"""

    MONO = "mono"
    YUV420 = "yuv420"
    YUV422 = "yuv422"
    YUV444 = "yuv444"


#: H.273 code point of unspecified colour primaries / transfer characteristics / matrix coefficients
H273_UNSPECIFIED = 2


class ColorRange(str, enum.Enum):
    """Value range of the samples of video frames (values as stored)"""

    #: "Limited" / "TV" / "video" range: 8-bit luma in [16, 235], chroma in [16, 240] (the usual range of camera video)
    LIMITED = "limited"
    #: "Full" / "PC" / "JPEG" range: 8-bit samples in [0, 255]
    FULL = "full"
    #: Not specified by the stream (decoders apply their fallback, see :mod:`ncore.data.decoders`)
    UNSPECIFIED = "unspecified"


@dataclass(frozen=True)
class ColorInfo:
    """Colour description of video frames *as stated by the stream* (ITU-T H.273 code points, shared by H.264, HEVC
    and AV1): nothing is assumed when storing videos, decoders apply their fallbacks to unspecified fields"""

    #: Colour primaries (e.g., 1: BT.709, 9: BT.2020; 2: unspecified)
    primaries: int = H273_UNSPECIFIED
    #: Transfer characteristics (e.g., 1: BT.709, 16: PQ, 18: HLG; 2: unspecified)
    transfer: int = H273_UNSPECIFIED
    #: Matrix coefficients (e.g., 1: BT.709, 5 / 6: BT.601, 9: BT.2020 non-constant luminance; 2: unspecified)
    matrix: int = H273_UNSPECIFIED
    #: Sample value range
    range: ColorRange = ColorRange.UNSPECIFIED


@dataclass(frozen=True)
class VideoEncoding:
    """The encoding of the video of a video camera (constant per camera)"""

    codec: VideoCodec
    #: Codec configuration prepended to every decoded clip (H.264: SPS / PPS, HEVC: VPS / SPS / PPS, in Annex B
    #: form; AV1: the sequence header OBU)
    codec_config: bytes
    width: int
    height: int
    chroma_format: ChromaFormat
    bit_depth: int
    color: ColorInfo

    def to_attrs(self) -> JsonDocument:
        """The encoding as attributes (except the binary codec configuration, stored separately)"""
        return {
            "codec": self.codec.value,
            "width": self.width,
            "height": self.height,
            "chroma_format": self.chroma_format.value,
            "bit_depth": self.bit_depth,
            "color": {
                "primaries": self.color.primaries,
                "transfer": self.color.transfer,
                "matrix": self.color.matrix,
                "range": self.color.range.value,
            },
        }

    @staticmethod
    def from_attrs(attrs: JsonDocument, codec_config: bytes) -> VideoEncoding:
        """The encoding from its attributes (see :meth:`to_attrs`) and its codec configuration"""
        color = cast(Dict[str, Any], attrs["color"])
        return VideoEncoding(
            codec=VideoCodec(attrs["codec"]),
            codec_config=codec_config,
            width=cast(int, attrs["width"]),
            height=cast(int, attrs["height"]),
            chroma_format=ChromaFormat(attrs["chroma_format"]),
            bit_depth=cast(int, attrs["bit_depth"]),
            color=ColorInfo(
                primaries=int(color["primaries"]),
                transfer=int(color["transfer"]),
                matrix=int(color["matrix"]),
                range=ColorRange(color["range"]),
            ),
        )


def check_supported_encoding(encoding: VideoEncoding) -> None:
    """Raises ValueError for video encodings not supported for storage (8-bit 4:2:0 video of even resolution)"""
    if encoding.chroma_format is not ChromaFormat.YUV420:
        raise ValueError(f"Unsupported chroma format {encoding.chroma_format.value}, only yuv420 is supported")
    if encoding.bit_depth != 8:
        raise ValueError(f"Unsupported bit depth {encoding.bit_depth}, only 8-bit video is supported")
    if encoding.width <= 0 or encoding.height <= 0:
        raise ValueError(f"Invalid resolution {encoding.width}x{encoding.height}")
    if encoding.width % 2 or encoding.height % 2:
        raise ValueError(f"4:2:0 video requires an even resolution, got {encoding.width}x{encoding.height}")
    if not encoding.codec_config:
        raise ValueError("Missing codec configuration (parameter sets / sequence header)")


#: Tag of a packet of an encoded video clip, which decoders pass through to the frame they decode from it: the frame
#: index of the camera frame, or :data:`DECODE_ONLY_TAG` for packets only required to decode other frames
PacketTag = NewType("PacketTag", int)

#: Tag of packets only required to decode other frames (not frames of the camera)
DECODE_ONLY_TAG = PacketTag(-1)


@dataclass(frozen=True)
class EncodedVideoClip:
    """A self-contained run of video packets in decode order (decodable without other packets), and the frames to
    decode from them"""

    encoding: VideoEncoding
    #: Packets in decode order, starting at a random-access point, with the codec configuration prepended to the
    #: first packet
    packets: Tuple[Tuple[PacketTag, bytes], ...]
    #: Tags of the frames to decode
    wanted: FrozenSet[PacketTag]


_START_CODE = b"\x00\x00\x00\x01"


def annexb_codec_config(nal_units: Sequence[bytes]) -> bytes:
    """The Annex B codec configuration (start-code prefixed parameter set NAL units)"""
    return b"".join(_START_CODE + nal for nal in nal_units)


def length_prefixed_to_annexb(data: bytes, nal_length_size: int) -> bytes:
    """Converts length-prefixed NAL units (H.264 / HEVC in MP4) to an Annex B byte stream (lossless)"""
    if nal_length_size not in (1, 2, 4):
        raise ValueError(f"Invalid NAL unit length size {nal_length_size}")
    out = bytearray()
    offset = 0
    while offset < len(data):
        if offset + nal_length_size > len(data):
            raise ValueError("Length-prefixed NAL units are truncated (incomplete length)")
        size = int.from_bytes(data[offset : offset + nal_length_size], "big")
        offset += nal_length_size
        if offset + size > len(data):
            raise ValueError("Length-prefixed NAL units are truncated (incomplete NAL unit)")
        out += _START_CODE
        out += data[offset : offset + size]
        offset += size
    return bytes(out)


def _read_u16(data: bytes, offset: int) -> int:
    if offset + 2 > len(data):
        raise ValueError("Codec configuration record is truncated")
    return struct.unpack_from(">H", data, offset)[0]


def _read_nal(data: bytes, offset: int) -> Tuple[bytes, int]:
    size = _read_u16(data, offset)
    if offset + 2 + size > len(data):
        raise ValueError("Codec configuration record is truncated")
    return data[offset + 2 : offset + 2 + size], offset + 2 + size


def parse_avcc(extradata: bytes) -> Tuple[int, List[bytes]]:
    """Parses an H.264 decoder configuration record (MP4 ``avcC``): the NAL unit length size and the SPS / PPS NAL
    units"""
    if len(extradata) < 7 or extradata[0] != 1:
        raise ValueError("Not an H.264 decoder configuration record (avcC)")
    nal_length_size = (extradata[4] & 0x3) + 1
    nal_units = []
    offset = 6
    for _ in range(extradata[5] & 0x1F):
        nal, offset = _read_nal(extradata, offset)
        nal_units.append(nal)
    if offset >= len(extradata):
        raise ValueError("Codec configuration record is truncated")
    count = extradata[offset]
    offset += 1
    for _ in range(count):
        nal, offset = _read_nal(extradata, offset)
        nal_units.append(nal)
    return nal_length_size, nal_units


def parse_hvcc(extradata: bytes) -> Tuple[int, List[bytes]]:
    """Parses an HEVC decoder configuration record (MP4 ``hvcC``): the NAL unit length size and the parameter set
    (and SEI) NAL units"""
    if len(extradata) < 23 or extradata[0] != 1:
        raise ValueError("Not an HEVC decoder configuration record (hvcC)")
    nal_length_size = (extradata[21] & 0x3) + 1
    nal_units = []
    offset = 23
    for _ in range(extradata[22]):
        offset += 1  # array completeness / NAL unit type
        count = _read_u16(extradata, offset)
        offset += 2
        for _ in range(count):
            nal, offset = _read_nal(extradata, offset)
            nal_units.append(nal)
    return nal_length_size, nal_units


# --------------------------------------------------------------------------------------------------------------------
# Colour descriptions stated by streams (parsed from their codec configurations)
# --------------------------------------------------------------------------------------------------------------------


class _BitReader:
    """Reads bits / exp-Golomb codes of RBSP data (emulation prevention bytes removed)"""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0

    def u(self, bits: int) -> int:
        value = 0
        for _ in range(bits):
            byte = self._position >> 3
            if byte >= len(self._data):
                raise ValueError("Truncated parameter set")
            value = (value << 1) | ((self._data[byte] >> (7 - (self._position & 7))) & 1)
            self._position += 1
        return value

    def flag(self) -> bool:
        return bool(self.u(1))

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid exp-Golomb code")
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self) -> int:
        value = self.ue()
        return (value + 1) // 2 if value & 1 else -(value // 2)


def _nal_units(annexb: bytes) -> List[bytes]:
    """The NAL units of an Annex B byte stream (without start codes)"""
    units, position = [], annexb.find(b"\x00\x00\x01")
    while position >= 0:
        start = position + 3
        position = annexb.find(b"\x00\x00\x01", start)
        end = len(annexb) if position < 0 else (position - 1 if annexb[position - 1] == 0 else position)
        units.append(annexb[start:end])
    return units


def _rbsp(nal_payload: bytes) -> bytes:
    """Removes emulation prevention bytes (00 00 03 -> 00 00)"""
    out, zeros = bytearray(), 0
    for byte in nal_payload:
        if zeros >= 2 and byte == 3:
            zeros = 0
            continue
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


def _signal_type(reader: _BitReader) -> ColorInfo:
    """The colour description of an H.264 / HEVC VUI video signal type (from video_signal_type_present_flag on)"""
    if not reader.flag():  # video_signal_type_present_flag
        return ColorInfo()
    reader.u(3)  # video_format
    full_range = reader.flag()
    primaries = transfer = matrix = H273_UNSPECIFIED
    if reader.flag():  # colour_description_present_flag
        primaries, transfer, matrix = reader.u(8), reader.u(8), reader.u(8)
    return ColorInfo(primaries, transfer, matrix, ColorRange.FULL if full_range else ColorRange.LIMITED)


def _skip_scaling_list(reader: _BitReader, size: int) -> None:
    last, next_scale = 8, 8
    for _ in range(size):
        if next_scale:
            next_scale = (last + reader.se() + 256) % 256
        last = next_scale or last


def _h264_color(sps: bytes) -> ColorInfo:
    reader = _BitReader(_rbsp(sps[1:]))
    profile_idc = reader.u(8)
    reader.u(16)  # constraint flags, level_idc
    reader.ue()  # seq_parameter_set_id
    if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        chroma_format_idc = reader.ue()
        if chroma_format_idc == 3:
            reader.u(1)  # separate_colour_plane_flag
        reader.ue()  # bit_depth_luma_minus8
        reader.ue()  # bit_depth_chroma_minus8
        reader.u(1)  # qpprime_y_zero_transform_bypass_flag
        if reader.flag():  # seq_scaling_matrix_present_flag
            for i in range(8 if chroma_format_idc != 3 else 12):
                if reader.flag():
                    _skip_scaling_list(reader, 16 if i < 6 else 64)
    reader.ue()  # log2_max_frame_num_minus4
    pic_order_cnt_type = reader.ue()
    if pic_order_cnt_type == 0:
        reader.ue()
    elif pic_order_cnt_type == 1:
        reader.u(1)
        reader.se()
        reader.se()
        for _ in range(reader.ue()):
            reader.se()
    reader.ue()  # max_num_ref_frames
    reader.u(1)  # gaps_in_frame_num_value_allowed_flag
    reader.ue()  # pic_width_in_mbs_minus1
    reader.ue()  # pic_height_in_map_units_minus1
    if not reader.flag():  # frame_mbs_only_flag
        reader.u(1)  # mb_adaptive_frame_field_flag
    reader.u(1)  # direct_8x8_inference_flag
    if reader.flag():  # frame_cropping_flag
        for _ in range(4):
            reader.ue()
    if not reader.flag():  # vui_parameters_present_flag
        return ColorInfo()
    if reader.flag():  # aspect_ratio_info_present_flag
        if reader.u(8) == 255:  # Extended_SAR
            reader.u(32)
    if reader.flag():  # overscan_info_present_flag
        reader.u(1)
    return _signal_type(reader)


def _hevc_profile_tier_level(reader: _BitReader, max_sub_layers_minus1: int) -> None:
    reader.u(8)  # general profile space / tier / profile idc
    reader.u(32)  # general_profile_compatibility_flags
    reader.u(48)  # general constraint flags
    reader.u(8)  # general_level_idc
    sub_layer_profile_present, sub_layer_level_present = [], []
    for _ in range(max_sub_layers_minus1):
        sub_layer_profile_present.append(reader.flag())
        sub_layer_level_present.append(reader.flag())
    if max_sub_layers_minus1 > 0:
        for _ in range(max_sub_layers_minus1, 8):
            reader.u(2)  # reserved_zero_2bits
    for profile_present, level_present in zip(sub_layer_profile_present, sub_layer_level_present):
        if profile_present:
            reader.u(88)
        if level_present:
            reader.u(8)


def _hevc_color(sps: bytes) -> ColorInfo:
    reader = _BitReader(_rbsp(sps[2:]))
    reader.u(4)  # sps_video_parameter_set_id
    max_sub_layers_minus1 = reader.u(3)
    reader.u(1)  # sps_temporal_id_nesting_flag
    _hevc_profile_tier_level(reader, max_sub_layers_minus1)
    reader.ue()  # sps_seq_parameter_set_id
    if reader.ue() == 3:  # chroma_format_idc
        reader.u(1)  # separate_colour_plane_flag
    reader.ue()  # pic_width_in_luma_samples
    reader.ue()  # pic_height_in_luma_samples
    if reader.flag():  # conformance_window_flag
        for _ in range(4):
            reader.ue()
    reader.ue()  # bit_depth_luma_minus8
    reader.ue()  # bit_depth_chroma_minus8
    log2_max_poc_lsb_minus4 = reader.ue()
    sub_layer_ordering_info_present = reader.flag()
    for _ in range(0 if sub_layer_ordering_info_present else max_sub_layers_minus1, max_sub_layers_minus1 + 1):
        reader.ue()
        reader.ue()
        reader.ue()
    for _ in range(6):
        reader.ue()  # log2 min / diff max luma coding block size, transform block sizes, hierarchy depths
    if reader.flag():  # scaling_list_enabled_flag
        if reader.flag():  # sps_scaling_list_data_present_flag
            for size_id in range(4):
                for matrix_id in range(0, 6, 3 if size_id == 3 else 1):
                    if not reader.flag():  # scaling_list_pred_mode_flag
                        reader.ue()
                    else:
                        coefficients = min(64, 1 << (4 + (size_id << 1)))
                        if size_id > 1:
                            reader.se()
                        for _ in range(coefficients):
                            reader.se()
    reader.u(1)  # amp_enabled_flag
    reader.u(1)  # sample_adaptive_offset_enabled_flag
    if reader.flag():  # pcm_enabled_flag
        reader.u(8)
        reader.ue()
        reader.ue()
        reader.u(1)
    num_short_term_ref_pic_sets = reader.ue()
    num_delta_pocs: List[int] = []
    for index in range(num_short_term_ref_pic_sets):
        inter_ref_pic_set_prediction = reader.flag() if index else False
        if inter_ref_pic_set_prediction:
            reader.u(1)  # delta_rps_sign
            reader.ue()  # abs_delta_rps_minus1
            count = 0
            for _ in range(num_delta_pocs[index - 1] + 1):
                used = reader.flag()
                if used or reader.flag():
                    count += 1
            num_delta_pocs.append(count)
        else:
            negative, positive = reader.ue(), reader.ue()
            for _ in range(negative + positive):
                reader.ue()
                reader.u(1)
            num_delta_pocs.append(negative + positive)
    if reader.flag():  # long_term_ref_pics_present_flag
        for _ in range(reader.ue()):
            reader.u(log2_max_poc_lsb_minus4 + 4)
            reader.u(1)
    reader.u(1)  # sps_temporal_mvp_enabled_flag
    reader.u(1)  # strong_intra_smoothing_enabled_flag
    if not reader.flag():  # vui_parameters_present_flag
        return ColorInfo()
    if reader.flag():  # aspect_ratio_info_present_flag
        if reader.u(8) == 255:
            reader.u(32)
    if reader.flag():  # overscan_info_present_flag
        reader.u(1)
    return _signal_type(reader)


def _av1_uvlc(reader: _BitReader) -> int:
    zeros = 0
    while not reader.flag():
        zeros += 1
        if zeros >= 32:
            return (1 << 32) - 1
    return reader.u(zeros) + (1 << zeros) - 1


def _av1_color(sequence_header_obu: bytes) -> ColorInfo:
    """The colour description of an AV1 sequence header OBU (AV1 specification 5.5)"""
    if not sequence_header_obu or (sequence_header_obu[0] >> 3) & 0xF != 1:
        raise ValueError("The AV1 codec configuration doesn't start with a sequence header OBU")
    header = sequence_header_obu[0]
    offset = 1 + int(bool(header & 0x4))  # (obu_extension_flag)
    if header & 0x2:  # obu_has_size_field: leb128 size
        while sequence_header_obu[offset] & 0x80:
            offset += 1
        offset += 1
    reader = _BitReader(sequence_header_obu[offset:])

    seq_profile = reader.u(3)
    reader.u(1)  # still_picture
    reduced_still_picture_header = reader.flag()
    if reduced_still_picture_header:
        reader.u(5)  # seq_level_idx[0]
    else:
        decoder_model_info_present = False
        buffer_delay_length_minus1 = 0
        if reader.flag():  # timing_info_present_flag
            reader.u(32)  # num_units_in_display_tick
            reader.u(32)  # time_scale
            if reader.flag():  # equal_picture_interval
                _av1_uvlc(reader)  # num_ticks_per_picture_minus_1
            decoder_model_info_present = reader.flag()
            if decoder_model_info_present:
                buffer_delay_length_minus1 = reader.u(5)
                reader.u(32)  # num_units_in_decoding_tick
                reader.u(5)  # buffer_removal_time_length_minus_1
                reader.u(5)  # frame_presentation_time_length_minus_1
        initial_display_delay_present = reader.flag()
        for _ in range(reader.u(5) + 1):  # operating_points_cnt_minus_1
            reader.u(12)  # operating_point_idc
            if reader.u(5) > 7:  # seq_level_idx
                reader.u(1)  # seq_tier
            if decoder_model_info_present and reader.flag():  # decoder_model_present_for_this_op
                reader.u(2 * (buffer_delay_length_minus1 + 1))  # decoder / encoder buffer delays
                reader.u(1)  # low_delay_mode_flag
            if initial_display_delay_present and reader.flag():
                reader.u(4)  # initial_display_delay_minus_1
    frame_width_bits, frame_height_bits = reader.u(4) + 1, reader.u(4) + 1
    reader.u(frame_width_bits)  # max_frame_width_minus_1
    reader.u(frame_height_bits)  # max_frame_height_minus_1
    if not reduced_still_picture_header and reader.flag():  # frame_id_numbers_present_flag
        reader.u(4)
        reader.u(3)
    reader.u(3)  # use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if not reduced_still_picture_header:
        reader.u(4)  # enable_interintra_compound, enable_masked_compound, enable_warped_motion, enable_dual_filter
        enable_order_hint = reader.flag()
        if enable_order_hint:
            reader.u(2)  # enable_jnt_comp, enable_ref_frame_mvs
        seq_force_screen_content_tools = 2 if reader.flag() else reader.u(1)  # seq_choose_screen_content_tools
        if seq_force_screen_content_tools > 0 and not reader.flag():  # seq_choose_integer_mv
            reader.u(1)  # seq_force_integer_mv
        if enable_order_hint:
            reader.u(3)  # order_hint_bits_minus_1
    reader.u(3)  # enable_superres, enable_cdef, enable_restoration

    # color_config()
    high_bitdepth = reader.flag()
    if seq_profile == 2 and high_bitdepth:
        reader.u(1)  # twelve_bit
    mono_chrome = reader.flag() if seq_profile != 1 else False
    if not reader.flag():  # color_description_present_flag
        primaries = transfer = matrix = H273_UNSPECIFIED
    else:
        primaries, transfer, matrix = reader.u(8), reader.u(8), reader.u(8)
    if mono_chrome:
        return ColorInfo(primaries, transfer, matrix, ColorRange.FULL if reader.flag() else ColorRange.LIMITED)
    if (primaries, transfer, matrix) == (1, 13, 0):  # sRGB / identity matrix: full range by definition
        return ColorInfo(primaries, transfer, matrix, ColorRange.FULL)
    # (AV1 always codes the range, there is no unspecified range)
    return ColorInfo(primaries, transfer, matrix, ColorRange.FULL if reader.flag() else ColorRange.LIMITED)


def color_info_of_codec_config(codec: VideoCodec, codec_config: bytes) -> ColorInfo:
    """The colour description stated by a stream's codec configuration (unstated fields: unspecified)"""
    if codec is VideoCodec.AV1:
        return _av1_color(codec_config)
    nal_type = (lambda n: n[0] & 0x1F) if codec is VideoCodec.H264 else (lambda n: (n[0] >> 1) & 0x3F)
    sps_type = 7 if codec is VideoCodec.H264 else 33
    for unit in _nal_units(codec_config):
        if unit and nal_type(unit) == sps_type:
            return _h264_color(unit) if codec is VideoCodec.H264 else _hevc_color(unit)
    raise ValueError(f"The {codec.value} codec configuration has no SPS")
