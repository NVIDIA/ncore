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

"""Video encodings of camera frames, and encoded video clips.

Video cameras store the compressed video bitstream of their recording as is (passed through without re-encoding),
in the container-free form decoders consume:

- H.264 / HEVC: Annex B byte streams (NAL units prefixed with start codes; video in MP4 containers prefixes NAL units
  with their lengths instead, which converts losslessly, e.g., with FFmpeg's ``h264_mp4toannexb`` /
  ``hevc_mp4toannexb`` bitstream filters).
- AV1: low-overhead OBU streams, the form MP4 containers store AV1 in.
"""

from __future__ import annotations

import enum
import operator

from dataclasses import dataclass
from typing import List, Tuple, cast

from ncore.impl.data.json_types import JsonDocument


#: H.273 code point of unspecified colour primaries / transfer characteristics / matrix coefficients
_H273_UNSPECIFIED = 2


@dataclass(frozen=True)
class VideoEncoding:
    """The encoding of the video of a video camera (constant per camera)"""

    class Codec(str, enum.Enum):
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

    @dataclass(frozen=True)
    class Color:
        """Colour description of video frames *as stated by the stream* (ITU-T H.273 code points, shared by H.264,
        HEVC and AV1): decoders apply their fallbacks to unspecified fields"""

        class Range(str, enum.Enum):
            """Value range of the samples of video frames (values as stored)"""

            #: "Limited" / "TV" / "video" range: 8-bit luma in [16, 235], chroma in [16, 240] (the usual range of
            #: camera video)
            LIMITED = "limited"
            #: "Full" / "PC" / "JPEG" range: 8-bit samples in [0, 255]
            FULL = "full"
            #: Not specified by the stream (decoders apply their fallback)
            UNSPECIFIED = "unspecified"

        #: Colour primaries (e.g., 1: BT.709, 9: BT.2020; 2: unspecified)
        primaries: int = _H273_UNSPECIFIED
        #: Transfer characteristics (e.g., 1: BT.709, 16: PQ, 18: HLG; 2: unspecified)
        transfer: int = _H273_UNSPECIFIED
        #: Matrix coefficients (e.g., 1: BT.709, 5 / 6: BT.601, 9: BT.2020 non-constant luminance; 2: unspecified)
        matrix: int = _H273_UNSPECIFIED
        #: Sample value range
        range: VideoEncoding.Color.Range = Range.UNSPECIFIED

        @staticmethod
        def of_codec_config(codec: VideoEncoding.Codec, codec_config: bytes) -> VideoEncoding.Color:
            """The colour description stated by a stream's codec configuration (its parameter sets / sequence header;
            unstated fields: unspecified)"""
            if codec is VideoEncoding.Codec.AV1:
                return _av1_color(codec_config)
            h264 = codec is VideoEncoding.Codec.H264
            sps_type = 7 if h264 else 33
            for unit in _nal_units(codec_config):
                if unit and (unit[0] & 0x1F if h264 else (unit[0] >> 1) & 0x3F) == sps_type:
                    return _h264_color(unit) if h264 else _hevc_color(unit)
            raise ValueError(f"The {codec.value} codec configuration has no SPS")

    codec: VideoEncoding.Codec
    #: Codec configuration prepended to every decoded clip (H.264: SPS / PPS, HEVC: VPS / SPS / PPS, in Annex B
    #: form; AV1: the sequence header OBU)
    codec_config: bytes
    width: int
    height: int
    chroma_format: VideoEncoding.ChromaFormat
    bit_depth: int
    color: VideoEncoding.Color

    def __str__(self) -> str:
        return f"{self.codec.value} video"

    def check_supported(self) -> None:
        """Raises ValueError for encodings not supported for storage (8-bit 4:2:0 video of even resolution)"""
        if self.chroma_format is not VideoEncoding.ChromaFormat.YUV420:
            raise ValueError(f"Unsupported chroma format {self.chroma_format.value}, only yuv420 is supported")
        if self.bit_depth != 8:
            raise ValueError(f"Unsupported bit depth {self.bit_depth}, only 8-bit video is supported")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid resolution {self.width}x{self.height}")
        if self.width % 2 or self.height % 2:
            raise ValueError(f"4:2:0 video requires an even resolution, got {self.width}x{self.height}")
        if not self.codec_config:
            raise ValueError("Missing codec configuration (parameter sets / sequence header)")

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
        color = cast(JsonDocument, attrs["color"])
        return VideoEncoding(
            codec=VideoEncoding.Codec(attrs["codec"]),
            codec_config=codec_config,
            width=cast(int, attrs["width"]),
            height=cast(int, attrs["height"]),
            chroma_format=VideoEncoding.ChromaFormat(attrs["chroma_format"]),
            bit_depth=cast(int, attrs["bit_depth"]),
            color=VideoEncoding.Color(
                primaries=cast(int, color["primaries"]),
                transfer=cast(int, color["transfer"]),
                matrix=cast(int, color["matrix"]),
                range=VideoEncoding.Color.Range(cast(str, color["range"])),
            ),
        )


@dataclass(frozen=True)
class EncodedVideoClip:
    """An encoded video *clip*: a run of whole GOPs of a camera's video, decodable on its own, and the frames whose
    images to decode from it.

    A *packet* holds one compressed frame of the video. A GOP (group of pictures) starts at a keyframe and holds the
    packets following it in decode order up to the next keyframe. Clips are the unit video decoders decode: a GOP,
    together with the GOP it depends on (the previous GOP of GOPs with leading frames, "open GOPs"), and with
    neighbouring GOPs of frames requested together.

    Frames are identified by their camera frame index (their index into the camera's frame timestamps): each packet
    carries the frame index of its frame. Packets only required to decode other frames (e.g., packets of frames
    preceding or following the sequence time range) carry -1: their images are decoded, but not returned. Each packet
    also carries the display rank of its frame (its unique position in display order within the video, also of
    decode-only packets), so decoders can identify the image decoded from each packet: e.g., by passing the display
    ranks as presentation timestamps to codecs which reorder images to display order and assign the timestamps they were
    given in increasing order (NVDEC does). The frame indices are no such timestamps: the -1 of decode-only packets
    isn't in display order, and isn't unique.

    Clips are built by the readers of video cameras (see
    :meth:`~ncore.data.VideoCameraSensorProtocol.get_encoded_video_clips`). The constructor validates the wanted frame
    indices: it raises ValueError if they are empty, not strictly increasing, or not frame indices of packets of the
    clip (frame indices of any integer type, e.g., numpy integers, are normalized to ints; others raise TypeError).
    """

    encoding: VideoEncoding
    #: (camera frame index (-1: decode-only packet), display rank, packet data) of the packets in decode order, starting
    #: at a random-access point, with the codec configuration prepended to the first packet (display ranks are unique,
    #: and increase in display order)
    packets: Tuple[Tuple[int, int, bytes], ...]
    #: Camera frame indices of the frames whose images to decode, in ascending order: frame indices of packets of the
    #: clip (all of them, or a subset)
    wanted_frame_indices: Tuple[int, ...]

    def __post_init__(self) -> None:
        # (frame indices are normalized to ints, e.g., numpy integers of index arrays; other types raise TypeError)
        object.__setattr__(
            self,
            "packets",
            tuple(
                (_frame_index(frame_index), _frame_index(display_rank), data)
                for frame_index, display_rank, data in self.packets
            ),
        )
        object.__setattr__(
            self, "wanted_frame_indices", tuple(_frame_index(frame_index) for frame_index in self.wanted_frame_indices)
        )
        wanted = self.wanted_frame_indices
        if not wanted:
            raise ValueError("A video clip needs at least one wanted frame")
        if any(later <= earlier for earlier, later in zip(wanted, wanted[1:])):
            raise ValueError(f"The wanted frame indices of a video clip must be strictly increasing, got {wanted}")
        display_ranks = [display_rank for _, display_rank, _ in self.packets]
        if len(set(display_ranks)) != len(display_ranks):
            raise ValueError(f"The display ranks of the packets of a video clip must be unique, got {display_ranks}")
        packet_frame_indices = {frame_index for frame_index, _, _ in self.packets if frame_index >= 0}
        if missing := [frame_index for frame_index in wanted if frame_index not in packet_frame_indices]:
            raise ValueError(f"The wanted frames {missing} have no packets in the video clip")


def _frame_index(frame_index: int) -> int:
    """A frame index (or display rank) as int (accepting integers of any type, e.g., numpy integers; TypeError for
    other types)"""
    try:
        return operator.index(frame_index)
    except TypeError:
        raise TypeError(f"Frame indices and display ranks are integers, got {frame_index!r}") from None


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


def _signal_type(reader: _BitReader) -> VideoEncoding.Color:
    """The colour description of an H.264 / HEVC VUI video signal type (from video_signal_type_present_flag on)"""
    if not reader.flag():  # video_signal_type_present_flag
        return VideoEncoding.Color()
    reader.u(3)  # video_format
    full_range = reader.flag()
    primaries = transfer = matrix = _H273_UNSPECIFIED
    if reader.flag():  # colour_description_present_flag
        primaries, transfer, matrix = reader.u(8), reader.u(8), reader.u(8)
    return VideoEncoding.Color(
        primaries, transfer, matrix, VideoEncoding.Color.Range.FULL if full_range else VideoEncoding.Color.Range.LIMITED
    )


def _skip_scaling_list(reader: _BitReader, size: int) -> None:
    last, next_scale = 8, 8
    for _ in range(size):
        if next_scale:
            next_scale = (last + reader.se() + 256) % 256
        last = next_scale or last


def _h264_color(sps: bytes) -> VideoEncoding.Color:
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
        return VideoEncoding.Color()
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


def _hevc_color(sps: bytes) -> VideoEncoding.Color:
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
        return VideoEncoding.Color()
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


def _av1_color(sequence_header_obu: bytes) -> VideoEncoding.Color:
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
        primaries = transfer = matrix = _H273_UNSPECIFIED
    else:
        primaries, transfer, matrix = reader.u(8), reader.u(8), reader.u(8)
    if mono_chrome:
        return VideoEncoding.Color(
            primaries,
            transfer,
            matrix,
            VideoEncoding.Color.Range.FULL if reader.flag() else VideoEncoding.Color.Range.LIMITED,
        )
    if (primaries, transfer, matrix) == (1, 13, 0):  # sRGB / identity matrix: full range by definition
        return VideoEncoding.Color(primaries, transfer, matrix, VideoEncoding.Color.Range.FULL)
    # (AV1 always codes the range, there is no unspecified range)
    return VideoEncoding.Color(
        primaries,
        transfer,
        matrix,
        VideoEncoding.Color.Range.FULL if reader.flag() else VideoEncoding.Color.Range.LIMITED,
    )
