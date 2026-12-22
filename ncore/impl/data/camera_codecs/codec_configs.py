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

"""The encodings codec configurations state: the H.264 / HEVC sequence parameter set (SPS) and the AV1 sequence header
(a helper module of :class:`~ncore.impl.data.camera_codecs.video.VideoEncoding`)"""

from __future__ import annotations

from typing import Iterator, List, Optional

from ncore.impl.data.camera_codecs import bitstream
from ncore.impl.data.camera_codecs.video import VideoEncoding


# The parsers read the syntax elements in bitstream order, as specified, up to the ones they need (resolution, chroma
# format, bit depth, colour). Elements before those are read too: they are variable-length (exp-Golomb codes) or
# conditional, so the position of later elements is only known by reading through them. Elements after the colour
# description are not read.

#: The unit stating the encoding, per codec
FORMAT_UNITS = {
    VideoEncoding.Codec.H264: "SPS",
    VideoEncoding.Codec.HEVC: "SPS",
    VideoEncoding.Codec.AV1: "sequence header",
}

#: The chroma formats of chroma_format_idc (H.264 / HEVC), and their subsampling (SubWidthC, SubHeightC; index 0 also
#: for 4:4:4 coded as separate colour planes)
_CHROMA_FORMATS = [
    VideoEncoding.ChromaFormat.MONO,
    VideoEncoding.ChromaFormat.YUV420,
    VideoEncoding.ChromaFormat.YUV422,
    VideoEncoding.ChromaFormat.YUV444,
]
_SUBSAMPLING = [(1, 1), (2, 2), (2, 1), (1, 1)]


class _H273:
    """Colour descriptions coded as H.273 (ISO/IEC 23091-2) code points: colour primaries, transfer characteristics
    and matrix coefficients (MatrixCoefficients), as H.264 / HEVC VUIs and AV1 sequence headers code them"""

    #: The matrices of the MatrixCoefficients code points (other code points: unspecified for video cameras)
    MATRICES = {
        0: VideoEncoding.Color.Matrix.IDENTITY,
        1: VideoEncoding.Color.Matrix.BT709,
        5: VideoEncoding.Color.Matrix.BT601,
        6: VideoEncoding.Color.Matrix.BT601,
    }
    #: The code point of each of the three when a stream has no colour description ("unspecified")
    UNSPECIFIED = 2
    #: The code points of sRGB (BT.709 primaries, sRGB transfer, identity matrix: RGB coded as YUV 4:4:4)
    SRGB = (1, 13, 0)

    @staticmethod
    def color(matrix: int, full_range: Optional[bool]) -> VideoEncoding.Color:
        """The colour description of a MatrixCoefficients code point and a full-range flag (None: not stated)"""
        if full_range is None:
            sample_range = VideoEncoding.Color.Range.UNSPECIFIED
        else:
            sample_range = VideoEncoding.Color.Range.FULL if full_range else VideoEncoding.Color.Range.LIMITED
        return VideoEncoding.Color(_H273.MATRICES.get(matrix, VideoEncoding.Color.Matrix.UNSPECIFIED), sample_range)


#: H.264 profiles whose SPS states the chroma format and bit depth (7.3.2.1.1; others are 8-bit 4:2:0)
_H264_HIGH_PROFILES = {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}


class _Bits:
    """Reads the syntax elements of a bitstream: bits (u(n) in the specifications), exp-Golomb codes (ue(v), se(v))"""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0

    def read(self, bits: int) -> int:
        """u(n): an unsigned integer of ``bits`` bits"""
        value = 0
        for _ in range(bits):
            if self._position >> 3 >= len(self._data):
                raise ValueError("Truncated codec configuration")
            value = (value << 1) | ((self._data[self._position >> 3] >> (7 - (self._position & 7))) & 1)
            self._position += 1
        return value

    def read_flag(self) -> bool:
        return bool(self.read(1))

    def read_ue(self) -> int:
        """ue(v): an unsigned exp-Golomb code (H.264 / HEVC 9.2)"""
        leading_zeros = 0
        while not self.read(1):
            leading_zeros += 1
            if leading_zeros > 31:
                raise ValueError("Invalid exp-Golomb code")
        return (1 << leading_zeros) - 1 + self.read(leading_zeros)

    def read_se(self) -> int:
        """se(v): a signed exp-Golomb code"""
        value = self.read_ue()
        return (value + 1) // 2 if value & 1 else -(value // 2)

    def read_uvlc(self) -> int:
        """uvlc(): AV1's variable-length unsigned integer (AV1 specification 4.10.3)"""
        leading_zeros = 0
        while not self.read(1):
            leading_zeros += 1
        if leading_zeros >= 32:
            return (1 << 32) - 1
        return (1 << leading_zeros) - 1 + self.read(leading_zeros)

    def skip(self, bits: int) -> None:
        """Skips ``bits`` bits (fixed-length syntax elements not needed)"""
        self.read(bits)


def _rbsp(nal_payload: bytes) -> bytes:
    """The RBSP of a NAL unit payload: without the emulation prevention bytes (00 00 03 -> 00 00)"""
    return nal_payload.replace(b"\x00\x00\x03", b"\x00\x00")


def _format_units(codec: VideoEncoding.Codec, data: bytes) -> Iterator[bytes]:
    """The SPS NAL units (H.264 / HEVC: Annex B, without start code) / sequence header OBU payloads (AV1) of a codec
    configuration or packet.

    Scans up to the first picture data only: parameter sets precede the pictures of their access unit, and the picture
    data is most of a packet.
    """
    if codec is VideoEncoding.Codec.AV1:
        for obu in bitstream.av1_obus(data):
            if obu.type == bitstream.OBU_SEQUENCE_HEADER:
                yield obu.payload
            elif obu.type in (bitstream.OBU_FRAME_HEADER, bitstream.OBU_FRAME):
                return
        return
    h264 = codec is VideoEncoding.Codec.H264
    for unit in bitstream.iter_nal_units(data):
        payload = bitstream.nal_unit_payload(unit)
        if not payload:
            continue
        unit_type = bitstream.nal_unit_type(payload, h264)
        if bitstream.is_picture_data(unit_type, h264):
            return
        if unit_type == (bitstream.H264_SPS if h264 else bitstream.HEVC_SPS):
            yield payload


def _vui_color(bits: _Bits) -> VideoEncoding.Color:
    """The colour description of the VUI of an H.264 / HEVC SPS (H.264 E.1.1, HEVC E.2.1: the same layout up to it),
    read from vui_parameters_present_flag on"""
    if not bits.read_flag():  # vui_parameters_present_flag
        return VideoEncoding.Color()
    if bits.read_flag():  # aspect_ratio_info_present_flag
        extended_sar = bits.read(8) == 255  # aspect_ratio_idc == Extended_SAR
        if extended_sar:
            bits.skip(16)  # sar_width
            bits.skip(16)  # sar_height
    if bits.read_flag():  # overscan_info_present_flag
        bits.skip(1)  # overscan_appropriate_flag
    if not bits.read_flag():  # video_signal_type_present_flag
        return VideoEncoding.Color()
    bits.skip(3)  # video_format
    full_range = bits.read_flag()  # video_full_range_flag
    matrix = _H273.UNSPECIFIED
    if bits.read_flag():  # colour_description_present_flag
        bits.skip(8)  # colour_primaries
        bits.skip(8)  # transfer_characteristics
        matrix = bits.read(8)  # matrix_coefficients
    return _H273.color(matrix, full_range)


def _h264_scaling_list(bits: _Bits, size: int) -> None:
    """Skips a scaling_list() of an H.264 SPS (7.3.2.1.1.1): delta-coded, it ends when a delta makes the scale 0"""
    last_scale = next_scale = 8
    for _ in range(size):
        if next_scale:
            delta_scale = bits.read_se()
            next_scale = (last_scale + delta_scale + 256) % 256
        last_scale = next_scale or last_scale


def _h264(sps: bytes) -> VideoEncoding:
    """The encoding of an H.264 SPS NAL unit (seq_parameter_set_data(), H.264 specification 7.3.2.1.1)"""
    bits = _Bits(_rbsp(sps[1:]))  # after the 1-byte NAL unit header
    profile_idc = bits.read(8)
    bits.skip(8)  # constraint_set0..5_flag, reserved_zero_2bits
    bits.skip(8)  # level_idc
    bits.read_ue()  # seq_parameter_set_id
    chroma_format_idc, separate_colour_planes, bit_depth = 1, False, 8
    if profile_idc in _H264_HIGH_PROFILES:
        chroma_format_idc = bits.read_ue()
        if chroma_format_idc == 3:
            separate_colour_planes = bits.read_flag()
        bit_depth = bits.read_ue() + 8  # bit_depth_luma_minus8
        bits.read_ue()  # bit_depth_chroma_minus8
        bits.skip(1)  # qpprime_y_zero_transform_bypass_flag
        if bits.read_flag():  # seq_scaling_matrix_present_flag
            for index in range(8 if chroma_format_idc != 3 else 12):
                if bits.read_flag():  # seq_scaling_list_present_flag
                    _h264_scaling_list(bits, 16 if index < 6 else 64)
    bits.read_ue()  # log2_max_frame_num_minus4
    pic_order_cnt_type = bits.read_ue()
    if pic_order_cnt_type == 0:
        bits.read_ue()  # log2_max_pic_order_cnt_lsb_minus4
    elif pic_order_cnt_type == 1:
        bits.skip(1)  # delta_pic_order_always_zero_flag
        bits.read_se()  # offset_for_non_ref_pic
        bits.read_se()  # offset_for_top_to_bottom_field
        for _ in range(bits.read_ue()):  # num_ref_frames_in_pic_order_cnt_cycle
            bits.read_se()  # offset_for_ref_frame
    bits.read_ue()  # max_num_ref_frames
    bits.skip(1)  # gaps_in_frame_num_value_allowed_flag
    width_in_macroblocks = bits.read_ue() + 1  # pic_width_in_mbs_minus1
    height_in_map_units = bits.read_ue() + 1  # pic_height_in_map_units_minus1
    frame_mbs_only = bits.read_flag()
    if not frame_mbs_only:
        bits.skip(1)  # mb_adaptive_frame_field_flag
    bits.skip(1)  # direct_8x8_inference_flag
    crop_left = crop_right = crop_top = crop_bottom = 0
    if bits.read_flag():  # frame_cropping_flag
        crop_left, crop_right, crop_top, crop_bottom = (bits.read_ue() for _ in range(4))
    color = _vui_color(bits)
    # Map units are macroblock pairs of field pictures, and vertical crop units cover both fields (7.4.2.1.1)
    rows_per_map_unit = 1 if frame_mbs_only else 2
    sub_width, sub_height = _SUBSAMPLING[0 if separate_colour_planes else chroma_format_idc]
    return VideoEncoding(
        VideoEncoding.Codec.H264,
        width_in_macroblocks * 16 - sub_width * (crop_left + crop_right),
        (height_in_map_units * 16 - sub_height * (crop_top + crop_bottom)) * rows_per_map_unit,
        _CHROMA_FORMATS[chroma_format_idc],
        bit_depth,
        color,
    )


def _hevc_profile_tier_level(bits: _Bits, max_sub_layers_minus1: int) -> None:
    """Skips the profile_tier_level() of an HEVC SPS (HEVC specification 7.3.3)"""
    bits.skip(88)  # general profile: space, tier, idc, compatibility and constraint flags
    bits.skip(8)  # general_level_idc
    sub_layer_flags = [(bits.read_flag(), bits.read_flag()) for _ in range(max_sub_layers_minus1)]
    if max_sub_layers_minus1:
        bits.skip(2 * (8 - max_sub_layers_minus1))  # reserved_zero_2bits
    for profile_present, level_present in sub_layer_flags:
        if profile_present:
            bits.skip(88)  # sub-layer profile
        if level_present:
            bits.skip(8)  # sub_layer_level_idc


def _hevc_scaling_list_data(bits: _Bits) -> None:
    """Skips the scaling_list_data() of an HEVC SPS (HEVC specification 7.3.4)"""
    for size_id in range(4):
        for _ in range(0, 6, 3 if size_id == 3 else 1):  # matrix_id
            if not bits.read_flag():  # scaling_list_pred_mode_flag
                bits.read_ue()  # scaling_list_pred_matrix_id_delta
                continue
            if size_id > 1:
                bits.read_se()  # scaling_list_dc_coef_minus8
            for _ in range(min(64, 1 << (4 + (size_id << 1)))):
                bits.read_se()  # scaling_list_delta_coef


def _hevc_short_term_ref_pic_sets(bits: _Bits) -> None:
    """Skips the short-term reference picture sets of an HEVC SPS (st_ref_pic_set(), HEVC specification 7.3.7).

    Sets may be predicted from the previous set: their size depends on its number of pictures (NumDeltaPocs).
    """
    delta_poc_counts: List[int] = []
    for index in range(bits.read_ue()):  # num_short_term_ref_pic_sets
        if index and bits.read_flag():  # inter_ref_pic_set_prediction_flag
            bits.skip(1)  # delta_rps_sign
            bits.read_ue()  # abs_delta_rps_minus1
            count = 0
            for _ in range(delta_poc_counts[-1] + 1):
                used_by_current_picture = bits.read_flag()
                # use_delta_flag, present if not used by the current picture
                if used_by_current_picture or bits.read_flag():
                    count += 1
        else:
            count = bits.read_ue() + bits.read_ue()  # num_negative_pics, num_positive_pics
            for _ in range(count):
                bits.read_ue()  # delta_poc_s0_minus1 / delta_poc_s1_minus1
                bits.skip(1)  # used_by_curr_pic_s0_flag / used_by_curr_pic_s1_flag
        delta_poc_counts.append(count)


def _hevc(sps: bytes) -> VideoEncoding:
    """The encoding of an HEVC SPS NAL unit (seq_parameter_set_rbsp(), HEVC specification 7.3.2.2)"""
    bits = _Bits(_rbsp(sps[2:]))  # after the 2-byte NAL unit header
    bits.skip(4)  # sps_video_parameter_set_id
    max_sub_layers_minus1 = bits.read(3)
    bits.skip(1)  # sps_temporal_id_nesting_flag
    _hevc_profile_tier_level(bits, max_sub_layers_minus1)
    bits.read_ue()  # sps_seq_parameter_set_id
    chroma_format_idc = bits.read_ue()
    separate_colour_planes = chroma_format_idc == 3 and bits.read_flag()
    width = bits.read_ue()  # pic_width_in_luma_samples
    height = bits.read_ue()  # pic_height_in_luma_samples
    window_left = window_right = window_top = window_bottom = 0
    if bits.read_flag():  # conformance_window_flag
        window_left, window_right, window_top, window_bottom = (bits.read_ue() for _ in range(4))
    bit_depth = bits.read_ue() + 8  # bit_depth_luma_minus8
    bits.read_ue()  # bit_depth_chroma_minus8
    log2_max_pic_order_cnt_lsb = bits.read_ue() + 4
    sub_layer_ordering_info_present = bits.read_flag()
    for _ in range(0 if sub_layer_ordering_info_present else max_sub_layers_minus1, max_sub_layers_minus1 + 1):
        bits.read_ue()  # sps_max_dec_pic_buffering_minus1
        bits.read_ue()  # sps_max_num_reorder_pics
        bits.read_ue()  # sps_max_latency_increase_plus1
    for _ in range(6):
        bits.read_ue()  # coding / transform block sizes and hierarchy depths
    if bits.read_flag() and bits.read_flag():  # scaling_list_enabled_flag, sps_scaling_list_data_present_flag
        _hevc_scaling_list_data(bits)
    bits.skip(1)  # amp_enabled_flag
    bits.skip(1)  # sample_adaptive_offset_enabled_flag
    if bits.read_flag():  # pcm_enabled_flag
        bits.skip(8)  # pcm sample bit depths
        bits.read_ue()  # log2_min_pcm_luma_coding_block_size_minus3
        bits.read_ue()  # log2_diff_max_min_pcm_luma_coding_block_size
        bits.skip(1)  # pcm_loop_filter_disabled_flag
    _hevc_short_term_ref_pic_sets(bits)
    if bits.read_flag():  # long_term_ref_pics_present_flag
        for _ in range(bits.read_ue()):  # num_long_term_ref_pics_sps
            bits.skip(log2_max_pic_order_cnt_lsb)  # lt_ref_pic_poc_lsb_sps
            bits.skip(1)  # used_by_curr_pic_lt_sps_flag
    bits.skip(1)  # sps_temporal_mvp_enabled_flag
    bits.skip(1)  # strong_intra_smoothing_enabled_flag
    color = _vui_color(bits)
    sub_width, sub_height = _SUBSAMPLING[0 if separate_colour_planes else chroma_format_idc]
    return VideoEncoding(
        VideoEncoding.Codec.HEVC,
        width - sub_width * (window_left + window_right),
        height - sub_height * (window_top + window_bottom),
        _CHROMA_FORMATS[chroma_format_idc],
        bit_depth,
        color,
    )


def _av1_timing_and_operating_points(bits: _Bits) -> None:
    """Skips the timing / decoder model info and operating points of an AV1 sequence header (5.5.1 to 5.5.5)"""
    decoder_model_info_present = False
    buffer_delay_length = 0
    if bits.read_flag():  # timing_info_present_flag
        bits.skip(32)  # num_units_in_display_tick
        bits.skip(32)  # time_scale
        if bits.read_flag():  # equal_picture_interval
            bits.read_uvlc()  # num_ticks_per_picture_minus_1
        decoder_model_info_present = bits.read_flag()
        if decoder_model_info_present:
            buffer_delay_length = bits.read(5) + 1  # buffer_delay_length_minus_1
            bits.skip(32)  # num_units_in_decoding_tick
            bits.skip(5)  # buffer_removal_time_length_minus_1
            bits.skip(5)  # frame_presentation_time_length_minus_1
    initial_display_delay_present = bits.read_flag()
    for _ in range(bits.read(5) + 1):  # operating_points_cnt_minus_1
        bits.skip(12)  # operating_point_idc
        seq_level_idx = bits.read(5)
        if seq_level_idx > 7:
            bits.skip(1)  # seq_tier
        if decoder_model_info_present and bits.read_flag():  # decoder_model_present_for_this_op
            bits.skip(buffer_delay_length)  # decoder_buffer_delay
            bits.skip(buffer_delay_length)  # encoder_buffer_delay
            bits.skip(1)  # low_delay_mode_flag
        if initial_display_delay_present and bits.read_flag():  # initial_display_delay_present_for_this_op
            bits.skip(4)  # initial_display_delay_minus_1


def _av1(sequence_header: bytes) -> VideoEncoding:
    """The encoding of an AV1 sequence header OBU payload (sequence_header_obu(), AV1 specification 5.5)"""
    bits = _Bits(sequence_header)
    seq_profile = bits.read(3)
    bits.skip(1)  # still_picture
    reduced_still_picture_header = bits.read_flag()
    if reduced_still_picture_header:
        bits.skip(5)  # seq_level_idx
    else:
        _av1_timing_and_operating_points(bits)
    width_bits = bits.read(4) + 1  # frame_width_bits_minus_1
    height_bits = bits.read(4) + 1  # frame_height_bits_minus_1
    width = bits.read(width_bits) + 1  # max_frame_width_minus_1
    height = bits.read(height_bits) + 1  # max_frame_height_minus_1
    if not reduced_still_picture_header and bits.read_flag():  # frame_id_numbers_present_flag
        bits.skip(4)  # delta_frame_id_length_minus_2
        bits.skip(3)  # additional_frame_id_length_minus_1
    bits.skip(3)  # use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if not reduced_still_picture_header:
        bits.skip(4)  # enable_interintra_compound, enable_masked_compound, enable_warped_motion, enable_dual_filter
        enable_order_hint = bits.read_flag()
        if enable_order_hint:
            bits.skip(2)  # enable_jnt_comp, enable_ref_frame_mvs
        seq_choose_screen_content_tools = bits.read_flag()
        seq_force_screen_content_tools = 2 if seq_choose_screen_content_tools else bits.read(1)
        if seq_force_screen_content_tools > 0:
            seq_choose_integer_mv = bits.read_flag()
            if not seq_choose_integer_mv:
                bits.skip(1)  # seq_force_integer_mv
        if enable_order_hint:
            bits.skip(3)  # order_hint_bits_minus_1
    bits.skip(3)  # enable_superres, enable_cdef, enable_restoration
    return _av1_color_config(bits, seq_profile, width, height)


def _av1_color_config(bits: _Bits, seq_profile: int, width: int, height: int) -> VideoEncoding:
    """The encoding of the color_config() of an AV1 sequence header (AV1 specification 5.5.2)"""
    high_bitdepth = bits.read_flag()
    twelve_bit = seq_profile == 2 and high_bitdepth and bits.read_flag()
    bit_depth = 12 if twelve_bit else 10 if high_bitdepth else 8
    mono_chrome = seq_profile != 1 and bits.read_flag()  # profile 1 is 4:4:4 only
    primaries = transfer = matrix = _H273.UNSPECIFIED
    if bits.read_flag():  # color_description_present_flag
        primaries, transfer, matrix = bits.read(8), bits.read(8), bits.read(8)
    if not mono_chrome and (primaries, transfer, matrix) == _H273.SRGB:
        # sRGB is full range 4:4:4, without the flags stating it
        return VideoEncoding(
            VideoEncoding.Codec.AV1,
            width,
            height,
            VideoEncoding.ChromaFormat.YUV444,
            bit_depth,
            _H273.color(matrix, True),
        )
    color = _H273.color(matrix, bits.read_flag())  # color_range
    if mono_chrome:
        chroma_format = VideoEncoding.ChromaFormat.MONO
    elif seq_profile == 0:
        chroma_format = VideoEncoding.ChromaFormat.YUV420
    elif seq_profile == 1:
        chroma_format = VideoEncoding.ChromaFormat.YUV444
    elif bit_depth == 12:
        # Profile 2 codes the subsampling of 12-bit video only (else 4:2:2): horizontal, then vertical
        subsampling_x = bits.read_flag()
        subsampling_y = subsampling_x and bits.read_flag()
        chroma_format = (
            VideoEncoding.ChromaFormat.YUV420
            if subsampling_y
            else VideoEncoding.ChromaFormat.YUV422
            if subsampling_x
            else VideoEncoding.ChromaFormat.YUV444
        )
    else:
        chroma_format = VideoEncoding.ChromaFormat.YUV422
    return VideoEncoding(VideoEncoding.Codec.AV1, width, height, chroma_format, bit_depth, color)


_PARSERS = {VideoEncoding.Codec.H264: _h264, VideoEncoding.Codec.HEVC: _hevc, VideoEncoding.Codec.AV1: _av1}


def encodings(codec: VideoEncoding.Codec, data: bytes) -> Iterator[VideoEncoding]:
    """Returns the encodings stated by the SPS NAL units (H.264 / HEVC, Annex B) / sequence header OBUs (AV1) of a
    codec configuration or packet (before its picture data)"""
    return (_PARSERS[codec](unit) for unit in _format_units(codec, data))
