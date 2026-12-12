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

"""Video encodings, packets and encoded video clips of video cameras (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import enum

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple

from ncore.impl.data.json_types import JsonDocument, JsonDocumentLike
from ncore.impl.data.types import DLPackArray


if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


@dataclass(frozen=True)
class VideoEncoding:
    """The encoding of the video of a video camera"""

    class Codec(str, enum.Enum):
        """Video codecs (values as stored)"""

        H264 = "h264"
        HEVC = "hevc"
        AV1 = "av1"

    class ChromaFormat(str, enum.Enum):
        """Chroma subsampling of video frames (values as stored; video cameras store 4:2:0 video)"""

        MONO = "mono"
        YUV420 = "yuv420"
        YUV422 = "yuv422"
        YUV444 = "yuv444"

    @dataclass(frozen=True)
    class Color:
        """The colour description of a video as stated by its stream (see :meth:`parse`)"""

        class Matrix(str, enum.Enum):
            """The YUV to RGB matrix (values as stored)"""

            BT709 = "bt709"
            BT601 = "bt601"
            #: Not stated by the stream, or another matrix
            UNSPECIFIED = "unspecified"

        class Range(str, enum.Enum):
            """The value range of the YUV samples (values as stored)"""

            #: Luma in [16, 235], chroma in [16, 240] (8-bit), the usual range of camera video
            LIMITED = "limited"
            #: Samples in [0, 255] (8-bit)
            FULL = "full"
            UNSPECIFIED = "unspecified"

        matrix: VideoEncoding.Color.Matrix = Matrix.UNSPECIFIED
        range: VideoEncoding.Color.Range = Range.UNSPECIFIED

        @staticmethod
        def parse(codec: VideoEncoding.Codec, codec_config: bytes) -> VideoEncoding.Color:
            """Returns the colour description stated by a codec configuration (H.264 / HEVC: the VUI of the SPS, AV1:
            the sequence header). Raises ValueError for configurations without SPS / sequence header."""
            if codec is VideoEncoding.Codec.AV1:
                return _av1_color(codec_config)
            h264 = codec is VideoEncoding.Codec.H264
            for unit in codec_config.split(b"\x00\x00\x01")[1:]:
                unit = unit.rstrip(b"\x00")  # (the leading zero of the next 4-byte start code)
                if unit and ((unit[0] & 0x1F) == 7 if h264 else (unit[0] >> 1) & 0x3F == 33):
                    return _h264_color(unit) if h264 else _hevc_color(unit)
            raise ValueError(f"The {codec.value} codec configuration has no SPS")

    codec: VideoEncoding.Codec
    width: int
    height: int
    chroma_format: VideoEncoding.ChromaFormat = ChromaFormat.YUV420
    bit_depth: int = 8
    color: VideoEncoding.Color = field(default_factory=lambda: VideoEncoding.Color())

    def _check_supported(self) -> None:
        """Raises ValueError for encodings video cameras can't store (8-bit 4:2:0 video of even resolution only)"""
        if self.chroma_format is not VideoEncoding.ChromaFormat.YUV420 or self.bit_depth != 8:
            raise ValueError(f"Unsupported {self.chroma_format.value} {self.bit_depth}-bit video, only 8-bit yuv420")
        if self.width <= 0 or self.height <= 0 or self.width % 2 or self.height % 2:
            raise ValueError(f"Invalid resolution {self.width}x{self.height} of 4:2:0 video")

    def _to_attrs(self) -> JsonDocument:
        return {
            "codec": self.codec.value,
            "width": self.width,
            "height": self.height,
            "chroma_format": self.chroma_format.value,
            "bit_depth": self.bit_depth,
            "color": {"matrix": self.color.matrix.value, "range": self.color.range.value},
        }

    @staticmethod
    def _from_attrs(attrs: Dict[str, Any]) -> VideoEncoding:
        color = attrs["color"]
        return VideoEncoding(
            VideoEncoding.Codec(attrs["codec"]),
            attrs["width"],
            attrs["height"],
            VideoEncoding.ChromaFormat(attrs["chroma_format"]),
            attrs["bit_depth"],
            VideoEncoding.Color(VideoEncoding.Color.Matrix(color["matrix"]), VideoEncoding.Color.Range(color["range"])),
        )


@dataclass(frozen=True)
class VideoPacket:
    """A packet of a video (one compressed frame), as written to video cameras in decode order"""

    #: The packet's data, in the container-free form of the codec (H.264 / HEVC: Annex B, AV1: OBUs)
    data: bytes = field(repr=False)
    #: True for packets starting a GOP (H.264 / HEVC: IDR / CRA, AV1: key frames)
    is_keyframe: bool
    #: The rank of the packet's frame in display order (unique within the video)
    display_rank: int
    #: Start / end timestamps of the packet's frame [2] uint64 (None, or outside of the sequence: decode-only packet)
    frame_timestamps_us: Optional[npt.NDArray[np.uint64]] = None
    #: Generic data and meta-data of the frame
    generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None
    generic_meta_data: Optional[JsonDocumentLike] = None


@dataclass(frozen=True)
class EncodedVideoClip:
    """An encoded video clip: a run of whole GOPs decodable on its own, and the frames to decode from it"""

    encoding: VideoEncoding
    #: Parameter sets (H.264 / HEVC, Annex B) / sequence header (AV1) to feed before the first packet
    codec_config: bytes = field(repr=False)
    #: (frame index (-1: decode-only), display rank, data) of the packets in decode order
    packets: Tuple[Tuple[int, int, bytes], ...] = field(repr=False)
    #: The frame indices of the frames to decode, ascending
    wanted_frame_indices: Tuple[int, ...]

    def __post_init__(self) -> None:
        wanted = self.wanted_frame_indices
        frames = {frame_index for frame_index, _, _ in self.packets if frame_index >= 0}
        if list(wanted) != sorted(set(wanted)) or not frames.issuperset(wanted):
            raise ValueError(f"Wanted frames {wanted} are not ascending frames of the clip's packets")


class VideoDecoder(Protocol):
    """A decoder of encoded video clips (see :mod:`ncore.data.camera_codecs`)"""

    def supports(self, encoding: VideoEncoding) -> bool:
        """Returns true if the decoder decodes videos of the encoding"""
        raise NotImplementedError

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        """Decodes the images of the wanted frames of a clip to RGB arrays [H, W, 3] uint8 (in the decoder's device
        memory), in the order of the wanted frames. The arrays must be new ones, not reused by the decoder: reads
        cache them."""
        raise NotImplementedError


# Colour descriptions of codec configurations (H.264 / HEVC SPS VUI, AV1 sequence header)

#: H.273 matrix coefficients of the matrices
_H273_MATRICES = {
    1: VideoEncoding.Color.Matrix.BT709,
    5: VideoEncoding.Color.Matrix.BT601,
    6: VideoEncoding.Color.Matrix.BT601,
}


def _color(matrix: int, full_range: Optional[bool]) -> VideoEncoding.Color:
    Range = VideoEncoding.Color.Range
    return VideoEncoding.Color(
        _H273_MATRICES.get(matrix, VideoEncoding.Color.Matrix.UNSPECIFIED),
        Range.UNSPECIFIED if full_range is None else Range.FULL if full_range else Range.LIMITED,
    )


class _Bits:
    """Reads bits and exp-Golomb codes of RBSP data"""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._position = 0

    def u(self, bits: int) -> int:
        value = 0
        for _ in range(bits):
            if self._position >> 3 >= len(self._data):
                raise ValueError("Truncated codec configuration")
            value = (value << 1) | ((self._data[self._position >> 3] >> (7 - (self._position & 7))) & 1)
            self._position += 1
        return value

    def ue(self) -> int:
        zeros = 0
        while not self.u(1):
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid exp-Golomb code")
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self) -> int:
        value = self.ue()
        return (value + 1) // 2 if value & 1 else -(value // 2)


def _rbsp(nal_payload: bytes) -> bytes:
    """Removes emulation prevention bytes (00 00 03 -> 00 00)"""
    return nal_payload.replace(b"\x00\x00\x03", b"\x00\x00")


def _vui_color(bits: _Bits) -> VideoEncoding.Color:
    """The colour description of an H.264 / HEVC VUI (from vui_parameters_present_flag on)"""
    if not bits.u(1):  # vui_parameters_present_flag
        return VideoEncoding.Color()
    if bits.u(1) and bits.u(8) == 255:  # aspect_ratio_info_present_flag, aspect_ratio_idc == Extended_SAR
        bits.u(32)
    if bits.u(1):  # overscan_info_present_flag
        bits.u(1)
    return _signal_type(bits)


def _signal_type(bits: _Bits) -> VideoEncoding.Color:
    """The colour description of a VUI video signal type (from video_signal_type_present_flag on)"""
    if not bits.u(1):
        return VideoEncoding.Color()
    bits.u(3)  # video_format
    full_range = bool(bits.u(1))
    matrix = bits.u(24) & 0xFF if bits.u(1) else 2  # (colour primaries, transfer, matrix coefficients)
    return _color(matrix, full_range)


def _h264_color(sps: bytes) -> VideoEncoding.Color:
    bits = _Bits(_rbsp(sps[1:]))
    profile_idc = bits.u(8)
    bits.u(16)  # constraint flags, level_idc
    bits.ue()  # seq_parameter_set_id
    if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
        chroma_format_idc = bits.ue()
        if chroma_format_idc == 3:
            bits.u(1)  # separate_colour_plane_flag
        bits.ue(), bits.ue(), bits.u(1)  # bit depths, qpprime_y_zero_transform_bypass_flag
        if bits.u(1):  # seq_scaling_matrix_present_flag
            for i in range(8 if chroma_format_idc != 3 else 12):
                if bits.u(1):
                    last = next_scale = 8
                    for _ in range(16 if i < 6 else 64):
                        if next_scale:
                            next_scale = (last + bits.se() + 256) % 256
                        last = next_scale or last
    bits.ue()  # log2_max_frame_num_minus4
    pic_order_cnt_type = bits.ue()
    if pic_order_cnt_type == 0:
        bits.ue()
    elif pic_order_cnt_type == 1:
        bits.u(1), bits.se(), bits.se()
        for _ in range(bits.ue()):
            bits.se()
    bits.ue(), bits.u(1), bits.ue(), bits.ue()  # max_num_ref_frames, gaps, width / height in macroblocks
    if not bits.u(1):  # frame_mbs_only_flag
        bits.u(1)
    bits.u(1)  # direct_8x8_inference_flag
    if bits.u(1):  # frame_cropping_flag
        for _ in range(4):
            bits.ue()
    return _vui_color(bits)


def _hevc_color(sps: bytes) -> VideoEncoding.Color:
    bits = _Bits(_rbsp(sps[2:]))
    bits.u(4)  # sps_video_parameter_set_id
    max_sub_layers_minus1 = bits.u(3)
    bits.u(1)  # sps_temporal_id_nesting_flag
    bits.u(88 + 8)  # general profile / tier / level
    sub_layers = [(bits.u(1), bits.u(1)) for _ in range(max_sub_layers_minus1)]
    if max_sub_layers_minus1:
        bits.u(2 * (8 - max_sub_layers_minus1))  # reserved_zero_2bits
    for profile_present, level_present in sub_layers:
        bits.u(88 * profile_present + 8 * level_present)
    bits.ue()  # sps_seq_parameter_set_id
    if bits.ue() == 3:  # chroma_format_idc
        bits.u(1)
    bits.ue(), bits.ue()  # width / height
    if bits.u(1):  # conformance_window_flag
        for _ in range(4):
            bits.ue()
    bits.ue(), bits.ue()  # bit depths
    log2_max_poc_lsb = bits.ue() + 4
    for _ in range(0 if bits.u(1) else max_sub_layers_minus1, max_sub_layers_minus1 + 1):
        bits.ue(), bits.ue(), bits.ue()  # (sub-layer ordering info)
    for _ in range(6):
        bits.ue()  # (coding / transform block sizes and depths)
    if bits.u(1) and bits.u(1):  # scaling_list_enabled_flag, sps_scaling_list_data_present_flag
        for size_id in range(4):
            for _ in range(0, 6, 3 if size_id == 3 else 1):
                if not bits.u(1):  # scaling_list_pred_mode_flag
                    bits.ue()
                    continue
                if size_id > 1:
                    bits.se()
                for _ in range(min(64, 1 << (4 + (size_id << 1)))):
                    bits.se()
    bits.u(2)  # amp_enabled_flag, sample_adaptive_offset_enabled_flag
    if bits.u(1):  # pcm_enabled_flag
        bits.u(8), bits.ue(), bits.ue(), bits.u(1)
    delta_pocs: List[int] = []
    for index in range(bits.ue()):  # (short-term reference picture sets)
        if index and bits.u(1):  # inter_ref_pic_set_prediction_flag
            bits.u(1), bits.ue()
            delta_pocs.append(sum(1 for _ in range(delta_pocs[-1] + 1) if bits.u(1) or bits.u(1)))
        else:
            count = bits.ue() + bits.ue()
            for _ in range(count):
                bits.ue(), bits.u(1)
            delta_pocs.append(count)
    if bits.u(1):  # long_term_ref_pics_present_flag
        for _ in range(bits.ue()):
            bits.u(log2_max_poc_lsb + 1)
    bits.u(2)  # sps_temporal_mvp_enabled_flag, strong_intra_smoothing_enabled_flag
    return _vui_color(bits)


def _av1_color(obu: bytes) -> VideoEncoding.Color:
    """The colour description of an AV1 sequence header OBU (AV1 specification 5.5)"""
    if not obu or (obu[0] >> 3) & 0xF != 1:
        raise ValueError("The av1 codec configuration has no sequence header")
    offset = 2 if obu[0] & 0x4 else 1  # (obu_extension_flag)
    if obu[0] & 0x2:  # (obu_has_size_field: leb128 size)
        while obu[offset] & 0x80:
            offset += 1
        offset += 1
    bits = _Bits(obu[offset:])
    seq_profile = bits.u(3)
    bits.u(1)  # still_picture
    reduced = bits.u(1)
    if reduced:
        bits.u(5)
    else:
        decoder_model_info = False
        buffer_delay_length = 0
        if bits.u(1):  # timing_info_present_flag
            bits.u(64)
            if bits.u(1):  # equal_picture_interval (uvlc)
                zeros = 0
                while not bits.u(1) and zeros < 32:
                    zeros += 1
                bits.u(zeros if zeros < 32 else 0)
            decoder_model_info = bool(bits.u(1))
            if decoder_model_info:
                buffer_delay_length = bits.u(5) + 1
                bits.u(42)
        initial_display_delay = bits.u(1)
        for _ in range(bits.u(5) + 1):  # (operating points)
            bits.u(12)
            if bits.u(5) > 7:
                bits.u(1)
            if decoder_model_info and bits.u(1):
                bits.u(2 * buffer_delay_length + 1)
            if initial_display_delay and bits.u(1):
                bits.u(4)
    width_bits, height_bits = bits.u(4) + 1, bits.u(4) + 1
    bits.u(width_bits + height_bits)
    if not reduced and bits.u(1):  # frame_id_numbers_present_flag
        bits.u(7)
    bits.u(3)
    if not reduced:
        bits.u(4)
        order_hint = bits.u(1)
        if order_hint:
            bits.u(2)
        screen_content_tools = 2 if bits.u(1) else bits.u(1)
        if screen_content_tools and not bits.u(1):
            bits.u(1)
        if order_hint:
            bits.u(3)
    bits.u(3)
    # color_config()
    if bits.u(1) and seq_profile == 2:  # high_bitdepth
        bits.u(1)
    mono_chrome = bits.u(1) if seq_profile != 1 else 0
    primaries, transfer, matrix = (bits.u(8), bits.u(8), bits.u(8)) if bits.u(1) else (2, 2, 2)
    if not mono_chrome and (primaries, transfer, matrix) == (1, 13, 0):  # (sRGB: full range, not coded)
        return _color(matrix, True)
    return _color(matrix, bool(bits.u(1)))
