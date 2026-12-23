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

import dataclasses
import json

import pytest

from python.runfiles import Runfiles

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.json_types import JsonDocument


Color = VideoEncoding.Color


def _color_configs() -> dict:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    with open(runfiles.Rlocation("test-data-video/color_configs.json") or "") as f:
        return json.load(f)


#: The reference encodings (ffmpeg's trace_headers / ffprobe) of the codec configurations of the test data: width,
#: height, chroma format, bit depth, matrix, range (H.264 / HEVC of 100x60 frames: cropped; AV1 codes the range always,
#: and sRGB as 4:4:4 full range)
_EXPECTED = {
    "av1_10bit": (100, 60, "yuv420", 10, "unspecified", "limited"),
    "av1_12bit_yuv422": (100, 60, "yuv422", 12, "unspecified", "limited"),
    "av1_bt709_full": (192, 144, "yuv420", 8, "bt709", "full"),
    "av1_mono": (100, 60, "mono", 8, "unspecified", "full"),
    "av1_none": (192, 144, "yuv420", 8, "unspecified", "limited"),
    "av1_srgb": (100, 60, "yuv444", 8, "identity", "full"),
    "av1_timing_decoder_model": (100, 60, "yuv420", 8, "unspecified", "limited"),
    "av1_timing_equal_interval": (100, 60, "yuv420", 8, "unspecified", "limited"),
    "av1_two_operating_points": (100, 60, "yuv420", 8, "unspecified", "limited"),
    "av1_yuv444": (100, 60, "yuv444", 8, "unspecified", "limited"),
    "h264_bt601_full": (192, 144, "yuv420", 8, "bt601", "full"),
    "h264_full_range": (100, 60, "yuv420", 8, "unspecified", "full"),
    "h264_high10_crop": (100, 60, "yuv420", 10, "unspecified", "unspecified"),
    "h264_interlaced": (100, 60, "yuv420", 8, "unspecified", "unspecified"),
    "h264_mono": (100, 60, "mono", 8, "unspecified", "full"),
    "h264_none": (192, 144, "yuv420", 8, "unspecified", "unspecified"),
    "h264_yuv444": (100, 60, "yuv444", 8, "unspecified", "unspecified"),
    "hevc_bt2020_limited": (192, 144, "yuv420", 8, "unspecified", "limited"),  # BT.2020: not supported
    "hevc_bt601_full": (100, 60, "yuv420", 8, "bt601", "full"),
    "hevc_bt709_limited": (192, 144, "yuv420", 8, "bt709", "limited"),
    "hevc_main10_crop": (100, 60, "yuv420", 10, "unspecified", "limited"),
    "hevc_range_only": (192, 144, "yuv420", 8, "unspecified", "limited"),
    "hevc_yuv422": (100, 60, "yuv422", 8, "unspecified", "limited"),
}


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_parse(name: str) -> None:
    config = _color_configs()[name]
    codec = VideoEncoding.Codec(config["codec"])
    width, height, chroma_format, bit_depth, matrix, range_ = _EXPECTED[name]
    color = Color(Color.Matrix(matrix), Color.Range(range_))
    expected = VideoEncoding(codec, width, height, VideoEncoding.ChromaFormat(chroma_format), bit_depth, color)
    assert VideoEncoding.parse(codec, bytes.fromhex(config["codec_config"])) == expected


def test_parse_errors() -> None:
    assert sorted(_color_configs()) == sorted(_EXPECTED)
    with pytest.raises(ValueError, match="no SPS"):
        VideoEncoding.parse(VideoEncoding.Codec.H264, b"\x00\x00\x00\x01\x68\x01")
    with pytest.raises(ValueError, match="sequence header"):
        VideoEncoding.parse(VideoEncoding.Codec.AV1, b"\x12\x00")


def test_encoding_attrs() -> None:
    """The stored layout of encodings (the attributes of stored videos, see the data formats)"""
    encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32, color=Color(Color.Matrix.BT601, Color.Range.FULL))
    attrs: JsonDocument = {
        "codec": "HEVC",
        "width": 64,
        "height": 32,
        "chroma_format": "YUV420",
        "bit_depth": 8,
        "color": {"matrix": "BT601", "range": "FULL"},
    }
    assert encoding._to_attrs() == attrs
    assert VideoEncoding._from_attrs(attrs) == encoding
    # Stored by member name (as the label schema's enums): unknown names (e.g., of newer versions of NCore) raise
    for key, value in (("codec", "VVC"), ("chroma_format", "yuv420")):
        with pytest.raises(ValueError, match=f"Unknown .*{value!r}"):
            VideoEncoding._from_attrs({**attrs, key: value})
    encoding._check_supported()
    encoding._check_camera_supported()
    dataclasses.replace(encoding, bit_depth=10)._check_supported()
    # Stored: monochrome, 4:2:0 and 4:4:4 of 8 to 12 bits (odd sizes of other than 4:2:0); video cameras: 4:2:0 only
    for chroma_format in (VideoEncoding.ChromaFormat.MONO, VideoEncoding.ChromaFormat.YUV444):
        for bit_depth in (8, 10, 12):
            stored = dataclasses.replace(encoding, chroma_format=chroma_format, bit_depth=bit_depth, width=63)
            stored._check_supported()
            with pytest.raises(ValueError, match="of a video camera, only yuv420"):
                stored._check_camera_supported()
    for invalid in (
        dataclasses.replace(encoding, width=63),
        dataclasses.replace(encoding, width=0, chroma_format=VideoEncoding.ChromaFormat.YUV444),
        dataclasses.replace(encoding, chroma_format=VideoEncoding.ChromaFormat.YUV422),
        dataclasses.replace(encoding, bit_depth=9),
    ):
        for check in (invalid._check_supported, invalid._check_camera_supported):
            with pytest.raises(ValueError):
                check()


def test_clip_wanted_frames() -> None:
    encoding = VideoEncoding(VideoEncoding.Codec.H264, 4, 2)
    Packet = EncodedVideoClip.Packet
    packets = (Packet(b"a", -1, 0), Packet(b"b", 7, 1), Packet(b"c", 9, 3), Packet(b"d", 8, 2))
    assert EncodedVideoClip(encoding, b"", packets, (7, 9)).wanted_frame_indices == (7, 9)
    for wanted in ((9, 7), (7, 7), (10,), (-1,)):
        with pytest.raises(ValueError, match="Wanted frames"):
            EncodedVideoClip(encoding, b"", packets, wanted)


def test_packet_types_share_their_field_order() -> None:
    """Clip packets and writer packets order their fields alike (data first, display rank last) and are frozen
    dataclasses: positional construction agrees, and packets aren't tuples (no order-dependent unpacking)"""
    clip_fields = [field.name for field in dataclasses.fields(EncodedVideoClip.Packet)]
    writer_fields = [field.name for field in dataclasses.fields(VideoPacket)]
    assert clip_fields == ["data", "frame_index", "display_rank"]
    assert writer_fields == ["data", "is_keyframe", "display_rank"]
    packet = EncodedVideoClip.Packet(b"x", 7, 3)
    assert (packet.data, packet.frame_index, packet.display_rank) == (b"x", 7, 3)
    assert not isinstance(packet, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(packet, "display_rank", 4)
