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

import json

import pytest

from python.runfiles import Runfiles

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding


Color = VideoEncoding.Color


def _color_configs() -> dict:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    with open(runfiles.Rlocation("test-data-video/color_configs.json") or "") as f:
        return json.load(f)


#: The reference colour descriptions (ffmpeg's trace_headers) of the colour configurations of the test data
_EXPECTED = {
    "av1_bt709_full": Color(Color.Matrix.BT709, Color.Range.FULL),
    "av1_none": Color(Color.Matrix.UNSPECIFIED, Color.Range.LIMITED),  # (AV1 always codes the range)
    "h264_bt601_full": Color(Color.Matrix.BT601, Color.Range.FULL),
    "h264_none": Color(),
    "hevc_bt2020_limited": Color(Color.Matrix.UNSPECIFIED, Color.Range.LIMITED),  # (BT.2020: not supported)
    "hevc_bt709_limited": Color(Color.Matrix.BT709, Color.Range.LIMITED),
    "hevc_range_only": Color(Color.Matrix.UNSPECIFIED, Color.Range.LIMITED),
}


def test_color_parse() -> None:
    configs = _color_configs()
    assert sorted(configs) == sorted(_EXPECTED)
    for name, config in configs.items():
        codec = VideoEncoding.Codec(config["codec"])
        assert Color.parse(codec, bytes.fromhex(config["codec_config"])) == _EXPECTED[name], name


def test_color_parse_errors() -> None:
    with pytest.raises(ValueError, match="no SPS"):
        Color.parse(VideoEncoding.Codec.H264, b"\x00\x00\x00\x01\x68\x01")
    with pytest.raises(ValueError, match="sequence header"):
        Color.parse(VideoEncoding.Codec.AV1, b"\x12\x00")


def test_encoding_attrs_round_trip() -> None:
    encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32, color=Color(Color.Matrix.BT601, Color.Range.FULL))
    assert VideoEncoding._from_attrs(encoding._to_attrs()) == encoding
    encoding._check_supported()
    for invalid in (
        VideoEncoding(VideoEncoding.Codec.HEVC, 63, 32),
        VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32, bit_depth=10),
    ):
        with pytest.raises(ValueError):
            invalid._check_supported()


def test_clip_wanted_frames() -> None:
    encoding = VideoEncoding(VideoEncoding.Codec.H264, 4, 2)
    packets = ((-1, 0, b"a"), (7, 1, b"b"), (9, 3, b"c"), (8, 2, b"d"))
    assert EncodedVideoClip(encoding, b"", packets, (7, 9)).wanted_frame_indices == (7, 9)
    for wanted in ((9, 7), (7, 7), (10,), (-1,)):
        with pytest.raises(ValueError, match="Wanted frames"):
            EncodedVideoClip(encoding, b"", packets, wanted)
