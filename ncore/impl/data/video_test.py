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

from __future__ import annotations

import dataclasses
import json
import struct
import unittest
import unittest.mock

from typing import Any, Dict, List, cast

from ncore.impl.data import video
from ncore.impl.data.video import ChromaFormat, ColorInfo, ColorRange, VideoCodec, VideoEncoding


START_CODE = b"\x00\x00\x00\x01"


def _runfile(name: str) -> str:
    from python.runfiles import Runfiles

    runfiles = Runfiles.Create()
    assert runfiles is not None
    return runfiles.Rlocation(f"_main/ncore/impl/data/testdata/video/{name}") or ""


def _length_prefixed(nals, size: int) -> bytes:
    return b"".join(len(nal).to_bytes(size, "big") + nal for nal in nals)


class TestAnnexB(unittest.TestCase):
    def test_length_prefixed_to_annexb(self) -> None:
        nals = [b"\x67\x42\x00\x1e", b"\x68\xce\x3c\x80", b"\x65" + bytes(300)]
        for size in (4, 2, 1):
            data = _length_prefixed(nals[:2], size) if size == 1 else _length_prefixed(nals, size)
            expected = b"".join(START_CODE + nal for nal in (nals[:2] if size == 1 else nals))
            with self.subTest(size=size):
                self.assertEqual(video.length_prefixed_to_annexb(data, size), expected)

    def test_length_prefixed_to_annexb_rejects_truncated_data(self) -> None:
        data = _length_prefixed([b"\x65\x01\x02"], 4)
        with self.assertRaisesRegex(ValueError, "truncated"):
            video.length_prefixed_to_annexb(data[:-1], 4)
        with self.assertRaisesRegex(ValueError, "truncated"):
            video.length_prefixed_to_annexb(data[:2], 4)
        with self.assertRaisesRegex(ValueError, "length size"):
            video.length_prefixed_to_annexb(data, 3)

    def test_parse_avcc(self) -> None:
        sps, pps = b"\x67\x64\x00\x1f\xac", b"\x68\xeb\xe3\xcb"
        avcc = (
            bytes([1, 0x64, 0x00, 0x1F, 0xFC | 3, 0xE0 | 1])
            + struct.pack(">H", len(sps))
            + sps
            + bytes([1])
            + struct.pack(">H", len(pps))
            + pps
        )
        self.assertEqual(video.parse_avcc(avcc), (4, [sps, pps]))
        with self.assertRaisesRegex(ValueError, "avcC"):
            video.parse_avcc(b"\x02" + avcc[1:])

    def test_parse_hvcc(self) -> None:
        vps, sps, pps = b"\x40\x01\x0c", b"\x42\x01\x01\x01", b"\x44\x01\xc1"
        arrays = b""
        for nal_type, nal in ((32, vps), (33, sps), (34, pps)):
            arrays += bytes([0x80 | nal_type]) + struct.pack(">H", 1) + struct.pack(">H", len(nal)) + nal
        hvcc = bytes([1]) + bytes(20) + bytes([0xF0 | 3]) + bytes([3]) + arrays
        self.assertEqual(video.parse_hvcc(hvcc), (4, [vps, sps, pps]))
        with self.assertRaisesRegex(ValueError, "hvcC"):
            video.parse_hvcc(b"\x00" + hvcc[1:])

    def test_annexb_codec_config(self) -> None:
        self.assertEqual(
            video.annexb_codec_config([b"\x67\x01", b"\x68\x02"]), START_CODE + b"\x67\x01" + START_CODE + b"\x68\x02"
        )


class TestVideoEncoding(unittest.TestCase):
    def _encoding(self, **overrides: Any) -> VideoEncoding:
        return dataclasses.replace(
            VideoEncoding(
                codec=VideoCodec.HEVC,
                codec_config=START_CODE + b"\x40\x01",
                width=1920,
                height=1080,
                chroma_format=ChromaFormat.YUV420,
                bit_depth=8,
                color=ColorInfo(),
            ),
            **overrides,
        )

    def test_serialization_roundtrip(self) -> None:
        encoding = self._encoding(color=ColorInfo(primaries=1, transfer=1, matrix=1, range=ColorRange.FULL))
        self.assertEqual(VideoEncoding.from_attrs(encoding.to_attrs(), encoding.codec_config), encoding)
        self.assertEqual(encoding.to_attrs()["codec"], "hevc")
        self.assertNotIn("codec_config", encoding.to_attrs())

    def test_codec_names(self) -> None:
        self.assertEqual([c.value for c in VideoCodec], ["h264", "hevc", "av1"])

    def test_v1_support(self) -> None:
        video.check_supported_encoding(self._encoding())
        for overrides, message in (
            ({"bit_depth": 10}, "bit depth"),
            ({"chroma_format": ChromaFormat.YUV422}, "chroma"),
            ({"width": 0}, "resolution"),
            ({"width": 7}, "even"),
            ({"codec_config": b""}, "codec configuration"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    video.check_supported_encoding(self._encoding(**overrides))

    def test_color_info_defaults_are_unspecified(self) -> None:
        self.assertEqual(ColorInfo(), ColorInfo(primaries=2, transfer=2, matrix=2, range=ColorRange.UNSPECIFIED))
        self.assertEqual([r.value for r in ColorRange], ["limited", "full", "unspecified"])

    def test_color_ranges_roundtrip(self) -> None:
        for color_range in ColorRange:
            encoding = self._encoding(color=ColorInfo(range=color_range))
            self.assertEqual(cast(Dict[str, Any], encoding.to_attrs()["color"])["range"], color_range.value)
            self.assertEqual(VideoEncoding.from_attrs(encoding.to_attrs(), encoding.codec_config), encoding)


class TestColorInfoOfCodecConfigs(unittest.TestCase):
    """The colour description stated by streams, parsed from their codec configuration (references: ffmpeg's
    trace_headers of encodes with and without colour descriptions, see testdata/video/color_configs.json)"""

    def test_parsed_color_matches_the_reference(self) -> None:
        with open(_runfile("color_configs.json")) as f:
            configs = json.load(f)
        self.assertEqual(len(configs), 7)
        for name, config in configs.items():
            with self.subTest(name=name):
                expected = config["color"]
                self.assertEqual(
                    video.color_info_of_codec_config(
                        VideoCodec(config["codec"]), bytes.fromhex(config["codec_config"])
                    ),
                    ColorInfo(
                        primaries=expected["primaries"],
                        transfer=expected["transfer"],
                        matrix=expected["matrix"],
                        range=ColorRange(expected["range"]),
                    ),
                )

    def test_parsers_reach_the_signal_type_at_the_reference_position(self) -> None:
        """The SPS parsers reach the video signal type at the bit position ffmpeg's trace_headers reports (positions
        within the NAL unit: the parsers read the RBSP after the 1-byte H.264 / 2-byte HEVC NAL unit header), so that
        misaligned parses fail even when the parsed values happen to match"""
        with open(_runfile("color_configs.json")) as f:
            configs = json.load(f)
        positions: List[int] = []
        signal_type = video._signal_type

        def spy(reader: Any) -> ColorInfo:
            positions.append(reader._position)
            return signal_type(reader)

        with unittest.mock.patch.object(video, "_signal_type", spy):
            for name, config in configs.items():
                codec = VideoCodec(config["codec"])
                if codec is VideoCodec.AV1:
                    continue
                with self.subTest(name=name):
                    positions.clear()
                    video.color_info_of_codec_config(codec, bytes.fromhex(config["codec_config"]))
                    header_bits = 8 if codec is VideoCodec.H264 else 16
                    self.assertEqual(positions, [config["signal_bit_position"] - header_bits])

    def test_invalid_configs(self) -> None:
        with self.assertRaisesRegex(ValueError, "SPS"):
            video.color_info_of_codec_config(VideoCodec.H264, START_CODE + b"\x68\x01")
        with self.assertRaisesRegex(ValueError, "sequence header"):
            video.color_info_of_codec_config(VideoCodec.AV1, b"\x12\x00")


if __name__ == "__main__":
    unittest.main()
