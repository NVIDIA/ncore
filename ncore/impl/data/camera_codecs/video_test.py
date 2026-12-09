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
import unittest
import unittest.mock

from typing import List, Tuple, cast

import numpy as np

from ncore.impl.data.camera_codecs import video
from ncore.impl.data.camera_codecs.video import VideoEncoding
from ncore.impl.data.json_types import JsonDocument


START_CODE = b"\x00\x00\x00\x01"


def _runfile(name: str) -> str:
    from python.runfiles import Runfiles

    runfiles = Runfiles.Create()
    assert runfiles is not None
    return runfiles.Rlocation(f"test-data-video/{name}") or ""


class TestVideoEncoding(unittest.TestCase):
    def _encoding(self, **overrides: object) -> VideoEncoding:
        return dataclasses.replace(
            VideoEncoding(
                codec=VideoEncoding.Codec.HEVC,
                codec_config=START_CODE + b"\x40\x01",
                width=1920,
                height=1080,
                chroma_format=VideoEncoding.ChromaFormat.YUV420,
                bit_depth=8,
                color=VideoEncoding.Color(),
            ),
            **overrides,
        )

    def test_serialization_roundtrip(self) -> None:
        encoding = self._encoding(
            color=VideoEncoding.Color(primaries=1, transfer=1, matrix=1, range=VideoEncoding.Color.Range.FULL)
        )
        self.assertEqual(VideoEncoding.from_attrs(encoding.to_attrs(), encoding.codec_config), encoding)
        self.assertEqual(encoding.to_attrs()["codec"], "hevc")
        self.assertNotIn("codec_config", encoding.to_attrs())

    def test_codec_names(self) -> None:
        self.assertEqual([c.value for c in VideoEncoding.Codec], ["h264", "hevc", "av1"])

    def test_v1_support(self) -> None:
        self._encoding().check_supported()
        for overrides, message in (
            ({"bit_depth": 10}, "bit depth"),
            ({"chroma_format": VideoEncoding.ChromaFormat.YUV422}, "chroma"),
            ({"width": 0}, "resolution"),
            ({"width": 7}, "even"),
            ({"codec_config": b""}, "codec configuration"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    self._encoding(**overrides).check_supported()

    def test_color_info_defaults_are_unspecified(self) -> None:
        self.assertEqual(
            VideoEncoding.Color(),
            VideoEncoding.Color(primaries=2, transfer=2, matrix=2, range=VideoEncoding.Color.Range.UNSPECIFIED),
        )
        self.assertEqual([r.value for r in VideoEncoding.Color.Range], ["limited", "full", "unspecified"])

    def test_color_ranges_roundtrip(self) -> None:
        for color_range in VideoEncoding.Color.Range:
            encoding = self._encoding(color=VideoEncoding.Color(range=color_range))
            self.assertEqual(cast(JsonDocument, encoding.to_attrs()["color"])["range"], color_range.value)
            self.assertEqual(VideoEncoding.from_attrs(encoding.to_attrs(), encoding.codec_config), encoding)


class TestEncodedVideoClip(unittest.TestCase):
    ENCODING = VideoEncoding(
        codec=VideoEncoding.Codec.H264,
        codec_config=START_CODE + b"\x67",
        width=4,
        height=2,
        chroma_format=VideoEncoding.ChromaFormat.YUV420,
        bit_depth=8,
        color=VideoEncoding.Color(),
    )
    #: A clip of a decode-only packet and the packets of camera frames 7 to 10 (in decode order: frame index, display
    #: rank, data)
    PACKETS = ((-1, 0, b"a"), (7, 1, b"b"), (10, 4, b"c"), (8, 2, b"d"), (9, 3, b"e"))

    def test_clip_validation(self) -> None:
        for wanted, message in (
            ((), "at least one"),
            ((9, 8), "strictly increasing"),
            ((8, 8), "strictly increasing"),
            ((8, 11), r"\[11\] have no packets"),
            ((-1,), r"\[-1\] have no packets"),
        ):
            with self.subTest(wanted=wanted), self.assertRaisesRegex(ValueError, message):
                video.EncodedVideoClip(self.ENCODING, self.PACKETS, wanted)
        # (display ranks identify the images decoded from the packets: unique, also of decode-only packets)
        with self.assertRaisesRegex(ValueError, "display ranks .* unique"):
            video.EncodedVideoClip(self.ENCODING, ((-1, 3, b"a"), *self.PACKETS[1:]), (8,))

    def test_frame_indices_are_normalized_to_ints(self) -> None:
        """Frame indices of any integer type (e.g., numpy integers of index arrays) are stored as ints"""
        # (numpy integers where ints are declared: the normalization under test)
        packets = tuple(
            (cast(int, np.int64(frame_index)), cast(int, np.int32(rank)), data)
            for frame_index, rank, data in self.PACKETS
        )
        wanted = (cast(int, np.int64(8)), cast(int, np.int32(10)))
        clip = video.EncodedVideoClip(self.ENCODING, packets, wanted)
        self.assertEqual(clip.wanted_frame_indices, (8, 10))
        self.assertEqual([type(frame_index) for frame_index in clip.wanted_frame_indices], [int, int])
        self.assertEqual([type(frame_index) for frame_index, _, _ in clip.packets], [int] * len(self.PACKETS))
        self.assertEqual([type(rank) for _, rank, _ in clip.packets], [int] * len(self.PACKETS))
        self.assertEqual(clip, video.EncodedVideoClip(self.ENCODING, self.PACKETS, (8, 10)))
        for wanted in ((8.0,), ("8",)):
            with self.subTest(wanted=wanted), self.assertRaisesRegex(TypeError, "integers"):
                video.EncodedVideoClip(self.ENCODING, self.PACKETS, cast(Tuple[int, ...], wanted))

    def test_sparse_wanted_frames(self) -> None:
        """Clips may decode any subset of their frames (global camera frame indices, ascending)"""
        for wanted in ((7, 8, 9, 10), (8,), (7, 10)):
            with self.subTest(wanted=wanted):
                self.assertEqual(
                    video.EncodedVideoClip(self.ENCODING, self.PACKETS, wanted).wanted_frame_indices, wanted
                )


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
                    VideoEncoding.Color.of_codec_config(
                        VideoEncoding.Codec(config["codec"]), bytes.fromhex(config["codec_config"])
                    ),
                    VideoEncoding.Color(
                        primaries=expected["primaries"],
                        transfer=expected["transfer"],
                        matrix=expected["matrix"],
                        range=VideoEncoding.Color.Range(expected["range"]),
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

        def spy(reader: video._BitReader) -> VideoEncoding.Color:
            positions.append(reader._position)
            return signal_type(reader)

        with unittest.mock.patch.object(video, "_signal_type", spy):
            for name, config in configs.items():
                codec = VideoEncoding.Codec(config["codec"])
                if codec is VideoEncoding.Codec.AV1:
                    continue
                with self.subTest(name=name):
                    positions.clear()
                    VideoEncoding.Color.of_codec_config(codec, bytes.fromhex(config["codec_config"]))
                    header_bits = 8 if codec is VideoEncoding.Codec.H264 else 16
                    self.assertEqual(positions, [config["signal_bit_position"] - header_bits])

    def test_invalid_configs(self) -> None:
        with self.assertRaisesRegex(ValueError, "SPS"):
            VideoEncoding.Color.of_codec_config(VideoEncoding.Codec.H264, START_CODE + b"\x68\x01")
        with self.assertRaisesRegex(ValueError, "sequence header"):
            VideoEncoding.Color.of_codec_config(VideoEncoding.Codec.AV1, b"\x12\x00")


if __name__ == "__main__":
    unittest.main()
