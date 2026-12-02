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

import tempfile
import unittest

import numpy as np

from python.runfiles import Runfiles
from upath import UPath

from ncore.data.decoders import ChromaFormat, ColorInfo, ColorRange, VideoCodec
from ncore.data.v4 import CameraVideoSensorComponent, SequenceComponentGroupsReader, SequenceComponentGroupsWriter
from ncore.geometry import HalfClosedInterval
from tools.data_converter.video_passthrough import demux_to_packets, write_video_camera


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None


def _testdata(name: str) -> str:
    assert _RUNFILES is not None
    return _RUNFILES.Rlocation(f"_main/tools/data_converter/testdata/{name}") or ""


class TestVideoPassthrough(unittest.TestCase):
    def test_demux_is_lossless(self) -> None:
        """The demuxed packets are the container's bitstream, unchanged (up to the Annex B framing)"""
        encoding, packets = demux_to_packets(_testdata("hevc_open_gop.mp4"))
        packets = list(packets)

        self.assertEqual(encoding.codec, VideoCodec.HEVC)
        self.assertEqual((encoding.width, encoding.height), (192, 144))
        self.assertEqual((encoding.chroma_format, encoding.bit_depth), (ChromaFormat.YUV420, 8))
        self.assertEqual(len(packets), 24)
        self.assertTrue(packets[0].is_keyframe)
        self.assertEqual(sorted(p.display_rank for p in packets), list(range(24)))
        # (the reference: ffmpeg -c copy -bsf:v hevc_mp4toannexb, which also prepends the parameter sets to the
        # first packet)
        with open(_testdata("hevc_open_gop.annexb"), "rb") as f:
            reference = f.read()
        self.assertEqual(encoding.codec_config + b"".join(p.data for p in packets), reference)

    def test_write_video_camera(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(directory),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(10_000, 20_000),
                generic_meta_data={},
            )
            camera_writer = writer.register_component_writer(CameraVideoSensorComponent.Writer, "camera")
            # end-of-frame timestamps (display order): frames 0..23 at 1000 us intervals from 5000 us
            timestamps = np.arange(24, dtype=np.int64) * 1_000 + 5_000
            stored = write_video_camera(camera_writer, _testdata("hevc_open_gop.mp4"), timestamps, shutter_delay_us=100)
            reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
                CameraVideoSensorComponent.Reader
            )["camera"]

        # frames within the sequence time range: end timestamps 10100.. 19000 (start = end - 100 within range)
        in_range = [t for t in timestamps if 10_000 <= t - 100 and t < 20_000]
        self.assertEqual(stored, len(in_range))
        self.assertEqual(reader.frames_count, len(in_range))
        np.testing.assert_array_equal(reader.frames_timestamps_us[:, 1], in_range)
        np.testing.assert_array_equal(reader.frames_timestamps_us[:, 0], np.array(in_range) - 100)
        # all GOPs needed to decode the frames in range are kept (the first one partially out of range)
        self.assertGreaterEqual(reader.gop_count, 2)

    def test_color_is_stored_as_stated_by_the_stream(self) -> None:
        """The fixture states BT.709 limited range"""
        encoding, _ = demux_to_packets(_testdata("hevc_open_gop.mp4"))
        self.assertEqual(encoding.color, ColorInfo(primaries=1, transfer=1, matrix=1, range=ColorRange.LIMITED))

    def test_timestamp_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(directory),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(0, 100_000),
                generic_meta_data={},
            )
            camera_writer = writer.register_component_writer(CameraVideoSensorComponent.Writer, "camera")
            with self.assertRaisesRegex(ValueError, "24 frames"):
                write_video_camera(camera_writer, _testdata("hevc_open_gop.mp4"), np.arange(23), shutter_delay_us=0)


if __name__ == "__main__":
    unittest.main()
