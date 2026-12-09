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

import os
import tempfile
import unittest
import unittest.mock

from typing import Any, Iterator, Optional

import numpy as np

from python.runfiles import Runfiles
from upath import UPath

from ncore.data.camera_codecs import VideoEncoding
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceComponentGroupsWriter, VideoCameraSensorComponent
from ncore.geometry import HalfClosedInterval
from ncore.impl.data.camera_codecs.nvc import PyNvVideoCodecDecoder
from tools.data_converter import video_passthrough
from tools.data_converter.video_passthrough import (
    _annexb_nal_units,
    _nal_unit_type,
    _split_parameter_sets,
    decode_rgb_images,
    demux_to_packets,
    write_video_camera,
)


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None


#: GPU tests can be skipped (e.g., on CPU-only runners: bazel test --config=no-gpu)
NO_GPU = os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE")


def _testdata(name: str) -> str:
    assert _RUNFILES is not None
    return _RUNFILES.Rlocation(f"test-data-video/{name}") or ""


class TestVideoPassthrough(unittest.TestCase):
    def test_demux_is_lossless(self) -> None:
        """The demuxed packets are the container's bitstream, unchanged (up to the Annex B framing)"""
        encoding, packets = demux_to_packets(_testdata("hevc_open_gop.mp4"))
        packets = list(packets)

        self.assertEqual(encoding.codec, VideoEncoding.Codec.HEVC)
        self.assertEqual((encoding.width, encoding.height), (192, 144))
        self.assertEqual((encoding.chroma_format, encoding.bit_depth), (VideoEncoding.ChromaFormat.YUV420, 8))
        self.assertEqual(len(packets), 24)
        self.assertTrue(packets[0].is_keyframe)
        self.assertEqual(sorted(p.display_rank for p in packets), list(range(24)))
        # (the reference: ffmpeg -c copy -bsf:v hevc_mp4toannexb, which also prepends the parameter sets to the
        # first packet)
        with open(_testdata("hevc_open_gop.annexb"), "rb") as f:
            reference = f.read()
        self.assertEqual(encoding.codec_config + b"".join(p.data for p in packets), reference)

    def test_packets_without_presentation_timestamps_are_rejected(self) -> None:
        """Packets without presentation timestamps (FFmpeg's AV_NOPTS_VALUE, e.g., of raw elementary streams) have no
        known display order: rejected, instead of ranking them first in display order"""
        create_demuxer = video_passthrough.nvc.CreateDemuxer

        class _Demuxer:
            def __init__(self, path: str) -> None:
                self._demuxer = create_demuxer(path)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._demuxer, name)

            def __iter__(self) -> Iterator[Any]:
                for index, packet in enumerate(self._demuxer):
                    if index == 3:
                        packet.pts = video_passthrough.AV_NOPTS_VALUE
                    yield packet

        with unittest.mock.patch.object(video_passthrough.nvc, "CreateDemuxer", _Demuxer):
            with self.assertRaisesRegex(ValueError, "packet 3 of .* has no presentation timestamp"):
                demux_to_packets(_testdata("hevc_open_gop.mp4"))

    def test_parameter_sets_after_other_nal_units(self) -> None:
        """Parameter sets are split off the first packet wherever they are: encoders commonly place access unit
        delimiters / SEI units before them (e.g., x264), which stay in the packet, in order"""
        fixture = np.load(_testdata("h264_bframes.npz"))
        sps, pps = _annexb_nal_units(fixture["codec_config"].tobytes())
        sei, idr = _annexb_nal_units(fixture["packet_data"].tobytes()[: fixture["packet_sizes"][0]])
        self.assertEqual([_nal_unit_type(VideoEncoding.Codec.H264, nal) for nal in (sps, pps, sei, idr)], [7, 8, 6, 5])
        aud = b"\x00\x00\x00\x01\x09\xf0"
        for order in ([sps, pps, sei, idr], [sei, sps, pps, idr], [aud, sei, sps, pps, idr], [aud, sps, sei, pps, idr]):
            with self.subTest(types=[_nal_unit_type(VideoEncoding.Codec.H264, nal) for nal in order]):
                config, packet = _split_parameter_sets(VideoEncoding.Codec.H264, b"".join(order))
                self.assertEqual(config, sps + pps)
                self.assertEqual(packet, b"".join(nal for nal in order if nal not in (sps, pps)))
                # (the colour description parses from the configuration)
                self.assertEqual(
                    VideoEncoding.Color.of_codec_config(VideoEncoding.Codec.H264, config).range.value, "limited"
                )
        # (3-byte start codes)
        config, packet = _split_parameter_sets(VideoEncoding.Codec.H264, sei[1:] + sps[1:] + pps + idr[1:])
        self.assertEqual((config, packet), (sps[1:] + pps, sei[1:] + idr[1:]))
        with self.assertRaisesRegex(ValueError, "parameter sets"):
            _split_parameter_sets(VideoEncoding.Codec.H264, sei + idr)
        with self.assertRaisesRegex(ValueError, "Annex B"):
            _split_parameter_sets(VideoEncoding.Codec.H264, b"\x01" + sps)
        with self.assertRaisesRegex(ValueError, "Empty NAL unit"):
            _split_parameter_sets(VideoEncoding.Codec.H264, sps + b"\x00\x00\x01")

    def test_write_video_camera(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(directory),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(10_000, 20_000),
                generic_meta_data={},
            )
            camera_writer = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
            # end-of-frame timestamps (display order): frames 0..23 at 1000 us intervals from 5000 us
            timestamps = np.arange(24, dtype=np.int64) * 1_000 + 5_000
            stored = write_video_camera(camera_writer, _testdata("hevc_open_gop.mp4"), timestamps, shutter_delay_us=100)
            reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
                VideoCameraSensorComponent.Reader
            )["camera"]

        # frames within the sequence time range: end timestamps 10100.. 19000 (start = end - 100 within range)
        in_range = [t for t in timestamps if 10_000 <= t - 100 and t < 20_000]
        self.assertEqual(stored, len(in_range))
        self.assertEqual(reader.frames_count, len(in_range))
        np.testing.assert_array_equal(reader.frames_timestamps_us[:, 1], in_range)
        np.testing.assert_array_equal(reader.frames_timestamps_us[:, 0], np.array(in_range) - 100)
        # all GOPs needed to decode the frames in range are kept (the first one partially out of range)
        self.assertGreaterEqual(reader.gop_count, 2)

    def _write_camera(self, color_range: Optional[VideoEncoding.Color.Range]) -> VideoCameraSensorComponent.Reader:
        """Stores the fixture as video camera (with an optional override of its colour range; the store is removed when
        the test ends: readers read lazily)"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(directory.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 100_000),
            generic_meta_data={},
        )
        camera_writer = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
        timestamps = np.arange(24, dtype=np.int64) * 1_000 + 5_000
        write_video_camera(
            camera_writer, _testdata("hevc_open_gop.mp4"), timestamps, shutter_delay_us=100, color_range=color_range
        )
        return SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
            VideoCameraSensorComponent.Reader
        )["camera"]

    def test_video_cameras_store_the_stated_color_range_by_default(self) -> None:
        """Without override, the camera stores the colour description stated by the stream, and records so"""
        reader = self._write_camera(None)
        self.assertEqual(
            reader.video_encoding.color,
            VideoEncoding.Color(primaries=1, transfer=1, matrix=1, range=VideoEncoding.Color.Range.LIMITED),
        )
        self.assertEqual(
            reader.generic_meta_data["video"],
            {"source": "passthrough", "color_range": {"value": "limited", "source": "stated", "stated": "limited"}},
        )

    def test_color_range_overrides_are_stored_with_their_provenance(self) -> None:
        """An override of the colour range replaces the stated range only (primaries, transfer and matrix as stated),
        and the camera records the stated range it overrides; the packets are stored unchanged"""
        stated = self._write_camera(None)
        for color_range in VideoEncoding.Color.Range.FULL, VideoEncoding.Color.Range.LIMITED:
            with self.subTest(color_range=color_range):
                reader = self._write_camera(color_range)
                self.assertEqual(
                    reader.video_encoding.color,
                    VideoEncoding.Color(primaries=1, transfer=1, matrix=1, range=color_range),
                )
                self.assertEqual(
                    reader.generic_meta_data["video"],
                    {
                        "source": "passthrough",
                        "color_range": {"value": color_range.value, "source": "override", "stated": "limited"},
                    },
                )
                self.assertEqual(reader.video_encoding.codec_config, stated.video_encoding.codec_config)
                self.assertEqual(
                    [reader.get_gop_data(gop) for gop in range(reader.gop_count)],
                    [stated.get_gop_data(gop) for gop in range(stated.gop_count)],
                )

    def test_color_is_stored_as_stated_by_the_stream(self) -> None:
        """The fixture states BT.709 limited range"""
        encoding, _ = demux_to_packets(_testdata("hevc_open_gop.mp4"))
        self.assertEqual(
            encoding.color,
            VideoEncoding.Color(primaries=1, transfer=1, matrix=1, range=VideoEncoding.Color.Range.LIMITED),
        )

    def test_timestamp_count_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(directory),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(0, 100_000),
                generic_meta_data={},
            )
            camera_writer = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
            with self.assertRaisesRegex(ValueError, "24 frames"):
                write_video_camera(camera_writer, _testdata("hevc_open_gop.mp4"), np.arange(23), shutter_delay_us=0)

    @unittest.skipIf(NO_GPU, "requires a GPU (NVDEC)")
    def test_decode_rgb_frames_in_display_order(self) -> None:
        """Images decode in display order (the stream has B-frames: its decode order differs), identical to the
        images of the camera stored as video and decoded by frame index"""
        path = _testdata("hevc_open_gop.mp4")
        encoding, packets = demux_to_packets(path)
        packets = list(packets)
        self.assertNotEqual([p.display_rank for p in packets], sorted(p.display_rank for p in packets))
        frames = list(decode_rgb_images(path))
        self.assertEqual(len(frames), len(packets))
        self.assertEqual(frames[0].shape, (encoding.height, encoding.width, 3))

        with tempfile.TemporaryDirectory() as directory:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(directory),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(0, 100_000),
                generic_meta_data={},
            )
            camera_writer = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
            write_video_camera(camera_writer, path, np.arange(len(packets)) * 1_000 + 1_000, shutter_delay_us=0)
            reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
                VideoCameraSensorComponent.Reader
            )["camera"]
            decoder = PyNvVideoCodecDecoder(output="native-rgb")
            # (by end-of-frame timestamp)
            timestamps_us = [int(t) for t in reader.frames_timestamps_us[:, 1]]
            expected = [
                frame.to_numpy() for frame in reader.get_decoded_images(timestamps_us, decoders={"video": [decoder]})
            ]
        self.assertEqual(reader.frames_count, len(frames))
        for index, frame in enumerate(frames):
            np.testing.assert_array_equal(frame, expected[index], err_msg=f"frame {index}")


if __name__ == "__main__":
    unittest.main()
