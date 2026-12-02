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

"""Storage of video camera sensor components (pass-through video bitstreams with packet indices)"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest

from typing import Dict, List, Literal, NamedTuple, Optional, Tuple

import numpy as np

from parameterized import parameterized_class
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.v4.components import (
    CameraVideoSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.video import DECODE_ONLY_TAG, ChromaFormat, ColorInfo, VideoCodec, VideoEncoding


STORE_TYPES_AND_ZARR_FORMATS = [("itar", 2), ("directory", 2), ("itar", 3)]

ENCODING = VideoEncoding(
    codec=VideoCodec.HEVC,
    codec_config=b"\x00\x00\x00\x01\x40\x01config",
    width=64,
    height=32,
    chroma_format=ChromaFormat.YUV420,
    bit_depth=8,
    color=ColorInfo(matrix=1),
)


class Packet(NamedTuple):
    data: bytes
    is_keyframe: bool
    display_rank: int


def _stream() -> List[Packet]:
    """A synthetic stream in decode order: 3 GOPs of I P B B ... with B-frames, the third GOP open (its two leading
    frames, displayed before its keyframe, reference the second GOP)"""
    # display ranks per GOP in decode order
    gops = [
        [0, 3, 1, 2, 6, 4, 5],  # closed GOP: I0 P3 B1 B2 P6 B4 B5
        [7, 10, 8, 9],  # closed GOP: I7 P10 B8 B9
        [13, 11, 12, 16, 14, 15],  # open GOP: I13 B11 B12 (leading frames), P16 B14 B15
    ]
    packets = []
    for gop in gops:
        for i, rank in enumerate(gop):
            packets.append(Packet(f"packet-{rank:02d}".encode() * (rank + 1), i == 0, rank))
    return packets


def _timestamps(rank: int) -> np.ndarray:
    return np.array([rank * 1_000, rank * 1_000 + 500], dtype=np.uint64)


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestCameraVideoSensorComponent(unittest.TestCase):
    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self) -> None:
        if self.zarr_format not in nodes.SUPPORTED_ZARR_FORMATS:
            self.skipTest(f"zarr format v{self.zarr_format} requires zarr-python 3")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _writer(
        self, interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)
    ) -> Tuple[SequenceComponentGroupsWriter, CameraVideoSensorComponent.Writer]:
        writer = SequenceComponentGroupsWriter(
            # (a new directory per sequence written by a test)
            output_dir_path=UPath(tempfile.mkdtemp(dir=self._tmp.name)),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=interval,
            generic_meta_data={},
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )
        return writer, writer.register_component_writer(CameraVideoSensorComponent.Writer, "camera", "cameras")

    def _write(
        self,
        packets: List[Packet],
        interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000),
        generic_data: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    ) -> CameraVideoSensorComponent.Reader:
        writer, camera_writer = self._writer(interval)
        camera_writer.set_stream(ENCODING)
        for packet in packets:
            camera_writer.store_packet(
                packet.data,
                is_keyframe=packet.is_keyframe,
                display_rank=packet.display_rank,
                frame_timestamps_us=_timestamps(packet.display_rank),
                generic_data=(generic_data or {}).get(packet.display_rank, {}),
                generic_meta_data={"rank": packet.display_rank},
            )
        return SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
            CameraVideoSensorComponent.Reader
        )["camera"]

    def test_roundtrip(self) -> None:
        packets = _stream()
        reader = self._write(packets, generic_data={5: {"value": np.arange(3)}})

        self.assertEqual(reader.encoding, ENCODING)
        self.assertEqual(reader.gop_count, 3)
        # frames in display order, with their timestamps / generic data
        self.assertEqual(reader.frames_count, 17)
        np.testing.assert_array_equal(reader.frames_timestamps_us, np.stack([_timestamps(r) for r in range(17)]))
        self.assertEqual(reader.get_frame_generic_meta_data(_timestamps(4)[1].item()), {"rank": 4})
        np.testing.assert_array_equal(reader.get_frame_generic_data(_timestamps(5)[1].item(), "value"), np.arange(3))
        # GOP blobs are the packets of the GOPs, concatenated in decode order
        self.assertEqual(reader.get_gop_data(1), b"".join(p.data for p in packets[7:11]))

    def test_open_gops(self) -> None:
        reader = self._write(_stream())
        np.testing.assert_array_equal(reader.gop_decode_start, [0, 1, 1])

    def test_clip_of_a_frame(self) -> None:
        packets = _stream()
        reader = self._write(packets)

        # frame of the closed second GOP: the GOP's packets in decode order, codec configuration prepended
        (clip,) = reader.get_clips([9])
        self.assertEqual(clip.encoding, ENCODING)
        self.assertEqual(clip.wanted, frozenset({9}))
        self.assertEqual([tag for tag, _ in clip.packets], [7, 10, 8, 9])
        self.assertEqual(clip.packets[0][1], ENCODING.codec_config + packets[7].data)
        self.assertEqual([data for _, data in clip.packets[1:]], [p.data for p in packets[8:11]])

        # leading frame of the open third GOP: decoding starts at the second GOP
        (clip,) = reader.get_clips([11])
        self.assertEqual([tag for tag, _ in clip.packets], [7, 10, 8, 9, 13, 11, 12, 16, 14, 15])
        self.assertEqual(clip.wanted, frozenset({11}))

    def test_clips_of_multiple_frames(self) -> None:
        reader = self._write(_stream())

        # frames of the same GOP share their clip; overlapping GOP ranges are coalesced into one clip
        clips = reader.get_clips([1, 5, 2])
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].wanted, frozenset({1, 2, 5}))
        clips = reader.get_clips([8, 14, 0])
        self.assertEqual([sorted(c.wanted) for c in clips], [[0], [8, 14]])
        self.assertEqual([c.packets[0][0] for c in clips], [0, 7])
        with self.assertRaises(IndexError):
            reader.get_clips([17])

    def test_gops_of_frames(self) -> None:
        reader = self._write(_stream())
        self.assertEqual([reader.gop_of_frame(f) for f in (0, 6, 7, 10, 11, 16)], [0, 0, 1, 1, 2, 2])
        self.assertEqual(list(reader.frames_of_gop(2)), [11, 12, 13, 14, 15, 16])
        self.assertEqual(list(reader.frames_of_gop(1)), [7, 8, 9, 10])

    def test_leading_frames_of_an_open_first_gop_are_decode_only(self) -> None:
        """Leading frames of a stream starting with an open GOP reference frames before the stream: they can't be
        decoded, and are stored as decode-only packets"""
        packets = _stream()[11:]  # starts with the open third GOP: I13 B11 B12 P16 B14 B15
        reader = self._write(packets)
        self.assertEqual(reader.frames_count, 4)
        np.testing.assert_array_equal(reader.frames_timestamps_us[:, 1], [_timestamps(r)[1] for r in (13, 14, 15, 16)])
        (clip,) = reader.get_clips([0])
        self.assertEqual([t for t, _ in clip.packets], [0, DECODE_ONLY_TAG, DECODE_ONLY_TAG, 3, 1, 2])

    def test_gops_without_frames_are_dropped(self) -> None:
        """GOPs only of decode-only packets are dropped, unless a following open GOP starts decoding at them"""
        packets = _stream()
        # frames 7..10 of the closed second GOP only: the other GOPs are not stored
        reader = self._write(
            packets, interval=HalfClosedInterval(_timestamps(7)[0].item(), _timestamps(10)[1].item() + 1)
        )
        self.assertEqual(reader.frames_count, 4)
        self.assertEqual(reader.gop_count, 1)
        self.assertEqual(reader.get_gop_data(0), b"".join(p.data for p in packets[7:11]))
        (clip,) = reader.get_clips([0])
        self.assertEqual([t for t, _ in clip.packets], [0, 3, 1, 2])  # frames 7, 10, 8, 9 -> indices 0, 3, 1, 2

        # leading frames 11 / 12 of the open third GOP: the second GOP is kept (decode-only), the first is dropped
        reader = self._write(
            packets, interval=HalfClosedInterval(_timestamps(11)[0].item(), _timestamps(12)[1].item() + 1)
        )
        self.assertEqual(reader.frames_count, 2)
        self.assertEqual(reader.gop_count, 2)
        np.testing.assert_array_equal(reader.gop_decode_start, [0, 0])
        (clip,) = reader.get_clips([0])
        self.assertEqual(
            [t for t, _ in clip.packets],
            [DECODE_ONLY_TAG] * 4 + [DECODE_ONLY_TAG, 0, 1, DECODE_ONLY_TAG, DECODE_ONLY_TAG, DECODE_ONLY_TAG],
        )

    def test_out_of_range_packets_are_decode_only(self) -> None:
        """Packets outside of the sequence time range (e.g., of a cut through a GOP) are kept to decode the frames
        within the range, but are not frames of the camera"""
        packets = _stream()
        reader = self._write(packets, interval=HalfClosedInterval(_timestamps(2)[0].item(), _timestamps(15)[1].item()))

        # frames 2..14 (frame 15's end timestamp is not within the half-closed interval)
        self.assertEqual(reader.frames_count, 13)
        np.testing.assert_array_equal(reader.frames_timestamps_us[0], _timestamps(2))
        (clip,) = reader.get_clips([0])  # frame index 0 -> display rank 2, decoded from the first GOP
        self.assertEqual(clip.wanted, frozenset({0}))
        tags = [tag for tag, _ in clip.packets]
        self.assertEqual(tags, [DECODE_ONLY_TAG, 1, DECODE_ONLY_TAG, 0, 4, 2, 3])
        self.assertEqual(reader.get_gop_data(0), b"".join(p.data for p in packets[:7]))

    def test_frames_without_timestamps_are_decode_only(self) -> None:
        writer, camera_writer = self._writer()
        camera_writer.set_stream(ENCODING)
        camera_writer.store_packet(b"key", is_keyframe=True, display_rank=0, frame_timestamps_us=None)
        camera_writer.store_packet(b"p", is_keyframe=False, display_rank=1, frame_timestamps_us=_timestamps(1))
        reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
            CameraVideoSensorComponent.Reader
        )["camera"]
        self.assertEqual(reader.frames_count, 1)
        (clip,) = reader.get_clips([0])
        self.assertEqual([tag for tag, _ in clip.packets], [DECODE_ONLY_TAG, 0])

    def test_invalid_streams(self) -> None:
        _, camera_writer = self._writer()
        with self.assertRaisesRegex(ValueError, "set_stream"):
            camera_writer.store_packet(b"x", is_keyframe=True, display_rank=0, frame_timestamps_us=_timestamps(0))
        with self.assertRaisesRegex(ValueError, "bit depth"):
            camera_writer.set_stream(dataclasses.replace(ENCODING, bit_depth=10))
        with self.assertRaisesRegex(ValueError, "chroma"):
            camera_writer.set_stream(dataclasses.replace(ENCODING, chroma_format=ChromaFormat.YUV422))
        camera_writer.set_stream(ENCODING)
        with self.assertRaisesRegex(ValueError, "once"):
            camera_writer.set_stream(ENCODING)
        with self.assertRaisesRegex(ValueError, "keyframe"):
            camera_writer.store_packet(b"x", is_keyframe=False, display_rank=0, frame_timestamps_us=_timestamps(0))
        camera_writer.store_packet(b"x", is_keyframe=True, display_rank=0, frame_timestamps_us=_timestamps(0))
        with self.assertRaisesRegex(ValueError, "display rank"):
            camera_writer.store_packet(b"y", is_keyframe=False, display_rank=0, frame_timestamps_us=_timestamps(1))
        with self.assertRaisesRegex(ValueError, "empty"):
            camera_writer.store_packet(b"", is_keyframe=False, display_rank=1, frame_timestamps_us=_timestamps(1))

    def test_finalize_requires_a_stream(self) -> None:
        writer, _ = self._writer()
        with self.assertRaisesRegex(ValueError, "set_stream"):
            writer.finalize()


if __name__ == "__main__":
    unittest.main()
