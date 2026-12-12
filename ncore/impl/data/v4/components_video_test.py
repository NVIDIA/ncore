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

"""Storage of video camera components (GOPs, decode-only packets, display ranks), on itar stores"""

import tempfile
import unittest.mock

from typing import Iterable, Iterator, List, cast

import numpy as np
import pytest

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


ENCODING = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32)
CONFIG = b"\x00\x00\x00\x01\x40\x01config"
#: Display ranks of 3 GOPs in decode order: closed (I0 P3 B1 B2 P6 B4 B5), closed (I7 P10 B8 B9), open (I13 with the
#: leading frames B11 B12 referencing the second GOP, P16 B14 B15)
GOPS = [[0, 3, 1, 2, 6, 4, 5], [7, 10, 8, 9], [13, 11, 12, 16, 14, 15]]


def _timestamps(rank: int) -> np.ndarray:
    return np.array([rank * 1_000, rank * 1_000 + 500], dtype=np.uint64)


def _packets(gops: List[List[int]] = GOPS, without_timestamps: tuple = ()) -> List[VideoPacket]:
    return [
        VideoPacket(
            f"p{rank:02d}".encode() * (rank + 1),
            is_keyframe=i == 0,
            display_rank=rank,
            frame_timestamps_us=None if rank in without_timestamps else _timestamps(rank),
            generic_meta_data={"rank": rank},
        )
        for gop in gops
        for i, rank in enumerate(gop)
    ]


def _write(
    packets: Iterable[VideoPacket], interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)
) -> VideoCameraSensorComponent.Reader:
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(tempfile.mkdtemp()),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="itar",
    )
    camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera", "cameras")
    camera.store_video(ENCODING, CONFIG, packets)
    readers = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(VideoCameraSensorComponent.Reader)
    return readers["camera"]


def _frames(clip: EncodedVideoClip) -> List[int]:
    return [frame for frame, _, _ in clip.packets]


def _ranks(clip: EncodedVideoClip) -> List[int]:
    return [rank for _, rank, _ in clip.packets]


def test_round_trip() -> None:
    packets = _packets()
    reader = _write(packets)
    assert reader.video_encoding == ENCODING
    assert reader.frames_count == 17
    np.testing.assert_array_equal(reader.frames_timestamps_us, np.stack([_timestamps(r) for r in range(17)]))
    assert reader.get_frame_generic_meta_data(int(_timestamps(4)[1])) == {"rank": 4}
    assert reader._gop_decode_start == [0, 1, 1]
    # (a closed GOP's clip: its packets in decode order with their display ranks)
    (clip,) = reader.get_encoded_video_clips([9])
    assert (clip.codec_config, clip.wanted_frame_indices) == (CONFIG, (9,))
    assert _frames(clip) == [7, 10, 8, 9] and _ranks(clip) == [7, 10, 8, 9]
    assert [data for _, _, data in clip.packets] == [p.data for p in packets[7:11]]
    # (leading frames of the open GOP decode from the previous GOP)
    (clip,) = reader.get_encoded_video_clips([11])
    assert _frames(clip) == [7, 10, 8, 9, 13, 11, 12, 16, 14, 15]
    # (frames sharing GOPs share clips, overlapping GOP ranges merge, repeated frames are wanted once)
    clips = reader.get_encoded_video_clips([8, 14, 0, 5, 5])
    assert [c.wanted_frame_indices for c in clips] == [(0, 5), (8, 14)]
    with pytest.raises(IndexError):
        reader.get_encoded_video_clips([17])
    assert reader.get_frame_index(int(_timestamps(4)[1])) == 4
    with pytest.raises(KeyError):
        reader.get_frame_index(1)


def test_index_is_read_with_the_metadata() -> None:
    """Opening a camera reads no arrays, a clip reads the blobs of its GOPs only"""
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera").store_video(
        ENCODING, CONFIG, _packets()
    )
    component_reader = SequenceComponentGroupsReader(writer.finalize())
    reads: List[str] = []
    read_bytes = nodes.Array.read_bytes

    def record(array: nodes.Array) -> bytes:
        reads.append(array.name)
        return read_bytes(array)

    with unittest.mock.patch.object(nodes.Array, "read", side_effect=AssertionError("array read")):
        with unittest.mock.patch.object(nodes.Array, "read_bytes", autospec=True, side_effect=record):
            reader = component_reader.open_component_readers(VideoCameraSensorComponent.Reader)["camera"]
            assert reads == []
            reader.get_encoded_video_clips([8])
    assert reads == ["/video_cameras/camera/video/gops/1"]
    assert component_reader.open_component_readers(CameraSensorComponent.Reader) == {}


def test_decode_only_packets() -> None:
    packets = _packets()
    # (packets outside of the sequence range, e.g., of a cut through a GOP: decode-only)
    reader = _write(packets, HalfClosedInterval(int(_timestamps(2)[0]), int(_timestamps(15)[1])))
    assert reader.frames_count == 13
    (clip,) = reader.get_encoded_video_clips([0])
    assert _frames(clip) == [-1, 1, -1, 0, 4, 2, 3] and _ranks(clip) == [0, 3, 1, 2, 6, 4, 5]
    # (packets without timestamps)
    reader = _write(_packets(without_timestamps=(0, 5)))
    assert reader.frames_count == 15
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [-1, 2, 0, 1, 4, 3, -1]
    # (leading frames of an open first GOP can't be decoded)
    reader = _write(_packets([GOPS[2]]))
    assert reader.frames_count == 4
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [0, -1, -1, 3, 1, 2]


def test_gops_without_frames_are_dropped() -> None:
    reader = _write(_packets(), HalfClosedInterval(int(_timestamps(7)[0]), int(_timestamps(10)[1]) + 1))
    assert (reader.frames_count, len(reader._gop_decode_start)) == (4, 1)
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [0, 3, 1, 2]
    # (unless an open GOP with frames decodes from them)
    reader = _write(_packets(), HalfClosedInterval(int(_timestamps(11)[0]), int(_timestamps(12)[1]) + 1))
    assert (reader.frames_count, reader._gop_decode_start) == (2, [0, 0])
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [-1] * 5 + [0, 1, -1, -1, -1]


def test_zero_packet_camera() -> None:
    """A recording outside of the sequence range stores no packets: the camera opens without frames"""
    reader = _write(_packets(), HalfClosedInterval(100_000, 200_000))
    assert (reader.frames_count, reader._gop_decode_start) == (0, [])
    assert reader.get_encoded_video_clips([]) == []
    assert _write([]).frames_count == 0


def test_packets_are_consumed_lazily() -> None:
    """GOPs are stored while packets are consumed (recordings don't need to fit into memory)"""
    consumed = []
    stored_at = []

    def packets() -> Iterator[VideoPacket]:
        for packet in _packets(GOPS + [[17 + r for r in GOPS[1]]]):
            consumed.append(packet)
            yield packet

    create_bytes_array = nodes.Group.create_bytes_array

    def record(group: nodes.Group, name: str, data: bytes, **kwargs: object) -> nodes.Array:
        stored_at.append(len(consumed))
        return create_bytes_array(group, name, data, **kwargs)  # ty: ignore[invalid-argument-type]

    with unittest.mock.patch.object(nodes.Group, "create_bytes_array", autospec=True, side_effect=record):
        _write(packets())
    # (each GOP is stored once the GOP after the next one starts: two GOPs are held in memory)
    assert stored_at == [12, 18, 21, 21]


@pytest.mark.parametrize(
    "packets, message",
    [
        ([VideoPacket(b"x", False, 0, _timestamps(0))], "keyframe"),
        ([VideoPacket(b"x", True, 0, _timestamps(0)), VideoPacket(b"y", False, 0, _timestamps(1))], "display rank"),
        ([VideoPacket(b"", True, 0, _timestamps(0))], "empty"),
        ([VideoPacket(b"x", True, 0, cast(np.ndarray, _timestamps(0).astype(np.int64)))], "uint64 array of shape"),
        ([VideoPacket(b"x", True, 0, np.array([0, 1, 2], dtype=np.uint64))], "uint64 array of shape"),
        # (display order != timestamp order)
        ([VideoPacket(b"x", True, 0, _timestamps(1)), VideoPacket(b"y", False, 1, _timestamps(0))], "display order"),
        ([VideoPacket(b"x", True, 0, _timestamps(0)), VideoPacket(b"y", False, 1, _timestamps(0))], "same end"),
    ],
)
def test_invalid_videos(packets: List[VideoPacket], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _write(packets)


def test_invalid_encodings() -> None:
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
    with pytest.raises(ValueError, match="10-bit"):
        camera.store_video(VideoEncoding(VideoEncoding.Codec.H264, 64, 32, bit_depth=10), CONFIG, [])
    with pytest.raises(ValueError, match="codec configuration"):
        camera.store_video(ENCODING, b"", [])
    with pytest.raises(ValueError, match="store_video"):
        camera.finalize()
    camera.store_video(ENCODING, CONFIG, [])
    with pytest.raises(ValueError, match="once"):
        camera.store_video(ENCODING, CONFIG, [])
