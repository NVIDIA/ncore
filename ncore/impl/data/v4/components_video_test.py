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

import asyncio
import dataclasses
import tempfile
import threading
import unittest.mock

from typing import Iterable, Iterator, List, Optional, Tuple, cast

import numpy as np
import pytest

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.camera_codecs.decoders import DecoderSupport
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.v4.components import (
    ImageCameraSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


ENCODING = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32)
#: The parameter sets (VPS, SPS, PPS) of a 64x32 8-bit 4:2:0 HEVC stream (x265)
CONFIG = bytes.fromhex(
    "0000000140010c01ffff01600000030090000003000003001e9598090000000142010101600000030090000003000003001e"
    "a02082165959ae4caf016808000003000800000300f040000000014401c173d089"
)
#: Display ranks of 3 GOPs in decode order: closed (I0 P3 B1 B2 P6 B4 B5), closed (I7 P10 B8 B9), open (I13 with the
#: leading frames B11 B12 referencing the second GOP, P16 B14 B15)
GOPS = [[0, 3, 1, 2, 6, 4, 5], [7, 10, 8, 9], [13, 11, 12, 16, 14, 15]]


def _timestamps(rank: int) -> np.ndarray:
    return np.array([rank * 1_000, rank * 1_000 + 500], dtype=np.uint64)


Frame = VideoCameraSensorComponent.Writer.Frame


def _frame(data: bytes, is_keyframe: bool, display_rank: int, timestamps: Optional[np.ndarray] = None) -> Frame:
    return Frame(VideoPacket(data, is_keyframe, display_rank), timestamps)


def _frames_of(gops: List[List[int]] = GOPS, without_timestamps: tuple = ()) -> List[Frame]:
    """The writer's frames of the packets of GOPs (display ranks in decode order), the given ones without timestamps"""
    return [
        Frame(
            VideoPacket(f"p{rank:02d}".encode() * (rank + 1), is_keyframe=i == 0, display_rank=rank),
            frame_timestamps_us=None if rank in without_timestamps else _timestamps(rank),
            generic_meta_data={"rank": rank},
        )
        for gop in gops
        for i, rank in enumerate(gop)
    ]


def _write(
    frames: Iterable[Frame], interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)
) -> VideoCameraSensorComponent.Reader:
    return _open(_store(frames, interval))


def _open(paths: List[UPath]) -> VideoCameraSensorComponent.Reader:
    """Opens the video camera of a sequence anew"""
    return SequenceComponentGroupsReader(paths).open_component_readers(VideoCameraSensorComponent.Reader)["camera"]


def _store(frames: Iterable[Frame], interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)) -> List[UPath]:
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(tempfile.mkdtemp()),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="itar",
    )
    camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera", "cameras")
    camera.store_video(ENCODING, CONFIG, frames)
    return writer.finalize()


def _frames(clip: EncodedVideoClip) -> List[int]:
    return [frame for frame, _, _ in clip.packets]


def _ranks(clip: EncodedVideoClip) -> List[int]:
    return [rank for _, rank, _ in clip.packets]


def test_round_trip() -> None:
    # Repeated in-band parameter sets, identical to the codec configuration, are stored as they are
    frames = _frames_of()
    frames[7] = dataclasses.replace(
        frames[7], packet=dataclasses.replace(frames[7].packet, data=CONFIG + frames[7].packet.data)
    )
    reader = _write(frames)
    assert reader.video_encoding == ENCODING
    assert reader.frames_count == 17
    np.testing.assert_array_equal(reader.frames_timestamps_us, np.stack([_timestamps(r) for r in range(17)]))
    assert reader.get_frame_generic_meta_data(int(_timestamps(4)[1])) == {"rank": 4}
    assert [reader.gop_of_frame(frame) for frame in (0, 7, 11, 16)] == [0, 1, 2, 2]
    # A closed GOP's clip: its packets in decode order with their display ranks
    (clip,) = reader.get_encoded_video_clips([9])
    assert (clip.codec_config, clip.wanted_frame_indices) == (CONFIG, (9,))
    assert _frames(clip) == [7, 10, 8, 9] and _ranks(clip) == [7, 10, 8, 9]
    assert [data for _, _, data in clip.packets] == [frame.packet.data for frame in frames[7:11]]
    # Leading frames of the open GOP decode from the previous GOP
    (clip,) = reader.get_encoded_video_clips([11])
    assert _frames(clip) == [7, 10, 8, 9, 13, 11, 12, 16, 14, 15]
    # Frames sharing GOPs share clips, overlapping GOP ranges merge, repeated frames are wanted once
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
        ENCODING, CONFIG, _frames_of()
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
    assert component_reader.open_component_readers(ImageCameraSensorComponent.Reader) == {}


def test_gops_are_read_concurrently() -> None:
    """Synchronous multi-GOP reads read their GOPs concurrently (same clips as the asynchronous reads), single-GOP reads
    in the calling thread"""
    reader = _write(_frames_of())
    read_bytes = nodes.Array.read_bytes
    threads: List[int] = []
    all_reading = threading.Barrier(3, timeout=10)

    def meeting_read(array: nodes.Array) -> bytes:
        threads.append(threading.get_ident())
        all_reading.wait()  # the 3 GOPs are read at the same time, or the barrier times out
        return read_bytes(array)

    frames = [0, 8, 14]  # 3 clips of 3 GOPs, the last decoding from the second GOP: 3 GOPs read
    with unittest.mock.patch.object(nodes.Array, "read_bytes", autospec=True, side_effect=meeting_read):
        clips = reader.get_encoded_video_clips(frames)
    threads.clear()

    def recorded_read(array: nodes.Array) -> bytes:
        threads.append(threading.get_ident())
        return read_bytes(array)

    with unittest.mock.patch.object(nodes.Array, "read_bytes", autospec=True, side_effect=recorded_read):
        reader.get_encoded_video_clips([8])
    assert threads == [threading.get_ident()]
    assert clips == asyncio.run(reader.get_encoded_video_clips_async(frames))


class _DecoderOfPackets(VideoDecoder):
    """Decodes each wanted frame to an image of its packet's first byte, recording the threads decoding"""

    def __init__(self) -> None:
        self.threads: List[int] = []

    def supports(self, encoding: VideoEncoding) -> DecoderSupport:
        return DecoderSupport.yes()

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.threads.append(threading.get_ident())
        data = {packet.frame_index: packet.data for packet in clip.packets}
        return [
            cast(DLPackArray, np.full((2, 2, 3), data[frame][1], dtype=np.uint8)) for frame in clip.wanted_frame_indices
        ]


def test_frame_caches_of_reopened_readers() -> None:
    """Readers opened anew (e.g., per read) share a frame cache assigned to them: cached GOPs aren't decoded again,
    also of the reopened store; caches can't be assigned to readers of other videos"""
    paths = _store(_frames_of())
    decoder = _DecoderOfPackets()
    cache = VideoFrameCache(VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS))
    timestamps = [int(_timestamps(rank)[1]) for rank in (8, 9)]
    images = []
    for _ in range(3):
        reader = _open(paths)
        reader.set_video_frame_cache(cache)
        assert reader.video_frame_cache is cache
        images.append([image.to_numpy() for image in reader.get_images(timestamps, decoders={"video": decoder})])
    assert len(decoder.threads) == 1  # one decode, by the first reader
    assert all(np.array_equal(image, first) for reread in images[1:] for image, first in zip(reread, images[0]))
    # Another video (the same camera name, one packet more)
    other = _write(_frames_of(GOPS + [[17]]))
    with pytest.raises(ValueError, match="holds images of another video"):
        other.set_video_frame_cache(cache)
    assert other.video_frame_cache is not cache


def _changed(frames: List[Frame], change: str) -> List[Frame]:
    """The frames with one change: of their video data (a byte of a packet, a frame timestamp, a decode-only packet), or
    of the generic meta-data of a frame (not video data: it doesn't change the decoded images)"""
    frames = list(frames)
    frame = frames[8]
    if change == "byte":
        data = bytearray(frame.packet.data)
        data[-1] ^= 1
        frames[8] = dataclasses.replace(frame, packet=dataclasses.replace(frame.packet, data=bytes(data)))
    elif change == "timestamp":
        timestamps = cast(np.ndarray, frame.frame_timestamps_us) + np.uint64(1)
        frames[8] = dataclasses.replace(frame, frame_timestamps_us=timestamps)
    elif change == "decode_only":
        frames[8] = dataclasses.replace(frame, frame_timestamps_us=None)
    elif change == "meta_data":
        frames[8] = dataclasses.replace(frame, generic_meta_data={"other": 1})
    return frames


@pytest.mark.parametrize(
    "change, same_digest",
    [("none", True), ("meta_data", True), ("byte", False), ("timestamp", False), ("decode_only", False)],
)
def test_video_data_digests(change: str, same_digest: bool) -> None:
    """Video data digests: the same packets written twice get the same digest, any change of the video data a new one
    (per-frame generic meta-data isn't video data)"""
    reference = _write(_frames_of())
    assert (
        len(reference.video_data_digest) == 64 and reference.video_data_digest == _write(_frames_of()).video_data_digest
    )
    assert (_write(_changed(_frames_of(), change)).video_data_digest == reference.video_data_digest) is same_digest


def test_video_data_digests_of_other_ranks() -> None:
    """Display ranks are video data: the same packets and timestamps with ranks offset give another digest"""
    frames = _frames_of()
    offset = [
        dataclasses.replace(f, packet=dataclasses.replace(f.packet, display_rank=f.packet.display_rank + 100))
        for f in frames
    ]
    assert _write(offset).video_data_digest != _write(frames).video_data_digest


def test_frame_caches_of_stores_of_the_same_video_data() -> None:
    """Stores of the same video data (written separately, or copied) share caches; stores of other video data of the
    same metadata (packets of equal sizes, a byte changed) can't"""
    paths = _store(_frames_of())
    cache = _open(paths).video_frame_cache
    _open(_store(_frames_of())).set_video_frame_cache(cache)
    copy = UPath(tempfile.mkdtemp()) / paths[0].name
    copy.write_bytes(paths[0].read_bytes())
    _open([copy]).set_video_frame_cache(cache)
    other = _write(_changed(_frames_of(), "byte"))
    with pytest.raises(ValueError, match="holds images of another video"):
        other.set_video_frame_cache(cache)


def test_async_reads() -> None:
    """Asynchronous reads fetch the GOPs asynchronously (no synchronous blob reads) and decode off the event loop,
    returning the images of synchronous reads"""
    reader = _write(_frames_of())
    timestamps = [int(_timestamps(rank)[1]) for rank in (0, 8, 14)]
    expected = [image.to_numpy() for image in reader.get_images(timestamps, decoders={"video": _DecoderOfPackets()})]
    decoder = _DecoderOfPackets()
    reader.set_video_frame_cache(VideoFrameCache())

    async def read() -> Tuple[List[np.ndarray], int]:
        images = await reader.get_images_async(timestamps, decoders={"video": decoder})
        return [image.to_numpy() for image in images], threading.get_ident()

    with unittest.mock.patch.object(nodes.Array, "read_bytes", side_effect=AssertionError("synchronous read")):
        images, loop_thread = asyncio.run(read())
    assert all(np.array_equal(image, reference) for image, reference in zip(images, expected))
    assert decoder.threads and loop_thread not in decoder.threads


def test_decode_only_packets() -> None:
    frames = _frames_of()
    # Packets outside of the sequence range, e.g., of a cut through a GOP: decode-only
    reader = _write(frames, HalfClosedInterval(int(_timestamps(2)[0]), int(_timestamps(15)[1])))
    assert reader.frames_count == 13
    (clip,) = reader.get_encoded_video_clips([0])
    assert _frames(clip) == [-1, 1, -1, 0, 4, 2, 3] and _ranks(clip) == [0, 3, 1, 2, 6, 4, 5]
    # Packets without timestamps
    reader = _write(_frames_of(without_timestamps=(0, 5)))
    assert reader.frames_count == 15
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [-1, 2, 0, 1, 4, 3, -1]
    # Leading frames of an open first GOP can't be decoded
    reader = _write(_frames_of([GOPS[2]]))
    assert reader.frames_count == 4
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [0, -1, -1, 3, 1, 2]


def test_gops_without_frames_are_dropped() -> None:
    reader = _write(_frames_of(), HalfClosedInterval(int(_timestamps(7)[0]), int(_timestamps(10)[1]) + 1))
    assert (reader.frames_count, reader.gop_of_frame(3)) == (4, 0)
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [0, 3, 1, 2]
    # Unless an open GOP with frames decodes from them
    reader = _write(_frames_of(), HalfClosedInterval(int(_timestamps(11)[0]), int(_timestamps(12)[1]) + 1))
    # The GOP without frames is stored for the clips of the open GOP's frames, which decode from it
    assert (reader.frames_count, reader.gop_of_frame(1)) == (2, 1)
    assert _frames(reader.get_encoded_video_clips([0])[0]) == [-1] * 5 + [0, 1, -1, -1, -1]


def test_zero_packet_camera() -> None:
    """A recording outside of the sequence range stores no packets: the camera opens without frames"""
    reader = _write(_frames_of(), HalfClosedInterval(100_000, 200_000))
    assert reader.frames_count == 0
    assert reader.get_encoded_video_clips([]) == []
    assert _write([]).frames_count == 0


def test_packets_are_consumed_lazily() -> None:
    """GOPs are stored while packets are consumed (recordings don't need to fit into memory)"""
    consumed = []
    stored_at = []

    def frames() -> Iterator[Frame]:
        for frame in _frames_of(GOPS + [[17 + rank for rank in GOPS[1]]]):
            consumed.append(frame)
            yield frame

    create_bytes_array = nodes.Group.create_bytes_array

    def record(group: nodes.Group, name: str, data: bytes, **kwargs: object) -> nodes.Array:
        stored_at.append(len(consumed))
        return create_bytes_array(group, name, data, **kwargs)  # ty: ignore[invalid-argument-type]

    with unittest.mock.patch.object(nodes.Group, "create_bytes_array", autospec=True, side_effect=record):
        _write(frames())
    # Each GOP is stored once the GOP after the next one starts: two GOPs are held in memory
    assert stored_at == [12, 18, 21, 21]


#: The SPS of a 128x32 HEVC stream (x265)
SPS_128X32 = bytes.fromhex("0000000142010101600000030090000003000003001ea010208596566b932bc05a020000030002000003003c10")


@pytest.mark.parametrize(
    "frames, message",
    [
        ([_frame(b"x", False, 0, _timestamps(0))], "keyframe"),
        # In-band parameter sets of another format: identical ones are fine
        (
            [_frame(CONFIG + b"x", True, 0, _timestamps(0)), _frame(SPS_128X32, True, 1)],
            "changes its format mid-stream .hevc 128x32",
        ),
        ([_frame(b"x", True, 0, _timestamps(0)), _frame(b"y", False, 0, _timestamps(1))], "display rank"),
        ([_frame(b"", True, 0, _timestamps(0))], "empty"),
        ([_frame(b"x", True, 0, _timestamps(0).astype(np.int64))], "uint64 array of shape"),
        ([_frame(b"x", True, 0, np.array([0, 1, 2], dtype=np.uint64))], "uint64 array of shape"),
        # Display order != timestamp order
        ([_frame(b"x", True, 0, _timestamps(1)), _frame(b"y", False, 1, _timestamps(0))], "display order"),
        ([_frame(b"x", True, 0, _timestamps(0)), _frame(b"y", False, 1, _timestamps(0))], "same end"),
    ],
)
def test_invalid_videos(frames: List[Frame], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _write(frames)


def test_invalid_encodings() -> None:
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
    # Encodings must be the ones their codec configuration states
    for encoding in (
        dataclasses.replace(ENCODING, width=128),
        dataclasses.replace(ENCODING, bit_depth=10),
        dataclasses.replace(ENCODING, codec=VideoEncoding.Codec.H264),
    ):
        with pytest.raises(ValueError, match="doesn't match its codec configuration|no SPS"):
            camera.store_video(encoding, CONFIG, [])
    with pytest.raises(ValueError, match="codec configuration"):
        camera.store_video(ENCODING, b"", [])
    with pytest.raises(ValueError, match="store_video"):
        camera.finalize()
    camera.store_video(ENCODING, CONFIG, [])
    with pytest.raises(ValueError, match="once"):
        camera.store_video(ENCODING, CONFIG, [])
