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
import logging
import tempfile
import threading
import unittest.mock

from typing import Any, Iterable, Iterator, List, Optional, Tuple, cast

import numpy as np
import pytest

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.camera_codecs.decoders import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder, lossless_hevc_clip
from ncore.impl.data.camera_codecs.video import EncodedVideo, EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.compat import CameraKind
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


def _video(reader: CameraSensorComponent.Reader) -> CameraSensorComponent.VideoStorageReader:
    """The video storage of a video camera's reader"""
    assert reader.video_storage is not None
    return reader.video_storage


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


def _end(rank: int) -> int:
    """The end-of-frame timestamp of the frame of a display rank"""
    return int(_timestamps(rank)[1])


Frame = CameraSensorComponent.VideoWriter._Frame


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
) -> CameraSensorComponent.Reader:
    reader = _open(_store(frames, interval))
    _check_frames_within(reader, interval)
    return reader


def _check_frames_within(reader: CameraSensorComponent.Reader, interval: HalfClosedInterval) -> None:
    """Every stored frame lies within the sequence time range (start and end), and is a frame of the video index"""
    for start_us, end_us in reader.frames_timestamps_us.tolist():
        assert start_us in interval and end_us in interval, (start_us, end_us, interval)
    stored = sorted(
        timestamp_us
        for gop in range(len(_video(reader)._gop_decode_start))
        for timestamp_us in _frames_of_gop(reader, gop)
    )
    assert stored == reader.frames_timestamps_us[:, 1].tolist()


def _open(paths: List[UPath]) -> CameraSensorComponent.Reader:
    """Opens the video camera of a sequence anew"""
    return SequenceComponentGroupsReader(paths).open_component_readers(CameraSensorComponent.Reader)["camera"]


def _cut(frames: Iterable[Frame], interval: HalfClosedInterval) -> Iterator[Frame]:
    """The frames with those not fully within the interval made decode-only explicitly (timestamps None)"""
    for frame in frames:
        timestamps = frame.frame_timestamps_us
        if timestamps is not None and not (int(timestamps[0]) in interval and int(timestamps[1]) in interval):
            frame = dataclasses.replace(frame, frame_timestamps_us=None)
        yield frame


def _store(frames: Iterable[Frame], interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)) -> List[UPath]:
    """Stores the frames of a sequence of the interval (frames not fully within it: decode-only)"""
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(tempfile.mkdtemp()),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="itar",
    )
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera", "cameras")
    camera._store_packets(ENCODING, CONFIG, _cut(frames, interval))
    return writer.finalize()


@pytest.mark.parametrize("rank", [2, 15])
def test_frames_outside_of_the_sequence_range_raise(rank: int) -> None:
    """Frames with timestamps outside of the sequence time range (not made decode-only) raise, naming the frame"""
    start, end = (int(t) for t in _timestamps(rank))
    interval = HalfClosedInterval(start + 1, 1_000_000) if rank == 2 else HalfClosedInterval(0, end)
    frames = [frame for frame in _cut(_frames_of(), interval)]
    index = next(i for i, frame in enumerate(frames) if frame.packet.display_rank == rank)
    frames[index] = dataclasses.replace(frames[index], frame_timestamps_us=_timestamps(rank))
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", interval, {}, store_type="itar")
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera", "cameras")
    with pytest.raises(
        ValueError, match=rf"display rank {rank} \(\[{start}, {end}\]\) is outside of the sequence time"
    ):
        camera._store_packets(ENCODING, CONFIG, frames)


def _gop_of_frame(reader: CameraSensorComponent.Reader, timestamp_us: int) -> int:
    """The GOP of a frame by its end-of-frame timestamp (KeyError for other timestamps)"""
    return _video(reader)._gop_of_frame_index(_video(reader)._frame_index(timestamp_us))


def _frames_of_gop(reader: CameraSensorComponent.Reader, gop: int) -> List[int]:
    """The end-of-frame timestamps of the frames of a GOP, ascending"""
    return [int(reader.frames_timestamps_us[index, 1]) for index in _video(reader)._frame_indices_of_gop(gop)]


def _frames(clip: EncodedVideoClip) -> List[int]:
    return [packet.frame_index for packet in clip.packets]


def _ranks(clip: EncodedVideoClip) -> List[int]:
    return [packet.display_rank for packet in clip.packets]


def test_round_trip() -> None:
    # Repeated in-band parameter sets, identical to the codec configuration, are stored as they are
    frames = _frames_of()
    frames[7] = dataclasses.replace(
        frames[7], packet=dataclasses.replace(frames[7].packet, data=CONFIG + frames[7].packet.data)
    )
    reader = _write(frames)
    assert _video(reader).encoding == ENCODING
    assert reader.frames_count == 17
    np.testing.assert_array_equal(reader.frames_timestamps_us, np.stack([_timestamps(r) for r in range(17)]))
    assert reader.get_frame_generic_meta_data(int(_timestamps(4)[1])) == {"rank": 4}
    # The GOPs of the frames (internal: the public reads address frames by timestamp, clips number them by index)
    assert not hasattr(_video(reader), "gop_of_frame") and not hasattr(_video(reader), "frames_of_gop")
    assert [_gop_of_frame(reader, _end(rank)) for rank in (0, 7, 11, 16)] == [0, 1, 2, 2]
    assert _frames_of_gop(reader, 1) == [_end(rank) for rank in (7, 8, 9, 10)]
    # A closed GOP's clip: its packets in decode order with their display ranks (frames numbered by frame index)
    (clip,) = _video(reader).get_encoded_video_clips([_end(9)])
    assert (clip.codec_config, clip.wanted_frame_indices) == (CONFIG, (9,))
    assert _frames(clip) == [7, 10, 8, 9] and _ranks(clip) == [7, 10, 8, 9]
    assert [packet.data for packet in clip.packets] == [frame.packet.data for frame in frames[7:11]]
    # Leading frames of the open GOP decode from the previous GOP
    (clip,) = _video(reader).get_encoded_video_clips([_end(11)])
    assert _frames(clip) == [7, 10, 8, 9, 13, 11, 12, 16, 14, 15]
    # Frames sharing GOPs share clips, overlapping GOP ranges merge, repeated frames are wanted once
    clips = _video(reader).get_encoded_video_clips([_end(rank) for rank in (8, 14, 0, 5, 5)])
    assert [c.wanted_frame_indices for c in clips] == [(0, 5), (8, 14)]
    # Other timestamps raise KeyError
    for read in (_video(reader).get_encoded_video_clips, _video(reader).get_encoded_video_clips_async):
        with pytest.raises(KeyError, match="No frame with end-of-frame timestamp 1"):
            result = read([_end(8), 1])
            if asyncio.iscoroutine(result):
                asyncio.run(result)
    with pytest.raises(KeyError):
        _gop_of_frame(reader, _end(17))
    with pytest.raises(KeyError, match="No frame with end-of-frame timestamp 1"):
        reader.get_images([1])


def test_index_is_read_with_the_metadata() -> None:
    """Opening a camera reads no arrays, a clip reads the blobs of its GOPs only"""
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera")._store_packets(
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
            reader = component_reader.open_component_readers(CameraSensorComponent.Reader)["camera"]
            assert reads == []
            _video(reader).get_encoded_video_clips([_end(8)])
    assert reads == ["/cameras/camera/video/gops/1"]


@pytest.mark.parametrize(
    "ranks, groups",
    [
        # Frames of the open GOP (11, 14) share the clip of the GOP it decodes from (8): one group, not one per GOP
        ([14, 8, 0, 11, 5], [[2, 4], [0, 1, 3]]),
        # A frame of the open GOP alone: its clip still starts at the previous GOP
        ([14, 0], [[1], [0]]),
        # Repeated timestamps: every position, in its clip's group
        ([8, 8, 3, 8], [[2], [0, 1, 3]]),
        ([], []),
    ],
)
def test_group_by_clip(ranks: List[int], groups: List[List[int]]) -> None:
    """Positions of frames grouped as get_encoded_video_clips forms clips (in its order), without reading video data;
    reading each group decodes each GOP once"""
    reader = _write(_frames_of())
    timestamps_us = [_end(rank) for rank in ranks]
    with unittest.mock.patch.object(nodes.Array, "read_bytes", side_effect=AssertionError("video data read")):
        assert _video(reader).group_by_clip(timestamps_us) == groups
    # The groups are the clips: the same frames, in the same order
    clips = _video(reader).get_encoded_video_clips(timestamps_us)
    frame_index = {int(end): index for index, end in enumerate(reader.frames_timestamps_us[:, 1])}
    assert [sorted({frame_index[timestamps_us[p]] for p in group}) for group in groups] == [
        list(clip.wanted_frame_indices) for clip in clips
    ]
    # One clip per group: each GOP read once over the groups' reads
    for group in groups:
        assert len(_video(reader).get_encoded_video_clips([timestamps_us[p] for p in group])) == 1
    with pytest.raises(KeyError, match="No frame with end-of-frame timestamp 1"):
        _video(reader).group_by_clip([_end(8), 1])


def test_group_by_clip_batches_decode_each_gop_once() -> None:
    """Reads batched by group_by_clip (up to N groups per get_images_async call, as data loaders bound their concurrent
    reads) decode each GOP once and return every requested frame"""
    reader = _write(_frames_of())
    decoder = FakeVideoDecoder(scale=1)
    # (no frame cache: a GOP decoded again would be decoded, not read from the cache)
    _video(reader).set_video_frame_cache(VideoFrameCache(VideoFrameCache.Parameters(gops=0)))
    timestamps_us = [_end(rank) for rank in (14, 8, 0, 11, 5, 16, 9)]
    max_concurrent_reads = 2
    groups = _video(reader).group_by_clip(timestamps_us)
    batches = [
        ([position for group in batch for position in group], len(batch))
        for batch in (groups[i : i + max_concurrent_reads] for i in range(0, len(groups), max_concurrent_reads))
    ]
    values = {}
    for positions, _ in batches:
        images = asyncio.run(
            reader.get_images_async([timestamps_us[p] for p in positions], decoders={"video": decoder})
        )
        values.update({p: int(image.to_numpy()[0, 0, 0]) for p, image in zip(positions, images)})
    frame_index = {int(end): index for index, end in enumerate(reader.frames_timestamps_us[:, 1])}
    assert values == {p: frame_index[t] for p, t in enumerate(timestamps_us)}
    decoded_gops = [{packet.data for packet in clip.packets} for clip in decoder.clips]
    all_packets = [data for gop in decoded_gops for data in gop]
    assert len(all_packets) == len(set(all_packets)), "a GOP was decoded twice"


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

    frames = [
        _end(rank) for rank in (0, 8, 14)
    ]  # 3 clips of 3 GOPs, the last decoding from the second GOP: 3 GOPs read
    with unittest.mock.patch.object(nodes.Array, "read_bytes", autospec=True, side_effect=meeting_read):
        clips = _video(reader).get_encoded_video_clips(frames)
    threads.clear()

    def recorded_read(array: nodes.Array) -> bytes:
        threads.append(threading.get_ident())
        return read_bytes(array)

    with unittest.mock.patch.object(nodes.Array, "read_bytes", autospec=True, side_effect=recorded_read):
        _video(reader).get_encoded_video_clips([_end(8)])
    assert threads == [threading.get_ident()]
    assert clips == asyncio.run(_video(reader).get_encoded_video_clips_async(frames))


class _DecoderOfPackets(VideoDecoder):
    """Decodes each wanted frame to an image of its packet's first byte, recording the threads decoding"""

    def __init__(self) -> None:
        self.threads: List[int] = []

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        return DecoderSupport.yes()

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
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
        _video(reader).set_video_frame_cache(cache)
        assert _video(reader).video_frame_cache is cache
        images.append([image.to_numpy() for image in reader.get_images(timestamps, decoders={"video": decoder})])
    assert len(decoder.threads) == 1  # one decode, by the first reader
    assert all(np.array_equal(image, first) for reread in images[1:] for image, first in zip(reread, images[0]))
    # Another video (the same camera name, one packet more)
    other = _write(_frames_of(GOPS + [[17]]))
    with pytest.raises(ValueError, match="holds images of another video"):
        _video(other).set_video_frame_cache(cache)
    assert _video(other).video_frame_cache is not cache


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
        len(_video(reference).video_data_digest) == 64
        and _video(reference).video_data_digest == _video(_write(_frames_of())).video_data_digest
    )
    assert (
        _video(_write(_changed(_frames_of(), change))).video_data_digest == _video(reference).video_data_digest
    ) is same_digest


def test_video_data_digests_of_other_ranks() -> None:
    """Display ranks are video data: the same packets and timestamps with ranks offset give another digest"""
    frames = _frames_of()
    offset = [
        dataclasses.replace(f, packet=dataclasses.replace(f.packet, display_rank=f.packet.display_rank + 100))
        for f in frames
    ]
    assert _video(_write(offset)).video_data_digest != _video(_write(frames)).video_data_digest


def test_frame_caches_of_stores_of_the_same_video_data() -> None:
    """Stores of the same video data (written separately, or copied) share caches; stores of other video data of the
    same metadata (packets of equal sizes, a byte changed) can't"""
    paths = _store(_frames_of())
    cache = _video(_open(paths)).video_frame_cache
    _video(_open(_store(_frames_of()))).set_video_frame_cache(cache)
    copy = UPath(tempfile.mkdtemp()) / paths[0].name
    copy.write_bytes(paths[0].read_bytes())
    _video(_open([copy])).set_video_frame_cache(cache)
    other = _write(_changed(_frames_of(), "byte"))
    with pytest.raises(ValueError, match="holds images of another video"):
        _video(other).set_video_frame_cache(cache)


def test_async_reads() -> None:
    """Asynchronous reads fetch the GOPs asynchronously (no synchronous blob reads) and decode off the event loop,
    returning the images of synchronous reads"""
    reader = _write(_frames_of())
    timestamps = [int(_timestamps(rank)[1]) for rank in (0, 8, 14)]
    expected = [image.to_numpy() for image in reader.get_images(timestamps, decoders={"video": _DecoderOfPackets()})]
    decoder = _DecoderOfPackets()
    _video(reader).set_video_frame_cache(VideoFrameCache())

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
    (clip,) = _video(reader).get_encoded_video_clips([_end(3)])
    assert _frames(clip) == [-1, 1, -1, 0, 4, 2, 3] and _ranks(clip) == [0, 3, 1, 2, 6, 4, 5]
    # Packets without timestamps
    reader = _write(_frames_of(without_timestamps=(0, 5)))
    assert reader.frames_count == 15
    assert _frames(_video(reader).get_encoded_video_clips([_end(3)])[0]) == [-1, 2, 0, 1, 4, 3, -1]
    # Leading frames of an open first GOP can't be decoded
    reader = _write(_frames_of([GOPS[2]]))
    assert reader.frames_count == 4
    assert _frames(_video(reader).get_encoded_video_clips([_end(13)])[0]) == [0, -1, -1, 3, 1, 2]


@pytest.mark.parametrize("straddling", ["start_before", "end_after"])
def test_frames_straddling_the_sequence_range_are_decode_only(straddling: str) -> None:
    """Frames of which one timestamp lies outside of the sequence time range (the start before it, or the end at / after
    its end) are stored as decode-only packets, not as frames"""
    rank = 2 if straddling == "start_before" else 15
    start, end = _timestamps(rank)
    # The range cuts frame `rank`: its start is before the range / its end is the range's (exclusive) end
    interval = (
        HalfClosedInterval(int(start) + 1, 1_000_000)
        if straddling == "start_before"
        else HalfClosedInterval(0, int(end))
    )
    reader = _write(_frames_of(), interval)
    assert _end(rank) not in reader.frames_timestamps_us[:, 1].tolist()
    # Its packet is in the clips (decode-only, frame index -1) where it is needed to decode the frames
    neighbour = rank + 1 if straddling == "start_before" else rank - 1
    (clip,) = _video(reader).get_encoded_video_clips([_end(neighbour)])
    assert rank in _ranks(clip) and _frames(clip)[_ranks(clip).index(rank)] == -1


def test_gops_without_frames_are_dropped() -> None:
    reader = _write(_frames_of(), HalfClosedInterval(int(_timestamps(7)[0]), int(_timestamps(10)[1]) + 1))
    assert (reader.frames_count, _gop_of_frame(reader, _end(10))) == (4, 0)
    assert _frames(_video(reader).get_encoded_video_clips([_end(7)])[0]) == [0, 3, 1, 2]
    # Unless an open GOP with frames decodes from them
    reader = _write(_frames_of(), HalfClosedInterval(int(_timestamps(11)[0]), int(_timestamps(12)[1]) + 1))
    # The GOP without frames is stored for the clips of the open GOP's frames, which decode from it
    assert (reader.frames_count, _gop_of_frame(reader, _end(12))) == (2, 1)
    assert _frames(_video(reader).get_encoded_video_clips([_end(11)])[0]) == [-1] * 5 + [0, 1, -1, -1, -1]


def test_zero_packet_camera() -> None:
    """A recording outside of the sequence range stores no packets: the camera opens without frames"""
    reader = _write(_frames_of(), HalfClosedInterval(100_000, 200_000))
    assert reader.frames_count == 0
    assert _video(reader).get_encoded_video_clips([]) == []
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
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera")
    # Encodings must be the ones their codec configuration states
    for encoding in (
        dataclasses.replace(ENCODING, width=128),
        dataclasses.replace(ENCODING, bit_depth=10),
        dataclasses.replace(ENCODING, codec=VideoEncoding.Codec.H264),
    ):
        with pytest.raises(ValueError, match="doesn't match its codec configuration|no SPS"):
            camera._store_packets(encoding, CONFIG, [])
    with pytest.raises(ValueError, match="codec configuration"):
        camera._store_packets(ENCODING, b"", [])
    # Video cameras store 4:2:0 video only (other storable chroma formats are for other video streams)
    for chroma_format in (VideoEncoding.ChromaFormat.MONO, VideoEncoding.ChromaFormat.YUV444):
        clip, _ = lossless_hevc_clip(chroma_format, 8)
        with pytest.raises(ValueError, match="of a video camera, only yuv420"):
            camera._store_packets(clip.encoding, clip.codec_config, [])
    with pytest.raises(ValueError, match="store_video"):
        camera.finalize()
    camera._store_packets(ENCODING, CONFIG, [])
    with pytest.raises(ValueError, match="once"):
        camera._store_packets(ENCODING, CONFIG, [])


def _store_cameras(directory: str, edit_video_attrs: Optional[dict] = None) -> List[UPath]:
    """A sequence with an image camera "image" and a video camera "video" in one component store (the video camera's
    component attributes updated by ``edit_video_attrs``: None removes an attribute)"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(CameraSensorComponent.ImageWriter, "image").store_image(
        EncodedImage(b"png", ImageEncoding(ImageEncoding.Codec.PNG)), _timestamps(0)
    )
    video = writer.register_component_writer(CameraSensorComponent.VideoWriter, "video")
    video._store_packets(ENCODING, CONFIG, _frames_of())
    if edit_video_attrs is not None:
        finalize = video.finalize

        def finalize_and_edit() -> None:
            finalize()
            for key, value in edit_video_attrs.items():
                if value is None:
                    video._component_meta_data.pop(key, None)
                else:
                    video._component_meta_data[key] = value

        video.finalize = finalize_and_edit  # type: ignore[method-assign]
    return writer.finalize()


def test_one_cameras_component(caplog: pytest.LogCaptureFixture) -> None:
    """Image cameras (v1) and video cameras (v2, storing "video") are instances of the "cameras" component, opened by
    its one reader without logging"""
    with tempfile.TemporaryDirectory() as directory:
        paths = _store_cameras(directory)
        reader = SequenceComponentGroupsReader(paths)
        meta = reader.get_sequence_meta().component_stores[0].components
        assert list(meta) == ["cameras"]
        assert {name: instance.version for name, instance in meta["cameras"].items()} == {"image": "v1", "video": "v2"}
        with caplog.at_level(logging.DEBUG, logger="ncore.impl.data.v4.components"):
            readers = reader.open_component_readers(CameraSensorComponent.Reader)
        assert caplog.records == []
        image, video = readers["image"], readers["video"]
        assert (image.kind, video.kind) == (CameraKind.IMAGE, CameraKind.VIDEO)
        assert image.video_storage is None and video.image_storage is None
        assert _video(video).encoding == ENCODING and video.frames_count == 17
        assert image.image_storage is not None
        assert image.image_storage.get_encoded_image(int(_timestamps(0)[1])).data == b"png"
        # The layout discriminator of video cameras, image cameras have none
        assert video._component_meta_data["storage"] == "video"
        assert "storage" not in image._component_meta_data


@pytest.mark.parametrize(
    "edit, message",
    [
        ({"storage": None}, "stores its frames as None, not as 'video'"),
        ({"storage": "image"}, "stores its frames as 'image', not as 'video'"),
    ],
)
def test_video_cameras_without_their_storage(edit: dict, message: str) -> None:
    """Video cameras (v2) store their layout: other layouts are rejected (e.g., future image layouts of v2)"""
    with tempfile.TemporaryDirectory() as directory:
        reader = SequenceComponentGroupsReader(_store_cameras(directory, edit))
        with pytest.raises(ValueError, match=message):
            reader.open_component_readers(CameraSensorComponent.Reader)


def test_unknown_camera_versions_are_skipped(caplog: pytest.LogCaptureFixture) -> None:
    """Cameras of unknown versions (e.g., of newer versions of NCore) are skipped with one warning, the others open"""
    with tempfile.TemporaryDirectory() as directory:
        reader = SequenceComponentGroupsReader(_store_cameras(directory, {"component_version": "v3"}))
        with caplog.at_level(logging.WARNING, logger="ncore.impl.data.v4.components"):
            readers = reader.open_component_readers(CameraSensorComponent.Reader)
        assert list(readers) == ["image"]
        assert [record.getMessage() for record in caplog.records] == [
            "Skipping component 'cameras' instance 'video': version 'v3' is not supported by "
            "CameraSensorComponent.Reader (written by another version of NCore?)"
        ]


def test_camera_writer_versions() -> None:
    assert (
        CameraSensorComponent.ImageWriter.get_component_version(),
        CameraSensorComponent.VideoWriter.get_component_version(),
    ) == ("v1", "v2")
    assert CameraSensorComponent.ImageWriter.get_component_name() == "cameras"
    assert CameraSensorComponent.VideoWriter.get_component_name() == "cameras"


def _store_stream(
    video: EncodedVideo,
    interval: HalfClosedInterval,
    generic_data: Optional[Iterable[Any]] = None,
    generic_meta_data: Optional[Iterable[Any]] = None,
) -> CameraSensorComponent.Reader:
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", interval, {}, store_type="itar")
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera", "cameras")
    camera.store_video(video, generic_data=generic_data, generic_meta_data=generic_meta_data)
    return _open(writer.finalize())


def _video_of_frames() -> EncodedVideo:
    """The encoded video of the packets of _frames_of() (B-frames, an open GOP)"""
    return EncodedVideo.of_packets([frame.packet for frame in _frames_of()], codec_config=CONFIG).with_color(
        sample_range=ENCODING.color.sample_range
    )


#: The start / end timestamps of the frames of _video_of_frames() in display order
STREAM_TIMESTAMPS = np.stack([_timestamps(rank) for rank in range(17)])


@pytest.mark.parametrize("cut", [(0, 1_000_000), (2_000, 15_500)])
def test_store_video(cut: Tuple[int, int]) -> None:
    """store_video stores the frames of the packets in display order (B-frames, an open GOP) as the packet-level
    writer does with them, with their generic data / meta-data (of all frames, those of decode-only frames ignored);
    frames not kept (keep: the sequence range) are decode-only"""
    interval = HalfClosedInterval(*cut)
    video = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS, keep=interval)
    frames = [
        dataclasses.replace(frame, generic_data={"rank": np.array([frame.packet.display_rank])})
        for frame in _frames_of()
    ]
    expected = _open(_store(frames, interval))
    ranks = range(len(STREAM_TIMESTAMPS))
    reader = _store_stream(
        video,
        interval,
        generic_data=[{"rank": np.array([rank])} for rank in ranks],
        generic_meta_data=[{"rank": rank} for rank in ranks],
    )
    _check_frames_within(reader, interval)
    np.testing.assert_array_equal(reader.frames_timestamps_us, expected.frames_timestamps_us)
    assert reader.frames_count > 0
    for end_us in expected.frames_timestamps_us[:, 1].tolist():
        assert reader.get_frame_generic_meta_data(end_us) == expected.get_frame_generic_meta_data(end_us)
        np.testing.assert_array_equal(
            reader.get_frame_generic_data(end_us, "rank"), expected.get_frame_generic_data(end_us, "rank")
        )
        assert _video(reader).get_encoded_video_clips([end_us]) == _video(expected).get_encoded_video_clips([end_us])


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint64])
def test_frame_timestamps_keep(dtype: type) -> None:
    """Timestamps of any integer dtype (signed: frames before 0); frames fully within keep are kept, others (also
    straddling ones, of negative timestamps) decode-only"""
    video = _video_of_frames()
    timestamps = STREAM_TIMESTAMPS.astype(np.int64) - (0 if dtype is np.uint64 else 2_000)
    keep = HalfClosedInterval(0, 12_000)
    # frame 2 starts at 0 (kept); frame 1 ends at -1 500 (negative); frame 14 starts at 12 000 (outside)
    reader = _store_stream(
        video.with_frame_timestamps(timestamps.astype(dtype), keep=keep), HalfClosedInterval(0, 10**6)
    )
    stored = timestamps[(timestamps[:, 0] >= 0) & (timestamps[:, 1] < 12_000)]
    assert len(stored) > 0 and (dtype is np.uint64 or (timestamps[:, 0] < 0).any())
    np.testing.assert_array_equal(reader.frames_timestamps_us, stored.astype(np.uint64))
    assert reader.frames_timestamps_us.dtype == np.uint64
    # straddling the bounds of keep: decode-only
    straddling = HalfClosedInterval(int(timestamps[3, 0]) + 1, int(timestamps[12, 1]))
    reader = _store_stream(
        video.with_frame_timestamps(timestamps.astype(dtype), keep=straddling), HalfClosedInterval(0, 10**6)
    )
    np.testing.assert_array_equal(reader.frames_timestamps_us, timestamps[4:12].astype(np.uint64))


def test_frame_timestamps_keep_the_sequence_by_default() -> None:
    """keep=None keeps the frames within the writer's sequence time range (start and end), the others are decode-only
    (also frames before 0); an explicit keep outside of the sequence raises when stored, naming the frame"""
    video = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS)
    reader = _store_stream(video, HalfClosedInterval(0, 10**6))
    assert reader.frames_count == len(STREAM_TIMESTAMPS)
    # frame 16 [16000, 16500] ends outside of [0, 16400): decode-only
    reader = _store_stream(video, HalfClosedInterval(0, 16_400))
    np.testing.assert_array_equal(reader.frames_timestamps_us, STREAM_TIMESTAMPS[:16].astype(np.uint64))
    shifted = STREAM_TIMESTAMPS.astype(np.int64) - 2_000
    reader = _store_stream(_video_of_frames().with_frame_timestamps(shifted), HalfClosedInterval(0, 10**6))
    np.testing.assert_array_equal(reader.frames_timestamps_us, shifted[shifted[:, 0] >= 0].astype(np.uint64))
    explicit = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS, keep=HalfClosedInterval(0, 10**6))
    with pytest.raises(ValueError, match=r"Frame 16 \(display order\) \[16000, 16500\] is kept but outside"):
        _store_stream(explicit, HalfClosedInterval(0, 16_400))
    negative = _video_of_frames().with_frame_timestamps(shifted, keep=HalfClosedInterval(-(10**6), 10**6))
    with pytest.raises(ValueError, match=r"Frame 0 \(display order\) has invalid timestamps \[-2000, -1500\]"):
        _store_stream(negative, HalfClosedInterval(0, 10**6))


def test_stores_keeping_no_frame_store_empty_cameras(caplog: pytest.LogCaptureFixture) -> None:
    """A store keeping no frame (e.g., of a sequence shorter than a frame) stores an empty video camera, with a warning
    naming the video's timestamps and the kept range (e.g., nanoseconds); the empty camera reads as one without frames"""
    nanoseconds = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS * 1_000_000)
    with caplog.at_level(logging.WARNING):
        reader = _store_stream(nanoseconds, HalfClosedInterval(0, 10**6))
    assert "No frame of the video is kept, it is stored without frames: its timestamps span [0, 16500000000]" in (
        caplog.text
    )
    assert reader.kind is CameraKind.VIDEO and reader.frames_count == 0
    assert reader.frames_timestamps_us.shape == (0, 2)
    video = reader.video_storage
    assert video is not None
    assert video.encoding == _video_of_frames().encoding and len(video.video_data_digest) == 64
    assert video.group_by_clip([]) == [] and video.get_encoded_video_clips([]) == []
    assert reader.get_images([]) == []
    with pytest.raises(KeyError):
        reader.get_images([0])
    caplog.clear()
    outside = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS, keep=HalfClosedInterval(10**6, 2 * 10**6))
    with caplog.at_level(logging.WARNING):
        assert _store_stream(outside, HalfClosedInterval(0, 10**7)).frames_count == 0
    assert "keep given" in caplog.text


def test_keep_is_a_half_closed_interval() -> None:
    """keep of another type (e.g., a tuple, whose `in` is membership) raises TypeError"""
    for keep in ((0, 10**6), range(0, 10**6), [0, 10**6]):
        with pytest.raises(TypeError, match="keep must be a HalfClosedInterval"):
            _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS, keep=keep)  # ty: ignore[invalid-argument-type]


def test_frame_timestamps_checks() -> None:
    """Timestamps of another number of frames than packets raise: when attached for videos of known packet counts
    (sequences of packets, container files), while stored for others (one-shot iterators)"""
    video = _video_of_frames()
    with pytest.raises(ValueError, match="The video has 17 frames, got the timestamps of 16"):
        video.with_frame_timestamps(STREAM_TIMESTAMPS[1:])
    one_shot = EncodedVideo.of_packets(iter([frame.packet for frame in _frames_of()]), codec_config=CONFIG).with_color(
        sample_range=ENCODING.color.sample_range
    )
    with pytest.raises(ValueError, match=r"display rank 16 of a packet is outside of \[0, 16\)"):
        _store_stream(one_shot.with_frame_timestamps(STREAM_TIMESTAMPS[1:]), HalfClosedInterval(0, 10**6))
    # presentation timestamps of another time base given as display ranks: the error says to rank them
    pts = [dataclasses.replace(frame.packet, display_rank=frame.packet.display_rank * 3000) for frame in _frames_of()]
    as_pts = EncodedVideo.of_packets(pts, codec_config=CONFIG).with_color(sample_range=ENCODING.color.sample_range)
    with pytest.raises(ValueError, match="presentation timestamps aren't display ranks: rank them"):
        _store_stream(as_pts.with_frame_timestamps(STREAM_TIMESTAMPS), HalfClosedInterval(0, 10**6))
    # ranked as the docs show: stored
    order = {timestamp: index for index, timestamp in enumerate(sorted(p.display_rank for p in pts))}
    ranked = [dataclasses.replace(packet, display_rank=order[packet.display_rank]) for packet in pts]
    video_of_ranks = EncodedVideo.of_packets(ranked, codec_config=CONFIG).with_color(
        sample_range=ENCODING.color.sample_range
    )
    assert (
        _store_stream(
            video_of_ranks.with_frame_timestamps(STREAM_TIMESTAMPS), HalfClosedInterval(0, 10**6)
        ).frames_count
        == 17
    )
    # cameras: [N, 2] start / end timestamps only
    for shape in (STREAM_TIMESTAMPS[None], STREAM_TIMESTAMPS[:, 1]):
        with pytest.raises(ValueError, match=r"must have shape \(N, 2\)"):
            video.with_frame_timestamps(shape)
    with pytest.raises(ValueError, match="must be of an integer dtype, got float64"):
        video.with_frame_timestamps(STREAM_TIMESTAMPS.astype(np.float64))
    with pytest.raises(ValueError, match=r"Frame 3 \(display order\) has invalid timestamps \[3500, 3000\]"):
        reversed_3 = STREAM_TIMESTAMPS.copy()
        reversed_3[3] = reversed_3[3, ::-1]
        _store_stream(video.with_frame_timestamps(reversed_3), HalfClosedInterval(0, 10**6))
    # (zero-length frames, e.g., of global shutters: allowed)
    zero_length = STREAM_TIMESTAMPS.copy()
    zero_length[:, 1] = zero_length[:, 0]
    assert _store_stream(video.with_frame_timestamps(zero_length), HalfClosedInterval(0, 10**6)).frames_count == 17


def test_store_video_of_a_one_shot_iterator() -> None:
    """Videos of one-shot packet iterators are stored once"""
    packets = iter([frame.packet for frame in _frames_of()])
    video = EncodedVideo.of_packets(packets, codec_config=CONFIG).with_color(sample_range=ENCODING.color.sample_range)
    video = video.with_frame_timestamps(STREAM_TIMESTAMPS)
    assert _store_stream(video, HalfClosedInterval(0, 10**6)).frames_count == 17
    with pytest.raises(ValueError, match="were read already"):
        _store_stream(video, HalfClosedInterval(0, 10**6))


def test_store_video_checks_its_arguments() -> None:
    video = _video_of_frames()
    interval = HalfClosedInterval(0, 1_000_000)
    with pytest.raises(ValueError, match="no frame timestamps"):
        _store_stream(video, interval)
    video = video.with_frame_timestamps(STREAM_TIMESTAMPS)


def test_store_video_consumes_per_frame_data_lazily() -> None:
    """Per-frame data (display order) is consumed as the packets (decode order) are stored: GOP by GOP, buffering only
    the reorder within GOPs, and each frame gets its own entry (B-frames)"""
    gops = GOPS + [[10 + rank for rank in GOPS[1]]]  # (display ranks 0 to 20)
    packets = [frame.packet for frame in _frames_of(gops)]
    video = EncodedVideo.of_packets(packets, codec_config=CONFIG).with_color(sample_range=ENCODING.color.sample_range)
    video = video.with_frame_timestamps(np.stack([_timestamps(rank) for rank in range(len(packets))]))
    consumed: List[int] = []
    stored_at: List[int] = []

    def meta_data() -> Iterator[Any]:
        for rank in range(len(packets)):
            consumed.append(rank)
            yield {"rank": rank}

    create_bytes_array = nodes.Group.create_bytes_array

    def record(group: nodes.Group, name: str, data: bytes, **kwargs: object) -> nodes.Array:
        stored_at.append(len(consumed))
        return create_bytes_array(group, name, data, **kwargs)  # ty: ignore[invalid-argument-type]

    with unittest.mock.patch.object(nodes.Group, "create_bytes_array", autospec=True, side_effect=record):
        reader = _store_stream(video, HalfClosedInterval(0, 10**6), generic_meta_data=meta_data())
    # GOPs are stored once the GOP after the next one starts (as with the packets), with the data read up to the frame
    # displayed latest so far (I13 of the third GOP: 14 entries), not all 21
    assert stored_at == [14, 18, 21, 21], stored_at
    for rank in range(len(packets)):
        assert reader.get_frame_generic_meta_data(_end(rank)) == {"rank": rank}


def test_store_video_per_frame_data_counts() -> None:
    video = _video_of_frames().with_frame_timestamps(STREAM_TIMESTAMPS)
    interval = HalfClosedInterval(0, 10**6)
    with pytest.raises(ValueError, match="The generic_meta_data has 16 entries, but the video 17 frames"):
        _store_stream(video, interval, generic_meta_data=[{}] * 16)
    with pytest.raises(ValueError, match="The generic_data has more entries than the video's 17 frames"):
        _store_stream(video, interval, generic_data=[{}] * 18)
    # (iterables of any kind: generators)
    reader = _store_stream(video, interval, generic_meta_data=({"i": i} for i in range(17)))
    assert reader.get_frame_generic_meta_data(_end(5)) == {"i": 5}
