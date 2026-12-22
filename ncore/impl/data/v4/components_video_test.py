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

from typing import Iterable, Iterator, List, Optional, Tuple, cast

import numpy as np
import pytest

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.camera_codecs.decoders import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.testing import lossless_hevc_clip
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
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


Frame = CameraSensorComponent.VideoWriter.Frame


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
        for timestamp_us in _video(reader).frames_of_gop(gop)
    )
    assert stored == reader.frames_timestamps_us[:, 1].tolist()


def _open(paths: List[UPath]) -> CameraSensorComponent.Reader:
    """Opens the video camera of a sequence anew"""
    return SequenceComponentGroupsReader(paths).open_component_readers(CameraSensorComponent.Reader)["camera"]


def _store(frames: Iterable[Frame], interval: HalfClosedInterval = HalfClosedInterval(0, 1_000_000)) -> List[UPath]:
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(tempfile.mkdtemp()),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=interval,
        generic_meta_data={},
        store_type="itar",
    )
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera", "cameras")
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
    assert _video(reader).encoding == ENCODING
    assert reader.frames_count == 17
    np.testing.assert_array_equal(reader.frames_timestamps_us, np.stack([_timestamps(r) for r in range(17)]))
    assert reader.get_frame_generic_meta_data(int(_timestamps(4)[1])) == {"rank": 4}
    # Frames by their end-of-frame timestamps
    assert [_video(reader).gop_of_frame(_end(rank)) for rank in (0, 7, 11, 16)] == [0, 1, 2, 2]
    assert _video(reader).frames_of_gop(1) == [_end(rank) for rank in (7, 8, 9, 10)]
    # A closed GOP's clip: its packets in decode order with their display ranks (frames numbered by frame index)
    (clip,) = _video(reader).get_encoded_video_clips([_end(9)])
    assert (clip.codec_config, clip.wanted_frame_indices) == (CONFIG, (9,))
    assert _frames(clip) == [7, 10, 8, 9] and _ranks(clip) == [7, 10, 8, 9]
    assert [data for _, _, data in clip.packets] == [frame.packet.data for frame in frames[7:11]]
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
        _video(reader).gop_of_frame(_end(17))
    with pytest.raises(KeyError, match="No frame with end-of-frame timestamp 1"):
        reader.get_images([1])


def test_index_is_read_with_the_metadata() -> None:
    """Opening a camera reads no arrays, a clip reads the blobs of its GOPs only"""
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera").store_video(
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
    assert (reader.frames_count, _video(reader).gop_of_frame(_end(10))) == (4, 0)
    assert _frames(_video(reader).get_encoded_video_clips([_end(7)])[0]) == [0, 3, 1, 2]
    # Unless an open GOP with frames decodes from them
    reader = _write(_frames_of(), HalfClosedInterval(int(_timestamps(11)[0]), int(_timestamps(12)[1]) + 1))
    # The GOP without frames is stored for the clips of the open GOP's frames, which decode from it
    assert (reader.frames_count, _video(reader).gop_of_frame(_end(12))) == (2, 1)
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
            camera.store_video(encoding, CONFIG, [])
    with pytest.raises(ValueError, match="codec configuration"):
        camera.store_video(ENCODING, b"", [])
    # Video cameras store 4:2:0 video only (other storable chroma formats are for other video streams)
    for chroma_format in (VideoEncoding.ChromaFormat.MONO, VideoEncoding.ChromaFormat.YUV444):
        clip, _ = lossless_hevc_clip(chroma_format, 8)
        with pytest.raises(ValueError, match="of a video camera, only yuv420"):
            camera.store_video(clip.encoding, clip.codec_config, [])
    with pytest.raises(ValueError, match="store_video"):
        camera.finalize()
    camera.store_video(ENCODING, CONFIG, [])
    with pytest.raises(ValueError, match="once"):
        camera.store_video(ENCODING, CONFIG, [])


def _store_cameras(directory: str, edit_video_attrs: Optional[dict] = None) -> List[UPath]:
    """A sequence with an image camera "image" and a video camera "video" in one component store (the video camera's
    component attributes updated by ``edit_video_attrs``: None removes an attribute)"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(CameraSensorComponent.ImageWriter, "image").store_image(
        EncodedImage(b"png", ImageEncoding(ImageEncoding.Codec.PNG)), _timestamps(0)
    )
    video = writer.register_component_writer(CameraSensorComponent.VideoWriter, "video")
    video.store_video(ENCODING, CONFIG, _frames_of())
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
