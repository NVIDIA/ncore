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

"""Tests of the example PyAV video decoder plugin against the video test fixtures.

Run by Bazel (//docs/examples/video_decoders:pytest_pyav_decoder), with a pinned PyAV wheel as test-only dependency.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import types
import unittest
import unittest.mock

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, cast

import av
import numpy as np

from upath import UPath

import ncore.data.camera_codecs as camera_codecs

from docs.examples.video_decoders import pyav_decoder
from docs.examples.video_decoders.pyav_decoder import PyAVVideoDecoder
from ncore.data.camera_codecs import EncodedVideoClip, VideoEncoding
from ncore.data.v4 import (
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)
from ncore.geometry import HalfClosedInterval


#: The decodable fixtures (8-bit 4:2:0): closed / open GOPs, B-frames (incl. B-pyramids), all codecs
FIXTURES = ("h264_bframes", "h264_open_gop_bpyramid", "hevc_closed_gop", "hevc_open_gop", "av1")


def _fixture(name: str) -> Path:
    from python.runfiles import Runfiles

    runfiles = Runfiles.Create()
    assert runfiles is not None
    return Path(runfiles.Rlocation(f"test-data-video/{name}") or "")


def _reader(name: str, directory: str, decode_only: Sequence[int] = ()):
    """Stores a fixture as video camera (the packets of the given display ranks as decode-only packets, without
    timestamps)"""
    meta = json.loads(_fixture(f"{name}.json").read_text())
    fixture = np.load(_fixture(f"{name}.npz"))
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name=name,
        sequence_id=name,
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
    )
    camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
    camera.set_stream(
        VideoEncoding(
            codec=VideoEncoding.Codec(meta["codec"]),
            codec_config=fixture["codec_config"].tobytes(),
            width=meta["width"],
            height=meta["height"],
            chroma_format=VideoEncoding.ChromaFormat(meta["chroma_format"]),
            bit_depth=8,
            color=VideoEncoding.Color(matrix=meta["color_matrix"], range=VideoEncoding.Color.Range(meta["range"])),
        )
    )
    data, offset = fixture["packet_data"].tobytes(), 0
    for size, key, rank in zip(fixture["packet_sizes"], fixture["packet_keyframes"], fixture["packet_display_ranks"]):
        camera.store_packet(
            data[offset : offset + size],
            is_keyframe=bool(key),
            display_rank=int(rank),
            frame_timestamps_us=(
                None if rank in decode_only else np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64)
            ),
        )
        offset += size
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(VideoCameraSensorComponent.Reader)[
        "camera"
    ]
    return reader, fixture


def _decode(decoder: PyAVVideoDecoder, clip: EncodedVideoClip) -> Dict[int, np.ndarray]:
    """Decodes a clip, returning its decoded images by frame index (decoders return them in the order of the clip's
    wanted frame indices)"""
    images = decoder.decode_clip(clip)
    assert len(images) == len(clip.wanted_frame_indices)
    return {frame_index: np.from_dlpack(image) for frame_index, image in zip(clip.wanted_frame_indices, images)}


def _md5(image: np.ndarray) -> str:
    return hashlib.md5(image.tobytes()).hexdigest()


class TestPyAVVideoDecoder(unittest.TestCase):
    def test_decodes_the_reference_images(self) -> None:
        for name in FIXTURES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                reader, fixture = _reader(name, directory)
                decoder = PyAVVideoDecoder(output="nv12")
                images = {
                    frame_index: image
                    for clip in reader.get_encoded_video_clips(range(reader.frames_count))
                    for frame_index, image in _decode(decoder, clip).items()
                }
                self.assertEqual([_md5(images[i]) for i in range(reader.frames_count)], list(fixture["yuv_md5"]))

                # RGB is the reference conversion of the decoded YUV (identical to other decoders of the same YUV)
                last = reader.frames_count - 1
                (clip,) = reader.get_encoded_video_clips([last])
                np.testing.assert_array_equal(
                    _decode(PyAVVideoDecoder(), clip)[last],
                    camera_codecs.YuvToRgb.parse("bt709-limited").yuv420(fixture["last_y"], fixture["last_uv"]),
                )

    def test_returns_the_wanted_frames_in_their_order(self) -> None:
        """The images of sparse wanted frames are returned in the order of the wanted frame indices, also of clips with
        packets in another order than their frames (e.g., B-frames decoded after the frames they precede in display
        order)"""
        reordered = set()
        for name in FIXTURES:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                reader, fixture = _reader(name, directory)
                clips = reader.get_encoded_video_clips(range(1, reader.frames_count, 3))
                decoder = PyAVVideoDecoder(output="nv12")
                for clip in clips:
                    if [i for i, _, _ in clip.packets if i in clip.wanted_frame_indices] != list(
                        clip.wanted_frame_indices
                    ):
                        reordered.add(name)
                    self.assertEqual(
                        [_md5(np.from_dlpack(image)) for image in decoder.decode_clip(clip)],
                        [fixture["yuv_md5"][i] for i in clip.wanted_frame_indices],
                    )
        # (images returned in the decode order of their packets are detected only by clips with reordered frames)
        self.assertTrue(reordered)

    def test_decode_only_packets_are_decoded_but_not_returned(self) -> None:
        """Decode-only packets (frame index -1, e.g., frames outside of the stored time range) don't shift the images
        of other frames, wherever they are in display order (e.g., a trailing decode-only packet of the last GOP,
        decoded before frames displayed before it)"""
        for name in FIXTURES:
            frames_count = len(np.load(_fixture(f"{name}.npz"))["yuv_md5"])
            for decode_only in (
                [frames_count - 1],
                [frames_count - 3, frames_count - 2, frames_count - 1],
                [0, 1, frames_count - 2, frames_count - 1],
                [frames_count - 6],
            ):
                with self.subTest(name=name, decode_only=decode_only), tempfile.TemporaryDirectory() as directory:
                    reader, fixture = _reader(name, directory, decode_only)
                    ranks = [rank for rank in range(frames_count) if rank not in decode_only]
                    clips = reader.get_encoded_video_clips(range(reader.frames_count))
                    self.assertIn(-1, [i for clip in clips for i, _, _ in clip.packets])
                    images = {
                        frame_index: image
                        for clip in clips
                        for frame_index, image in _decode(PyAVVideoDecoder(output="nv12"), clip).items()
                    }
                    self.assertEqual(
                        [_md5(images[i]) for i in range(reader.frames_count)], list(fixture["yuv_md5"][ranks])
                    )

    def test_presentation_timestamps_are_display_ranks(self) -> None:
        """The decoder passes the display ranks of the packets to the codec as presentation timestamps: unique, and
        increasing in display order, also of decode-only packets (codecs assigning timestamps to images in display
        order, e.g., NVDEC, need them so; FFmpeg passes each packet's timestamp through to its image, so this decoder
        would return the right images with frame indices as well, but frame indices aren't such timestamps)"""
        frames_count = len(np.load(_fixture("h264_bframes.npz"))["yuv_md5"])
        with tempfile.TemporaryDirectory() as directory:
            reader, _ = _reader("h264_bframes", directory, [frames_count - 1])
            (clip,) = reader.get_encoded_video_clips([reader.frames_count - 1])
        self.assertIn(-1, [i for i, _, _ in clip.packets])
        timestamps: List[Optional[int]] = []

        class _RecordingContext:
            """A codec context recording the presentation timestamps of the packets it decodes"""

            def __init__(self, context: av.VideoCodecContext) -> None:
                self._context = context

            def decode(self, packet: Optional[av.Packet] = None) -> List[av.VideoFrame]:
                if packet is not None:
                    timestamps.append(packet.pts)
                return self._context.decode(packet)

        def create(codec: str, mode: Literal["r", "w"]) -> _RecordingContext:
            return _RecordingContext(cast(av.VideoCodecContext, av.CodecContext.create(codec, mode)))

        with unittest.mock.patch.object(
            pyav_decoder,
            "av",
            types.SimpleNamespace(**{**vars(av), "CodecContext": types.SimpleNamespace(create=create)}),
        ):
            PyAVVideoDecoder(output="nv12").decode_clip(clip)
        self.assertEqual(timestamps, [rank for _, rank, _ in clip.packets])

    def test_decodes_reads_of_video_cameras(self) -> None:
        """The usage of the module docstring: the decoder decodes reads as their video decoders, or as the default
        video decoders, and is registered by name"""
        self.assertIsInstance(camera_codecs.video_decoders.create("pyav-example"), PyAVVideoDecoder)
        with tempfile.TemporaryDirectory() as directory:
            reader, fixture = _reader("hevc_open_gop", directory)
            timestamps_us = [int(t) for t in reader.frames_timestamps_us[:, 1]]
            expected = [fixture["yuv_md5"][reader.get_frame_index(t)] for t in timestamps_us]
            # (nv12 output only for the md5 comparison with the fixtures, outside the [H, W, C] RGB contract of reads)
            decoders: camera_codecs.CameraDecoders = {"video": [PyAVVideoDecoder(output="nv12")]}
            images = reader.get_decoded_images(timestamps_us, decoders=decoders)
            self.assertEqual([_md5(image.to_numpy()) for image in images], expected)

            camera_codecs.set_default_decoders(decoders)
            self.addCleanup(camera_codecs.set_default_decoders, None)
            self.assertEqual(_md5(reader.get_decoded_image(timestamps_us[-1]).to_numpy()), expected[-1])


if __name__ == "__main__":
    unittest.main()
