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
import unittest

from pathlib import Path

import numpy as np

from upath import UPath

import ncore.data.decoders as decoders  # noqa: E402

from docs.examples.video_decoders.pyav_decoder import PyAVVideoDecoder  # noqa: E402
from ncore.data.decoders import (  # noqa: E402
    ChromaFormat,
    ColorInfo,
    ColorRange,
    VideoCodec,
    VideoEncoding,
    VideoFrameDecoder,
)
from ncore.data.v4 import (  # noqa: E402
    CameraVideoSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.geometry import HalfClosedInterval  # noqa: E402


def _fixture(name: str) -> Path:
    from python.runfiles import Runfiles

    runfiles = Runfiles.Create()
    assert runfiles is not None
    return Path(runfiles.Rlocation(f"_main/ncore/impl/data/testdata/video/{name}") or "")


def _reader(name: str, directory: str):
    meta = json.loads(_fixture(f"{name}.json").read_text())
    fixture = np.load(_fixture(f"{name}.npz"))
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name=name,
        sequence_id=name,
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
    )
    camera = writer.register_component_writer(CameraVideoSensorComponent.Writer, "camera")
    camera.set_stream(
        VideoEncoding(
            codec=VideoCodec(meta["codec"]),
            codec_config=fixture["codec_config"].tobytes(),
            width=meta["width"],
            height=meta["height"],
            chroma_format=ChromaFormat.YUV420,
            bit_depth=8,
            color=ColorInfo(matrix=meta["color_matrix"], range=ColorRange(meta["range"])),
        )
    )
    data, offset = fixture["packet_data"].tobytes(), 0
    for size, key, rank in zip(fixture["packet_sizes"], fixture["packet_keyframes"], fixture["packet_display_ranks"]):
        camera.store_packet(
            data[offset : offset + size],
            is_keyframe=bool(key),
            display_rank=int(rank),
            frame_timestamps_us=np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        offset += size
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(CameraVideoSensorComponent.Reader)[
        "camera"
    ]
    return reader, fixture


class TestPyAVVideoDecoder(unittest.TestCase):
    def test_decodes_the_reference_frames(self) -> None:
        for name in ("h264_bframes", "hevc_open_gop", "av1"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                reader, fixture = _reader(name, directory)
                frames = VideoFrameDecoder(reader).decode(
                    list(range(reader.frames_count)), PyAVVideoDecoder(output="nv12")
                )
                digests = [hashlib.md5(frames[i].tobytes()).hexdigest() for i in range(reader.frames_count)]
                self.assertEqual(digests, list(fixture["yuv_md5"]))

                # RGB is the reference conversion of the decoded YUV (identical to other decoders of the same YUV)
                last = reader.frames_count - 1
                (clip,) = reader.get_clips([last])
                np.testing.assert_array_equal(
                    PyAVVideoDecoder().decode(clip)[last],
                    decoders.yuv420_to_rgb(
                        fixture["last_y"], fixture["last_uv"], decoders.YuvToRgb.parse("bt709-limited")
                    ),
                )


if __name__ == "__main__":
    unittest.main()
