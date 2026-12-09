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

"""Smoke tests of the tools reading camera frames, on a frame of the test sequence (on the CPU).

(ncore_evaluate_lidar_model is not covered: the lidar of the test sequence has no structured lidar model.)
"""

import tempfile
import unittest

from pathlib import Path
from typing import List, Optional

import click
import cv2
import numpy as np

from click.testing import CliRunner
from python.runfiles import Runfiles
from upath import UPath

from ncore.data import Device, DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.data.camera_codecs import EncodedVideoClip, VideoEncoding, set_default_decoders
from ncore.data.v4 import IntrinsicsComponent, PosesComponent, SequenceComponentGroupsWriter, VideoCameraSensorComponent
from ncore.geometry import HalfClosedInterval
from tools import ncore_export_camera, ncore_export_colored_pc, ncore_project_pc_to_img


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None

_TEST_DATA_PATH = str(
    _RUNFILES.Rlocation("test-data-v4/c9b05cf4-afb9-11ec-b3c2-00044bf65fcb@1648597318700123-1648599151600035.json")
)

_CAMERA_ID = "camera_front_wide_120fov"
_LIDAR_ID = "lidar_gt_top_p128_v4p5"


_VIDEO_WIDTH, _VIDEO_HEIGHT = 16, 8


class _FakeVideoDecoder:
    """Decodes every wanted frame to an image filled with 10 * its frame index (no GPU required), recording the clips
    it decoded"""

    def __init__(self) -> None:
        self.clips: List[EncodedVideoClip] = []

    @property
    def device(self) -> Device:
        return Device.CPU

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        return [
            np.full((_VIDEO_HEIGHT, _VIDEO_WIDTH, 3), 10 * int(index), dtype=np.uint8)
            for index in clip.wanted_frame_indices
        ]


def _write_video_camera_sequence(directory: str) -> List[UPath]:
    """Writes a sequence with a video camera of 3 frames (packets of a fake stream, decodable by _FakeVideoDecoder)"""
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
    )
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose(
        "rig", "world", np.stack([np.eye(4)] * 2).astype(np.float64), np.array([0, 999_999], dtype=np.uint64)
    )
    poses.store_static_pose("video_camera", "rig", np.eye(4, dtype=np.float32))
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    intrinsics.store_camera_intrinsics(
        "video_camera",
        IdealPinholeCameraModelParameters(
            resolution=np.array([_VIDEO_WIDTH, _VIDEO_HEIGHT], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array([_VIDEO_WIDTH / 2, _VIDEO_HEIGHT / 2], dtype=np.float32),
            focal_length=np.array([8.0, 8.0], dtype=np.float32),
        ),
    )
    video_camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera")
    video_camera.set_stream(
        VideoEncoding(
            codec=VideoEncoding.Codec.H264,
            codec_config=b"\x00\x00\x00\x01config",
            width=_VIDEO_WIDTH,
            height=_VIDEO_HEIGHT,
            chroma_format=VideoEncoding.ChromaFormat.YUV420,
            bit_depth=8,
            color=VideoEncoding.Color(matrix=1),
        )
    )
    for rank in range(3):
        video_camera.store_packet(
            f"packet{rank}".encode(),
            is_keyframe=rank == 0,
            display_rank=rank,
            frame_timestamps_us=np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
    return writer.finalize()


class TestCameraTools(unittest.TestCase):
    """Runs the tools reading camera frames end to end (their errors, including warnings turned into errors by the
    test configuration, fail the tests)"""

    def setUp(self) -> None:
        self._output_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self._output_dir.name)

    def tearDown(self) -> None:
        self._output_dir.cleanup()

    def _invoke(self, cli: click.Group, args: List[str], v4_args: Optional[List[str]] = None) -> None:
        if v4_args is None:
            v4_args = ["--component-group", _TEST_DATA_PATH]
        result = CliRunner().invoke(cli, args + ["v4"] + v4_args, catch_exceptions=True)
        if result.exception is not None:
            raise result.exception
        self.assertEqual(result.exit_code, 0, result.output)

    def _outputs(self, pattern: str) -> List[Path]:
        return sorted(self.output_dir.rglob(pattern))

    def test_export_camera(self) -> None:
        self._invoke(
            ncore_export_camera.cli,
            ["--output-dir", str(self.output_dir), "--camera-id", _CAMERA_ID, "--stop-frame", "1", "--encode-video"],
        )
        # the encoded image as stored, and the video of the decoded images
        self.assertEqual([path.name for path in self._outputs("*.jpeg")], ["000000.jpeg"])
        self.assertEqual(len(self._outputs("*.mp4")), 1)

    def test_export_camera_rectified(self) -> None:
        self._invoke(
            ncore_export_camera.cli,
            ["--output-dir", str(self.output_dir), "--camera-id", _CAMERA_ID, "--stop-frame", "1", "--rectify"],
        )
        self.assertEqual(len(self._outputs("*.png")), 1)

    def test_export_video_camera(self) -> None:
        """Video cameras export their decoded images as PNG images (decoded by the default video decoder)"""
        sequence_dir = tempfile.TemporaryDirectory()
        self.addCleanup(sequence_dir.cleanup)
        component_groups = _write_video_camera_sequence(sequence_dir.name)
        decoder = _FakeVideoDecoder()
        set_default_decoders({"video": [decoder]})
        self.addCleanup(set_default_decoders, None)

        self._invoke(
            ncore_export_camera.cli,
            [
                "--output-dir",
                str(self.output_dir),
                "--camera-id",
                "video_camera",
                "--start-frame",
                "1",
                "--encode-video",
            ],
            [*(arg for path in component_groups for arg in ("--component-group", str(path)))]
            + ["--masks-component-group", "none", "--cuboids-component-group", "none"],
        )
        # the decoded images (of the decoder: filled with 10 * their frame index), and their video
        pngs = self._outputs("*.png")
        self.assertEqual([path.name for path in pngs], ["000001.png", "000002.png"])
        for frame_index, path in zip([1, 2], pngs):
            image = cv2.imread(str(path))
            self.assertEqual(image.shape, (_VIDEO_HEIGHT, _VIDEO_WIDTH, 3))
            self.assertTrue((image == 10 * frame_index).all())
        self.assertEqual(len(self._outputs("*.mp4")), 1)
        self.assertGreater(len(decoder.clips), 0)

    def test_project_pc_to_img(self) -> None:
        self._invoke(
            ncore_project_pc_to_img.cli,
            [
                "--source-id",
                _LIDAR_ID,
                "--camera-id",
                _CAMERA_ID,
                "--stop-frame",
                "1",
                "--device",
                "cpu",
                "--output-dir",
                str(self.output_dir),
            ],
        )
        self.assertEqual(len(self._outputs("*.*")), 1)

    def test_export_colored_pc(self) -> None:
        self._invoke(
            ncore_export_colored_pc.cli,
            [
                "--output-dir",
                str(self.output_dir),
                "--source-id",
                _LIDAR_ID,
                "--camera-id",
                _CAMERA_ID,
                "--stop-pc",
                "1",
                "--device",
                "cpu",
            ],
        )
        self.assertEqual(len(self._outputs("*.ply")), 1)


if __name__ == "__main__":
    unittest.main()
