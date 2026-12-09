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
from typing import List

import click

from click.testing import CliRunner
from python.runfiles import Runfiles

from tools import ncore_export_camera, ncore_export_colored_pc, ncore_project_pc_to_img


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None

_TEST_DATA_PATH = str(
    _RUNFILES.Rlocation("test-data-v4/c9b05cf4-afb9-11ec-b3c2-00044bf65fcb@1648597318700123-1648599151600035.json")
)

_CAMERA_ID = "camera_front_wide_120fov"
_LIDAR_ID = "lidar_gt_top_p128_v4p5"


class TestCameraTools(unittest.TestCase):
    """Runs the tools reading camera frames end to end (their errors, including warnings turned into errors by the
    test configuration, fail the tests)"""

    def setUp(self) -> None:
        self._output_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self._output_dir.name)

    def tearDown(self) -> None:
        self._output_dir.cleanup()

    def _invoke(self, cli: click.Group, args: List[str]) -> None:
        result = CliRunner().invoke(cli, args + ["v4", "--component-group", _TEST_DATA_PATH], catch_exceptions=True)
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
