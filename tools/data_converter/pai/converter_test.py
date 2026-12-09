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

"""Tests of the camera conversion of the PAI converter (on a video of the video test fixtures)"""

from __future__ import annotations

import logging
import tempfile
import unittest

from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple, cast
from unittest import mock

import numpy as np
import pandas as pd

from python.runfiles import Runfiles
from upath import UPath

from ncore.data import OpenCVPinholeCameraModelParameters, ShutterType
from ncore.data.camera_codecs import VideoEncoding
from ncore.data.v4 import (
    CameraSensorComponent,
    ComponentGroupAssignments,
    IntrinsicsComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)
from ncore.geometry import HalfClosedInterval
from tools.data_converter.pai.converter import (
    PaiLocalConverterConfig,
    PaiStreamConverterConfig,
    _PaiConversionMixin,
)
from tools.data_converter.pai.data_provider import ClipDataProvider


_CAMERA_ID = "camera_front_wide_120fov"
#: The fixture video: 24 frames of 192 x 144
_VIDEO, _FRAMES = "hevc_open_gop.mp4", 24
_SHUTTER_DELAY_US = 100
#: End-of-frame timestamps of the video's frames (display order), and the sequence time range (frames 0..18 within)
_END_TIMESTAMPS_US = np.arange(_FRAMES, dtype=np.int64) * 1_000 + 11_000
_SEQUENCE_US = HalfClosedInterval(10_000, 30_000)


class _FakeProvider:
    """A clip data provider of one camera (its frame timestamps and video), without blur boxes"""

    def __init__(self, video_path: Path) -> None:
        self._video_path = video_path

    def load_parquet(self, key: str) -> pd.DataFrame:
        assert key == f"{_CAMERA_ID}_timestamps", key
        return pd.DataFrame({"timestamp": _END_TIMESTAMPS_US})

    def has_file(self, key: str) -> bool:
        return False

    def get_video_path(self, camera_id: str) -> Path:
        assert camera_id == _CAMERA_ID, camera_id
        return self._video_path


class TestPaiCameraConversion(unittest.TestCase):
    def _converter(
        self,
        directory: str,
        camera_format: Literal["image", "video"],
        camera_video_range: Literal["stated", "full", "limited"] = "stated",
    ) -> _PaiConversionMixin:
        """A converter of one clip, set up as its conversion sets it up before decoding the cameras"""
        runfiles = Runfiles.Create()
        assert runfiles is not None
        video_path = Path(runfiles.Rlocation(f"test-data-video/{_VIDEO}") or "")

        converter = _PaiConversionMixin()
        converter.logger = logging.getLogger(__name__)
        converter.provider = cast(ClipDataProvider, _FakeProvider(video_path))
        converter.camera_format = camera_format
        converter.camera_video_range = camera_video_range
        converter.camera_intrinsics = {
            _CAMERA_ID: {
                "model_type": OpenCVPinholeCameraModelParameters.type(),
                "model_parameters": {
                    **OpenCVPinholeCameraModelParameters(
                        resolution=np.array([192, 144], dtype=np.uint64),
                        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
                        principal_point=np.array([96.0, 72.0], dtype=np.float32),
                        focal_length=np.array([100.0, 100.0], dtype=np.float32),
                        radial_coeffs=np.zeros(6, dtype=np.float32),
                    ).to_dict(),
                    "shutter_delay_us": _SHUTTER_DELAY_US,
                },
            }
        }
        converter.sensor_extrinsics = {_CAMERA_ID: np.eye(4)}
        converter.component_groups = ComponentGroupAssignments.create([_CAMERA_ID], [], [], [], [], "default")
        converter.sequence_timestamp_interval_us = _SEQUENCE_US
        converter.store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(directory),
            store_base_name="clip",
            sequence_id="clip",
            sequence_timestamp_interval_us=_SEQUENCE_US,
            store_type="directory",
            generic_meta_data={},
        )
        converter.poses_writer = converter.store_writer.register_component_writer(PosesComponent.Writer, "default")
        converter.poses_writer.store_dynamic_pose(
            "rig", "world", np.stack([np.eye(4)] * 2).astype(np.float32), np.array([10_000, 29_999], dtype=np.uint64)
        )
        converter.intrinsics_writer = converter.store_writer.register_component_writer(
            IntrinsicsComponent.Writer, "default"
        )
        converter.masks_writer = converter.store_writer.register_component_writer(MasksComponent.Writer, "default")
        return converter

    def test_video_camera_format_passes_the_videos_through(self) -> None:
        """--camera-format video stores the camera's video as a video camera (and no image camera), with the frames
        within the sequence time range"""
        with tempfile.TemporaryDirectory() as directory:
            converter = self._converter(directory, "video")
            with mock.patch.object(
                SequenceComponentGroupsWriter,
                "register_component_writer",
                autospec=True,
                side_effect=SequenceComponentGroupsWriter.register_component_writer,
            ) as register:
                converter.decode_cameras([_CAMERA_ID])

            # (only the video camera's writer: no image camera writer, and no JPEG images)
            self.assertEqual([c.args[1] for c in register.call_args_list], [VideoCameraSensorComponent.Writer])
            reader = SequenceComponentGroupsReader(converter.store_writer.finalize())
            self.assertEqual(reader.open_component_readers(CameraSensorComponent.Reader), {})
            video_camera = reader.open_component_readers(VideoCameraSensorComponent.Reader)[_CAMERA_ID]

        in_range = [
            end
            for end in _END_TIMESTAMPS_US
            if end - _SHUTTER_DELAY_US >= _SEQUENCE_US.start and end < _SEQUENCE_US.stop
        ]
        self.assertEqual(len(in_range), 19)
        self.assertEqual(video_camera.frames_count, len(in_range))
        np.testing.assert_array_equal(video_camera.frames_timestamps_us[:, 1], in_range)
        np.testing.assert_array_equal(video_camera.frames_timestamps_us[:, 0], np.array(in_range) - _SHUTTER_DELAY_US)

    def _video_camera(
        self, camera_video_range: Literal["stated", "full", "limited"]
    ) -> VideoCameraSensorComponent.Reader:
        directory = self.enter_temporary_directory()
        converter = self._converter(directory, "video", camera_video_range)
        converter.decode_cameras([_CAMERA_ID])
        reader = SequenceComponentGroupsReader(converter.store_writer.finalize())
        return reader.open_component_readers(VideoCameraSensorComponent.Reader)[_CAMERA_ID]

    def enter_temporary_directory(self) -> str:
        """A temporary directory, removed when the test ends (readers of its stores read lazily)"""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return directory.name

    def test_camera_video_range(self) -> None:
        """--camera-video-range stores the video cameras with the stated colour range (stated, the default), or with
        the given range instead (keeping the stated matrix), recording where the stored range came from"""
        options: List[Tuple[Literal["stated", "full", "limited"], VideoEncoding.Color.Range, str]] = [
            ("stated", VideoEncoding.Color.Range.LIMITED, "stated"),
            ("full", VideoEncoding.Color.Range.FULL, "override"),
            ("limited", VideoEncoding.Color.Range.LIMITED, "override"),
        ]
        for option, stored, source in options:
            with self.subTest(option=option):
                video_camera = self._video_camera(option)
                self.assertEqual(video_camera.video_encoding.color.range, stored)
                self.assertEqual(video_camera.video_encoding.color.matrix, 1)
                video = cast(Dict[str, Any], video_camera.generic_meta_data["video"])
                self.assertEqual(video["color_range"], {"value": stored.value, "source": source, "stated": "limited"})

    @staticmethod
    def _config(
        camera_format: Literal["image", "video"], camera_video_range: Literal["stated", "full", "limited"]
    ) -> PaiLocalConverterConfig:
        return PaiLocalConverterConfig(
            output_dir="out",
            no_cameras=False,
            camera_ids=None,
            no_lidars=False,
            lidar_ids=None,
            no_radars=False,
            radar_ids=None,
            verbose=False,
            debug=False,
            debug_port=0,
            root_dir="in",
            camera_format=camera_format,
            camera_video_range=camera_video_range,
        )

    def test_camera_video_range_needs_the_video_camera_format(self) -> None:
        """--camera-video-range applies to video cameras only: rejected with the image camera format (unless default)"""
        self.assertEqual(self._config("image", "stated").camera_video_range, "stated")
        ranges: List[Literal["full", "limited"]] = ["full", "limited"]
        for camera_video_range in ranges:
            with self.subTest(camera_video_range=camera_video_range):
                with self.assertRaisesRegex(ValueError, "--camera-video-range .* --camera-format video"):
                    self._config("image", camera_video_range)
                with self.assertRaisesRegex(ValueError, "--camera-video-range .* --camera-format video"):
                    PaiStreamConverterConfig(
                        output_dir="out",
                        no_cameras=False,
                        camera_ids=None,
                        no_lidars=False,
                        lidar_ids=None,
                        no_radars=False,
                        radar_ids=None,
                        verbose=False,
                        debug=False,
                        debug_port=0,
                        make_provider=lambda clip_id: cast(ClipDataProvider, None),
                        camera_video_range=camera_video_range,
                    )
                self.assertEqual(self._config("video", camera_video_range).camera_video_range, camera_video_range)


if __name__ == "__main__":
    unittest.main()
