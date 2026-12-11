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

"""The camera conversion of the PAI converter, on a video of the video test fixtures"""

import logging
import os
import tempfile

from pathlib import Path
from typing import List, Literal, Tuple, cast
from unittest import mock

import numpy as np
import pandas as pd
import pytest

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
from tools.data_converter.pai import converter
from tools.data_converter.pai.converter import PaiLocalConverterConfig, PaiStreamConverterConfig, _PaiConversionMixin
from tools.data_converter.pai.data_provider import ClipDataProvider


NO_GPU = os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE")

CAMERA_ID = "camera_front_wide_120fov"
SHUTTER_DELAY_US = 100
#: End-of-frame timestamps of the fixture's 24 frames (display order); frames 0..18 are within the sequence
END_TIMESTAMPS_US = np.arange(24, dtype=np.int64) * 1_000 + 11_000
SEQUENCE_US = HalfClosedInterval(10_000, 30_000)
IN_RANGE = END_TIMESTAMPS_US[:19]
#: Blur boxes of frames 2 and 5 (by display order)
BLUR_BOXES = pd.DataFrame({"frame_index": [2, 5], "x1": [1, 5], "y1": [2, 6], "x2": [3, 7], "y2": [4, 8]})


class FakeProvider:
    """A clip of one camera: its frame timestamps, blur boxes and video"""

    def load_parquet(self, key: str) -> pd.DataFrame:
        if key == f"{CAMERA_ID}_blurred_boxes":
            return BLUR_BOXES
        assert key == f"{CAMERA_ID}_timestamps"
        return pd.DataFrame({"timestamp": END_TIMESTAMPS_US})

    def has_file(self, key: str) -> bool:
        return key == f"{CAMERA_ID}_blurred_boxes"

    def get_video_path(self, camera_id: str) -> Path:
        runfiles = Runfiles.Create()
        assert runfiles is not None
        return Path(runfiles.Rlocation("test-data-video/hevc_open_gop.mp4") or "")


def _convert(
    directory: str, camera_format: Literal["image", "video"], camera_video_range: Literal["stated", "full"] = "stated"
) -> Tuple[List[type], SequenceComponentGroupsReader]:
    """Converts the camera of the fake clip; returns the writer types registered for it, and the reader of the clip"""
    conversion = _PaiConversionMixin()
    conversion.logger = logging.getLogger(__name__)
    conversion.provider = cast(ClipDataProvider, FakeProvider())
    conversion.camera_format, conversion.camera_video_range = camera_format, camera_video_range
    parameters = OpenCVPinholeCameraModelParameters(
        resolution=np.array([192, 144], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([96.0, 72.0], dtype=np.float32),
        focal_length=np.array([100.0, 100.0], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
    )
    conversion.camera_intrinsics = {
        CAMERA_ID: {
            "model_type": parameters.type(),
            "model_parameters": {**parameters.to_dict(), "shutter_delay_us": SHUTTER_DELAY_US},
        }
    }
    conversion.sensor_extrinsics = {CAMERA_ID: np.eye(4)}
    conversion.component_groups = ComponentGroupAssignments.create([CAMERA_ID], [], [], [], [], "default")
    conversion.sequence_timestamp_interval_us = SEQUENCE_US
    writer = conversion.store_writer = SequenceComponentGroupsWriter(
        UPath(directory), "clip", "clip", SEQUENCE_US, {}, store_type="directory"
    )
    conversion.poses_writer = writer.register_component_writer(PosesComponent.Writer, "default")
    conversion.poses_writer.store_dynamic_pose(
        "rig", "world", np.stack([np.eye(4)] * 2), np.array([10_000, 29_999], dtype=np.uint64)
    )
    conversion.intrinsics_writer = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    conversion.masks_writer = writer.register_component_writer(MasksComponent.Writer, "default")
    register = SequenceComponentGroupsWriter.register_component_writer
    with mock.patch.object(
        SequenceComponentGroupsWriter, "register_component_writer", autospec=True, side_effect=register
    ) as registered:
        conversion.decode_cameras([CAMERA_ID])
    return [call.args[1] for call in registered.call_args_list], SequenceComponentGroupsReader(writer.finalize())


@pytest.mark.parametrize("camera_video_range", ["stated", "full"])
def test_video_cameras(camera_video_range: Literal["stated", "full"]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        registered, reader = _convert(directory, "video", camera_video_range)
        assert registered == [VideoCameraSensorComponent.Writer]
        assert reader.open_component_readers(CameraSensorComponent.Reader) == {}
        camera = reader.open_component_readers(VideoCameraSensorComponent.Reader)[CAMERA_ID]
        np.testing.assert_array_equal(camera.frames_timestamps_us, np.stack([IN_RANGE - SHUTTER_DELAY_US, IN_RANGE], 1))
        assert camera.video_encoding.color == VideoEncoding.Color(
            VideoEncoding.Color.Matrix.BT709,
            VideoEncoding.Color.Range.LIMITED if camera_video_range == "stated" else VideoEncoding.Color.Range.FULL,
        )
        # (blur boxes by display order: the packet of frame 5 is the 8th in decode order)
        blur_boxes = [camera.get_frame_generic_meta_data(int(t))["blur_boxes"] for t in IN_RANGE[:6]]
        empty = {"x1": [], "y1": [], "x2": [], "y2": []}
        box2, box5 = {"x1": [1], "y1": [2], "x2": [3], "y2": [4]}, {"x1": [5], "y1": [6], "x2": [7], "y2": [8]}
        assert blur_boxes == [empty, empty, box2, empty, empty, box5]


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
def test_image_cameras() -> None:
    with tempfile.TemporaryDirectory() as directory:
        registered, reader = _convert(directory, "image")
        assert registered == [CameraSensorComponent.Writer]
        assert reader.open_component_readers(VideoCameraSensorComponent.Reader) == {}
        camera = reader.open_component_readers(CameraSensorComponent.Reader)[CAMERA_ID]
        np.testing.assert_array_equal(camera.frames_timestamps_us[:, 1], IN_RANGE)


def _config(cls: type, camera_format: Literal["image", "video"], **kwargs: object) -> object:
    return cls(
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
        camera_format=camera_format,
        camera_video_range="full",
        **kwargs,
    )


def test_camera_video_range_needs_video_cameras() -> None:
    with pytest.raises(ValueError, match="--camera-video-range applies to video cameras only"):
        _config(PaiLocalConverterConfig, "image", root_dir="in")
    with pytest.raises(ValueError, match="--camera-video-range applies to video cameras only"):
        _config(PaiStreamConverterConfig, "image", make_provider=lambda clip_id: cast(ClipDataProvider, None))
    assert _config(PaiLocalConverterConfig, "video", root_dir="in")


def test_image_cameras_need_an_image_per_timestamp() -> None:
    images = (np.zeros((144, 192, 3), dtype=np.uint8) for _ in range(2))
    with tempfile.TemporaryDirectory() as directory:
        with mock.patch.object(converter, "decode_rgb_images", return_value=images):
            with pytest.raises(ValueError, match="hevc_open_gop.mp4 has 2 frames, but 24 timestamps"):
                _convert(directory, "image")
