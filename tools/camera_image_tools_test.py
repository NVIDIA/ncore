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

"""Tools reading camera images for colours (projections, coloured point clouds): RGB images of cameras of any channel
count (here a grayscale camera, whose decoded images hold a single channel)"""

import io
import tempfile

from pathlib import Path
from typing import List

import cv2
import numpy as np
import PIL.Image as PILImage
import pytest

from click.testing import CliRunner
from upath import UPath

from ncore.data import IdealPinholeCameraModelParameters, PointCloud, ShutterType
from ncore.data.camera_codecs import EncodedImage
from ncore.data.v4 import (
    ImageCameraSensorComponent,
    IntrinsicsComponent,
    PointCloudsComponent,
    PosesComponent,
    SequenceComponentGroupsWriter,
)
from ncore.geometry import HalfClosedInterval
from tools import ncore_project_pc_to_img


#: The gray level of the camera's images
GRAY = 77


def _write_sequence(directory: str) -> List[UPath]:
    """A grayscale camera looking along +z, and a point cloud with a point in front of it"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
    poses.store_static_pose("camera", "rig", np.eye(4, dtype=np.float32))
    writer.register_component_writer(IntrinsicsComponent.Writer, "default").store_camera_intrinsics(
        "camera",
        IdealPinholeCameraModelParameters(
            resolution=np.array([64, 48], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array([32.0, 24.0], dtype=np.float32),
            focal_length=np.array([32.0, 32.0], dtype=np.float32),
        ),
    )
    png = io.BytesIO()
    PILImage.fromarray(np.full((48, 64), GRAY, dtype=np.uint8), mode="L").save(png, format="png")
    writer.register_component_writer(ImageCameraSensorComponent.Writer, "camera").store_image(
        image=EncodedImage(png.getvalue(), "png"),
        frame_timestamps_us=np.array([1_000, 2_000], dtype=np.uint64),
        generic_data={},
        generic_meta_data={},
    )
    point_clouds = writer.register_component_writer(
        PointCloudsComponent.Writer, "points", coordinate_unit=PointCloud.CoordinateUnit.METERS
    )
    point_clouds.store_pc(np.array([[0.0, 0.0, 5.0]], dtype=np.float32), "world", 1_500)
    return writer.finalize()


@pytest.mark.parametrize("pose", ["start", "rolling-shutter"])
def test_projection_on_grayscale_cameras(pose: str) -> None:
    """Points are drawn onto the RGB image of grayscale cameras (the background stays the camera's gray)"""
    with tempfile.TemporaryDirectory() as directory:
        groups = _write_sequence(directory + "/seq")
        output = Path(directory) / "out"
        args = ["--source-id", "points", "--camera-id", "camera", "--output-dir", str(output), "--device", "cpu"]
        args += ["--pose", pose, "--point-size", "3", "v4"]
        args += [arg for group in groups for arg in ("--component-group", str(group))]
        args += ["--masks-component-group", "none", "--cuboids-component-group", "none"]
        result = CliRunner().invoke(ncore_project_pc_to_img.cli, args)
        assert result.exit_code == 0, (result.output, result.exception)
        (image_path,) = output.glob("*.png")
        image = cv2.imread(str(image_path))
    assert image.shape == (48, 64, 3)
    assert (image[0, 0] == GRAY).all()
    # The point projects onto the principal point, drawn in a colour of the colormap (not a gray: the image is RGB)
    blue, green, red = (int(channel) for channel in image[24, 32])
    assert len({blue, green, red}) > 1, image[24, 32]
