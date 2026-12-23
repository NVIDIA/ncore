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

"""ncore_export_camera on image and video cameras (with a fake video decoder, no GPU required)"""

import dataclasses

from pathlib import Path
from typing import Any, List, Optional, Union

import cv2
import numpy as np
import pytest

from upath import UPath

from ncore.data import CameraKind
from ncore.data.camera_codecs import CameraDecoders
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder, write_image_and_video_camera_sequence
from tools import ncore_export_camera


class _LoaderDecodingWith(SequenceLoaderV4):
    """A loader whose camera sensors decode with the given decoders (set on the sensors, as their users can)"""

    def __init__(self, groups: List[UPath], decoders: CameraDecoders) -> None:
        reader = SequenceComponentGroupsReader(groups)
        super().__init__(reader, masks_component_group_name=None, cuboids_component_group_name=None)
        self._sensor_decoders = decoders

    def get_camera_sensor(
        self, sensor_id: str, *, decoders: Optional[CameraDecoders] = None
    ) -> Union[SequenceLoaderV4.ImageCameraSensor, SequenceLoaderV4.VideoCameraSensor]:
        sensor = super().get_camera_sensor(sensor_id, decoders=decoders)
        sensor.set_decoders(decoders or self._sensor_decoders)
        return sensor


#: The RGB images of the image camera's 3 frames (filled with 10 * frame index + 5)
IMAGES = [np.full((4, 8, 3), 10 * frame + 5, dtype=np.uint8) for frame in range(3)]


def _params(output: Path, camera_id: str, **options: Any) -> ncore_export_camera.CLIBaseParams:
    defaults = ncore_export_camera.CLIBaseParams(
        camera_id=camera_id,
        output_dir=str(output),
        start_frame=1,
        stop_frame=None,
        step_frame=None,
        encode_images=True,
        image_format="jpeg",
        jpeg_quality=93,
        timestamp_image_names=False,
        encode_video=False,
        encode_video_fps=30,
        rectify=False,
        rectify_target_fov_deg=None,
        rectify_fov_factor=1.0,
        rectify_resolution=None,
    )
    return dataclasses.replace(defaults, **options)


@pytest.mark.parametrize(
    "camera_id, options, suffix, stored",
    [
        # video cameras: decoded, re-encoded (JPEG by default)
        ("video_camera", {}, ".jpeg", False),
        ("video_camera", {"image_format": "png"}, ".png", False),
        # image cameras: stored images as they are, unless rectified
        ("image_camera", {"image_format": "jpeg"}, ".png", True),
        ("image_camera", {"rectify": True}, ".jpeg", False),
    ],
)
def test_export_images(camera_id: str, options: dict, suffix: str, stored: bool, tmp_path: Path) -> None:
    """Stored images are written as they are, decoded / rectified images re-encoded as --image-format"""
    groups = write_image_and_video_camera_sequence(str(tmp_path / "seq"), image_frames=IMAGES)
    loader = _LoaderDecodingWith(groups, {"video": FakeVideoDecoder()})
    image_camera = loader.get_camera_sensor("image_camera")
    assert image_camera.kind is CameraKind.IMAGE
    stored_images = [image_camera.image_storage.get_encoded_image(frame).data for frame in range(3)]
    ncore_export_camera.run(_params(tmp_path / "out", camera_id, **options), loader)
    images = sorted(path for path in (tmp_path / "out").iterdir() if path.suffix != ".json")
    assert [path.name for path in images] == [f"00000{frame}{suffix}" for frame in (1, 2)]
    offset = 5 if camera_id == "image_camera" else 0
    for frame, path in zip([1, 2], images):
        if stored:
            assert path.read_bytes() == stored_images[frame]
        image = cv2.imread(str(path))
        assert image.shape == (4, 8, 3)
        # Re-encoded JPEG / rectified images: about the stored values
        tolerance = 0 if stored or suffix == ".png" else 3
        assert np.abs(image.astype(int) - (10 * frame + offset)).max() <= tolerance
