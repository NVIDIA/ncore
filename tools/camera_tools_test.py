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

"""The camera tools on video cameras (with a fake video decoder, no GPU required)"""

import tempfile

from pathlib import Path
from typing import List
from unittest import mock

import cv2
import numpy as np

from click.testing import CliRunner
from upath import UPath

from ncore.data import DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.data.camera_codecs import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.data.v4 import IntrinsicsComponent, PosesComponent, SequenceComponentGroupsWriter, VideoCameraSensorComponent
from ncore.geometry import HalfClosedInterval
from ncore.impl.data.camera_codecs import decoders
from tools import ncore_export_camera


class FakeDecoder:
    """Decodes each wanted frame to an image filled with 10 * its frame index"""

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        return [np.full((4, 8, 3), 10 * frame, dtype=np.uint8) for frame in clip.wanted_frame_indices]


def _write_sequence(directory: str) -> List[UPath]:
    """A sequence with a video camera of 3 frames"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
    poses.store_static_pose("video_camera", "rig", np.eye(4, dtype=np.float32))
    writer.register_component_writer(IntrinsicsComponent.Writer, "default").store_camera_intrinsics(
        "video_camera",
        IdealPinholeCameraModelParameters(
            resolution=np.array([8, 4], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array([4.0, 2.0], dtype=np.float32),
            focal_length=np.array([4.0, 4.0], dtype=np.float32),
        ),
    )
    packets = [
        VideoPacket(b"p%d" % rank, rank == 0, rank, np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64))
        for rank in range(3)
    ]
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera").store_video(
        VideoEncoding(VideoEncoding.Codec.H264, 8, 4), b"\x00\x00\x00\x01config", packets
    )
    return writer.finalize()


def test_export_video_camera() -> None:
    """Video cameras export their decoded images (of the built-in video decoder) as PNG images"""
    with tempfile.TemporaryDirectory() as directory:
        groups = _write_sequence(directory + "/seq")
        output = Path(directory) / "out"
        args = ["--output-dir", str(output), "--camera-id", "video_camera", "--start-frame", "1", "v4"]
        args += [arg for group in groups for arg in ("--component-group", str(group))]
        args += ["--masks-component-group", "none", "--cuboids-component-group", "none"]
        with mock.patch.object(decoders, "_builtin_video_decoder", FakeDecoder):
            result = CliRunner().invoke(ncore_export_camera.cli, args)
        assert result.exit_code == 0, (result.output, result.exception)
        images = sorted(output.glob("*.png"))
        assert [path.name for path in images] == ["000001.png", "000002.png"]
        for frame, path in zip([1, 2], images):
            image = cv2.imread(str(path))
            assert image.shape == (4, 8, 3) and (image == 10 * frame).all()
