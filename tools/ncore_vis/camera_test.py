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

"""The camera component on image and video cameras (headless: a mock viser client, a fake video decoder)"""

import concurrent.futures
import io
import tempfile

from typing import Dict, List, Union
from unittest import mock

import numpy as np
import PIL.Image as PILImage

from upath import UPath

from ncore.data import DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.data.camera_codecs import EncodedImage, EncodedVideoClip, ImageEncoding, VideoEncoding, VideoPacket
from ncore.data.v4 import (
    CameraSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    SequenceLoaderV4,
    VideoCameraSensorComponent,
)
from ncore.geometry import HalfClosedInterval
from ncore.impl.data.camera_codecs import decoders
from tools.ncore_vis.components.camera import CameraComponent
from tools.ncore_vis.data_loader import DataLoader


class FakeDecoder:
    """Decodes each wanted frame to an image filled with 10 * its frame index + 1"""

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        return [np.full((4, 8, 3), 10 * frame + 1, dtype=np.uint8) for frame in clip.wanted_frame_indices]


def _data_loader(directory: str) -> DataLoader:
    """A sequence with an image camera (of 1 frame) and a video camera (of 3 frames)"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    for camera_id in ("image_camera", "video_camera"):
        poses.store_static_pose(camera_id, "rig", np.eye(4, dtype=np.float32))
        intrinsics.store_camera_intrinsics(
            camera_id,
            IdealPinholeCameraModelParameters(
                resolution=np.array([8, 4], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([4.0, 2.0], dtype=np.float32),
                focal_length=np.array([4.0, 4.0], dtype=np.float32),
            ),
        )
    png = io.BytesIO()
    PILImage.fromarray(np.full((4, 8, 3), 77, dtype=np.uint8)).save(png, format="png")
    writer.register_component_writer(CameraSensorComponent.Writer, "image_camera").store_frame(
        image=EncodedImage(png.getvalue(), ImageEncoding(ImageEncoding.Codec.PNG)),
        frame_timestamps_us=np.array([0, 1], dtype=np.uint64),
        generic_data={},
        generic_meta_data={},
    )
    packets = [
        VideoPacket(b"p%d" % rank, rank == 0, rank, np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64))
        for rank in range(3)
    ]
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera").store_video(
        VideoEncoding(VideoEncoding.Codec.H264, 8, 4), b"\x00\x00\x00\x01config", packets
    )
    reader = SequenceComponentGroupsReader(writer.finalize())
    loader = SequenceLoaderV4(reader, masks_component_group_name=None, cuboids_component_group_name=None)
    return DataLoader(loader)


def _show_cameras(video_decoder: Union[FakeDecoder, Exception]) -> mock.MagicMock:
    """Builds the camera component's GUI and scene on a mock client, with the given built-in video decoder"""
    client = mock.MagicMock()
    # (sliders hold their initial value)
    client.gui.add_slider.side_effect = lambda *args, initial_value, **kwargs: mock.MagicMock(value=initial_value)
    renderer = mock.MagicMock()
    with tempfile.TemporaryDirectory() as directory, concurrent.futures.ThreadPoolExecutor() as executor:
        renderer._executor = executor
        component = CameraComponent(client, _data_loader(directory), renderer)
        with mock.patch.object(decoders, "_builtin_video_decoder", lambda: video_decoder):
            component.create_gui(mock.MagicMock())
            component.populate_scene()
            # (later updates of an undecodable camera don't retry)
            component.populate_scene()
    return client


def _frustum_images(client: mock.MagicMock) -> Dict[str, np.ndarray]:
    return {call.args[0].split("/")[2]: call.kwargs["image"] for call in client.scene.add_camera_frustum.call_args_list}


def test_video_camera_shown() -> None:
    """Video cameras are shown like image cameras, with their images decoded by the video decoder"""
    client = _show_cameras(FakeDecoder())
    folders = [call.args[0] for call in client.gui.add_folder.call_args_list]
    assert "image_camera" in folders and "video_camera" in folders
    images = _frustum_images(client)
    assert sorted(images) == ["image_camera", "video_camera"]
    assert images["image_camera"].shape == (4, 8, 3) and (images["image_camera"] == 77).all()
    assert images["video_camera"].shape == (4, 8, 3) and (images["video_camera"] == 1).all()
    client.add_notification.assert_not_called()


def test_video_camera_without_video_decoder() -> None:
    """Without a video decoder, video cameras are reported once and not shown, image cameras still are"""
    client = _show_cameras(ImportError("no video extra"))
    assert sorted(_frustum_images(client)) == ["image_camera"]
    client.add_notification.assert_called_once()
    title, body = client.add_notification.call_args.args
    assert "video_camera" in title and "no video extra" in body
