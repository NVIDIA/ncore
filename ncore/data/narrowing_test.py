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

"""The documented narrowing patterns of camera sensors (see docs/apis/upgrading_21.rst): type-checked by the build's
type checker (casts or ignores would be needed if they didn't narrow), and run on mock cameras of both kinds."""

import asyncio

from typing import List, Optional

from typing_extensions import assert_never

from ncore.data import (
    AsyncCameraSensorProtocol,
    BaseCameraSensorProtocol,
    CameraKind,
    CameraSensorProtocol,
    ImageCameraStorageProtocol,
    VideoCameraStorageProtocol,
)
from ncore.data.camera_codecs import EncodedImage, EncodedVideoClip
from ncore.impl.data.testing_cameras import mock_camera_sensor


def kind_branch(camera: CameraSensorProtocol) -> str:
    """``kind is`` narrows the union: the storage of the kind is not None"""
    if camera.kind is CameraKind.IMAGE:
        camera.image_storage.get_encoded_image(0)
        return "image"
    camera.video_storage.get_encoded_video_clips([0])
    return "video"


def kind_equality_branch(camera: CameraSensorProtocol) -> str:
    """``kind ==`` narrows as well"""
    if camera.kind == CameraKind.VIDEO:
        camera.video_storage.get_encoded_video_clips([0])
        return "video"
    camera.image_storage.get_encoded_image(0)
    return "image"


def exhaustive(camera: CameraSensorProtocol) -> str:
    """Exhaustive branches over the kinds"""
    if camera.kind is CameraKind.IMAGE:
        return camera.image_storage.encoding.codec.value
    elif camera.kind is CameraKind.VIDEO:
        return camera.video_storage.encoding.codec.value
    else:
        assert_never(camera)


def base_kind_branch(camera: BaseCameraSensorProtocol) -> str:
    """A kind check on a value typed as the base protocol doesn't narrow it (its storages stay Optional): narrow the
    storage instead (``camera.image_storage.get_encoded_image(0)`` here would be a type error)"""
    if camera.kind is CameraKind.IMAGE and (image_storage := camera.image_storage) is not None:
        image_storage.get_encoded_image(0)
        return "image"
    return "video"


def storage_branch(camera: BaseCameraSensorProtocol) -> str:
    """Narrowing the storage (walrus) works on the union and on the base protocol"""
    if (image_storage := camera.image_storage) is not None:
        image_storage.get_encoded_image(0)
        return "image"
    if (video_storage := camera.video_storage) is not None:
        video_storage.get_encoded_video_clips([0])
        return "video"
    return "none"


def encoded_images(storage: ImageCameraStorageProtocol, frames: List[int]) -> List[EncodedImage]:
    return [storage.get_encoded_image(frame) for frame in frames]


def clips(storage: VideoCameraStorageProtocol, frames: List[int]) -> List[EncodedVideoClip]:
    return storage.get_encoded_video_clips(frames)


def pass_storage_on(camera: CameraSensorProtocol) -> int:
    """The narrowed storages pass on as their protocols"""
    if camera.kind is CameraKind.IMAGE:
        return len(encoded_images(camera.image_storage, [0]))
    return len(clips(camera.video_storage, [0]))


async def async_kind_branch(camera: AsyncCameraSensorProtocol) -> Optional[EncodedImage]:
    """The asynchronous union narrows the same way"""
    if camera.kind is CameraKind.IMAGE:
        return await camera.image_storage.get_encoded_image_async(0)
    await camera.video_storage.get_encoded_video_clips_async([0])
    return None


def test_patterns_on_mocks() -> None:
    for kind in CameraKind:
        camera = mock_camera_sensor(kind)
        if camera.video_storage is not None:
            camera.video_storage.get_encoded_video_clips.return_value = ["clip"]
        assert kind_branch(camera) == kind.value
        assert kind_equality_branch(camera) == kind.value
        assert base_kind_branch(camera) == kind.value
        assert storage_branch(camera) == kind.value
        assert pass_storage_on(camera) == 1
        result = asyncio.run(async_kind_branch(camera))
        assert (result is None) == (kind is CameraKind.VIDEO)
