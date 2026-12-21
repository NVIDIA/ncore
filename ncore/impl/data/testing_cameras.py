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

"""Camera sensor test doubles of NCore's own tests (test-only, not part of the package).

Mocks of camera sensors need their kind and both storages set: an unconfigured mock's ``kind`` is a mock (so
``camera.kind is CameraKind.IMAGE`` is False) and its ``image_storage`` / ``video_storage`` are truthy mocks, so code
under test silently takes the wrong branch. :func:`mock_camera_sensor` returns spec'd mocks configured for one kind.
"""

from unittest import mock

from ncore.impl.data.compat import (
    AsyncImageCameraSensorProtocol,
    AsyncImageCameraStorageProtocol,
    AsyncVideoCameraSensorProtocol,
    AsyncVideoCameraStorageProtocol,
    CameraKind,
)


def mock_camera_sensor(kind: CameraKind, *, sensor_id: str = "camera") -> mock.NonCallableMagicMock:
    """Returns a mock camera sensor of a kind, spec'd by the asynchronous camera protocol of the kind (so it also
    stands in for the synchronous protocols): its ``kind`` and ``sensor_id`` are set, its storage of the kind is a
    mock spec'd by the storage protocol, and its other storage is None. Configure the return values of the reads the
    code under test uses (``camera.get_images.return_value = ...``)."""
    kind = CameraKind(kind)
    if kind is CameraKind.IMAGE:
        camera = mock.create_autospec(AsyncImageCameraSensorProtocol, instance=True)
        camera.image_storage = mock.create_autospec(AsyncImageCameraStorageProtocol, instance=True)
        camera.video_storage = None
    else:
        camera = mock.create_autospec(AsyncVideoCameraSensorProtocol, instance=True)
        camera.image_storage = None
        camera.video_storage = mock.create_autospec(AsyncVideoCameraStorageProtocol, instance=True)
    camera.kind = kind
    camera.sensor_id = sensor_id
    return camera
