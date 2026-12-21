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
# limitations under the

import inspect

import ncore.data as public

from ncore.impl.common import optional_deps
from ncore.impl.data import compat, deprecation, json_types, types, util
from ncore.impl.data.testing_cameras import mock_camera_sensor


def test_import_package():
    """Make sure package can be imported"""

    import ncore.data  # noqa: F401


def test_json_types():
    """The package exposes the JSON value types of the implementation (the same objects)"""
    for name in ("Json", "JsonDocument", "JsonLike", "JsonDocumentLike"):
        assert name in public.__all__, name
        assert getattr(public, name) is getattr(json_types, name), name


def test_public_names():
    """The package exposes the data types and protocols of the implementation (the same objects)"""
    expected = {
        "LabelSource": types.LabelSource,
        "FrameTimepoint": types.FrameTimepoint,
        "ShutterType": types.ShutterType,
        "CuboidTrackObservation": types.CuboidTrackObservation,
        "BBox3": types.BBox3,
        "ReferencePolynomial": types.ReferencePolynomial,
        "BivariateWindshieldModelParameters": types.BivariateWindshieldModelParameters,
        "FThetaCameraModelParameters": types.FThetaCameraModelParameters,
        "OpenCVPinholeCameraModelParameters": types.OpenCVPinholeCameraModelParameters,
        "OpenCVFisheyeCameraModelParameters": types.OpenCVFisheyeCameraModelParameters,
        "IdealPinholeCameraModelParameters": types.IdealPinholeCameraModelParameters,
        "RowOffsetStructuredSpinningLidarModelParameters": types.RowOffsetStructuredSpinningLidarModelParameters,
        "LidarModelParameters": types.LidarModelParameters,
        "ParaxialPinholeGeometry": types.ParaxialPinholeGeometry,
        "SpinningLidarModelParameters": types.SpinningLidarModelParameters,
        "StructuredSpinningLidarModelParameters": types.StructuredSpinningLidarModelParameters,
        "CameraModelParameters": types.CameraModelParameters,
        "ConcreteCameraModelParametersUnion": types.ConcreteCameraModelParametersUnion,
        "ConcreteExternalDistortionParametersUnion": types.ConcreteExternalDistortionParametersUnion,
        "ExternalDistortionParameters": types.ExternalDistortionParameters,
        "register_external_distortion_parameters": types.register_external_distortion_parameters,
        "register_lidar_model_parameters": types.register_lidar_model_parameters,
        "register_camera_model_parameters": types.register_camera_model_parameters,
        "ConcreteLidarModelParametersUnion": types.ConcreteLidarModelParametersUnion,
        "PointCloud": types.PointCloud,
        "LabelCategory": types.LabelCategory,
        "LabelUnit": types.LabelUnit,
        "LabelEncoding": types.LabelEncoding,
        "LabelType": types.LabelType,
        "QuantizationParams": types.QuantizationParams,
        "LabelSchema": types.LabelSchema,
        "CameraLabelDescriptor": types.CameraLabelDescriptor,
        "FOV": util.FOV,
        "DLPackArray": types.DLPackArray,
        "NCoreDeprecationWarning": deprecation.NCoreDeprecationWarning,
        "OptionalDependencyError": optional_deps.OptionalDependencyError,
        "Json": json_types.Json,
        "JsonDocument": json_types.JsonDocument,
        "JsonLike": json_types.JsonLike,
        "JsonDocumentLike": json_types.JsonDocumentLike,
        "SequenceLoaderProtocol": compat.SequenceLoaderProtocol,
        "SensorProtocol": compat.SensorProtocol,
        "CameraKind": compat.CameraKind,
        "BaseCameraSensorProtocol": compat.BaseCameraSensorProtocol,
        "ImageCameraSensorProtocol": compat.ImageCameraSensorProtocol,
        "VideoCameraSensorProtocol": compat.VideoCameraSensorProtocol,
        "CameraSensorProtocol": compat.CameraSensorProtocol,
        "ImageCameraStorageProtocol": compat.ImageCameraStorageProtocol,
        "VideoCameraStorageProtocol": compat.VideoCameraStorageProtocol,
        "LidarSensorProtocol": compat.LidarSensorProtocol,
        "RadarSensorProtocol": compat.RadarSensorProtocol,
        "RayBundleSensorProtocol": compat.RayBundleSensorProtocol,
        "PointCloudsSourceProtocol": compat.PointCloudsSourceProtocol,
        "RayBundleSensorPointCloudsSourceAdapter": compat.RayBundleSensorPointCloudsSourceAdapter,
        "CameraLabelsProtocol": compat.CameraLabelsProtocol,
        "AsyncSequenceLoaderProtocol": compat.AsyncSequenceLoaderProtocol,
        "AsyncSensorProtocol": compat.AsyncSensorProtocol,
        "AsyncBaseCameraSensorProtocol": compat.AsyncBaseCameraSensorProtocol,
        "AsyncImageCameraSensorProtocol": compat.AsyncImageCameraSensorProtocol,
        "AsyncVideoCameraSensorProtocol": compat.AsyncVideoCameraSensorProtocol,
        "AsyncCameraSensorProtocol": compat.AsyncCameraSensorProtocol,
        "AsyncImageCameraStorageProtocol": compat.AsyncImageCameraStorageProtocol,
        "AsyncVideoCameraStorageProtocol": compat.AsyncVideoCameraStorageProtocol,
        "AsyncRayBundleSensorProtocol": compat.AsyncRayBundleSensorProtocol,
        "AsyncLidarSensorProtocol": compat.AsyncLidarSensorProtocol,
        "AsyncRadarSensorProtocol": compat.AsyncRadarSensorProtocol,
        "AsyncPointCloudsSourceProtocol": compat.AsyncPointCloudsSourceProtocol,
        "AsyncRayBundleSensorPointCloudsSourceAdapter": compat.AsyncRayBundleSensorPointCloudsSourceAdapter,
        "AsyncCameraLabelsProtocol": compat.AsyncCameraLabelsProtocol,
    }
    assert len(public.__all__) == len(set(public.__all__))
    assert sorted(public.__all__) == sorted(expected)
    for name, value in expected.items():
        assert getattr(public, name) is value, name


def test_point_clouds_source_adapter_keyword_only_parameters():
    """The optional parameters of the ray bundle sensor point-cloud source adapters are keyword-only"""
    for adapter in (
        public.RayBundleSensorPointCloudsSourceAdapter,
        public.AsyncRayBundleSensorPointCloudsSourceAdapter,
    ):
        parameters = inspect.signature(adapter.__init__).parameters.values()
        assert [p.name for p in parameters if p.kind is p.KEYWORD_ONLY] == ["return_index", "promote_generic_data"]


def test_removed_camera_names():
    """The camera API names of NCore 20.x replaced in 21.0 are gone (no aliases)"""
    for name in (
        "AnyCameraSensorProtocol",
        "AsyncAnyCameraSensorProtocol",
        "CameraSensor",
        "AsyncCameraSensor",
        "ImageStorageProtocol",
        "VideoStorageProtocol",
        "EncodedImageData",
        "EncodedImageHandle",
    ):
        assert not hasattr(public, name), name
        assert not hasattr(compat, name), name


def test_camera_sensor_protocol_is_the_union_of_the_kinds():
    """CameraSensorProtocol is the union of the kinds' protocols (a type alias: isinstance uses the base protocol)"""
    import typing

    assert typing.get_args(public.CameraSensorProtocol) == (
        public.ImageCameraSensorProtocol,
        public.VideoCameraSensorProtocol,
    )
    assert typing.get_args(public.AsyncCameraSensorProtocol) == (
        public.AsyncImageCameraSensorProtocol,
        public.AsyncVideoCameraSensorProtocol,
    )
    for kind_protocol in (public.ImageCameraSensorProtocol, public.VideoCameraSensorProtocol):
        assert public.BaseCameraSensorProtocol in kind_protocol.__mro__


def test_mock_camera_sensor():
    """The camera mocks have their kind set, a spec'd storage of their kind and no storage of the other kind"""
    image_camera = mock_camera_sensor(public.CameraKind.IMAGE)
    assert image_camera.kind is public.CameraKind.IMAGE
    assert image_camera.video_storage is None
    assert isinstance(image_camera.image_storage, public.AsyncImageCameraStorageProtocol)
    image_camera.image_storage.get_encoded_image.return_value = "encoded"
    assert image_camera.image_storage.get_encoded_image(0) == "encoded"
    assert image_camera.sensor_id == "camera"

    video_camera = mock_camera_sensor(public.CameraKind.VIDEO, sensor_id="video")
    assert video_camera.kind is public.CameraKind.VIDEO
    assert video_camera.image_storage is None
    assert isinstance(video_camera.video_storage, public.AsyncVideoCameraStorageProtocol)
    assert video_camera.sensor_id == "video"

    # spec'd: members of the other kind's storage don't exist
    for storage, missing in (
        (image_camera.image_storage, "get_encoded_video_clips"),
        (video_camera.video_storage, "get_encoded_image"),
    ):
        try:
            getattr(storage, missing)
        except AttributeError:
            pass
        else:
            raise AssertionError(f"{missing} exists")


def test_mock_camera_sensor_takes_the_branch_of_its_kind():
    """Code branching on the kind / storages takes the branch of the mock's kind"""

    def branch(camera: public.CameraSensorProtocol) -> str:
        if camera.kind is public.CameraKind.IMAGE:
            return "image"
        return "video"

    def storage_branch(camera: public.BaseCameraSensorProtocol) -> str:
        if camera.image_storage is not None:
            return "image"
        if camera.video_storage is not None:
            return "video"
        return "none"

    for kind in public.CameraKind:
        camera = mock_camera_sensor(kind)
        assert branch(camera) == kind.value
        assert storage_branch(camera) == kind.value
