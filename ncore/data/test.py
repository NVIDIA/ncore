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
import pathlib
import subprocess
import sys

import ncore.data as public

from ncore.impl.data import compat, deprecation, json_types, types, util
from ncore.impl.data.v4 import compat as v4_compat
from ncore.impl.data.v4 import components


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
        "Device": types.Device,
        "DLPackArray": types.DLPackArray,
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
        "EncodedImageData": types.EncodedImageData,  # ty: ignore[deprecated]
        "EncodedImageHandle": compat.CameraSensorProtocol.EncodedImageDataHandleProtocol,  # ty: ignore[deprecated]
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
        "NCoreDeprecationWarning": deprecation.NCoreDeprecationWarning,
        "Json": json_types.Json,
        "JsonDocument": json_types.JsonDocument,
        "JsonLike": json_types.JsonLike,
        "JsonDocumentLike": json_types.JsonDocumentLike,
        "SequenceLoaderProtocol": compat.SequenceLoaderProtocol,
        "SensorProtocol": compat.SensorProtocol,
        "AnyCameraSensorProtocol": compat.AnyCameraSensorProtocol,
        "CameraSensorProtocol": compat.CameraSensorProtocol,
        "VideoCameraSensorProtocol": compat.VideoCameraSensorProtocol,
        "LidarSensorProtocol": compat.LidarSensorProtocol,
        "RadarSensorProtocol": compat.RadarSensorProtocol,
        "RayBundleSensorProtocol": compat.RayBundleSensorProtocol,
        "PointCloudsSourceProtocol": compat.PointCloudsSourceProtocol,
        "RayBundleSensorPointCloudsSourceAdapter": compat.RayBundleSensorPointCloudsSourceAdapter,
        "CameraLabelsProtocol": compat.CameraLabelsProtocol,
        "AsyncSequenceLoaderProtocol": compat.AsyncSequenceLoaderProtocol,
        "AsyncSensorProtocol": compat.AsyncSensorProtocol,
        "AsyncAnyCameraSensorProtocol": compat.AsyncAnyCameraSensorProtocol,
        "AsyncCameraSensorProtocol": compat.AsyncCameraSensorProtocol,
        "AsyncVideoCameraSensorProtocol": compat.AsyncVideoCameraSensorProtocol,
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


#: A test of user code using a deprecated NCore API
_DEPRECATED_USE_TEST = """
import ncore.data


def test_uses_deprecated_api():
    ncore.data.EncodedImageData(b"", "png")
"""


def _run_pytest(directory: pathlib.Path, *options: str) -> subprocess.CompletedProcess:
    """Runs pytest on the test of a deprecated API use in a new interpreter, in the environment of this test (as
    installed: NCore importable, no import paths added)"""
    (directory / "test_deprecated_use.py").write_text(_DEPRECATED_USE_TEST)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *options, "test_deprecated_use.py"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_deprecation_warnings_filter_by_category_in_pytest(tmp_path: pathlib.Path) -> None:
    """Uses of deprecated NCore APIs fail tests with the category filter of NCoreDeprecationWarning on pytest's command
    line or in its configuration, and pass (with a warning) without it"""
    # pytest's command line
    command_line = tmp_path / "command_line"
    command_line.mkdir()
    (command_line / "pytest.ini").write_text("[pytest]\n")  # (no configuration of directories above)
    result = _run_pytest(command_line, "-W", "error::ncore.data.NCoreDeprecationWarning")
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "1 failed" in result.stdout, result.stdout
    assert "NCoreDeprecationWarning: EncodedImageData is deprecated" in result.stdout, result.stdout

    # pytest's configuration
    configuration = tmp_path / "configuration"
    configuration.mkdir()
    (configuration / "pytest.ini").write_text(
        "[pytest]\nfilterwarnings =\n    error::ncore.data.NCoreDeprecationWarning\n"
    )
    result = _run_pytest(configuration)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "1 failed" in result.stdout, result.stdout
    assert "NCoreDeprecationWarning: EncodedImageData is deprecated" in result.stdout, result.stdout

    # no filter: a warning only
    unfiltered = tmp_path / "unfiltered"
    unfiltered.mkdir()
    (unfiltered / "pytest.ini").write_text("[pytest]\n")
    result = _run_pytest(unfiltered)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "1 passed" in result.stdout, result.stdout
    assert "NCoreDeprecationWarning" in result.stdout, result.stdout


#: The deprecated APIs of NCore (their deprecations listed in the upgrading notes), by owner and name
_DEPRECATED_APIS = [
    (types, "EncodedImageData"),
    (compat.CameraSensorProtocol, "get_frame_handle"),
    (compat.CameraSensorProtocol, "get_frame_data"),
    (compat.CameraSensorProtocol, "get_frame_image"),
    (compat.CameraSensorProtocol, "get_frame_image_array"),
    (compat, "EncodedImageHandle"),
    (compat.CameraSensorProtocol, "EncodedImageDataHandleProtocol"),
    (compat.AsyncCameraSensorProtocol, "EncodedImageDataHandleProtocol"),
    (compat._EncodedImageDataHandleBaseProtocol, "get_data"),
    (compat.AsyncCameraSensorProtocol, "get_frame_handle"),
    (compat.AsyncCameraSensorProtocol, "get_frame_data_async"),
    (compat.AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol, "get_data_async"),  # ty: ignore[deprecated]
    (compat.AnyCameraSensorProtocol, "get_mask_images"),
    (compat.AsyncAnyCameraSensorProtocol, "get_mask_images_async"),
    (v4_compat.SequenceLoaderV4.CameraSensor, "get_mask_images"),
    (v4_compat.SequenceLoaderV4.CameraSensor, "get_mask_images_async"),
    (components.CameraSensorComponent.Reader, "image_format"),
    (components.CameraSensorComponent.Reader, "EncodedImageDataHandle"),
    (components.CameraSensorComponent.Reader.EncodedImageDataHandle, "get_data"),  # ty: ignore[deprecated]
    (components.CameraSensorComponent.Reader.EncodedImageDataHandle, "get_data_async"),  # ty: ignore[deprecated]
    (components.CameraSensorComponent.Reader, "get_frame_handle"),
    (components.CameraSensorComponent.Reader, "get_frame_data"),
    (components.CameraSensorComponent.Reader, "get_frame_data_async"),
    (components.CameraSensorComponent.Reader, "get_frame_image"),
    (components.MasksComponent.Reader, "get_camera_mask_image"),
    (components.MasksComponent.Reader, "get_camera_mask_image_async"),
    (components.MasksComponent.Reader, "get_camera_mask_images"),
]


def test_deprecated_apis_are_marked_deprecated() -> None:
    """Every deprecated API carries typing_extensions.deprecated (PEP 702: type checkers and IDEs flag its uses) of
    NCore's deprecation message"""
    for owner, name in _DEPRECATED_APIS:
        member = inspect.getattr_static(owner, name)
        if isinstance(member, property):
            member = member.fget
        message = getattr(member, "__deprecated__", None)
        assert isinstance(message, str), f"{name} of {owner} is not marked deprecated"
        assert "is deprecated and will be removed in the next major version of NCore, use" in message, message


def test_deprecated_overloads_are_marked_deprecated() -> None:
    """The deprecated overload of store_frame (image_binary_data, image_format) is marked deprecated for type checkers
    (overloads are only visible to them), and its implementation warns at runtime"""
    # (checked on the source: overloads aren't introspectable at runtime before Python 3.11, typing.get_overloads)
    source = inspect.getsource(components)
    assert "@overload\n        @deprecated(_STORE_FRAME_DEPRECATION, category=NCoreDeprecationWarning)" in source
    assert "warnings.warn(_STORE_FRAME_DEPRECATION, NCoreDeprecationWarning" in source


def test_import_doesnt_warn() -> None:
    """Importing NCore emits no NCore deprecation warnings (e.g., of NCore's own deprecated classes, which warn when
    subclassed), also with them turned into errors"""
    # (the category filter is set in code, by the category: Python's -W option can't import NCore's category before
    # site-packages; the warnings are recorded, as third-party packages may warn on exit)
    code = (
        "import warnings\n"
        "from ncore.impl.data.deprecation import NCoreDeprecationWarning\n"
        "warnings.simplefilter('error', NCoreDeprecationWarning)\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import ncore.data, ncore.impl.data.v4.compat\n"
        "print([str(w.message) for w in caught if issubclass(w.category, NCoreDeprecationWarning)])\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", result.stdout


def test_deprecated_handle_protocols_check_handles() -> None:
    """The deprecated handle protocols still check handles at runtime (isinstance), as in 20.1"""

    class _Handle:
        def get_data(self) -> None:
            pass

        def get_data_async(self) -> None:
            pass

    assert isinstance(_Handle(), public.EncodedImageHandle)  # ty: ignore[deprecated]
    assert isinstance(
        _Handle(),
        compat.AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol,  # ty: ignore[deprecated]
    )
    assert not isinstance(object(), public.EncodedImageHandle)  # ty: ignore[deprecated]
