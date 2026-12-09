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

import copy
import io
import json
import pickle
import typing
import unittest
import warnings

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypeVar, Union, cast
from unittest import mock

import dataclasses_json
import dataclasses_json.api
import dataclasses_json.core
import numpy as np
import numpy.testing as np_testing
import PIL.Image as PILImage

from typing_extensions import Self

from ncore.impl.common.transformations import PoseGraphInterpolator
from ncore.impl.data import util
from ncore.impl.data.deprecation import NCoreDeprecationWarning
from ncore.impl.data.types import (
    _CAMERA_MODEL_PARAMETERS_BY_TYPE,
    _DEVICE_KINDS,
    _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE,
    _LIDAR_MODEL_PARAMETERS_BY_TYPE,
    EXTERNAL_DISTORTION_TYPE_KEY,
    CameraLabelDescriptor,
    CameraModelParameters,
    Device,
    DLPackArray,
    EncodedImageData,  # ty: ignore[deprecated]
    ExternalDistortionParameters,
    FThetaCameraModelParameters,
    IdealPinholeCameraModelParameters,
    LabelCategory,
    LabelEncoding,
    LabelSchema,
    LabelSource,
    LabelType,
    LabelUnit,
    LidarModelParameters,
    OpenCVFisheyeCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    ParaxialPinholeGeometry,
    PointCloud,
    QuantizationParams,
    RowOffsetStructuredSpinningLidarModelParameters,
    ShutterType,
    decode_camera_model_parameters,
    decode_lidar_model_parameters,
    encode_camera_model_parameters,
    encode_lidar_model_parameters,
    register_camera_model_parameters,
    register_external_distortion_parameters,
    register_lidar_model_parameters,
)


#: A caller-side generic helper over camera model parameters. Bound to the abstract base, this is
#: the shape downstream code needs in order to transform parameters while keeping the caller's
#: concrete type; it only type-checks because every `transform` override returns `Self`.
_CameraModelParametersT = TypeVar("_CameraModelParametersT", bound=CameraModelParameters)


def _downscale(
    parameters: _CameraModelParametersT,
    image_domain_scale: Union[float, Tuple[float, float]],
) -> _CameraModelParametersT:
    return parameters.transform(image_domain_scale)


class TestPointCloud(unittest.TestCase):
    """Tests for the PointCloud dataclass."""

    @staticmethod
    def _make_pc(
        xyz: np.ndarray,
        attributes: Optional[dict] = None,
        coordinate_unit: PointCloud.CoordinateUnit = PointCloud.CoordinateUnit.METERS,
        reference_frame_id: str = "sensor",
        reference_frame_timestamp_us: int = 0,
    ) -> PointCloud:
        """Build a PointCloud with sensible defaults."""
        return PointCloud(
            _xyz=xyz,
            reference_frame_id=reference_frame_id,
            reference_frame_timestamp_us=reference_frame_timestamp_us,
            coordinate_unit=coordinate_unit,
            _attributes=attributes or {},
        )

    @staticmethod
    def _make_pose_graph_with_translation(
        source: str, target: str, tx: float, ty: float, tz: float
    ) -> PoseGraphInterpolator:
        """Create a pose graph with a single static translation edge."""
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [tx, ty, tz]
        return PoseGraphInterpolator(
            [
                PoseGraphInterpolator.Edge(
                    source_node=source, target_node=target, T_source_target=T, timestamps_us=None
                ),
            ]
        )

    @staticmethod
    def _make_pose_graph_with_rotation_z_90(
        source: str, target: str, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0
    ) -> PoseGraphInterpolator:
        """Create a pose graph with a single static 90-degree Z rotation + optional translation."""
        T = np.eye(4, dtype=np.float64)
        T[0, 0] = 0.0
        T[0, 1] = -1.0
        T[1, 0] = 1.0
        T[1, 1] = 0.0
        T[:3, 3] = [tx, ty, tz]
        return PoseGraphInterpolator(
            [
                PoseGraphInterpolator.Edge(
                    source_node=source, target_node=target, T_source_target=T, timestamps_us=None
                ),
            ]
        )

    def test_points_count(self):
        """points_count is derived from xyz shape."""
        pc = self._make_pc(np.zeros((5, 3), dtype=np.float32))
        self.assertEqual(pc.points_count, 5)

    def test_xyz_no_transform(self):
        """xyz returns raw data unchanged when no transform is applied."""
        xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        pc = self._make_pc(xyz)
        np_testing.assert_array_equal(pc.xyz, xyz)

    def test_xyz_with_transform(self):
        """xyz applies the accumulated pose graph transform lazily."""
        xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        pg = self._make_pose_graph_with_translation("sensor", "world", 10.0, 20.0, 30.0)
        pc = self._make_pc(xyz).transform("world", 0, pg)
        np_testing.assert_allclose(pc.xyz, [[11.0, 22.0, 33.0]], atol=1e-5)

    def test_xyz_with_f32_coordinates(self):
        """xyz works correctly with float32 input coordinates."""
        xyz = np.array([[1.5, -2.5, 3.5]], dtype=np.float32)
        pg = self._make_pose_graph_with_translation("sensor", "world", 0.5, 0.5, 0.5)
        pc = self._make_pc(xyz).transform("world", 0, pg)
        np_testing.assert_allclose(pc.xyz, [[2.0, -2.0, 4.0]], atol=1e-5)

    def test_attribute_invariant(self):
        """An INVARIANT attribute (e.g. rgb) is unchanged by a rigid transform."""
        rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
        attrs = {
            "rgb": PointCloud.Attribute(loader=lambda: rgb, transform_type=PointCloud.AttributeTransformType.INVARIANT),
        }
        pg = self._make_pose_graph_with_rotation_z_90("sensor", "world", 1.0, 2.0, 3.0)
        pc = self._make_pc(np.zeros((3, 3), dtype=np.float32), attrs).transform("world", 0, pg)
        np_testing.assert_array_equal(pc.get_attribute("rgb"), rgb)

    def test_attribute_direction(self):
        """A DIRECTION attribute (e.g. normal) is rotated but NOT translated."""
        normal = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        attrs = {
            "normal": PointCloud.Attribute(
                loader=lambda: normal, transform_type=PointCloud.AttributeTransformType.DIRECTION
            ),
        }
        # 90-degree Z rotation with large translation -- translation must NOT affect direction
        pg = self._make_pose_graph_with_rotation_z_90("sensor", "world", 99.0, 99.0, 99.0)
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs).transform("world", 0, pg)
        # 90-deg Z rotation: (1,0,0) -> (0,1,0)
        np_testing.assert_allclose(pc.get_attribute("normal"), [[0.0, 1.0, 0.0]], atol=1e-6)

    def test_attribute_point(self):
        """A POINT attribute (e.g. secondary xyz) gets the full rigid transform."""
        secondary = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        attrs = {
            "secondary": PointCloud.Attribute(
                loader=lambda: secondary, transform_type=PointCloud.AttributeTransformType.POINT
            ),
        }
        pg = self._make_pose_graph_with_rotation_z_90("sensor", "world", 10.0, 20.0, 30.0)
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs).transform("world", 0, pg)
        # rotation: (1,0,0) -> (0,1,0), then + (10,20,30) = (10,21,30)
        np_testing.assert_allclose(pc.get_attribute("secondary"), [[10.0, 21.0, 30.0]], atol=1e-5)

    def test_has_attribute(self):
        """has_attribute returns True for existing and False for missing attributes."""
        attrs = {
            "rgb": PointCloud.Attribute(
                loader=lambda: np.zeros((1, 3)), transform_type=PointCloud.AttributeTransformType.INVARIANT
            ),
        }
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs)
        self.assertTrue(pc.has_attribute("rgb"))
        self.assertFalse(pc.has_attribute("normal"))

    def test_attribute_names(self):
        """attribute_names returns the set of all registered attribute names."""
        attrs = {
            "rgb": PointCloud.Attribute(
                loader=lambda: np.zeros((1, 3)), transform_type=PointCloud.AttributeTransformType.INVARIANT
            ),
            "normal": PointCloud.Attribute(
                loader=lambda: np.zeros((1, 3)), transform_type=PointCloud.AttributeTransformType.DIRECTION
            ),
        }
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs)
        self.assertEqual(set(pc.attribute_names), {"rgb", "normal"})

    def test_coordinate_unit_preserved(self):
        """CoordinateUnit is preserved through transform()."""
        pg = self._make_pose_graph_with_translation("sensor", "world", 1.0, 2.0, 3.0)
        pc = self._make_pc(
            np.zeros((1, 3), dtype=np.float32), coordinate_unit=PointCloud.CoordinateUnit.UNITLESS
        ).transform("world", 0, pg)
        self.assertEqual(pc.coordinate_unit, PointCloud.CoordinateUnit.UNITLESS)

    def test_lazy_loading(self):
        """Attribute loader is NOT called until get_attribute()."""
        call_count = 0

        def _loader():
            nonlocal call_count
            call_count += 1
            return np.zeros((1, 3), dtype=np.float32)

        attrs = {
            "lazy": PointCloud.Attribute(loader=_loader, transform_type=PointCloud.AttributeTransformType.INVARIANT),
        }
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs)
        self.assertEqual(call_count, 0, "loader must not be called during construction")

        pc.get_attribute("lazy")
        self.assertEqual(call_count, 1, "loader should be called once by get_attribute()")

    def test_empty_point_cloud(self):
        """A point cloud with 0 points has correct count and shape."""
        pc = self._make_pc(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(pc.points_count, 0)
        self.assertEqual(pc.xyz.shape, (0, 3))

    def test_get_attribute_unknown_raises(self):
        """Accessing a non-existent attribute raises KeyError."""
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32))
        with self.assertRaises(KeyError):
            pc.get_attribute("does_not_exist")

    def test_get_attribute_transform_type(self):
        """get_attribute_transform_type returns the correct enum for each attribute."""
        attrs = {
            "rgb": PointCloud.Attribute(
                loader=lambda: np.zeros((1, 3)), transform_type=PointCloud.AttributeTransformType.INVARIANT
            ),
            "normal": PointCloud.Attribute(
                loader=lambda: np.zeros((1, 3)), transform_type=PointCloud.AttributeTransformType.DIRECTION
            ),
        }
        pc = self._make_pc(np.zeros((1, 3), dtype=np.float32), attrs)
        self.assertEqual(pc.get_attribute_transform_type("rgb"), PointCloud.AttributeTransformType.INVARIANT)
        self.assertEqual(pc.get_attribute_transform_type("normal"), PointCloud.AttributeTransformType.DIRECTION)

    def test_transform_same_frame_is_noop(self):
        """Transforming to the same frame and timestamp returns self unchanged."""
        pc = self._make_pc(
            np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            reference_frame_id="world",
            reference_frame_timestamp_us=100,
        )
        # Pose graph is not consulted because the short-circuit fires first
        pg = self._make_pose_graph_with_translation("world", "dummy", 999.0, 999.0, 999.0)
        pc2 = pc.transform("world", 100, pg)
        self.assertIs(pc2, pc)

    def test_accumulated_transform(self):
        """Chaining two transform() calls accumulates correctly.

        sensor_a -> world translates by (+10, 0, 0).
        sensor_b -> world translates by (0, +20, 0).

        Point (1, 0, 0) in sensor_a:
          -> world: (11, 0, 0)
          -> sensor_b: world point minus sensor_b offset = (11, -20, 0)
        """
        T_a_world = np.eye(4, dtype=np.float64)
        T_a_world[0, 3] = 10.0  # sensor_a -> world: +10 in X

        T_b_world = np.eye(4, dtype=np.float64)
        T_b_world[1, 3] = 20.0  # sensor_b -> world: +20 in Y

        pg = PoseGraphInterpolator(
            [
                PoseGraphInterpolator.Edge("sensor_a", "world", T_a_world, timestamps_us=None),
                PoseGraphInterpolator.Edge("sensor_b", "world", T_b_world, timestamps_us=None),
            ]
        )

        pc = self._make_pc(
            np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            reference_frame_id="sensor_a",
        )

        # First transform: sensor_a -> world
        pc_world = pc.transform("world", 0, pg)
        np_testing.assert_allclose(pc_world.xyz, [[11.0, 0.0, 0.0]], atol=1e-5)
        self.assertEqual(pc_world.reference_frame_id, "world")

        # Second transform: world -> sensor_b (accumulated on the same raw data)
        pc_b = pc_world.transform("sensor_b", 0, pg)
        np_testing.assert_allclose(pc_b.xyz, [[11.0, -20.0, 0.0]], atol=1e-5)
        self.assertEqual(pc_b.reference_frame_id, "sensor_b")

    def test_accumulated_transform_with_direction_attribute(self):
        """Accumulated transforms correctly rotate direction attributes but do not translate them."""
        T_a_world = np.eye(4, dtype=np.float64)
        # sensor_a -> world: 90-degree Z rotation + translation
        T_a_world[0, 0] = 0.0
        T_a_world[0, 1] = -1.0
        T_a_world[1, 0] = 1.0
        T_a_world[1, 1] = 0.0
        T_a_world[0, 3] = 100.0

        T_b_world = np.eye(4, dtype=np.float64)
        # sensor_b -> world: 90-degree Z rotation in opposite direction
        T_b_world[0, 0] = 0.0
        T_b_world[0, 1] = 1.0
        T_b_world[1, 0] = -1.0
        T_b_world[1, 1] = 0.0

        pg = PoseGraphInterpolator(
            [
                PoseGraphInterpolator.Edge("sensor_a", "world", T_a_world, timestamps_us=None),
                PoseGraphInterpolator.Edge("sensor_b", "world", T_b_world, timestamps_us=None),
            ]
        )

        normal = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        attrs = {
            "normal": PointCloud.Attribute(
                loader=lambda: normal, transform_type=PointCloud.AttributeTransformType.DIRECTION
            ),
        }
        pc = self._make_pc(
            np.zeros((1, 3), dtype=np.float32),
            attrs,
            reference_frame_id="sensor_a",
        )

        # sensor_a -> world: rotates (1,0,0) by +90° Z -> (0,1,0)
        pc_world = pc.transform("world", 0, pg)
        np_testing.assert_allclose(pc_world.get_attribute("normal"), [[0.0, 1.0, 0.0]], atol=1e-6)

        # world -> sensor_b: sensor_b->world is -90° Z, so world->sensor_b is +90° Z
        # (0,1,0) rotated +90° Z -> (-1,0,0)
        pc_b = pc_world.transform("sensor_b", 0, pg)
        np_testing.assert_allclose(pc_b.get_attribute("normal"), [[-1.0, 0.0, 0.0]], atol=1e-6)


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    PILImage.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class TestDevice(unittest.TestCase):
    def test_device_cpu_constant(self) -> None:
        self.assertEqual(Device.CPU, Device("cpu"))
        self.assertTrue(Device.CPU.is_cpu)
        self.assertEqual(str(Device.CPU), "cpu")
        self.assertFalse(Device("cuda", 1).is_cpu)
        self.assertEqual(str(Device("cuda", 1)), "cuda:1")
        self.assertEqual(Device("cuda"), Device("cuda", 0))

    def test_device_rejects_unknown_kinds(self) -> None:
        with self.assertRaisesRegex(ValueError, "tpu"):
            Device("tpu")  # ty: ignore[invalid-argument-type]

    def test_device_rejects_invalid_indices(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            Device("cuda", -1)
        with self.assertRaisesRegex(ValueError, "CPU"):
            Device("cpu", 1)

    def test_device_kinds_match_the_annotation(self) -> None:
        """The kinds checked at runtime are the kinds of the type annotation"""
        kind = typing.get_type_hints(Device)["kind"]
        self.assertEqual(typing.get_args(kind), _DEVICE_KINDS)


class TestDLPackArray(unittest.TestCase):
    @unittest.skipUnless(hasattr(np, "from_dlpack"), "numpy < 1.22 (python 3.8) doesn't implement DLPack")
    def test_arrays_are_dlpack_arrays(self) -> None:
        self.assertIsInstance(np.zeros((2, 3, 1), dtype=np.uint8), DLPackArray)
        self.assertNotIsInstance(b"bytes", DLPackArray)


class TestEncodedImageData(unittest.TestCase):
    """EncodedImageData is deprecated, and behaves as in ncore 20.1"""

    @staticmethod
    def _sample_png() -> bytes:
        rng = np.random.default_rng(0)
        return _encode_png(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8))

    @staticmethod
    def _image_data(data: bytes, image_format: str) -> EncodedImageData:  # ty: ignore[deprecated]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            return EncodedImageData(data, image_format)  # ty: ignore[deprecated]

    def test_encoded_image_data_is_deprecated(self) -> None:
        png = self._sample_png()
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"EncodedImageData.*ncore.data.camera_codecs.EncodedImage"):
            image_data = EncodedImageData(png, "PNG")  # ty: ignore[deprecated]
        # (the methods don't warn again)
        with warnings.catch_warnings():
            warnings.simplefilter("error", NCoreDeprecationWarning)
            self.assertEqual(image_data.get_encoded_image_data(), png)
            self.assertEqual(image_data.get_encoded_image_format(), "PNG")
            image_data.get_decoded_image()

    def test_pickles_and_copies_without_warnings(self) -> None:
        """Pickling and copying (e.g., to data loader worker processes) don't warn again"""
        image_data = self._image_data(self._sample_png(), "PNG")
        image_data.get_decoded_image()
        with warnings.catch_warnings():
            warnings.simplefilter("error", NCoreDeprecationWarning)
            for copied in (
                pickle.loads(pickle.dumps(image_data)),
                copy.copy(image_data),
                copy.deepcopy(image_data),
            ):
                self.assertIsInstance(copied, EncodedImageData)  # ty: ignore[deprecated]
                self.assertEqual(copied.get_encoded_image_data(), image_data.get_encoded_image_data())
                self.assertEqual(copied.get_encoded_image_format(), "PNG")
                self.assertEqual(copied.get_decoded_image().size, (8, 8))

    def test_warns_once_per_call_site(self) -> None:
        """With Python's default filters, the warning is shown once per call site (of the caller's code)"""
        png = self._sample_png()
        with warnings.catch_warnings(record=True) as caught:
            warnings.resetwarnings()
            warnings.simplefilter("default", NCoreDeprecationWarning)
            for _ in range(3):
                EncodedImageData(png, "PNG")  # (one call site)  # ty: ignore[deprecated]
            EncodedImageData(png, "PNG")  # (another call site)  # ty: ignore[deprecated]
        self.assertEqual([w.category for w in caught], [NCoreDeprecationWarning] * 2)
        self.assertEqual({w.filename for w in caught}, {__file__})

    def test_decode_roundtrip(self) -> None:
        """get_decoded_image() returns a usable image of the expected size."""
        image = self._image_data(self._sample_png(), "PNG").get_decoded_image()
        self.assertEqual(np.asarray(image.convert("RGB")).shape, (8, 8, 3))

    def test_decode_is_memoized(self) -> None:
        """Repeated calls return the same decoded object (per-instance memoization)."""
        image_data = self._image_data(self._sample_png(), "PNG")
        self.assertIs(image_data.get_decoded_image(), image_data.get_decoded_image())

    def test_memoization_survives_interleaved_instances(self) -> None:
        """Memoization is stable across interleaved use of other instances.

        Guards against regressing to a method-level ``lru_cache(maxsize=1)``,
        whose single global slot would be evicted by the intervening
        ``other`` call, so ``first.get_decoded_image()`` would re-decode and
        return a different object on the second call.
        """
        png = self._sample_png()
        first = self._image_data(png, "PNG")
        other = self._image_data(png, "PNG")
        a1 = first.get_decoded_image()
        other.get_decoded_image()  # would evict a method-level maxsize=1 cache
        a2 = first.get_decoded_image()
        self.assertIs(a1, a2)


def _ftheta(**overrides: Any) -> FThetaCameraModelParameters:
    """FTheta parameters with a simple linear polynomial, with keyword overrides for single fields"""
    kwargs: Dict[str, Any] = dict(
        resolution=np.array([640, 480], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        principal_point=np.array([320.0, 240.0], dtype=np.float32),
        reference_poly=FThetaCameraModelParameters.PolynomialType.ANGLE_TO_PIXELDIST,
        pixeldist_to_angle_poly=np.array([0.0, 0.0008, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        angle_to_pixeldist_poly=np.array([0.0, 1250.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        max_angle=float(np.radians(45.0)),
        linear_cde=np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    kwargs.update(overrides)
    return FThetaCameraModelParameters(**kwargs)


class TestCameraModelParametersTransformSelf(unittest.TestCase):
    """`transform` must preserve the concrete parameter type, statically and at runtime"""

    _RESOLUTION = np.array([640, 480], dtype=np.uint64)
    _PRINCIPAL_POINT = np.array([320.0, 240.0], dtype=np.float32)
    _FOCAL_LENGTH = np.array([500.0, 500.0], dtype=np.float32)

    @classmethod
    def _ftheta(cls) -> FThetaCameraModelParameters:
        return _ftheta(
            resolution=cls._RESOLUTION,
            principal_point=cls._PRINCIPAL_POINT,
        )

    @classmethod
    def _all_parameters(cls) -> List[CameraModelParameters]:
        resolution = cls._RESOLUTION
        principal_point = cls._PRINCIPAL_POINT
        focal_length = cls._FOCAL_LENGTH
        return [
            cls._ftheta(),
            IdealPinholeCameraModelParameters(
                resolution=resolution,
                shutter_type=ShutterType.GLOBAL,
                principal_point=principal_point,
                focal_length=focal_length,
            ),
            OpenCVPinholeCameraModelParameters(
                resolution=resolution,
                shutter_type=ShutterType.GLOBAL,
                principal_point=principal_point,
                focal_length=focal_length,
                radial_coeffs=np.zeros(6, dtype=np.float32),
                tangential_coeffs=np.zeros(2, dtype=np.float32),
                thin_prism_coeffs=np.zeros(4, dtype=np.float32),
            ),
            OpenCVFisheyeCameraModelParameters(
                resolution=resolution,
                shutter_type=ShutterType.GLOBAL,
                principal_point=principal_point,
                focal_length=focal_length,
                radial_coeffs=np.zeros(4, dtype=np.float32),
                max_angle=float(np.radians(70.0)),
            ),
        ]

    def test_transform_preserves_concrete_type(self):
        # Statically, `_downscale` is generic over the abstract base and returns the caller's own
        # type; that only holds while every override returns `Self` rather than its own class.
        for parameters in self._all_parameters():
            with self.subTest(model=parameters.type()):
                transformed = _downscale(parameters, 0.5)
                self.assertIs(type(transformed), type(parameters))
                np_testing.assert_array_equal(transformed.resolution, np.array([320, 240], dtype=np.uint64))

    def test_generic_helper_keeps_the_concrete_static_type(self):
        # Assigning to the concrete type is what pins the `Self` behaviour for the type checker;
        # with a non-`Self` override this narrows to the declaring class and fails to check. This
        # needs a statically concrete input, so it takes `_ftheta()` rather than an element of
        # `_all_parameters()`, which is typed as the abstract base.
        ftheta: FThetaCameraModelParameters = _downscale(self._ftheta(), 0.5)
        self.assertIsInstance(ftheta.angle_to_pixeldist_poly, np.ndarray)


class TestFThetaTangentialParameters(unittest.TestCase):
    """Parameter-level behaviour of the FTheta tangential distortion coefficients"""

    def test_default_is_zero_and_not_shared(self):
        a, b = _ftheta(), _ftheta()
        np.testing.assert_array_equal(a.tangential_coeffs, np.zeros(2, np.float32))
        assert a.tangential_coeffs.dtype == np.float32
        assert a.tangential_coeffs is not b.tangential_coeffs
        assert not a.has_tangential_distortion

    def test_zero_is_omitted_nonzero_is_written(self):
        assert "tangential_coeffs" not in _ftheta().to_dict()
        # the stored intrinsics meta-data goes through this encoder, so existing data re-encodes unchanged
        assert "tangential_coeffs" not in encode_camera_model_parameters(_ftheta())["camera_model_parameters"]
        d = _ftheta(tangential_coeffs=np.array([0.5, -1.0], np.float32)).to_dict()
        assert d["tangential_coeffs"] == [0.5, -1.0]

    def test_identity_linear_cde_is_omitted_nonidentity_is_written(self):
        assert "linear_cde" not in _ftheta().to_dict()
        assert "linear_cde" not in encode_camera_model_parameters(_ftheta())["camera_model_parameters"]
        cde = np.array([1.001, 0.002, -0.003], np.float32)
        d = encode_camera_model_parameters(_ftheta(linear_cde=cde))["camera_model_parameters"]
        np.testing.assert_array_equal(np.array(d["linear_cde"], np.float32), cde)
        # any deviation from the exact identity is written
        assert "linear_cde" in _ftheta(linear_cde=np.array([1.0, 0.0, 1e-7], np.float32)).to_dict()

    def test_has_linear_term(self):
        assert not _ftheta().has_linear_term
        # all-zero linear terms are repaired to the identity
        assert not _ftheta(linear_cde=np.zeros(3, np.float32)).has_linear_term
        for cde in ([1.001, 0.0, 0.0], [1.0, 1e-7, 0.0], [1.0, 0.0, -1e-7]):
            assert _ftheta(linear_cde=np.array(cde, np.float32)).has_linear_term, cde

    def test_payload_without_linear_cde_decodes_to_identity(self):
        encoded = encode_camera_model_parameters(_ftheta())
        assert "linear_cde" not in encoded["camera_model_parameters"]
        p = decode_camera_model_parameters(encoded)
        assert isinstance(p, FThetaCameraModelParameters)
        np.testing.assert_array_equal(p.linear_cde, [1.0, 0.0, 0.0])
        assert p.linear_cde.dtype == np.float32
        cde = np.array([1.001, 0.002, -0.003], np.float32)
        q = decode_camera_model_parameters(encode_camera_model_parameters(_ftheta(linear_cde=cde)))
        assert isinstance(q, FThetaCameraModelParameters)
        np.testing.assert_array_equal(q.linear_cde, cde)

    def test_legacy_payload_without_key_decodes_to_zero(self):
        d = _ftheta().to_dict()
        d.pop("tangential_coeffs", None)
        p = FThetaCameraModelParameters.from_dict(d)
        np.testing.assert_array_equal(p.tangential_coeffs, [0.0, 0.0])

    def test_encode_decode_roundtrip_nonzero(self):
        p = _ftheta(tangential_coeffs=np.array([-3.598739, -3.6424482], np.float32))
        q = decode_camera_model_parameters(encode_camera_model_parameters(p))
        assert isinstance(q, FThetaCameraModelParameters)
        np.testing.assert_array_equal(q.tangential_coeffs, p.tangential_coeffs)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, r"tangential_coeffs must have shape \(2,\), got shape \(3,\)"):
            _ftheta(tangential_coeffs=np.zeros(3, np.float32))
        with self.assertRaisesRegex(ValueError, "tangential_coeffs must be of dtype float32, got float64"):
            _ftheta(tangential_coeffs=np.zeros(2, np.float64))
        with self.assertRaisesRegex(ValueError, "max_angle < pi/2"):
            _ftheta(max_angle=np.pi / 2, tangential_coeffs=np.array([0.1, 0.0], np.float32))
        # fisheye with explicit zeros: accepted
        _ftheta(max_angle=2.44, tangential_coeffs=np.zeros(2, np.float32))

    def test_transform_scales_by_v_scale_and_ignores_offset(self):
        t = np.array([-3.6, 1.2], np.float32)
        p = _ftheta(tangential_coeffs=t)
        q = p.transform(image_domain_scale=(0.5, 0.25), image_domain_offset=(13.0, 7.0))
        np.testing.assert_allclose(q.tangential_coeffs, t * 0.25, rtol=1e-6)
        assert q.tangential_coeffs.dtype == np.float32
        np.testing.assert_array_equal(p.tangential_coeffs, t)  # source not mutated
        np.testing.assert_array_equal(_ftheta().transform(0.5).tangential_coeffs, [0.0, 0.0])


class TestOpenCVPinholeOptionalCoefficients(unittest.TestCase):
    """Defaults, serialization and predicates of the OpenCV pinhole tangential / thin-prism coefficients"""

    @staticmethod
    def _opencv_pinhole(**overrides: Any) -> OpenCVPinholeCameraModelParameters:
        kwargs: Dict[str, Any] = dict(
            resolution=np.array((640, 480), dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array((320.0, 240.0), dtype=np.float32),
            focal_length=np.array((500.0, 500.0), dtype=np.float32),
            radial_coeffs=np.zeros(6, dtype=np.float32),
        )
        kwargs.update(overrides)
        return OpenCVPinholeCameraModelParameters(**kwargs)

    def test_defaults_are_zero_and_not_shared(self):
        a, b = self._opencv_pinhole(), self._opencv_pinhole()
        np.testing.assert_array_equal(a.tangential_coeffs, np.zeros(2, np.float32))
        np.testing.assert_array_equal(a.thin_prism_coeffs, np.zeros(4, np.float32))
        assert a.tangential_coeffs.dtype == np.float32 and a.thin_prism_coeffs.dtype == np.float32
        assert a.tangential_coeffs is not b.tangential_coeffs
        assert a.thin_prism_coeffs is not b.thin_prism_coeffs

    def test_zero_coefficients_are_always_serialized(self):
        # older readers have no defaults for these fields, so they must stay in the payload
        d = encode_camera_model_parameters(self._opencv_pinhole())["camera_model_parameters"]
        assert d["tangential_coeffs"] == [0.0, 0.0]
        assert d["thin_prism_coeffs"] == [0.0, 0.0, 0.0, 0.0]

    def test_payload_without_keys_decodes_to_zero(self):
        encoded = encode_camera_model_parameters(self._opencv_pinhole())
        del encoded["camera_model_parameters"]["tangential_coeffs"]
        del encoded["camera_model_parameters"]["thin_prism_coeffs"]
        p = decode_camera_model_parameters(encoded)
        assert isinstance(p, OpenCVPinholeCameraModelParameters)
        np.testing.assert_array_equal(p.tangential_coeffs, np.zeros(2, np.float32))
        np.testing.assert_array_equal(p.thin_prism_coeffs, np.zeros(4, np.float32))

    def test_predicates(self):
        p = self._opencv_pinhole()
        assert not p.has_tangential_distortion and not p.has_thin_prism_distortion and p.is_distortion_free
        p = self._opencv_pinhole(tangential_coeffs=np.array([0.0, 1e-6], np.float32))
        assert p.has_tangential_distortion and not p.has_thin_prism_distortion and not p.is_distortion_free
        p = self._opencv_pinhole(thin_prism_coeffs=np.array([0.0, 0.0, 0.0, -1e-6], np.float32))
        assert not p.has_tangential_distortion and p.has_thin_prism_distortion and not p.is_distortion_free


if __name__ == "__main__":
    unittest.main()


class TestModelParametersRegistry(unittest.TestCase):
    """Round-tripping of legacy, current and out-of-tree camera / lidar parameter identifiers"""

    @staticmethod
    def _opencv_pinhole() -> OpenCVPinholeCameraModelParameters:
        return OpenCVPinholeCameraModelParameters(
            resolution=np.array((640, 480), dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array((320.0, 240.0), dtype=np.float32),
            focal_length=np.array((500.0, 500.0), dtype=np.float32),
            radial_coeffs=np.zeros(6, dtype=np.float32),
            tangential_coeffs=np.zeros(2, dtype=np.float32),
            thin_prism_coeffs=np.zeros(4, dtype=np.float32),
        )

    def test_current_camera_identifiers_round_trip(self):
        """Every in-tree camera model decodes back to its own class"""
        for params in (
            self._opencv_pinhole(),
            IdealPinholeCameraModelParameters(
                resolution=np.array((640, 480), dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array((320.0, 240.0), dtype=np.float32),
                focal_length=np.array((500.0, 500.0), dtype=np.float32),
            ),
        ):
            with self.subTest(model=type(params).__name__):
                decoded = decode_camera_model_parameters(encode_camera_model_parameters(params))
                self.assertIsInstance(decoded, type(params))
                self.assertEqual(decoded.to_json(), params.to_json())

    def test_legacy_pinhole_identifier_still_decodes(self):
        """Data written as 'pinhole' predates the rename to 'opencv-pinhole' and must still load.

        The alias is the one piece of the old if/elif chain that is not recoverable from `type()`,
        so it is the regression most likely to slip through a move to a registry.
        """
        params = self._opencv_pinhole()
        encoded = dict(encode_camera_model_parameters(params))
        self.assertEqual(encoded["camera_model_type"], "opencv-pinhole")
        encoded["camera_model_type"] = "pinhole"

        decoded = decode_camera_model_parameters(encoded)
        self.assertIsInstance(decoded, OpenCVPinholeCameraModelParameters)
        self.assertEqual(decoded.to_json(), params.to_json())

    def test_unknown_camera_identifier_raises_naming_it(self):
        encoded = dict(encode_camera_model_parameters(self._opencv_pinhole()))
        encoded["camera_model_type"] = "no-such-model"
        with self.assertRaises(ValueError) as ctx:
            decode_camera_model_parameters(encoded)
        self.assertIn("no-such-model", str(ctx.exception))

    def test_out_of_tree_camera_parameters_round_trip(self):
        """A model this repository knows nothing about reads back, once its parameters register."""

        @register_camera_model_parameters
        @dataclass
        class _OutOfTreeCameraModelParameters(CameraModelParameters):
            focal: float = 700.0

            @staticmethod
            def type() -> str:
                return "out-of-tree-registry-test"

            def transform(
                self,
                image_domain_scale: Union[float, Tuple[float, float]],
                image_domain_offset: Tuple[float, float] = (0.0, 0.0),
                new_resolution: Optional[Tuple[int, int]] = None,
            ) -> "Self":
                return self

            def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
                return ParaxialPinholeGeometry(
                    np.array((self.focal, self.focal), dtype=np.float32),
                    np.array((50.0, 100.0), dtype=np.float32),
                    self.resolution,
                )

        try:
            params = _OutOfTreeCameraModelParameters(
                resolution=np.array((100, 200), dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
            )
            decoded = decode_camera_model_parameters(encode_camera_model_parameters(params))
            self.assertIsInstance(decoded, _OutOfTreeCameraModelParameters)
            self.assertEqual(cast(Any, decoded).focal, 700.0)
        finally:
            _CAMERA_MODEL_PARAMETERS_BY_TYPE.pop("out-of-tree-registry-test", None)

    def test_out_of_tree_lidar_parameters_round_trip(self):
        """The lidar side of the registry, which had no out-of-tree coverage of its own.

        The one existing out-of-tree lidar test covers `register_lidar_model`, the model factory.
        This covers `register_lidar_model_parameters`, which is what lets the serialized form be
        read back at all.
        """

        @register_lidar_model_parameters
        @dataclass
        class _OutOfTreeLidarModelParameters(LidarModelParameters):
            beam_count: int = 32

            @staticmethod
            def type() -> str:
                return "out-of-tree-lidar-test"

            def get_vertical_fov(self, dtype: Any = np.float32) -> util.FOV:
                span = np.array(0.4, dtype=dtype)
                return util.FOV(start_rad=float(-span.item() / 2), span_rad=float(span.item()), direction="cw")

            def get_horizontal_fov(self, dtype: Any = np.float32) -> util.FOV:
                span = np.array(2 * np.pi, dtype=dtype)
                return util.FOV(start_rad=0.0, span_rad=float(span.item()), direction="cw")

        try:
            params = _OutOfTreeLidarModelParameters(beam_count=64)
            decoded = decode_lidar_model_parameters(encode_lidar_model_parameters(params))
            self.assertIsInstance(decoded, _OutOfTreeLidarModelParameters)
            self.assertEqual(cast(Any, decoded).beam_count, 64)
            self.assertEqual(decoded.to_json(), params.to_json())
        finally:
            _LIDAR_MODEL_PARAMETERS_BY_TYPE.pop("out-of-tree-lidar-test", None)

    def test_out_of_tree_external_distortion_round_trips_inside_a_camera(self):
        """An out-of-tree distortion survives the nested, type-tagged field on a camera.

        This path differs from the other two: the distortion is not encoded on its own but as a
        discriminated object inside the camera parameters, so the round trip has to carry the tag
        through `encode_camera_model_parameters` and resolve it on the way back.
        """

        @register_external_distortion_parameters
        @dataclass
        class _OutOfTreeExternalDistortionParameters(ExternalDistortionParameters):
            strength: float = 1.5

            @staticmethod
            def type() -> str:
                return "out-of-tree-distortion-test"

        try:
            camera = IdealPinholeCameraModelParameters(
                resolution=np.array((640, 480), dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array((320.0, 240.0), dtype=np.float32),
                focal_length=np.array((500.0, 500.0), dtype=np.float32),
                external_distortion_parameters=_OutOfTreeExternalDistortionParameters(strength=2.5),
            )

            encoded = encode_camera_model_parameters(camera)
            nested = encoded["camera_model_parameters"]["external_distortion_parameters"]
            self.assertEqual(nested[EXTERNAL_DISTORTION_TYPE_KEY], "out-of-tree-distortion-test")

            decoded = decode_camera_model_parameters(encoded)
            distortion = decoded.external_distortion_parameters
            self.assertIsInstance(distortion, _OutOfTreeExternalDistortionParameters)
            self.assertEqual(cast(Any, distortion).strength, 2.5)
            self.assertEqual(decoded.to_json(), camera.to_json())
        finally:
            _EXTERNAL_DISTORTION_PARAMETERS_BY_TYPE.pop("out-of-tree-distortion-test", None)

    def test_duplicate_camera_registration_is_rejected(self):
        """Two classes claiming one identifier is a bug, and silently shadowing would hide it."""
        with self.assertRaises(ValueError) as ctx:

            @register_camera_model_parameters
            @dataclass
            class _ClashingCameraModelParameters(CameraModelParameters):
                @staticmethod
                def type() -> str:
                    return "opencv-pinhole"

                def transform(
                    self,
                    image_domain_scale: Union[float, Tuple[float, float]],
                    image_domain_offset: Tuple[float, float] = (0.0, 0.0),
                    new_resolution: Optional[Tuple[int, int]] = None,
                ) -> "Self":
                    return self

                def paraxial_pinhole_geometry(self) -> ParaxialPinholeGeometry:
                    raise TypeError("test model has no paraxial pinhole")

        self.assertIn("opencv-pinhole", str(ctx.exception))
        # the in-tree class must still own the identifier
        self.assertIs(_CAMERA_MODEL_PARAMETERS_BY_TYPE["opencv-pinhole"], OpenCVPinholeCameraModelParameters)

    def test_registering_the_same_class_twice_is_idempotent(self):
        """Re-importing a module must not fail; only a genuine clash should."""
        self.assertIs(
            register_camera_model_parameters(OpenCVPinholeCameraModelParameters),
            OpenCVPinholeCameraModelParameters,
        )

    def test_current_lidar_identifier_round_trips(self):
        params = RowOffsetStructuredSpinningLidarModelParameters(
            n_rows=4,
            n_columns=8,
            spinning_frequency_hz=10.0,
            spinning_direction="cw",
            row_elevations_rad=np.linspace(0.2, -0.2, 4, dtype=np.float32),
            column_azimuths_rad=np.linspace(3.0, 2.0, 8, dtype=np.float32),
            row_azimuth_offsets_rad=np.zeros(4, dtype=np.float32),
        )
        decoded = decode_lidar_model_parameters(encode_lidar_model_parameters(params))
        self.assertIsInstance(decoded, RowOffsetStructuredSpinningLidarModelParameters)
        self.assertEqual(decoded.to_json(), params.to_json())

    def test_unknown_lidar_identifier_raises_naming_it(self):
        with self.assertRaises(ValueError) as ctx:
            decode_lidar_model_parameters({"lidar_model_type": "no-such-lidar", "lidar_model_parameters": {}})
        self.assertIn("no-such-lidar", str(ctx.exception))


class TestRowOffsetStructuredSpinningLidarModelParametersValidation(unittest.TestCase):
    @staticmethod
    def _parameters(column_azimuths_rad: List[float]) -> RowOffsetStructuredSpinningLidarModelParameters:
        return RowOffsetStructuredSpinningLidarModelParameters(
            n_rows=2,
            n_columns=len(column_azimuths_rad),
            spinning_frequency_hz=10.0,
            spinning_direction="ccw",
            row_elevations_rad=np.array([0.1, -0.1], dtype=np.float32),
            column_azimuths_rad=np.array(column_azimuths_rad, dtype=np.float32),
            row_azimuth_offsets_rad=np.zeros(2, dtype=np.float32),
        )

    def test_column_azimuths_within_one_revolution_are_accepted(self):
        self._parameters([-3.0, 0.0, 3.0])

    def test_column_azimuths_wrapping_around_the_start_element_are_rejected(self):
        # Sorted in the spinning direction modulo 2*pi, but the last column lies more than a full revolution
        # past the first one
        with self.assertRaisesRegex(ValueError, "Column azimuth angles .* must not wrap around the start element"):
            self._parameters([0.0, 0.5, 7.0])


class TestParaxialPinholeGeometry(unittest.TestCase):
    """Validation of the geometry an out-of-tree model hands back"""

    @staticmethod
    def _valid() -> dict:
        return dict(
            focal_length=np.array((500.0, 500.0), dtype=np.float32),
            principal_point=np.array((320.0, 240.0), dtype=np.float32),
            resolution=np.array((640, 480), dtype=np.uint64),
        )

    def test_valid_geometry_is_accepted(self):
        geometry = ParaxialPinholeGeometry(**self._valid())
        self.assertEqual(geometry.focal_length.shape, (2,))

    def test_wrong_dtype_is_rejected(self):
        """A float64 focal is the likeliest out-of-tree slip, and silently poisons the arithmetic."""
        for field, bad in (
            ("focal_length", np.array((500.0, 500.0), dtype=np.float64)),
            ("principal_point", np.array((320.0, 240.0), dtype=np.float64)),
            ("resolution", np.array((640, 480), dtype=np.int32)),
        ):
            with self.subTest(field=field):
                kwargs = self._valid()
                kwargs[field] = bad
                with self.assertRaisesRegex(ValueError, f"{field} must be of dtype"):
                    ParaxialPinholeGeometry(**kwargs)

    def test_wrong_shape_is_rejected(self):
        for field, bad in (
            ("focal_length", np.array((500.0, 500.0, 500.0), dtype=np.float32)),
            ("principal_point", np.array((320.0,), dtype=np.float32)),
            ("resolution", np.array((640, 480, 3), dtype=np.uint64)),
        ):
            with self.subTest(field=field):
                kwargs = self._valid()
                kwargs[field] = bad
                with self.assertRaisesRegex(ValueError, f"{field} must have shape"):
                    ParaxialPinholeGeometry(**kwargs)

    def test_non_positive_focal_is_rejected(self):
        """A non-positive focal has no pinhole meaning and would make the FOV nonsensical."""
        for focal in ((0.0, 500.0), (500.0, -1.0)):
            with self.subTest(focal=focal):
                kwargs = self._valid()
                kwargs["focal_length"] = np.array(focal, dtype=np.float32)
                with self.assertRaisesRegex(ValueError, "focal_length must be positive"):
                    ParaxialPinholeGeometry(**kwargs)


class TestCameraLabelDescriptorFromDict(unittest.TestCase):
    """CameraLabelDescriptor.from_dict decodes like the generic dataclasses-json decoder, but reuses decoded
    label types / schemas, as all labels of a sequence typically share them and only differ in the camera"""

    DESCRIPTORS = [
        CameraLabelDescriptor(
            camera_id="camera_0_0",
            label_type=LabelType.DEPTH_Z_M,
            label_schema=LabelSchema(dtype=np.dtype("float32"), encoding=LabelEncoding.RAW),
            label_source=LabelSource.EXTERNAL,
        ),
        CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.FLOW_OPTICAL_FORWARD_PX,
            label_schema=LabelSchema(
                dtype=np.dtype("float32"),
                shape_suffix=(2,),
                encoding=LabelEncoding.RAW,
                quantization=QuantizationParams(quantized_dtype=np.dtype("int16"), scale=0.01, offset=-1.5),
            ),
            label_source=LabelSource.AUTOLABEL,
        ),
        CameraLabelDescriptor(
            camera_id="rear",
            label_type=LabelType(LabelCategory.OTHER, "custom"),  # no unit
            label_schema=LabelSchema(
                dtype=np.dtype("uint8"), encoding=LabelEncoding.IMAGE_ENCODED, encoded_format="png"
            ),
            label_source=LabelSource.GT_ANNOTATION,
        ),
    ]

    @staticmethod
    def _generic_from_dict(d: dict) -> CameraLabelDescriptor:
        """Reference: the generic dataclasses-json decoder of the mixin"""
        return dataclasses_json.DataClassJsonMixin.from_dict.__func__(CameraLabelDescriptor, d)  # type: ignore[attr-defined]

    def test_matches_generic_decoder(self):
        for descriptor in self.DESCRIPTORS:
            with self.subTest(camera_id=descriptor.camera_id):
                serialized = json.loads(json.dumps(descriptor.to_dict()))  # as stored in zarr attrs

                decoded = CameraLabelDescriptor.from_dict(serialized)

                self.assertEqual(decoded, self._generic_from_dict(serialized))
                self.assertEqual(decoded, descriptor)
                self.assertEqual(decoded.to_dict(), descriptor.to_dict())

    def test_unknown_names_behave_like_generic_decoder(self):
        """Unknown units resolve to UNKNOWN, unknown categories / sources raise, exactly like the generic decoder"""
        base = json.loads(json.dumps(self.DESCRIPTORS[0].to_dict()))

        unknown_unit = {**base, "label_type": {**base["label_type"], "unit": "FUTURE_UNIT"}}
        decoded = CameraLabelDescriptor.from_dict(unknown_unit)
        self.assertEqual(decoded.label_type.unit, LabelUnit.UNKNOWN)
        self.assertEqual(decoded, self._generic_from_dict(unknown_unit))

        for invalid in (
            {**base, "label_type": {**base["label_type"], "category": "FUTURE_CATEGORY"}},
            {**base, "label_source": "FUTURE_SOURCE"},
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(KeyError):
                    self._generic_from_dict(invalid)
                with self.assertRaises(KeyError):
                    CameraLabelDescriptor.from_dict(invalid)

    def setUp(self):
        # Decode caches are shared class state: start each test from empty caches with the default sizes
        for cache in (CameraLabelDescriptor.label_type_cache, CameraLabelDescriptor.label_schema_cache):
            max_size = cache.max_size
            cache.clear()
            self.addCleanup(setattr, cache, "max_size", max_size)

    def test_reuses_decoded_label_type_and_schema(self):
        serialized = json.loads(json.dumps(self.DESCRIPTORS[1].to_dict()))
        other_camera = {**serialized, "camera_id": "camera_1"}

        a = CameraLabelDescriptor.from_dict(serialized)
        b = CameraLabelDescriptor.from_dict(other_camera)

        self.assertEqual(b.camera_id, "camera_1")
        self.assertIs(a.label_type, b.label_type)
        self.assertIs(a.label_schema, b.label_schema)

    def _record_generic_decodes(self):
        """Patch the generic dataclasses-json decoder to record the decoded dataclass types"""
        # The mixin's from_dict calls the generic decoder through dataclasses_json.api, nested dataclass fields
        # through dataclasses_json.core: record both
        decoded_types: List[type] = []
        generic_decode = dataclasses_json.core._decode_dataclass

        def recording_decode(cls, kvs, infer_missing):
            decoded_types.append(cls)
            return generic_decode(cls, kvs, infer_missing)

        for module in (dataclasses_json.api, dataclasses_json.core):
            patcher = mock.patch.object(module, "_decode_dataclass", recording_decode)
            patcher.start()
            self.addCleanup(patcher.stop)
        return decoded_types

    def _many_descriptors(self, n: int) -> List[dict]:
        serialized = json.loads(json.dumps(self.DESCRIPTORS[0].to_dict()))
        return [{**serialized, "camera_id": f"camera_0_{i}"} for i in range(n)]

    def test_generic_decoder_runs_once_per_distinct_type_and_schema(self):
        """Decoding many descriptors that share a type / schema must not run the (slow) generic decoder per call"""
        descriptors = self._many_descriptors(100)
        decoded_types = self._record_generic_decodes()

        decoded = [CameraLabelDescriptor.from_dict(d) for d in descriptors]

        self.assertEqual([d.camera_id for d in decoded], [f"camera_0_{i}" for i in range(100)])
        # one generic decode each for LabelType and LabelSchema, independent of the number of descriptors
        self.assertEqual(sorted(t.__name__ for t in decoded_types), ["LabelSchema", "LabelType"])

    def test_disabled_caches_decode_every_time(self):
        CameraLabelDescriptor.label_type_cache.max_size = 0
        CameraLabelDescriptor.label_schema_cache.max_size = 0
        descriptors = self._many_descriptors(3)
        decoded_types = self._record_generic_decodes()

        decoded = [CameraLabelDescriptor.from_dict(d) for d in descriptors]

        self.assertEqual(decoded[0], self.DESCRIPTORS[0])
        self.assertEqual(sorted(t.__name__ for t in decoded_types), ["LabelSchema"] * 3 + ["LabelType"] * 3)

    def test_infer_missing_bypasses_caches(self):
        """infer_missing changes decoding of missing fields, so it uses the generic decoder without caching"""
        serialized = json.loads(json.dumps(self.DESCRIPTORS[0].to_dict()))
        del serialized["label_schema"]["encoded_format"]  # optional field, only allowed to be missing when inferred
        decoded_types = self._record_generic_decodes()

        decoded = CameraLabelDescriptor.from_dict(serialized, infer_missing=True)

        self.assertEqual(decoded, self.DESCRIPTORS[0])
        self.assertIn(CameraLabelDescriptor, decoded_types)
        self.assertEqual(len(CameraLabelDescriptor.label_type_cache), 0)
        self.assertEqual(len(CameraLabelDescriptor.label_schema_cache), 0)
