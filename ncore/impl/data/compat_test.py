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

"""Structure of the asynchronous compat protocols: each extends its synchronous protocol, adds ``*_async`` variants of
the synchronous data reads, and narrows accessors returning other protocol types to their asynchronous protocols."""

from __future__ import annotations

import ast
import inspect
import io
import re
import textwrap
import unittest
import warnings

from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Type

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data import compat
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import CameraDecoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.deprecation import NCoreDeprecationWarning


_PNG_BUFFER = io.BytesIO()
PILImage.fromarray(np.zeros((1, 2), dtype=np.uint8)).save(_PNG_BUFFER, format="png")
_PNG = _PNG_BUFFER.getvalue()


# Asynchronous protocol -> its synchronous protocol
ASYNC_PROTOCOLS: Dict[Type[Any], Type[Any]] = {
    compat.AsyncSequenceLoaderProtocol: compat.SequenceLoaderProtocol,
    compat.AsyncSensorProtocol: compat.SensorProtocol,
    compat.AsyncAnyCameraSensorProtocol: compat.AnyCameraSensorProtocol,
    compat.AsyncImageCameraSensorProtocol: compat.ImageCameraSensorProtocol,
    compat.AsyncVideoCameraSensorProtocol: compat.VideoCameraSensorProtocol,
    # The deprecated handle protocols share a base: subclasses of deprecated classes warn when defined
    compat.AsyncImageCameraSensorProtocol.EncodedImageDataHandleProtocol: (  # ty: ignore[deprecated]
        compat._EncodedImageDataHandleProtocol
    ),
    compat.AsyncRayBundleSensorProtocol: compat.RayBundleSensorProtocol,
    compat.AsyncLidarSensorProtocol: compat.LidarSensorProtocol,
    compat.AsyncRadarSensorProtocol: compat.RadarSensorProtocol,
    compat.AsyncPointCloudsSourceProtocol: compat.PointCloudsSourceProtocol,
    compat.AsyncCameraLabelsProtocol: compat.CameraLabelsProtocol,
    compat.AsyncCameraLabelsProtocol.CameraLabelHandleProtocol: compat.CameraLabelsProtocol.CameraLabelHandleProtocol,
}

# Synchronous methods reading data from storage, which have asynchronous ``*_async`` variants
SYNC_READS: Dict[Type[Any], List[str]] = {
    compat.SensorProtocol: ["get_frame_generic_data"],
    compat.AnyCameraSensorProtocol: ["get_images", "get_image", "get_masks", "get_encoded_masks"],
    compat.ImageCameraSensorProtocol: ["get_encoded_image", "get_frame_data", "get_mask_images"],
    compat.VideoCameraSensorProtocol: ["get_encoded_video_clips"],
    compat._EncodedImageDataHandleProtocol: ["get_data"],
    compat.RayBundleSensorProtocol: [
        "get_frame_ray_bundle_direction",
        "get_frame_ray_bundle_timestamp_us",
        "get_frame_ray_bundle_return_distance_m",
        "get_frame_ray_bundle_return_valid_mask",
        "get_frame_point_cloud",
    ],
    compat.LidarSensorProtocol: [
        "get_frame_ray_bundle_model_element",
        "get_frame_ray_bundle_return_intensity",
    ],
    compat.PointCloudsSourceProtocol: ["get_pc", "get_pc_generic_data"],
    compat.CameraLabelsProtocol.CameraLabelHandleProtocol: ["get_data", "get_encoded_data"],
}

# Accessors of synchronous protocols returning other protocol types: (async protocol, method) -> narrowed return type
NARROWED_ACCESSORS: Dict[Tuple[Type[Any], str], str] = {
    (compat.AsyncSequenceLoaderProtocol, "get_image_camera_sensor"): "AsyncImageCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_video_camera_sensor"): "AsyncVideoCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_any_camera_sensor"): "AsyncAnyCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_lidar_sensor"): "AsyncLidarSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_radar_sensor"): "AsyncRadarSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_point_clouds_source"): "AsyncPointCloudsSourceProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_camera_labels"): "AsyncCameraLabelsProtocol",
    (compat.AsyncSequenceLoaderProtocol, "query_camera_labels"): "Sequence[AsyncCameraLabelsProtocol]",
    (
        compat.AsyncImageCameraSensorProtocol,
        "get_frame_handle",
    ): "AsyncImageCameraSensorProtocol.EncodedImageDataHandleProtocol",
    (compat.AsyncCameraLabelsProtocol, "get_label"): "AsyncCameraLabelsProtocol.CameraLabelHandleProtocol",
}


def _protocol_members(cls: Type[Any]) -> Set[str]:
    """The public methods / properties a protocol (and its base protocols) declares"""
    return {
        name
        for base in cls.__mro__
        if base is not object and "Protocol" in base.__name__
        for name, value in vars(base).items()
        if not name.startswith("_") and (inspect.isfunction(value) or isinstance(value, property))
    }


def _is_coroutine_function(function: Callable[..., Any]) -> bool:
    """True for coroutine functions, also deprecated ones (their wrappers are marked only with python >= 3.12)"""
    return inspect.iscoroutinefunction(inspect.unwrap(function))


def _return_annotation(cls: Type[Any], method: str) -> str:
    """The (unevaluated, ``from __future__ import annotations``) return annotation of a method as defined on `cls`"""
    for base in cls.__mro__:
        if method in vars(base):
            return str(inspect.signature(vars(base)[method]).return_annotation)
    raise AttributeError(f"{cls.__qualname__} has no {method}")


class TestAsyncCompatProtocols(unittest.TestCase):
    def test_async_protocols_extend_sync_protocols(self) -> None:
        for async_protocol, sync_protocol in ASYNC_PROTOCOLS.items():
            with self.subTest(async_protocol.__qualname__):
                self.assertIn(sync_protocol, async_protocol.__mro__)
                self.assertTrue(_protocol_members(async_protocol) >= _protocol_members(sync_protocol))

    def test_every_sync_read_has_an_async_variant(self) -> None:
        for sync_protocol, methods in SYNC_READS.items():
            async_protocols = [a for a in ASYNC_PROTOCOLS if sync_protocol in a.__mro__]
            self.assertTrue(async_protocols, sync_protocol.__qualname__)
            for async_protocol in async_protocols:
                for method in methods:
                    with self.subTest(f"{async_protocol.__qualname__}.{method}_async"):
                        async_method = getattr(async_protocol, f"{method}_async")
                        self.assertTrue(_is_coroutine_function(async_method))
                        # same parameters as the synchronous read
                        self.assertEqual(
                            list(inspect.signature(async_method).parameters),
                            list(inspect.signature(getattr(sync_protocol, method)).parameters),
                        )

    def test_async_methods_are_coroutines(self) -> None:
        for async_protocol in ASYNC_PROTOCOLS:
            for name in _protocol_members(async_protocol):
                if name.endswith("_async"):
                    with self.subTest(f"{async_protocol.__qualname__}.{name}"):
                        self.assertTrue(_is_coroutine_function(getattr(async_protocol, name)))

    def test_accessors_are_narrowed_to_async_protocols(self) -> None:
        for (async_protocol, method), expected in NARROWED_ACCESSORS.items():
            with self.subTest(f"{async_protocol.__qualname__}.{method}"):
                self.assertEqual(_return_annotation(async_protocol, method), expected)

    def test_all_protocol_valued_accessors_are_narrowed(self) -> None:
        """Every member of an asynchronous protocol returning a synchronous compat protocol type is narrowed to the
        asynchronous protocol, so asynchronous reads are reachable from AsyncSequenceLoaderProtocol without casts"""
        # (protocol types only: e.g. RayBundleSensorProtocol.FramePointCloud is a dataclass, shared by both APIs)
        sync_protocol_names = {p.__qualname__ for p in ASYNC_PROTOCOLS.values()}
        for async_protocol in ASYNC_PROTOCOLS:
            for name in _protocol_members(async_protocol):
                if not inspect.isfunction(getattr(async_protocol, name)):
                    continue
                annotation = _return_annotation(async_protocol, name)
                # (dotted names in the annotation, e.g. "AsyncCameraLabelsProtocol.CameraLabelHandleProtocol")
                referenced = set(re.findall(r"[A-Za-z_][\w.]*", annotation))
                with self.subTest(f"{async_protocol.__qualname__}.{name} -> {annotation}"):
                    self.assertFalse(
                        referenced & sync_protocol_names,
                        "returns a synchronous protocol type, narrow it to the asynchronous protocol",
                    )


def _all_protocols(scope: Any = compat) -> Iterator[Type[Any]]:
    """The protocols defined in `scope` (the compat module or a protocol), including nested ones"""
    for value in vars(scope).values():
        if isinstance(value, type) and getattr(value, "_is_protocol", False) and value.__module__ == compat.__name__:
            yield value
            yield from _all_protocols(value)


def _is_declaration_only(function: Callable[..., Any]) -> bool:
    """True if a function's body (besides its docstring) is empty or ``...``, so it would return None"""
    definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    assert isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
    # (constant expressions: the docstring and ``...``)
    return all(isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) for s in definition.body)


class TestProtocolDeclarations(unittest.TestCase):
    def test_members_without_implementation_raise(self) -> None:
        """Protocol members without an implementation raise NotImplementedError instead of returning None"""
        for protocol in set(_all_protocols()):
            for name, value in vars(protocol).items():
                function = value.fget if isinstance(value, property) else value
                if not name.startswith("_") and inspect.isfunction(function):
                    with self.subTest(f"{protocol.__qualname__}.{name}"):
                        self.assertFalse(_is_declaration_only(function), "raise NotImplementedError instead")

    def test_explicit_subclass_missing_a_member_raises(self) -> None:
        class Labels(compat.CameraLabelsProtocol):
            @property
            def labels_count(self) -> int:
                return 0

        labels = Labels()  # ty: ignore[abstract-class-instantiation]  (missing members on purpose)
        self.assertEqual(labels.labels_count, 0)
        with self.assertRaises(NotImplementedError):
            labels.label_timestamps_us
        with self.assertRaises(NotImplementedError):
            labels.get_label(0)


class _Camera(compat.ImageCameraSensorProtocol):
    """A camera implementing only the encoded and decoded reads (the defaults implement the rest)"""

    @property
    def image_encoding(self) -> ImageEncoding:
        raise ValueError("not evaluated by isinstance checks")

    def get_encoded_image(self, frame_index: int) -> EncodedImage:
        return EncodedImage(_PNG, ImageEncoding(ImageEncoding.Codec.PNG))

    def get_images(
        self, frame_indices: Sequence[int], *, decoders: Optional[CameraDecoders] = None
    ) -> List[DecodedImage]:
        return [DecodedImage(np.full((1, 2, 1), i, dtype=np.uint8)) for i in frame_indices]

    def get_encoded_masks(self) -> Dict[str, EncodedImage]:
        return {"ego": EncodedImage(_PNG, ImageEncoding(ImageEncoding.Codec.PNG))}


class _NewNamesLoader(compat.SequenceLoaderProtocol):
    """A loader implementing the image camera APIs by their current names"""

    @property
    def video_camera_ids(self) -> List[str]:
        return []

    @property
    def image_camera_ids(self) -> List[str]:
        return ["camera"]

    def get_image_camera_sensor(
        self, sensor_id: str, *, decoders: Optional[CameraDecoders] = None
    ) -> compat.ImageCameraSensorProtocol:
        return _Camera()  # ty: ignore[abstract-class-instantiation]


class _OldNamesLoader(compat.SequenceLoaderProtocol):
    """A loader implementing the image camera APIs by their names of NCore 20.1"""

    @property
    def video_camera_ids(self) -> List[str]:
        return []

    @property
    def camera_ids(self) -> List[str]:
        return ["camera"]

    def get_camera_sensor(
        self, sensor_id: str, *, decoders: Optional[CameraDecoders] = None
    ) -> compat.ImageCameraSensorProtocol:
        return _Camera()  # ty: ignore[abstract-class-instantiation]


class TestRenamedLoaderProtocolMembers(unittest.TestCase):
    """Loaders implementing the image camera APIs by either names work by both (the old names warn)"""

    def test_loaders_of_either_names(self) -> None:
        for loader_type in (_NewNamesLoader, _OldNamesLoader):
            loader = loader_type()
            with self.subTest(loader_type.__name__):
                self.assertEqual(loader.image_camera_ids, ["camera"])
                self.assertIsInstance(loader.get_image_camera_sensor("camera"), _Camera)
                self.assertEqual(loader.any_camera_ids, ["camera"])
                self.assertIsInstance(loader.get_any_camera_sensor("camera"), _Camera)
                # The old names: the protocol's deprecated defaults (warning), or the old loader's own members
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self.assertEqual(loader.camera_ids, ["camera"])  # ty: ignore[deprecated]
                    self.assertIsInstance(loader.get_camera_sensor("camera"), _Camera)  # ty: ignore[deprecated]
                warns = loader_type is _NewNamesLoader
                self.assertEqual([warning.category for warning in caught], [NCoreDeprecationWarning] * 2 * warns)

    def test_loaders_of_neither_name(self) -> None:
        """Loaders implementing neither name raise NotImplementedError (no recursion between the names)"""

        class Loader(compat.SequenceLoaderProtocol):
            pass

        loader = Loader()  # ty: ignore[abstract-class-instantiation]
        with self.assertRaises(NotImplementedError):
            loader.image_camera_ids
        with self.assertRaises(NotImplementedError), self.assertWarns(NCoreDeprecationWarning):
            loader.get_camera_sensor("camera")  # ty: ignore[deprecated]


class TestCameraProtocolDefaults(unittest.TestCase):
    def test_isinstance_does_not_evaluate_properties(self) -> None:
        self.assertIsInstance(_Camera(), compat.ImageCameraSensorProtocol)  # ty: ignore[abstract-class-instantiation]

    def test_get_image(self) -> None:
        self.assertEqual(_Camera().get_image(3).to_numpy()[0, 0, 0], 3)  # ty: ignore[abstract-class-instantiation]

    def test_deprecated_reads_warn_and_wrap(self) -> None:
        camera = _Camera()  # ty: ignore[abstract-class-instantiation]
        with self.assertWarnsRegex(
            NCoreDeprecationWarning, "get_frame_data\\(\\) is deprecated, use get_encoded_image"
        ):
            data = camera.get_frame_data(0)  # ty: ignore[deprecated]
        self.assertEqual((data.get_encoded_image_data(), data.get_encoded_image_format()), (_PNG, "png"))
        with self.assertWarnsRegex(NCoreDeprecationWarning, "to_numpy"):
            self.assertEqual(camera.get_frame_image_array(0).shape, (1, 2))  # ty: ignore[deprecated]
        with self.assertWarnsRegex(NCoreDeprecationWarning, "to_pil_image"):
            self.assertEqual(camera.get_frame_image(0).size, (2, 1))  # ty: ignore[deprecated]
        with self.assertWarnsRegex(NCoreDeprecationWarning, "get_masks"):
            (name, mask_image), *others = camera.get_mask_images().items()  # ty: ignore[deprecated]
        self.assertEqual((name, others, mask_image.format, mask_image.size), ("ego", [], "PNG", (2, 1)))


if __name__ == "__main__":
    unittest.main()
