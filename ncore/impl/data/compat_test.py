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
import asyncio
import inspect
import re
import textwrap
import typing
import unittest

from typing import Any, Dict, List, Optional, Set, Tuple, Type

from ncore.impl.data import compat, types
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders


# Asynchronous protocol -> its synchronous protocol
ASYNC_PROTOCOLS: Dict[Type[Any], Type[Any]] = {
    compat.AsyncSequenceLoaderProtocol: compat.SequenceLoaderProtocol,
    compat.AsyncSensorProtocol: compat.SensorProtocol,
    compat.AsyncAnyCameraSensorProtocol: compat.AnyCameraSensorProtocol,
    compat.AsyncCameraSensorProtocol: compat.CameraSensorProtocol,
    compat.AsyncVideoCameraSensorProtocol: compat.VideoCameraSensorProtocol,
    # (the deprecated handle protocols share their base: the asynchronous one doesn't derive from the deprecated
    # synchronous one, which would warn when subclassed)
    compat.AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol: (  # ty: ignore[deprecated]
        compat._EncodedImageDataHandleBaseProtocol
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
    compat.AnyCameraSensorProtocol: ["get_masks", "get_mask_images", "get_decoded_image", "get_decoded_images"],
    compat.CameraSensorProtocol: ["get_encoded_image", "get_frame_data"],
    compat._EncodedImageDataHandleBaseProtocol: ["get_data"],
    compat.VideoCameraSensorProtocol: ["get_encoded_video_clips"],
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
    (compat.AsyncSequenceLoaderProtocol, "get_camera_sensor"): "AsyncCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_video_camera_sensor"): "AsyncVideoCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_any_camera_sensor"): "AsyncAnyCameraSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_lidar_sensor"): "AsyncLidarSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_radar_sensor"): "AsyncRadarSensorProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_point_clouds_source"): "AsyncPointCloudsSourceProtocol",
    (compat.AsyncSequenceLoaderProtocol, "get_camera_labels"): "AsyncCameraLabelsProtocol",
    (compat.AsyncSequenceLoaderProtocol, "query_camera_labels"): "Sequence[AsyncCameraLabelsProtocol]",
    (compat.AsyncCameraSensorProtocol, "get_frame_handle"): "AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol",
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


def _is_async(function: Any) -> bool:
    """True for coroutine functions, and for (deprecated) functions returning coroutines (which warn when called, so
    their deprecation warnings point at their callers)"""
    return inspect.iscoroutinefunction(function) or str(inspect.signature(function).return_annotation).startswith(
        "Coroutine["
    )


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
                        self.assertTrue(_is_async(async_method))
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
                        self.assertTrue(_is_async(getattr(async_protocol, name)))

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


# The reads added to the camera protocols in 20.2 (and their properties): implementers of the protocols implement them,
# the protocols don't provide default implementations
NEW_CAMERA_MEMBERS: Dict[Type[Any], List[str]] = {
    compat.AnyCameraSensorProtocol: ["get_masks", "get_decoded_image", "get_decoded_images"],
    compat.AsyncAnyCameraSensorProtocol: ["get_masks_async", "get_decoded_image_async", "get_decoded_images_async"],
    compat.CameraSensorProtocol: ["image_encoding", "get_encoded_image"],
    compat.AsyncCameraSensorProtocol: ["get_encoded_image_async"],
    compat.VideoCameraSensorProtocol: ["video_encoding", "get_encoded_video_clips"],
    compat.AsyncVideoCameraSensorProtocol: ["get_encoded_video_clips_async"],
    compat.SequenceLoaderProtocol: [
        "any_camera_ids",
        "get_any_camera_sensor",
        "video_camera_ids",
        "get_video_camera_sensor",
    ],
    compat.AsyncSequenceLoaderProtocol: ["get_any_camera_sensor", "get_video_camera_sensor"],
}


def _statements(function: Any) -> List[ast.stmt]:
    """The statements of a function, without its docstring"""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    definition = tree.body[0]
    assert isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
    statements = definition.body
    if statements and isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant):
        statements = statements[1:]  # (the docstring)
    return statements


def _raises_not_implemented(statement: ast.stmt) -> bool:
    """True if a statement is ``raise NotImplementedError`` (or ``raise NotImplementedError(...)``)"""
    if not isinstance(statement, ast.Raise) or statement.exc is None:
        return False
    exception = statement.exc.func if isinstance(statement.exc, ast.Call) else statement.exc
    return isinstance(exception, ast.Name) and exception.id == "NotImplementedError"


def _is_declaration(function: Any) -> bool:
    """True if a function is a declaration only: its body (besides its docstring) is ``raise NotImplementedError``"""
    statements = _statements(function)
    return len(statements) == 1 and _raises_not_implemented(statements[0])


def _has_body(function: Any) -> bool:
    """True if a function has a default implementation (statements other than its docstring and ``raise
    NotImplementedError``)"""
    return not _is_declaration(function)


def _protocol_classes() -> List[Type[Any]]:
    """The protocol classes of the compat module (also the nested ones)"""
    classes: List[Type[Any]] = []
    pending = [
        value for value in vars(compat).values() if inspect.isclass(value) and value.__module__ == compat.__name__
    ]
    while pending:
        cls = pending.pop()
        if cls in classes:
            continue
        if getattr(cls, "_is_protocol", False):
            classes.append(cls)
        pending.extend(value for value in vars(cls).values() if inspect.isclass(value))
    return classes


class TestCameraProtocols(unittest.TestCase):
    def test_camera_protocols_have_no_default_reads(self) -> None:
        """The new reads of the camera and loader protocols are declarations only: implementers implement them (a
        default implementation would hide missing implementations of protocol implementers)"""
        for protocol, members in NEW_CAMERA_MEMBERS.items():
            for name in members:
                with self.subTest(f"{protocol.__qualname__}.{name}"):
                    self.assertIn(name, vars(protocol))
                    member = vars(protocol)[name]
                    function = member.fget if isinstance(member, property) else member
                    self.assertFalse(_has_body(function), "has a default implementation")

    def test_protocol_declarations_raise_not_implemented(self) -> None:
        """Protocol members without an implementation raise NotImplementedError (``...`` bodies would return None to
        explicit subclasses missing the member, hiding the missing implementation)"""
        protocols = _protocol_classes()
        # (protocols of other modules aren't covered, e.g., DLPackArray: it describes third-party array types, which
        # are never derived from it)
        self.assertNotIn(types.DLPackArray, protocols)
        self.assertIn(
            compat.AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol,  # ty: ignore[deprecated]
            protocols,
        )
        self.assertIn(compat.CameraLabelsProtocol.CameraLabelHandleProtocol, protocols)
        for protocol in protocols:
            for name, member in vars(protocol).items():
                function = member.fget if isinstance(member, property) else member
                if not inspect.isfunction(function):
                    continue
                with self.subTest(f"{protocol.__qualname__}.{name}"):
                    statements = _statements(function)
                    self.assertTrue(statements, "has no body")
                    self.assertFalse(
                        all(
                            isinstance(statement, ast.Expr)
                            and isinstance(statement.value, ast.Constant)
                            and statement.value.value is Ellipsis
                            for statement in statements
                        ),
                        "has a '...' body (returns None), raise NotImplementedError instead",
                    )

    def test_has_body_detects_default_implementations(self) -> None:
        """The check of default implementations accepts declarations only"""

        def declaration() -> int:
            """A declaration"""
            raise NotImplementedError

        def declaration_with_message() -> int:
            raise NotImplementedError("implemented by implementers")

        def ellipsis() -> None: ...

        def default() -> int:
            return 1

        def default_then_raises() -> int:
            print("default")
            raise NotImplementedError

        def raises_other() -> int:
            raise ValueError

        self.assertFalse(_has_body(declaration))
        self.assertFalse(_has_body(declaration_with_message))
        for function in (ellipsis, default, default_then_raises, raises_other):
            with self.subTest(function.__name__):
                self.assertTrue(_has_body(function))

    def test_explicit_subclass_missing_members_raises_not_implemented(self) -> None:
        """Explicit subclasses of the protocols missing a member raise NotImplementedError when it's used (synchronous,
        asynchronous, property, and loader members)"""

        class _Camera(compat.AsyncCameraSensorProtocol):
            pass

        class _Loader(compat.AsyncSequenceLoaderProtocol):
            pass

        # (type checkers report the missing members of the classes as abstract)
        camera = _Camera()  # ty: ignore[abstract-class-instantiation]
        loader = _Loader()  # ty: ignore[abstract-class-instantiation]
        with self.assertRaises(NotImplementedError):
            camera.get_decoded_image(0)
        with self.assertRaises(NotImplementedError):
            camera.get_encoded_image(0)
        with self.assertRaises(NotImplementedError):
            asyncio.run(camera.get_decoded_images_async([0]))
        with self.assertRaises(NotImplementedError):
            asyncio.run(camera.get_encoded_image_async(0))
        with self.assertRaises(NotImplementedError):
            camera.image_encoding
        with self.assertRaises(NotImplementedError):
            camera.frames_count
        with self.assertRaises(NotImplementedError):
            loader.any_camera_ids
        with self.assertRaises(NotImplementedError):
            loader.get_any_camera_sensor("camera")
        with self.assertRaises(NotImplementedError):
            loader.get_camera_sensor("camera")

        class _VideoCamera(compat.AsyncVideoCameraSensorProtocol):
            pass

        video_camera = _VideoCamera()  # ty: ignore[abstract-class-instantiation]
        with self.assertRaises(NotImplementedError):
            video_camera.video_encoding
        with self.assertRaises(NotImplementedError):
            video_camera.get_encoded_video_clips([0])
        with self.assertRaises(NotImplementedError):
            asyncio.run(video_camera.get_encoded_video_clips_async([0]))
        with self.assertRaises(NotImplementedError):
            video_camera.get_decoded_images([0])
        with self.assertRaises(NotImplementedError):
            loader.video_camera_ids
        with self.assertRaises(NotImplementedError):
            loader.get_video_camera_sensor("camera")

    def test_camera_protocol_hierarchy(self) -> None:
        self.assertIn(compat.AnyCameraSensorProtocol, compat.CameraSensorProtocol.__mro__)
        self.assertIn(compat.AsyncAnyCameraSensorProtocol, compat.AsyncCameraSensorProtocol.__mro__)
        self.assertIn(compat.AnyCameraSensorProtocol, compat.VideoCameraSensorProtocol.__mro__)
        self.assertIn(compat.AsyncAnyCameraSensorProtocol, compat.AsyncVideoCameraSensorProtocol.__mro__)
        self.assertIn(compat.SensorProtocol, compat.AnyCameraSensorProtocol.__mro__)

    def test_image_and_video_cameras_are_separate(self) -> None:
        """Image and video cameras only share the protocol of cameras of any kind"""
        self.assertNotIn(compat.CameraSensorProtocol, compat.VideoCameraSensorProtocol.__mro__)
        self.assertNotIn(compat.VideoCameraSensorProtocol, compat.CameraSensorProtocol.__mro__)
        video_members = _protocol_members(compat.AsyncVideoCameraSensorProtocol)
        for name in ("image_encoding", "get_encoded_image", "get_frame_handle", "get_frame_image", "get_frame_data"):
            self.assertNotIn(name, video_members)
        image_members = _protocol_members(compat.AsyncCameraSensorProtocol)
        for name in ("video_encoding", "get_encoded_video_clips", "get_encoded_video_clips_async"):
            self.assertNotIn(name, image_members)

    def test_any_camera_protocol_has_no_image_reads(self) -> None:
        """The protocol of cameras of any kind has no image-specific members (encoded images, deprecated reads)"""
        members = _protocol_members(compat.AsyncAnyCameraSensorProtocol)
        for name in (
            "image_encoding",
            "get_encoded_image",
            "get_encoded_image_async",
            "get_frame_image",
            "get_frame_image_array",
            "get_frame_data",
            "get_frame_handle",
            "video_encoding",
            "get_encoded_video_clips",
        ):
            self.assertNotIn(name, members)

    def test_decoders_parameters_are_keyword_only(self) -> None:
        """Decoded reads take the decoders by camera kind (keyword-only, default None) and return decoded images"""
        for protocol, name in (
            (compat.AnyCameraSensorProtocol, "get_decoded_image"),
            (compat.AnyCameraSensorProtocol, "get_decoded_images"),
            (compat.AsyncAnyCameraSensorProtocol, "get_decoded_image_async"),
            (compat.AsyncAnyCameraSensorProtocol, "get_decoded_images_async"),
            (compat.VideoCameraSensorProtocol, "get_decoded_image"),
            (compat.AsyncVideoCameraSensorProtocol, "get_decoded_images_async"),
        ):
            with self.subTest(f"{protocol.__qualname__}.{name}"):
                parameters = inspect.signature(getattr(protocol, name)).parameters
                self.assertNotIn("decoder", parameters)
                parameter = parameters["decoders"]
                self.assertIs(parameter.kind, parameter.KEYWORD_ONLY)
                self.assertIsNone(parameter.default)
                hints = typing.get_type_hints(getattr(protocol, name))
                self.assertEqual(hints["decoders"], Optional[CameraDecoders])
                self.assertIn(hints["return"], (DecodedImage, List[DecodedImage]))


if __name__ == "__main__":
    unittest.main()
