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

"""Abstract compatibility layer for unified access to NCore sequence data.

This module provides protocol-based interfaces and adapter implementations that enable
unified access to sequence data through a common API, independent of how a loader stores
the data (e.g., V4 component stores, see :class:`ncore.data.v4.SequenceLoaderV4`).

Key Components:
    - SequenceLoaderProtocol: Unified interface for sequence-level data access
    - SensorProtocol: Common interface for sensor data (cameras, lidars, radars)
    - AnyCameraSensorProtocol: Camera-specific extensions common to all camera kinds (decoded images)
    - CameraSensorProtocol: Image camera extensions (encoded images)
    - VideoCameraSensorProtocol: Video camera extensions (encoded video clips)
    - RayBundleSensorProtocol: Ray bundle sensor interface (lidar/radar)
    - LidarSensorProtocol: Lidar-specific extensions
    - Async*Protocol (e.g. AsyncSequenceLoaderProtocol): the synchronous protocols plus asynchronous reads of sensor
      data (``*_async``), implemented by loaders with asynchronous reads (V4)

The protocols cover:
    - Sensor data (frames, ray bundles, motion-compensated point clouds)
    - Pose graph construction and transformation APIs
    - Frame indexing and timestamp access patterns
    - Metadata retrieval

Example:

.. code-block:: python

    loader = SequenceLoaderV4.open([Path("file.zarr.itar"), Path("some/folder.zarr")])

    camera = loader.get_camera_sensor("camera_front")
    image = camera.get_decoded_image(0)  # DecodedImage: [H, W, C] uint8, e.g., torch.from_dlpack(image)
    array = image.to_numpy()  # (images in CPU memory)
"""

from __future__ import annotations

import asyncio

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Coroutine, Dict, Generator, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import PIL.Image as PILImage


# (typing_extensions' Protocol: its runtime checks (isinstance) don't evaluate properties on python < 3.12, e.g., the
# image encoding of image cameras, which may raise or read from storage)
from typing_extensions import Protocol, deprecated, runtime_checkable
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval, PoseGraphInterpolator
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.deprecation import NCoreDeprecationWarning, deprecation_message
from ncore.impl.data.json_types import JsonDocument
from ncore.impl.data.types import (
    CameraLabelDescriptor,
    CameraModelParameters,
    CuboidTrackObservation,
    EncodedImageData,  # ty: ignore[deprecated]
    FrameTimepoint,
    LabelCategory,
    LabelType,
    LidarModelParameters,
    PointCloud,
)
from ncore.impl.data.util import closest_index_sorted


if TYPE_CHECKING:
    import numpy.typing as npt


#: The replacement of the deprecated frame handles and their reads, named in their deprecation warnings (the same for
#: synchronous and asynchronous sensors: asynchronous sensors inherit the handles of synchronous ones)
_FRAME_HANDLE_REPLACEMENT = (
    "(sensor, frame_index) with get_encoded_image() / get_encoded_image_async() (or get_decoded_image() / "
    "get_decoded_image_async())"
)


@runtime_checkable
class SequenceLoaderProtocol(Protocol):
    """SequenceLoaderProtocol provides unified access to a relevant subset of common NCore sequence data APIs"""

    @property
    def sequence_id(self) -> str:
        """The unique identifier of the sequence"""
        raise NotImplementedError

    @property
    def generic_meta_data(self) -> JsonDocument:
        """Generic meta-data associated with the sequence"""
        raise NotImplementedError

    @property
    def sequence_timestamp_interval_us(self) -> HalfClosedInterval:
        """The time range of the sequence in microseconds"""
        raise NotImplementedError

    @property
    def sequence_paths(self) -> List[UPath]:
        """List of all dataset paths comprising this sequence (shards / components)"""
        raise NotImplementedError

    def reload_resources(self) -> None:
        """Reloads any resources used by the internal sequence loader (potentially required for multi-process data loading)"""
        raise NotImplementedError

    def get_sequence_meta(self) -> JsonDocument:
        """Returns sequence-wide meta-data summary as a JSON document (format is instance-dependent, e.g. the
        dictionary of a :class:`~ncore.data.v4.SequenceMeta` for V4 loaders)"""
        raise NotImplementedError

    @property
    def camera_ids(self) -> List[str]:
        """All image camera sensor IDs in the sequence"""
        raise NotImplementedError

    @property
    def video_camera_ids(self) -> List[str]:
        """All video camera sensor IDs in the sequence (cameras storing the images of their frames as video)"""
        raise NotImplementedError

    @property
    def any_camera_ids(self) -> List[str]:
        """All camera sensor IDs in the sequence, of cameras of any kind: the image camera IDs (:attr:`camera_ids`)
        followed by the video camera IDs (:attr:`video_camera_ids`), unique across camera kinds"""
        raise NotImplementedError

    @property
    def lidar_ids(self) -> List[str]:
        """All lidar sensor IDs in the sequence"""
        raise NotImplementedError

    @property
    def radar_ids(self) -> List[str]:
        """All radar sensor IDs in the sequence"""
        raise NotImplementedError

    @property
    def pose_graph(self) -> PoseGraphInterpolator:
        """The pose graph representing all static and dynamic transformations in the sequence"""
        raise NotImplementedError

    def get_camera_sensor(self, sensor_id: str) -> CameraSensorProtocol:
        """Returns an image camera sensor instance for a given sensor id (of :attr:`camera_ids`; raises KeyError for
        other ids, also of video cameras, which are read with :meth:`get_video_camera_sensor` /
        :meth:`get_any_camera_sensor`)"""
        raise NotImplementedError

    def get_video_camera_sensor(self, sensor_id: str) -> VideoCameraSensorProtocol:
        """Returns a video camera sensor instance for a given sensor id (of :attr:`video_camera_ids`; raises KeyError
        for other ids, also of image cameras, which are read with :meth:`get_camera_sensor` /
        :meth:`get_any_camera_sensor`)"""
        raise NotImplementedError

    def get_any_camera_sensor(self, sensor_id: str) -> AnyCameraSensorProtocol:
        """Returns a camera sensor instance of any kind for a given sensor id (of :attr:`any_camera_ids`): an image
        camera sensor (:class:`CameraSensorProtocol`) or a video camera sensor (:class:`VideoCameraSensorProtocol`)"""
        raise NotImplementedError

    def get_lidar_sensor(self, sensor_id: str) -> LidarSensorProtocol:
        """Returns a lidar sensor instance for a given sensor id"""
        raise NotImplementedError

    def get_radar_sensor(self, sensor_id: str) -> RadarSensorProtocol:
        """Returns a radar sensor instance for a given sensor id"""
        raise NotImplementedError

    def get_cuboid_track_observations(
        self, timestamp_interval_us: Optional[HalfClosedInterval] = None
    ) -> Generator[CuboidTrackObservation]:
        """Returns all available cuboid track observations in the sequence.

        Args:
            timestamp_interval_us: If provided, only observations whose ``timestamp_us``
                falls within this half-closed interval ``[start, stop)`` are returned.
                When ``None`` (default), all observations are returned.
        """
        raise NotImplementedError

    @property
    def point_clouds_ids(self) -> List[str]:
        """All native point-clouds source IDs in the sequence"""
        raise NotImplementedError

    def get_point_clouds_source(self, source_id: str, *, return_index: int = 0) -> PointCloudsSourceProtocol:
        """Returns a point-clouds source for a given source id.

        For native point-clouds sources, ``return_index`` is ignored.
        For lidar/radar-adapted sources, ``return_index`` selects the ray-bundle return.
        """
        raise NotImplementedError

    @property
    def camera_labels_ids(self) -> List[str]:
        """List of all camera label instance IDs."""
        raise NotImplementedError

    def get_camera_labels(self, camera_label_id: str) -> CameraLabelsProtocol:
        """Get a camera label instance by instance ID."""
        raise NotImplementedError

    def query_camera_labels(
        self,
        camera_id: str,
        label_type: Optional[LabelType] = None,
        label_category: Optional[LabelCategory] = None,
    ) -> Sequence[CameraLabelsProtocol]:
        """Query camera label instances matching filters.

        Parameters
        ----------
        camera_id
            Camera ID to match.
        label_type
            If provided, only return sources with this exact label type.
        label_category
            If provided, only return sources whose label type category matches.
        """
        raise NotImplementedError


@runtime_checkable
class SensorProtocol(Protocol):
    """SensorProtocol provides unified access to a relevant subset of common NCore sensor data APIs"""

    _pose_graph: PoseGraphInterpolator

    @property
    def sensor_id(self) -> str:
        """The ID of the sensor"""
        raise NotImplementedError

    @property
    def frames_count(self) -> int:
        """The number of frames associated with the sensor"""
        raise NotImplementedError

    @property
    def frames_timestamps_us(self) -> npt.NDArray[np.uint64]:
        """The start/end timestamps of the frames associated with the sensor [(N,2) array]"""
        raise NotImplementedError

    def get_frames_timestamps_us(self, frame_timepoint: FrameTimepoint = FrameTimepoint.END) -> npt.NDArray[np.uint64]:
        """Returns the timestamps of all frames at the specified frame-relative timepoint (start or end) [shape (N,)]"""

        return self.frames_timestamps_us[:, frame_timepoint.value]

    ## Poses API (uses pose-graph exclusively)
    @property
    def pose_graph(self) -> PoseGraphInterpolator:
        """Access the sensor-associated pose graph (usually the sequence-wide one, unless overwritten)"""
        return self._pose_graph

    def set_pose_graph(self, pose_graph: PoseGraphInterpolator) -> None:
        """Assigns a new pose graph to the sensor instance (e.g., to overwrite / use a sensor-exclusive pose graph)"""
        self._pose_graph = pose_graph

    ## Convenience pose accessors for common sensor transforms
    def get_T_sensor_rig(self, rig_node: str = "rig") -> Optional[npt.NDArray[np.floating]]:
        """Return static extrinsic transformation from sensor to named rig coordinate frame.

        Returns the 4x4 homogeneous transformation matrix T_sensor_rig that transforms
        points from the sensor coordinate frame to the rig coordinate frame.

        ``rig_node`` defaults to ``"rig"``, the well-known name of the rig frame in NCore pose graphs; pass another
        node name for sequences that name their rig frame differently. For transformations to other frames, or
        time-dependent ones, use :meth:`get_frames_T_source_sensor` / :meth:`get_frames_T_source_target` directly.

        Args:
            rig_node: Name of the rig coordinate frame (default: "rig")

        Returns:
            4x4 transformation matrix if the static transformation exists, None otherwise
        """
        try:
            return self._pose_graph.evaluate_poses(
                source_node=self.sensor_id,
                target_node=rig_node,
                timestamps_us=np.empty((), dtype=np.uint64),
            )
        except KeyError:
            return None

    # Generic relative pose evaluation
    def get_frames_T_source_sensor(
        self,
        source_node: str,
        frame_indices: Union[int, npt.NDArray[np.integer]],
        frame_timepoint: Optional[FrameTimepoint] = FrameTimepoint.END,
    ) -> npt.NDArray[np.floating]:
        """Evaluates relative sensor-relative poses at timestamps inferred from frame indices.

        Computes transformation matrices T_source_sensor that transform points from the
        source coordinate frame to the sensor coordinate frame at specified frame times.

        Args:
            source_node: Name of the source coordinate frame
            frame_indices: Individual index or array of frame indices at which to evaluate poses
            frame_timepoint: Frame-relative timepoint (START or END). If None, returns both

        Returns:
            Transformation matrices with shape [frame_indices-shape,2,4,4] if frame_timepoint
            is None (both start and end poses), else [frame_indices-shape,4,4] (single timepoint)
        """

        return self.get_frames_T_source_target(
            source_node=source_node,
            target_node=self.sensor_id,
            frame_indices=frame_indices,
            frame_timepoint=frame_timepoint,
        )

    def get_frames_T_sensor_target(
        self,
        target_node: str,
        frame_indices: Union[int, npt.NDArray[np.integer]],
        frame_timepoint: Optional[FrameTimepoint] = FrameTimepoint.END,
    ) -> npt.NDArray[np.floating]:
        """Evaluates relative poses of the sensor at timestamps inferred from frame indices.

        Computes transformation matrices T_sensor_target that transform points from the
        sensor coordinate frame to the target coordinate frame at specified frame times.

        Args:
            target_node: Name of the target coordinate frame
            frame_indices: Individual index or array of frame indices at which to evaluate poses
            frame_timepoint: Frame-relative timepoint (START or END). If None, returns both

        Returns:
            Transformation matrices with shape [frame_indices-shape,2,4,4] if frame_timepoint
            is None (both start and end poses), else [frame_indices-shape,4,4] (single timepoint)
        """

        return self.get_frames_T_source_target(
            source_node=self.sensor_id,
            target_node=target_node,
            frame_indices=frame_indices,
            frame_timepoint=frame_timepoint,
        )

    def get_frames_T_source_target(
        self,
        source_node: str,
        target_node: str,
        frame_indices: Union[int, npt.NDArray[np.integer]],
        frame_timepoint: Optional[FrameTimepoint] = FrameTimepoint.END,
    ) -> npt.NDArray[np.floating]:
        """Evaluates relative poses at timestamps inferred from frame indices.

        Computes transformation matrices T_source_target that transform points from the
        source coordinate frame to the target coordinate frame at specified frame times.

        Args:
            source_node: Name of the source coordinate frame (defaults to sensor_id if None)
            target_node: Name of the target coordinate frame
            frame_indices: Individual index or array of frame indices at which to evaluate poses
            frame_timepoint: Frame-relative timepoint (START or END). If None, returns both

        Returns:
            Transformation matrices with shape [frame_indices-shape,2,4,4] if frame_timepoint
            is None (both start and end poses), else [frame_indices-shape,4,4] (single timepoint)
        """

        if isinstance(frame_indices, int):
            frame_indices = np.array(frame_indices, dtype=np.int64)

        if frame_timepoint is None:
            # Return start and end poses at given frame indices
            timestamps_us = self.frames_timestamps_us[frame_indices, :]
        else:
            timestamps_us = self.frames_timestamps_us[frame_indices, frame_timepoint.value]

        return self.pose_graph.evaluate_poses(
            source_node,
            target_node,
            timestamps_us=timestamps_us,
        )

    ## Generic per-frame data
    def get_frame_generic_data_names(self, frame_index: int) -> List[str]:
        """List of all generic frame-data names"""
        raise NotImplementedError

    def has_frame_generic_data(self, frame_index: int, name: str) -> bool:
        """Signals if named generic frame-data exists"""
        raise NotImplementedError

    def get_frame_generic_data(self, frame_index: int, name: str) -> npt.NDArray[Any]:
        """Returns generic frame-data for a specific frame and name"""
        raise NotImplementedError

    def get_frame_generic_meta_data(self, frame_index: int) -> JsonDocument:
        """Returns generic frame meta-data for a specific frame"""
        raise NotImplementedError

    ## Helper
    def get_frame_index_range(
        self,
        start_frame_index: Optional[int] = None,
        stop_frame_index: Optional[int] = None,
        step_frame_index: Optional[int] = None,
    ) -> range:
        """Returns a (potentially empty) range of frame indices following start:stop:step slice conventions,
        defaulting to full frame index range for absent range bound specifiers
        """

        return range(*slice(start_frame_index, stop_frame_index, step_frame_index).indices(self.frames_count))

    def get_frame_timestamp_us(self, frame_index: int, frame_timepoint: FrameTimepoint = FrameTimepoint.END) -> int:
        """Returns the timestamp of a specific frame at the specified relative frame timepoint (start or end)"""

        return int(self.frames_timestamps_us[frame_index, frame_timepoint.value])

    def get_closest_frame_index(self, timestamp_us: int, relative_frame_time: float = 1.0) -> int:
        """Given a timestamp, returns the frame index of the closest frame based on the specified relative frame time-point (0.0 ~= start-of-frames / 1.0 ~= end-of-frames)"""

        if not 0.0 <= relative_frame_time <= 1.0:
            raise ValueError(f"relative_frame_time must be in [0, 1], got {relative_frame_time}")

        # Special cases: avoid computation for boundary values
        if relative_frame_time == 0.0:
            target_timestamps_us = self.frames_timestamps_us[:, 0]
        elif relative_frame_time == 1.0:
            target_timestamps_us = self.frames_timestamps_us[:, 1]
        else:
            target_timestamps_us = (
                self.frames_timestamps_us[:, 0]
                + relative_frame_time * (self.frames_timestamps_us[:, 1] - self.frames_timestamps_us[:, 0])
            ).astype(np.uint64)

        return closest_index_sorted(target_timestamps_us, timestamp_us)


@runtime_checkable
class AnyCameraSensorProtocol(SensorProtocol, Protocol):
    """AnyCameraSensorProtocol provides unified access to the camera sensor APIs common to all camera kinds: the
    intrinsic model, masks, and decoded images (see :class:`CameraSensorProtocol` for the encoded images of image
    cameras, :class:`VideoCameraSensorProtocol` for the encoded video clips of video cameras).

    Decoded images (:class:`~ncore.data.camera_codecs.DecodedImage`) are uint8 arrays of shape ``[H, W, C]`` in the
    memory of the device of their decoder (CPU memory for the built-in image decoder), exchanged via DLPack: consume
    them without copies with any array library, e.g., via ``torch.from_dlpack(image)``, or convert images in CPU memory
    with ``image.to_numpy()`` / ``image.to_pil_image()``. Images of video cameras are copies owned by the caller
    (callers may modify them in place); images of the built-in image decoder are read-only (see
    :class:`~ncore.data.camera_codecs.DecodedImage`).
    """

    @property
    def model_parameters(self) -> CameraModelParameters:
        """Returns parameters specific to the camera's intrinsic model"""
        raise NotImplementedError

    def get_masks(self, *, decoders: Optional[CameraDecoders] = None) -> Dict[str, DecodedImage]:
        """Returns all available named camera masks: their stored values, decoded (e.g., palette indices or 0 / 1
        of bilevel masks as uint8 arrays ``[H, W, 1]``; see :class:`~ncore.data.camera_codecs.ImageValuesDecoder`).

        Args:
            decoders: The decoders to decode the masks with: the first image decoder implementing
                :class:`~ncore.data.camera_codecs.ImageValuesDecoder` and supporting the masks' encoding decodes them
                (None, or no image decoders: the default decoders, see
                :func:`ncore.data.camera_codecs.set_default_decoders`). Raises LookupError if none of them does, and
                ValueError for masks stored in formats unsupported by NCore.
        """
        raise NotImplementedError

    @deprecated(
        deprecation_message("AnyCameraSensorProtocol.get_mask_images()", "get_masks() / to_pil_image()"),
        category=NCoreDeprecationWarning,
    )
    def get_mask_images(self) -> Dict[str, PILImage.Image]:
        """Returns all available named camera mask images (deprecated: use :meth:`get_masks` and ``to_pil_image()``).

        This default implementation converts the masks' values to PIL images (e.g., palette masks to grayscale images of
        their indices, without their palettes), unlike the V4 sensors' implementation, which returns the mask images as
        stored (as ncore 20.1).
        """
        return {name: mask.to_pil_image() for name, mask in self.get_masks().items()}

    def get_decoded_image(self, frame_index: int, *, decoders: Optional[CameraDecoders] = None) -> DecodedImage:
        """Returns the image of the frame decoded to a uint8 array of shape ``[H, W, C]`` in the memory of the decoder's
        device.

        Args:
            frame_index: Index of the frame
            decoders: The decoders to decode the image with, by camera kind: the first decoder of the camera's kind
                (``"image"`` for image cameras, ``"video"`` for video cameras; decoders of other kinds are ignored)
                supporting the encoding of its images decodes them (None, or a missing kind: the default decoders,
                see :func:`ncore.data.camera_codecs.set_default_decoders`). Raises LookupError if none of them
                supports the encoding.
        """
        raise NotImplementedError

    def get_decoded_images(
        self, frame_indices: Sequence[int], *, decoders: Optional[CameraDecoders] = None
    ) -> List[DecodedImage]:
        """Returns the images of frames decoded to uint8 arrays of shape ``[H, W, C]`` in the memory of the decoder's
        device, in the order of the frame indices (decoders may decode multiple images more efficiently than single
        images).

        Args:
            frame_indices: Indices of the frames
            decoders: The decoders to decode the images with, by camera kind (see :meth:`get_decoded_image`)
        """
        raise NotImplementedError


@runtime_checkable
class _EncodedImageDataHandleBaseProtocol(Protocol):
    """The reads of the (deprecated) handles of encoded image data: the base of
    :class:`CameraSensorProtocol.EncodedImageDataHandleProtocol` and
    :class:`AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol`"""

    @deprecated(
        deprecation_message("EncodedImageHandle.get_data()", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    def get_data(self) -> EncodedImageData:  # ty: ignore[deprecated]
        """Loads the referenced encoded image data to memory (deprecated: use
        :meth:`CameraSensorProtocol.get_encoded_image`)"""
        raise NotImplementedError


@runtime_checkable
class CameraSensorProtocol(AnyCameraSensorProtocol, Protocol):
    """CameraSensorProtocol provides unified access to a relevant subset of common NCore camera sensor APIs of image
    cameras (storing each frame as an encoded image)"""

    @property
    def image_encoding(self) -> ImageEncoding:
        """Returns the encoding of the images of the camera (constant per camera).

        Raises ValueError for cameras without frames, and for images of formats unsupported by NCore (e.g., "ppm" of
        earlier conversions; such cameras are still accessible, e.g., for their timestamps and masks).
        """
        raise NotImplementedError

    def get_encoded_image(self, frame_index: int) -> EncodedImage:
        """Returns the frame's encoded image"""
        raise NotImplementedError

    # Deprecated APIs (wrapping the APIs above)

    @runtime_checkable
    @deprecated(
        deprecation_message("EncodedImageHandle / EncodedImageDataHandleProtocol", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    class EncodedImageDataHandleProtocol(_EncodedImageDataHandleBaseProtocol, Protocol):
        """References encoded image data without loading it.

        Deprecated: pass the sensor and the frame index instead, and read with
        :meth:`CameraSensorProtocol.get_encoded_image` / :meth:`AnyCameraSensorProtocol.get_decoded_image`.
        """

    @deprecated(
        deprecation_message("CameraSensorProtocol.get_frame_handle()", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    def get_frame_handle(self, frame_index: int) -> EncodedImageDataHandleProtocol:  # ty: ignore[deprecated]
        """Returns a handle of the frame's encoded image data.

        Deprecated: pass the sensor and the frame index instead, and read with :meth:`get_encoded_image` (or
        :meth:`get_decoded_image`).
        """
        return _FrameImageHandle(self, frame_index)

    @deprecated(
        deprecation_message("CameraSensorProtocol.get_frame_data()", "get_encoded_image()"),
        category=NCoreDeprecationWarning,
    )
    def get_frame_data(self, frame_index: int) -> EncodedImageData:  # ty: ignore[deprecated]
        """Returns the frame's encoded image data (deprecated: use :meth:`get_encoded_image`)"""
        return _encoded_image_data(self.get_encoded_image(frame_index))

    @deprecated(
        deprecation_message("CameraSensorProtocol.get_frame_image()", "get_decoded_image().to_pil_image()"),
        category=NCoreDeprecationWarning,
    )
    def get_frame_image(self, frame_index: int) -> PILImage.Image:
        """Returns the frame's decoded image, decoded by the default image decoders (deprecated: use
        ``get_decoded_image(frame_index).to_pil_image()``, see :class:`~ncore.data.camera_codecs.DecodedImage`)"""
        return self.get_decoded_image(frame_index).to_pil_image()

    @deprecated(
        deprecation_message("CameraSensorProtocol.get_frame_image_array()", "get_decoded_image().to_numpy()"),
        category=NCoreDeprecationWarning,
    )
    def get_frame_image_array(self, frame_index: int) -> npt.NDArray[np.uint8]:
        """Returns the frame's decoded image as array [H, W, C], decoded by the default image decoders (grayscale images
        with C = 1) (deprecated: use ``get_decoded_image(frame_index).to_numpy()``, see
        :class:`~ncore.data.camera_codecs.DecodedImage`)"""
        return self.get_decoded_image(frame_index).to_numpy()


#: References encoded image data without loading it (e.g., file-based, container-based, memory-based): an alias of
#: :class:`CameraSensorProtocol.EncodedImageDataHandleProtocol` (deprecated: pass the sensor and the frame index
#: instead, and read with :meth:`CameraSensorProtocol.get_encoded_image` /
#: :meth:`AnyCameraSensorProtocol.get_decoded_image`)
EncodedImageHandle = CameraSensorProtocol.EncodedImageDataHandleProtocol  # ty: ignore[deprecated]


async def _mask_images_async(masks: Coroutine[Any, Any, Dict[str, DecodedImage]]) -> Dict[str, PILImage.Image]:
    """Returns masks read asynchronously as PIL images (of the deprecated mask image reads)"""
    return {name: mask.to_pil_image() for name, mask in (await masks).items()}


def _encoded_image_data(image: EncodedImage) -> EncodedImageData:  # ty: ignore[deprecated]
    """Returns an encoded image as (deprecated) encoded image data, of the image's codec name"""
    return EncodedImageData._create(image.data, image.encoding.codec.value)  # ty: ignore[deprecated]


async def _encoded_image_data_async(
    image: Coroutine[Any, Any, EncodedImage],
) -> EncodedImageData:  # ty: ignore[deprecated]
    """Returns an encoded image read asynchronously as (deprecated) encoded image data"""
    return _encoded_image_data(await image)


class _FrameImageHandle:
    """The handle of the encoded image of a camera frame (of the deprecated
    :meth:`CameraSensorProtocol.get_frame_handle`), reading it via :meth:`CameraSensorProtocol.get_encoded_image`"""

    def __init__(self, sensor: CameraSensorProtocol, frame_index: int) -> None:
        self._sensor = sensor
        self._frame_index = frame_index

    @deprecated(
        deprecation_message("EncodedImageHandle.get_data()", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    def get_data(self) -> EncodedImageData:  # ty: ignore[deprecated]
        """Loads the referenced encoded image data to memory (deprecated)"""
        return _encoded_image_data(self._sensor.get_encoded_image(self._frame_index))


@runtime_checkable
class VideoCameraSensorProtocol(AnyCameraSensorProtocol, Protocol):
    """VideoCameraSensorProtocol provides access to the camera sensor APIs of video cameras (storing the images of their
    frames as the compressed video of the camera's recording): their encoded video clips, and the images of their frames
    decoded GOP-wise (see
    :class:`AnyCameraSensorProtocol` for the decoded images, decoded with the ``"video"`` decoders of
    :class:`~ncore.data.camera_codecs.CameraDecoders`)"""

    @property
    def video_encoding(self) -> VideoEncoding:
        """Returns the encoding of the camera's video (constant per camera)"""
        raise NotImplementedError

    def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        """Returns the encoded video clips decoding the images of the given frames: runs of whole GOPs decodable on
        their own (frames sharing GOPs share their clip, see :class:`ncore.data.camera_codecs.EncodedVideoClip`)"""
        raise NotImplementedError


@runtime_checkable
class RayBundleSensorProtocol(SensorProtocol, Protocol):
    """RayBundleSensorProtocol provides unified access to a relevant subset of common NCore ray-bundle sensor APIs"""

    def get_frame_ray_bundle_count(self, frame_index: int) -> int:
        """Returns the number of rays for a specific frame without decoding it.

        Args:
            frame_index: Index of the frame

        Returns:
            Number of rays for a specific frame
        """
        raise NotImplementedError

    def get_frame_ray_bundle_direction(self, frame_index: int) -> npt.NDArray[np.float32]:
        """Returns the per-ray directions for the ray-bundle for a specific frame.

        Args:
            frame_index: Index of the frame
        Returns:
            Array of per-ray directions [N,3]
        """
        raise NotImplementedError

    def get_frame_ray_bundle_timestamp_us(self, frame_index: int) -> npt.NDArray[np.uint64]:
        """Returns the per-ray timestamps for the ray-bundle for a specific frame.

        Args:
            frame_index: Index of the frame
        Returns:
            Array of per-ray timestamps [N,]
        """
        raise NotImplementedError

    def get_frame_ray_bundle_return_count(self, frame_index: int) -> int:
        """Returns the number of different ray returns for a specific frame without decoding it.

        Args:
            frame_index: Index of the frame

        Returns:
            Number of ray returns for a specific frame
        """
        raise NotImplementedError

    def get_frame_ray_bundle_return_distance_m(
        self, frame_index: int, return_index: int = 0
    ) -> npt.NDArray[np.float32]:
        """Returns the per-ray measured metric distances for the ray bundle returns of a specific frame.

        Args:
            frame_index: Index of the frame
            return_index: Index of the ray bundle return to retrieve (for multi-return sensors)

        Returns:
            Array of per-ray metric distances [N,]
        """
        raise NotImplementedError

    def get_frame_ray_bundle_return_valid_mask(self, frame_index: int, return_index: int = 0) -> npt.NDArray[np.bool_]:
        """Returns the per-ray valid mask for the ray bundle returns of a specific frame.

        Args:
            frame_index: Index of the frame
            return_index: Index of the ray bundle return to retrieve (for multi-return sensors)

        Returns:
            Array of per-ray return valid masks [N]
        """
        raise NotImplementedError

    @dataclass
    class FramePointCloud:
        """Container for point cloud data with optional motion compensation"""

        #: Whether coordinates are relative to sensor frame at end-of-frame time (True) or sensor frame at point-time
        #: (False)
        motion_compensation: bool
        #: Motion-compensated ray segment start points [N,3], or None if not requested
        xyz_m_start: Optional[npt.NDArray[np.floating]]
        #: Motion-compensated ray segment end points [N,3]
        xyz_m_end: npt.NDArray[np.floating]
        #: Per-ray timestamps [N] read for the motion compensation, or None if not read (e.g., without motion
        #: compensation)
        timestamp_us: Optional[npt.NDArray[np.uint64]] = None

    def get_frame_point_cloud(
        self,
        frame_index: int,
        motion_compensation: bool,
        with_start_points: bool,
        return_index: int = 0,
    ) -> FramePointCloud:
        """Returns a frame-point cloud motion-compensated or non-motion-compensated for a specific frame.

        Args:
            frame_index: Index of the frame to retrieve
            motion_compensation: If True, returns points in sensor frame at end-of-frame time.
                If False, returns points in sensor frame at point-time
            with_start_points: If True, include ray segment start points
            return_index: Index of the point cloud return to retrieve (for multi-return sensors)

        Returns:
            FramePointCloud containing the point cloud data with requested motion compensation
        """
        raise NotImplementedError


@runtime_checkable
class LidarSensorProtocol(RayBundleSensorProtocol, Protocol):
    """LidarSensorProtocol provides unified access to a relevant subset of common NCore lidar sensor APIs"""

    @property
    def model_parameters(self) -> Optional[LidarModelParameters]:
        """Returns parameters specific to the lidar's intrinsic model (optional as not mandatory)"""
        raise NotImplementedError

    def get_frame_ray_bundle_model_element(self, frame_index: int) -> Optional[npt.NDArray[np.uint16]]:
        """Returns the per-ray model elements for a ray bundle for a specific frame, if available.

        Args:
            frame_index: Index of the frame
        Returns:
            Array of per-ray model elements [N,] or None if not available
        """
        raise NotImplementedError

    def get_frame_ray_bundle_return_intensity(self, frame_index: int, return_index: int = 0) -> npt.NDArray[np.float32]:
        """Returns the per-ray measured intensities for a ray bundle return for a specific frame.

        Args:
            frame_index: Index of the frame
            return_index: Index of the ray bundle return to retrieve (for multi-return sensors)

        Returns:
            Array of per-ray intensities [N,]
        """
        raise NotImplementedError


@runtime_checkable
class RadarSensorProtocol(RayBundleSensorProtocol, Protocol):
    """RadarSensorProtocol provides unified access to a relevant subset of common NCore radar sensor APIs"""

    ...


@runtime_checkable
class PointCloudsSourceProtocol(Protocol):
    """Uniform access to point clouds from any source (native component, lidar, or radar).

    A point-clouds source exposes an indexed sequence of :class:`PointCloud` snapshots,
    each with its own reference frame and timestamp.  Per-pc generic data and metadata
    are available alongside the typed :class:`PointCloud` attributes.
    """

    @property
    def point_clouds_source_id(self) -> str:
        """Unique identifier of this point-clouds source."""
        raise NotImplementedError

    @property
    def pcs_count(self) -> int:
        """Total number of point-cloud snapshots in this source."""
        raise NotImplementedError

    @property
    def pc_timestamps_us(self) -> npt.NDArray[np.uint64]:
        """Snapshot timestamps in microseconds, shape ``(pcs_count,)``."""
        raise NotImplementedError

    def get_pc(self, pc_index: int) -> PointCloud:
        """Return the point cloud at *pc_index* as an immutable :class:`PointCloud` instance.

        Schema-declared attributes are available via :meth:`PointCloud.get_attribute`.
        """
        raise NotImplementedError

    def get_pc_generic_data_names(self, pc_index: int) -> List[str]:
        """Return the names of all generic data arrays stored for the given point cloud."""
        raise NotImplementedError

    def has_pc_generic_data(self, pc_index: int, name: str) -> bool:
        """Check whether a named generic data array exists for the given point cloud."""
        raise NotImplementedError

    def get_pc_generic_data(self, pc_index: int, name: str) -> npt.NDArray:
        """Return a generic data array by name for the given point cloud.

        Unlike :class:`PointCloud` attributes, generic data arrays are not necessarily
        per-point and do not participate in coordinate-frame transforms.
        """
        raise NotImplementedError

    def get_pc_generic_meta_data(self, pc_index: int) -> JsonDocument:
        """Returns generic point cloud meta-data for a specific point-cloud."""
        raise NotImplementedError

    def get_pc_index_range(
        self,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        step: Optional[int] = None,
    ) -> range:
        """Return a range of pc indices following ``start:stop:step`` slice conventions.

        Absent bounds default to the full ``[0, pcs_count)`` range.
        """

        return range(*slice(start, stop, step).indices(self.pcs_count))


class RayBundleSensorPointCloudsSourceAdapter:
    """Adapts a :class:`RayBundleSensorProtocol` (lidar or radar) into :class:`PointCloudsSourceProtocol`.

    Each sensor *frame* maps to one point cloud.  Per-point sensor data (timestamps,
    valid mask, and -- for lidar -- intensity and model element) are exposed as lazy
    :class:`PointCloud.Attribute` instances.  Sensor-level ``generic_data`` is forwarded
    through :meth:`get_pc_generic_data`.

    Additionally, generic_data entries listed in ``promote_generic_data`` are
    **auto-promoted** to :class:`PointCloud.Attribute` instances when their name
    matches (case-insensitive).  By default, ``"rgb"`` with shape ``(N, 3)``
    is promoted.  Shape validation happens lazily on first access (ValueError for
    mismatching shapes).

    The ``timestamp_us`` attribute holds the per-ray timestamps read for the motion
    compensation of the point cloud (if the sensor returns them, see
    :attr:`RayBundleSensorProtocol.FramePointCloud.timestamp_us`), other attributes
    are loaded lazily, synchronously, on first access.

    Args:
        sensor: The ray-bundle sensor to adapt.
        return_index: Which ray-bundle return to use for multi-return sensors.
        promote_generic_data: Generic-data entries to auto-promote to
            :class:`PointCloud.Attribute`.  Defaults to :data:`DEFAULT_GENERIC_DATA_PROMOTIONS`.
    """

    @dataclass(frozen=True)
    class GenericDataPromotion:
        """Shape suffix and transform type for a promoted ``generic_data`` frame entry.

        Used as the *value* in the ``promote_generic_data`` dict whose *keys*
        are the normalised (lowercase) attribute names.  Shape validation
        ``(N,) + shape_suffix`` happens lazily on first attribute access.
        """

        shape_suffix: Tuple[int, ...]
        transform_type: PointCloud.AttributeTransformType = PointCloud.AttributeTransformType.INVARIANT

    DEFAULT_GENERIC_DATA_PROMOTIONS: Dict[str, GenericDataPromotion] = {
        "rgb": GenericDataPromotion(shape_suffix=(3,)),
    }

    def __init__(
        self,
        sensor: RayBundleSensorProtocol,
        *,
        return_index: int = 0,
        promote_generic_data: Dict[str, GenericDataPromotion] = DEFAULT_GENERIC_DATA_PROMOTIONS,
    ) -> None:
        self._sensor = sensor
        self._return_index = return_index
        # Normalise keys to lowercase for case-insensitive matching
        self._promote_generic_data = {k.lower(): v for k, v in promote_generic_data.items()}

    # -- PointCloudsSourceProtocol properties -----------------------------------

    @property
    def point_clouds_source_id(self) -> str:
        return self._sensor.sensor_id

    @property
    def pcs_count(self) -> int:
        return self._sensor.frames_count

    @property
    def pc_timestamps_us(self) -> "npt.NDArray[np.uint64]":
        return self._sensor.frames_timestamps_us[:, FrameTimepoint.END.value]

    # -- PointCloudsSourceProtocol methods --------------------------------------

    def get_pc(self, pc_index: int) -> PointCloud:
        sensor = self._sensor

        # xyz from motion-compensated point cloud
        frame_pc = sensor.get_frame_point_cloud(
            pc_index,
            motion_compensation=True,
            with_start_points=False,
            return_index=self._return_index,
        )
        model_element = (
            sensor.get_frame_ray_bundle_model_element(pc_index) if isinstance(sensor, LidarSensorProtocol) else None
        )
        return self._point_cloud(pc_index, frame_pc, model_element)

    def _point_cloud(
        self,
        pc_index: int,
        frame_pc: RayBundleSensorProtocol.FramePointCloud,
        model_element: Optional[npt.NDArray[np.uint16]],
    ) -> PointCloud:
        """The point cloud of a sensor frame from its (motion-compensated) frame point cloud and its model elements
        (if any), with lazily loaded attributes (shared by the synchronous and asynchronous reads)"""
        sensor = self._sensor
        return_index = self._return_index

        # Build lazy attributes
        attributes: Dict[str, PointCloud.Attribute] = {}

        # timestamp_us: per-ray timestamps (INVARIANT), the ones read for the motion compensation if available
        def _load_timestamp_us(
            s: RayBundleSensorProtocol = sensor,
            i: int = pc_index,
            read: Optional["npt.NDArray[np.uint64]"] = frame_pc.timestamp_us,
        ) -> "npt.NDArray":
            return s.get_frame_ray_bundle_timestamp_us(i) if read is None else read

        attributes["timestamp_us"] = PointCloud.Attribute(
            loader=_load_timestamp_us,
            transform_type=PointCloud.AttributeTransformType.INVARIANT,
        )

        # valid_mask -- per-ray valid mask for the selected return (INVARIANT)
        def _load_valid_mask(
            s: RayBundleSensorProtocol = sensor,
            i: int = pc_index,
            ri: int = return_index,
        ) -> "npt.NDArray":
            return s.get_frame_ray_bundle_return_valid_mask(i, ri)

        attributes["valid_mask"] = PointCloud.Attribute(
            loader=_load_valid_mask,
            transform_type=PointCloud.AttributeTransformType.INVARIANT,
        )

        # Lidar-specific attributes (determined at runtime)
        if isinstance(sensor, LidarSensorProtocol):
            lidar = cast(LidarSensorProtocol, sensor)

            # intensity -- per-ray intensity for the selected return (INVARIANT)
            def _load_intensity(
                s: LidarSensorProtocol = lidar,
                i: int = pc_index,
                ri: int = return_index,
            ) -> "npt.NDArray":
                return s.get_frame_ray_bundle_return_intensity(i, ri)

            attributes["intensity"] = PointCloud.Attribute(
                loader=_load_intensity,
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
            )

            # model_element -- per-ray model element, only if present (INVARIANT)
            if model_element is not None:
                captured_model_element: "npt.NDArray" = model_element

                def _load_model_element(c: "npt.NDArray" = captured_model_element) -> "npt.NDArray":
                    return c

                attributes["model_element"] = PointCloud.Attribute(
                    loader=_load_model_element,
                    transform_type=PointCloud.AttributeTransformType.INVARIANT,
                )

        # Auto-promote matching generic_data entries to PointCloud attributes
        N = frame_pc.xyz_m_end.shape[0]
        for gd_name in sensor.get_frame_generic_data_names(pc_index):
            gd_name_normalized = gd_name.lower()
            promotion = self._promote_generic_data.get(gd_name_normalized)
            if promotion is not None and gd_name_normalized not in attributes:
                promo_suffix = promotion.shape_suffix
                promo_tt = promotion.transform_type

                def _load_promoted(
                    s: RayBundleSensorProtocol = sensor,
                    i: int = pc_index,
                    n: str = gd_name,
                    expected_n: int = N,
                    suffix: Tuple[int, ...] = promo_suffix,
                ) -> "npt.NDArray":
                    arr = s.get_frame_generic_data(i, n)
                    expected_shape = (expected_n,) + suffix
                    if arr.shape != expected_shape:
                        raise ValueError(f"Promoted generic_data '{n}' shape {arr.shape} != expected {expected_shape}")
                    return arr

                attributes[gd_name_normalized] = PointCloud.Attribute(
                    loader=_load_promoted,
                    transform_type=promo_tt,
                )

        # Reference frame: sensor coordinate frame at end-of-frame time
        ref_frame_timestamp_us = int(sensor.frames_timestamps_us[pc_index, FrameTimepoint.END.value])

        return PointCloud(
            _xyz=frame_pc.xyz_m_end,
            reference_frame_id=sensor.sensor_id,
            reference_frame_timestamp_us=ref_frame_timestamp_us,
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
            _attributes=attributes,
        )

    def get_pc_generic_data_names(self, pc_index: int) -> List[str]:
        return self._sensor.get_frame_generic_data_names(pc_index)

    def has_pc_generic_data(self, pc_index: int, name: str) -> bool:
        return self._sensor.has_frame_generic_data(pc_index, name)

    def get_pc_generic_data(self, pc_index: int, name: str) -> "npt.NDArray":
        return self._sensor.get_frame_generic_data(pc_index, name)

    def get_pc_generic_meta_data(self, pc_index: int) -> JsonDocument:
        return self._sensor.get_frame_generic_meta_data(pc_index)

    def get_pc_index_range(
        self,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        step: Optional[int] = None,
    ) -> range:
        return range(*slice(start, stop, step).indices(self.pcs_count))


class AsyncRayBundleSensorPointCloudsSourceAdapter(RayBundleSensorPointCloudsSourceAdapter):
    """Adapts an :class:`AsyncRayBundleSensorProtocol` (lidar or radar) into :class:`AsyncPointCloudsSourceProtocol`
    (see :class:`RayBundleSensorPointCloudsSourceAdapter`), reading point clouds asynchronously.

    The protocol is declared after this class (the asynchronous protocols are defined at the end of the module), so
    conformance is structural.
    """

    def __init__(
        self,
        sensor: AsyncRayBundleSensorProtocol,
        *,
        return_index: int = 0,
        promote_generic_data: Dict[
            str, RayBundleSensorPointCloudsSourceAdapter.GenericDataPromotion
        ] = RayBundleSensorPointCloudsSourceAdapter.DEFAULT_GENERIC_DATA_PROMOTIONS,
    ) -> None:
        super().__init__(sensor, return_index=return_index, promote_generic_data=promote_generic_data)
        self._async_sensor = sensor

    async def get_pc_async(self, pc_index: int) -> PointCloud:
        """Returns the point cloud of a sensor frame with its points (and model elements) read asynchronously (see
        :class:`RayBundleSensorPointCloudsSourceAdapter` for its attributes: lazily loaded ones are read
        synchronously on access)"""
        sensor = self._async_sensor

        async def no_model_element() -> None:
            return None

        frame_pc, model_element = await asyncio.gather(
            sensor.get_frame_point_cloud_async(
                pc_index,
                motion_compensation=True,
                with_start_points=False,
                return_index=self._return_index,
            ),
            sensor.get_frame_ray_bundle_model_element_async(pc_index)
            if isinstance(sensor, AsyncLidarSensorProtocol)
            else no_model_element(),
        )
        return self._point_cloud(pc_index, frame_pc, model_element)

    async def get_pc_generic_data_async(self, pc_index: int, name: str) -> "npt.NDArray":
        return await self._async_sensor.get_frame_generic_data_async(pc_index, name)


@runtime_checkable
class CameraLabelsProtocol(Protocol):
    """Protocol for accessing camera-associated image labels.

    Each instance provides labels of one type for one camera, with independently-managed timestamps.
    """

    @property
    def label_descriptor(self) -> CameraLabelDescriptor:
        """Descriptor of this label instance."""
        raise NotImplementedError

    @property
    def labels_count(self) -> int:
        """Number of stored labels."""
        raise NotImplementedError

    @property
    def label_timestamps_us(self) -> npt.NDArray[np.uint64]:
        """Timestamps of all stored labels, sorted ascending."""
        raise NotImplementedError

    @property
    def labels_generic_meta_data(self) -> JsonDocument:
        """Generic metadata associated with all labels."""
        raise NotImplementedError

    @runtime_checkable
    class CameraLabelHandleProtocol(Protocol):
        """Protocol for a single camera label at a specific timestamp.

        Returned by :meth:`CameraLabelsProtocol.get_label` and provides deferred
        access to the label data and metadata.
        """

        @property
        def timestamp_us(self) -> int:
            """Timestamp of this label in microseconds (usually associated with the camera end-of-frame timestamp)."""
            raise NotImplementedError

        @property
        def generic_meta_data(self) -> JsonDocument:
            """Per-label generic metadata."""
            raise NotImplementedError

        def get_data(self, *, decoders: Optional[CameraDecoders] = None) -> npt.NDArray[Any]:
            """Load and return the label data as a numpy array (of the dtype of the label schema).

            Args:
                decoders: The decoders to decode the stored values of image-encoded labels with: the first image
                    decoder implementing :class:`~ncore.data.camera_codecs.ImageValuesDecoder` and supporting the
                    label's encoding decodes it (None, or no image decoders: the default decoders, see
                    :func:`ncore.data.camera_codecs.set_default_decoders`). Raises LookupError if none of them does.
                    Unused for raw labels.
            """
            raise NotImplementedError

        def get_encoded_data(self) -> Optional[bytes]:
            """Return raw encoded bytes for IMAGE_ENCODED labels, or None for RAW labels."""
            raise NotImplementedError

    def get_label(self, timestamp_us: int) -> CameraLabelHandleProtocol:
        """Return a lazy handle to the label data at the given timestamp."""
        raise NotImplementedError


# Asynchronous protocols
#
# Each asynchronous protocol extends its synchronous protocol: it provides the complete synchronous API (meta-data,
# poses, timestamps, synchronous reads) plus asynchronous variants (``*_async``) of the methods reading data from
# storage. Accessors returning other protocol types are narrowed to the asynchronous protocols, so a single
# ``AsyncSequenceLoaderProtocol`` reference gives access to all sensors' asynchronous reads. Loaders without
# asynchronous reads only implement the synchronous protocols.
#
# Asynchronous decoded reads decode without blocking the event loop (e.g., on a worker thread).


@runtime_checkable
class AsyncSensorProtocol(SensorProtocol, Protocol):
    """A sensor with asynchronous reads of its data (see :class:`SensorProtocol` for the synchronous API)"""

    async def get_frame_generic_data_async(self, frame_index: int, name: str) -> npt.NDArray[Any]:
        """Returns generic frame-data for a specific frame and name, read asynchronously"""
        raise NotImplementedError


@runtime_checkable
class AsyncAnyCameraSensorProtocol(AsyncSensorProtocol, AnyCameraSensorProtocol, Protocol):
    """A camera sensor of any kind with asynchronous reads of its data (see :class:`AnyCameraSensorProtocol` for the
    synchronous API)"""

    async def get_masks_async(self, *, decoders: Optional[CameraDecoders] = None) -> Dict[str, DecodedImage]:
        """Returns all available named camera masks as :meth:`AnyCameraSensorProtocol.get_masks`, read asynchronously
        (concurrently) and decoded without blocking the event loop"""
        raise NotImplementedError

    @deprecated(
        deprecation_message("AsyncAnyCameraSensorProtocol.get_mask_images_async()", "get_masks_async()"),
        category=NCoreDeprecationWarning,
    )
    def get_mask_images_async(self) -> Coroutine[Any, Any, Dict[str, PILImage.Image]]:
        """Returns all available named camera mask images, read asynchronously (deprecated: use
        :meth:`get_masks_async` and ``to_pil_image()``; warns when called, not when awaited)"""
        return _mask_images_async(self.get_masks_async())

    async def get_decoded_image_async(
        self, frame_index: int, *, decoders: Optional[CameraDecoders] = None
    ) -> DecodedImage:
        """Returns the image of the frame decoded as :meth:`AnyCameraSensorProtocol.get_decoded_image`, read
        asynchronously and decoded without blocking the event loop"""
        raise NotImplementedError

    async def get_decoded_images_async(
        self, frame_indices: Sequence[int], *, decoders: Optional[CameraDecoders] = None
    ) -> List[DecodedImage]:
        """Returns the images of frames decoded as :meth:`AnyCameraSensorProtocol.get_decoded_images`, read
        asynchronously (concurrently) and decoded without blocking the event loop"""
        raise NotImplementedError


@runtime_checkable
class AsyncCameraSensorProtocol(AsyncAnyCameraSensorProtocol, CameraSensorProtocol, Protocol):
    """A camera sensor with asynchronous reads of its data (see :class:`CameraSensorProtocol` for the synchronous
    API)"""

    async def get_encoded_image_async(self, frame_index: int) -> EncodedImage:
        """Returns the frame's encoded image, read asynchronously"""
        raise NotImplementedError

    # Deprecated APIs (wrapping the APIs above)

    # (derived from the base of the synchronous handle protocol, not from the deprecated protocol itself: subclasses of
    # deprecated classes warn when defined, and runtime checks of protocols derived from deprecated protocols fail; it
    # still is a structural subtype of the synchronous handle protocol, which type checkers check nominally here)
    @runtime_checkable
    @deprecated(
        deprecation_message("AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    class EncodedImageDataHandleProtocol(  # ty: ignore[incompatible-attribute-override]
        _EncodedImageDataHandleBaseProtocol, Protocol
    ):
        """References encoded image data without loading it (synchronously or asynchronously).

        Deprecated: pass the sensor and the frame index instead, and read with
        :meth:`AsyncCameraSensorProtocol.get_encoded_image_async` /
        :meth:`AsyncAnyCameraSensorProtocol.get_decoded_image_async`.
        """

        @deprecated(
            deprecation_message("EncodedImageHandle.get_data_async()", _FRAME_HANDLE_REPLACEMENT),
            category=NCoreDeprecationWarning,
        )
        def get_data_async(self) -> Coroutine[Any, Any, EncodedImageData]:  # ty: ignore[deprecated]
            """Loads the referenced encoded image data to memory asynchronously (deprecated: use
            :meth:`AsyncCameraSensorProtocol.get_encoded_image_async`)"""
            raise NotImplementedError

    @deprecated(
        deprecation_message("CameraSensorProtocol.get_frame_handle()", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    def get_frame_handle(
        self,
        frame_index: int,
    ) -> AsyncCameraSensorProtocol.EncodedImageDataHandleProtocol:  # ty: ignore[deprecated]
        """Returns a handle of the frame's encoded image data (loadable synchronously or asynchronously).

        Deprecated: pass the sensor and the frame index instead, and read with :meth:`get_encoded_image` /
        :meth:`get_encoded_image_async` (or :meth:`get_decoded_image` / :meth:`get_decoded_image_async`).
        """
        return _AsyncFrameImageHandle(self, frame_index)

    @deprecated(
        deprecation_message("AsyncCameraSensorProtocol.get_frame_data_async()", "get_encoded_image_async()"),
        category=NCoreDeprecationWarning,
    )
    def get_frame_data_async(self, frame_index: int) -> Coroutine[Any, Any, EncodedImageData]:  # ty: ignore[deprecated]
        """Returns the frame's encoded image data, read asynchronously (deprecated: use
        :meth:`get_encoded_image_async`; warns when called, not when awaited, so the warning points at the caller)"""
        return _encoded_image_data_async(self.get_encoded_image_async(frame_index))


class _AsyncFrameImageHandle(_FrameImageHandle):
    """The handle of the encoded image of a camera frame (of the deprecated
    :meth:`AsyncCameraSensorProtocol.get_frame_handle`), loadable synchronously or asynchronously"""

    def __init__(self, sensor: AsyncCameraSensorProtocol, frame_index: int) -> None:
        super().__init__(sensor, frame_index)
        self._async_sensor = sensor

    @deprecated(
        deprecation_message("EncodedImageHandle.get_data_async()", _FRAME_HANDLE_REPLACEMENT),
        category=NCoreDeprecationWarning,
    )
    def get_data_async(self) -> Coroutine[Any, Any, EncodedImageData]:  # ty: ignore[deprecated]
        """Loads the referenced encoded image data to memory asynchronously (deprecated; warns when called, not when
        awaited)"""
        return _encoded_image_data_async(self._async_sensor.get_encoded_image_async(self._frame_index))


@runtime_checkable
class AsyncVideoCameraSensorProtocol(AsyncAnyCameraSensorProtocol, VideoCameraSensorProtocol, Protocol):
    """A video camera sensor with asynchronous reads of its data (see :class:`VideoCameraSensorProtocol` for the
    synchronous API)"""

    async def get_encoded_video_clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        """Returns the encoded video clips decoding the images of the given frames, read asynchronously"""
        raise NotImplementedError


@runtime_checkable
class AsyncRayBundleSensorProtocol(AsyncSensorProtocol, RayBundleSensorProtocol, Protocol):
    """A ray-bundle sensor with asynchronous reads of its data (see :class:`RayBundleSensorProtocol` for the
    synchronous API)"""

    async def get_frame_ray_bundle_direction_async(self, frame_index: int) -> npt.NDArray[np.float32]:
        """Returns the per-ray directions for the ray-bundle for a specific frame [N,3], read asynchronously"""
        raise NotImplementedError

    async def get_frame_ray_bundle_timestamp_us_async(self, frame_index: int) -> npt.NDArray[np.uint64]:
        """Returns the per-ray timestamps for the ray-bundle for a specific frame [N,], read asynchronously"""
        raise NotImplementedError

    async def get_frame_ray_bundle_return_distance_m_async(
        self, frame_index: int, return_index: int = 0
    ) -> npt.NDArray[np.float32]:
        """Returns the per-ray measured metric distances for the ray bundle returns of a specific frame [N,], read
        asynchronously"""
        raise NotImplementedError

    async def get_frame_ray_bundle_return_valid_mask_async(
        self, frame_index: int, return_index: int = 0
    ) -> npt.NDArray[np.bool_]:
        """Returns the per-ray valid mask for the ray bundle returns of a specific frame [N], read asynchronously"""
        raise NotImplementedError

    async def get_frame_point_cloud_async(
        self,
        frame_index: int,
        motion_compensation: bool,
        with_start_points: bool,
        return_index: int = 0,
    ) -> RayBundleSensorProtocol.FramePointCloud:
        """Returns a frame point cloud like :meth:`RayBundleSensorProtocol.get_frame_point_cloud`, with its data read
        asynchronously (concurrently)"""
        raise NotImplementedError


@runtime_checkable
class AsyncLidarSensorProtocol(AsyncRayBundleSensorProtocol, LidarSensorProtocol, Protocol):
    """A lidar sensor with asynchronous reads of its data (see :class:`LidarSensorProtocol` for the synchronous API)"""

    async def get_frame_ray_bundle_model_element_async(self, frame_index: int) -> Optional[npt.NDArray[np.uint16]]:
        """Returns the per-ray model elements for a ray bundle for a specific frame [N,] (None if not available), read
        asynchronously"""
        raise NotImplementedError

    async def get_frame_ray_bundle_return_intensity_async(
        self, frame_index: int, return_index: int = 0
    ) -> npt.NDArray[np.float32]:
        """Returns the per-ray measured intensities for a ray bundle return for a specific frame [N,], read
        asynchronously"""
        raise NotImplementedError


@runtime_checkable
class AsyncRadarSensorProtocol(AsyncRayBundleSensorProtocol, RadarSensorProtocol, Protocol):
    """A radar sensor with asynchronous reads of its data (see :class:`RadarSensorProtocol` for the synchronous API)"""

    ...


@runtime_checkable
class AsyncPointCloudsSourceProtocol(PointCloudsSourceProtocol, Protocol):
    """A point-clouds source with asynchronous reads of its data (see :class:`PointCloudsSourceProtocol` for the
    synchronous API)"""

    async def get_pc_async(self, pc_index: int) -> PointCloud:
        """Returns the point cloud at *pc_index* like :meth:`PointCloudsSourceProtocol.get_pc`, with its points read
        asynchronously (attributes are loaded lazily, as for :meth:`PointCloudsSourceProtocol.get_pc`: their loads on
        access are synchronous reads)"""
        raise NotImplementedError

    async def get_pc_generic_data_async(self, pc_index: int, name: str) -> npt.NDArray:
        """Returns a generic data array by name for the given point cloud, read asynchronously"""
        raise NotImplementedError


@runtime_checkable
class AsyncCameraLabelsProtocol(CameraLabelsProtocol, Protocol):
    """Camera labels with asynchronous reads of their data (see :class:`CameraLabelsProtocol` for the synchronous
    API)"""

    @runtime_checkable
    class CameraLabelHandleProtocol(CameraLabelsProtocol.CameraLabelHandleProtocol, Protocol):
        """A single camera label at a specific timestamp, loadable synchronously or asynchronously"""

        async def get_data_async(self, *, decoders: Optional[CameraDecoders] = None) -> npt.NDArray[Any]:
            """Loads and returns the label data as a numpy array, read asynchronously (see
            :meth:`CameraLabelsProtocol.CameraLabelHandleProtocol.get_data`)"""
            raise NotImplementedError

        async def get_encoded_data_async(self) -> Optional[bytes]:
            """Returns raw encoded bytes for IMAGE_ENCODED labels (None for RAW labels), read asynchronously"""
            raise NotImplementedError

    def get_label(self, timestamp_us: int) -> AsyncCameraLabelsProtocol.CameraLabelHandleProtocol:
        """Return a lazy handle to the label data at the given timestamp (loadable synchronously or asynchronously)"""
        raise NotImplementedError


@runtime_checkable
class AsyncSequenceLoaderProtocol(SequenceLoaderProtocol, Protocol):
    """A sequence loader whose sensors, point-clouds sources and camera labels support asynchronous reads of their data
    (see :class:`SequenceLoaderProtocol` for the synchronous API).

    Example:

    .. code-block:: python

        async def load_frames(loader: AsyncSequenceLoaderProtocol, camera_id: str, frame_indices: List[int]):
            camera = loader.get_camera_sensor(camera_id)
            return await camera.get_decoded_images_async(frame_indices)
    """

    def get_camera_sensor(self, sensor_id: str) -> AsyncCameraSensorProtocol:
        """Returns an image camera sensor instance (with asynchronous reads) for a given sensor id"""
        raise NotImplementedError

    def get_video_camera_sensor(self, sensor_id: str) -> AsyncVideoCameraSensorProtocol:
        """Returns a video camera sensor instance (with asynchronous reads) for a given sensor id"""
        raise NotImplementedError

    def get_any_camera_sensor(self, sensor_id: str) -> AsyncAnyCameraSensorProtocol:
        """Returns a camera sensor instance of any kind (with asynchronous reads) for a given sensor id"""
        raise NotImplementedError

    def get_lidar_sensor(self, sensor_id: str) -> AsyncLidarSensorProtocol:
        """Returns a lidar sensor instance (with asynchronous reads) for a given sensor id"""
        raise NotImplementedError

    def get_radar_sensor(self, sensor_id: str) -> AsyncRadarSensorProtocol:
        """Returns a radar sensor instance (with asynchronous reads) for a given sensor id"""
        raise NotImplementedError

    def get_point_clouds_source(self, source_id: str, *, return_index: int = 0) -> AsyncPointCloudsSourceProtocol:
        """Returns a point-clouds source (with asynchronous reads) for a given source id (see
        :meth:`SequenceLoaderProtocol.get_point_clouds_source`)"""
        raise NotImplementedError

    def get_camera_labels(self, camera_label_id: str) -> AsyncCameraLabelsProtocol:
        """Get a camera label instance (with asynchronous reads) by instance ID."""
        raise NotImplementedError

    def query_camera_labels(
        self,
        camera_id: str,
        label_type: Optional[LabelType] = None,
        label_category: Optional[LabelCategory] = None,
    ) -> Sequence[AsyncCameraLabelsProtocol]:
        """Query camera label instances (with asynchronous reads) matching filters (see
        :meth:`SequenceLoaderProtocol.query_camera_labels`)"""
        raise NotImplementedError
