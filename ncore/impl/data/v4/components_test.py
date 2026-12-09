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

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import io
import tempfile
import threading
import types
import typing
import unittest
import warnings

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast
from unittest import mock

import numpy as np
import PIL.Image as PILImage

from parameterized import parameterized, parameterized_class
from scipy.spatial.transform import Rotation as R
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import unpack_optional
from ncore.impl.data import nodes, stores
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding, ImageValuesDecoder
from ncore.impl.data.deprecation import NCoreDeprecationWarning
from ncore.impl.data.itar import IndexedTarArchive
from ncore.impl.data.json_types import JsonDocument
from ncore.impl.data.nodes import BloscCompression
from ncore.impl.data.testing_fs import RemoteFileSystem
from ncore.impl.data.types import (
    BBox3,
    BivariateWindshieldModelParameters,
    CameraLabelDescriptor,
    CuboidTrackObservation,
    Device,
    DLPackArray,
    LabelCategory,
    LabelEncoding,
    LabelSchema,
    LabelSource,
    LabelType,
    LabelUnit,
    OpenCVFisheyeCameraModelParameters,
    PointCloud,
    QuantizationParams,
    ReferencePolynomial,
    RowOffsetStructuredSpinningLidarModelParameters,
    ShutterType,
)
from ncore.impl.data.v4.components import (
    CameraLabelsComponent,
    CameraSensorComponent,
    ComponentReader,
    ComponentWriter,
    CuboidsComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    MasksComponent,
    PointCloudsComponent,
    PosesComponent,
    RadarSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


def _record_store_reads(store_type: Literal["itar", "directory"], read_keys: List[str]) -> mock._patch:
    """Patch the record reads of the store type to append each read key to `read_keys`."""
    if store_type == "itar":
        getitem = IndexedTarArchive.read

        def recording_getitem(archive: IndexedTarArchive, key: str) -> bytes:
            read_keys.append(key)
            return getitem(archive, key)

        return mock.patch.object(IndexedTarArchive, "read", recording_getitem)

    # (the zarr-python store of directories: zarr-python 2's DirectoryStore is a synchronous mapping, zarr-python 3's
    # LocalStore reads asynchronously)
    store_cls: Any = type(stores.ZarrStoreAdapter.directory(tempfile.gettempdir()).zarr)
    if hasattr(store_cls, "__getitem__"):
        directory_getitem = store_cls.__getitem__

        def recording_directory_getitem(store: Any, key: str) -> Any:
            read_keys.append(key)
            return directory_getitem(store, key)

        return mock.patch.object(store_cls, "__getitem__", recording_directory_getitem)

    get = store_cls.get

    async def recording_get(store: Any, key: str, *args: Any, **kwargs: Any) -> Any:
        read_keys.append(key)
        return await get(store, key, *args, **kwargs)

    return mock.patch.object(store_cls, "get", recording_get)


#: Store types and zarr formats of the component tests (zarr formats unsupported by the installed zarr-python version are
#: skipped)
STORE_TYPES_AND_ZARR_FORMATS = [
    (store_type, zarr_format)
    for store_type in ("itar", "directory")
    for zarr_format in typing.get_args(nodes.ZarrFormat)
]


def _require_zarr_format(test: unittest.TestCase, zarr_format: nodes.ZarrFormat) -> None:
    if zarr_format not in nodes.SUPPORTED_ZARR_FORMATS:
        test.skipTest(f"zarr format v{zarr_format} requires zarr-python 3")


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestData4Reload(unittest.TestCase):
    """Test to verify functionality of V4 data writer + loader"""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        # Make printed errors more representable numerically
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

    @parameterized.expand(
        [
            (False, None),
            (True, None),
            (True, 0),  # uncached nodes
            (True, 1),  # nodes evicted on most accesses
        ]
    )
    def test_reload(self, open_consolidated: bool, node_cache_size: Optional[int]):
        """Test to make sure serialized data is faithfully reloaded"""

        tempdir = tempfile.TemporaryDirectory()

        ## Create reference sequence
        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(ref_sequence_id := "some-sequence-name"),
            sequence_id=ref_sequence_id,
            sequence_timestamp_interval_us=(
                ref_sequence_timestamp_interval_us := HalfClosedInterval(int(0 * 1e6), int(1 * 1e6) + 1)
            ),
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data=cast(JsonDocument, ref_generic_sequence_meta_data := {"some": 1, "key": 1.2}),
        )

        # Store pose / extrinsics
        T_world_world_global = np.eye(4, dtype=np.float64)

        T_rig_worlds = np.stack(
            [
                np.block(
                    [
                        [R.from_euler("xyz", [0, 1, 2], degrees=True).as_matrix(), np.array([1, 2, 3]).reshape((3, 1))],
                        [np.array([0, 0, 0, 1])],
                    ]
                ),
                np.block(
                    [
                        [
                            R.from_euler("xyz", [0, 1.1, 2.2], degrees=True).as_matrix(),
                            np.array([1.1, 2.2, 3.3]).reshape((3, 1)),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ]
                ),
                np.block(
                    [
                        [
                            R.from_euler("xyz", [0, 1.2, 2.3], degrees=True).as_matrix(),
                            np.array([1.2, 2.5, 3.4]).reshape((3, 1)),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ]
                ),
            ]
        )
        T_rig_world_timestamps_us = np.linspace(
            ref_sequence_timestamp_interval_us.start,
            ref_sequence_timestamp_interval_us.stop - 1,
            num=len(T_rig_worlds),
            dtype=np.uint64,
        )

        coverate_pose_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "throwaway_poses_type",
            group_name=None,  # use default component group
        )
        with self.assertRaisesRegex(ValueError, "the last timestamp .* is before the sequence end time"):
            coverate_pose_writer.store_dynamic_pose(
                source_frame_id="rig",
                target_frame_id="world",
                poses=T_rig_worlds[: len(T_rig_worlds) - 1],
                timestamps_us=T_rig_world_timestamps_us[: len(T_rig_worlds) - 1],  # insufficient coverage
            )
        coverate_pose_writer.store_dynamic_pose(
            source_frame_id="some",
            target_frame_id="coordinate",
            poses=T_rig_worlds[: len(T_rig_worlds) - 1],
            timestamps_us=T_rig_world_timestamps_us[: len(T_rig_worlds) - 1],
            require_sequence_time_coverage=False,
        )
        with self.assertRaisesRegex(ValueError, "the first timestamp .* is after the sequence start time"):
            coverate_pose_writer.store_dynamic_pose(
                source_frame_id="rig",
                target_frame_id="world",
                poses=T_rig_worlds[1:],
                timestamps_us=T_rig_world_timestamps_us[1:],  # insufficient coverage
            )
        coverate_pose_writer.store_dynamic_pose(
            source_frame_id="other",
            target_frame_id="frame",
            poses=T_rig_worlds[1:],
            timestamps_us=T_rig_world_timestamps_us[1:],
            require_sequence_time_coverage=False,
        )

        store_writer.register_component_writer(
            PosesComponent.Writer,
            ref_poses_id := "some_poses_type",
            group_name=None,  # use default component group
            generic_meta_data=cast(JsonDocument, ref_pose_generic_meta_data := {"some": "thing"}),
        ).store_dynamic_pose(
            source_frame_id="rig",
            target_frame_id="world",
            poses=(ref_T_rig_worlds := T_rig_worlds),
            timestamps_us=(ref_T_rig_world_timestamps_us := T_rig_world_timestamps_us),
        ).store_static_pose(
            source_frame_id="world",
            target_frame_id="world_global",
            pose=(ref_T_world_world_global := T_world_world_global),
        ).store_static_pose(
            source_frame_id=(ref_camera_id := "ref_camera_id"),
            target_frame_id="rig",
            pose=(
                ref_camera_T_sensor_rig := np.block(
                    [
                        [
                            R.from_euler("xyz", [1, 1, 3], degrees=True).as_matrix(),
                            np.array([2, 1, -1]).reshape((3, 1)),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ],
                ).astype(np.float32)
            ),
        ).store_static_pose(
            source_frame_id=(ref_lidar_id := "some-lidar-sensor-name"),
            target_frame_id="rig",
            pose=(
                ref_lidar_T_sensor_rig := np.block(
                    [
                        [
                            R.from_euler("xyz", [2, 1, 3], degrees=True).as_matrix(),
                            np.array([3, 1, -1]).reshape((3, 1)),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ]
                ).astype(np.float32)
            ),
        ).store_static_pose(
            source_frame_id=(ref_radar_id := "some-radar-sensor-name"),
            target_frame_id="rig",
            pose=(
                ref_radar_T_sensor_rig := np.block(
                    [
                        [
                            R.from_euler("xyz", [2, 2, 3], degrees=True).as_matrix(),
                            np.array([3, 2, -1]).reshape((3, 1)),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ]
                ).astype(np.float32)
            ),
        )

        # Store intrinsics
        intrinsic_writer = store_writer.register_component_writer(
            IntrinsicsComponent.Writer, ref_intrinsics_id := "default", "intrinsics"
        )

        intrinsic_writer.store_camera_intrinsics(
            ref_camera_id,
            ref_camera_intrinsics := OpenCVFisheyeCameraModelParameters(
                resolution=np.array([3840, 2160], dtype=np.uint64),
                shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
                principal_point=np.array([1928.184506, 1083.862789], dtype=np.float32),
                focal_length=np.array(
                    [
                        1913.76478,
                        1913.99708,
                    ],
                    dtype=np.float32,
                ),
                radial_coeffs=np.array(
                    [
                        -0.030093122,
                        -0.005103817,
                        -0.000849622,
                        0.001079542,
                    ],
                    dtype=np.float32,
                ),
                max_angle=np.deg2rad(140 / 2),
                external_distortion_parameters=BivariateWindshieldModelParameters(
                    reference_poly=ReferencePolynomial.FORWARD,
                    horizontal_poly=np.array(
                        [
                            -0.000475919834570959,
                            0.99944007396698,
                            0.000166745347087272,
                            0.000205887947231531,
                            0.0055195577442646,
                            0.000861024134792387,
                        ],
                        dtype=np.float32,
                    ),
                    vertical_poly=np.array(
                        [
                            0.00152770057320595,
                            -0.000532537756953388,
                            -5.65027039556298e-05,
                            -4.02410341848736e-06,
                            0.000608163303695619,
                            1.0094313621521,
                            -0.00125278066843748,
                            0.00823396816849709,
                            -0.000293767458060756,
                            0.0185473654419184,
                            -0.003074218519032,
                            0.00599765172228217,
                            0.0172030478715897,
                            -0.00364979170262814,
                            0.0069147446192801,
                        ],
                        dtype=np.float32,
                    ),
                    horizontal_poly_inverse=np.array(
                        [
                            0.0004770369,
                            1.0005774,
                            -0.00016896478,
                            -0.00020207358,
                            -0.0054899976,
                            -0.0008536868,
                        ],
                        dtype=np.float32,
                    ),
                    vertical_poly_inverse=np.array(
                        [
                            -0.0015191488,
                            0.00052959577,
                            7.882431e-05,
                            -6.966009e-06,
                            -0.00059701066,
                            0.9906775,
                            0.00116782,
                            -0.007893825,
                            0.00026140467,
                            -0.017767625,
                            0.0027627628,
                            -0.00544897,
                            -0.015480865,
                            0.0033684247,
                            -0.0057964055,
                        ],
                        dtype=np.float32,
                    ),
                ),
            ),
        )

        intrinsic_writer.store_lidar_intrinsics(
            ref_lidar_id,
            ref_lidar_intrinsics := RowOffsetStructuredSpinningLidarModelParameters(
                spinning_frequency_hz=10.0,
                spinning_direction="ccw",
                n_rows=128,
                n_columns=3600,
                row_elevations_rad=np.linspace(0.2511354088783264, -0.4364195466041565, 128, dtype=np.float32),
                column_azimuths_rad=np.linspace(-3.141576051712036, 3.141592502593994, 3600, dtype=np.float32),
                row_azimuth_offsets_rad=np.linspace(0.0, 0.0, 128, dtype=np.float32),
            ),
        )

        # Store camera masks
        masks_writer = store_writer.register_component_writer(
            MasksComponent.Writer,
            ref_masks_id := "default",
            "masks",
            ref_masks_generic_meta_data := {"some-meta-data": np.random.default_rng().random((3, 2)).tolist()},
        )

        masks_writer.store_camera_masks(
            ref_camera_id,
            {
                (ref_camera_mask_name := "default"): (
                    ref_camera_mask_image := PILImage.fromarray(
                        np.random.default_rng().random((3840, 2160)) > 0.5
                    ).resize((480, 270))
                )
            },
        )

        # Store camera data
        camera_writer = store_writer.register_component_writer(
            CameraSensorComponent.Writer,
            ref_camera_id,
            "cameras",
            ref_camera_generic_meta_data := {"some-meta-data": np.random.default_rng().random((3, 2)).tolist()},
        )

        with io.BytesIO() as buffer:
            PILImage.fromarray(np.random.default_rng().integers(0, 256, (640, 480, 3), dtype=np.uint8)).save(
                buffer, format="png", optimize=True, quality=91
            )

            camera_writer.store_frame(
                image=EncodedImage((ref_image_binary0 := buffer.getvalue()), "png"),
                frame_timestamps_us=(ref_camera_timestamps_us0 := np.array([0 * 1e6, 0.1 * 1e6], dtype=np.uint64)),
                generic_data=(ref_camera_generic_data0 := {"some-frame-data": np.random.default_rng().random((6, 2))}),
                generic_meta_data=(
                    ref_camera_generic_metadata0 := cast(
                        JsonDocument, {"some-frame-meta-data": {"something": 1, "else": 2}}
                    )
                ),
            )

        with io.BytesIO() as buffer:
            PILImage.fromarray(np.random.default_rng().integers(0, 256, (640, 480, 3), dtype=np.uint8)).save(
                buffer, format="png", optimize=True, quality=91
            )

            camera_writer.store_frame(
                image=EncodedImage((ref_image_binary1 := buffer.getvalue()), "png"),
                frame_timestamps_us=(ref_camera_timestamps_us1 := np.array([0.1 * 1e6, 0.2 * 1e6], dtype=np.uint64)),
                generic_data=(ref_camera_generic_data1 := {"some-frame-data": np.random.default_rng().random((6, 2))}),
                generic_meta_data=(
                    ref_camera_generic_metadata1 := cast(
                        JsonDocument, {"some-more-frame-meta-data": {"even": True, "more": None}}
                    )
                ),
            )

        # Store lidar data
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            ref_lidar_id,
            "lidars",
            ref_lidar_generic_meta_data := {"some-lidar-meta-data": np.random.default_rng().random((3, 2)).tolist()},
        )

        def normalize_points(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            norms = np.linalg.norm(vectors, axis=1)
            return vectors / norms[:, np.newaxis], norms

        ref_lidar_direction0, lidar_distance_m0 = normalize_points(
            np.random.default_rng().random((5, 3)).astype(np.float32) + 0.1
        )

        lidar_writer.store_frame(
            ref_lidar_direction0,
            ref_lidar_timestamp_us0 := np.linspace(0 * 1e6, 0.5 * 1e6, num=5, dtype=np.uint64),
            ref_lidar_model_element0 := np.arange(5 * 2, dtype=np.uint16).reshape((5, 2)),
            ref_lidar_distance_m0 := lidar_distance_m0[np.newaxis, :],
            ref_lidar_intensity0 := np.random.default_rng().random((1, 5)).astype(np.float32),
            ref_lidar_timestamps_us0 := np.array([0 * 1e6, 0.5 * 1e6], dtype=np.uint64),
            ref_lidar_generic_data0 := {"some-other-frame-data": np.random.default_rng().random((6, 2))},
            ref_lidar_generic_metadata0 := cast(JsonDocument, {"some-more-meta-data": {"yes": None, "no": True}}),
        )

        ref_lidar_valid_mask0 = np.ones((1, 5), dtype=bool)

        ref_lidar_direction_1, lidar_distance_m1 = normalize_points(
            np.random.default_rng().random((8, 3)).astype(np.float32) + 0.1
        )

        abscent_mask = np.stack(
            # first return all valid
            (
                np.zeros((8), dtype=bool),
                # some of the second return consistently invalid
                np.random.default_rng().random((8)) > 0.25,
            )
        )
        ref_lidar_distance_m1 = np.stack((lidar_distance_m1, lidar_distance_m1 + 0.1))
        ref_lidar_distance_m1[abscent_mask] = np.nan
        ref_lidar_intensity1 = np.random.default_rng().random((2, 8)).astype(np.float32)
        ref_lidar_intensity1[abscent_mask] = np.nan

        ref_lidar_valid_mask1 = ~abscent_mask

        lidar_writer.store_frame(
            ref_lidar_direction_1,
            ref_lidar_timestamp_us1 := np.linspace(0.5 * 1e6, 1 * 1e6, num=8, dtype=np.uint64),
            None,
            ref_lidar_distance_m1,
            ref_lidar_intensity1,
            ref_lidar_timestamps_us1 := np.array([0.5 * 1e6, 1 * 1e6], dtype=np.uint64),
            ref_lidar_generic_data1 := {"some-other-frame-data": np.random.default_rng().random((2, 2))},
            ref_lidar_generic_metadata1 := cast(JsonDocument, {"even-more-meta-data": {"yesno": None}}),
        )

        # Store radar data
        radar_writer = store_writer.register_component_writer(
            RadarSensorComponent.Writer,
            ref_radar_id,
            "special-radars",
            ref_radar_generic_meta_data := {"some-radar-meta-data": np.random.default_rng().random((3, 2)).tolist()},
        )

        ref_radar_direction_m0, radar_distance_m0 = normalize_points(
            np.random.default_rng().random((5, 3)).astype(np.float32) + 0.2
        )

        radar_writer.store_frame(
            ref_radar_direction_m0,
            ref_radar_timestamp_us0 := np.array([0.1 * 1e6] * 5, dtype=np.uint64),
            ref_radar_distance_m0 := radar_distance_m0[np.newaxis, :],
            ref_radar_timestamps_us0 := np.array([0.1 * 1e6, 0.1 * 1e6], dtype=np.uint64),
            ref_radar_generic_data0 := {"some-other-frame-data": np.random.default_rng().random((6, 2))},
            ref_radar_generic_metadata0 := cast(JsonDocument, {"some-more-meta-data": {"funny": "yes", "no": True}}),
        )

        ref_radar_direction_m1, radar_distance_m1 = normalize_points(
            np.random.default_rng().random((8, 3)).astype(np.float32) + 0.2
        )

        radar_writer.store_frame(
            ref_radar_direction_m1,
            ref_radar_timestamp_us1 := np.array([0.2 * 1e6] * 8, dtype=np.uint64),
            ref_radar_distance_m1 := np.stack((radar_distance_m1, radar_distance_m1 + 0.2)),
            ref_radar_timestamps_us1 := np.array([0.2 * 1e6, 0.2 * 1e6], dtype=np.uint64),
            ref_radar_generic_data1 := {"some-radar-frame-data": np.random.default_rng().random((6, 2))},
            ref_radar_generic_metadata1 := cast(JsonDocument, {"some-more-meta-data": {"funny": ":("}}),
        )

        ## Finalize writers up to here
        store_paths = store_writer.finalize()

        ## Simulated adding additional components by instantiating a new sequence writer from the existing meta-data
        store_writer = SequenceComponentGroupsWriter.from_reader(
            output_dir_path=store_writer._output_dir_path,
            store_base_name=store_writer._store_base_name,
            sequence_reader=SequenceComponentGroupsReader(store_paths, open_consolidated=open_consolidated),
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )

        # Store cuboids with the new writer
        cuboids_writer = store_writer.register_component_writer(
            CuboidsComponent.Writer,
            ref_cuboids_id := "default",
            "cuboids",
            ref_cuboids_generic_meta_data := cast(JsonDocument, {"track-set-meta-data": "some-value"}),
        )

        ref_observation = CuboidTrackObservation(
            track_id="track-1",
            class_id="car",
            timestamp_us=int(0.3 * 1e6),
            reference_frame_timestamp_us=int(0.5 * 1e6),
            bbox3=BBox3(
                centroid=(1.0, 2.0, 3.0),
                dim=(4.0, 2.0, 1.5),
                rot=(0.0, 0.0, 0.0),
            ),
            reference_frame_id=ref_lidar_id,
            source=LabelSource.AUTOLABEL,
            source_version="v0",
        )

        with self.assertRaisesRegex(ValueError, "observation timestamp .* not in the sequence time range"):
            cuboids_writer.store_observations(
                cuboid_observations=[
                    dataclasses.replace(ref_observation, timestamp_us=ref_sequence_timestamp_interval_us.stop + 10)
                ]
            )

        with self.assertRaisesRegex(ValueError, "reference frame timestamp .* not in the sequence time range"):
            cuboids_writer.store_observations(
                cuboid_observations=[
                    dataclasses.replace(
                        ref_observation, reference_frame_timestamp_us=ref_sequence_timestamp_interval_us.stop + 10
                    )
                ]
            )

        cuboids_writer.store_observations(
            cuboid_observations=(
                ref_cuboid_observations := [
                    ref_observation,
                    CuboidTrackObservation(
                        track_id="track-1",
                        class_id="car",
                        timestamp_us=int(0.4 * 1e6),
                        reference_frame_timestamp_us=int(1.0 * 1e6),
                        reference_frame_id=ref_lidar_id,
                        source=LabelSource.AUTOLABEL,
                        source_version="v0",
                        bbox3=BBox3(
                            centroid=(1.5, 2.5, 3.5),
                            dim=(4.0, 2.0, 1.5),
                            rot=(0.0, 0.0, 0.1),
                        ),
                    ),
                ]
            ),
        )

        ## Finalize additional writers
        store_paths += store_writer.finalize()

        ## Reload sequence and verify consistency
        store_reader = SequenceComponentGroupsReader(
            store_paths, open_consolidated=open_consolidated, node_cache_size=node_cache_size
        )

        # check sequence data
        self.assertEqual(store_reader.sequence_id, ref_sequence_id)
        self.assertEqual(store_reader.sequence_timestamp_interval_us, ref_sequence_timestamp_interval_us)
        self.assertEqual(store_reader.generic_meta_data, ref_generic_sequence_meta_data)

        # check rig pose / calibration data
        poses_readers = store_reader.open_component_readers(PosesComponent.Reader)

        self.assertEqual(len(poses_readers), 2)
        poses_reader = poses_readers[ref_poses_id]

        self.assertEqual(poses_reader.instance_name, ref_poses_id)
        self.assertEqual(poses_reader.generic_meta_data, ref_pose_generic_meta_data)

        self.assertTrue(np.all(poses_reader.get_static_pose("world", "world_global") == ref_T_world_world_global))

        T_rig_worlds, T_rig_world_timestamps_us = poses_reader.get_dynamic_pose("rig", "world")
        self.assertTrue(np.all(T_rig_worlds == ref_T_rig_worlds))
        self.assertTrue(np.all(T_rig_world_timestamps_us == ref_T_rig_world_timestamps_us))

        self.assertTrue(np.all(poses_reader.get_static_pose(ref_camera_id, "rig") == ref_camera_T_sensor_rig))
        self.assertTrue(np.all(poses_reader.get_static_pose(ref_lidar_id, "rig") == ref_lidar_T_sensor_rig))
        self.assertTrue(np.all(poses_reader.get_static_pose(ref_radar_id, "rig") == ref_radar_T_sensor_rig))

        with self.assertRaises(KeyError):
            poses_reader.get_static_pose("non-existing-sensor", "rig")

        with self.assertRaises(KeyError):
            poses_reader.get_dynamic_pose("non-existing-frame", "world")

        all_static_poses = dict(poses_reader.get_static_poses())
        self.assertIn(("world", "world_global"), all_static_poses)
        self.assertTrue(np.all(all_static_poses[("world", "world_global")] == ref_T_world_world_global))
        self.assertIn((ref_camera_id, "rig"), all_static_poses)
        self.assertTrue(np.all(all_static_poses[(ref_camera_id, "rig")] == ref_camera_T_sensor_rig))
        self.assertIn((ref_lidar_id, "rig"), all_static_poses)
        self.assertTrue(np.all(all_static_poses[(ref_lidar_id, "rig")] == ref_lidar_T_sensor_rig))
        self.assertIn((ref_radar_id, "rig"), all_static_poses)
        self.assertTrue(np.all(all_static_poses[(ref_radar_id, "rig")] == ref_radar_T_sensor_rig))

        all_dynamic_poses = dict(poses_reader.get_dynamic_poses())
        self.assertIn(("rig", "world"), all_dynamic_poses)
        dyn_poses, dyn_timestamps = all_dynamic_poses[("rig", "world")]
        self.assertTrue(np.all(dyn_poses == ref_T_rig_worlds))
        self.assertTrue(np.all(dyn_timestamps == ref_T_rig_world_timestamps_us))

        # check intrinsics data
        intrinsic_readers = store_reader.open_component_readers(IntrinsicsComponent.Reader)

        self.assertEqual(len(intrinsic_readers), 1)
        intrinsic_reader = intrinsic_readers[ref_intrinsics_id]

        self.assertEqual(
            (camera_model_parameters := intrinsic_reader.get_camera_model_parameters(ref_camera_id)).to_dict(),
            ref_camera_intrinsics.to_dict(),
        )
        self.assertIsInstance(camera_model_parameters, OpenCVFisheyeCameraModelParameters)
        self.assertIsInstance(
            camera_model_parameters.external_distortion_parameters, BivariateWindshieldModelParameters
        )

        self.assertEqual(
            (
                lidar_model_parameters := unpack_optional(intrinsic_reader.get_lidar_model_parameters(ref_lidar_id))
            ).to_dict(),
            ref_lidar_intrinsics.to_dict(),
        )
        self.assertIsInstance(lidar_model_parameters, RowOffsetStructuredSpinningLidarModelParameters)

        # check masks data
        masks_readers = store_reader.open_component_readers(MasksComponent.Reader)

        self.assertEqual(len(masks_readers), 1)
        masks_reader = masks_readers[ref_masks_id]

        self.assertEqual(masks_reader.instance_name, ref_masks_id)
        self.assertEqual(masks_reader.generic_meta_data, ref_masks_generic_meta_data)

        self.assertEqual(masks_reader.get_camera_mask_names(ref_camera_id), [ref_camera_mask_name])
        # (bilevel masks decode to their values as stored: 0 / 1 as uint8 [H, W, 1], as np.asarray of ncore 20.1)
        ref_camera_mask = np.asarray(ref_camera_mask_image).astype(np.uint8)[..., np.newaxis]
        mask = masks_reader.get_camera_mask(ref_camera_id, ref_camera_mask_name)
        np.testing.assert_array_equal(mask.to_numpy(), ref_camera_mask)
        for mask_name, mask in masks_reader.get_camera_masks(ref_camera_id):
            self.assertEqual(mask_name, ref_camera_mask_name)
            np.testing.assert_array_equal(mask.to_numpy(), ref_camera_mask)
        mask = asyncio.run(masks_reader.get_camera_mask_async(ref_camera_id, ref_camera_mask_name))
        np.testing.assert_array_equal(mask.to_numpy(), ref_camera_mask)

        # (the deprecated reads return PIL images, as stored)
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"get_camera_mask_image\(\).*get_camera_mask\(\)"):
            image = masks_reader.get_camera_mask_image(ref_camera_id, ref_camera_mask_name)  # ty: ignore[deprecated]
        self.assertEqual(image.tobytes(), ref_camera_mask_image.tobytes())
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"get_camera_mask_images\(\).*get_camera_masks\(\)"):
            images = dict(masks_reader.get_camera_mask_images(ref_camera_id))  # ty: ignore[deprecated]
        self.assertEqual(images[ref_camera_mask_name].tobytes(), ref_camera_mask_image.tobytes())
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"get_camera_mask_image_async\(\)"):
            read = masks_reader.get_camera_mask_image_async(  # ty: ignore[deprecated]
                ref_camera_id, ref_camera_mask_name
            )
        self.assertEqual(asyncio.run(read).tobytes(), ref_camera_mask_image.tobytes())

        # check camera data
        camera_readers = store_reader.open_component_readers(CameraSensorComponent.Reader)

        self.assertEqual(len(camera_readers), 1)
        camera_reader = camera_readers[ref_camera_id]

        self.assertEqual(camera_reader.instance_name, ref_camera_id)
        self.assertEqual(camera_reader.generic_meta_data, ref_camera_generic_meta_data)

        self.assertTrue(
            np.all(
                camera_reader.frames_timestamps_us == np.stack([ref_camera_timestamps_us0, ref_camera_timestamps_us1])
            )
        )

        with self.assertRaises(KeyError):
            camera_reader.get_frame_timestamps_us(1234)

        self.assertTrue(
            np.all(camera_reader.get_frame_timestamps_us(ref_camera_timestamps_us0[1]) == ref_camera_timestamps_us0)
        )
        self.assertTrue(
            np.all(camera_reader.get_frame_timestamps_us(ref_camera_timestamps_us1[1]) == ref_camera_timestamps_us1)
        )

        self.assertEqual(
            camera_reader.get_encoded_image(int(ref_camera_timestamps_us0[1])),
            EncodedImage(ref_image_binary0, ImageEncoding.Codec.PNG),
        )
        self.assertEqual(
            camera_reader.get_encoded_image(int(ref_camera_timestamps_us1[1])),
            EncodedImage(ref_image_binary1, ImageEncoding.Codec.PNG),
        )

        self.assertEqual(
            names := camera_reader.get_frame_generic_data_names(ref_camera_timestamps_us0[1]),
            list(ref_camera_generic_data0.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                camera_reader.get_frame_generic_data(ref_camera_timestamps_us0[1], name),
                ref_camera_generic_data0[name],
            )
        self.assertEqual(
            names := camera_reader.get_frame_generic_data_names(ref_camera_timestamps_us1[1]),
            list(ref_camera_generic_data1.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                camera_reader.get_frame_generic_data(ref_camera_timestamps_us1[1], name),
                ref_camera_generic_data1[name],
            )

        self.assertEqual(
            camera_reader.get_frame_generic_meta_data(ref_camera_timestamps_us0[1]), ref_camera_generic_metadata0
        )
        self.assertEqual(
            camera_reader.get_frame_generic_meta_data(ref_camera_timestamps_us1[1]), ref_camera_generic_metadata1
        )

        # check lidar data
        lidar_readers = store_reader.open_component_readers(LidarSensorComponent.Reader)

        self.assertEqual(len(lidar_readers), 1)
        lidar_reader = lidar_readers[ref_lidar_id]

        self.assertEqual(lidar_reader.instance_name, ref_lidar_id)
        self.assertEqual(lidar_reader.generic_meta_data, ref_lidar_generic_meta_data)

        self.assertTrue(
            np.all(lidar_reader.frames_timestamps_us == np.stack([ref_lidar_timestamps_us0, ref_lidar_timestamps_us1]))
        )

        self.assertTrue(
            np.all(lidar_reader.get_frame_timestamps_us(ref_lidar_timestamps_us0[1]) == ref_lidar_timestamps_us0)
        )
        self.assertTrue(
            np.all(lidar_reader.get_frame_timestamps_us(ref_lidar_timestamps_us1[1]) == ref_lidar_timestamps_us1)
        )

        self.assertEqual(lidar_reader.get_frame_ray_bundle_count(ref_lidar_timestamps_us0[1]), 5)
        self.assertEqual(lidar_reader.get_frame_ray_bundle_count(ref_lidar_timestamps_us1[1]), 8)
        ref_ray_bundle_data_names = [
            "direction",
            "timestamp_us",
        ]
        self.assertEqual(
            set(lidar_reader.get_frame_ray_bundle_data_names(ref_lidar_timestamps_us0[1])),
            set(ref_ray_bundle_data_names + ["model_element"]),
        )
        self.assertEqual(
            set(lidar_reader.get_frame_ray_bundle_data_names(ref_lidar_timestamps_us1[1])),
            set(ref_ray_bundle_data_names),
        )
        for name in ref_ray_bundle_data_names + ["model_element"]:
            self.assertTrue(lidar_reader.has_frame_ray_bundle_data(ref_lidar_timestamps_us0[1], name))

        for name in ref_ray_bundle_data_names:
            self.assertTrue(lidar_reader.has_frame_ray_bundle_data(ref_lidar_timestamps_us1[1], name))

        self.assertEqual(lidar_reader.get_frame_ray_bundle_return_count(ref_lidar_timestamps_us0[1]), 1)
        self.assertEqual(lidar_reader.get_frame_ray_bundle_return_count(ref_lidar_timestamps_us1[1]), 2)
        ref_ray_bundle_returns_data_names = [
            "distance_m",
            "intensity",
        ]
        self.assertEqual(
            set(lidar_reader.get_frame_ray_bundle_return_data_names(ref_lidar_timestamps_us0[1])),
            set(ref_ray_bundle_returns_data_names),
        )
        self.assertEqual(
            set(lidar_reader.get_frame_ray_bundle_return_data_names(ref_lidar_timestamps_us1[1])),
            set(ref_ray_bundle_returns_data_names),
        )
        for name in ref_ray_bundle_returns_data_names:
            self.assertTrue(lidar_reader.has_frame_ray_bundle_return_data(ref_lidar_timestamps_us0[1], name))
            self.assertTrue(lidar_reader.has_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], name))

        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_data(ref_lidar_timestamps_us0[1], "direction") == ref_lidar_direction0
            )
        )
        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_data(ref_lidar_timestamps_us1[1], "direction")
                == ref_lidar_direction_1
            )
        )

        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_data(ref_lidar_timestamps_us0[1], "timestamp_us")
                == ref_lidar_timestamp_us0
            )
        )
        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_data(ref_lidar_timestamps_us1[1], "timestamp_us")
                == ref_lidar_timestamp_us1
            )
        )

        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_data(ref_lidar_timestamps_us0[1], "model_element")
                == ref_lidar_model_element0
            )
        )

        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us0[1], "distance_m", None)
                == ref_lidar_distance_m0
            )
        )
        self.assertTrue(
            np.all(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us0[1], "distance_m", 0)
                == ref_lidar_distance_m0[0]
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "distance_m", None),
                ref_lidar_distance_m1,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "distance_m", 0),
                ref_lidar_distance_m1[0],
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "distance_m", 1),
                ref_lidar_distance_m1[1],
                equal_nan=True,
            )
        )

        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us0[1], "intensity", None),
                ref_lidar_intensity0,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us0[1], "intensity", 0),
                ref_lidar_intensity0[0],
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "intensity", None),
                ref_lidar_intensity1,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "intensity", 0),
                ref_lidar_intensity1[0],
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_data(ref_lidar_timestamps_us1[1], "intensity", 1),
                ref_lidar_intensity1[1],
                equal_nan=True,
            )
        )

        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_valid_mask(ref_lidar_timestamps_us0[1]), ref_lidar_valid_mask0
            )
        )

        self.assertTrue(
            np.array_equal(
                lidar_reader.get_frame_ray_bundle_return_valid_mask(ref_lidar_timestamps_us1[1]), ref_lidar_valid_mask1
            )
        )

        self.assertEqual(
            names := lidar_reader.get_frame_generic_data_names(ref_lidar_timestamps_us0[1]),
            list(ref_lidar_generic_data0.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                lidar_reader.get_frame_generic_data(ref_lidar_timestamps_us0[1], name),
                ref_lidar_generic_data0[name],
            )
        self.assertEqual(
            names := lidar_reader.get_frame_generic_data_names(ref_lidar_timestamps_us1[1]),
            list(ref_lidar_generic_data1.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                lidar_reader.get_frame_generic_data(ref_lidar_timestamps_us1[1], name),
                ref_lidar_generic_data1[name],
            )

        self.assertEqual(
            lidar_reader.get_frame_generic_meta_data(ref_lidar_timestamps_us0[1]), ref_lidar_generic_metadata0
        )
        self.assertEqual(
            lidar_reader.get_frame_generic_meta_data(ref_lidar_timestamps_us1[1]), ref_lidar_generic_metadata1
        )

        # check radar data
        radar_readers = store_reader.open_component_readers(RadarSensorComponent.Reader)

        self.assertEqual(len(radar_readers), 1)
        radar_reader = radar_readers[ref_radar_id]

        self.assertEqual(radar_reader.instance_name, ref_radar_id)
        self.assertEqual(radar_reader.generic_meta_data, ref_radar_generic_meta_data)

        self.assertTrue(
            np.all(radar_reader.frames_timestamps_us == np.stack([ref_radar_timestamps_us0, ref_radar_timestamps_us1]))
        )

        self.assertTrue(
            np.all(radar_reader.get_frame_timestamps_us(ref_radar_timestamps_us0[1]) == ref_radar_timestamps_us0)
        )
        self.assertTrue(
            np.all(radar_reader.get_frame_timestamps_us(ref_radar_timestamps_us1[1]) == ref_radar_timestamps_us1)
        )

        self.assertEqual(radar_reader.get_frame_ray_bundle_count(ref_radar_timestamps_us0[1]), 5)
        self.assertEqual(radar_reader.get_frame_ray_bundle_count(ref_radar_timestamps_us1[1]), 8)
        ref_ray_bundle_data_names = [
            "direction",
            "timestamp_us",
        ]
        self.assertEqual(
            set(radar_reader.get_frame_ray_bundle_data_names(ref_radar_timestamps_us0[1])),
            set(ref_ray_bundle_data_names),
        )
        self.assertEqual(
            set(radar_reader.get_frame_ray_bundle_data_names(ref_radar_timestamps_us1[1])),
            set(ref_ray_bundle_data_names),
        )
        for name in ref_ray_bundle_data_names:
            self.assertTrue(radar_reader.has_frame_ray_bundle_data(ref_radar_timestamps_us0[1], name))
            self.assertTrue(radar_reader.has_frame_ray_bundle_data(ref_radar_timestamps_us1[1], name))

        self.assertEqual(radar_reader.get_frame_ray_bundle_return_count(ref_radar_timestamps_us0[1]), 1)
        self.assertEqual(radar_reader.get_frame_ray_bundle_return_count(ref_radar_timestamps_us1[1]), 2)
        ref_ray_bundle_returns_data_names = [
            "distance_m",
        ]
        self.assertEqual(
            set(radar_reader.get_frame_ray_bundle_return_data_names(ref_radar_timestamps_us0[1])),
            set(ref_ray_bundle_returns_data_names),
        )
        self.assertEqual(
            set(radar_reader.get_frame_ray_bundle_return_data_names(ref_radar_timestamps_us1[1])),
            set(ref_ray_bundle_returns_data_names),
        )
        for name in ref_ray_bundle_returns_data_names:
            self.assertTrue(radar_reader.has_frame_ray_bundle_return_data(ref_radar_timestamps_us0[1], name))
            self.assertTrue(radar_reader.has_frame_ray_bundle_return_data(ref_radar_timestamps_us1[1], name))

        self.assertTrue(
            np.all(
                radar_reader.get_frame_ray_bundle_data(ref_radar_timestamps_us0[1], "direction")
                == ref_radar_direction_m0
            )
        )
        self.assertTrue(
            np.all(
                radar_reader.get_frame_ray_bundle_data(ref_radar_timestamps_us1[1], "direction")
                == ref_radar_direction_m1
            )
        )

        self.assertTrue(
            np.all(
                radar_reader.get_frame_ray_bundle_data(ref_radar_timestamps_us0[1], "timestamp_us")
                == ref_radar_timestamp_us0
            )
        )
        self.assertTrue(
            np.all(
                radar_reader.get_frame_ray_bundle_data(ref_radar_timestamps_us1[1], "timestamp_us")
                == ref_radar_timestamp_us1
            )
        )

        self.assertTrue(
            np.array_equal(
                radar_reader.get_frame_ray_bundle_return_data(ref_radar_timestamps_us0[1], "distance_m", None),
                ref_radar_distance_m0,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                radar_reader.get_frame_ray_bundle_return_data(ref_radar_timestamps_us0[1], "distance_m", 0),
                ref_radar_distance_m0[0],
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                radar_reader.get_frame_ray_bundle_return_data(ref_radar_timestamps_us1[1], "distance_m", None),
                ref_radar_distance_m1,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                radar_reader.get_frame_ray_bundle_return_data(ref_radar_timestamps_us1[1], "distance_m", 0),
                ref_radar_distance_m1[0],
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.array_equal(
                radar_reader.get_frame_ray_bundle_return_data(ref_radar_timestamps_us1[1], "distance_m", 1),
                ref_radar_distance_m1[1],
                equal_nan=True,
            )
        )

        self.assertEqual(
            names := radar_reader.get_frame_generic_data_names(ref_radar_timestamps_us0[1]),
            list(ref_radar_generic_data0.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                radar_reader.get_frame_generic_data(ref_radar_timestamps_us0[1], name),
                ref_radar_generic_data0[name],
            )
        self.assertEqual(
            names := radar_reader.get_frame_generic_data_names(ref_radar_timestamps_us1[1]),
            list(ref_radar_generic_data1.keys()),
        )
        for name in names:
            np.testing.assert_array_equal(
                radar_reader.get_frame_generic_data(ref_radar_timestamps_us1[1], name),
                ref_radar_generic_data1[name],
            )

        self.assertEqual(
            radar_reader.get_frame_generic_meta_data(ref_radar_timestamps_us0[1]), ref_radar_generic_metadata0
        )
        self.assertEqual(
            radar_reader.get_frame_generic_meta_data(ref_radar_timestamps_us1[1]), ref_radar_generic_metadata1
        )

        # check cuboid data
        cuboid_readers = store_reader.open_component_readers(CuboidsComponent.Reader)

        self.assertEqual(len(cuboid_readers), 1)
        cuboid_reader = cuboid_readers[ref_cuboids_id]
        self.assertEqual(cuboid_reader.instance_name, ref_cuboids_id)
        self.assertEqual(cuboid_reader.generic_meta_data, ref_cuboids_generic_meta_data)

        self.assertEqual(list(cuboid_reader.get_observations()), ref_cuboid_observations)

    @parameterized.expand([(True,), (False,)])
    def test_has_frame_generic_data_does_not_list_members(self, open_consolidated: bool) -> None:
        """Membership checks of generic frame-data look up the name only: listing the members of a group can scan all
        node metadata of a consolidated hierarchy (zarr-python 2) or open all members (zarr-python 3)"""

        tempdir = tempfile.TemporaryDirectory()
        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "generic-frame-data-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=HalfClosedInterval(0, 3_001),
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )
        camera_writer = store_writer.register_component_writer(CameraSensorComponent.Writer, "camera", "cameras", {})
        frames_generic_data = [{"a": np.zeros(2), "b": np.ones(3)}, {"b": np.ones(3)}, {}]
        for i, generic_data in enumerate(frames_generic_data):
            camera_writer.store_frame(
                image=EncodedImage(b"image", "png"),
                frame_timestamps_us=np.array([i * 1_000, i * 1_000 + 1], dtype=np.uint64),
                generic_data=generic_data,
                generic_meta_data={},
            )

        store_reader = SequenceComponentGroupsReader(store_writer.finalize(), open_consolidated=open_consolidated)
        camera_reader = store_reader.open_component_readers(CameraSensorComponent.Reader)["camera"]

        with mock.patch.object(nodes._backend, "member_names", side_effect=AssertionError("members listed")):
            for i, generic_data in enumerate(frames_generic_data):
                for name in ("a", "b", "missing"):
                    with self.subTest(frame=i, name=name):
                        self.assertEqual(
                            camera_reader.has_frame_generic_data(i * 1_000 + 1, name), name in generic_data
                        )

        tempdir.cleanup()

    # ------------------------------------------------------------------
    # Component-level generic_data tests
    # ------------------------------------------------------------------

    def test_component_generic_data_roundtrip(self) -> None:
        """Write generic data arrays + additional metadata via set_generic_data(), then read them back and verify."""

        tempdir = tempfile.TemporaryDirectory()

        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "generic-data-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        init_meta: JsonDocument = {"description": "poses with generic data"}
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
            generic_meta_data=init_meta,
        )

        # Store a minimal static pose so the component is non-empty
        poses_writer.store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        # Prepare generic data arrays
        rng = np.random.default_rng(42)
        ref_weights = rng.random((10,), dtype=np.float32)
        ref_offsets = rng.integers(0, 100, size=(5, 3), dtype=np.int32)

        ref_generic_meta: JsonDocument = {"source": "test", "version": 2}

        poses_writer.set_generic_data(
            data={"weights": ref_weights, "offsets": ref_offsets},
            meta_data=ref_generic_meta,
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        store_reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        poses_readers = store_reader.open_component_readers(PosesComponent.Reader)
        poses_reader = poses_readers["test_poses"]

        # Verify generic data arrays
        self.assertTrue(poses_reader.has_generic_data("weights"))
        self.assertTrue(poses_reader.has_generic_data("offsets"))
        self.assertFalse(poses_reader.has_generic_data("nonexistent"))

        self.assertSetEqual(set(poses_reader.get_generic_data_names()), {"weights", "offsets"})

        np.testing.assert_array_almost_equal(poses_reader.get_generic_data("weights"), ref_weights)
        np.testing.assert_array_equal(poses_reader.get_generic_data("offsets"), ref_offsets)

        # Verify merged metadata (init_meta + ref_generic_meta)
        expected_meta = {**init_meta, **ref_generic_meta}
        self.assertEqual(poses_reader.generic_meta_data, expected_meta)

        tempdir.cleanup()

    def test_generic_meta_data_of_abstract_collections(self) -> None:
        """Generic meta data of writers may be any mappings / sequences of JSON-like values (e.g., read-only mappings,
        tuples), and is read back as plain JSON documents"""

        tempdir = tempfile.TemporaryDirectory()

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "json-like-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            store_type=self.store_type,
            generic_meta_data=types.MappingProxyType({"sequence": ("a", 1)}),
        )
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
            generic_meta_data=types.MappingProxyType({"init": types.MappingProxyType({"nested": (1.5,)})}),
        )
        poses_writer.store_static_pose(
            source_frame_id="sensor", target_frame_id="rig", pose=np.eye(4, dtype=np.float32)
        )
        poses_writer.set_generic_data(data={}, meta_data=types.MappingProxyType({"set": (True, None)}))
        self.assertEqual(poses_writer._generic_meta_data, {"init": {"nested": [1.5]}, "set": [True, None]})

        # (the writers' state is JSON documents, as read back)
        self.assertEqual(store_writer.generic_meta_data, {"sequence": ["a", 1]})
        self.assertIs(type(store_writer.generic_meta_data), dict)

        store_reader = SequenceComponentGroupsReader(component_group_paths=store_writer.finalize())
        self.assertEqual(store_reader.generic_meta_data, {"sequence": ["a", 1]})
        self.assertEqual(
            store_reader.open_component_readers(PosesComponent.Reader)["test_poses"].generic_meta_data,
            {"init": {"nested": [1.5]}, "set": [True, None]},
        )

        tempdir.cleanup()

    def test_component_generic_data_backwards_compat(self) -> None:
        """Write without calling set_generic_data() (old behavior), verify readers handle missing generic_data/ gracefully."""

        tempdir = tempfile.TemporaryDirectory()

        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "generic-data-compat-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        init_meta: JsonDocument = {"old_key": "old_value"}
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
            generic_meta_data=init_meta,
        )

        # Store a minimal static pose, but do NOT call set_generic_data
        poses_writer.store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        store_reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        poses_readers = store_reader.open_component_readers(PosesComponent.Reader)
        poses_reader = poses_readers["test_poses"]

        # Readers should handle missing generic_data gracefully
        self.assertFalse(poses_reader.has_generic_data("anything"))
        self.assertEqual(poses_reader.get_generic_data_names(), [])

        # generic_meta_data should still contain only the init-time metadata
        self.assertEqual(poses_reader.generic_meta_data, init_meta)

        tempdir.cleanup()

    def test_component_generic_data_meta_overwrite(self) -> None:
        """Verify that meta_data passed to set_generic_data() overwrites init-time generic_meta_data keys."""

        tempdir = tempfile.TemporaryDirectory()

        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "generic-data-overwrite-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        # Init-time metadata has a key "version" that we will overwrite
        init_meta: JsonDocument = {"version": 1, "author": "original"}
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
            generic_meta_data=init_meta,
        )

        poses_writer.store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        # Overwrite "version" and add a new key
        overwrite_meta: JsonDocument = {"version": 99, "extra": "new_value"}
        poses_writer.set_generic_data(
            data={"dummy": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
            meta_data=overwrite_meta,
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        store_reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        poses_readers = store_reader.open_component_readers(PosesComponent.Reader)
        poses_reader = poses_readers["test_poses"]

        # "version" should be overwritten to 99, "author" preserved, "extra" added
        expected_meta: JsonDocument = {"version": 99, "author": "original", "extra": "new_value"}
        self.assertEqual(poses_reader.generic_meta_data, expected_meta)

        tempdir.cleanup()

    def test_component_generic_data_meta_only(self) -> None:
        """Verify set_generic_data() can be used with empty data dict (meta-only addition)."""

        tempdir = tempfile.TemporaryDirectory()

        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(seq_id := "generic-data-meta-only-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        init_meta: JsonDocument = {"base": "info"}
        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
            generic_meta_data=init_meta,
        )

        poses_writer.store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        # Call set_generic_data with empty data dict but meta_data provided
        meta_only: JsonDocument = {"added_key": "added_value"}
        poses_writer.set_generic_data(
            data={},
            meta_data=meta_only,
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        store_reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        poses_readers = store_reader.open_component_readers(PosesComponent.Reader)
        poses_reader = poses_readers["test_poses"]

        # No generic data arrays should be present
        self.assertEqual(poses_reader.get_generic_data_names(), [])
        self.assertFalse(poses_reader.has_generic_data("anything"))

        # Metadata should be merged: init_meta + meta_only
        expected_meta: JsonDocument = {"base": "info", "added_key": "added_value"}
        self.assertEqual(poses_reader.generic_meta_data, expected_meta)

        tempdir.cleanup()


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestDataNewComponent(unittest.TestCase):
    """
    Test to demonstrate how to extend an existing dataset with a new custom component.

    This serves as a reference example for users who want to:
    1. Create a custom component with reader/writer classes
    2. Extend an existing dataset by adding new component data
    3. Handle component versioning correctly
    """

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

    def test_new_component_extension(self):
        """
        Complete example of extending a dataset with a custom component.

        Steps demonstrated:
        1. Create initial dataset with basic pose data
        2. Define a custom component (VelocityComponent) with reader/writer
        3. Extend the dataset using SequenceComponentGroupsWriter.from_reader()
        4. Verify the extended dataset can be read correctly
        [test-only: 5. Test version compatibility (reader handling old/new versions)]
        """

        tempdir = tempfile.TemporaryDirectory()

        # ============================================================================
        # STEP 1: Create an initial dataset with just some static pose reference data
        # ============================================================================

        # Step 1: Create an initial dataset with just some static pose reference data

        initial_store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name),
            store_base_name=(sequence_id := "test-sequence"),
            sequence_id=sequence_id,
            sequence_timestamp_interval_us=(timestamp_interval := HalfClosedInterval(int(0 * 1e6), int(10 * 1e6) + 1)),
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={"dataset": "test", "version": 1.0},
        )

        # Store a simple static pose (sensor to rig transformation)
        ref_T_sensor_rig = np.array(
            [
                [1.0, 0.0, 0.0, 0.5],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.2],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        initial_store_writer.register_component_writer(
            PosesComponent.Writer,
            instance_name := "default_poses",
            group_name=None,
            generic_meta_data={"description": "Basic pose data"},
        ).store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=ref_T_sensor_rig,
        )

        # Finalize the initial dataset
        initial_store_paths = initial_store_writer.finalize()
        # Initial dataset created

        # ============================================================================
        # STEP 2: Define a custom component with reader and writer classes
        # ============================================================================

        # Step 2: Define a custom component with reader and writer classes

        # This is a simple example component that stores velocity data over time
        class VelocityComponent:
            """Custom component for storing velocity vectors over time"""

            COMPONENT_NAME: str = "com.myorg.velocity"

            class Writer(ComponentWriter):
                """Writer for velocity data - version v1"""

                @staticmethod
                def get_component_name() -> str:
                    return VelocityComponent.COMPONENT_NAME

                @staticmethod
                def get_component_version() -> str:
                    return "v1"  # This is version 1 of our component

                def __init__(self, component_group, sequence_timestamp_interval_us):
                    super().__init__(component_group, sequence_timestamp_interval_us)
                    self.velocities = []
                    self.timestamps = []

                def store_velocity(
                    self,
                    velocity: np.ndarray,  # 3D velocity vector [vx, vy, vz]
                    timestamp_us: int,
                ):
                    """Store a velocity measurement at a specific timestamp"""
                    assert velocity.shape == (3,), "Velocity must be a 3D vector"
                    assert np.issubdtype(velocity.dtype, np.floating), "Velocity must be float type"

                    self.velocities.append(velocity)
                    self.timestamps.append(timestamp_us)
                    return self

                def finalize(self):
                    """Write all velocity data to the component group"""
                    if self.velocities:
                        velocities_array = np.stack(self.velocities)
                        timestamps_array = np.array(self.timestamps, dtype=np.uint64)

                        # Store as arrays
                        self._group.create_array(
                            "velocities",
                            velocities_array,
                            dtype=velocities_array.dtype,
                            compression=BloscCompression(shuffle="shuffle"),
                        )
                        self._group.create_array(
                            "timestamps_us",
                            timestamps_array,
                            dtype=np.uint64,
                            compression=BloscCompression(shuffle="shuffle"),
                        )

            class Reader(ComponentReader):
                """Reader for velocity data - supports v1"""

                @staticmethod
                def get_component_name() -> str:
                    return VelocityComponent.COMPONENT_NAME

                @staticmethod
                def supports_component_version(version: str) -> bool:
                    # This reader only supports v1
                    return version == "v1"

                def get_velocities(self) -> Tuple[np.ndarray, np.ndarray]:
                    """Returns (velocities, timestamps_us) arrays"""
                    velocities = self._group.array("velocities").read()
                    timestamps_us = self._group.array("timestamps_us").read()
                    return velocities, timestamps_us

        # ============================================================================
        # STEP 3: Extend the existing dataset with the new custom component
        # ============================================================================

        # Step 3: Extend the existing dataset with the new custom component

        # First, open a reader to the initial dataset
        initial_reader = SequenceComponentGroupsReader(component_group_paths=initial_store_paths)

        # Verify we can read the initial data
        poses_readers = initial_reader.open_component_readers(PosesComponent.Reader)
        self.assertEqual(len(poses_readers), 1)
        self.assertIn(instance_name, poses_readers)

        # Create a new writer that extends the existing dataset IN PLACE
        # This is the KEY step: use from_reader() to create a writer with the same metadata
        # Note: Use the SAME output directory and base name to extend the existing dataset
        # The from_reader() method copies sequence metadata but NOT component data
        extended_store_writer = SequenceComponentGroupsWriter.from_reader(
            sequence_reader=initial_reader,
            output_dir_path=UPath(tempdir.name),  # Same directory as initial
            store_base_name=sequence_id + "-extension",
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )

        # Now add our custom velocity component to the extended dataset
        ref_velocities = np.array(
            [
                [1.0, 0.0, 0.0],  # Moving in +x direction
                [1.5, 0.5, 0.0],  # Accelerating, slight +y
                [2.0, 1.0, 0.1],  # Continuing acceleration
                [2.0, 1.0, 0.0],  # Constant velocity
                [1.5, 0.5, 0.0],  # Decelerating
            ],
            dtype=np.float32,
        )

        ref_velocity_timestamps = np.array(
            [
                int(0 * 1e6),
                int(2 * 1e6),
                int(4 * 1e6),
                int(6 * 1e6),
                int(8 * 1e6),
            ],
            dtype=np.uint64,
        )

        velocity_writer = extended_store_writer.register_component_writer(
            VelocityComponent.Writer,
            velocity_instance_name := "ego_velocity",
            group_name="velocity",  # Optional: organize in a subgroup
            generic_meta_data={"units": "m/s", "reference_frame": "rig"},
        )

        # Store all velocity measurements
        for vel, ts in zip(ref_velocities, ref_velocity_timestamps.tolist()):
            velocity_writer.store_velocity(np.asarray(vel), ts)

        # Finalize the extended dataset - this adds new component paths
        extended_store_paths = initial_store_paths + extended_store_writer.finalize()
        # Extended dataset with velocity component created

        # ============================================================================
        # STEP 4: Verify we can reload the extended dataset correctly
        # ============================================================================

        # Step 4: Verify we can reload the extended dataset correctly

        # Open a reader for the extended dataset
        extended_reader = SequenceComponentGroupsReader(component_group_paths=extended_store_paths)

        # Verify sequence metadata is preserved
        self.assertEqual(extended_reader.sequence_id, sequence_id)
        self.assertEqual(
            extended_reader.sequence_timestamp_interval_us,
            timestamp_interval,
        )

        # Verify original pose data is still present
        extended_poses_readers = extended_reader.open_component_readers(PosesComponent.Reader)
        self.assertEqual(len(extended_poses_readers), 1)
        self.assertIn(instance_name, extended_poses_readers)

        # Check the static pose is still there
        static_poses = list(extended_poses_readers[instance_name].get_static_poses())
        self.assertEqual(len(static_poses), 1)
        (src, tgt), pose = static_poses[0]
        self.assertEqual(src, "sensor")
        self.assertEqual(tgt, "rig")
        np.testing.assert_array_almost_equal(pose, ref_T_sensor_rig)

        # Verify our new velocity component is present and readable
        velocity_readers = extended_reader.open_component_readers(VelocityComponent.Reader)
        self.assertEqual(len(velocity_readers), 1)
        self.assertIn(velocity_instance_name, velocity_readers)

        velocity_reader = velocity_readers[velocity_instance_name]
        self.assertEqual(velocity_reader.instance_name, velocity_instance_name)
        self.assertEqual(velocity_reader.component_version, "v1")
        self.assertEqual(
            velocity_reader.generic_meta_data,
            {"units": "m/s", "reference_frame": "rig"},
        )

        # Read and verify velocity data
        loaded_velocities, loaded_timestamps = velocity_reader.get_velocities()
        np.testing.assert_array_almost_equal(loaded_velocities, ref_velocities)
        np.testing.assert_array_equal(loaded_timestamps, ref_velocity_timestamps)

        # Extended dataset verified successfully

        # ============================================================================
        # STEP 5 (Optional): Test component version compatibility
        # ============================================================================

        # Step 5 (Optional): Test component version compatibility

        # Define a v2 writer with additional features (acceleration data)
        class VelocityComponentV2:
            """Version 2 with acceleration data"""

            COMPONENT_NAME: str = "com.myorg.velocity"

            class Writer(ComponentWriter):
                @staticmethod
                def get_component_name() -> str:
                    return VelocityComponentV2.COMPONENT_NAME

                @staticmethod
                def get_component_version() -> str:
                    return "v2"  # New version

                def __init__(self, component_group, sequence_timestamp_interval_us):
                    super().__init__(component_group, sequence_timestamp_interval_us)
                    self.velocities = []
                    self.accelerations = []  # NEW: acceleration data
                    self.timestamps = []

                def store_velocity_with_acceleration(
                    self,
                    velocity: np.ndarray,
                    acceleration: np.ndarray,  # NEW parameter
                    timestamp_us: int,
                ):
                    """Store velocity and acceleration at a timestamp"""
                    self.velocities.append(velocity)
                    self.accelerations.append(acceleration)
                    self.timestamps.append(timestamp_us)
                    return self

                def finalize(self):
                    if self.velocities:
                        velocities_array = np.stack(self.velocities)
                        accelerations_array = np.stack(self.accelerations)
                        timestamps_array = np.array(self.timestamps, dtype=np.uint64)

                        compression = BloscCompression(shuffle="shuffle")
                        self._group.create_array("velocities", velocities_array, compression=compression)
                        self._group.create_array("accelerations", accelerations_array, compression=compression)  # NEW
                        self._group.create_array("timestamps_us", timestamps_array, compression=compression)

        # Create a backward-compatible reader that can read both v1 and v2
        class VelocityComponentBackwardCompatibleReader(ComponentReader):
            """Reader that supports both v1 and v2"""

            @staticmethod
            def get_component_name() -> str:
                return "com.myorg.velocity"

            @staticmethod
            def supports_component_version(version: str) -> bool:
                # This reader can handle v1 and v2
                return version in ["v1", "v2"]

            def get_velocities(self) -> Tuple[np.ndarray, np.ndarray]:
                """Returns velocities (works for both v1 and v2)"""
                velocities = self._group.array("velocities").read()
                timestamps_us = self._group.array("timestamps_us").read()
                return velocities, timestamps_us

            def get_accelerations(self) -> np.ndarray:
                """Returns accelerations (only available in v2)"""
                if self.component_version == "v1":
                    raise ValueError("Acceleration data not available in v1")
                return self._group.array("accelerations").read()

        # Test that v1 reader cannot read v2 data
        v2_store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tempdir.name) / "v2",
            store_base_name="test_v2",
            sequence_id="test_v2",
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={"version": "v2_test"},
        )

        ref_accelerations = np.array(
            [
                [0.5, 0.5, 0.1],
                [0.5, 0.5, -0.1],
                [0.0, 0.0, 0.0],
                [-0.5, -0.5, 0.0],
                [-0.5, -0.5, 0.0],
            ],
            dtype=np.float32,
        )

        v2_writer = v2_store_writer.register_component_writer(
            VelocityComponentV2.Writer,
            "velocity_v2",
            group_name="velocity",
        )

        for vel, acc, ts in zip(ref_velocities, ref_accelerations, ref_velocity_timestamps.tolist()):
            v2_writer.store_velocity_with_acceleration(np.asarray(vel), np.asarray(acc), ts)

        v2_store_paths = v2_store_writer.finalize()

        # Try to open with v1 reader - should fail because it doesn't support v2
        v2_reader = SequenceComponentGroupsReader(component_group_paths=v2_store_paths)

        # This should return empty dict because v1 reader doesn't support v2 (logging the skipped component)
        with self.assertLogs("ncore.impl.data.v4.components", level="WARNING") as logs:
            v1_readers_for_v2 = v2_reader.open_component_readers(VelocityComponent.Reader)
        self.assertEqual(len(v1_readers_for_v2), 0, "v1 reader should not be able to read v2 components")
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], "'com.myorg.velocity' instance 'velocity_v2': version 'v2' is not supported")
        # v1 reader correctly skips v2 components (returns empty dict)

        # But backward-compatible reader should work
        bc_readers = v2_reader.open_component_readers(VelocityComponentBackwardCompatibleReader)
        self.assertEqual(len(bc_readers), 1)
        bc_reader = bc_readers["velocity_v2"]

        # Can read velocities from v2
        loaded_vel, loaded_ts = bc_reader.get_velocities()
        np.testing.assert_array_almost_equal(loaded_vel, ref_velocities)

        # Can also read accelerations from v2
        loaded_acc = bc_reader.get_accelerations()
        np.testing.assert_array_almost_equal(loaded_acc, ref_accelerations)

        # Test that backward-compatible reader can also read v1 data
        bc_readers_v1 = extended_reader.open_component_readers(VelocityComponentBackwardCompatibleReader)
        self.assertEqual(len(bc_readers_v1), 1)
        bc_reader_v1 = bc_readers_v1[velocity_instance_name]

        # Can read velocities from v1
        loaded_vel_v1, _ = bc_reader_v1.get_velocities()
        np.testing.assert_array_almost_equal(loaded_vel_v1, ref_velocities)

        # But cannot read accelerations from v1
        with self.assertRaises(ValueError) as context:
            bc_reader_v1.get_accelerations()
        self.assertIn("not available in v1", str(context.exception))

        # Version compatibility tests passed - all tests completed successfully


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestPointCloudsComponent(unittest.TestCase):
    """Round-trip tests for the PointCloudsComponent Writer/Reader."""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

    def _make_writer_reader(
        self, attribute_schemas={}
    ) -> Tuple[
        PointCloudsComponent.Writer, SequenceComponentGroupsWriter, tempfile.TemporaryDirectory, HalfClosedInterval
    ]:
        """Helper: create a SequenceComponentGroupsWriter, register a PointCloudsComponent.Writer,
        and return (writer, tempdir, timestamp_interval) so the caller can store PCs."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "pc-test-seq"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        pc_writer = store_writer.register_component_writer(
            PointCloudsComponent.Writer,
            "test_pc",
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
            attribute_schemas=attribute_schemas,
        )
        return pc_writer, store_writer, tmpdir, timestamp_interval

    def _finalize_and_open_reader(self, store_writer: SequenceComponentGroupsWriter) -> PointCloudsComponent.Reader:
        """Finalize the writer, open a reader, and return the PointCloudsComponent.Reader."""
        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        pc_readers = reader.open_component_readers(PointCloudsComponent.Reader)
        self.assertIn("test_pc", pc_readers)
        return pc_readers["test_pc"]

    def test_single_pc_with_attributes(self):
        """Write 1 PC with rgb (uint8, (N,3)) + normals (float32, (N,3)), read back, verify all fields."""
        schemas = {
            "rgb": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
                dtype=np.dtype("uint8"),
                shape_suffix=(3,),
            ),
            "normal": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.DIRECTION,
                dtype=np.dtype("float32"),
                shape_suffix=(3,),
            ),
        }
        pc_writer, store_writer, tmpdir, _ = self._make_writer_reader(attribute_schemas=schemas)

        N = 100
        xyz = np.random.default_rng().random((N, 3)).astype(np.float32)
        rgb = np.random.default_rng().integers(0, 256, size=(N, 3), dtype=np.uint8)
        normals = np.random.default_rng().random((N, 3)).astype(np.float32)

        pc_writer.store_pc(
            xyz=xyz,
            reference_frame_id="world",
            reference_frame_timestamp_us=1_000_000,
            attributes={"rgb": rgb, "normal": normals},
        )

        reader = self._finalize_and_open_reader(store_writer)

        # Verify coordinate_unit
        self.assertEqual(reader.coordinate_unit, PointCloud.CoordinateUnit.METERS)

        # Verify counts
        self.assertEqual(reader.pcs_count, 1)
        np.testing.assert_array_equal(reader.pc_timestamps_us, np.array([1_000_000], dtype=np.uint64))

        # Verify attribute schema
        self.assertEqual(sorted(reader.attribute_names), ["normal", "rgb"])
        rgb_schema = reader.get_attribute_schema("rgb")
        self.assertEqual(rgb_schema.transform_type, PointCloud.AttributeTransformType.INVARIANT)
        self.assertEqual(rgb_schema.dtype, np.dtype("uint8"))
        self.assertEqual(rgb_schema.shape_suffix, (3,))

        normals_schema = reader.get_attribute_schema("normal")
        self.assertEqual(normals_schema.transform_type, PointCloud.AttributeTransformType.DIRECTION)
        self.assertEqual(normals_schema.dtype, np.dtype("float32"))
        self.assertEqual(normals_schema.shape_suffix, (3,))

        # Verify PC data
        np.testing.assert_array_almost_equal(reader.get_pc_xyz(0), xyz)
        np.testing.assert_array_equal(reader.get_pc_attribute(0, "rgb"), rgb)
        np.testing.assert_array_almost_equal(reader.get_pc_attribute(0, "normal"), normals)

        # Verify reference frame
        self.assertEqual(reader.get_pc_reference_frame_id(0), "world")
        self.assertEqual(reader.get_pc_reference_frame_timestamp_us(0), 1_000_000)

        tmpdir.cleanup()

    def test_reader_open_is_lazy(self):
        """Opening point-cloud readers must not read timestamp chunks or decode schemas until first use."""
        schema = PointCloudsComponent.AttributeSchema(
            transform_type=PointCloud.AttributeTransformType.INVARIANT,
            dtype=np.dtype("uint8"),
            shape_suffix=(3,),
        )
        pc_writer, store_writer, tmpdir, _ = self._make_writer_reader(attribute_schemas={"rgb": schema})

        xyz = np.ones((4, 3), dtype=np.float32)
        rgb = np.ones((4, 3), dtype=np.uint8)
        pc_writer.store_pc(
            xyz=xyz, reference_frame_id="world", reference_frame_timestamp_us=1_000_000, attributes={"rgb": rgb}
        )
        pc_writer.store_pc(
            xyz=xyz, reference_frame_id="world", reference_frame_timestamp_us=2_000_000, attributes={"rgb": rgb}
        )
        store_paths = store_writer.finalize()

        # Record every store key read and every schema decode
        read_keys: List[str] = []

        def timestamp_chunk_reads() -> int:
            return sum(
                key.endswith(("pc_timestamps_us/0", "pc_timestamps_us/c/0")) for key in read_keys
            )  # (zarr format v2 / v3)

        # Nested instead of parenthesized context managers, which Python 3.8 doesn't support
        from_dict = PointCloudsComponent.AttributeSchema.from_dict
        with _record_store_reads(self.store_type, read_keys):
            with mock.patch.object(
                PointCloudsComponent.AttributeSchema, "from_dict", wraps=from_dict
            ) as from_dict_mock:
                reader = SequenceComponentGroupsReader(component_group_paths=store_paths).open_component_readers(
                    PointCloudsComponent.Reader
                )["test_pc"]

                # Nothing loaded on open
                self.assertEqual(timestamp_chunk_reads(), 0)
                self.assertEqual(from_dict_mock.call_count, 0)

                # Loaded once on first use, then cached
                np.testing.assert_array_equal(
                    reader.pc_timestamps_us, np.array([1_000_000, 2_000_000], dtype=np.uint64)
                )
                self.assertEqual(reader.pcs_count, 2)
                self.assertEqual(timestamp_chunk_reads(), 1)

                self.assertEqual(reader.attribute_names, ["rgb"])
                self.assertEqual(reader.get_attribute_schema("rgb"), schema)
                self.assertEqual(from_dict_mock.call_count, 1)

                # Coordinate unit is unaffected
                self.assertEqual(reader.coordinate_unit, PointCloud.CoordinateUnit.METERS)

        tmpdir.cleanup()

    def test_multiple_pcs_different_ref_frames(self):
        """Write 2 PCs with different reference_frame_id, verify per-pc ref frames."""
        pc_writer, store_writer, tmpdir, _ = self._make_writer_reader()

        xyz1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        xyz2 = np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)

        pc_writer.store_pc(
            xyz=xyz1,
            reference_frame_id="sensor_a",
            reference_frame_timestamp_us=100_000,
        )
        pc_writer.store_pc(
            xyz=xyz2,
            reference_frame_id="sensor_b",
            reference_frame_timestamp_us=200_000,
        )

        reader = self._finalize_and_open_reader(store_writer)

        self.assertEqual(reader.pcs_count, 2)
        np.testing.assert_array_equal(
            reader.pc_timestamps_us,
            np.array([100_000, 200_000], dtype=np.uint64),
        )

        # PC 0
        np.testing.assert_array_almost_equal(reader.get_pc_xyz(0), xyz1)
        self.assertEqual(reader.get_pc_reference_frame_id(0), "sensor_a")
        self.assertEqual(reader.get_pc_reference_frame_timestamp_us(0), 100_000)

        # PC 1
        np.testing.assert_array_almost_equal(reader.get_pc_xyz(1), xyz2)
        self.assertEqual(reader.get_pc_reference_frame_id(1), "sensor_b")
        self.assertEqual(reader.get_pc_reference_frame_timestamp_us(1), 200_000)

        tmpdir.cleanup()

    def test_attribute_schema_json_roundtrip(self):
        """AttributeSchema.to_dict() -> from_dict() preserves all fields."""
        original = PointCloudsComponent.AttributeSchema(
            transform_type=PointCloud.AttributeTransformType.DIRECTION,
            dtype=np.dtype("float64"),
            shape_suffix=(3,),
        )
        serialized = original.to_dict()

        # Verify serialized form uses strings (enum names are UPPERCASE)
        self.assertEqual(serialized["transform_type"], "DIRECTION")
        self.assertEqual(serialized["dtype"], "float64")
        self.assertEqual(serialized["shape_suffix"], [3])

        deserialized = PointCloudsComponent.AttributeSchema.from_dict(serialized)
        self.assertEqual(deserialized.transform_type, original.transform_type)
        self.assertEqual(deserialized.dtype, original.dtype)
        self.assertEqual(deserialized.shape_suffix, original.shape_suffix)

        # Also test scalar (empty shape_suffix)
        scalar_schema = PointCloudsComponent.AttributeSchema(
            transform_type=PointCloud.AttributeTransformType.INVARIANT,
            dtype=np.dtype("float32"),
            shape_suffix=(),
        )
        rt = PointCloudsComponent.AttributeSchema.from_dict(scalar_schema.to_dict())
        self.assertEqual(rt.shape_suffix, ())

    def test_writer_rejects_undeclared_attribute(self):
        """store_pc with attr not in schema -> ValueError."""
        schemas = {
            "rgb": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
                dtype=np.dtype("uint8"),
                shape_suffix=(3,),
            ),
        }
        pc_writer, _, tmpdir, _ = self._make_writer_reader(attribute_schemas=schemas)

        xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        rgb = np.array([[128, 64, 32]], dtype=np.uint8)
        extra = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "Attribute keys mismatch"):
            pc_writer.store_pc(
                xyz=xyz,
                reference_frame_id="world",
                reference_frame_timestamp_us=1_000_000,
                attributes={"rgb": rgb, "extra_attr": extra},
            )

        tmpdir.cleanup()

    def test_writer_rejects_missing_schema_attribute(self):
        """store_pc missing a schema attr -> ValueError."""
        schemas = {
            "rgb": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
                dtype=np.dtype("uint8"),
                shape_suffix=(3,),
            ),
            "normal": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.DIRECTION,
                dtype=np.dtype("float32"),
                shape_suffix=(3,),
            ),
        }
        pc_writer, _, tmpdir, _ = self._make_writer_reader(attribute_schemas=schemas)

        xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        rgb = np.array([[128, 64, 32]], dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "Attribute keys mismatch"):
            pc_writer.store_pc(
                xyz=xyz,
                reference_frame_id="world",
                reference_frame_timestamp_us=1_000_000,
                attributes={"rgb": rgb},  # missing "normal"
            )

        tmpdir.cleanup()

    def test_writer_rejects_wrong_shape(self):
        """store_pc with wrong-shaped array -> ValueError."""
        schemas = {
            "rgb": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
                dtype=np.dtype("uint8"),
                shape_suffix=(3,),
            ),
        }
        pc_writer, _, tmpdir, _ = self._make_writer_reader(attribute_schemas=schemas)

        N = 10
        xyz = np.random.default_rng().random((N, 3)).astype(np.float32)
        # Wrong shape: (N, 4) instead of (N, 3)
        rgb_wrong = np.random.default_rng().integers(0, 256, size=(N, 4), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            pc_writer.store_pc(
                xyz=xyz,
                reference_frame_id="world",
                reference_frame_timestamp_us=1_000_000,
                attributes={"rgb": rgb_wrong},
            )

        tmpdir.cleanup()

    def test_writer_rejects_reference_frame_timestamp_out_of_range(self):
        """store_pc with reference_frame_timestamp_us outside sequence range -> ValueError."""
        pc_writer, _, tmpdir, _ = self._make_writer_reader()

        xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "not in sequence time range"):
            pc_writer.store_pc(
                xyz=xyz,
                reference_frame_id="world",
                reference_frame_timestamp_us=99_000_000,  # far outside sequence range
            )

        tmpdir.cleanup()

    def test_writer_rejects_wrong_xyz_dtype(self):
        """store_pc with float64 xyz raises ValueError (float32 required)."""
        pc_writer, _, tmpdir, _ = self._make_writer_reader()

        xyz_f64 = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "xyz must be of dtype float32, got float64"):
            pc_writer.store_pc(
                xyz=cast(Any, xyz_f64),  # (deliberately of the wrong dtype)
                reference_frame_id="world",
                reference_frame_timestamp_us=500_000,
            )

        tmpdir.cleanup()

    def test_empty_writer_finalize(self):
        """Finalizing a writer with zero store_pc calls produces a valid empty reader."""
        _, store_writer, tmpdir, _ = self._make_writer_reader()

        # Finalize without any store_pc calls
        reader = self._finalize_and_open_reader(store_writer)

        self.assertEqual(reader.pcs_count, 0)
        np.testing.assert_array_equal(reader.pc_timestamps_us, np.array([], dtype=np.uint64))
        self.assertEqual(reader.attribute_names, [])

        tmpdir.cleanup()

    def test_no_attributes_no_generic_data(self):
        """Write/read a PC with empty schema and no generic data."""
        pc_writer, store_writer, tmpdir, _ = self._make_writer_reader()

        xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        pc_writer.store_pc(
            xyz=xyz,
            reference_frame_id="ego",
            reference_frame_timestamp_us=500_000,
        )

        reader = self._finalize_and_open_reader(store_writer)

        self.assertEqual(reader.pcs_count, 1)
        np.testing.assert_array_almost_equal(reader.get_pc_xyz(0), xyz)
        self.assertEqual(reader.get_pc_reference_frame_id(0), "ego")
        self.assertEqual(reader.get_pc_reference_frame_timestamp_us(0), 500_000)
        self.assertEqual(reader.attribute_names, [])
        self.assertEqual(reader.get_pc_generic_data_names(0), [])
        self.assertEqual(reader.get_pc_generic_meta_data(0), {})

        tmpdir.cleanup()

    def test_generic_data_and_metadata(self):
        """Verify generic_data arrays and generic_meta_data round-trip."""
        pc_writer, store_writer, tmpdir, _ = self._make_writer_reader()

        xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        gd_labels = np.array([42], dtype=np.int32)
        gd_weights = np.array([0.95], dtype=np.float64)
        gmd: JsonDocument = {"source": "lidar_top", "quality": 0.99, "tags": ["outdoor", "sunny"]}

        pc_writer.store_pc(
            xyz=xyz,
            reference_frame_id="world",
            reference_frame_timestamp_us=1_000_000,
            generic_data={"labels": gd_labels, "weights": gd_weights},
            generic_meta_data=gmd,
        )

        reader = self._finalize_and_open_reader(store_writer)

        # generic_data
        self.assertEqual(sorted(reader.get_pc_generic_data_names(0)), ["labels", "weights"])
        self.assertTrue(reader.has_pc_generic_data(0, "labels"))
        self.assertFalse(reader.has_pc_generic_data(0, "nonexistent"))
        np.testing.assert_array_equal(reader.get_pc_generic_data(0, "labels"), gd_labels)
        np.testing.assert_array_almost_equal(reader.get_pc_generic_data(0, "weights"), gd_weights)

        # generic_meta_data
        loaded_gmd = reader.get_pc_generic_meta_data(0)
        self.assertEqual(loaded_gmd["source"], "lidar_top")
        self.assertAlmostEqual(cast(float, loaded_gmd["quality"]), 0.99)
        self.assertEqual(loaded_gmd["tags"], ["outdoor", "sunny"])

        tmpdir.cleanup()


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestCuboidsComponent(unittest.TestCase):
    """Round-trip and decoding tests for the CuboidsComponent Writer/Reader."""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self) -> None:
        _require_zarr_format(self, self.zarr_format)

    def _store_and_reload(self, observations: List[CuboidTrackObservation]) -> CuboidsComponent.Reader:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "cuboids-test-seq"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )
        store_writer.register_component_writer(CuboidsComponent.Writer, "default").store_observations(observations)

        reader = SequenceComponentGroupsReader(component_group_paths=store_writer.finalize())
        return reader.open_component_readers(CuboidsComponent.Reader)["default"]

    def test_observations_roundtrip_without_generic_json_decoding(self) -> None:
        """Stored observations are read back unchanged, without the slow generic dataclass-JSON decoding (which
        dominates load times of sequences with many cuboid observations)"""

        ref_observations = [
            CuboidTrackObservation(
                track_id=f"track-{i % 3}",
                class_id=("automobile", "pedestrian")[i % 2],
                timestamp_us=1_000_000 + i,
                reference_frame_id="lidar",
                reference_frame_timestamp_us=2_000_000 + i,
                bbox3=BBox3(centroid=(1.0 + i, 2.0, 3.0), dim=(4.0, 2.0, 1.5), rot=(0.0, 0.0, 0.1 * i)),
                source=(LabelSource.AUTOLABEL, LabelSource.GT_ANNOTATION)[i % 2],
                source_version=None if i % 3 == 0 else f"v{i}",
            )
            for i in range(6)
        ]

        cuboids_reader = self._store_and_reload(ref_observations)

        with mock.patch.object(CuboidTrackObservation, "from_dict", side_effect=AssertionError("from_dict called")):
            with mock.patch.object(BBox3, "from_dict", side_effect=AssertionError("from_dict called")):
                observations = list(cuboids_reader.get_observations())

        self.assertEqual(observations, ref_observations)
        self.assertTrue(all(isinstance(obs.source, LabelSource) for obs in observations))

    def test_observation_records(self) -> None:
        """Raw observation records are exposed in storage order, in the JSON layout of the observations, so that
        users can process them in bulk (e.g., load them into a dataframe) without decoding every observation"""

        ref_observations = [
            CuboidTrackObservation(
                track_id=f"track-{i}",
                class_id=("automobile", "pedestrian")[i % 2],
                timestamp_us=1_000_000 + i,
                reference_frame_id="lidar",
                reference_frame_timestamp_us=2_000_000 + i,
                bbox3=BBox3(centroid=(1.0 + i, 2.0, 3.0), dim=(4.0, 2.0, 1.5), rot=(0.0, 0.0, 0.1 * i)),
                source=LabelSource.GT_ANNOTATION,
                source_version=f"v{i}",
            )
            for i in range(4)
        ]

        cuboids_reader = self._store_and_reload(ref_observations)

        with mock.patch.object(CuboidTrackObservation, "from_dict", side_effect=AssertionError("from_dict called")):
            with mock.patch.object(
                CuboidsComponent.Reader, "_decode_observation", side_effect=AssertionError("decoded")
            ):
                records = cuboids_reader.get_observation_records()

        self.assertEqual(records, [obs.to_dict() for obs in ref_observations])
        self.assertEqual([CuboidTrackObservation.from_dict(record) for record in records], ref_observations)

        # Modifying the returned records doesn't affect the stored observations
        records[0]["class_id"] = "modified"
        cast(Dict[str, List[float]], records[0]["bbox3"])["centroid"][0] = -1.0
        records.pop()
        self.assertEqual(cuboids_reader.get_observation_records(), [obs.to_dict() for obs in ref_observations])
        self.assertEqual(list(cuboids_reader.get_observations()), ref_observations)

    def test_observation_records_empty(self) -> None:
        """An empty cuboids component yields no records"""

        self.assertEqual(self._store_and_reload([]).get_observation_records(), [])

    @parameterized.expand(
        [
            ("float_values", {}),
            ("null_source_version", {"source_version": None}),
            ("missing_source_version", {"source_version": ...}),
            ("additional_keys", {"confidence": 0.5}),
        ]
    )
    def test_record_decoding_matches_dataclass_json(self, _: str, record_update: Dict[str, Any]) -> None:
        """Records are decoded to the same observations as the generic dataclass-JSON decoding"""

        record: Dict[str, Any] = {
            "track_id": "track-1",
            "class_id": "automobile",
            "timestamp_us": 1_000_000,
            "reference_frame_id": "lidar",
            "reference_frame_timestamp_us": 2_000_000,
            "bbox3": {"centroid": [1.0, 2.0, 3.0], "dim": [4.0, 2.0, 1.5], "rot": [0.0, 0.0, 0.1]},
            "source": "GT_ANNOTATION",
            "source_version": "v1",
        }
        record.update(record_update)
        record = {key: value for key, value in record.items() if value is not ...}

        self.assertEqual(
            CuboidsComponent.Reader._decode_observation(cast(JsonDocument, record)),
            CuboidTrackObservation.from_dict(record),
        )

    def test_record_decoding_converts_integer_bbox_values(self) -> None:
        """Integer bounding-box values of records are decoded to floats"""

        observation = CuboidsComponent.Reader._decode_observation(
            {
                "track_id": "track-1",
                "class_id": "automobile",
                "timestamp_us": 1_000_000,
                "reference_frame_id": "lidar",
                "reference_frame_timestamp_us": 2_000_000,
                "bbox3": {"centroid": [1, 2, 3], "dim": [4, 2, 1], "rot": [0, 0, 0]},
                "source": "AUTOLABEL",
            }
        )

        self.assertEqual(observation.bbox3, BBox3(centroid=(1.0, 2.0, 3.0), dim=(4.0, 2.0, 1.0), rot=(0.0, 0.0, 0.0)))
        for values in (observation.bbox3.centroid, observation.bbox3.dim, observation.bbox3.rot):
            self.assertTrue(all(type(value) is float for value in values))

    def test_record_decoding_rejects_unknown_source(self) -> None:
        """Unknown label sources are rejected like by the generic dataclass-JSON decoding"""

        record = cast(
            JsonDocument,
            {
                "track_id": "track-1",
                "class_id": "automobile",
                "timestamp_us": 1_000_000,
                "reference_frame_id": "lidar",
                "reference_frame_timestamp_us": 2_000_000,
                "bbox3": {"centroid": [1.0, 2.0, 3.0], "dim": [4.0, 2.0, 1.5], "rot": [0.0, 0.0, 0.1]},
                "source": "NOT_A_SOURCE",
            },
        )

        with self.assertRaises(KeyError):
            CuboidTrackObservation.from_dict(record)
        with self.assertRaises(KeyError):
            CuboidsComponent.Reader._decode_observation(record)


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestCameraLabelsComponent(unittest.TestCase):
    """Round-trip tests for the CameraLabelsComponent Writer/Reader."""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

    def _make_writer(
        self,
        descriptor: CameraLabelDescriptor,
        instance_name=None,
        generic_meta_data: JsonDocument = {},
    ) -> Tuple[CameraLabelsComponent.Writer, SequenceComponentGroupsWriter, tempfile.TemporaryDirectory]:
        """Create SequenceComponentGroupsWriter, register CameraLabelsComponent.Writer,
        and return (writer, store_writer, tmpdir)."""

        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        if instance_name is None:
            instance_name = descriptor.default_instance_name

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "label-test-seq"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            instance_name,
            generic_meta_data=generic_meta_data,
            descriptor=descriptor,
        )

        return writer, store_writer, tmpdir

    def _finalize_and_open_readers(
        self, store_writer: SequenceComponentGroupsWriter
    ) -> Dict[str, CameraLabelsComponent.Reader]:
        """Finalize the writer, open a reader, and return all CameraLabelsComponent.Readers keyed by instance name."""

        store_paths = store_writer.finalize()

        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)

        return reader.open_component_readers(CameraLabelsComponent.Reader)

    # ------------------------------------------------------------------
    # 1. test_raw_depth_roundtrip
    # ------------------------------------------------------------------
    def test_raw_depth_roundtrip(self) -> None:
        """Write 2 RAW float32 depth labels at different timestamps, read back and verify."""

        writer, store_writer, tmpdir = self._make_writer(
            ref_descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    shape_suffix=(),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            ),
        )

        depth1 = np.random.default_rng().random((64, 80), dtype=np.float32) * 100.0
        depth2 = np.random.default_rng().random((64, 80), dtype=np.float32) * 50.0

        writer.store_label(data=depth1, timestamp_us=1_000_000)
        writer.store_label(data=depth2, timestamp_us=2_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        instance_name = "depth.z@front"
        self.assertIn(instance_name, readers)
        reader = readers[instance_name]

        # Verify properties
        descriptor = reader.label_descriptor
        self.assertEqual(descriptor.camera_id, "front")
        self.assertEqual(descriptor.label_type, LabelType.DEPTH_Z_M)
        self.assertEqual(descriptor.label_type.category, LabelCategory.DEPTH)
        self.assertEqual(descriptor.label_type.qualifier, "z")
        self.assertEqual(descriptor.label_type.unit, LabelUnit.METERS)
        self.assertEqual(descriptor.label_schema.encoding, LabelEncoding.RAW)
        self.assertEqual(descriptor.label_schema.dtype, np.dtype("float32"))
        self.assertEqual(descriptor.label_schema.shape_suffix, ())
        self.assertEqual(descriptor.label_source, LabelSource.AUTOLABEL)
        self.assertEqual(descriptor.to_dict(), ref_descriptor.to_dict())

        # Verify counts and timestamps
        self.assertEqual(reader.labels_count, 2)
        np.testing.assert_array_equal(
            reader.timestamps_us,
            np.array([1_000_000, 2_000_000], dtype=np.uint64),
        )

        # Verify data via get_label()
        np.testing.assert_array_almost_equal(reader.get_label(1_000_000).get_data(), depth1)
        np.testing.assert_array_almost_equal(reader.get_label(2_000_000).get_data(), depth2)

        # RAW encoding should return None for get_encoded_data
        self.assertIsNone(reader.get_label(1_000_000).get_encoded_data())

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 2. test_raw_optical_flow_roundtrip
    # ------------------------------------------------------------------
    def test_raw_optical_flow_roundtrip(self) -> None:
        """Write RAW float32 optical flow with shape_suffix=(2,), verify shape and data."""

        writer, store_writer, tmpdir = self._make_writer(
            CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.FLOW_OPTICAL_FORWARD_PX,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    shape_suffix=(2,),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            ),
        )

        flow = np.random.default_rng().random((48, 64, 2), dtype=np.float32) * 10.0
        writer.store_label(data=flow, timestamp_us=500_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["flow.optical_forward@front"]

        loaded = reader.get_label(500_000).get_data()
        self.assertEqual(loaded.shape, (48, 64, 2))
        np.testing.assert_array_almost_equal(loaded, flow)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 3. test_image_encoded_segmentation_roundtrip
    # ------------------------------------------------------------------
    def test_image_encoded_segmentation_roundtrip(self) -> None:
        """Create a uint8 mask, encode as PNG, store as IMAGE_ENCODED, verify round-trip."""

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="left",
                label_type=LabelType.SEGMENTATION_SEMANTIC,
                label_schema=LabelSchema(
                    dtype=np.dtype("uint8"),
                    encoding=LabelEncoding.IMAGE_ENCODED,
                    encoded_format="png",
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        mask = np.random.default_rng().integers(0, 10, size=(32, 48), dtype=np.uint8)
        PILImage.fromarray(mask, mode="L").save(buf := io.BytesIO(), format="PNG")
        png_bytes = buf.getvalue()

        writer.store_label(data=png_bytes, timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["segmentation.semantic@left"]

        # Verify decoded data matches original
        label = reader.get_label(1_000_000)
        decoded = label.get_data()
        self.assertEqual(decoded.dtype, descriptor.label_schema.dtype)
        np.testing.assert_array_equal(decoded, mask)

        # Verify encoded data round-trips
        encoded = label.get_encoded_data()
        self.assertIsNotNone(encoded)
        self.assertEqual(encoded, png_bytes)

        tmpdir.cleanup()

    def test_image_encoded_labels_decode_as_ncore_20_1(self) -> None:
        """Palette and bilevel labels decode to their values as stored, [H, W] of the schema's dtype: the values of
        ncore 20.1 (np.asarray(PIL.Image.open(...), dtype=schema.dtype))"""
        rng = np.random.default_rng(6)
        palette = PILImage.fromarray(rng.integers(0, 20, (32, 48), dtype=np.uint8), mode="L").convert("P")
        palette.putpalette(list(rng.integers(0, 256, 3 * 256, dtype=np.uint8)))
        bilevel = PILImage.fromarray(rng.integers(0, 2, (32, 48), dtype=np.uint8) * 255, mode="L").convert("1")
        for name, image, dtype in (
            ("palette", palette, "uint8"),
            ("bilevel", bilevel, "uint8"),
            ("bool", bilevel, "bool"),
        ):
            with self.subTest(name=name):
                writer, store_writer, tmpdir = self._make_writer(
                    CameraLabelDescriptor(
                        camera_id="left",
                        label_type=LabelType.SEGMENTATION_SEMANTIC,
                        label_schema=LabelSchema(
                            dtype=np.dtype(dtype), encoding=LabelEncoding.IMAGE_ENCODED, encoded_format="png"
                        ),
                        label_source=LabelSource.AUTOLABEL,
                    )
                )
                image.save(buf := io.BytesIO(), format="PNG")
                writer.store_label(data=buf.getvalue(), timestamp_us=1_000_000)
                label = self._finalize_and_open_readers(store_writer)["segmentation.semantic@left"].get_label(1_000_000)
                expected = np.asarray(PILImage.open(io.BytesIO(buf.getvalue())), dtype=np.dtype(dtype))
                for decoded in (label.get_data(), asyncio.run(label.get_data_async())):
                    self.assertEqual(decoded.dtype, np.dtype(dtype))
                    np.testing.assert_array_equal(decoded, expected)
                tmpdir.cleanup()

    def test_image_encoded_16_bit_labels_decode_with_decoders(self) -> None:
        """Image-encoded labels decode with image decoders (the default ones, or those of the read): 16-bit PNG labels
        to uint16 arrays [H, W] (as ncore 20.1), also asynchronously"""
        writer, store_writer, tmpdir = self._make_writer(
            CameraLabelDescriptor(
                camera_id="left",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("uint16"), encoding=LabelEncoding.IMAGE_ENCODED, encoded_format="png"
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )
        depth = np.random.default_rng(3).integers(0, 2**16, size=(32, 48), dtype=np.int64).astype(np.uint16)
        image = PILImage.fromarray(depth)
        if image.mode != "I;16":
            image = image.convert("I;16")
        image.save(buf := io.BytesIO(), format="PNG")
        writer.store_label(data=buf.getvalue(), timestamp_us=1_000_000)
        label = self._finalize_and_open_readers(store_writer)["depth.z@left"].get_label(1_000_000)

        for decoded in (label.get_data(), asyncio.run(label.get_data_async())):
            self.assertEqual(decoded.dtype, np.uint16)
            self.assertEqual(decoded.shape, (32, 48))
            np.testing.assert_array_equal(decoded, depth)

        decoded_images: List[EncodedImage] = []

        class _Decoder:
            device = Device.CPU

            def supports(self, encoding: ImageEncoding) -> bool:
                return True

            def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
                raise AssertionError("labels decode to their values as stored")

            def decode_image_values(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
                decoded_images.extend(images)
                return [np.full((32, 48, 1), 7, dtype=np.uint16) for _ in images]

        decoders: CameraDecoders = {"image": [_Decoder()]}
        for decoded in (label.get_data(decoders=decoders), asyncio.run(label.get_data_async(decoders=decoders))):
            np.testing.assert_array_equal(decoded, np.full((32, 48), 7, dtype=np.uint16))
        self.assertEqual([image.encoding.codec for image in decoded_images], [ImageEncoding.Codec.PNG] * 2)
        with self.assertRaisesRegex(LookupError, "png"):
            label.get_data(decoders={"image": []})
        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 4. test_quantized_depth_roundtrip
    # ------------------------------------------------------------------
    def test_quantized_depth_roundtrip(self) -> None:
        """Store float32 depth with quantization to uint16, verify dequantized read is close to original."""

        quant = QuantizationParams(
            quantized_dtype=np.dtype("uint16"),
            scale=0.001,
            offset=0.0,
        )

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    shape_suffix=(),
                    encoding=LabelEncoding.RAW,
                    quantization=quant,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        # Original data in range [0, 65.535] so it fits uint16 after quantization.
        # Seed the RNG so the test is deterministic and not flaky across CI runs.
        max_value = 60.0
        original = np.random.default_rng(0).random((32, 48), dtype=np.float32) * max_value

        writer.store_label(data=original, timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers[descriptor.default_instance_name]

        dequantized = reader.get_label(1_000_000).get_data()

        # Ideal quantization error is at most 0.5 * scale. Both `original` and the
        # dequantized output are float32, so each carries up to ~max_value * eps_f32
        # of representation error on top of the rounding error. Allow for that margin
        # so the bound is not violated by float32 rounding alone.
        atol = 0.5 * quant.scale + 2.0 * max_value * float(np.finfo(np.float32).eps)
        np.testing.assert_allclose(dequantized, original, atol=atol, rtol=0)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 4b. test_quantized_depth_with_offset
    # ------------------------------------------------------------------
    def test_quantized_depth_with_offset(self) -> None:
        """Store float32 depth with non-zero offset quantization, verify roundtrip."""

        quant = QuantizationParams(
            quantized_dtype=np.dtype("int16"),
            scale=0.01,
            offset=-100.0,
        )

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    shape_suffix=(),
                    encoding=LabelEncoding.RAW,
                    quantization=quant,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        # Data in range [-100, 227.67] maps to int16 range [0, 32767].
        # Seed the RNG so the test is deterministic and not flaky across CI runs.
        original = (np.random.default_rng(0).random((16, 24), dtype=np.float32) * 300.0) - 100.0

        writer.store_label(data=original, timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers[descriptor.default_instance_name]

        dequantized = reader.get_label(1_000_000).get_data()
        np.testing.assert_allclose(dequantized, original, atol=quant.scale, rtol=0)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 4c. test_quantized_float32_intermediate
    # ------------------------------------------------------------------
    def test_quantized_float32_intermediate(self) -> None:
        """Verify quantization works with float32 intermediate for uint16 data."""

        quant = QuantizationParams(
            quantized_dtype=np.dtype("uint16"),
            scale=0.001,
            offset=0.0,
            intermediate_dtype=np.dtype("float32"),
        )

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    shape_suffix=(),
                    encoding=LabelEncoding.RAW,
                    quantization=quant,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        # Seed the RNG so the test is deterministic and not flaky across CI runs.
        original = np.random.default_rng(0).random((16, 24), dtype=np.float32) * 60.0

        writer.store_label(data=original, timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers[descriptor.default_instance_name]

        dequantized = reader.get_label(1_000_000).get_data()

        # float32 intermediate introduces slightly more error than float64 due to
        # limited mantissa precision in the division; allow 1 LSB tolerance
        np.testing.assert_allclose(dequantized, original, atol=1.0 * quant.scale, rtol=0)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 4d. test_quantization_params_rejects_float_dtype
    # ------------------------------------------------------------------
    def test_quantization_params_rejects_float_dtype(self) -> None:
        """QuantizationParams must reject non-integer quantized_dtype."""

        with self.assertRaisesRegex(ValueError, "quantized_dtype must be an integer type"):
            QuantizationParams(quantized_dtype=np.dtype("float32"), scale=1.0, offset=0.0)
        with self.assertRaisesRegex(ValueError, "quantized_dtype must be an integer type"):
            QuantizationParams(quantized_dtype=np.dtype("float64"), scale=1.0, offset=0.0)

    # ------------------------------------------------------------------
    # 4e. test_quantization_params_rejects_non_float_intermediate
    # ------------------------------------------------------------------
    def test_quantization_params_rejects_non_float_intermediate(self) -> None:
        """QuantizationParams must reject non-floating intermediate_dtype."""

        with self.assertRaisesRegex(ValueError, "intermediate_dtype must be a floating type"):
            QuantizationParams(
                quantized_dtype=np.dtype("uint16"), scale=1.0, offset=0.0, intermediate_dtype=np.dtype("int32")
            )
        with self.assertRaisesRegex(ValueError, "intermediate_dtype must be a floating type"):
            QuantizationParams(
                quantized_dtype=np.dtype("uint16"), scale=1.0, offset=0.0, intermediate_dtype=np.dtype("uint8")
            )

    # ------------------------------------------------------------------
    # 5. test_multiple_label_types_per_camera
    # ------------------------------------------------------------------
    def test_multiple_label_types_per_camera(self) -> None:
        """Register both depth and segmentation writers for the same camera, verify both readers exist."""

        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "multi-label-seq"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type="directory",
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        depth_schema = LabelSchema(
            dtype=np.dtype("float32"),
            encoding=LabelEncoding.RAW,
        )
        seg_schema = LabelSchema(
            dtype=np.dtype("uint8"),
            encoding=LabelEncoding.IMAGE_ENCODED,
            encoded_format="png",
        )

        depth_descriptor = CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.DEPTH_Z_M,
            label_schema=depth_schema,
            label_source=LabelSource.AUTOLABEL,
        )
        seg_descriptor = CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.SEGMENTATION_SEMANTIC,
            label_schema=seg_schema,
            label_source=LabelSource.AUTOLABEL,
        )

        self.assertEqual("depth.z@front", depth_descriptor.default_instance_name)
        self.assertEqual("segmentation.semantic@front", seg_descriptor.default_instance_name)

        depth_writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            depth_descriptor.default_instance_name,
            descriptor=depth_descriptor,
        )
        seg_writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            seg_descriptor.default_instance_name,
            descriptor=seg_descriptor,
        )

        depth_writer.store_label(data=np.ones((16, 16), dtype=np.float32), timestamp_us=1_000_000)

        mask = np.zeros((16, 16), dtype=np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(mask, mode="L").save(buf, format="PNG")
        seg_writer.store_label(data=buf.getvalue(), timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        self.assertIn("depth.z@front", readers)
        self.assertIn("segmentation.semantic@front", readers)
        self.assertEqual(readers["depth.z@front"].label_descriptor.camera_id, "front")
        self.assertEqual(readers["segmentation.semantic@front"].label_descriptor.camera_id, "front")

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 6. test_sparse_label_coverage
    # ------------------------------------------------------------------
    def test_sparse_label_coverage(self) -> None:
        """Store labels at only 2 out of many possible timestamps, verify timestamps_us is sorted."""

        writer, store_writer, tmpdir = self._make_writer(
            CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        # Store in non-sorted order
        writer.store_label(data=np.ones((8, 8), dtype=np.float32), timestamp_us=5_000_000)
        writer.store_label(data=np.ones((8, 8), dtype=np.float32), timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["depth.z@front"]

        self.assertEqual(reader.labels_count, 2)
        timestamps_us = reader.timestamps_us
        # Must be sorted
        self.assertTrue(np.all(timestamps_us[:-1] <= timestamps_us[1:]))
        np.testing.assert_array_equal(timestamps_us, np.array([1_000_000, 5_000_000], dtype=np.uint64))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 7. test_forward_compat_unknown_label_type
    # ------------------------------------------------------------------
    def test_forward_compat_unknown_label_type(self) -> None:
        """Use a custom label type with OTHER category; reader should round-trip correctly."""

        custom_type = LabelType(LabelCategory.OTHER, "some_future")

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=custom_type,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            ),
            instance_name=(instance_name := "some-other-instance-name"),
        )

        self.assertEqual(descriptor.default_instance_name, "other.some_future@front")

        writer.store_label(data=np.ones((8, 8), dtype=np.float32), timestamp_us=1_000_000)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers[instance_name]

        self.assertEqual(reader.label_descriptor.label_type.category, LabelCategory.OTHER)
        self.assertEqual(reader.label_descriptor.label_type.qualifier, "some_future")
        self.assertEqual(reader.label_descriptor.label_type, custom_type)

        # Data should still be readable
        data = reader.get_label(1_000_000).get_data()
        np.testing.assert_array_equal(data, np.ones((8, 8), dtype=np.float32))

        tmpdir.cleanup()

    def test_forward_compat_unknown_category(self) -> None:
        """An unknown category string in LabelType resolution should give LabelCategory.UNKNOWN."""

        # Test the LabelCategory.resolve() mechanism directly
        self.assertEqual(LabelCategory.resolve("TOTALLY_NEW_CATEGORY"), LabelCategory.UNKNOWN)
        self.assertEqual(LabelCategory.resolve("DEPTH"), LabelCategory.DEPTH)

        # Construct a LabelType with UNKNOWN category (simulating what the reader would produce)
        lt = LabelType(LabelCategory.resolve("TOTALLY_NEW_CATEGORY"), "v2")
        self.assertEqual(lt.category, LabelCategory.UNKNOWN)
        self.assertEqual(lt.qualifier, "v2")
        self.assertIsNone(lt.unit)

        # Ensure the round-trip through to_dict/from_dict preserves UNKNOWN
        d = lt.to_dict()
        self.assertEqual(d["category"], "UNKNOWN")
        self.assertEqual(d["qualifier"], "v2")
        rt = LabelType.from_dict(d)
        self.assertEqual(rt.category, LabelCategory.UNKNOWN)
        self.assertEqual(rt.qualifier, "v2")

    # ------------------------------------------------------------------
    # 8. test_reject_empty_camera_id
    # ------------------------------------------------------------------
    def test_reject_empty_camera_id(self) -> None:
        """Passing an empty camera_id should raise ValueError."""

        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "reject-at-seq"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        with self.assertRaisesRegex(ValueError, "camera_id should be a non-empty string"):
            store_writer.register_component_writer(
                CameraLabelsComponent.Writer,
                "depth.z@front",
                descriptor=CameraLabelDescriptor(
                    camera_id="",
                    label_type=LabelType.DEPTH_Z_M,
                    label_schema=LabelSchema(
                        dtype=np.dtype("float32"),
                        encoding=LabelEncoding.RAW,
                    ),
                    label_source=LabelSource.EXTERNAL,
                ),
            )

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 9. test_per_label_generic_meta_data
    # ------------------------------------------------------------------
    def test_per_label_generic_meta_data(self) -> None:
        """Store labels with per-label and component-level generic metadata, verify round-trip."""

        component_meta: JsonDocument = {"source": "ground_truth", "version": 2}
        writer, store_writer, tmpdir = self._make_writer(
            CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            ),
            generic_meta_data=component_meta,
        )

        per_label_meta: JsonDocument = {"quality": 0.95, "annotator": "auto"}
        writer.store_label(
            data=np.ones((8, 8), dtype=np.float32),
            timestamp_us=1_000_000,
            generic_meta_data=per_label_meta,
        )

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["depth.z@front"]

        # Component-level generic_meta_data
        self.assertEqual(reader.generic_meta_data, component_meta)

        # Per-label generic_meta_data via get_label()
        label = reader.get_label(1_000_000)
        self.assertEqual(label.generic_meta_data, per_label_meta)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 10. test_label_handle_deferred_decoding
    # ------------------------------------------------------------------
    def test_label_handle_deferred_decoding(self) -> None:
        """Get a CameraLabelHandle via get_label(), verify its schema, then call get_data() and get_encoded_data()."""

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        depth = np.random.default_rng().random((16, 16), dtype=np.float32)
        generic_meta_data: JsonDocument = {"info": "test label"}
        writer.store_label(data=depth, timestamp_us=1_000_000, generic_meta_data=generic_meta_data)

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["depth.z@front"]

        handle = reader.get_label(1_000_000)
        self.assertEqual(handle.descriptor, descriptor)
        self.assertEqual(handle.timestamp_us, 1_000_000)
        self.assertEqual(handle.generic_meta_data, generic_meta_data)

        np.testing.assert_array_almost_equal(handle.get_data(), depth)
        self.assertIsNone(handle.get_encoded_data())

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 10b. test_reader_open_is_lazy
    # ------------------------------------------------------------------
    def test_reader_open_is_lazy(self) -> None:
        """Opening label readers must not read timestamp chunks or decode descriptors until first use."""

        writer, store_writer, tmpdir = self._make_writer(
            descriptor := CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )
        depth = np.ones((8, 8), dtype=np.float32)
        writer.store_label(data=depth, timestamp_us=2_000_000)
        writer.store_label(data=depth, timestamp_us=1_000_000)
        store_paths = store_writer.finalize()

        # Record every store key read and every descriptor decode
        read_keys: List[str] = []

        def timestamp_chunk_reads() -> int:
            return sum(
                key.endswith(("timestamps_us/0", "timestamps_us/c/0")) for key in read_keys
            )  # (zarr format v2 / v3)

        # Nested instead of parenthesized context managers, which Python 3.8 doesn't support
        from_dict = CameraLabelDescriptor.from_dict
        with _record_store_reads(self.store_type, read_keys):
            with mock.patch.object(CameraLabelDescriptor, "from_dict", wraps=from_dict) as from_dict_mock:
                reader = SequenceComponentGroupsReader(component_group_paths=store_paths).open_component_readers(
                    CameraLabelsComponent.Reader
                )["depth.z@front"]

                # Nothing loaded on open
                self.assertEqual(timestamp_chunk_reads(), 0)
                self.assertEqual(from_dict_mock.call_count, 0)

                # Loaded once on first use, then cached
                np.testing.assert_array_equal(reader.timestamps_us, np.array([1_000_000, 2_000_000], dtype=np.uint64))
                self.assertEqual(reader.labels_count, 2)
                np.testing.assert_array_equal(reader.get_label(1_000_000).get_data(), depth)
                self.assertEqual(timestamp_chunk_reads(), 1)

                self.assertEqual(reader.label_descriptor, descriptor)
                self.assertEqual(reader.get_label(2_000_000).descriptor, descriptor)
                self.assertEqual(from_dict_mock.call_count, 1)

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 11. test_empty_writer_finalize
    # ------------------------------------------------------------------
    def test_empty_writer_finalize(self) -> None:
        """Finalize with no labels stored; verify labels_count=0 and timestamps_us is empty."""

        _, store_writer, tmpdir = self._make_writer(
            CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(
                    dtype=np.dtype("float32"),
                    encoding=LabelEncoding.RAW,
                ),
                label_source=LabelSource.AUTOLABEL,
            )
        )

        readers = self._finalize_and_open_readers(store_writer)
        reader = readers["depth.z@front"]

        self.assertEqual(reader.labels_count, 0)
        np.testing.assert_array_equal(reader.timestamps_us, np.array([], dtype=np.uint64))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 12. test_schema_json_roundtrip
    # ------------------------------------------------------------------
    def test_schema_json_roundtrip(self) -> None:
        """Create a LabelSchema with all fields set, round-trip through to_dict()/from_dict()."""

        quant = QuantizationParams(
            quantized_dtype=np.dtype("uint16"),
            scale=0.001,
            offset=-5.0,
        )
        original = LabelSchema(
            dtype=np.dtype("float32"),
            shape_suffix=(2,),
            encoding=LabelEncoding.RAW,
            quantization=quant,
        )

        serialized = original.to_dict()
        deserialized = LabelSchema.from_dict(serialized)

        self.assertEqual(deserialized.dtype, original.dtype)
        self.assertEqual(deserialized.shape_suffix, original.shape_suffix)
        self.assertEqual(deserialized.encoding, original.encoding)
        self.assertEqual(deserialized.encoded_format, original.encoded_format)

        # Quantization
        self.assertIsNotNone(deserialized.quantization)
        quantization = unpack_optional(deserialized.quantization)
        self.assertEqual(quantization.quantized_dtype, quant.quantized_dtype)
        self.assertEqual(quantization.intermediate_dtype, quant.intermediate_dtype)
        self.assertAlmostEqual(quantization.scale, quant.scale)
        self.assertAlmostEqual(quantization.offset, quant.offset)

        # Also test with None quantization
        minimal = LabelSchema(
            dtype=np.dtype("uint8"),
            encoding=LabelEncoding.IMAGE_ENCODED,
            encoded_format="png",
        )
        rt = LabelSchema.from_dict(minimal.to_dict())
        self.assertEqual(rt.dtype, np.dtype("uint8"))
        self.assertEqual(rt.encoding, LabelEncoding.IMAGE_ENCODED)
        self.assertIsNone(rt.quantization)


class TestReaderOpening(unittest.TestCase):
    """Component stores are opened concurrently, their hierarchies sequentially on the calling thread"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
        )
        for name in ("a", "b", "c"):
            writer.register_component_writer(PosesComponent.Writer, name, f"poses_{name}").store_static_pose(
                "x", "y", np.eye(4, dtype=np.float32)
            )
        self.store_paths = writer.finalize()

    def tearDown(self):
        self._tmp.cleanup()

    def test_hierarchies_are_opened_on_the_calling_thread(self):
        threads = []
        open_root_group = stores.Store.open_root_group

        def recording_open_root_group(store: stores.Store, *, consolidated: bool = True) -> nodes.Group:
            threads.append(threading.current_thread())
            return open_root_group(store, consolidated=consolidated)

        with mock.patch.object(stores.Store, "open_root_group", autospec=True, side_effect=recording_open_root_group):
            reader = SequenceComponentGroupsReader(self.store_paths, max_concurrent_requests=4)
        self.assertEqual(len(threads), len(self.store_paths))
        self.assertEqual(set(threads), {threading.current_thread()})
        self.assertEqual(sorted(reader.open_component_readers(PosesComponent.Reader)), ["a", "b", "c"])

    def test_max_concurrent_requests_bounds_the_threads(self):
        """max_concurrent_requests is the size of the thread pool of the synchronous opening (positive or None)"""
        pool = concurrent.futures.ThreadPoolExecutor
        for max_concurrent_requests in (1, 2, None):
            with self.subTest(max_concurrent_requests=max_concurrent_requests):
                with mock.patch.object(concurrent.futures, "ThreadPoolExecutor", side_effect=pool) as executor:
                    SequenceComponentGroupsReader(self.store_paths, max_concurrent_requests=max_concurrent_requests)
                executor.assert_called_once_with(max_workers=max_concurrent_requests)
        for max_concurrent_requests in (0, -1):
            with self.subTest(max_concurrent_requests=max_concurrent_requests):
                with self.assertRaisesRegex(ValueError, "max_concurrent_requests needs to be positive"):
                    SequenceComponentGroupsReader(self.store_paths, max_concurrent_requests=max_concurrent_requests)

    def test_hierarchies_are_opened_while_stores_are_opened(self):
        """The hierarchy of an opened store is opened while the remaining stores are still being opened"""
        events: List[str] = []
        opened = threading.Event()
        open_root_group = stores.Store.open_root_group
        init = stores.IndexedTarZarrStore.__init__

        def recording_init(store: stores.IndexedTarZarrStore, path: Any, *args: Any, **kwargs: Any) -> None:
            if str(path).endswith(self.store_paths[-1].name):
                # (the last store waits for the hierarchy of the first store to be opened)
                self.assertTrue(opened.wait(timeout=10))
            init(store, path, *args, **kwargs)
            events.append(f"store {UPath(path).name}")

        def recording_open_root_group(store: stores.Store, *, consolidated: bool = True) -> nodes.Group:
            events.append("hierarchy")
            opened.set()
            return open_root_group(store, consolidated=consolidated)

        with mock.patch.object(stores.IndexedTarZarrStore, "__init__", autospec=True, side_effect=recording_init):
            with mock.patch.object(
                stores.Store, "open_root_group", autospec=True, side_effect=recording_open_root_group
            ):
                SequenceComponentGroupsReader(self.store_paths, max_concurrent_requests=len(self.store_paths))
        last = events.index(f"store {self.store_paths[-1].name}")
        self.assertIn("hierarchy", events[:last])


class _BlockingRequestsFail(contextlib.ExitStack):
    """Fails blocking requests while active: synchronous requests of RemoteFileSystem (its synchronous wrappers, and
    file objects), and blocking opening of archives"""

    def __enter__(self) -> "_BlockingRequestsFail":
        super().__enter__()
        for name in ("cat_file", "info", "_open"):
            self.enter_context(
                mock.patch.object(RemoteFileSystem, name, side_effect=AssertionError(f"blocking request ({name})"))
            )
        # (the blocking constructor, e.g. run on a worker thread, which waits for the requests of the index read)
        self.enter_context(
            mock.patch.object(IndexedTarArchive, "__init__", side_effect=AssertionError("blocking archive opening"))
        )
        return self


class TestRemoteReaderOpening(unittest.TestCase):
    """Remote sequences are opened with one request per component store (and of the sequence meta-data file)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
        )
        for name in ("a", "b", "c"):
            writer.register_component_writer(PosesComponent.Writer, name, f"poses_{name}").store_static_pose(
                "x", "y", np.eye(4, dtype=np.float32)
            )
        self.store_paths = writer.finalize()
        RemoteFileSystem.all_requests = []

    def tearDown(self):
        RemoteFileSystem.all_requests = None
        self._tmp.cleanup()

    @staticmethod
    def _remote(path: UPath) -> UPath:
        return UPath(f"{RemoteFileSystem.protocol}://{path}")

    def test_one_request_per_store(self):
        reader = SequenceComponentGroupsReader([self._remote(path) for path in self.store_paths])
        self.assertEqual(sorted(reader.open_component_readers(PosesComponent.Reader)), ["a", "b", "c"])
        self.assertEqual(
            sorted(unpack_optional(RemoteFileSystem.all_requests)),
            sorted(("cat", path.name) for path in self.store_paths),
        )

    def test_missing_archive(self):
        with self.assertRaises(FileNotFoundError):
            SequenceComponentGroupsReader([self._remote(UPath(self._tmp.name) / "missing.zarr.itar")])

    @staticmethod
    def _no_blocking_requests() -> Any:
        """Fails requests issued synchronously (e.g., a blocking `cat_file` instead of an awaited `_cat_file`, or a file
        object): asynchronous opening only issues requests of the filesystem's coroutines on its event loop"""
        return _BlockingRequestsFail()

    def _assert_same_reader(self, reader: SequenceComponentGroupsReader, expected: SequenceComponentGroupsReader):
        self.assertEqual(reader.sequence_id, expected.sequence_id)
        self.assertEqual(reader.sequence_timestamp_interval_us, expected.sequence_timestamp_interval_us)
        self.assertEqual(reader.generic_meta_data, expected.generic_meta_data)
        self.assertEqual(reader.component_store_paths, expected.component_store_paths)
        poses, expected_poses = (r.open_component_readers(PosesComponent.Reader) for r in (reader, expected))
        self.assertEqual(sorted(poses), sorted(expected_poses))
        for name, poses_reader in poses.items():
            self.assertEqual(
                [(edge, pose.tolist()) for edge, pose in poses_reader.get_static_poses()],
                [(edge, pose.tolist()) for edge, pose in expected_poses[name].get_static_poses()],
            )

    def test_open_async(self):
        """Asynchronous opening: the same reader, with one request per store (the consolidated metadata is part of the
        tail read) and without blocking reads"""
        paths = [self._remote(path) for path in self.store_paths]
        expected = SequenceComponentGroupsReader(paths)
        RemoteFileSystem.all_requests = []
        with self._no_blocking_requests():
            reader = asyncio.run(SequenceComponentGroupsReader.open_async(paths))
        self.assertEqual(
            sorted(unpack_optional(RemoteFileSystem.all_requests)),
            sorted(("cat", path.name) for path in self.store_paths),
        )
        self._assert_same_reader(reader, expected)

    def test_open_async_consolidated_metadata_outside_of_the_tail_read(self):
        """The consolidated metadata record is fetched asynchronously when opening, if it's not part of the tail read"""
        paths = [self._remote(path) for path in self.store_paths]
        RemoteFileSystem.all_requests = []
        with self._no_blocking_requests():
            reader = asyncio.run(SequenceComponentGroupsReader.open_async(paths, itar_index_tail_read_size=512))
        # (the index and the consolidated metadata record of each store)
        self.assertEqual(len(unpack_optional(RemoteFileSystem.all_requests)), 3 * len(self.store_paths))
        self._assert_same_reader(reader, SequenceComponentGroupsReader(paths))

    def test_open_async_local_and_directory_stores(self):
        expected = SequenceComponentGroupsReader(self.store_paths)
        self._assert_same_reader(asyncio.run(SequenceComponentGroupsReader.open_async(self.store_paths)), expected)
        directory = UPath(self._tmp.name) / "directory"
        writer = SequenceComponentGroupsWriter(
            output_dir_path=directory,
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
            store_type="directory",
        )
        writer.register_component_writer(PosesComponent.Writer, "a", "poses_a").store_static_pose(
            "x", "y", np.eye(4, dtype=np.float32)
        )
        directory_paths = writer.finalize()
        self._assert_same_reader(
            asyncio.run(SequenceComponentGroupsReader.open_async(directory_paths)),
            SequenceComponentGroupsReader(directory_paths),
        )

    def test_open_async_max_concurrent_requests(self):
        """At most `max_concurrent_requests` stores are opened at once: per reader, or shared via a semaphore"""
        paths = [self._remote(path) for path in self.store_paths]

        async def open_all(limit: Any, sequences: int) -> List[SequenceComponentGroupsReader]:
            return list(
                await asyncio.gather(
                    *(
                        SequenceComponentGroupsReader.open_async(paths, max_concurrent_requests=limit)
                        for _ in range(sequences)
                    )
                )
            )

        in_flight, max_in_flight = 0, 0
        open_async = IndexedTarArchive.open_async

        async def counting_open_async(*args: Any, **kwargs: Any) -> IndexedTarArchive:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.01)
                return await open_async(*args, **kwargs)
            finally:
                in_flight -= 1

        for limit, sequences, expected_max in ((1, 1, 1), (2, 1, 2), (None, 1, 3), (None, 4, 12)):
            with self.subTest(limit=limit, sequences=sequences):
                max_in_flight = 0
                with mock.patch.object(IndexedTarArchive, "open_async", side_effect=counting_open_async):
                    readers = asyncio.run(open_all(limit, sequences))
                self.assertEqual(max_in_flight, expected_max)
                self.assertEqual(len(readers), sequences)

        async def open_shared(sequences: int) -> List[SequenceComponentGroupsReader]:
            return await open_all(asyncio.Semaphore(2), sequences)  # (a semaphore shared by all sequences)

        max_in_flight = 0
        with mock.patch.object(IndexedTarArchive, "open_async", side_effect=counting_open_async):
            self.assertEqual(len(asyncio.run(open_shared(4))), 4)
        self.assertEqual(max_in_flight, 2)

        with self.assertRaises(ValueError):
            asyncio.run(SequenceComponentGroupsReader.open_async(paths, max_concurrent_requests=0))

    def test_open_async_errors(self):
        with self.assertRaises(FileNotFoundError):
            asyncio.run(
                SequenceComponentGroupsReader.open_async([self._remote(UPath(self._tmp.name) / "missing.zarr.itar")])
            )
        with self.assertRaisesRegex(RuntimeError, "loaded multiple times"):
            asyncio.run(SequenceComponentGroupsReader.open_async([self._remote(self.store_paths[0])] * 2))


class TestReaderIndexTailRetention(unittest.TestCase):
    """Readers release the index tail reads of their archives once the hierarchies are opened (as per
    itar_index_tail_retention, by default if opened from their consolidated metadata)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
        )
        for name in ("a", "b"):
            writer.register_component_writer(PosesComponent.Writer, name, f"poses_{name}").store_static_pose(
                "x", "y", np.eye(4, dtype=np.float32)
            )
        self.store_paths = writer.finalize()

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def _tails(reader: SequenceComponentGroupsReader) -> List[int]:
        """The sizes of the index tail reads held by the archives of the reader"""
        return [
            len(unpack_optional(cast(stores.IndexedTarZarrStore, root.store).archive._index).tail.data)
            for root, _ in reader._component_stores.values()
        ]

    def _assert_reads(self, reader: SequenceComponentGroupsReader) -> None:
        poses = reader.open_component_readers(PosesComponent.Reader)
        self.assertEqual(sorted(poses), ["a", "b"])
        for poses_reader in poses.values():
            self.assertEqual([edge for edge, _ in poses_reader.get_static_poses()], [("x", "y")])

    def test_unsupported_index_tail_retention(self):
        """Unsupported values raise when opening a reader, also of sequences without .itar stores"""
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name) / "directory",
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
            store_type="directory",
        )
        writer.register_component_writer(PosesComponent.Writer, "a", "poses_a").store_static_pose(
            "x", "y", np.eye(4, dtype=np.float32)
        )
        directory_paths = writer.finalize()
        for paths in (self.store_paths, directory_paths):
            for open_reader in (
                lambda: SequenceComponentGroupsReader(paths, itar_index_tail_retention=cast(Any, "release")),
                lambda: asyncio.run(
                    SequenceComponentGroupsReader.open_async(paths, itar_index_tail_retention=cast(Any, "KEEP"))
                ),
            ):
                with self.assertRaisesRegex(ValueError, "unsupported index tail retention"):
                    open_reader()

    @parameterized.expand(
        [
            ("default", {}, True, False),
            ("default unconsolidated", {}, False, True),
            ("release", {"itar_index_tail_retention": "release_after_opening"}, True, False),
            # (the small archives fit into the tail read)
            ("complete", {"itar_index_tail_retention": "keep_complete_archives"}, True, True),
            ("keep", {"itar_index_tail_retention": "keep"}, True, True),
            (
                "release unconsolidated",
                {"itar_index_tail_retention": "release_after_opening"},
                False,
                False,
            ),
            ("keep unconsolidated", {"itar_index_tail_retention": "keep"}, False, True),
        ]
    )
    def test_index_tail_retention(self, _: str, kwargs: Dict[str, Any], open_consolidated: bool, kept: bool):
        readers = [
            SequenceComponentGroupsReader(self.store_paths, open_consolidated=open_consolidated, **kwargs),
            asyncio.run(
                SequenceComponentGroupsReader.open_async(
                    self.store_paths, open_consolidated=open_consolidated, **kwargs
                )
            ),
        ]
        for reader in readers:
            tails = self._tails(reader)
            self.assertEqual(len(tails), 2)
            self.assertTrue(all(tails) if kept else not any(tails), tails)
            self._assert_reads(reader)


class TestReaderNodeCaches(unittest.TestCase):
    """Component readers cache the opened nodes of their component (sized by node_cache_size)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
        )
        lidar_writer = writer.register_component_writer(LidarSensorComponent.Writer, "lidar", "lidar")
        for i in range(4):
            direction = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float32), (5, 1))
            lidar_writer.store_frame(
                direction=direction,
                timestamp_us=np.full(5, 10 + i * 1_000_000, dtype=np.uint64),
                model_element=None,
                distance_m=np.full((1, 5), i, dtype=np.float32),
                intensity=np.ones((1, 5), dtype=np.float32),
                frame_timestamps_us=np.array([10 + i * 1_000_000, 20 + i * 1_000_000], dtype=np.uint64),
                generic_data={},
                generic_meta_data={},
            )
        self.store_paths = writer.finalize()

    def tearDown(self):
        self._tmp.cleanup()

    @parameterized.expand([(None,), (0,), (1,), (3,)])
    def test_node_cache_sizes(self, node_cache_size: Optional[int]):
        reader = SequenceComponentGroupsReader(self.store_paths, node_cache_size=node_cache_size)
        lidar = reader.open_component_readers(LidarSensorComponent.Reader)["lidar"]
        frames = [int(ts) for ts in lidar.frames_timestamps_us[:, 1]]
        for _ in range(2):
            for i, ts in enumerate(frames):
                np.testing.assert_array_equal(lidar.get_frame_ray_bundle_return_data(ts, "distance_m", 0), [i] * 5)

        cache = lidar._group.cache
        if node_cache_size == 0:
            self.assertIsNone(cache)
            return
        assert cache is not None
        self.assertEqual(cache.max_entries, node_cache_size)
        # every frame read opens the frame's returns group and its distance_m array
        accessed = ["lidars/lidar/frames"] + [
            f"lidars/lidar/frames/{ts}/ray_bundle_returns{suffix}" for ts in frames for suffix in ("", "/distance_m")
        ]
        if node_cache_size is None:
            self.assertEqual(sorted(cache.keys()), sorted(accessed))
        else:
            # the most recently used nodes only
            self.assertEqual(cache.keys(), accessed[-node_cache_size:])

    def test_invalid_node_cache_size(self):
        with self.assertRaises(ValueError):
            SequenceComponentGroupsReader(self.store_paths, node_cache_size=-1)


# ==============================================================================
# Tests for zero-dimension array support
# ==============================================================================


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestPosesDtypes(unittest.TestCase):
    """Poses are read with the dtype they were stored with"""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)

    @parameterized.expand([(np.float32,), (np.float64,)])
    def test_pose_dtypes(self, dtype: type) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(tmpdir),
                store_base_name="poses-dtypes",
                sequence_id="poses-dtypes",
                sequence_timestamp_interval_us=HalfClosedInterval(0, 2),
                store_type=self.store_type,
                zarr_format=self.zarr_format,
                generic_meta_data={},
            )
            T = np.eye(4, dtype=dtype)
            T[0, 3] = 0.1  # (not exactly representable: float32 / float64 values differ)
            writer.register_component_writer(PosesComponent.Writer, "poses").store_static_pose(
                "sensor", "rig", T
            ).store_dynamic_pose("rig", "world", np.stack([T, T]), np.array([0, 1], dtype=np.uint64))
            reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(PosesComponent.Reader)[
                "poses"
            ]

            static_pose = reader.get_static_pose("sensor", "rig")
            dynamic_poses, timestamps_us = reader.get_dynamic_pose("rig", "world")
            self.assertEqual(static_pose.dtype, np.dtype(dtype))
            self.assertEqual(dynamic_poses.dtype, np.dtype(dtype))
            self.assertEqual(timestamps_us.dtype, np.dtype(np.uint64))
            np.testing.assert_array_equal(static_pose, T)
            np.testing.assert_array_equal(dynamic_poses, np.stack([T, T]))
            # (consistent with the getters of all poses)
            self.assertEqual(dict(reader.get_static_poses())[("sensor", "rig")].dtype, np.dtype(dtype))
            self.assertEqual(dict(reader.get_dynamic_poses())[("rig", "world")][0].dtype, np.dtype(dtype))


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestZeroDimArraySupport(unittest.TestCase):
    """Tests that arrays with zero-length dimensions can be stored and read back correctly."""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

    # ------------------------------------------------------------------
    # 1. PointCloudsComponent: zero-point point cloud
    # ------------------------------------------------------------------
    def test_point_cloud_zero_points(self) -> None:
        """Write a PC with xyz.shape == (0, 3), attributes (0, ...), and generic_data (0,), verify roundtrip."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-pc-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        schemas = {
            "rgb": PointCloudsComponent.AttributeSchema(
                transform_type=PointCloud.AttributeTransformType.INVARIANT,
                dtype=np.dtype("uint8"),
                shape_suffix=(3,),
            ),
        }

        pc_writer = store_writer.register_component_writer(
            PointCloudsComponent.Writer,
            "empty_pc",
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
            attribute_schemas=schemas,
        )

        # Store a point cloud with zero points
        xyz = np.zeros((0, 3), dtype=np.float32)
        rgb = np.zeros((0, 3), dtype=np.uint8)

        pc_writer.store_pc(
            xyz=xyz,
            reference_frame_id="world",
            reference_frame_timestamp_us=1_000_000,
            attributes={"rgb": rgb},
            generic_data={"track_ids": np.zeros((0,), dtype=np.int32)},
            generic_meta_data={"empty": True},
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        pc_readers = reader.open_component_readers(PointCloudsComponent.Reader)
        pc_reader = pc_readers["empty_pc"]

        self.assertEqual(pc_reader.pcs_count, 1)
        np.testing.assert_array_equal(pc_reader.get_pc_xyz(0), xyz)
        self.assertEqual(pc_reader.get_pc_xyz(0).shape, (0, 3))
        np.testing.assert_array_equal(pc_reader.get_pc_attribute(0, "rgb"), rgb)
        self.assertEqual(pc_reader.get_pc_attribute(0, "rgb").shape, (0, 3))

        # generic data
        np.testing.assert_array_equal(pc_reader.get_pc_generic_data(0, "track_ids"), np.zeros((0,), dtype=np.int32))
        self.assertEqual(pc_reader.get_pc_generic_meta_data(0), {"empty": True})

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 2. PointCloudsComponent: zero-point PC with per-PC generic data of shape (0, K)
    # ------------------------------------------------------------------
    def test_point_cloud_zero_points_multidim_generic_data(self) -> None:
        """Write a zero-point PC with multi-dimensional generic data (0, 4)."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-pc-gd-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        pc_writer = store_writer.register_component_writer(
            PointCloudsComponent.Writer,
            "empty_pc_gd",
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
        )

        xyz = np.zeros((0, 3), dtype=np.float32)
        pc_writer.store_pc(
            xyz=xyz,
            reference_frame_id="sensor",
            reference_frame_timestamp_us=500_000,
            generic_data={"features": np.zeros((0, 4), dtype=np.float32)},
        )

        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        pc_readers = reader.open_component_readers(PointCloudsComponent.Reader)
        pc_reader = pc_readers["empty_pc_gd"]

        self.assertEqual(pc_reader.pcs_count, 1)
        result = pc_reader.get_pc_generic_data(0, "features")
        self.assertEqual(result.shape, (0, 4))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 3. LidarSensorComponent: zero rays
    # ------------------------------------------------------------------
    def test_lidar_zero_rays(self) -> None:
        """Store a lidar frame with n_rays=0, verify roundtrip."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-lidar-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        # Need poses for the sensor
        poses_writer = store_writer.register_component_writer(PosesComponent.Writer, "lidar_poses")
        poses_writer.store_static_pose(
            source_frame_id="lidar",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        lidar_writer = store_writer.register_component_writer(LidarSensorComponent.Writer, "lidar", "lidars")

        # Zero rays frame
        direction = np.zeros((0, 3), dtype=np.float32)
        timestamp_us = np.zeros((0,), dtype=np.uint64)
        # 1 return, 0 rays
        distance_m = np.zeros((1, 0), dtype=np.float32)
        intensity = np.zeros((1, 0), dtype=np.float32)
        frame_timestamps_us = np.array([0, 100_000], dtype=np.uint64)

        lidar_writer.store_frame(
            direction=direction,
            timestamp_us=timestamp_us,
            model_element=None,
            distance_m=distance_m,
            intensity=intensity,
            frame_timestamps_us=frame_timestamps_us,
            generic_data={},
            generic_meta_data={},
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)
        lidar_reader = lidar_readers["lidar"]

        # Verify frame exists
        self.assertEqual(len(lidar_reader.frames_timestamps_us), 1)
        frame_ts = lidar_reader.frames_timestamps_us[0, 1]  # end-of-frame timestamp
        self.assertEqual(lidar_reader.get_frame_ray_bundle_count(frame_ts), 0)

        # Read back ray data
        direction_read = lidar_reader.get_frame_ray_bundle_data(frame_ts, "direction")
        self.assertEqual(direction_read.shape, (0, 3))

        timestamp_read = lidar_reader.get_frame_ray_bundle_data(frame_ts, "timestamp_us")
        self.assertEqual(timestamp_read.shape, (0,))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 4. RadarSensorComponent: zero rays
    # ------------------------------------------------------------------
    def test_radar_zero_rays(self) -> None:
        """Store a radar frame with n_rays=0, verify roundtrip."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-radar-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        poses_writer = store_writer.register_component_writer(PosesComponent.Writer, "radar_poses")
        poses_writer.store_static_pose(
            source_frame_id="radar",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        radar_writer = store_writer.register_component_writer(RadarSensorComponent.Writer, "radar", "radars")

        # Zero rays frame
        direction = np.zeros((0, 3), dtype=np.float32)
        timestamp_us = np.zeros((0,), dtype=np.uint64)
        distance_m = np.zeros((1, 0), dtype=np.float32)
        frame_timestamps_us = np.array([0, 100_000], dtype=np.uint64)

        radar_writer.store_frame(
            direction=direction,
            timestamp_us=timestamp_us,
            distance_m=distance_m,
            frame_timestamps_us=frame_timestamps_us,
            generic_data={},
            generic_meta_data={},
        )

        # Finalize and read back
        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        radar_readers = reader.open_component_readers(RadarSensorComponent.Reader)
        radar_reader = radar_readers["radar"]

        self.assertEqual(len(radar_reader.frames_timestamps_us), 1)
        frame_ts = radar_reader.frames_timestamps_us[0, 1]
        self.assertEqual(radar_reader.get_frame_ray_bundle_count(frame_ts), 0)

        direction_read = radar_reader.get_frame_ray_bundle_data(frame_ts, "direction")
        self.assertEqual(direction_read.shape, (0, 3))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 5. CameraLabelsComponent: label with zero trailing shape_suffix dim
    # ------------------------------------------------------------------
    def test_camera_label_zero_shape_suffix_dim(self) -> None:
        """Write a camera label where shape_suffix has a zero dim (e.g., zero object annotations per pixel)."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-label-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        # shape_suffix=(0,) means the label is (H, W, 0) -- zero annotations per pixel
        descriptor = CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.DEPTH_Z_M,
            label_schema=LabelSchema(
                dtype=np.dtype("float32"),
                shape_suffix=(0,),
                encoding=LabelEncoding.RAW,
            ),
            label_source=LabelSource.AUTOLABEL,
        )

        writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            descriptor.default_instance_name,
            descriptor=descriptor,
        )

        # Data shape: (H, W, 0) -- H and W are non-zero, trailing dim is 0
        label_data = np.zeros((32, 48, 0), dtype=np.float32)
        writer.store_label(data=label_data, timestamp_us=1_000_000)

        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        label_readers = reader.open_component_readers(CameraLabelsComponent.Reader)
        instance_name = descriptor.default_instance_name
        self.assertIn(instance_name, label_readers)
        label_reader = label_readers[instance_name]

        self.assertEqual(label_reader.labels_count, 1)
        handle = label_reader.get_label(1_000_000)
        result = handle.get_data()
        self.assertEqual(result.shape, (32, 48, 0))

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 6. Component-level generic data with zero dim
    # ------------------------------------------------------------------
    def test_component_generic_data_zero_dim(self) -> None:
        """Write component-level generic data with zero dimensions at various positions in multi-dim arrays."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-generic-data-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "test_poses",
        )

        poses_writer.store_static_pose(
            source_frame_id="sensor",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        # Multiple arrays with zeros at different dimension positions
        empty_1d = np.zeros((0,), dtype=np.float32)  # single dim zero
        empty_leading = np.zeros((0, 5), dtype=np.int32)  # zero in leading dim
        empty_middle = np.zeros((3, 0, 4), dtype=np.float64)  # zero in middle dim
        empty_trailing = np.zeros((2, 7, 0), dtype=np.uint8)  # zero in trailing dim
        empty_multi = np.zeros((0, 0, 3), dtype=np.float32)  # multiple zero dims
        empty_all = np.zeros((0, 0, 0), dtype=np.int16)  # all dims zero

        poses_writer.set_generic_data(
            data={
                "empty_1d": empty_1d,
                "empty_leading": empty_leading,
                "empty_middle": empty_middle,
                "empty_trailing": empty_trailing,
                "empty_multi": empty_multi,
                "empty_all": empty_all,
            },
            meta_data={"note": "various zero-dim positions"},
        )

        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        poses_readers = reader.open_component_readers(PosesComponent.Reader)
        poses_reader = poses_readers["test_poses"]

        # Verify all shapes round-trip correctly
        self.assertEqual(poses_reader.get_generic_data("empty_1d").shape, (0,))
        self.assertEqual(poses_reader.get_generic_data("empty_leading").shape, (0, 5))
        self.assertEqual(poses_reader.get_generic_data("empty_middle").shape, (3, 0, 4))
        self.assertEqual(poses_reader.get_generic_data("empty_trailing").shape, (2, 7, 0))
        self.assertEqual(poses_reader.get_generic_data("empty_multi").shape, (0, 0, 3))
        self.assertEqual(poses_reader.get_generic_data("empty_all").shape, (0, 0, 0))

        # Verify dtypes are preserved
        self.assertEqual(poses_reader.get_generic_data("empty_1d").dtype, np.float32)
        self.assertEqual(poses_reader.get_generic_data("empty_leading").dtype, np.int32)
        self.assertEqual(poses_reader.get_generic_data("empty_middle").dtype, np.float64)
        self.assertEqual(poses_reader.get_generic_data("empty_trailing").dtype, np.uint8)
        self.assertEqual(poses_reader.get_generic_data("empty_multi").dtype, np.float32)
        self.assertEqual(poses_reader.get_generic_data("empty_all").dtype, np.int16)

        # Verify metadata
        self.assertEqual(poses_reader.generic_meta_data.get("note"), "various zero-dim positions")

        tmpdir.cleanup()

    # ------------------------------------------------------------------
    # 7. Per-frame generic data with zero dim (via sensor writer)
    # ------------------------------------------------------------------
    def test_per_frame_generic_data_zero_dim(self) -> None:
        """Write per-frame generic data with a zero-length dimension, verify roundtrip."""
        tmpdir = tempfile.TemporaryDirectory()
        timestamp_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(tmpdir.name),
            store_base_name=(seq_id := "zero-frame-gd-test"),
            sequence_id=seq_id,
            sequence_timestamp_interval_us=timestamp_interval,
            store_type=self.store_type,
            zarr_format=self.zarr_format,
            generic_meta_data={},
        )

        poses_writer = store_writer.register_component_writer(PosesComponent.Writer, "frame_gd_poses")
        poses_writer.store_static_pose(
            source_frame_id="lidar",
            target_frame_id="rig",
            pose=np.eye(4, dtype=np.float32),
        )

        lidar_writer = store_writer.register_component_writer(LidarSensorComponent.Writer, "lidar_gd", "lidars")

        # Store a frame with non-zero rays but zero-dim generic data
        rng = np.random.default_rng(123)
        n_rays = 5
        raw_pts = rng.random((n_rays, 3)).astype(np.float32) + 0.1
        norms = np.linalg.norm(raw_pts, axis=1)
        direction = (raw_pts / norms[:, np.newaxis]).astype(np.float32)
        distance_m = norms[np.newaxis, :].astype(np.float32)
        intensity = rng.random((1, n_rays)).astype(np.float32)
        per_ray_ts = np.linspace(0, 100_000, num=n_rays, dtype=np.uint64)
        frame_timestamps_us = np.array([0, 100_000], dtype=np.uint64)

        # generic data with zero first dim -- e.g., empty track associations
        empty_tracks = np.zeros((0, 3), dtype=np.float64)

        lidar_writer.store_frame(
            direction=direction,
            timestamp_us=per_ray_ts,
            model_element=None,
            distance_m=distance_m,
            intensity=intensity,
            frame_timestamps_us=frame_timestamps_us,
            generic_data={"tracks": empty_tracks},
            generic_meta_data={},
        )

        store_paths = store_writer.finalize()
        reader = SequenceComponentGroupsReader(component_group_paths=store_paths)
        lidar_readers = reader.open_component_readers(LidarSensorComponent.Reader)
        lidar_reader = lidar_readers["lidar_gd"]

        frame_ts = lidar_reader.frames_timestamps_us[0, 1]
        gd = lidar_reader.get_frame_generic_data(frame_ts, "tracks")
        self.assertEqual(gd.shape, (0, 3))

        tmpdir.cleanup()


class TestMissingComponentStores(unittest.TestCase):
    """Readers of missing component stores fail without creating them"""

    @parameterized.expand([("ncore4.zarr.itar",), ("ncore4.zarr",), ("ncore4.json",)])
    def test_missing(self, name: str):
        with tempfile.TemporaryDirectory() as tmp:
            path = UPath(tmp) / "missing" / name
            with self.assertRaises(FileNotFoundError):
                SequenceComponentGroupsReader([path])
            self.assertFalse((UPath(tmp) / "missing").exists())


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestComponentAPIs(unittest.TestCase):
    """Writers returning themselves, asynchronous reads of generic data / point-cloud attributes, cached frame
    timestamps, and the errors of invalid arguments"""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        self._tmp = tempfile.TemporaryDirectory()
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )
        self.poses_writer = writer.register_component_writer(PosesComponent.Writer, "poses")
        self.poses_writer.store_static_pose("x", "y", np.eye(4, dtype=np.float32))
        self.assertIs(
            self.poses_writer.set_generic_data({"weights": np.arange(6, dtype=np.float32).reshape(2, 3)}),
            self.poses_writer,
        )

        pc_writer = writer.register_component_writer(
            PointCloudsComponent.Writer,
            "pc",
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
            attribute_schemas={
                "rgb": PointCloudsComponent.AttributeSchema(
                    transform_type=PointCloud.AttributeTransformType.INVARIANT,
                    dtype=np.dtype("uint8"),
                    shape_suffix=(3,),
                )
            },
        )
        self.rgb = np.arange(12, dtype=np.uint8).reshape(4, 3)
        xyz = np.ones((4, 3), dtype=np.float32)
        self.assertIs(
            pc_writer.store_pc(xyz, "world", 1_000_000, attributes={"rgb": self.rgb}).store_pc(
                xyz, "world", 2_000_000, attributes={"rgb": self.rgb + 1}
            ),
            pc_writer,
        )

        labels_writer = writer.register_component_writer(
            CameraLabelsComponent.Writer,
            "depth",
            descriptor=CameraLabelDescriptor(
                camera_id="front",
                label_type=LabelType.DEPTH_Z_M,
                label_schema=LabelSchema(dtype=np.dtype("float32"), encoding=LabelEncoding.RAW),
                label_source=LabelSource.EXTERNAL,
            ),
        )
        depth = np.ones((2, 3), dtype=np.float32)
        self.assertIs(labels_writer.store_label(depth, 1_000_000).store_label(depth, 2_000_000), labels_writer)

        lidar_writer = writer.register_component_writer(LidarSensorComponent.Writer, "lidar")
        for end_us in (100_000, 200_000):
            lidar_writer.store_frame(
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
                np.array([end_us], dtype=np.uint64),
                None,
                np.ones((1, 1), dtype=np.float32),
                np.ones((1, 1), dtype=np.float32),
                np.array([end_us - 50_000, end_us], dtype=np.uint64),
                generic_data={},
                generic_meta_data={},
            )
        self.reader = SequenceComponentGroupsReader(writer.finalize())

    def tearDown(self):
        self._tmp.cleanup()

    def test_get_generic_data_async(self):
        poses = self.reader.open_component_readers(PosesComponent.Reader)["poses"]
        np.testing.assert_array_equal(
            asyncio.run(poses.get_generic_data_async("weights")), np.arange(6, dtype=np.float32).reshape(2, 3)
        )
        with self.assertRaises(KeyError):
            asyncio.run(poses.get_generic_data_async("missing"))

    def test_get_pc_attribute_async(self):
        pcs = self.reader.open_component_readers(PointCloudsComponent.Reader)["pc"]
        for pc_index, expected in enumerate((self.rgb, self.rgb + 1)):
            np.testing.assert_array_equal(asyncio.run(pcs.get_pc_attribute_async(pc_index, "rgb")), expected)
            np.testing.assert_array_equal(pcs.get_pc_attribute(pc_index, "rgb"), expected)

    def test_frames_timestamps_us_are_cached(self):
        lidar = self.reader.open_component_readers(LidarSensorComponent.Reader)["lidar"]
        timestamps = lidar.frames_timestamps_us
        np.testing.assert_array_equal(timestamps, [[50_000, 100_000], [150_000, 200_000]])
        self.assertIs(lidar.frames_timestamps_us, timestamps)
        self.assertFalse(timestamps.flags.writeable)

    def test_invalid_arguments(self):
        pcs = self.reader.open_component_readers(PointCloudsComponent.Reader)["pc"]
        with self.assertRaisesRegex(KeyError, "Unknown attribute"):
            pcs.get_attribute_schema("normal")
        labels = self.reader.open_component_readers(CameraLabelsComponent.Reader)["depth"]
        with self.assertRaisesRegex(KeyError, "Unknown timestamp"):
            labels.get_label(1_500_000)
        for name in ("", "  "):
            with self.assertRaisesRegex(ValueError, "is invalid"):
                PosesComponent.validate_frame_name(name)
            with self.assertRaisesRegex(ValueError, "is invalid"):
                self.poses_writer.store_static_pose(name, "y", np.eye(4, dtype=np.float32))
            poses = self.reader.open_component_readers(PosesComponent.Reader)["poses"]
            with self.assertRaisesRegex(ValueError, "is invalid"):
                poses.get_static_pose("x", name)
        self.assertEqual(PosesComponent.validate_frame_name("rig"), "rig")
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name) / "other",
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
            generic_meta_data={},
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            writer.register_component_writer(PosesComponent.Writer, "")
        writer.register_component_writer(PosesComponent.Writer, "poses")
        with self.assertRaisesRegex(ValueError, "already registered"):
            writer.register_component_writer(PosesComponent.Writer, "poses")
        with self.assertRaisesRegex(ValueError, "No component inputs"):
            SequenceComponentGroupsReader([])
        with self.assertRaisesRegex(ValueError, "No component inputs"):
            asyncio.run(SequenceComponentGroupsReader.open_async([]))


class TestReaderOpenConsolidated(unittest.TestCase):
    """open_consolidated="auto" opens stores from their consolidated metadata if they have one"""

    def test_auto(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = SequenceComponentGroupsWriter(
                output_dir_path=UPath(tmp),
                store_base_name="seq",
                sequence_id="seq",
                sequence_timestamp_interval_us=HalfClosedInterval(0, 10_000_001),
                generic_meta_data={},
                store_type="directory",
            )
            for name in ("a", "b"):
                writer.register_component_writer(PosesComponent.Writer, name, f"poses_{name}").store_static_pose(
                    "x", "y", np.eye(4, dtype=np.float32)
                )
            paths = writer.finalize()
            # (the second store loses its consolidated metadata)
            for record in UPath(paths[1]).iterdir():
                if stores.Store.is_consolidated_metadata_key(record.name):
                    record.unlink()

            with self.assertRaises(KeyError):
                SequenceComponentGroupsReader(paths)
            opened_consolidated: List[Any] = []
            open_root_group = stores.Store.open_root_group

            def recording_open_root_group(store: stores.Store, *, consolidated: Any = True) -> nodes.Group:
                opened_consolidated.append(consolidated)
                return open_root_group(store, consolidated=consolidated)

            with mock.patch.object(
                stores.Store, "open_root_group", autospec=True, side_effect=recording_open_root_group
            ):
                readers = [
                    SequenceComponentGroupsReader(paths, open_consolidated="auto"),
                    asyncio.run(SequenceComponentGroupsReader.open_async(paths, open_consolidated="auto")),
                ]
            self.assertEqual(opened_consolidated, ["auto"] * 4)
            for reader in readers:
                self.assertEqual(sorted(reader.open_component_readers(PosesComponent.Reader)), ["a", "b"])


@parameterized_class(("store_type", "zarr_format"), STORE_TYPES_AND_ZARR_FORMATS)
class TestCameraImageEncoding(unittest.TestCase):
    """The encoding of the images of a camera sensor component is constant, stored at component level (ncore >= 20.1),
    else per frame (ncore <= 20.0)"""

    store_type: Literal["itar", "directory"]
    zarr_format: nodes.ZarrFormat

    def setUp(self):
        _require_zarr_format(self, self.zarr_format)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_001),
            generic_meta_data={},
            store_type=self.store_type,
            zarr_format=self.zarr_format,
        )
        self.camera_writer = self.writer.register_component_writer(CameraSensorComponent.Writer, "camera", "cameras")

    @staticmethod
    def _png(value: int = 0) -> bytes:
        with io.BytesIO() as buffer:
            PILImage.fromarray(np.full((4, 6, 3), value, dtype=np.uint8)).save(buffer, format="png")
            return buffer.getvalue()

    @staticmethod
    def _timestamps(index: int) -> np.ndarray:
        return np.array([index * 1_000, index * 1_000 + 1], dtype=np.uint64)

    def _store(self, image_format: str, index: int) -> None:
        self.camera_writer.store_frame(
            image=EncodedImage(self._png(index), image_format),
            frame_timestamps_us=self._timestamps(index),
            generic_data={},
            generic_meta_data={},
        )

    def _store_unchecked(self, image_format: str, index: int) -> None:
        """Stores a frame of any image format, as ncore <= 20.1 did (which didn't check image formats)"""
        frame_group = self.camera_writer._store_base_frame(self._timestamps(index), {"value": np.array([index])}, {})
        frame_group.create_bytes_array("image", self._png(index), attributes={"format": image_format})
        self.camera_writer._image_format = image_format

    def _finalize_without_camera_image_format(self) -> List[UPath]:
        """Finalizes the store without the component-level image format, as ncore <= 20.0 did"""
        frames_group = self.camera_writer._frames_group
        finalize_frames_group_attrs = frames_group.update_attrs

        def without_image_format(attributes: Any) -> None:
            finalize_frames_group_attrs({key: value for key, value in attributes.items() if key != "image_format"})

        with mock.patch.object(frames_group, "update_attrs", side_effect=without_image_format):
            return self.writer.finalize()

    def _camera_reader(self, paths: List[UPath]) -> CameraSensorComponent.Reader:
        return SequenceComponentGroupsReader(paths).open_component_readers(CameraSensorComponent.Reader)["camera"]

    def test_camera_image_format_is_constant(self) -> None:
        self._store("png", 0)
        with self.assertRaisesRegex(ValueError, "image format"):
            self._store("jpeg", 1)

        self._store("PNG", 1)
        camera_reader = self._camera_reader(self.writer.finalize())

        self.assertEqual(camera_reader.image_encoding, ImageEncoding(ImageEncoding.Codec.PNG))
        self.assertEqual(camera_reader._group.group("frames").attrs["image_format"], "png")
        self.assertEqual(camera_reader.frames_count, 2)

    def test_store_frame_rejects_unsupported_image_formats(self) -> None:
        with self.assertRaisesRegex(ValueError, "ppm"):
            self._store("ppm", 0)

    def test_image_encoding_fallbacks(self) -> None:
        # (ncore >= 20.1: the component-level image format)
        self._store("png", 0)
        self._store("png", 1)
        camera_reader = self._camera_reader(self.writer.finalize())
        self.assertEqual(camera_reader.image_encoding, ImageEncoding(ImageEncoding.Codec.PNG))
        self.assertEqual(camera_reader.get_decoded_image(1).to_numpy().shape, (4, 6, 3))

    def test_image_encoding_of_legacy_components(self) -> None:
        """Components written without the component-level image format (ncore <= 20.0) have the encoding of their
        first frame"""
        self._store("png", 0)
        self._store("png", 1)
        camera_reader = self._camera_reader(self._finalize_without_camera_image_format())

        self.assertNotIn("image_format", camera_reader._group.group("frames").attrs)
        self.assertEqual(camera_reader.image_encoding, ImageEncoding(ImageEncoding.Codec.PNG))
        self.assertEqual(camera_reader.get_encoded_image(1_001), EncodedImage(self._png(1), ImageEncoding.Codec.PNG))
        np.testing.assert_array_equal(camera_reader.get_decoded_image(1_001).to_numpy(), np.full((4, 6, 3), 1))

    def test_image_encoding_of_cameras_without_frames(self) -> None:
        camera_reader = self._camera_reader(self.writer.finalize())
        self.assertEqual(camera_reader.frames_count, 0)
        with self.assertRaisesRegex(ValueError, "no frames"):
            camera_reader.image_encoding

    def test_unsupported_image_formats(self) -> None:
        """Cameras with images of formats unsupported by NCore (e.g., "ppm" of earlier conversions) open (e.g., for
        their timestamps and generic data), and raise on decoding their images"""
        for with_camera_image_format in (True, False):
            with self.subTest(with_camera_image_format=with_camera_image_format):
                self.setUp()
                masks_writer = self.writer.register_component_writer(MasksComponent.Writer, "masks", "masks")
                masks_writer.store_camera_masks(
                    "camera", {"ego": PILImage.fromarray(np.zeros((4, 6), dtype=np.uint8), mode="L")}
                )
                self._store_unchecked("ppm", 0)
                self._store_unchecked("ppm", 1)
                paths = (
                    self.writer.finalize() if with_camera_image_format else self._finalize_without_camera_image_format()
                )

                camera_reader = self._camera_reader(paths)
                np.testing.assert_array_equal(
                    camera_reader.frames_timestamps_us, [self._timestamps(0), self._timestamps(1)]
                )
                np.testing.assert_array_equal(camera_reader.get_frame_generic_data(1_001, "value"), [1])
                masks_reader = SequenceComponentGroupsReader(paths).open_component_readers(MasksComponent.Reader)
                self.assertEqual(masks_reader["masks"].get_camera_mask_names("camera"), ["ego"])
                with self.assertRaisesRegex(ValueError, "'ppm'"):
                    camera_reader.image_encoding
                with self.assertRaisesRegex(ValueError, "'ppm'"):
                    camera_reader.get_decoded_image(1_001)
                with self.assertRaisesRegex(ValueError, "'ppm'"):
                    camera_reader.get_encoded_image(1_001)

    def test_store_frame_of_image_data_and_format_is_deprecated(self) -> None:
        """The 20.1 form store_frame(image_binary_data, image_format, ...) warns (at the caller), and stores as
        image=EncodedImage(...)"""
        with self.assertWarnsRegex(
            NCoreDeprecationWarning, r"store_frame\(image_binary_data, image_format, \.\.\.\).*image=EncodedImage"
        ) as caught:
            self.camera_writer.store_frame(  # ty: ignore[deprecated]
                self._png(0), "PNG", self._timestamps(0), {}, {}
            )
        self.assertEqual(caught.filename, __file__)
        with self.assertWarns(NCoreDeprecationWarning):
            self.camera_writer.store_frame(  # ty: ignore[deprecated]
                image_binary_data=self._png(1),
                image_format="png",
                frame_timestamps_us=self._timestamps(1),
                generic_data={},
                generic_meta_data={},
            )
        camera_reader = self._camera_reader(self.writer.finalize())
        for index in (0, 1):
            self.assertEqual(camera_reader.get_encoded_image(index * 1_000 + 1), EncodedImage(self._png(index), "png"))

    def test_masks_decode_with_decoders(self) -> None:
        """Masks decode with the image decoders of their reads; masks of unsupported formats (stored as ncore <= 20.1
        could) raise ValueError, while the deprecated reads return them as stored"""
        self._store("png", 0)
        masks_writer = self.writer.register_component_writer(MasksComponent.Writer, "masks", "masks")
        masks_writer.store_camera_masks("camera", {"ego": PILImage.fromarray(np.full((4, 6), 255, dtype=np.uint8))})
        with io.BytesIO() as buffer:
            PILImage.fromarray(np.full((4, 6, 3), 9, dtype=np.uint8)).save(buffer, format="ppm")
            ppm = buffer.getvalue()
        masks_writer._cameras_group.create_group("legacy", attributes={"mask_names": ["ego"]}).create_bytes_array(
            "ego", ppm, attributes={"format": "ppm"}
        )
        reader = SequenceComponentGroupsReader(self.writer.finalize())
        masks_reader = reader.open_component_readers(MasksComponent.Reader)["masks"]
        camera_reader = reader.open_component_readers(CameraSensorComponent.Reader)["camera"]
        np.testing.assert_array_equal(masks_reader.get_camera_mask("camera", "ego").to_numpy(), np.full((4, 6, 1), 255))

        decoded: List[str] = []

        class _ColorsDecoder:
            """An image decoder without the capability of decoding values as stored (e.g., to colors only)"""

            device = Device.CPU

            def supports(self, encoding: ImageEncoding) -> bool:
                return True

            def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
                decoded.extend("colors" for _ in images)
                return [np.ones((4, 6, 3), dtype=np.uint8) for _ in images]

        class _ValuesDecoder(_ColorsDecoder):
            def decode_image_values(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
                decoded.extend("values" for _ in images)
                return [np.zeros((4, 6, 1), dtype=np.uint8) for _ in images]

        # (decoders without the capability are skipped for masks, the first with it decodes)
        decoders: CameraDecoders = {"image": [_ColorsDecoder(), _ValuesDecoder()]}
        self.assertNotIsInstance(_ColorsDecoder(), ImageValuesDecoder)
        self.assertIsInstance(_ValuesDecoder(), ImageValuesDecoder)
        for mask in (
            masks_reader.get_camera_mask("camera", "ego", decoders=decoders),
            dict(masks_reader.get_camera_masks("camera", decoders=decoders))["ego"],
            asyncio.run(masks_reader.get_camera_mask_async("camera", "ego", decoders=decoders)),
        ):
            np.testing.assert_array_equal(mask.to_numpy(), np.zeros((4, 6, 1)))
        self.assertEqual(decoded, ["values"] * 3)
        # (alone, a decoder without the capability raises for masks, while it decodes camera images)
        with self.assertRaisesRegex(LookupError, "ImageValuesDecoder.*_ColorsDecoder"):
            masks_reader.get_camera_mask("camera", "ego", decoders={"image": [_ColorsDecoder()]})
        image = camera_reader.get_decoded_image(1, decoders={"image": [_ColorsDecoder()]})
        np.testing.assert_array_equal(image.to_numpy(), np.ones((4, 6, 3)))
        self.assertEqual(decoded[-1], "colors")
        with self.assertRaisesRegex(LookupError, "png"):
            masks_reader.get_camera_mask("camera", "ego", decoders={"image": []})

        # (the error of a chain without a supporting decoder of the capability lists the skipped decoders as well)
        class _JpegValuesDecoder(_ValuesDecoder):
            def supports(self, encoding: ImageEncoding) -> bool:
                return encoding.codec == ImageEncoding.Codec.JPEG

            def __repr__(self) -> str:
                return "JpegValues"

        class _NamedColorsDecoder(_ColorsDecoder):
            def __repr__(self) -> str:
                return "Colors"

        with self.assertRaises(LookupError) as context:
            masks_reader.get_camera_mask(
                "camera", "ego", decoders={"image": [_NamedColorsDecoder(), _JpegValuesDecoder()]}
            )
        self.assertEqual(
            str(context.exception),
            "None of the image decoders supports png images, tried: JpegValues; skipped (no ImageValuesDecoder, "
            "needed for masks and labels): Colors",
        )

        with self.assertRaisesRegex(ValueError, "'ppm'"):
            masks_reader.get_camera_mask("legacy", "ego")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            image = masks_reader.get_camera_mask_image("legacy", "ego")  # ty: ignore[deprecated]
        np.testing.assert_array_equal(np.asarray(image), np.full((4, 6, 3), 9))

    def test_masks_decode_to_values_as_stored(self) -> None:
        """Palette masks decode to their indices, bilevel masks to 0 / 1, grayscale masks to their values (C = 1), and
        multi-band masks to their bands as stored: the values of ncore 20.1 (np.asarray of the PIL images as stored)"""
        rng = np.random.default_rng(4)
        palette = PILImage.fromarray(rng.integers(0, 4, (4, 6), dtype=np.uint8), mode="L").convert("P")
        palette.putpalette([0, 0, 0, 255, 0, 255, 0, 255, 0, 10, 20, 30])
        masks = {
            "palette": palette,
            "bilevel": PILImage.fromarray(rng.integers(0, 2, (4, 6), dtype=np.uint8) * 255, mode="L").convert("1"),
            "gray": PILImage.fromarray(rng.integers(0, 256, (4, 6), dtype=np.uint8), mode="L"),
            "la": PILImage.fromarray(rng.integers(0, 256, (4, 6, 2), dtype=np.uint8), mode="LA"),
        }
        self.writer.register_component_writer(MasksComponent.Writer, "masks", "masks").store_camera_masks(
            "camera", masks
        )
        masks_reader = SequenceComponentGroupsReader(self.writer.finalize()).open_component_readers(
            MasksComponent.Reader
        )["masks"]
        for name, channels in (("palette", 1), ("bilevel", 1), ("gray", 1), ("la", 2)):
            with self.subTest(name=name):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", NCoreDeprecationWarning)
                    stored = np.asarray(masks_reader.get_camera_mask_image("camera", name))  # ty: ignore[deprecated]
                mask = masks_reader.get_camera_mask("camera", name).to_numpy()
                self.assertEqual(mask.dtype, np.uint8)
                self.assertEqual(mask.shape, (4, 6, channels))
                np.testing.assert_array_equal(mask, stored.reshape(4, 6, channels).astype(np.uint8))
        np.testing.assert_array_equal(
            masks_reader.get_camera_mask("camera", "palette").to_numpy()[..., 0], np.asarray(palette)
        )
        self.assertEqual(set(np.unique(masks_reader.get_camera_mask("camera", "bilevel").to_numpy())), {0, 1})
        # (masks of all these modes convert to PIL images, e.g., by the protocol default of get_mask_images)
        la = masks_reader.get_camera_mask("camera", "la").to_pil_image()
        self.assertEqual(la.mode, "LA")
        np.testing.assert_array_equal(np.asarray(la), np.asarray(masks["la"]))

    def test_store_frame_accepts_encoded_image(self) -> None:
        self.camera_writer.store_frame(
            image=EncodedImage(self._png(0), "PNG"),
            frame_timestamps_us=self._timestamps(0),
            generic_data={},
            generic_meta_data={},
        )
        self._store("png", 1)
        for image_binary_data, image_format in ((self._png(2), None), (None, "png"), (self._png(2), "png")):
            with self.subTest(image_binary_data=image_binary_data is not None, image_format=image_format):
                with self.assertRaisesRegex(TypeError, "not both"):
                    cast(Any, self.camera_writer.store_frame)(
                        image_binary_data,
                        image_format,
                        self._timestamps(2),
                        {},
                        {},
                        image=EncodedImage(self._png(2), "png"),
                    )
        with self.assertRaisesRegex(TypeError, "Missing the frame's image"):
            cast(Any, self.camera_writer.store_frame)(
                frame_timestamps_us=self._timestamps(2), generic_data={}, generic_meta_data={}
            )
        camera_reader = self._camera_reader(self.writer.finalize())

        self.assertEqual(camera_reader.frames_count, 2)
        for index in (0, 1):
            self.assertEqual(camera_reader.get_encoded_image(index * 1_000 + 1), EncodedImage(self._png(index), "png"))
        self.assertEqual(camera_reader._group.array("frames/1/image").attrs["format"], "png")

    def test_decoded_image_reads(self) -> None:
        for index in range(3):
            self._store("png", index)
        camera_reader = self._camera_reader(self.writer.finalize())
        timestamps_us = [2_001, 1]
        expected = [np.full((4, 6, 3), 2), np.full((4, 6, 3), 0)]
        for images in (
            camera_reader.get_decoded_images(timestamps_us),
            [camera_reader.get_decoded_image(timestamp_us) for timestamp_us in timestamps_us],
            asyncio.run(camera_reader.get_decoded_images_async(timestamps_us)),
            [asyncio.run(camera_reader.get_decoded_image_async(timestamp_us)) for timestamp_us in timestamps_us],
        ):
            self.assertEqual(len(images), 2)
            for image, expected_image in zip(images, expected):
                np.testing.assert_array_equal(image.to_numpy(), expected_image)
        self.assertEqual(asyncio.run(camera_reader.get_encoded_image_async(1)), camera_reader.get_encoded_image(1))

    def test_decoded_image_reads_with_decoders(self) -> None:
        """Reads decode with the first of the given image decoders supporting the encoding (else raise LookupError),
        and return decoded images wrapping the decoded arrays"""
        self._store("png", 0)
        camera_reader = self._camera_reader(self.writer.finalize())
        decoded = np.full((4, 6, 1), 7, dtype=np.uint8)
        calls: List[Tuple[str, int]] = []

        class _Decoder:
            def __init__(self, name: str, supported: bool) -> None:
                self.name, self.supported = name, supported

            @property
            def device(self) -> Device:
                return Device.CPU

            def supports(self, encoding: ImageEncoding) -> bool:
                return self.supported

            def decode_images(self, images: Any) -> List[DLPackArray]:
                calls.append((self.name, len(images)))
                return [decoded.copy() for _ in images]

        decoders: CameraDecoders = {"image": [_Decoder("a", False), _Decoder("b", True), _Decoder("c", True)]}
        images = [
            camera_reader.get_decoded_image(1, decoders=decoders),
            *camera_reader.get_decoded_images([1, 1], decoders=decoders),
            asyncio.run(camera_reader.get_decoded_image_async(1, decoders=decoders)),
            *asyncio.run(camera_reader.get_decoded_images_async([1], decoders=decoders)),
        ]
        self.assertEqual(calls, [("b", 1), ("b", 2), ("b", 1), ("b", 1)])
        for image in images:
            self.assertIsInstance(image, DecodedImage)
            self.assertEqual(image.shape, (4, 6, 1))
            np.testing.assert_array_equal(image.to_numpy(), decoded)
            np.testing.assert_array_equal(image.to_rgb().to_numpy(), np.full((4, 6, 3), 7))
        with self.assertRaisesRegex(LookupError, "png"):
            camera_reader.get_decoded_image(1, decoders={"image": [_Decoder("a", False)]})
        with self.assertRaisesRegex(LookupError, "png"):
            asyncio.run(camera_reader.get_decoded_images_async([1], decoders={"image": []}))
        with self.assertRaisesRegex(ValueError, "Unknown camera kind"):
            camera_reader.get_decoded_images([1], decoders=cast(CameraDecoders, {"images": []}))

    def test_deprecated_reads_warn_and_wrap(self) -> None:
        self._store("png", 0)
        camera_reader = self._camera_reader(self.writer.finalize())
        encoded = camera_reader.get_encoded_image(1)

        with self.assertWarnsRegex(NCoreDeprecationWarning, r"image_format.*image_encoding"):
            self.assertEqual(camera_reader.image_format, "png")  # ty: ignore[deprecated]
        with self.assertWarnsRegex(
            NCoreDeprecationWarning, r"get_frame_image\(\).*get_decoded_image\(\)\.to_pil_image\(\)"
        ):
            image = camera_reader.get_frame_image(1)  # ty: ignore[deprecated]
        np.testing.assert_array_equal(np.asarray(image), camera_reader.get_decoded_image(1).to_numpy())
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"get_frame_data\(\).*get_encoded_image\(\)"):
            data = camera_reader.get_frame_data(1)  # ty: ignore[deprecated]
        self.assertEqual((data.get_encoded_image_data(), data.get_encoded_image_format()), (encoded.data, "png"))
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"get_frame_data_async\(\).*get_encoded_image_async\(\)"):
            data = asyncio.run(camera_reader.get_frame_data_async(1))  # ty: ignore[deprecated]
        self.assertEqual((data.get_encoded_image_data(), data.get_encoded_image_format()), (encoded.data, "png"))
        with self.assertWarnsRegex(
            NCoreDeprecationWarning,
            r"get_frame_handle\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)",
        ):
            handle = camera_reader.get_frame_handle(1)  # ty: ignore[deprecated]
        self.assertIsInstance(handle, CameraSensorComponent.Reader.EncodedImageDataHandle)  # ty: ignore[deprecated]
        with self.assertWarnsRegex(
            NCoreDeprecationWarning,
            r"get_data\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)",
        ):
            data = handle.get_data()  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)
        with self.assertWarnsRegex(
            NCoreDeprecationWarning,
            r"get_data_async\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)",
        ):
            data = asyncio.run(handle.get_data_async())  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)

    def test_deprecated_handles_read_via_encoded_images(self) -> None:
        """The deprecated frame handles read as the deprecated frame data reads: the normalized image format, and
        errors for unsupported image formats"""
        # (ncore <= 20.0 stored the image format as given)
        self._store_unchecked("PNG", 0)
        camera_reader = self._camera_reader(self._finalize_without_camera_image_format())
        self.assertEqual(camera_reader._group.array("frames/1/image").attrs["format"], "PNG")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            handle = camera_reader.get_frame_handle(1)  # ty: ignore[deprecated]
            for data in (
                handle.get_data(),  # ty: ignore[deprecated]
                asyncio.run(handle.get_data_async()),  # ty: ignore[deprecated]
                camera_reader.get_frame_data(1),  # ty: ignore[deprecated]
                asyncio.run(camera_reader.get_frame_data_async(1)),  # ty: ignore[deprecated]
            ):
                self.assertEqual(data.get_encoded_image_format(), "png")
                self.assertEqual(data.get_encoded_image_data(), self._png(0))

    def test_deprecated_handles_constructed_from_image_arrays(self) -> None:
        """Deprecated frame handles are constructed from the arrays of the frames' encoded images, as in ncore 20.1"""
        # (ncore <= 20.0 stored the image format as given)
        self._store_unchecked("PNG", 0)
        camera_reader = self._camera_reader(self._finalize_without_camera_image_format())
        image_array = camera_reader._group.array("frames/1/image")
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"EncodedImageDataHandle is deprecated"):
            handle = CameraSensorComponent.Reader.EncodedImageDataHandle(image_array)  # ty: ignore[deprecated]
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"EncodedImageDataHandle.get_data\(\)"):
            data = handle.get_data()  # ty: ignore[deprecated]
        self.assertEqual((data.get_encoded_image_data(), data.get_encoded_image_format()), (self._png(0), "png"))
        with self.assertWarnsRegex(NCoreDeprecationWarning, r"EncodedImageDataHandle.get_data_async\(\)"):
            data = asyncio.run(handle.get_data_async())  # ty: ignore[deprecated]
        self.assertEqual((data.get_encoded_image_data(), data.get_encoded_image_format()), (self._png(0), "png"))

    def test_deprecated_handles_of_unsupported_image_formats_raise(self) -> None:
        self._store_unchecked("ppm", 0)
        camera_reader = self._camera_reader(self.writer.finalize())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            handle = camera_reader.get_frame_handle(1)  # ty: ignore[deprecated]
            with self.assertRaisesRegex(ValueError, "'ppm'"):
                handle.get_data()  # ty: ignore[deprecated]
            with self.assertRaisesRegex(ValueError, "'ppm'"):
                asyncio.run(handle.get_data_async())  # ty: ignore[deprecated]

    def test_async_reads_of_legacy_components(self) -> None:
        """Asynchronous reads of components written by ncore <= 20.0 determine the image encoding (from the first
        frame's image format) on a worker thread, not on the event loop"""
        self._store("png", 0)
        self._store("png", 1)
        camera_reader = self._camera_reader(self._finalize_without_camera_image_format())
        threads: List[int] = []
        first_frame_image_format = CameraSensorComponent.Reader._first_frame_image_format

        def recording(reader: CameraSensorComponent.Reader) -> str:
            threads.append(threading.get_ident())
            return first_frame_image_format(reader)

        async def read() -> Tuple[int, List[EncodedImage], List[Any]]:
            encoded = list(await asyncio.gather(*(camera_reader.get_encoded_image_async(ts) for ts in (1, 1_001))))
            return threading.get_ident(), encoded, await camera_reader.get_decoded_images_async([1_001])

        with mock.patch.object(CameraSensorComponent.Reader, "_first_frame_image_format", recording):
            loop_thread, encoded, images = asyncio.run(read())
        self.assertEqual(encoded, [EncodedImage(self._png(i), "png") for i in (0, 1)])
        np.testing.assert_array_equal(images[0].to_numpy(), np.full((4, 6, 3), 1))
        self.assertTrue(threads)
        self.assertNotIn(loop_thread, threads)
        # (determined once, cached)
        self.assertEqual(camera_reader.image_encoding, ImageEncoding(ImageEncoding.Codec.PNG))
        self.assertLessEqual(len(threads), 2)

    def test_deprecated_image_format_of_legacy_components(self) -> None:
        self._store("png", 0)
        camera_reader = self._camera_reader(self._finalize_without_camera_image_format())
        with self.assertWarns(NCoreDeprecationWarning):
            self.assertIsNone(camera_reader.image_format)  # ty: ignore[deprecated]
