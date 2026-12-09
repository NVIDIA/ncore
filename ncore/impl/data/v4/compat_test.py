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
import io
import tempfile
import unittest
import warnings

from typing import Any, Dict, List, Literal, Sequence, Tuple, cast
from unittest import mock

import numpy as np
import PIL.Image as PILImage

from parameterized import parameterized, parameterized_class
from python.runfiles import Runfiles
from scipy.spatial.transform import Rotation as R
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import unpack_optional
from ncore.impl.data.camera_codecs import defaults
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders, set_default_decoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding, PILImageDecoder
from ncore.impl.data.compat import (
    AnyCameraSensorProtocol,
    AsyncAnyCameraSensorProtocol,
    AsyncCameraSensorProtocol,
    CameraSensorProtocol,
    RayBundleSensorPointCloudsSourceAdapter,
    SensorProtocol,
)
from ncore.impl.data.deprecation import NCoreDeprecationWarning
from ncore.impl.data.types import (
    CameraLabelDescriptor,
    Device,
    DLPackArray,
    EncodedImageData,  # ty: ignore[deprecated]
    LabelCategory,
    LabelEncoding,
    LabelSchema,
    LabelSource,
    LabelType,
    PointCloud,
    RowOffsetStructuredSpinningLidarModelParameters,
)
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraLabelsComponent,
    CameraSensorComponent,
    IntrinsicsComponent,
    LidarSensorComponent,
    PointCloudsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    SequenceMeta,
)


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None

_TEST_DATA_PATH = UPath(
    _RUNFILES.Rlocation("test-data-v4/c9b05cf4-afb9-11ec-b3c2-00044bf65fcb@1648597318700123-1648599151600035.json")
    or ""
)


class TestCompatV4(unittest.TestCase):
    """Test to verify SequenceLoaderV4 compatibility layer"""

    def setUp(self) -> None:
        # Make printed errors more representable numerically
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

        # Load V4 data
        self.loader = SequenceLoaderV4(
            SequenceComponentGroupsReader(
                [_TEST_DATA_PATH],
            )
        )

    def test_sequence_properties(self) -> None:
        """Test sequence-level properties through V4 compat layer"""
        # Test sequence_id
        seq_id = self.loader.sequence_id
        self.assertIsInstance(seq_id, str)
        self.assertGreater(len(seq_id), 0)

        # Test generic_meta_data
        meta_data = self.loader.generic_meta_data
        self.assertIsInstance(meta_data, dict)

        # Test sequence_timestamp_interval_us
        interval = self.loader.sequence_timestamp_interval_us
        self.assertIsNotNone(interval)
        self.assertGreater(interval.stop, interval.start)

    def test_sensor_enumeration(self) -> None:
        """Test sensor ID enumeration in V4"""
        # Test camera_ids
        camera_ids = self.loader.camera_ids
        self.assertEqual(len(camera_ids), 12)
        self.assertIn("camera_front_wide_120fov", camera_ids)

        # Test lidar_ids
        lidar_ids = self.loader.lidar_ids
        self.assertEqual(len(lidar_ids), 1)
        self.assertIn("lidar_gt_top_p128_v4p5", lidar_ids)

        # Test radar_ids
        radar_ids = self.loader.radar_ids
        self.assertEqual(len(radar_ids), 18)

    def test_unknown_sensor_ids_raise_key_error(self) -> None:
        """Unknown sensor ids raise KeyError, as the other getters of unknown ids"""
        for get in (self.loader.get_camera_sensor, self.loader.get_lidar_sensor, self.loader.get_radar_sensor):
            with self.subTest(get=get.__name__):
                with self.assertRaises(KeyError) as raised:
                    get("unknown_sensor")
                self.assertIn("'unknown_sensor' not available", str(raised.exception))
        # (sensors of other types are unknown as well)
        with self.assertRaises(KeyError):
            self.loader.get_lidar_sensor(self.loader.camera_ids[0])

    def test_pose_graph(self) -> None:
        """Test pose graph access in V4"""
        pose_graph = self.loader.pose_graph
        self.assertIsNotNone(pose_graph)

    def test_camera_sensor_basic(self) -> None:
        """Test basic camera sensor properties in V4"""
        camera_id = "camera_front_wide_120fov"
        camera = self.loader.get_camera_sensor(camera_id)

        # Test sensor_id
        self.assertEqual(camera.sensor_id, camera_id)

        # Test frames_count
        frames_count = camera.frames_count
        self.assertGreater(frames_count, 0)

        # Test frames_timestamps_us
        timestamps = camera.frames_timestamps_us
        self.assertEqual(timestamps.shape[0], frames_count)
        self.assertEqual(timestamps.shape[1], 2)

    def test_camera_sensor_frames(self) -> None:
        """Test camera frame data access in V4"""
        camera = self.loader.get_camera_sensor("camera_front_wide_120fov")

        image = camera.get_decoded_image(0).to_numpy()
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.ndim, 3)
        self.assertEqual(camera.get_encoded_image(0).encoding, camera.image_encoding)

    def test_sequence_paths(self) -> None:
        """Test sequence_paths property"""
        paths = self.loader.sequence_paths
        self.assertIsInstance(paths, list)
        self.assertEqual(len(paths), 35)
        for path in paths:
            self.assertTrue(
                path.name.startswith("c9b05cf4-afb9-11ec-b3c2-00044bf65fcb@1648597318700123-1648599151600035")
            )

    def test_reload_resources(self) -> None:
        """Test reload_resources in V4"""
        # Should not raise an exception
        self.loader.reload_resources()

        # Should still be able to access data after reload
        camera = self.loader.get_camera_sensor("camera_front_wide_120fov")
        self.assertGreater(camera.frames_count, 0)

    def test_get_closest_frame_index_relative_frame_time_v4(self) -> None:
        """Test get_closest_frame_index with various relative_frame_time values for V4 data"""
        camera = self.loader.get_camera_sensor("camera_front_wide_120fov")

        # Get frame timestamps
        timestamps = camera.frames_timestamps_us
        self.assertGreater(timestamps.shape[0], 0)

        # Test with relative_frame_time = 0.0 (start of frame)
        # Should find the closest frame based on frame start time
        test_frame_idx = 0
        test_start_timestamp = timestamps[test_frame_idx, 0]
        found_idx = camera.get_closest_frame_index(test_start_timestamp, relative_frame_time=0.0)
        self.assertEqual(found_idx, test_frame_idx)

        # Test with relative_frame_time = 1.0 (end of frame, default)
        # Should find the closest frame based on frame end time
        test_end_timestamp = timestamps[test_frame_idx, 1]
        found_idx = camera.get_closest_frame_index(test_end_timestamp, relative_frame_time=1.0)
        self.assertEqual(found_idx, test_frame_idx)

        # Test with relative_frame_time = 0.5 (middle of frame)
        # Should find the closest frame based on frame midpoint
        mid_timestamp = (timestamps[test_frame_idx, 0] + timestamps[test_frame_idx, 1]) // 2
        found_idx = camera.get_closest_frame_index(mid_timestamp, relative_frame_time=0.5)
        self.assertEqual(found_idx, test_frame_idx)

        # Test boundary values
        if timestamps.shape[0] > 1:
            test_frame_idx = 1
            test_start_timestamp = timestamps[test_frame_idx, 0]
            found_idx = camera.get_closest_frame_index(test_start_timestamp, relative_frame_time=0.0)
            self.assertEqual(found_idx, test_frame_idx)

    def test_lidar_sensor_basic(self) -> None:
        """Test basic lidar sensor properties in V4"""
        lidar_id = "lidar_gt_top_p128_v4p5"
        lidar = self.loader.get_lidar_sensor(lidar_id)

        # Test sensor_id
        self.assertEqual(lidar.sensor_id, lidar_id)

        # Test frames_count
        frames_count = lidar.frames_count
        self.assertGreater(frames_count, 0)

        # Test frames_timestamps_us
        timestamps = lidar.frames_timestamps_us
        self.assertEqual(timestamps.shape[0], frames_count)
        self.assertEqual(timestamps.shape[1], 2)

        # Test get_T_sensor_rig
        T_sensor_rig = lidar.get_T_sensor_rig()
        self.assertIsNotNone(T_sensor_rig)
        self.assertEqual(unpack_optional(T_sensor_rig).shape, (4, 4))

    def test_lidar_sensor_point_cloud(self) -> None:
        """Test lidar point cloud access in V4"""
        lidar = self.loader.get_lidar_sensor("lidar_gt_top_p128_v4p5")

        # Test first frame
        frame_idx = 0

        # Test get_frame_point_cloud
        point_cloud = lidar.get_frame_point_cloud(frame_idx, motion_compensation=True, with_start_points=False)
        self.assertIsNotNone(point_cloud)

        # Verify point cloud structure
        self.assertIsNotNone(point_cloud.xyz_m_end)
        self.assertGreater(len(point_cloud.xyz_m_end), 0)
        self.assertEqual(point_cloud.xyz_m_end.shape[1], 3)

    def test_lidar_sensor_ray_bundle(self) -> None:
        """Test lidar ray bundle access in V4"""
        lidar = self.loader.get_lidar_sensor("lidar_gt_top_p128_v4p5")

        frame_idx = 0

        # Test get_frame_ray_bundle_count
        count = lidar.get_frame_ray_bundle_count(frame_idx)
        self.assertGreater(count, 0)

        # Test get_frame_ray_bundle_timestamp_us
        timestamps = lidar.get_frame_ray_bundle_timestamp_us(frame_idx)
        self.assertEqual(timestamps.shape, (count,))

        # Test get_frame_ray_bundle_return_count
        return_count = lidar.get_frame_ray_bundle_return_count(frame_idx)
        self.assertGreaterEqual(return_count, 1)

        # Test get_frame_ray_bundle_return_valid_mask
        valid_masks = lidar.get_frame_ray_bundle_return_valid_mask(frame_idx)
        self.assertEqual(valid_masks.shape, (count,))
        self.assertTrue(valid_masks.dtype == np.bool_)
        self.assertTrue(np.all(valid_masks))

        # Test get_frame_ray_bundle_return_distance_m
        distances_m = lidar.get_frame_ray_bundle_return_distance_m(frame_idx)
        self.assertEqual(distances_m.shape[0], count)

        # Test get_frame_ray_bundle_return_intensity
        intensities = lidar.get_frame_ray_bundle_return_intensity(frame_idx)
        self.assertEqual(intensities.shape[0], count)

    def test_get_sequence_meta(self) -> None:
        """get_sequence_meta returns the JSON document of the reader's SequenceMeta"""
        meta = self.loader.get_sequence_meta()
        self.assertIsInstance(meta, dict)
        reader_meta = SequenceComponentGroupsReader([_TEST_DATA_PATH]).get_sequence_meta()
        self.assertIsInstance(reader_meta, SequenceMeta)
        self.assertEqual(meta, reader_meta.to_dict())

    def test_get_T_sensor_rig(self) -> None:
        """get_T_sensor_rig is the transformation to the "rig" frame by default, or to any named frame (None without a
        static transformation)"""
        lidar = self.loader.get_lidar_sensor("lidar_gt_top_p128_v4p5")
        T_sensor_rig = unpack_optional(lidar.get_T_sensor_rig())
        np.testing.assert_array_equal(unpack_optional(lidar.get_T_sensor_rig("rig")), T_sensor_rig)
        self.assertFalse(hasattr(lidar, "T_sensor_rig"))
        camera_id = "camera_front_wide_120fov"
        T_lidar_camera = unpack_optional(lidar.get_T_sensor_rig(camera_id))
        np.testing.assert_allclose(
            T_lidar_camera,
            np.linalg.inv(unpack_optional(self.loader.get_camera_sensor(camera_id).get_T_sensor_rig())) @ T_sensor_rig,
            rtol=0,
            atol=1e-5,
        )
        self.assertFalse(np.allclose(T_lidar_camera, T_sensor_rig))
        self.assertIsNone(lidar.get_T_sensor_rig("missing"))

    def test_missing_component_groups(self) -> None:
        """Missing component groups requested by name raise KeyError"""
        reader = SequenceComponentGroupsReader([_TEST_DATA_PATH])
        kwargs: Dict[str, str]
        for kwargs in (
            {"poses_component_group_name": "missing"},
            {"intrinsics_component_group_name": "missing"},
            {"masks_component_group_name": "missing"},
            {"cuboids_component_group_name": "missing"},
        ):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(KeyError, "component group 'missing' not found"):
                    SequenceLoaderV4(reader, **cast(Any, kwargs))

    def test_relative_frame_time_out_of_range(self) -> None:
        camera = self.loader.get_camera_sensor("camera_front_wide_120fov")
        for relative_frame_time in (-0.5, 1.5):
            with self.assertRaisesRegex(ValueError, "relative_frame_time"):
                camera.get_closest_frame_index(int(camera.frames_timestamps_us[0, 1]), relative_frame_time)

    def test_radar_sensor_basic(self) -> None:
        """Test basic radar sensor properties through the compat layer"""
        radar_ids = self.loader.radar_ids
        self.assertGreater(len(radar_ids), 0)

        radar_id = radar_ids[0]
        radar = self.loader.get_radar_sensor(radar_id)

        # Test sensor_id
        self.assertEqual(radar.sensor_id, radar_id)

        # Test frames_count
        frames_count = radar.frames_count
        self.assertGreater(frames_count, 0)

        # Test frames_timestamps_us
        timestamps = radar.frames_timestamps_us
        self.assertEqual(timestamps.shape[0], frames_count)
        self.assertEqual(timestamps.shape[1], 2)

    def test_radar_sensor_ray_bundle(self) -> None:
        """Test radar sensor ray bundle access through the compat layer"""
        radar_id = self.loader.radar_ids[0]
        radar = self.loader.get_radar_sensor(radar_id)

        frame_idx = 0

        # Test get_frame_ray_bundle_count
        count = radar.get_frame_ray_bundle_count(frame_idx)
        self.assertGreater(count, 0)

        # Test get_frame_ray_bundle_timestamp_us
        timestamps = radar.get_frame_ray_bundle_timestamp_us(frame_idx)
        self.assertEqual(timestamps.shape, (count,))

        # Test get_frame_ray_bundle_return_count
        return_count = radar.get_frame_ray_bundle_return_count(frame_idx)
        self.assertGreaterEqual(return_count, 1)

        # Test get_frame_ray_bundle_return_valid_mask
        valid_masks = radar.get_frame_ray_bundle_return_valid_mask(frame_idx)
        self.assertEqual(valid_masks.shape, (count,))
        self.assertTrue(valid_masks.dtype == np.bool_)

        # Test get_frame_ray_bundle_return_distance_m
        distances_m = radar.get_frame_ray_bundle_return_distance_m(frame_idx)
        self.assertEqual(distances_m.shape[0], count)

        # Test get_frame_ray_bundle_direction
        directions = radar.get_frame_ray_bundle_direction(frame_idx)
        self.assertEqual(directions.shape, (count, 3))

    def test_lidar_sensor_transforms(self) -> None:
        """Test lidar sensor transformations in V4"""
        lidar = self.loader.get_lidar_sensor("lidar_gt_top_p128_v4p5")

        # Test get_frames_T_sensor_target
        self.assertEqual(lidar.get_frames_T_sensor_target("world", 0).shape, (4, 4))
        self.assertEqual(lidar.get_frames_T_sensor_target("world", np.array([0, 1, 2])).shape, (3, 4, 4))
        self.assertEqual(lidar.get_frames_T_sensor_target("world", 1, frame_timepoint=None).shape, (2, 4, 4))
        self.assertEqual(
            lidar.get_frames_T_sensor_target("world", np.array([1, 2, 3]), frame_timepoint=None).shape, (3, 2, 4, 4)
        )

        # Test get_frames_T_source_sensor
        self.assertEqual(lidar.get_frames_T_source_sensor("world", 0).shape, (4, 4))
        self.assertEqual(lidar.get_frames_T_source_sensor("world", np.array([0, 1, 2])).shape, (3, 4, 4))
        self.assertEqual(lidar.get_frames_T_source_sensor("world", 1, frame_timepoint=None).shape, (2, 4, 4))
        self.assertEqual(
            lidar.get_frames_T_source_sensor("world", np.array([1, 2, 3]), frame_timepoint=None).shape, (3, 2, 4, 4)
        )


class TestCompatV4ReferenceValues(unittest.TestCase):
    """Test V4 data against known reference values"""

    def setUp(self) -> None:
        # Make printed errors more representable numerically
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

        # Load V4 data
        self.loader = SequenceLoaderV4(
            SequenceComponentGroupsReader(
                [_TEST_DATA_PATH],
            )
        )

    def test_sensor_extrinsics_reference_values(self) -> None:
        """Test get_T_sensor_rig matches known reference values for camera_front_wide_120fov"""
        sensor = self.loader.get_camera_sensor("camera_front_wide_120fov")

        # Reference T_sensor_rig values
        reference_T_sensor_rig = np.array(
            [
                [-0.01506471, -0.0072778263, 0.99986, 1.774368],
                [-0.9998305, 0.010698613, -0.014986393, 0.0035241419],
                [-0.010588046, -0.9999163, -0.0074377647, 1.4483173],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        np.testing.assert_array_equal(unpack_optional(sensor.get_T_sensor_rig()), reference_T_sensor_rig)

    def test_sensor_frame_count_reference_values(self) -> None:
        """Test frames_count matches expected value"""
        sensor = self.loader.get_camera_sensor("camera_front_wide_120fov")
        self.assertEqual(sensor.frames_count, 26)

    def test_sensor_timestamps_reference_values(self) -> None:
        """Test that frame timestamps match expected values"""
        sensor = self.loader.get_camera_sensor("camera_front_wide_120fov")

        # Reference timestamps: (frame_idx, start_timestamp_us, end_timestamp_us)
        reference_frame_timestamps = [
            (0, 1648597318809370, 1648597318840981),
            (3, 1648597318909357, 1648597318940968),
            (4, 1648597318942767, 1648597318974378),
            (7, 1648597319042761, 1648597319074372),
        ]

        for frame_idx, expected_start, expected_end in reference_frame_timestamps:
            actual_start = sensor.frames_timestamps_us[frame_idx, 0]
            actual_end = sensor.frames_timestamps_us[frame_idx, 1]
            self.assertEqual(actual_start, expected_start, f"Frame {frame_idx} start timestamp mismatch")
            self.assertEqual(actual_end, expected_end, f"Frame {frame_idx} end timestamp mismatch")

    def test_sensor_poses_by_timestamp_reference_values(self) -> None:
        """Test T_rig_world at known timestamps matches reference values."""
        # Reference poses keyed by timestamp_us
        reference_poses = {
            # Frame 0 START
            1648597318809370: np.array(
                [
                    [0.994072, 0.108689055, -0.0027365193, -0.10483271],
                    [-0.1083891, 0.99267316, 0.05340203, -7.33575],
                    [0.008520685, -0.052788854, 0.99856937, 0.4586895],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 0 END
            1648597318840981: np.array(
                [
                    [0.9943994, 0.10563379, -0.0033572735, -0.055768613],
                    [-0.105360806, 0.9933232, 0.046990618, -7.133101],
                    [0.008298654, -0.046373717, 0.9988897, 0.43542957],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 3 START
            1648597318909357: np.array(
                [
                    [0.9947975, 0.10178284, -0.004263375, 0.008754347],
                    [-0.10156045, 0.99415636, 0.036586877, -6.863315],
                    [0.007962378, -0.035963543, 0.9993214, 0.40074944],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 3 END
            1648597318940968: np.array(
                [
                    [0.9941264, 0.10816693, -0.0035539374, -0.08399431],
                    [-0.107923664, 0.993271, 0.042014558, -7.2351894],
                    [0.008074609, -0.041384228, 0.9991107, 0.43077266],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 4 START
            1648597318942767: np.array(
                [
                    [0.994087, 0.10853001, -0.0035125145, -0.089272685],
                    [-0.10828564, 0.9932185, 0.042323276, -7.2563534],
                    [0.00808204, -0.041692663, 0.9990978, 0.4324813],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 4 END
            1648597318974378: np.array(
                [
                    [0.9933726, 0.11490519, -0.0027662509, -0.18202133],
                    [-0.114643395, 0.9922587, 0.047744706, -7.6282277],
                    [0.008230952, -0.04711115, 0.99885577, 0.4625045],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 7 START
            1648597319042761: np.array(
                [
                    [0.99407494, 0.10865563, -0.0029973236, -0.116565935],
                    [-0.10847275, 0.9934174, 0.036817934, -7.1801877],
                    [0.0069780694, -0.036274657, 0.99931747, 0.39714238],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
            # Frame 7 END
            1648597319074372: np.array(
                [
                    [0.99496245, 0.100186095, -0.0035222045, -0.012373716],
                    [-0.10006499, 0.994655, 0.025464071, -6.625067],
                    [0.0060545243, -0.024983346, 0.99966955, 0.33072114],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            ),
        }

        # Query poses from pose graph
        timestamps = np.array(list(reference_poses.keys()), dtype=np.uint64)
        actual_poses = self.loader.pose_graph.evaluate_poses("rig", "world", timestamps)

        # Verify each pose matches (use almost_equal due to float32 interpolation precision)
        for i, ts in enumerate(reference_poses.keys()):
            np.testing.assert_array_almost_equal(
                actual_poses[i],
                reference_poses[ts],
                decimal=6,
                err_msg=f"T_rig_world mismatch at timestamp {ts}",
            )

    def test_closest_frame_index_reference_values(self) -> None:
        """Test get_closest_frame_index returns expected frame indices"""
        sensor = self.loader.get_camera_sensor("camera_front_wide_120fov")

        # Reference: (query_timestamp, expected_frame_idx)
        reference_queries = [
            (1648597318840981, 0),  # Frame 0 END timestamp
            (1648597318940968, 3),  # Frame 3 END timestamp
            (1648597318974378, 4),  # Frame 4 END timestamp
            (1648597319074372, 7),  # Frame 7 END timestamp
        ]

        for query_ts, expected_idx in reference_queries:
            actual_idx = sensor.get_closest_frame_index(query_ts)
            self.assertEqual(actual_idx, expected_idx, f"get_closest_frame_index({query_ts}) mismatch")

    def test_rig_world_poses_for_all_sensors(self) -> None:
        """Test that rig-world poses can be evaluated for all frame start/end times for all sensors"""
        # Collect all sensors: cameras, lidars, radars
        sensors: List[Tuple[str, str, SensorProtocol]] = []
        for camera_id in self.loader.camera_ids:
            sensors.append(("camera", camera_id, self.loader.get_camera_sensor(camera_id)))
        for lidar_id in self.loader.lidar_ids:
            sensors.append(("lidar", lidar_id, self.loader.get_lidar_sensor(lidar_id)))
        for radar_id in self.loader.radar_ids:
            sensors.append(("radar", radar_id, self.loader.get_radar_sensor(radar_id)))

        for sensor_type, sensor_id, sensor in sensors:
            with self.subTest(sensor_type=sensor_type, sensor_id=sensor_id):
                timestamps = sensor.frames_timestamps_us

                # Should be able to evaluate poses for all frame timestamps without error
                poses = self.loader.pose_graph.evaluate_poses("rig", "world", timestamps)

                # Verify shape: (N, 2, 4, 4) transformation matrices
                self.assertEqual(poses.shape, (len(timestamps), 2, 4, 4))

                # Verify all poses are valid transformation matrices (last row should be [0, 0, 0, 1])
                self.assertTrue(np.allclose(poses[:, :, 3, :], np.array([0.0, 0.0, 0.0, 1.0])))

    def test_cuboid_observations_reference_values(self) -> None:
        """Test cuboid track observations match reference values"""
        observations = list(self.loader.get_cuboid_track_observations())

        # Reference values: total observation count
        self.assertEqual(len(observations), 148)

        # Reference values for first observation
        first_obs = observations[0]
        self.assertEqual(first_obs.track_id, "b95fd6f978e83165e0a065230bf00ea8f41a1d2f")
        self.assertEqual(first_obs.class_id, "automobile")
        self.assertEqual(first_obs.timestamp_us, 1648597318800163)
        self.assertEqual(first_obs.reference_frame_id, "lidar_gt_top_p128_v4p5")
        self.assertEqual(first_obs.reference_frame_timestamp_us, 1648597318900083)

        # BBox3 values for first observation (use almost_equal for float comparison)
        np.testing.assert_array_almost_equal(
            first_obs.bbox3.centroid,
            (-12.650735855102539, -1.3851573467254639, -0.9924717545509338),
            decimal=5,
        )
        np.testing.assert_array_almost_equal(
            first_obs.bbox3.dim,
            (4.159830093383789, 1.8550034761428833, 1.6977629661560059),
            decimal=5,
        )
        np.testing.assert_array_almost_equal(
            first_obs.bbox3.rot,
            (-0.01817314885556698, -0.010435115545988083, 0.06443758308887482),
            decimal=5,
        )

        # Reference values for second observation (different track)
        second_obs = observations[1]
        self.assertEqual(second_obs.track_id, "443fd5dc167479746ef5ac285af078505d00be53")
        self.assertEqual(second_obs.class_id, "automobile")
        self.assertEqual(second_obs.timestamp_us, 1648597318803918)

        # Reference values for third observation
        third_obs = observations[2]
        self.assertEqual(third_obs.track_id, "718b491f98662e3f820a72966e5f6e1ed314aba4")
        self.assertEqual(third_obs.class_id, "automobile")
        self.assertEqual(third_obs.timestamp_us, 1648597318806465)

    def test_cuboid_observations_timestamp_filtering(self) -> None:
        """Test that timestamp_interval_us correctly filters cuboid track observations"""

        # Get all observations to establish reference data
        all_observations = list(self.loader.get_cuboid_track_observations())
        self.assertEqual(len(all_observations), 148)

        all_timestamps = sorted(obs.timestamp_us for obs in all_observations)
        min_ts = all_timestamps[0]
        max_ts = all_timestamps[-1]

        # None (default) returns all observations
        all_observations_none = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=None))
        self.assertEqual(len(all_observations_none), 148)

        # Interval covering the full timestamp range returns all observations
        full_interval = HalfClosedInterval.from_start_end(min_ts, max_ts)
        full_observations = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=full_interval))
        self.assertEqual(len(full_observations), 148)

        # Interval strictly between second and third observation timestamps (half-closed [start, stop))
        # First observation has timestamp 1648597318800163, second 1648597318803918, third 1648597318806465
        # Use an interval [second_ts, third_ts) which should include the second but exclude the third
        second_ts = all_timestamps[1]
        third_ts = all_timestamps[2]
        narrow_interval = HalfClosedInterval(second_ts, third_ts)
        narrow_observations = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=narrow_interval))
        # All returned observations must have timestamp_us in the interval
        for obs in narrow_observations:
            self.assertGreaterEqual(obs.timestamp_us, narrow_interval.start)
            self.assertLess(obs.timestamp_us, narrow_interval.stop)
        # Must include the second observation (start is inclusive)
        self.assertTrue(any(obs.timestamp_us == second_ts for obs in narrow_observations))
        # Must exclude the third observation (stop is exclusive)
        self.assertFalse(any(obs.timestamp_us == third_ts for obs in narrow_observations))
        # Must be fewer than all observations
        self.assertLess(len(narrow_observations), 148)
        self.assertGreater(len(narrow_observations), 0)

        # Disjoint interval (far in the future) returns 0 observations
        disjoint_interval = HalfClosedInterval(max_ts + 1000000, max_ts + 2000000)
        disjoint_observations = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=disjoint_interval))
        self.assertEqual(len(disjoint_observations), 0)

        # Interval that starts exactly at an observation's timestamp includes it (half-closed start)
        start_boundary = HalfClosedInterval(min_ts, min_ts + 1)
        start_observations = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=start_boundary))
        self.assertTrue(any(obs.timestamp_us == min_ts for obs in start_observations))

        # Interval that stops exactly at an observation's timestamp excludes it (half-closed stop)
        stop_boundary = HalfClosedInterval(min_ts - 1, min_ts)
        stop_observations = list(self.loader.get_cuboid_track_observations(timestamp_interval_us=stop_boundary))
        self.assertFalse(any(obs.timestamp_us == min_ts for obs in stop_observations))


@parameterized_class(
    ("store_type"),
    [
        ("itar",),
        ("directory",),
    ],
)
class TestPointCloudsSourceIntegration(unittest.TestCase):
    """Integration tests for PointCloudsSourceProtocol via SequenceLoaderV4.

    Writes a REAL V4 dataset (poses, intrinsics, lidar, point_clouds) using Writers,
    finalizes, then loads through SequenceLoaderV4 and verifies the point-clouds
    source protocol works correctly for both native and lidar-adapted sources.
    """

    store_type: Literal["itar", "directory"]

    # helpers

    @staticmethod
    def _normalize_directions(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        norms = np.linalg.norm(vectors, axis=1)
        return vectors / norms[:, np.newaxis], norms

    # setUp

    def setUp(self) -> None:
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)
        self._rng = np.random.default_rng(42)

        self._tempdir = tempfile.TemporaryDirectory()

        ref_sequence_id = "pc-source-test"
        ref_ts_interval = HalfClosedInterval(0, 1_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tempdir.name),
            store_base_name=ref_sequence_id,
            sequence_id=ref_sequence_id,
            sequence_timestamp_interval_us=ref_ts_interval,
            store_type=self.store_type,
            generic_meta_data={},
        )

        # Poses
        T_rig_worlds = np.stack(
            [
                np.block(
                    [
                        [
                            R.from_euler("xyz", [0, a, 0], degrees=True).as_matrix(),
                            np.array([a * 0.01, 0, 0]).reshape(3, 1),
                        ],
                        [np.array([0, 0, 0, 1])],
                    ]
                )
                for a in [0.0, 0.5, 1.0]
            ]
        )
        T_rig_world_timestamps_us = np.array([0, 500_000, 1_000_000], dtype=np.uint64)

        T_lidar_rig = np.block(
            [
                [R.from_euler("xyz", [1, 2, 3], degrees=True).as_matrix(), np.array([0.5, 0.1, -0.2]).reshape(3, 1)],
                [np.array([0, 0, 0, 1])],
            ]
        ).astype(np.float32)

        poses_writer = store_writer.register_component_writer(
            PosesComponent.Writer,
            "default",
            group_name=None,
        )
        poses_writer.store_dynamic_pose(
            source_frame_id="rig",
            target_frame_id="world",
            poses=T_rig_worlds,
            timestamps_us=T_rig_world_timestamps_us,
        )
        poses_writer.store_static_pose(
            source_frame_id="test_lidar",
            target_frame_id="rig",
            pose=T_lidar_rig,
        )

        # Intrinsics
        intrinsics_writer = store_writer.register_component_writer(
            IntrinsicsComponent.Writer,
            "default",
            "intrinsics",
        )
        self.ref_lidar_intrinsics = RowOffsetStructuredSpinningLidarModelParameters(
            spinning_frequency_hz=10.0,
            spinning_direction="ccw",
            n_rows=32,
            n_columns=360,
            row_elevations_rad=np.linspace(0.25, -0.43, 32, dtype=np.float32),
            column_azimuths_rad=np.linspace(-3.14, 3.14, 360, dtype=np.float32),
            row_azimuth_offsets_rad=np.zeros(32, dtype=np.float32),
        )
        intrinsics_writer.store_lidar_intrinsics("test_lidar", self.ref_lidar_intrinsics)

        # Lidar frames
        lidar_writer = store_writer.register_component_writer(
            LidarSensorComponent.Writer,
            "test_lidar",
            "lidars",
        )

        # Frame 0: 5 rays, 1 return, with model_element, generic_data={"rgb": (5,3)}
        self.ref_lidar_dir0, lidar_dist0 = self._normalize_directions(self._rng.random((5, 3)).astype(np.float32) + 0.1)
        self.ref_lidar_ts0 = np.linspace(0, 500_000, num=5, dtype=np.uint64)
        self.ref_lidar_model_element0 = np.arange(10, dtype=np.uint16).reshape(5, 2)
        self.ref_lidar_distance_m0 = lidar_dist0[np.newaxis, :]
        self.ref_lidar_intensity0 = self._rng.random((1, 5)).astype(np.float32)
        self.ref_lidar_rgb0 = self._rng.integers(0, 256, size=(5, 3), dtype=np.uint8)
        self.ref_lidar_frame_ts0 = np.array([0, 500_000], dtype=np.uint64)

        lidar_writer.store_frame(
            self.ref_lidar_dir0,
            self.ref_lidar_ts0,
            self.ref_lidar_model_element0,
            self.ref_lidar_distance_m0,
            self.ref_lidar_intensity0,
            self.ref_lidar_frame_ts0,
            generic_data={"rgb": self.ref_lidar_rgb0},
            generic_meta_data={"frame": 0},
        )

        # Frame 1: 8 rays, 2 returns, no model_element, generic_data={"rgb": (8,3)}
        self.ref_lidar_dir1, lidar_dist1 = self._normalize_directions(self._rng.random((8, 3)).astype(np.float32) + 0.1)
        self.ref_lidar_ts1 = np.linspace(500_001, 1_000_000, num=8, dtype=np.uint64)
        self.ref_lidar_rgb1 = self._rng.integers(0, 256, size=(8, 3), dtype=np.uint8)
        self.ref_lidar_frame_ts1 = np.array([500_001, 1_000_000], dtype=np.uint64)

        # Build 2-return distances and intensities with some NaN for return 1
        absent_mask = np.zeros((2, 8), dtype=bool)
        absent_mask[1, 3:6] = True  # three absent entries in second return

        self.ref_lidar_distance_m1 = np.stack((lidar_dist1, lidar_dist1 + 0.1)).astype(np.float32)
        self.ref_lidar_distance_m1[absent_mask] = np.nan

        self.ref_lidar_intensity1 = self._rng.random((2, 8)).astype(np.float32)
        self.ref_lidar_intensity1[absent_mask] = np.nan

        self.ref_lidar_valid_mask1 = ~absent_mask

        lidar_writer.store_frame(
            self.ref_lidar_dir1,
            self.ref_lidar_ts1,
            None,  # no model_element
            self.ref_lidar_distance_m1,
            self.ref_lidar_intensity1,
            self.ref_lidar_frame_ts1,
            generic_data={"rgb": self.ref_lidar_rgb1},
            generic_meta_data={"frame": 1},
        )

        # PointCloudsComponent ("sfm_points")
        self.ref_pc_xyz = self._rng.random((10, 3)).astype(np.float32)
        self.ref_pc_rgb = self._rng.integers(0, 256, size=(10, 3), dtype=np.uint8)
        self.ref_pc_score = self._rng.random(2).astype(np.float32)

        pc_writer = store_writer.register_component_writer(
            PointCloudsComponent.Writer,
            "sfm_points",
            coordinate_unit=PointCloud.CoordinateUnit.METERS,
            attribute_schemas={
                "rgb": PointCloudsComponent.AttributeSchema(
                    transform_type=PointCloud.AttributeTransformType.INVARIANT,
                    dtype=np.dtype("uint8"),
                    shape_suffix=(3,),
                ),
            },
        )
        pc_writer.store_pc(
            xyz=self.ref_pc_xyz,
            reference_frame_id="world",
            reference_frame_timestamp_us=500_000,
            attributes={"rgb": self.ref_pc_rgb},
            generic_data={"score": self.ref_pc_score},
            generic_meta_data={"source": "sfm"},
        )

        # Finalize & Load
        store_paths = store_writer.finalize()

        reader = SequenceComponentGroupsReader(store_paths, open_consolidated=False)
        self.loader = SequenceLoaderV4(
            reader,
            masks_component_group_name=None,
            cuboids_component_group_name=None,
        )

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    # Tests

    def test_point_clouds_ids(self) -> None:
        """point_clouds_ids returns only native sources, not lidar/radar."""
        ids = self.loader.point_clouds_ids
        self.assertEqual(ids, ["sfm_points"])
        self.assertNotIn("test_lidar", ids)

    def test_native_point_clouds_source(self) -> None:
        """Verify native source: xyz, attributes, reference frame, coordinate_unit, generic_data."""
        src = self.loader.get_point_clouds_source("sfm_points")

        self.assertEqual(src.point_clouds_source_id, "sfm_points")
        self.assertEqual(src.pcs_count, 1)
        np.testing.assert_array_equal(src.pc_timestamps_us, np.array([500_000], dtype=np.uint64))

        pc = src.get_pc(0)
        np.testing.assert_array_almost_equal(pc.xyz, self.ref_pc_xyz)
        self.assertEqual(pc.reference_frame_id, "world")
        self.assertEqual(pc.reference_frame_timestamp_us, 500_000)
        self.assertEqual(pc.coordinate_unit, PointCloud.CoordinateUnit.METERS)

        # Schema attribute "rgb" should be in attribute_names
        self.assertIn("rgb", pc.attribute_names)
        np.testing.assert_array_equal(pc.get_attribute("rgb"), self.ref_pc_rgb)

        # generic_data "score" should NOT be in attribute_names but accessible via get_pc_generic_data
        self.assertNotIn("score", pc.attribute_names)
        self.assertTrue(src.has_pc_generic_data(0, "score"))
        np.testing.assert_array_almost_equal(src.get_pc_generic_data(0, "score"), self.ref_pc_score)
        self.assertEqual(sorted(src.get_pc_generic_data_names(0)), ["score"])
        self.assertEqual(src.get_pc_generic_meta_data(0), {"source": "sfm"})

    def test_lidar_adapted_source(self) -> None:
        """Verify adapter: pcs_count matches frames_count, PointCloud has intensity/timestamp_us/valid_mask.
        Sensor generic_data (rgb) NOT in PointCloud attributes but accessible via get_pc_generic_data.
        """
        src = self.loader.get_point_clouds_source("test_lidar")

        self.assertEqual(src.point_clouds_source_id, "test_lidar")
        self.assertEqual(src.pcs_count, 2)

        # Check timestamps (end-of-frame)
        np.testing.assert_array_equal(
            src.pc_timestamps_us,
            np.array([500_000, 1_000_000], dtype=np.uint64),
        )

        # Frame 0
        pc0 = src.get_pc(0)
        self.assertEqual(pc0.points_count, 5)
        self.assertEqual(pc0.reference_frame_id, "test_lidar")
        self.assertEqual(pc0.reference_frame_timestamp_us, 500_000)
        self.assertEqual(pc0.coordinate_unit, PointCloud.CoordinateUnit.METERS)

        # Attributes should include timestamp_us, valid_mask, intensity (lidar)
        self.assertIn("timestamp_us", pc0.attribute_names)
        self.assertIn("valid_mask", pc0.attribute_names)
        self.assertIn("intensity", pc0.attribute_names)

        np.testing.assert_array_equal(pc0.get_attribute("timestamp_us"), self.ref_lidar_ts0)
        np.testing.assert_array_equal(
            pc0.get_attribute("valid_mask"),
            np.ones(5, dtype=bool),
        )
        np.testing.assert_array_almost_equal(
            pc0.get_attribute("intensity"),
            self.ref_lidar_intensity0[0],
        )

        # Sensor generic_data (rgb) is auto-promoted to a PointCloud attribute
        # (default GenericDataPromotion matches "rgb" with shape (N, 3))
        self.assertIn("rgb", pc0.attribute_names)
        np.testing.assert_array_equal(pc0.get_attribute("rgb"), self.ref_lidar_rgb0)
        self.assertEqual(pc0.get_attribute_transform_type("rgb"), PointCloud.AttributeTransformType.INVARIANT)

        # Also still accessible via get_pc_generic_data (forwarded from sensor)
        self.assertTrue(src.has_pc_generic_data(0, "rgb"))
        np.testing.assert_array_equal(src.get_pc_generic_data(0, "rgb"), self.ref_lidar_rgb0)
        self.assertEqual(src.get_pc_generic_data_names(0), ["rgb"])

    def test_lidar_adapter_model_element(self) -> None:
        """model_element present for frame 0, absent for frame 1."""
        src = self.loader.get_point_clouds_source("test_lidar")

        pc0 = src.get_pc(0)
        self.assertIn("model_element", pc0.attribute_names)
        np.testing.assert_array_equal(
            pc0.get_attribute("model_element"),
            self.ref_lidar_model_element0,
        )

        pc1 = src.get_pc(1)
        self.assertNotIn("model_element", pc1.attribute_names)

    def test_lidar_adapter_multi_return(self) -> None:
        """Use return_index=0 vs return_index=1 for frame 1:
        - Different xyz values (different distances)
        - Different intensity values
        - Different valid_mask (return 0 all valid, return 1 has some invalid)
        """
        src0 = self.loader.get_point_clouds_source("test_lidar", return_index=0)
        src1 = self.loader.get_point_clouds_source("test_lidar", return_index=1)

        pc0 = src0.get_pc(1)  # frame 1, return 0
        pc1 = src1.get_pc(1)  # frame 1, return 1

        # Different xyz (different distances lead to different point positions)
        self.assertFalse(np.allclose(pc0.xyz, pc1.xyz))

        # Different intensity values
        intensity0 = pc0.get_attribute("intensity")
        intensity1 = pc1.get_attribute("intensity")
        # Note: where return 1 is absent, its intensity is NaN
        valid_both = self.ref_lidar_valid_mask1[0] & self.ref_lidar_valid_mask1[1]
        if np.any(valid_both):
            # For valid entries, intensities may differ (random)
            pass  # Just check they're different arrays
        self.assertFalse(np.array_equal(intensity0, intensity1))

        # Different valid_mask
        mask0 = pc0.get_attribute("valid_mask")
        mask1 = pc1.get_attribute("valid_mask")

        # Return 0: all valid
        np.testing.assert_array_equal(mask0, self.ref_lidar_valid_mask1[0])
        self.assertTrue(np.all(mask0))

        # Return 1: some invalid
        np.testing.assert_array_equal(mask1, self.ref_lidar_valid_mask1[1])
        self.assertFalse(np.all(mask1))

    def test_lidar_adapter_generic_meta_data(self) -> None:
        """Adapter forwards per-pc generic metadata from the sensor."""
        src = self.loader.get_point_clouds_source("test_lidar")
        self.assertEqual(src.get_pc_generic_meta_data(0), {"frame": 0})
        self.assertEqual(src.get_pc_generic_meta_data(1), {"frame": 1})

    def test_lidar_adapter_missing_generic_data(self) -> None:
        """has_pc_generic_data returns False for non-existent names."""
        src = self.loader.get_point_clouds_source("test_lidar")
        self.assertFalse(src.has_pc_generic_data(0, "nonexistent"))

    def test_promoted_generic_data_shape_mismatch(self) -> None:
        """A promoted generic data entry of an unexpected shape raises ValueError when accessed"""
        src = RayBundleSensorPointCloudsSourceAdapter(
            self.loader.get_lidar_sensor("test_lidar"),
            promote_generic_data={"rgb": RayBundleSensorPointCloudsSourceAdapter.GenericDataPromotion((4,))},
        )
        pc0 = src.get_pc(0)
        with self.assertRaisesRegex(ValueError, "Promoted generic_data 'rgb' shape"):
            pc0.get_attribute("rgb")

    def test_unknown_id_raises_key_error(self) -> None:
        """Requesting a non-existent source raises KeyError."""
        with self.assertRaises(KeyError):
            self.loader.get_point_clouds_source("nonexistent_source")

    def test_pc_index_range(self) -> None:
        """Strided access works for both native and adapted sources."""
        # Native source: 1 pc
        native_src = self.loader.get_point_clouds_source("sfm_points")
        self.assertEqual(list(native_src.get_pc_index_range()), [0])
        self.assertEqual(list(native_src.get_pc_index_range(0, 1)), [0])
        self.assertEqual(list(native_src.get_pc_index_range(0, 0)), [])

        # Adapted lidar source: 2 pcs (frames)
        lidar_src = self.loader.get_point_clouds_source("test_lidar")
        self.assertEqual(list(lidar_src.get_pc_index_range()), [0, 1])
        self.assertEqual(list(lidar_src.get_pc_index_range(0, 2, 2)), [0])
        self.assertEqual(list(lidar_src.get_pc_index_range(1, 2)), [1])
        self.assertEqual(list(lidar_src.get_pc_index_range(step=1)), [0, 1])


@parameterized_class(
    ("store_type"),
    [
        ("itar",),
        ("directory",),
    ],
)
class TestCameraLabelsCompatIntegration(unittest.TestCase):
    """Integration tests for camera labels compat API via SequenceLoaderV4.

    Writes V4 data (poses + camera labels of different types/cameras), finalizes,
    then loads through SequenceLoaderV4 and verifies the compat protocol surface:
    camera_labels_ids, get_camera_labels, query_camera_labels, and the CameraLabels wrapper.
    """

    store_type: Literal["itar", "directory"]

    def setUp(self) -> None:
        np.set_printoptions(floatmode="unique", linewidth=200, suppress=True)

        self._tempdir = tempfile.TemporaryDirectory()

        ref_sequence_id = "camera-labels-compat-test"
        ref_ts_interval = HalfClosedInterval(0, 10_000_001)

        store_writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tempdir.name),
            store_base_name=ref_sequence_id,
            sequence_id=ref_sequence_id,
            sequence_timestamp_interval_us=ref_ts_interval,
            store_type=self.store_type,
            generic_meta_data={},
        )

        # Poses (minimal, required by SequenceLoaderV4)
        T_rig_worlds = np.stack(
            [
                np.block(
                    [
                        [R.from_euler("xyz", [0, a, 0], degrees=True).as_matrix(), np.zeros((3, 1))],
                        [np.array([0, 0, 0, 1])],
                    ]
                )
                for a in [0.0, 1.0]
            ]
        )
        T_rig_world_timestamps_us = np.array([0, 10_000_000], dtype=np.uint64)

        poses_writer = store_writer.register_component_writer(PosesComponent.Writer, "default", group_name=None)
        poses_writer.store_dynamic_pose(
            source_frame_id="rig",
            target_frame_id="world",
            poses=T_rig_worlds,
            timestamps_us=T_rig_world_timestamps_us,
        )

        # Intrinsics (minimal, required by SequenceLoaderV4)
        _ = store_writer.register_component_writer(IntrinsicsComponent.Writer, "default", "intrinsics")

        # Camera Labels: depth for "front" camera
        self.ref_depth_descriptor = CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.DEPTH_Z_M,
            label_schema=LabelSchema(
                dtype=np.dtype("float32"),
                shape_suffix=(),
                encoding=LabelEncoding.RAW,
            ),
            label_source=LabelSource.AUTOLABEL,
        )
        depth_writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            self.ref_depth_descriptor.default_instance_name,
            generic_meta_data={"pipeline": "autolabel-v2"},
            descriptor=self.ref_depth_descriptor,
        )
        self.ref_depth1 = np.random.default_rng(1).random((32, 40), dtype=np.float32) * 100.0
        self.ref_depth2 = np.random.default_rng(2).random((32, 40), dtype=np.float32) * 50.0
        depth_writer.store_label(data=self.ref_depth1, timestamp_us=1_000_000)
        depth_writer.store_label(data=self.ref_depth2, timestamp_us=2_000_000)

        # Camera Labels: segmentation for "front" camera
        self.ref_seg_descriptor = CameraLabelDescriptor(
            camera_id="front",
            label_type=LabelType.SEGMENTATION_SEMANTIC,
            label_schema=LabelSchema(
                dtype=np.dtype("uint8"),
                shape_suffix=(),
                encoding=LabelEncoding.RAW,
            ),
            label_source=LabelSource.GT_ANNOTATION,
        )
        seg_writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            self.ref_seg_descriptor.default_instance_name,
            generic_meta_data={},
            descriptor=self.ref_seg_descriptor,
        )
        self.ref_seg1 = np.random.default_rng(3).integers(0, 20, size=(32, 40), dtype=np.uint8)
        seg_writer.store_label(data=self.ref_seg1, timestamp_us=1_000_000)

        # Camera Labels: depth for "rear" camera
        self.ref_rear_depth_descriptor = CameraLabelDescriptor(
            camera_id="rear",
            label_type=LabelType.DEPTH_Z_M,
            label_schema=LabelSchema(
                dtype=np.dtype("float32"),
                shape_suffix=(),
                encoding=LabelEncoding.RAW,
            ),
            label_source=LabelSource.AUTOLABEL,
        )
        rear_depth_writer = store_writer.register_component_writer(
            CameraLabelsComponent.Writer,
            self.ref_rear_depth_descriptor.default_instance_name,
            generic_meta_data={},
            descriptor=self.ref_rear_depth_descriptor,
        )
        self.ref_rear_depth1 = np.random.default_rng(4).random((32, 40), dtype=np.float32) * 80.0
        rear_depth_writer.store_label(data=self.ref_rear_depth1, timestamp_us=3_000_000)

        # Finalize & Load
        store_paths = store_writer.finalize()

        reader = SequenceComponentGroupsReader(store_paths, open_consolidated=False)
        self.loader = SequenceLoaderV4(
            reader,
            masks_component_group_name=None,
            cuboids_component_group_name=None,
        )

    def tearDown(self) -> None:
        self._tempdir.cleanup()

    # Tests: camera_labels_ids

    def test_camera_labels_ids(self) -> None:
        """camera_labels_ids returns all registered label instance names."""
        ids = self.loader.camera_labels_ids
        self.assertEqual(len(ids), 3)
        self.assertIn("depth.z@front", ids)
        self.assertIn("segmentation.semantic@front", ids)
        self.assertIn("depth.z@rear", ids)

    # Tests: get_camera_labels

    def test_get_camera_labels_depth_front(self) -> None:
        """get_camera_labels returns a CameraLabelsProtocol with correct properties."""
        labels = self.loader.get_camera_labels("depth.z@front")

        # Verify label_descriptor
        descriptor = labels.label_descriptor
        self.assertEqual(descriptor.camera_id, "front")
        self.assertEqual(descriptor.label_type, LabelType.DEPTH_Z_M)
        self.assertEqual(descriptor.label_type.category, LabelCategory.DEPTH)
        self.assertEqual(descriptor.label_source, LabelSource.AUTOLABEL)
        self.assertEqual(descriptor.label_schema.encoding, LabelEncoding.RAW)
        self.assertEqual(descriptor.label_schema.dtype, np.dtype("float32"))

        # Verify labels_count
        self.assertEqual(labels.labels_count, 2)

        # Verify label_timestamps_us
        np.testing.assert_array_equal(
            labels.label_timestamps_us,
            np.array([1_000_000, 2_000_000], dtype=np.uint64),
        )

        # Verify labels_generic_meta_data
        self.assertEqual(labels.labels_generic_meta_data, {"pipeline": "autolabel-v2"})

    def test_get_camera_labels_data_access(self) -> None:
        """get_label() returns correct data for each timestamp."""
        labels = self.loader.get_camera_labels("depth.z@front")

        # First label
        handle1 = labels.get_label(1_000_000)
        np.testing.assert_array_almost_equal(handle1.get_data(), self.ref_depth1)
        self.assertEqual(handle1.timestamp_us, 1_000_000)
        # RAW encoding -> get_encoded_data returns None
        self.assertIsNone(handle1.get_encoded_data())

        # Second label
        handle2 = labels.get_label(2_000_000)
        np.testing.assert_array_almost_equal(handle2.get_data(), self.ref_depth2)
        self.assertEqual(handle2.timestamp_us, 2_000_000)

    def test_get_camera_labels_segmentation(self) -> None:
        """Segmentation labels are accessible through the compat layer."""
        labels = self.loader.get_camera_labels("segmentation.semantic@front")

        self.assertEqual(labels.labels_count, 1)
        self.assertEqual(labels.label_descriptor.camera_id, "front")
        self.assertEqual(labels.label_descriptor.label_type, LabelType.SEGMENTATION_SEMANTIC)
        self.assertEqual(labels.label_descriptor.label_type.category, LabelCategory.SEGMENTATION)

        handle = labels.get_label(1_000_000)
        np.testing.assert_array_equal(handle.get_data(), self.ref_seg1)

    def test_get_camera_labels_rear(self) -> None:
        """Labels from a different camera are accessible."""
        labels = self.loader.get_camera_labels("depth.z@rear")

        self.assertEqual(labels.labels_count, 1)
        self.assertEqual(labels.label_descriptor.camera_id, "rear")

        handle = labels.get_label(3_000_000)
        np.testing.assert_array_almost_equal(handle.get_data(), self.ref_rear_depth1)

    def test_get_camera_labels_unknown_raises(self) -> None:
        """Requesting a non-existent label ID raises KeyError."""
        with self.assertRaises(KeyError):
            self.loader.get_camera_labels("nonexistent@camera")

    # Tests: query_camera_labels
    def test_query_camera_labels_by_camera_id(self) -> None:
        """query_camera_labels filters by camera_id correctly."""
        # "front" has 2 label instances (depth + segmentation)
        front_labels = self.loader.query_camera_labels("front")
        self.assertEqual(len(front_labels), 2)
        camera_ids = {lbl.label_descriptor.camera_id for lbl in front_labels}
        self.assertEqual(camera_ids, {"front"})

        # "rear" has 1 label instance (depth only)
        rear_labels = self.loader.query_camera_labels("rear")
        self.assertEqual(len(rear_labels), 1)
        self.assertEqual(rear_labels[0].label_descriptor.camera_id, "rear")

        # Non-existent camera returns empty list
        empty = self.loader.query_camera_labels("side_left")
        self.assertEqual(len(empty), 0)

    def test_query_camera_labels_by_label_type(self) -> None:
        """query_camera_labels filters by label_type correctly."""
        # Query "front" for DEPTH_Z_M -> should return 1 result
        depth_labels = self.loader.query_camera_labels("front", label_type=LabelType.DEPTH_Z_M)
        self.assertEqual(len(depth_labels), 1)
        self.assertEqual(depth_labels[0].label_descriptor.label_type, LabelType.DEPTH_Z_M)

        # Query "front" for SEGMENTATION_SEMANTIC -> should return 1 result
        seg_labels = self.loader.query_camera_labels("front", label_type=LabelType.SEGMENTATION_SEMANTIC)
        self.assertEqual(len(seg_labels), 1)
        self.assertEqual(seg_labels[0].label_descriptor.label_type, LabelType.SEGMENTATION_SEMANTIC)

        # Query "front" for non-matching type -> empty
        empty = self.loader.query_camera_labels("front", label_type=LabelType.FLOW_OPTICAL_FORWARD_PX)
        self.assertEqual(len(empty), 0)

    def test_query_camera_labels_by_label_category(self) -> None:
        """query_camera_labels filters by label_category correctly."""
        # Query "front" for DEPTH category -> depth.z@front only
        depth_cat = self.loader.query_camera_labels("front", label_category=LabelCategory.DEPTH)
        self.assertEqual(len(depth_cat), 1)
        self.assertEqual(depth_cat[0].label_descriptor.label_type.category, LabelCategory.DEPTH)

        # Query "front" for SEGMENTATION category
        seg_cat = self.loader.query_camera_labels("front", label_category=LabelCategory.SEGMENTATION)
        self.assertEqual(len(seg_cat), 1)
        self.assertEqual(seg_cat[0].label_descriptor.label_type.category, LabelCategory.SEGMENTATION)

        # Query "front" for FLOW category -> empty
        flow_cat = self.loader.query_camera_labels("front", label_category=LabelCategory.FLOW)
        self.assertEqual(len(flow_cat), 0)

    def test_query_camera_labels_combined_filters(self) -> None:
        """query_camera_labels with both label_type and label_category filters."""
        # label_type takes precedence; category is redundant here but shouldn't break
        results = self.loader.query_camera_labels(
            "front", label_type=LabelType.DEPTH_Z_M, label_category=LabelCategory.DEPTH
        )
        self.assertEqual(len(results), 1)

        # Mismatched type vs category: label_type filter is checked first, so if type matches
        # but category doesn't match the type's category, result depends on implementation.
        # The impl checks type first, then category against type.category — so a matching
        # type with matching category should return the result.
        results_mismatch = self.loader.query_camera_labels(
            "front", label_type=LabelType.DEPTH_Z_M, label_category=LabelCategory.FLOW
        )
        # DEPTH_Z_M.category is DEPTH, not FLOW, so this should be filtered out
        self.assertEqual(len(results_mismatch), 0)


class _MarkerImageDecoder:
    """A CPU image decoder (decoding with PIL) recording the images it decodes"""

    def __init__(self, supported: bool = True) -> None:
        self.decoded: List[EncodedImage] = []
        self._pil = PILImageDecoder()
        self._supported = supported

    def __repr__(self) -> str:
        return f"_MarkerImageDecoder(supported={self._supported})"

    @property
    def device(self) -> Device:
        return Device.CPU

    def supports(self, encoding: ImageEncoding) -> bool:
        return self._supported

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        self.decoded.extend(images)
        return self._pil.decode_images(images)


class _DevicelessImageDecoder(_MarkerImageDecoder):
    """An image decoder whose device raises (resolving the decoder of a read must not evaluate its properties)"""

    @property
    def device(self) -> Device:
        raise RuntimeError("evaluated the decoder's device")


class _GPUArray:
    """An array in (fake) GPU memory"""

    shape = (4, 5, 3)

    def __dlpack__(self, *, stream: None = None) -> Any:
        raise NotImplementedError

    def __dlpack_device__(self) -> Tuple[int, int]:
        return (2, 0)


class _GPUImageDecoder:
    """An image decoder decoding to (fake) GPU memory"""

    @property
    def device(self) -> Device:
        return Device("cuda", 0)

    def supports(self, encoding: ImageEncoding) -> bool:
        return True

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        return [cast(DLPackArray, _GPUArray()) for _ in images]


class TestCompatV4CameraReads(unittest.TestCase):
    """Encoded and decoded image reads of image cameras of the V4 compat layer"""

    CAMERA_ID = "camera_front_wide_120fov"

    loader: SequenceLoaderV4
    camera: AsyncCameraSensorProtocol
    frame_indices: List[int]

    @classmethod
    def setUpClass(cls) -> None:
        cls.loader = SequenceLoaderV4(SequenceComponentGroupsReader([_TEST_DATA_PATH]))
        cls.camera = cls.loader.get_camera_sensor(cls.CAMERA_ID)
        cls.frame_indices = [0, cls.camera.frames_count - 1, 1]

    def setUp(self) -> None:
        self.addCleanup(set_default_decoders, None)

    def _stored(self, frame_index: int) -> Tuple[bytes, str]:
        """The stored image data and format of a frame, read from the camera component's store directly"""
        camera_reader = cast(SequenceLoaderV4.CameraSensor, self.camera).camera_reader
        timestamp_us = int(self.camera.frames_timestamps_us[frame_index, 1])
        image_array = camera_reader._group.array(camera_reader._frame_path(timestamp_us, "image"))
        return image_array.read_bytes(), image_array.attr_str("format")

    def _pil_decoded(self, frame_index: int) -> np.ndarray:
        """The stored image of a frame, decoded by PIL"""
        data, _ = self._stored(frame_index)
        return np.asarray(PILImage.open(io.BytesIO(data)).convert("RGB"))

    def test_encoded_image_reads(self) -> None:
        camera = self.camera
        self.assertEqual(camera.image_encoding, ImageEncoding(ImageEncoding.Codec.JPEG))
        for frame_index in self.frame_indices:
            with self.subTest(frame_index=frame_index):
                data, image_format = self._stored(frame_index)
                image = camera.get_encoded_image(frame_index)
                self.assertIsInstance(image, EncodedImage)
                self.assertEqual(image.data, data)
                self.assertEqual(image.encoding, camera.image_encoding)
                self.assertEqual(image.encoding.codec.value, image_format)
                self.assertEqual(asyncio.run(camera.get_encoded_image_async(frame_index)), image)

    def test_decoded_image_reads(self) -> None:
        camera = self.camera
        indices = self.frame_indices
        reads = (
            [camera.get_decoded_image(i) for i in indices],
            camera.get_decoded_images(indices),
            [asyncio.run(camera.get_decoded_image_async(i)) for i in indices],
            asyncio.run(camera.get_decoded_images_async(indices)),
        )
        for images in reads:
            for image in images:
                self.assertIsInstance(image, DecodedImage)
                self.assertEqual(image.device, Device.CPU)
        single, batch, single_async, batch_async = ([image.to_numpy() for image in images] for images in reads)
        for position, frame_index in enumerate(indices):
            with self.subTest(frame_index=frame_index):
                expected = self._pil_decoded(frame_index)
                self.assertEqual(single[position].dtype, np.uint8)
                self.assertEqual(single[position].shape, expected.shape)
                self.assertEqual(single[position].shape[-1], 3)
                for arrays in (single, batch, single_async, batch_async):
                    np.testing.assert_array_equal(arrays[position], expected)

        # the decoders of a read decode the images (the read images, in the requested order)
        marker = _MarkerImageDecoder()
        decoders: CameraDecoders = {"image": [marker]}
        camera.get_decoded_image(indices[0], decoders=decoders)
        camera.get_decoded_images(indices, decoders=decoders)
        asyncio.run(camera.get_decoded_image_async(indices[0], decoders=decoders))
        asyncio.run(camera.get_decoded_images_async(indices, decoders=decoders))
        expected_images = [camera.get_encoded_image(i) for i in [indices[0], *indices, indices[0], *indices]]
        self.assertEqual(marker.decoded, expected_images)

        # the default decoder decodes images read without a decoder
        default = _MarkerImageDecoder()
        set_default_decoders({"image": [default]})
        camera.get_decoded_image(indices[0])
        asyncio.run(camera.get_decoded_images_async(indices))
        self.assertEqual(default.decoded, [camera.get_encoded_image(i) for i in [indices[0], *indices]])

    def _all_reads(self, decoders: CameraDecoders) -> None:
        """Reads images with all decoded reads (sync / async, single / batch)"""
        camera = self.camera
        indices = self.frame_indices
        camera.get_decoded_image(indices[0], decoders=decoders)
        camera.get_decoded_images(indices, decoders=decoders)
        asyncio.run(camera.get_decoded_image_async(indices[0], decoders=decoders))
        asyncio.run(camera.get_decoded_images_async(indices, decoders=decoders))

    def test_decoders_are_a_fallback_chain(self) -> None:
        """The first image decoder supporting the camera's encoding decodes (decoders after it aren't used)"""
        unsupporting, first, second = _MarkerImageDecoder(False), _MarkerImageDecoder(), _MarkerImageDecoder()
        self._all_reads({"image": [unsupporting, first, second]})
        reads = 2 + 2 * len(self.frame_indices)
        self.assertEqual((len(unsupporting.decoded), len(first.decoded), len(second.decoded)), (0, reads, 0))
        image = self.camera.get_decoded_image(self.frame_indices[0], decoders={"image": [unsupporting, second]})
        np.testing.assert_array_equal(image.to_numpy(), self._pil_decoded(self.frame_indices[0]))
        self.assertEqual(len(second.decoded), 1)

    def test_decoders_without_a_supporting_decoder_raise(self) -> None:
        """Image decoders not supporting the camera's encoding (or none) raise LookupError, never falling back to the
        default decoders"""
        camera = self.camera
        default = _MarkerImageDecoder()
        set_default_decoders({"image": [default]})
        for image_decoders in ([_MarkerImageDecoder(False), _MarkerImageDecoder(False)], []):
            with self.subTest(decoders=image_decoders):
                decoders: CameraDecoders = {"image": image_decoders}
                with self.assertRaisesRegex(LookupError, "jpeg"):
                    camera.get_decoded_image(0, decoders=decoders)
                with self.assertRaisesRegex(LookupError, "jpeg"):
                    camera.get_decoded_images([0], decoders=decoders)
                with self.assertRaisesRegex(LookupError, "jpeg"):
                    asyncio.run(camera.get_decoded_image_async(0, decoders=decoders))
                with self.assertRaisesRegex(LookupError, "jpeg"):
                    asyncio.run(camera.get_decoded_images_async([0], decoders=decoders))
        self.assertEqual(default.decoded, [])

    def test_decoders_of_other_camera_kinds_are_ignored(self) -> None:
        """Decoders of other camera kinds than image cameras are ignored: image cameras decode with the default image
        decoders"""
        other_kind = mock.patch.dict(defaults._REGISTRIES, {"video": defaults._REGISTRIES["image"]})
        other_kind.start()
        self.addCleanup(other_kind.stop)
        other, default = _MarkerImageDecoder(), _MarkerImageDecoder()
        set_default_decoders({"image": [default]})
        self._all_reads(cast(CameraDecoders, {"video": [other]}))
        self.assertEqual(other.decoded, [])
        self.assertEqual(len(default.decoded), 2 + 2 * len(self.frame_indices))

    def test_unknown_decoder_kinds_raise(self) -> None:
        for decoders in ({"images": [_MarkerImageDecoder()]}, {"Image": []}):
            with self.subTest(decoders=decoders):
                with self.assertRaisesRegex(ValueError, "Unknown camera kind"):
                    self.camera.get_decoded_image(0, decoders=cast(CameraDecoders, decoders))
                with self.assertRaisesRegex(ValueError, "Unknown camera kind"):
                    asyncio.run(self.camera.get_decoded_images_async([0], decoders=cast(CameraDecoders, decoders)))

    def test_decoders_must_be_lists(self) -> None:
        with self.assertRaisesRegex(TypeError, "list of decoders"):
            self.camera.get_decoded_image(0, decoders=cast(CameraDecoders, {"image": _MarkerImageDecoder()}))

    def test_decoder_resolution_doesnt_evaluate_properties(self) -> None:
        """Reads only ask decoders which encodings they support (decoders whose device raises decode the images)"""
        decoder = _DevicelessImageDecoder()
        np.testing.assert_array_equal(
            self.camera.get_decoded_image(self.frame_indices[0], decoders={"image": [decoder]}).to_numpy(),
            self._pil_decoded(self.frame_indices[0]),
        )
        self._all_reads({"image": [decoder]})
        self.assertEqual(len(decoder.decoded), 1 + 2 + 2 * len(self.frame_indices))

    def test_deprecated_reads_warn_and_wrap(self) -> None:
        camera = self.camera

        def deprecated(replacement: str) -> Any:
            return self.assertWarnsRegex(NCoreDeprecationWarning, replacement)

        with deprecated(r"get_frame_image\(\).*get_decoded_image\(\)\.to_pil_image\(\)"):
            image = camera.get_frame_image(0)  # ty: ignore[deprecated]
        np.testing.assert_array_equal(np.asarray(image), camera.get_decoded_image(0).to_numpy())
        with deprecated(r"get_frame_image_array\(\).*get_decoded_image\(\)\.to_numpy\(\)"):
            array = camera.get_frame_image_array(0)  # ty: ignore[deprecated]
        self.assertIsInstance(array, np.ndarray)
        np.testing.assert_array_equal(array, camera.get_decoded_image(0).to_numpy())
        encoded = camera.get_encoded_image(0)
        with deprecated(r"get_frame_data\(\).*get_encoded_image\(\)"):
            data = camera.get_frame_data(0)  # ty: ignore[deprecated]
        self.assertIsInstance(data, EncodedImageData)  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)
        self.assertEqual(data.get_encoded_image_format(), encoded.encoding.codec.value)
        with deprecated(r"get_frame_data_async\(\).*get_encoded_image_async\(\)"):
            data = asyncio.run(camera.get_frame_data_async(0))  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)
        with deprecated(
            r"get_frame_handle\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)"
        ):
            handle = camera.get_frame_handle(0)  # ty: ignore[deprecated]
        with deprecated(
            r"get_data\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)"
        ):
            data = handle.get_data()  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)
        with deprecated(
            r"get_data_async\(\).*get_encoded_image\(\) / get_encoded_image_async\(\) "
            r"\(or get_decoded_image\(\) / get_decoded_image_async\(\)\)"
        ):
            data = asyncio.run(handle.get_data_async())  # ty: ignore[deprecated]
        self.assertEqual(data.get_encoded_image_data(), encoded.data)

        # the deprecated decoded reads decode with the default decoder: decoders to other devices than the CPU raise
        # (the conversions to PIL images / numpy arrays are CPU-only)
        set_default_decoders({"image": [_GPUImageDecoder()]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            with self.assertRaisesRegex(TypeError, "CPU memory"):
                camera.get_frame_image(0)  # ty: ignore[deprecated]
            with self.assertRaisesRegex(TypeError, "CPU memory"):
                camera.get_frame_image_array(0)  # ty: ignore[deprecated]

    def test_deprecated_get_frame_image_matches_pil_decoded(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NCoreDeprecationWarning)
            image = self.camera.get_frame_image(0)  # ty: ignore[deprecated]
        np.testing.assert_array_equal(np.asarray(self.camera.get_decoded_image(0).to_pil_image()), np.asarray(image))
        np.testing.assert_array_equal(np.asarray(image), self._pil_decoded(0))

    def test_deprecation_warnings_point_at_the_caller(self) -> None:
        camera = self.camera
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            camera.get_frame_data(0)  # ty: ignore[deprecated]
            camera.get_frame_image(0)  # ty: ignore[deprecated]
            camera.get_frame_handle(0).get_data()  # ty: ignore[deprecated]
        self.assertEqual(len(caught), 4)
        self.assertEqual({w.filename for w in caught}, {__file__})

    def test_async_deprecation_warnings_point_at_the_caller(self) -> None:
        """Deprecated asynchronous reads warn at their callers, awaited directly or via asyncio.gather (not at the
        event loop running them)"""
        camera = self.camera
        expected = camera.get_encoded_image(0).data

        async def awaited() -> List[EncodedImageData]:  # ty: ignore[deprecated]
            handle = camera.get_frame_handle(0)  # ty: ignore[deprecated]
            return [
                await camera.get_frame_data_async(0),  # ty: ignore[deprecated]
                await handle.get_data_async(),  # ty: ignore[deprecated]
            ]

        async def gathered() -> List[EncodedImageData]:  # ty: ignore[deprecated]
            handle = camera.get_frame_handle(0)  # ty: ignore[deprecated]
            return list(
                await asyncio.gather(
                    camera.get_frame_data_async(0),  # ty: ignore[deprecated]
                    handle.get_data_async(),  # ty: ignore[deprecated]
                )
            )

        for read in (awaited, gathered):
            with self.subTest(read=read.__name__):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    datas = asyncio.run(read())
                self.assertEqual([data.get_encoded_image_data() for data in datas], [expected, expected])
                # (get_frame_data_async, get_frame_handle, get_data_async)
                self.assertEqual(len(caught), 3, [str(w.message) for w in caught])
                self.assertEqual({w.filename for w in caught}, {__file__})

    def test_any_camera_ids_and_sensor(self) -> None:
        loader = self.loader
        self.assertEqual(loader.any_camera_ids, loader.camera_ids)
        for camera_id in loader.any_camera_ids:
            with self.subTest(camera_id=camera_id):
                camera = loader.get_any_camera_sensor(camera_id)
                self.assertIsInstance(camera, AnyCameraSensorProtocol)
                self.assertIsInstance(camera, CameraSensorProtocol)
                self.assertEqual(camera.sensor_id, camera_id)
        with self.assertRaises(KeyError):
            loader.get_any_camera_sensor("unknown_camera")


class TestCameraProtocolChecks(unittest.TestCase):
    """Protocol checks of cameras (isinstance) don't evaluate their properties: e.g., the image encoding of cameras with
    images of unsupported formats or without frames raises, and the one of components written by ncore <= 20.0 reads
    from storage"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        writer = SequenceComponentGroupsWriter(
            output_dir_path=UPath(self._tmp.name),
            store_base_name="seq",
            sequence_id="seq",
            sequence_timestamp_interval_us=HalfClosedInterval(0, 10_001),
            generic_meta_data={},
            store_type="directory",
        )
        with io.BytesIO() as buffer:
            PILImage.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(buffer, format="png")
            png = buffer.getvalue()
        timestamps_us = np.array([0, 1], dtype=np.uint64)

        # (images of an unsupported format, stored as ncore <= 20.1 did, which didn't check image formats)
        ppm = writer.register_component_writer(CameraSensorComponent.Writer, "ppm", "cameras")
        ppm._store_base_frame(timestamps_us, {}, {}).create_bytes_array("image", png, attributes={"format": "ppm"})
        ppm._image_format = "ppm"
        writer.register_component_writer(CameraSensorComponent.Writer, "frameless", "cameras")
        # (without the component-level image format, as ncore <= 20.0)
        legacy = writer.register_component_writer(CameraSensorComponent.Writer, "legacy", "cameras")
        legacy.store_frame(
            image=EncodedImage(png, "png"), frame_timestamps_us=timestamps_us, generic_data={}, generic_meta_data={}
        )
        legacy._image_format = None

        self.readers = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(
            CameraSensorComponent.Reader
        )
        self.assertEqual(sorted(self.readers), ["frameless", "legacy", "ppm"])
        self.assertNotIn("image_format", self.readers["legacy"]._group.group("frames").attrs)
        dataset = SequenceLoaderV4(SequenceComponentGroupsReader([_TEST_DATA_PATH]))
        self.pose_graph = dataset.pose_graph
        self.model_parameters = dataset.get_camera_sensor(dataset.camera_ids[0]).model_parameters

    @parameterized.expand([("ppm",), ("frameless",), ("legacy",)])
    def test_protocol_checks_dont_evaluate_properties(self, name: str) -> None:
        camera = SequenceLoaderV4.CameraSensor(
            self.readers[name], pose_graph=self.pose_graph, model_parameters=self.model_parameters
        )
        with mock.patch.object(
            CameraSensorComponent.Reader,
            "_first_frame_image_format",
            side_effect=AssertionError("read the first frame's image format"),
        ):
            for protocol in (
                AnyCameraSensorProtocol,
                CameraSensorProtocol,
                AsyncAnyCameraSensorProtocol,
                AsyncCameraSensorProtocol,
            ):
                self.assertIsInstance(camera, protocol)
        # (evaluated, the image encoding raises / reads from storage)
        if name == "legacy":
            self.assertEqual(camera.image_encoding, ImageEncoding(ImageEncoding.Codec.PNG))
        else:
            with self.assertRaises(ValueError):
                camera.image_encoding
