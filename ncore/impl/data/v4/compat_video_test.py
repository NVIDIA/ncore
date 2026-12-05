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

"""Video camera components through SequenceLoaderV4 (decoded with a fake video decoder, no GPU required)"""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

from typing import Dict, List, Tuple

import numpy as np
import PIL.Image as PILImage

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import unpack_optional
from ncore.impl.data.compat import CameraSensorFramesProtocol, CameraSensorProtocol, VideoCameraSensorProtocol
from ncore.impl.data.frame_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.frame_codecs.video_frames import video_decoders
from ncore.impl.data.types import CPU_DEVICE, Device, DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


ENCODING = VideoEncoding(
    codec=VideoEncoding.Codec.H264,
    codec_config=b"\x00\x00\x00\x01config",
    width=8,
    height=4,
    chroma_format=VideoEncoding.ChromaFormat.YUV420,
    bit_depth=8,
    color=VideoEncoding.Color(matrix=1),
)

# decode order of 2 GOPs of a stream with B-frames (display ranks)
DISPLAY_RANKS = [0, 2, 1, 3, 5, 4]
KEYFRAMES = [True, False, False, True, False, False]


class FakeVideoDecoder:
    """Decodes every wanted frame to an image filled with its tag (its frame index)"""

    def __init__(self, device: Device = CPU_DEVICE) -> None:
        self._device = device
        self.clips: List[EncodedVideoClip] = []

    @property
    def device(self) -> Device:
        return self._device

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode(self, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
        self.clips.append(clip)
        return {t: np.full((4, 8, 3), 10 * int(t), dtype=np.uint8) for t in clip.wanted}


def _write_sequence(directory: str, *, image_camera_id: str = "image_camera") -> List[UPath]:
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name="seq",
        sequence_id="seq",
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
        store_type="itar",
    )
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose(
        "rig", "world", np.stack([np.eye(4)] * 2).astype(np.float64), np.array([0, 999_999], dtype=np.uint64)
    )
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    for camera_id in sorted({image_camera_id, "video_camera"}):
        poses.store_static_pose(camera_id, "rig", np.eye(4, dtype=np.float32))
        intrinsics.store_camera_intrinsics(
            camera_id,
            IdealPinholeCameraModelParameters(
                resolution=np.array([8, 4], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([4.0, 2.0], dtype=np.float32),
                focal_length=np.array([4.0, 4.0], dtype=np.float32),
            ),
        )

    image_camera = writer.register_component_writer(CameraSensorComponent.Writer, image_camera_id)
    with io.BytesIO() as buffer:
        PILImage.fromarray(np.full((4, 8, 3), 77, dtype=np.uint8)).save(buffer, format="png")
        image_camera.store_frame(buffer.getvalue(), "png", np.array([0, 1], dtype=np.uint64), {}, {})

    video_camera = writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera")
    video_camera.set_stream(ENCODING)
    for rank, keyframe in zip(DISPLAY_RANKS, KEYFRAMES):
        video_camera.store_packet(
            f"packet{rank}".encode(),
            is_keyframe=keyframe,
            display_rank=rank,
            frame_timestamps_us=np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
            generic_meta_data={"rank": rank},
        )
    return writer.finalize()


def _loader(paths: List[UPath]) -> SequenceLoaderV4:
    return SequenceLoaderV4(
        SequenceComponentGroupsReader(paths), masks_component_group_name=None, cuboids_component_group_name=None
    )


class TestVideoCamerasThroughSequenceLoaderV4(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.loader = _loader(_write_sequence(self._tmp.name))
        self.decoder = FakeVideoDecoder()
        video_decoders.set_default(self.decoder)
        self.addCleanup(video_decoders.set_default, None)

    def test_image_and_video_cameras_are_separate(self) -> None:
        """Video cameras are not image-based cameras (existing users of camera_ids never see them), they only share
        the camera frames API"""
        self.assertEqual(self.loader.camera_ids, ["image_camera"])
        self.assertEqual(self.loader.video_camera_ids, ["video_camera"])
        with self.assertRaisesRegex(KeyError, "video_camera"):
            self.loader.get_camera_sensor("video_camera")
        with self.assertRaisesRegex(KeyError, "image_camera"):
            self.loader.get_video_camera_sensor("image_camera")

        image_camera = self.loader.get_camera_sensor("image_camera")
        video_camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertIsInstance(image_camera, CameraSensorProtocol)
        self.assertNotIsInstance(image_camera, VideoCameraSensorProtocol)
        self.assertIsInstance(video_camera, VideoCameraSensorProtocol)
        self.assertNotIsInstance(video_camera, CameraSensorProtocol)

    def test_camera_sensor_frames_of_both_types(self) -> None:
        """get_camera_sensor_frames gives the common frames API of cameras of both types"""
        frames = {
            camera_id: self.loader.get_camera_sensor_frames(camera_id)
            for camera_id in self.loader.camera_ids + self.loader.video_camera_ids
        }
        for camera in frames.values():
            self.assertIsInstance(camera, CameraSensorFramesProtocol)
        self.assertEqual(int(frames["image_camera"].get_frame_image_array(0)[0, 0, 0]), 77)
        self.assertEqual([int(a[0, 0, 0]) for a in frames["video_camera"].get_frame_image_arrays([1, 2])], [10, 20])

    def test_sensor_data(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual(camera.frames_count, 6)
        np.testing.assert_array_equal(camera.frames_timestamps_us[:, 1], [r * 1_000 + 1 for r in range(6)])
        self.assertEqual(camera.get_frame_generic_meta_data(4), {"rank": 4})
        self.assertEqual(camera.model_parameters.resolution.tolist(), [8, 4])
        np.testing.assert_array_equal(unpack_optional(camera.get_T_sensor_rig()), np.eye(4, dtype=np.float32))

    def test_decoded_frames(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        np.testing.assert_array_equal(camera.get_frame_image_array(4), np.full((4, 8, 3), 40, dtype=np.uint8))
        image = camera.get_frame_image(2)
        self.assertIsInstance(image, PILImage.Image)
        self.assertEqual(np.asarray(image)[0, 0, 0], 20)
        arrays = camera.get_frame_image_arrays([5, 0, 3])
        self.assertEqual([int(a[0, 0, 0]) for a in arrays], [50, 0, 30])
        self.assertEqual([int(np.asarray(i)[0, 0, 0]) for i in camera.get_frame_images([1, 2])], [10, 20])

    def test_component_reader_reads_frames_by_timestamp(self) -> None:
        """Video camera component readers read decoded frames by end-of-frame timestamp, as image-based camera readers,
        decoding GOP-wise and caching (shared with the sensors of the loader)"""
        reader = SequenceComponentGroupsReader(_write_sequence(self._tmp.name + "/raw")).open_component_readers(
            VideoCameraSensorComponent.Reader
        )["video_camera"]
        end_timestamps = [int(t) for t in reader.frames_timestamps_us[:, 1]]
        self.assertEqual([reader.get_frame_index(t) for t in end_timestamps], list(range(reader.frames_count)))
        with self.assertRaises(KeyError):
            reader.get_frame_index(end_timestamps[2] + 1)
        np.testing.assert_array_equal(
            reader.get_frame_image_array(end_timestamps[4]), np.full((4, 8, 3), 40, dtype=np.uint8)
        )
        self.assertEqual(np.asarray(reader.get_frame_image(end_timestamps[2]))[0, 0, 0], 20)
        arrays = reader.get_frame_image_arrays([end_timestamps[5], end_timestamps[0], end_timestamps[3]])
        self.assertEqual([int(a[0, 0, 0]) for a in arrays], [50, 0, 30])
        # (frame 4 was cached by the first read: GOP-wise decoding, not again per frame)
        self.assertNotIn(4, {f for clip in self.decoder.clips[1:] for f in clip.wanted})

    def test_sensors_share_the_frame_cache_of_their_reader(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        camera.get_frame_image_array(1)
        reader = self.loader._video_cameras_readers["video_camera"]
        reader.get_frame_image_array(int(reader.frames_timestamps_us[1, 1]))
        self.assertEqual(len(self.decoder.clips), 1)

    def test_async_decoded_frames(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")

        async def run() -> Tuple[np.ndarray, List[np.ndarray], PILImage.Image, List[PILImage.Image]]:
            return (
                await camera.get_frame_image_array_async(3),
                await camera.get_frame_image_arrays_async([1, 4]),
                await camera.get_frame_image_async(5),
                await camera.get_frame_images_async([0]),
            )

        array, arrays, image, images = asyncio.run(run())
        self.assertEqual(int(array[0, 0, 0]), 30)
        self.assertEqual([int(a[0, 0, 0]) for a in arrays], [10, 40])
        self.assertEqual(int(np.asarray(image)[0, 0, 0]), 50)
        self.assertEqual(int(np.asarray(images[0])[0, 0, 0]), 0)

    def test_sequential_reads_decode_each_gop_once(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        for index in range(6):
            camera.get_frame_image_array(index)
        self.assertEqual([sorted(c.wanted) for c in self.decoder.clips], [[0], [1, 2], [3, 4, 5]])

    def test_video_cache_can_be_disabled(self) -> None:
        loader = SequenceLoaderV4(
            SequenceComponentGroupsReader(self.loader._reader.component_store_paths),
            masks_component_group_name=None,
            cuboids_component_group_name=None,
            video_cache_gops=0,
        )
        camera = loader.get_video_camera_sensor("video_camera")
        for index in (0, 1, 1):
            camera.get_frame_image_array(index)
        self.assertEqual([sorted(c.wanted) for c in self.decoder.clips], [[0], [1], [1]])

    def test_explicit_decoder(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        explicit = FakeVideoDecoder()
        camera.get_frame_image_array(1, decoder=explicit)
        self.assertEqual((len(explicit.clips), len(self.decoder.clips)), (1, 0))
        with self.assertRaisesRegex(TypeError, "CPU"):
            camera.get_frame_image_array(1, decoder=FakeVideoDecoder(Device("cuda", 0)))

    def test_encoded_access(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual(camera.video_encoding, ENCODING)
        (clip,) = camera.get_frame_clips([4])
        self.assertEqual(clip.encoding, ENCODING)
        self.assertEqual(clip.wanted, frozenset({4}))
        self.assertEqual([frame_index for frame_index, _ in clip.packets], [3, 5, 4])
        (async_clip,) = asyncio.run(camera.get_frame_clips_async([4]))
        self.assertEqual(async_clip, clip)

    def test_camera_ids_are_unique_across_camera_types(self) -> None:
        """Intrinsics, masks and poses are keyed by camera id: a camera can't be both image-based and video"""
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_sequence(directory, image_camera_id="video_camera")
            with self.assertRaisesRegex(ValueError, "video_camera"):
                _loader(paths)

    def test_decoded_frames_are_reset_in_forked_processes(self) -> None:
        """Forked processes (e.g., data loader workers) don't use the decoded frames / read state of the parent, also
        with sensors created before forking"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        camera.get_frame_image_array(1)
        # (cached: the frame is not decoded again, also by other sensors of the camera)
        self.loader.get_video_camera_sensor("video_camera").get_frame_image_array(1)
        self.assertEqual(len(self.decoder.clips), 1)
        with unittest.mock.patch("os.getpid", return_value=os.getpid() + 1):
            camera.get_frame_image_array(1)
        self.assertEqual(len(self.decoder.clips), 2)

    def test_returned_frames_are_not_the_cached_frames(self) -> None:
        """Modifying returned frames in place (e.g., augmentations) doesn't modify the cached frames"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        expected = camera.get_frame_image_array(1).copy()
        camera.get_frame_image_array(1)[...] = 0
        camera.get_frame_image_arrays([1])[0][...] = 0
        np.testing.assert_array_equal(camera.get_frame_image_array(1), expected)
        self.assertEqual(len(self.decoder.clips), 1)


class TestTorchImports(unittest.TestCase):
    def test_data_apis_dont_import_torch(self) -> None:
        """Importing the data APIs (incl. decoders and video components) doesn't import torch (slow to import)"""
        code = (
            "import sys\n"
            "import ncore.impl.data.compat, ncore.impl.data.frame_codecs.video_frames\n"
            "import ncore.impl.data.frame_codecs.yuv\n"
            "import ncore.impl.data.v4.components, ncore.impl.data.v4.compat\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
