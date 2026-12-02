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
import tempfile
import unittest

from typing import Any, Dict, List

import numpy as np
import PIL.Image as PILImage

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import unpack_optional
from ncore.impl.data import decoders
from ncore.impl.data.decoders import CPU_DEVICE, DecodeDevice
from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    CameraVideoSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.video import ChromaFormat, ColorInfo, EncodedVideoClip, PacketTag, VideoCodec, VideoEncoding


ENCODING = VideoEncoding(
    codec=VideoCodec.H264,
    codec_config=b"\x00\x00\x00\x01config",
    width=8,
    height=4,
    chroma_format=ChromaFormat.YUV420,
    bit_depth=8,
    color=ColorInfo(matrix=1),
)

# decode order of 2 GOPs of a stream with B-frames (display ranks)
DISPLAY_RANKS = [0, 2, 1, 3, 5, 4]
KEYFRAMES = [True, False, False, True, False, False]


class FakeVideoDecoder:
    """Decodes every wanted frame to an image filled with its tag (its frame index)"""

    def __init__(self, device: DecodeDevice = CPU_DEVICE) -> None:
        self._device = device
        self.clips: List[EncodedVideoClip] = []

    @property
    def device(self) -> DecodeDevice:
        return self._device

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode(self, clip: EncodedVideoClip) -> Dict[PacketTag, Any]:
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

    video_camera = writer.register_component_writer(CameraVideoSensorComponent.Writer, "video_camera")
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
        decoders.set_default_video_decoder(self.decoder)
        self.addCleanup(decoders.set_default_video_decoder, None)

    def test_video_cameras_share_the_camera_ids(self) -> None:
        self.assertEqual(sorted(self.loader.camera_ids), ["image_camera", "video_camera"])
        self.assertEqual(self.loader.get_camera_sensor("image_camera").frame_encoding, "image")
        self.assertEqual(self.loader.get_camera_sensor("video_camera").frame_encoding, "video")

    def test_sensor_data(self) -> None:
        camera = self.loader.get_camera_sensor("video_camera")
        self.assertEqual(camera.frames_count, 6)
        np.testing.assert_array_equal(camera.frames_timestamps_us[:, 1], [r * 1_000 + 1 for r in range(6)])
        self.assertEqual(camera.get_frame_generic_meta_data(4), {"rank": 4})
        self.assertEqual(camera.model_parameters.resolution.tolist(), [8, 4])
        np.testing.assert_array_equal(unpack_optional(camera.get_T_sensor_rig()), np.eye(4, dtype=np.float32))

    def test_decoded_frames(self) -> None:
        camera = self.loader.get_camera_sensor("video_camera")
        np.testing.assert_array_equal(camera.get_frame_image_array(4), np.full((4, 8, 3), 40, dtype=np.uint8))
        image = camera.get_frame_image(2)
        self.assertIsInstance(image, PILImage.Image)
        self.assertEqual(np.asarray(image)[0, 0, 0], 20)
        arrays = camera.get_frame_image_arrays([5, 0, 3])
        self.assertEqual([int(a[0, 0, 0]) for a in arrays], [50, 0, 30])
        self.assertEqual([int(np.asarray(i)[0, 0, 0]) for i in camera.get_frame_images([1, 2])], [10, 20])

    def test_async_decoded_frames(self) -> None:
        camera = self.loader.get_camera_sensor("video_camera")

        async def run() -> Any:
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
        camera = self.loader.get_camera_sensor("video_camera")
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
        camera = loader.get_camera_sensor("video_camera")
        for index in (0, 1, 1):
            camera.get_frame_image_array(index)
        self.assertEqual([sorted(c.wanted) for c in self.decoder.clips], [[0], [1], [1]])

    def test_explicit_decoder(self) -> None:
        camera = self.loader.get_camera_sensor("video_camera")
        explicit = FakeVideoDecoder()
        camera.get_frame_image_array(1, decoder=explicit)
        self.assertEqual((len(explicit.clips), len(self.decoder.clips)), (1, 0))
        with self.assertRaisesRegex(TypeError, "CPU"):
            camera.get_frame_image_array(1, decoder=FakeVideoDecoder(DecodeDevice("cuda", 0)))

    def test_encoded_access(self) -> None:
        camera = self.loader.get_camera_sensor("video_camera")
        with self.assertRaisesRegex(NotImplementedError, "get_frame_clips"):
            camera.get_frame_data(0)
        with self.assertRaisesRegex(NotImplementedError, "get_frame_clips"):
            camera.get_frame_handle(0)
        (clip,) = camera.get_frame_clips([4])
        self.assertEqual(clip.encoding, ENCODING)
        self.assertEqual(clip.wanted, frozenset({4}))
        self.assertEqual([int(t) for t, _ in clip.packets], [3, 5, 4])
        (async_clip,) = asyncio.run(camera.get_frame_clips_async([4]))
        self.assertEqual(async_clip, clip)

        image_camera = self.loader.get_camera_sensor("image_camera")
        with self.assertRaisesRegex(NotImplementedError, "image"):
            image_camera.get_frame_clips([0])

    def test_duplicate_camera_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_sequence(directory, image_camera_id="video_camera")
            with self.assertRaisesRegex(ValueError, "video_camera"):
                _loader(paths)


if __name__ == "__main__":
    unittest.main()
