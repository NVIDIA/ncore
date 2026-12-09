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

from typing import List, Optional, Sequence, Tuple, cast

import numpy as np
import PIL.Image as PILImage

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import unpack_optional
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders, set_default_decoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding, PILImageDecoder
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.compat import (
    AnyCameraSensorProtocol,
    AsyncAnyCameraSensorProtocol,
    AsyncVideoCameraSensorProtocol,
    CameraSensorProtocol,
    VideoCameraSensorProtocol,
)
from ncore.impl.data.types import Device, DLPackArray, IdealPinholeCameraModelParameters, ShutterType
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
    """Decodes every wanted frame to an image filled with 10 * its frame index (+ offset), recording the clips it
    decoded (supported: whether it supports the encoding)"""

    def __init__(self, device: Device = Device.CPU, *, supported: bool = True, offset: int = 0) -> None:
        self._device = device
        self._supported = supported
        self._offset = offset
        self.clips: List[EncodedVideoClip] = []

    def __repr__(self) -> str:
        return f"FakeVideoDecoder(supported={self._supported})"

    @property
    def device(self) -> Device:
        return self._device

    def supports(self, encoding: VideoEncoding) -> bool:
        return self._supported

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        return [np.full((4, 8, 3), 10 * int(t) + self._offset, dtype=np.uint8) for t in clip.wanted_frame_indices]


class _DevicelessVideoDecoder(FakeVideoDecoder):
    """A video decoder whose device raises (resolving the decoder of a read must not evaluate its properties)"""

    @property
    def device(self) -> Device:
        raise RuntimeError("evaluated the decoder's device")


class _RecordingImageDecoder(PILImageDecoder):
    """The PIL image decoder, recording the images it decoded"""

    def __init__(self) -> None:
        super().__init__()
        self.images: List[EncodedImage] = []

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        self.images.extend(images)
        return super().decode_images(images)

    def supports(self, encoding: ImageEncoding) -> bool:
        return True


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
        image_camera.store_frame(
            image=EncodedImage(buffer.getvalue(), "png"),
            frame_timestamps_us=np.array([0, 1], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )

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


def _value(image: DecodedImage) -> int:
    """The value of the first sample of a decoded image in CPU memory"""
    return int(image.to_numpy()[0, 0, 0])


class TestVideoCamerasThroughSequenceLoaderV4(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.loader = _loader(_write_sequence(self._tmp.name))
        self.decoder = FakeVideoDecoder()
        set_default_decoders({"video": [self.decoder]})
        self.addCleanup(set_default_decoders, None)

    def test_image_and_video_cameras_are_separate(self) -> None:
        """Video cameras are not image cameras (existing users of camera_ids never see them), they only share the API
        of cameras of any kind"""
        self.assertEqual(self.loader.camera_ids, ["image_camera"])
        self.assertEqual(self.loader.video_camera_ids, ["video_camera"])
        with self.assertRaisesRegex(KeyError, "image_camera"):
            self.loader.get_video_camera_sensor("image_camera")

        image_camera = self.loader.get_camera_sensor("image_camera")
        video_camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertIsInstance(image_camera, CameraSensorProtocol)
        self.assertNotIsInstance(image_camera, VideoCameraSensorProtocol)
        self.assertIsInstance(video_camera, AsyncVideoCameraSensorProtocol)
        self.assertNotIsInstance(video_camera, CameraSensorProtocol)

    def test_any_camera_ids_and_kind_errors(self) -> None:
        """any_camera_ids lists the image cameras followed by the video cameras (unique), get_any_camera_sensor returns
        the sensor of the camera's kind, and the getter of the other kind names the getters to use"""
        self.assertEqual(self.loader.any_camera_ids, ["image_camera", "video_camera"])
        self.assertEqual(len(set(self.loader.any_camera_ids)), len(self.loader.any_camera_ids))

        image_camera = self.loader.get_any_camera_sensor("image_camera")
        video_camera = self.loader.get_any_camera_sensor("video_camera")
        for camera in (image_camera, video_camera):
            self.assertIsInstance(camera, AnyCameraSensorProtocol)
            self.assertIsInstance(camera, AsyncAnyCameraSensorProtocol)
        self.assertIsInstance(image_camera, CameraSensorProtocol)
        self.assertNotIsInstance(image_camera, VideoCameraSensorProtocol)
        self.assertIsInstance(video_camera, VideoCameraSensorProtocol)
        self.assertNotIsInstance(video_camera, CameraSensorProtocol)
        self.assertEqual(_value(image_camera.get_decoded_image(0)), 77)
        self.assertEqual([_value(i) for i in video_camera.get_decoded_images([1, 2])], [10, 20])

        with self.assertRaises(KeyError) as context:
            self.loader.get_camera_sensor("video_camera")
        message = str(context.exception)
        self.assertIn("get_video_camera_sensor", message)
        self.assertIn("get_any_camera_sensor", message)
        # (and get_video_camera_sensor of an image camera)
        with self.assertRaises(KeyError) as context:
            self.loader.get_video_camera_sensor("image_camera")
        message = str(context.exception)
        self.assertIn("'image_camera' is an image camera", message)
        self.assertIn("get_camera_sensor()", message)
        self.assertIn("get_any_camera_sensor()", message)
        with self.assertRaisesRegex(
            KeyError, r"Camera sensor \(image or video\) 'unknown_camera' .*\['image_camera', 'video_camera'\]"
        ):
            self.loader.get_any_camera_sensor("unknown_camera")

    def _video_reads(self, camera: AnyCameraSensorProtocol, decoders: Optional[CameraDecoders]) -> List[int]:
        """Reads the images of frames of a video camera through all decoded reads, returning their values"""
        assert isinstance(camera, AsyncAnyCameraSensorProtocol)
        images = [
            camera.get_decoded_image(1, decoders=decoders),
            *camera.get_decoded_images([4, 5], decoders=decoders),
            asyncio.run(camera.get_decoded_image_async(2, decoders=decoders)),
            *asyncio.run(camera.get_decoded_images_async([3, 0], decoders=decoders)),
        ]
        for image in images:
            self.assertIsInstance(image, DecodedImage)
        return [_value(image) for image in images]

    def test_one_dict_configures_the_decoders_of_mixed_cameras(self) -> None:
        """One dict of decoders serves the cameras of all kinds (e.g., of a loop over any_camera_ids): each camera
        decodes with the decoders of its kind"""
        image_decoder, video_decoder = _RecordingImageDecoder(), FakeVideoDecoder(offset=1)
        decoders: CameraDecoders = {"image": [image_decoder], "video": [video_decoder]}
        values = {
            camera_id: _value(self.loader.get_any_camera_sensor(camera_id).get_decoded_image(0, decoders=decoders))
            for camera_id in self.loader.any_camera_ids
        }
        self.assertEqual(values, {"image_camera": 77, "video_camera": 1})
        self.assertEqual(len(image_decoder.images), 1)
        self.assertEqual([list(c.wanted_frame_indices) for c in video_decoder.clips], [[0]])
        self.assertEqual(self.decoder.clips, [])

        video_camera = self.loader.get_any_camera_sensor("video_camera")
        self.assertEqual(self._video_reads(video_camera, decoders), [11, 41, 51, 21, 31, 1])
        self.assertEqual(len(image_decoder.images), 1)
        self.assertEqual(self.decoder.clips, [])

    def test_video_cameras_ignore_image_decoders(self) -> None:
        """Video cameras decode with the video decoders: image decoders of the decoders of a read are ignored (the
        default video decoders decode)"""
        image_decoder = _RecordingImageDecoder()
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual(self._video_reads(camera, {"image": [image_decoder]}), [10, 40, 50, 20, 30, 0])
        self.assertEqual(image_decoder.images, [])
        self.assertEqual(len(self.decoder.clips), 4)

    def test_video_decoders_are_a_fallback_chain(self) -> None:
        """The first video decoder supporting the camera's encoding decodes (decoders not supporting it are skipped,
        later decoders are not used)"""
        unsupported, first, second = FakeVideoDecoder(supported=False), FakeVideoDecoder(offset=1), FakeVideoDecoder()
        camera = self.loader.get_video_camera_sensor("video_camera")
        decoders: CameraDecoders = {"video": [unsupported, first, second]}
        self.assertEqual(self._video_reads(camera, decoders), [11, 41, 51, 21, 31, 1])
        self.assertEqual((unsupported.clips, second.clips, self.decoder.clips), ([], [], []))
        self.assertEqual(len(first.clips), 4)

    def test_video_decoders_without_a_supporting_decoder_raise(self) -> None:
        """A read never falls back to other decoders than its decoders: no supporting decoder (or none) raises
        LookupError naming the encoding and the decoders tried"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        for video_decoders in ([FakeVideoDecoder(supported=False)], []):
            with self.subTest(decoders=video_decoders):
                decoders: CameraDecoders = {"video": video_decoders}
                with self.assertRaisesRegex(LookupError, "h264.*" + ("FakeVideoDecoder" if video_decoders else "")):
                    camera.get_decoded_image(0, decoders=decoders)
                with self.assertRaisesRegex(LookupError, "h264"):
                    camera.get_decoded_images([0], decoders=decoders)
                with self.assertRaisesRegex(LookupError, "h264"):
                    asyncio.run(camera.get_decoded_image_async(0, decoders=decoders))
                with self.assertRaisesRegex(LookupError, "h264"):
                    asyncio.run(camera.get_decoded_images_async([0], decoders=decoders))
        self.assertEqual(self.decoder.clips, [])

    def test_unknown_decoder_kinds_raise(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        with self.assertRaisesRegex(ValueError, "Unknown camera kind 'videos'"):
            camera.get_decoded_image(0, decoders=cast(CameraDecoders, {"videos": [self.decoder]}))
        with self.assertRaisesRegex(TypeError, "list of decoders"):
            camera.get_decoded_image(0, decoders=cast(CameraDecoders, {"video": self.decoder}))

    def test_decoder_resolution_doesnt_evaluate_properties(self) -> None:
        """Resolving the decoder of a read doesn't evaluate the decoders' device"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        video_decoder = _DevicelessVideoDecoder()
        self.assertEqual(self._video_reads(camera, {"video": [video_decoder]}), [10, 40, 50, 20, 30, 0])
        self.assertEqual(len(video_decoder.clips), 4)

    def test_sensor_data(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual(camera.frames_count, 6)
        np.testing.assert_array_equal(camera.frames_timestamps_us[:, 1], [r * 1_000 + 1 for r in range(6)])
        self.assertEqual(camera.get_frame_generic_meta_data(4), {"rank": 4})
        self.assertEqual(camera.model_parameters.resolution.tolist(), [8, 4])
        np.testing.assert_array_equal(unpack_optional(camera.get_T_sensor_rig()), np.eye(4, dtype=np.float32))

    def test_decoded_images(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        np.testing.assert_array_equal(camera.get_decoded_image(4).to_numpy(), np.full((4, 8, 3), 40, dtype=np.uint8))
        image = camera.get_decoded_image(2).to_pil_image()
        self.assertEqual(np.asarray(image)[0, 0, 0], 20)
        self.assertEqual([_value(i) for i in camera.get_decoded_images([5, 0, 3])], [50, 0, 30])

    def test_component_reader_reads_frames_by_timestamp(self) -> None:
        """Video camera component readers read decoded images by end-of-frame timestamp, as image camera readers,
        decoding GOP-wise and caching (shared with the sensors of the loader)"""
        reader = SequenceComponentGroupsReader(_write_sequence(self._tmp.name + "/raw")).open_component_readers(
            VideoCameraSensorComponent.Reader
        )["video_camera"]
        end_timestamps = [int(t) for t in reader.frames_timestamps_us[:, 1]]
        self.assertEqual([reader.get_frame_index(t) for t in end_timestamps], list(range(reader.frames_count)))
        with self.assertRaises(KeyError):
            reader.get_frame_index(end_timestamps[2] + 1)
        np.testing.assert_array_equal(
            reader.get_decoded_image(end_timestamps[4]).to_numpy(), np.full((4, 8, 3), 40, dtype=np.uint8)
        )
        images = reader.get_decoded_images([end_timestamps[5], end_timestamps[0], end_timestamps[3]])
        self.assertEqual([_value(image) for image in images], [50, 0, 30])
        self.assertEqual([_value(image) for image in reader._decode_images([2, 1], None)], [20, 10])
        # (the image of frame 4 was cached by the first read: GOP-wise decoding, not again per frame)
        self.assertNotIn(4, {f for clip in self.decoder.clips[1:] for f in clip.wanted_frame_indices})

        async def run() -> Tuple[DecodedImage, List[DecodedImage]]:
            return (
                await reader.get_decoded_image_async(end_timestamps[1]),
                await reader.get_decoded_images_async([end_timestamps[4], end_timestamps[2]]),
            )

        image, images = asyncio.run(run())
        self.assertEqual(_value(image), 10)
        self.assertEqual([_value(i) for i in images], [40, 20])

    def test_sensors_share_the_frame_cache_of_their_reader(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        camera.get_decoded_image(1)
        reader = self.loader._video_cameras_readers["video_camera"]
        reader.get_decoded_image(int(reader.frames_timestamps_us[1, 1]))
        self.assertEqual(len(self.decoder.clips), 1)

    def test_async_decoded_images(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")

        async def run() -> Tuple[DecodedImage, List[DecodedImage]]:
            return (
                await camera.get_decoded_image_async(3),
                await camera.get_decoded_images_async([1, 4]),
            )

        image, images = asyncio.run(run())
        self.assertEqual(_value(image), 30)
        self.assertEqual([_value(i) for i in images], [10, 40])

    def test_sequential_reads_decode_each_gop_once(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        for index in range(6):
            camera.get_decoded_image(index)
        self.assertEqual([list(c.wanted_frame_indices) for c in self.decoder.clips], [[0], [1, 2], [3, 4, 5]])

    def test_video_cache_can_be_disabled(self) -> None:
        loader = SequenceLoaderV4(
            SequenceComponentGroupsReader(self.loader._reader.component_store_paths),
            masks_component_group_name=None,
            cuboids_component_group_name=None,
            video_cache_gops=0,
        )
        camera = loader.get_video_camera_sensor("video_camera")
        for index in (0, 1, 1):
            camera.get_decoded_image(index)
        self.assertEqual([list(c.wanted_frame_indices) for c in self.decoder.clips], [[0], [1], [1]])

    def test_explicit_decoders(self) -> None:
        """Decoders of a read of any device are used (no CPU requirement)"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        explicit = FakeVideoDecoder()
        camera.get_decoded_image(1, decoders={"video": [explicit]})
        self.assertEqual((len(explicit.clips), len(self.decoder.clips)), (1, 0))
        gpu = FakeVideoDecoder(Device("cuda", 0))
        self.assertEqual(_value(camera.get_decoded_image(2, decoders={"video": [gpu]})), 20)
        self.assertEqual(len(gpu.clips), 1)

    def test_decoded_images_reader_method_is_private(self) -> None:
        """Component readers read decoded images by timestamp only (the frame-index reads are private)"""
        self.assertFalse(hasattr(VideoCameraSensorComponent.Reader, "decode_frame_arrays"))
        public = {name for name in dir(VideoCameraSensorComponent.Reader) if not name.startswith("_")}
        self.assertEqual(
            {name for name in public if "decoded" in name},
            {"get_decoded_image", "get_decoded_images", "get_decoded_image_async", "get_decoded_images_async"},
        )
        self.assertTrue(callable(VideoCameraSensorComponent.Reader._decode_images))

    def test_encoded_access(self) -> None:
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual(camera.video_encoding, ENCODING)
        (clip,) = camera.get_encoded_video_clips([4])
        self.assertEqual(clip.encoding, ENCODING)
        self.assertEqual(clip.wanted_frame_indices, (4,))
        self.assertEqual([frame_index for frame_index, _, _ in clip.packets], [3, 5, 4])
        (async_clip,) = asyncio.run(camera.get_encoded_video_clips_async([4]))
        self.assertEqual(async_clip, clip)
        # (frames sharing a clip: global camera frame indices, ascending, also for sparse subsets)
        (clip,) = camera.get_encoded_video_clips([5, 3])
        self.assertEqual(clip.wanted_frame_indices, (3, 5))
        # (frames requested repeatedly: wanted once, the same clip)
        self.assertEqual(camera.get_encoded_video_clips([5, 3, 5]), [clip])

    def test_repeated_frames(self) -> None:
        """Decoded reads of frames requested repeatedly return one image per requested frame, in the requested order
        (each decoded once)"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        self.assertEqual([_value(i) for i in camera.get_decoded_images([4, 4])], [40, 40])
        self.assertEqual([_value(i) for i in camera.get_decoded_images([5, 3, 5])], [50, 30, 50])
        self.assertEqual([list(c.wanted_frame_indices) for c in self.decoder.clips], [[4], [3, 5]])

    def test_camera_ids_are_unique_across_camera_kinds(self) -> None:
        """Intrinsics, masks and poses are keyed by camera id: a camera can't be both an image and a video camera"""
        with tempfile.TemporaryDirectory() as directory:
            paths = _write_sequence(directory, image_camera_id="video_camera")
            with self.assertRaisesRegex(ValueError, "video_camera"):
                _loader(paths)

    def test_decoded_images_are_reset_in_forked_processes(self) -> None:
        """Forked processes (e.g., data loader workers) don't use the decoded images / read state of the parent, also
        with sensors created before forking"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        camera.get_decoded_image(1)
        # (cached: the image of the frame is not decoded again, also by other sensors of the camera)
        self.loader.get_video_camera_sensor("video_camera").get_decoded_image(1)
        self.assertEqual(len(self.decoder.clips), 1)
        with unittest.mock.patch("os.getpid", return_value=os.getpid() + 1):
            camera.get_decoded_image(1)
        self.assertEqual(len(self.decoder.clips), 2)

    def test_decoded_images_are_writable_and_private(self) -> None:
        """Returned images are owned by the caller: writable, and modifying them in place (e.g., augmentations)
        doesn't modify the cached images"""
        camera = self.loader.get_video_camera_sensor("video_camera")
        expected = camera.get_decoded_image(1).to_numpy().copy()
        for image in (camera.get_decoded_image(1), camera.get_decoded_images([1])[0]):
            array = image.to_numpy()
            self.assertTrue(array.flags.writeable)
            array[...] = 0
        np.testing.assert_array_equal(camera.get_decoded_image(1).to_numpy(), expected)
        self.assertEqual(len(self.decoder.clips), 1)

    def test_tensor_images_are_private_copies(self) -> None:
        """Torch tensors (e.g., images of GPU decoders) are cloned on their device: callers may modify them in place"""
        import torch

        class TensorDecoder(FakeVideoDecoder):
            def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
                return [torch.from_numpy(np.asarray(image)) for image in super().decode_clip(clip)]

        decoder = TensorDecoder()
        decoders: CameraDecoders = {"video": [decoder]}
        camera = self.loader.get_video_camera_sensor("video_camera")
        first = camera.get_decoded_image(1, decoders=decoders)
        self.assertIsInstance(first, DecodedImage)
        torch.from_dlpack(first).zero_()
        self.assertEqual(int(torch.from_dlpack(camera.get_decoded_image(1, decoders=decoders))[0, 0, 0]), 10)
        self.assertEqual(len(decoder.clips), 1)


class TestTorchImports(unittest.TestCase):
    def test_data_apis_dont_import_torch(self) -> None:
        """Importing the data APIs (incl. decoders and video components) doesn't import torch (slow to import)"""
        code = (
            "import sys\n"
            "import ncore.impl.data.compat, ncore.impl.data.camera_codecs.video_frames\n"
            "import ncore.impl.data.camera_codecs.yuv\n"
            "import ncore.impl.data.v4.components, ncore.impl.data.v4.compat\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
