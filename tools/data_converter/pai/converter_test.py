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

"""The camera conversion of the PAI converter, on a video of the video test fixtures"""

import logging
import os
import tempfile

from pathlib import Path
from typing import List, Literal, Optional, Tuple, cast
from unittest import mock

import imageio
import imageio.v2
import numpy as np
import pandas as pd
import pytest

from python.runfiles import Runfiles
from upath import UPath

from ncore.data import CameraKind, OpenCVPinholeCameraModelParameters, ShutterType
from ncore.data.camera_codecs import EncodedVideo, VideoEncoding
from ncore.data.v4 import (
    CameraSensorComponent,
    ComponentGroupAssignments,
    IntrinsicsComponent,
    MasksComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.geometry import HalfClosedInterval
from tools.data_converter.pai import converter
from tools.data_converter.pai.converter import PaiLocalConverterConfig, PaiStreamConverterConfig, _PaiConversionMixin
from tools.data_converter.pai.data_provider import ClipDataProvider


NO_GPU = os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE")

CAMERA_ID = "camera_front_wide_120fov"
SHUTTER_DELAY_US = 100
#: End-of-frame timestamps of the fixture's 24 frames (display order); frames 0..18 are within the sequence
END_TIMESTAMPS_US = np.arange(24, dtype=np.int64) * 1_000 + 11_000
SEQUENCE_US = HalfClosedInterval(10_000, 30_000)
IN_RANGE = END_TIMESTAMPS_US[:19]
#: Blur boxes of frames 2 and 5 (by display order)
BLUR_BOXES = pd.DataFrame({"frame_index": [2, 5], "x1": [1, 5], "y1": [2, 6], "x2": [3, 7], "y2": [4, 8]})


class FakeProvider:
    """A clip of one camera: its frame timestamps, blur boxes and video"""

    def __init__(self, end_timestamps_us: np.ndarray = END_TIMESTAMPS_US) -> None:
        self.end_timestamps_us = end_timestamps_us

    def load_parquet(self, key: str) -> pd.DataFrame:
        if key == f"{CAMERA_ID}_blurred_boxes":
            return BLUR_BOXES
        assert key == f"{CAMERA_ID}_timestamps"
        return pd.DataFrame({"timestamp": self.end_timestamps_us})

    def has_file(self, key: str) -> bool:
        return key == f"{CAMERA_ID}_blurred_boxes"

    def get_video_path(self, camera_id: str) -> Path:
        runfiles = Runfiles.Create()
        assert runfiles is not None
        return Path(runfiles.Rlocation("test-data-video/hevc_open_gop.mp4") or "")


def _convert(
    directory: str,
    camera_format: Literal["image", "video"],
    camera_video_range: Literal["stated", "full"] = "stated",
    end_timestamps_us: np.ndarray = END_TIMESTAMPS_US,
) -> Tuple[List[type], SequenceComponentGroupsReader]:
    """Converts the camera of the fake clip; returns the writer types registered for it, and the reader of the clip"""
    conversion = _PaiConversionMixin()
    conversion.logger = logging.getLogger(__name__)
    conversion.provider = cast(ClipDataProvider, FakeProvider(end_timestamps_us))
    conversion.camera_format, conversion.camera_video_range = camera_format, camera_video_range
    parameters = OpenCVPinholeCameraModelParameters(
        resolution=np.array([192, 144], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        principal_point=np.array([96.0, 72.0], dtype=np.float32),
        focal_length=np.array([100.0, 100.0], dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
    )
    conversion.camera_intrinsics = {
        CAMERA_ID: {
            "model_type": parameters.type(),
            "model_parameters": {**parameters.to_dict(), "shutter_delay_us": SHUTTER_DELAY_US},
        }
    }
    conversion.sensor_extrinsics = {CAMERA_ID: np.eye(4)}
    conversion.component_groups = ComponentGroupAssignments.create([CAMERA_ID], [], [], [], [], "default")
    conversion.sequence_timestamp_interval_us = SEQUENCE_US
    writer = conversion.store_writer = SequenceComponentGroupsWriter(
        UPath(directory), "clip", "clip", SEQUENCE_US, {}, store_type="directory"
    )
    conversion.poses_writer = writer.register_component_writer(PosesComponent.Writer, "default")
    conversion.poses_writer.store_dynamic_pose(
        "rig", "world", np.stack([np.eye(4)] * 2), np.array([10_000, 29_999], dtype=np.uint64)
    )
    conversion.intrinsics_writer = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    conversion.masks_writer = writer.register_component_writer(MasksComponent.Writer, "default")
    register = SequenceComponentGroupsWriter.register_component_writer
    with mock.patch.object(
        SequenceComponentGroupsWriter, "register_component_writer", autospec=True, side_effect=register
    ) as registered:
        conversion.decode_cameras([CAMERA_ID])
    return [call.args[1] for call in registered.call_args_list], SequenceComponentGroupsReader(writer.finalize())


@pytest.mark.parametrize("camera_video_range", ["stated", "full"])
def test_video_cameras(camera_video_range: Literal["stated", "full"]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        registered, reader = _convert(directory, "video", camera_video_range)
        assert registered == [CameraSensorComponent.VideoWriter]
        camera = reader.open_component_readers(CameraSensorComponent.Reader)[CAMERA_ID]
        assert camera.kind is CameraKind.VIDEO
        np.testing.assert_array_equal(camera.frames_timestamps_us, np.stack([IN_RANGE - SHUTTER_DELAY_US, IN_RANGE], 1))
        assert camera.video_storage is not None
        assert camera.video_storage.encoding.color == VideoEncoding.Color(
            VideoEncoding.Color.Matrix.BT709,
            VideoEncoding.Color.Range.LIMITED if camera_video_range == "stated" else VideoEncoding.Color.Range.FULL,
        )
        # Blur boxes by display order: the packet of frame 5 is the 8th in decode order
        blur_boxes = [camera.get_frame_generic_meta_data(int(t))["blur_boxes"] for t in IN_RANGE[:6]]
        empty = {"x1": [], "y1": [], "x2": [], "y2": []}
        box2, box5 = {"x1": [1], "y1": [2], "x2": [3], "y2": [4]}, {"x1": [5], "y1": [6], "x2": [7], "y2": [8]}
        assert blur_boxes == [empty, empty, box2, empty, empty, box5]


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
def test_image_cameras() -> None:
    with tempfile.TemporaryDirectory() as directory:
        registered, reader = _convert(directory, "image")
        assert registered == [CameraSensorComponent.ImageWriter]
        camera = reader.open_component_readers(CameraSensorComponent.Reader)[CAMERA_ID]
        assert camera.kind is CameraKind.IMAGE
        np.testing.assert_array_equal(camera.frames_timestamps_us[:, 1], IN_RANGE)


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC: the image format decodes the video)")
def test_formats_store_the_same_frames() -> None:
    """Frames outside of the sequence time range are skipped by the image format and decode-only in the video format:
    both store the same frames, also of a clip extending beyond the sequence on both ends (frames 0..2 start before it,
    frames 22.. end at or after its end)"""
    end_timestamps_us = np.arange(24, dtype=np.int64) * 1_000 + 8_000
    timestamps = []
    for camera_format in ("image", "video"):
        with tempfile.TemporaryDirectory() as directory:
            _, reader = _convert(directory, camera_format, end_timestamps_us=end_timestamps_us)
            camera = reader.open_component_readers(CameraSensorComponent.Reader)[CAMERA_ID]
            assert camera.kind.value == camera_format
            timestamps.append(camera.frames_timestamps_us)
    in_range = end_timestamps_us[3:22]
    np.testing.assert_array_equal(timestamps[0], np.stack([in_range - SHUTTER_DELAY_US, in_range], 1))
    np.testing.assert_array_equal(timestamps[1], timestamps[0])


def _config(cls: type, camera_format: Literal["image", "video"], **kwargs: object) -> object:
    return cls(
        output_dir="out",
        no_cameras=False,
        camera_ids=None,
        no_lidars=False,
        lidar_ids=None,
        no_radars=False,
        radar_ids=None,
        verbose=False,
        debug=False,
        debug_port=0,
        camera_format=camera_format,
        camera_video_range="full",
        **kwargs,
    )


def test_camera_video_range_of_both_formats() -> None:
    """--camera-video-range applies to both camera formats (image cameras convert with the range)"""
    for camera_format in ("image", "video"):
        assert _config(PaiLocalConverterConfig, camera_format, root_dir="in")
        assert _config(
            PaiStreamConverterConfig, camera_format, make_provider=lambda clip_id: cast(ClipDataProvider, None)
        )


def test_image_cameras_need_an_image_per_timestamp() -> None:
    images = (np.zeros((144, 192, 3), dtype=np.uint8) for _ in range(2))
    with tempfile.TemporaryDirectory() as directory:
        with mock.patch.object(converter, "_decode_rgb_images", return_value=images):
            with pytest.raises(ValueError, match="hevc_open_gop.mp4 has 2 frames, but 24 timestamps"):
                _convert(directory, "image")


def _testdata(name: str) -> Path:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    return Path(runfiles.Rlocation(f"test-data-video/{name}") or "")


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
def test_decoded_images_are_in_display_order() -> None:
    """The image format's decoded images come in display order (the fixture's frames are a moving pattern: each image
    is closest to its display neighbours)"""
    path = _testdata("hevc_open_gop.mp4")
    images = list(converter._decode_rgb_images(path, EncodedVideo.create(path).encoding))
    assert len(images) == 24 and images[0].shape == (144, 192, 3)
    distances = [[int(np.abs(a.astype(int) - b).sum()) for b in images] for a in images]
    for index in range(1, 23):
        others = sorted(range(24), key=lambda other: distances[index][other])[1:3]
        assert sorted(others) == [index - 1, index + 1], index


def _video_reads(video: EncodedVideo) -> List[np.ndarray]:
    """The RGB images of a video as NCore reads video cameras (NVDEC, YuvToRgb), in display order"""
    with tempfile.TemporaryDirectory() as directory:
        writer = SequenceComponentGroupsWriter(UPath(directory), "v", "v", HalfClosedInterval(0, 10**6), {})
        count = len(list(video.packets()))
        end_us = np.arange(count, dtype=np.int64) * 1_000 + 1_000
        writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera").store_video(
            video.with_frame_timestamps(np.stack([end_us - 1, end_us], axis=1))
        )
        reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(CameraSensorComponent.Reader)
        return [image.to_numpy() for image in reader["camera"].get_images([int(t) for t in end_us])]


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
@pytest.mark.parametrize("video", ["hevc_open_gop.mp4", "h264_bframes.mp4"])
@pytest.mark.parametrize(
    "matrix, sample_range",
    [
        (None, None),  # as stated (BT.709, limited range)
        (None, VideoEncoding.Color.Range.FULL),  # --camera-video-range full
        (VideoEncoding.Color.Matrix.UNSPECIFIED, VideoEncoding.Color.Range.UNSPECIFIED),  # streams stating none
        (VideoEncoding.Color.Matrix.BT601, None),
    ],
)
def test_decoded_images_equal_video_reads(
    video: str, matrix: Optional[VideoEncoding.Color.Matrix], sample_range: Optional[VideoEncoding.Color.Range]
) -> None:
    """The image format's images are bit-equal to NCore's reads of the video as a video camera (in display order, also
    of streams with B-frames): converted with the same colour description, also ranges / matrices other than the
    stream's and unstated ones (NVDEC's own RGB output converts unstated matrices as BT.601 and ignores full range)"""
    path = _testdata(video)
    encoded = EncodedVideo.create(path).with_color(matrix=matrix, sample_range=sample_range)
    ranks = [packet.display_rank for packet in encoded.packets()]
    assert list(ranks) != sorted(ranks)  # B-frames
    images = list(converter._decode_rgb_images(path, encoded.encoding))
    expected = _video_reads(encoded)
    assert len(images) == len(expected) == 24
    for index, (image, reference) in enumerate(zip(images, expected)):
        np.testing.assert_array_equal(image, reference, err_msg=f"frame {index}")


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC: the image format decodes the video)")
@pytest.mark.parametrize("camera_video_range", ["stated", "full"])
def test_formats_store_the_same_colours(camera_video_range: Literal["stated", "full"]) -> None:
    """Image cameras store the colours video cameras read, also with --camera-video-range full: their JPEG images are
    the JPEG images of the video camera's reads (as the converter encodes them)"""
    images = []
    for camera_format in ("image", "video"):
        with tempfile.TemporaryDirectory() as directory:
            _, reader = _convert(directory, camera_format, camera_video_range)
            camera = reader.open_component_readers(CameraSensorComponent.Reader)[CAMERA_ID]
            images.append([image.to_numpy() for image in camera.get_images([int(t) for t in IN_RANGE])])
    for stored, read in zip(*images):
        jpeg = imageio.imwrite("<bytes>", read, format="jpeg", quality=93)  # ty: ignore[no-matching-overload]
        np.testing.assert_array_equal(stored, imageio.v2.imread(jpeg))
