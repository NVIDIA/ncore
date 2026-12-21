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

"""Video cameras through SequenceLoaderV4 (with a fake video decoder, no GPU required)"""

import asyncio
import io

from pathlib import Path
from typing import List, Optional, Sequence, Type, cast
from unittest import mock

import numpy as np
import PIL.Image as PILImage
import pytest
import torch

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import compat
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import CameraDecoders, DecoderSupport, UndecodableError
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding
from ncore.impl.data.camera_codecs.pil import PILImageDecoder
from ncore.impl.data.camera_codecs.testing import (
    H264_8X4_CONFIG,
    H264_8X4_ENCODING,
    FakeVideoDecoder,
    write_image_and_video_camera_sequence,
)
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.types import DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    ImageCameraSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


ENCODING, CONFIG = H264_8X4_ENCODING, H264_8X4_CONFIG


class FakeDecoder(FakeVideoDecoder):
    """Decodes each wanted frame to an image filled with 10 * its frame index + offset"""

    def __init__(self, offset: int = 0) -> None:
        super().__init__(offset)


@pytest.fixture(scope="module")
def loader(tmp_path_factory: pytest.TempPathFactory) -> SequenceLoaderV4:
    # 2 GOPs with B-frames: display ranks in decode order
    groups = write_image_and_video_camera_sequence(
        str(tmp_path_factory.mktemp("seq")), video_display_ranks=(0, 2, 1, 3, 5, 4), keyframe_ranks=(0, 3)
    )
    reader = SequenceComponentGroupsReader(groups)
    return SequenceLoaderV4(reader, masks_component_group_name=None, cuboids_component_group_name=None)


def _values(images: list) -> List[int]:
    return [int(image.to_numpy()[0, 0, 0]) for image in images]


def _video_camera(
    loader: SequenceLoaderV4, camera_id: str = "video_camera", *, decoders: Optional[CameraDecoders] = None
) -> compat.AsyncVideoCameraSensorProtocol:
    """The sensor of a video camera (narrowed by its kind)"""
    camera = loader.get_camera_sensor(camera_id, decoders=decoders)
    assert camera.kind is compat.CameraKind.VIDEO
    return camera


def test_camera_kinds(loader: SequenceLoaderV4) -> None:
    """All cameras by one id list and one getter: image cameras, then video cameras"""
    assert loader.camera_ids == ["image_camera", "video_camera"]
    assert [loader.get_camera_sensor(camera_id).kind for camera_id in loader.camera_ids] == [
        compat.CameraKind.IMAGE,
        compat.CameraKind.VIDEO,
    ]
    assert [loader.get_camera_kind(camera_id) for camera_id in loader.camera_ids] == [
        compat.CameraKind.IMAGE,
        compat.CameraKind.VIDEO,
    ]
    assert compat.CameraKind("video") is compat.CameraKind.VIDEO
    assert not hasattr(SequenceLoaderV4, "CameraKind")  # (removed alias: ncore.data.CameraKind)
    video = loader.get_camera_sensor("video_camera")
    assert isinstance(video, compat.AsyncVideoCameraSensorProtocol)
    assert isinstance(loader.get_camera_sensor("image_camera"), compat.AsyncImageCameraSensorProtocol)
    for get in (loader.get_camera_sensor, loader.get_camera_kind):
        with pytest.raises(KeyError, match="'unknown' not available"):
            get("unknown")


def test_camera_kind_lookup_opens_no_sensor(loader: SequenceLoaderV4) -> None:
    """get_camera_kind() reads no intrinsics (it doesn't open the sensor)"""
    with mock.patch.object(
        loader._intrinsics_reader, "get_camera_model_parameters", side_effect=AssertionError("opened")
    ):
        assert loader.get_camera_kind("video_camera") is compat.CameraKind.VIDEO
        assert loader.get_camera_kind("image_camera") is compat.CameraKind.IMAGE


def test_camera_storages(loader: SequenceLoaderV4) -> None:
    """Each camera has the storage of its kind (the same object on each access) and no storage of the other kind"""
    image = loader.get_camera_sensor("image_camera")
    video = loader.get_camera_sensor("video_camera")
    assert image.video_storage is None and video.image_storage is None
    assert isinstance(image.image_storage, compat.AsyncImageCameraStorageProtocol)
    assert isinstance(video.video_storage, compat.AsyncVideoCameraStorageProtocol)
    assert image.image_storage is image.image_storage and video.video_storage is video.video_storage
    assert isinstance(image.image_storage, SequenceLoaderV4.ImageCameraStorage)
    assert isinstance(video.video_storage, SequenceLoaderV4.VideoCameraStorage)
    assert image.image_storage.image_camera_reader is loader._image_cameras_readers["image_camera"]
    assert video.video_storage.video_camera_reader is loader._video_cameras_readers["video_camera"]
    # Storage reads by frame index, as the sensor's
    encoded = image.image_storage.get_encoded_image(0)
    assert encoded.encoding == image.image_storage.encoding
    assert asyncio.run(image.image_storage.get_encoded_image_async(0)) == encoded
    assert len(video.video_storage.video_data_digest) == 64
    assert video.video_storage.video_data_digest == loader._video_cameras_readers["video_camera"].video_data_digest


def test_video_camera_reads(loader: SequenceLoaderV4) -> None:
    sensor_decoder, read_decoder = FakeDecoder(1), FakeDecoder(2)
    camera = _video_camera(loader, decoders={"video": sensor_decoder})
    assert (camera.video_storage.encoding, camera.frames_count) == (ENCODING, 6)
    assert camera.get_frame_generic_data_names(0) == []
    # Per-read decoders take precedence over per-sensor ones; "image" decoders don't apply
    assert _values(camera.get_images([4, 1])) == [41, 11]
    assert _values(camera.get_images([4], decoders={"video": read_decoder})) == [42]
    assert _values([camera.get_image(5, decoders={"image": PILImageDecoder()})]) == [51]
    assert [c.wanted_frame_indices for c in camera.video_storage.get_encoded_video_clips([5, 0])] == [(0,), (5,)]
    assert _values(asyncio.run(camera.get_images_async([2]))) == [21]
    clips = asyncio.run(camera.video_storage.get_encoded_video_clips_async([3]))
    assert [rank for _, rank, _ in clips[0].packets] == [3, 5, 4]
    # Decoded images are read-only
    assert not camera.get_image(0).to_numpy().flags.writeable
    # Image cameras decode with the "image" decoder only
    image_camera = loader.get_camera_sensor("image_camera", decoders={"video": sensor_decoder})
    assert _values(image_camera.get_images([0])) == [77]


class TorchDecoder(FakeDecoder):
    """Decodes to (writable) torch tensors, as decoders on other devices"""

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        return [cast(DLPackArray, torch.from_numpy(np.asarray(image))) for image in super().decode_clip(clip)]


def test_undecodable_reads(loader: SequenceLoaderV4) -> None:
    """Reads of video cameras with a decoder not supporting the video (the read's, then the sensor's) raise
    UndecodableError naming the decoder's reason"""
    unsupporting = FakeVideoDecoder(codecs=[VideoEncoding.Codec.AV1])
    camera = _video_camera(loader, decoders={"video": FakeDecoder()})
    reason = f"The video decoder {unsupporting!r} doesn't decode h264 8x4 yuv420 8-bit video: only av1 video"
    with pytest.raises(UndecodableError) as raised:
        camera.get_image(0, decoders={"video": unsupporting})
    assert str(raised.value) == reason
    camera.set_decoders({"video": unsupporting})
    with pytest.raises(UndecodableError, match="only av1 video"):
        camera.get_image(0)
    assert camera.get_image(0, decoders={"video": FakeDecoder()}).shape == (4, 8, 3)


def test_undecodable_image_reads(loader: SequenceLoaderV4) -> None:
    """Reads of image cameras with a decoder not supporting the images raise UndecodableError naming its reason"""
    camera = loader.get_camera_sensor("image_camera", decoders={"image": _NoImageDecoder()})
    with pytest.raises(UndecodableError, match="doesn't decode png images: decodes no images$"):
        camera.get_image(0)


class _NoImageDecoder(ImageDecoder):
    def supports(self, encoding: ImageEncoding) -> DecoderSupport:
        return DecoderSupport.no("decodes no images")

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        raise AssertionError("not decoded")


@pytest.mark.parametrize(
    "decoder_type",
    [
        pytest.param(FakeDecoder, marks=pytest.mark.skipif(not hasattr(np.ndarray, "__dlpack__"), reason="numpy<1.22")),
        TorchDecoder,
    ],
)
def test_writes_through_dlpack_dont_change_cached_images(
    loader: SequenceLoaderV4, decoder_type: Type[FakeDecoder]
) -> None:
    """Reads share cached images: writes through DLPack (e.g., torch ignores numpy's read-only flag) go to a copy"""
    camera = _video_camera(loader, decoders={"video": decoder_type(1)})
    image = camera.get_image(4)
    tensor = torch.from_dlpack(image)
    tensor += 7
    assert torch.from_dlpack(image).data_ptr() == tensor.data_ptr()  # one copy per image
    assert int(torch.from_dlpack(camera.get_image(4))[0, 0, 0]) == 41
    # RGB views of shared images are shared as well
    cached = torch.zeros(1, 1, 4, dtype=torch.uint8)
    torch.from_dlpack(DecodedImage.shared(cast(DLPackArray, cached)).as_rgb()).fill_(1)
    assert int(cached.sum()) == 0
    # to_numpy of shared images is read-only, also of decoders returning other arrays than numpy's
    if hasattr(np, "from_dlpack"):
        with pytest.raises(ValueError, match="read-only"):
            camera.get_image(4).to_numpy()[0, 0, 0] = 0
        assert int(camera.get_image(4).to_numpy()[0, 0, 0]) == 41


@pytest.mark.parametrize(
    "parameters, decoded",
    [
        (VideoFrameCache.Parameters(), [(0,), (1, 2)]),
        (VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS), [(0,), (1, 2)]),
        (VideoFrameCache.Parameters(gops=0), [(0,), (1,), (2,)]),
    ],
)
def test_video_cache_parameters(
    loader: SequenceLoaderV4, parameters: VideoFrameCache.Parameters, decoded: List[tuple]
) -> None:
    """Sequential reads decode each frame once with a cache, without a cache every read decodes"""
    configured = SequenceLoaderV4(
        loader._reader,
        masks_component_group_name=None,
        cuboids_component_group_name=None,
        video_cache_parameters=parameters,
    )
    decoder = FakeDecoder()
    camera = _video_camera(configured, decoders={"video": decoder})
    assert _values([camera.get_image(i) for i in (0, 1, 2)]) == [0, 10, 20]
    assert [clip.wanted_frame_indices for clip in decoder.clips] == decoded


def _store_camera_both_ways(directory: Path) -> SequenceComponentGroupsReader:
    """A sequence with camera "camera" stored as image camera and, in another component store, as video camera"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
    poses.store_static_pose("camera", "rig", np.eye(4, dtype=np.float32))
    writer.register_component_writer(IntrinsicsComponent.Writer, "default").store_camera_intrinsics(
        "camera",
        IdealPinholeCameraModelParameters(
            resolution=np.array([8, 4], dtype=np.uint64),
            shutter_type=ShutterType.GLOBAL,
            principal_point=np.array([4.0, 2.0], dtype=np.float32),
            focal_length=np.array([4.0, 4.0], dtype=np.float32),
        ),
    )
    png = io.BytesIO()
    PILImage.fromarray(np.full((4, 8, 3), 77, dtype=np.uint8)).save(png, format="png")
    writer.register_component_writer(ImageCameraSensorComponent.Writer, "camera").store_image(
        image=EncodedImage(png.getvalue(), ImageEncoding(ImageEncoding.Codec.PNG)),
        frame_timestamps_us=np.array([0, 1], dtype=np.uint64),
        generic_data={},
        generic_meta_data={},
    )
    frame = VideoCameraSensorComponent.Writer.Frame(VideoPacket(b"p0", True, 0), np.array([0, 1], dtype=np.uint64))
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera", group_name="videos").store_video(
        ENCODING, CONFIG, [frame]
    )
    paths = writer.finalize()
    assert len(paths) == 2  # the video camera in a component store of its own
    return SequenceComponentGroupsReader(paths)


CameraKind = compat.CameraKind


@pytest.mark.parametrize(
    "camera_kinds, kind",
    [
        ([CameraKind.IMAGE], CameraKind.IMAGE),
        ([CameraKind.VIDEO], CameraKind.VIDEO),
        (["image"], CameraKind.IMAGE),
    ],
)
def test_camera_kind_selection(camera_kinds: list, kind: CameraKind, tmp_path: Path) -> None:
    """Only the selected camera kinds are opened: a camera stored both ways opens as the selected kind"""
    loader = SequenceLoaderV4(
        _store_camera_both_ways(tmp_path),
        masks_component_group_name=None,
        cuboids_component_group_name=None,
        camera_kinds=camera_kinds,
    )
    assert loader.camera_ids == ["camera"]
    assert loader.get_camera_kind("camera") is kind
    assert loader.get_camera_sensor("camera").kind is loader.get_camera_kind("camera")


@pytest.mark.parametrize(
    "camera_kinds, message",
    [
        ((CameraKind.IMAGE, CameraKind.VIDEO), "stored both as image cameras and as video cameras: open one of"),
        ((), "camera_kinds selects no cameras"),
    ],
)
def test_camera_kind_selection_errors(camera_kinds: tuple, message: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=message):
        SequenceLoaderV4(
            _store_camera_both_ways(tmp_path),
            masks_component_group_name=None,
            cuboids_component_group_name=None,
            camera_kinds=camera_kinds,
        )
