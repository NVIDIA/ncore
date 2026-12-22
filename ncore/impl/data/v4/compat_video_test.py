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
import logging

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
    CameraSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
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
    """All cameras by one id list and one getter (in store order)"""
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
    assert image.image_storage.camera_reader is loader._cameras_readers["image_camera"]
    assert video.video_storage.camera_reader is loader._cameras_readers["video_camera"]
    # Storage reads by frame index, as the sensor's
    encoded = image.image_storage.get_encoded_image(0)
    assert encoded.encoding == image.image_storage.encoding
    assert asyncio.run(image.image_storage.get_encoded_image_async(0)) == encoded
    assert len(video.video_storage.video_data_digest) == 64
    video_storage_reader = video.video_storage.camera_reader.video_storage
    assert video_storage_reader is not None
    assert video.video_storage.video_data_digest == video_storage_reader.video_data_digest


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


CameraKind = compat.CameraKind


def _store_cameras(
    directory: Path, order: Sequence[CameraKind], same_id: bool = False
) -> SequenceComponentGroupsReader:
    """A sequence of an image camera and a video camera, in component stores written in the given order of their kinds
    (with ``same_id``: both named "camera")"""
    stores: List[UPath] = []
    for index, kind in enumerate(order):
        writer = SequenceComponentGroupsWriter(
            UPath(directory), f"seq-{index}", "seq", HalfClosedInterval(0, 10**6), {}
        )
        camera_id = "camera" if same_id else f"{kind.value}_camera"
        if index == 0:
            poses = writer.register_component_writer(PosesComponent.Writer, "default")
            poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
            intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
            for other in {"camera" if same_id else f"{k.value}_camera" for k in order}:
                poses.store_static_pose(other, "rig", np.eye(4, dtype=np.float32))
                intrinsics.store_camera_intrinsics(
                    other,
                    IdealPinholeCameraModelParameters(
                        resolution=np.array([8, 4], dtype=np.uint64),
                        shutter_type=ShutterType.GLOBAL,
                        principal_point=np.array([4.0, 2.0], dtype=np.float32),
                        focal_length=np.array([4.0, 4.0], dtype=np.float32),
                    ),
                )
        if kind is CameraKind.IMAGE:
            png = io.BytesIO()
            PILImage.fromarray(np.full((4, 8, 3), 77, dtype=np.uint8)).save(png, format="png")
            writer.register_component_writer(
                CameraSensorComponent.ImageWriter, camera_id, group_name=f"cameras-{index}"
            ).store_image(
                EncodedImage(png.getvalue(), ImageEncoding(ImageEncoding.Codec.PNG)), np.array([0, 1], dtype=np.uint64)
            )
        else:
            frame = CameraSensorComponent.VideoWriter.Frame(
                VideoPacket(b"p0", True, 0), np.array([0, 1], dtype=np.uint64)
            )
            writer.register_component_writer(
                CameraSensorComponent.VideoWriter, camera_id, group_name=f"cameras-{index}"
            ).store_video(ENCODING, CONFIG, [frame])
        stores += writer.finalize()
    return SequenceComponentGroupsReader(stores)


@pytest.mark.parametrize("order", [(CameraKind.IMAGE, CameraKind.VIDEO), (CameraKind.VIDEO, CameraKind.IMAGE)])
def test_camera_ids_in_store_order(
    order: Sequence[CameraKind], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Cameras of all kinds are listed in store order (as other sensors), opened without warnings"""
    with caplog.at_level(logging.WARNING, logger="ncore.impl.data.v4"):
        loader = SequenceLoaderV4(
            _store_cameras(tmp_path, order), masks_component_group_name=None, cuboids_component_group_name=None
        )
    assert caplog.records == []
    assert loader.camera_ids == [f"{kind.value}_camera" for kind in order]
    assert [loader.get_camera_kind(camera_id) for camera_id in loader.camera_ids] == list(order)


def test_cameras_of_one_id_in_two_stores(tmp_path: Path) -> None:
    """A camera id stored twice (also as image camera and as video camera) raises RuntimeError, as other components"""
    with pytest.raises(RuntimeError, match="Component instance camera encountered multiple times"):
        SequenceLoaderV4(
            _store_cameras(tmp_path, (CameraKind.IMAGE, CameraKind.VIDEO), same_id=True),
            masks_component_group_name=None,
            cuboids_component_group_name=None,
        )
