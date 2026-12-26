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
from ncore.impl.data.camera_codecs.decoders import CameraDecoders, DecoderSupport, ImageForm, UndecodableError
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding
from ncore.impl.data.camera_codecs.pil import PILImageDecoder
from ncore.impl.data.camera_codecs.testing import (
    H264_8X4_CONFIG,
    H264_8X4_ENCODING,
    FakeImageDecoder,
    FakeVideoDecoder,
    write_image_and_video_camera_sequence,
)
from ncore.impl.data.camera_codecs.video import EncodedVideo, EncodedVideoClip, VideoEncoding, VideoPacket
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
    assert [packet.display_rank for packet in clips[0].packets] == [3, 5, 4]
    # Decoded images are read-only
    assert not camera.get_image(0).to_numpy().flags.writeable
    # Image cameras decode with the "image" decoder only
    image_camera = loader.get_camera_sensor("image_camera", decoders={"video": sensor_decoder})
    assert _values(image_camera.get_images([0])) == [77]


@pytest.mark.parametrize("camera_id", ["image_camera", "video_camera"])
@pytest.mark.parametrize("form", list(ImageForm))
def test_reads_in_both_forms(loader: SequenceLoaderV4, camera_id: str, form: ImageForm) -> None:
    """Reads of image and video cameras return images of the requested form (RGB8 by default) and their source's
    encoding, through the loader's sensors and the component readers, sync and async; the form reaches the decoder"""
    video_decoder, image_decoder = FakeDecoder(1), FakeImageDecoder(ImageEncoding.Codec.PNG, 9)
    decoders: CameraDecoders = {"video": video_decoder, "image": image_decoder}
    camera = loader.get_camera_sensor(camera_id, decoders=decoders)
    is_video = camera.kind is compat.CameraKind.VIDEO
    storage = camera.video_storage or camera.image_storage
    assert storage is not None
    encoding = storage.encoding
    native = FakeVideoDecoder.NATIVE_OFFSET if is_video else FakeImageDecoder.NATIVE_OFFSET
    expected = (21 if is_video else 9) + (native if form is ImageForm.NATIVE else 0)
    reader = loader._cameras_readers[camera_id]
    timestamp = int(camera.frames_timestamps_us[2, 1]) if is_video else int(camera.frames_timestamps_us[0, 1])
    frame = 2 if is_video else 0
    images = [
        camera.get_image(frame, form=form),
        camera.get_images([frame], form=form)[0],
        asyncio.run(camera.get_image_async(frame, form=form)),
        asyncio.run(camera.get_images_async([frame], form=form))[0],
        reader.get_image(timestamp, decoders=decoders, form=form),
        asyncio.run(reader.get_image_async(timestamp, decoders=decoders, form=form)),
    ]
    for image in images:
        assert (image.form, image.encoding, int(image.to_numpy()[0, 0, 0])) == (form, encoding, expected)
    used = video_decoder if is_video else image_decoder
    assert set(used.forms) == {form}
    # The default form: RGB8
    assert camera.get_image(frame).form is ImageForm.RGB8 and reader.get_image(timestamp, decoders=decoders).form is (
        ImageForm.RGB8
    )


def test_cached_video_frames_keep_their_form(loader: SequenceLoaderV4) -> None:
    """The video frame cache keeps the images of each form apart: a cached RGB8 frame isn't returned to NATIVE reads,
    and vice versa; cached images keep their form and encoding"""
    decoder = FakeDecoder(1)
    camera = _video_camera(loader, decoders={"video": decoder})
    video_storage = loader._cameras_readers["video_camera"].video_storage
    assert video_storage is not None
    video_storage.set_video_frame_cache(
        VideoFrameCache(VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS))
    )
    for _ in range(2):  # the second pass reads from the cache
        rgb, native = camera.get_image(3), camera.get_image(3, form=ImageForm.NATIVE)
        assert (rgb.form, native.form) == (ImageForm.RGB8, ImageForm.NATIVE)
        assert (rgb.encoding, native.encoding) == (ENCODING, ENCODING)
        assert (int(rgb.to_numpy()[0, 0, 0]), int(native.to_numpy()[0, 0, 0])) == (31, 31 + FakeDecoder.NATIVE_OFFSET)
        assert (rgb.shape, native.shape) == ((4, 8, 3), (4, 8, 1))
    # Each form decoded once (one clip per form), read from the cache thereafter
    assert [clip.wanted_frame_indices for clip in decoder.clips] == [(3,), (3,)]


def test_unsupported_forms_raise_undecodable_error(loader: SequenceLoaderV4) -> None:
    """Reads in a form the decoder doesn't decode to raise UndecodableError naming the form and the reason"""
    rgb8_only = FakeVideoDecoder(forms=[ImageForm.RGB8])
    camera = _video_camera(loader, decoders={"video": rgb8_only})
    with pytest.raises(UndecodableError, match="video to native: no native form"):
        camera.get_image(0, form=ImageForm.NATIVE)
    image_camera = loader.get_camera_sensor(
        "image_camera", decoders={"image": FakeImageDecoder(ImageEncoding.Codec.PNG, 9, forms=[ImageForm.NATIVE])}
    )
    with pytest.raises(UndecodableError, match="png images to rgb8: no rgb8 form"):
        image_camera.get_image(0)


class TorchDecoder(FakeDecoder):
    """Decodes to (writable) torch tensors, as decoders on other devices"""

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        return [
            cast(DLPackArray, torch.from_numpy(np.asarray(image))) for image in super().decode_clip(clip, form=form)
        ]


def test_undecodable_reads(loader: SequenceLoaderV4) -> None:
    """Reads of video cameras with a decoder not supporting the video (the read's, then the sensor's) raise
    UndecodableError naming the decoder's reason"""
    unsupporting = FakeVideoDecoder(codecs=[VideoEncoding.Codec.AV1])
    camera = _video_camera(loader, decoders={"video": FakeDecoder()})
    reason = f"The video decoder {unsupporting!r} doesn't decode h264 8x4 yuv420 8-bit video to rgb8: only av1 video"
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
    with pytest.raises(UndecodableError, match="doesn't decode png images to rgb8: decodes no images$"):
        camera.get_image(0)


class _NoImageDecoder(ImageDecoder):
    def supports(self, encoding: ImageEncoding, *, form: ImageForm) -> DecoderSupport:
        return DecoderSupport.no("decodes no images")

    def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[DLPackArray]:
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
    # Shared images of any array export a copy
    cached = torch.zeros(1, 1, 3, dtype=torch.uint8)
    torch.from_dlpack(DecodedImage.shared(cast(DLPackArray, cached), form=ImageForm.RGB8, encoding=ENCODING)).fill_(1)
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


def test_group_by_clip(loader: SequenceLoaderV4) -> None:
    """The loader's storage groups positions of frame indices as the component reader groups their timestamps (as the
    loader's clips), and the documented batching reads every frame"""
    camera = loader.get_camera_sensor("video_camera", decoders={"video": FakeDecoder()})
    assert camera.kind is compat.CameraKind.VIDEO
    storage = camera.video_storage
    end_us = [int(timestamp_us) for timestamp_us in camera.frames_timestamps_us[:, 1]]
    for frame_indices in ([4, 0, 5, 1, 4], [3], [2, 5], []):
        groups = storage.group_by_clip(frame_indices)
        component = storage.camera_reader.video_storage
        assert component is not None
        assert groups == component.group_by_clip([end_us[index] for index in frame_indices])
        clips = storage.get_encoded_video_clips(frame_indices)
        assert [sorted({frame_indices[p] for p in group}) for group in groups] == [
            list(clip.wanted_frame_indices) for clip in clips
        ]
    assert storage.group_by_clip([4, 0, 5, 1, 4]) == [[1, 3], [0, 2, 4]]
    frame_indices = [5, 0, 3]
    for group in storage.group_by_clip(frame_indices):
        images = asyncio.run(camera.get_images_async([frame_indices[p] for p in group]))
        assert _values(images) == [10 * frame_indices[p] for p in group]
    with pytest.raises(IndexError, match=r"Frame indices \[6\] out of range"):
        storage.group_by_clip([0, 6])


def test_shared_video_frame_cache(loader: SequenceLoaderV4) -> None:
    """Loaders opened anew for each read share decoded frames through one cache set on their camera's video storage:
    a read of a new loader returns the frames a previous loader cached, without decoding"""
    cache = VideoFrameCache(VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS))
    decoder = FakeDecoder()
    for frame in (1, 1):
        fresh = SequenceLoaderV4(loader._reader, masks_component_group_name=None, cuboids_component_group_name=None)
        camera = fresh.get_camera_sensor("video_camera", decoders={"video": decoder})
        assert camera.kind is compat.CameraKind.VIDEO
        camera.video_storage.set_video_frame_cache(cache)
        assert camera.video_storage.video_frame_cache is cache
        assert _values([camera.get_image(frame)]) == [10]
    # Decoded by the first loader only
    assert [clip.wanted_frame_indices for clip in decoder.clips] == [(1,)]
    # The cache is bound to its video: a cache of another video raises
    other = VideoFrameCache()
    other._bind("another video")
    with pytest.raises(ValueError, match="another video"):
        camera.video_storage.set_video_frame_cache(other)
    assert camera.video_storage.video_frame_cache is cache


def _share_cache_by_protocol(
    loader: compat.SequenceLoaderProtocol, cache: VideoFrameCache, decoder: FakeDecoder
) -> int:
    """Shares the cache with a loader's video camera through the protocols only (as code typed by the protocols does:
    no casts to the V4 classes, type-checked by the build), returning its frame 1's value"""
    camera = loader.get_camera_sensor("video_camera", decoders={"video": decoder})
    assert camera.kind is compat.CameraKind.VIDEO
    camera.video_storage.set_video_frame_cache(cache)
    assert camera.video_storage.video_frame_cache is cache
    return _values([camera.get_image(1)])[0]


def _group_by_clip(loader: compat.SequenceLoaderProtocol, frame_indices: List[int]) -> List[List[int]]:
    video = loader.get_camera_sensor("video_camera").video_storage
    assert video is not None
    return video.group_by_clip(frame_indices)


def test_video_storage_protocol_shares_caches_and_groups_clips(loader: SequenceLoaderV4) -> None:
    """The video storage protocol has the frame cache and the clip grouping: loaders opened anew share decoded frames
    through the protocols"""
    cache = VideoFrameCache(VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS))
    decoder = FakeDecoder()
    for _ in range(2):
        fresh = SequenceLoaderV4(loader._reader, masks_component_group_name=None, cuboids_component_group_name=None)
        assert _share_cache_by_protocol(fresh, cache, decoder) == 10
    assert [clip.wanted_frame_indices for clip in decoder.clips] == [(1,)]  # decoded by the first loader only
    assert _group_by_clip(loader, [4, 0, 5]) == [[1], [0, 2]]


def test_cameras_without_frames(tmp_path: Path) -> None:
    """Sequences shorter than a frame have cameras without frames: video cameras keeping no frame (store_video) are
    stored empty, as image cameras without frames, and both read as cameras without frames through the loader"""
    writer = SequenceComponentGroupsWriter(UPath(tmp_path), "seq", "seq", HalfClosedInterval(0, 500), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 499], dtype=np.uint64))
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    for camera_id in ("image_camera", "video_camera"):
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
    writer.register_component_writer(CameraSensorComponent.ImageWriter, "image_camera")
    # Frames of 1 ms readout: none lies within the 0.5 ms sequence
    packets = [VideoPacket(b"p%d" % rank, rank == 0, rank) for rank in range(3)]
    video = EncodedVideo.of_packets(packets, codec_config=CONFIG).with_frame_timestamps(
        np.array([[rank * 1_000, rank * 1_000 + 1_000] for rank in range(3)], dtype=np.int64)
    )
    writer.register_component_writer(CameraSensorComponent.VideoWriter, "video_camera").store_video(video)
    loader = SequenceLoaderV4(
        SequenceComponentGroupsReader(writer.finalize()),
        masks_component_group_name=None,
        cuboids_component_group_name=None,
    )
    assert sorted(loader.camera_ids) == ["image_camera", "video_camera"]
    assert loader.get_camera_kind("video_camera") is compat.CameraKind.VIDEO
    for camera_id in loader.camera_ids:
        camera = loader.get_camera_sensor(camera_id)
        assert camera.frames_count == 0 and camera.frames_timestamps_us.shape == (0, 2)
        assert camera.get_images([]) == []
        with pytest.raises(IndexError):
            camera.get_image(0)
    video_storage = _video_camera(loader).video_storage
    assert video_storage.group_by_clip([]) == [] and video_storage.get_encoded_video_clips([]) == []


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
            frame = CameraSensorComponent.VideoWriter._Frame(
                VideoPacket(b"p0", True, 0), np.array([0, 1], dtype=np.uint64)
            )
            writer.register_component_writer(
                CameraSensorComponent.VideoWriter, camera_id, group_name=f"cameras-{index}"
            )._store_packets(ENCODING, CONFIG, [frame])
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


def _share_cache(loader: SequenceLoaderV4, cache: VideoFrameCache) -> None:
    """The documented pattern type-checks: the loader's sensors narrow by kind to storages setting the cache"""
    camera = loader.get_camera_sensor("video_camera")
    if camera.kind is compat.CameraKind.VIDEO:
        camera.video_storage.set_video_frame_cache(cache)
