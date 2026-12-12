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
import tempfile

from typing import Dict, List, Type, cast

import numpy as np
import PIL.Image as PILImage
import pytest
import torch

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import compat
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding, PILImageDecoder
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.types import DLPackArray, IdealPinholeCameraModelParameters, ShutterType
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    ComponentReader,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


ENCODING = VideoEncoding(VideoEncoding.Codec.H264, 8, 4)


class FakeDecoder:
    """Decodes each wanted frame to an image filled with 10 * its frame index + offset"""

    def __init__(self, offset: int = 0) -> None:
        self._offset = offset
        self.clips: List[EncodedVideoClip] = []

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        return [np.full((4, 8, 3), 10 * f + self._offset, dtype=np.uint8) for f in clip.wanted_frame_indices]


@pytest.fixture(scope="module")
def loader() -> SequenceLoaderV4:
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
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
    png = io.BytesIO()
    PILImage.fromarray(np.full((4, 8, 3), 77, dtype=np.uint8)).save(png, format="png")
    writer.register_component_writer(CameraSensorComponent.Writer, "image_camera").store_frame(
        image=EncodedImage(png.getvalue(), ImageEncoding(ImageEncoding.Codec.PNG)),
        frame_timestamps_us=np.array([0, 1], dtype=np.uint64),
        generic_data={},
        generic_meta_data={},
    )
    # (2 GOPs with B-frames: display ranks in decode order)
    packets = [
        VideoPacket(b"p%d" % rank, rank in (0, 3), rank, np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64))
        for rank in (0, 2, 1, 3, 5, 4)
    ]
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera").store_video(
        ENCODING, b"\x00\x00\x00\x01config", packets
    )
    reader = SequenceComponentGroupsReader(writer.finalize())
    return SequenceLoaderV4(reader, masks_component_group_name=None, cuboids_component_group_name=None)


def _values(images: list) -> List[int]:
    return [int(image.to_numpy()[0, 0, 0]) for image in images]


def test_camera_kinds(loader: SequenceLoaderV4) -> None:
    assert (loader.camera_ids, loader.video_camera_ids) == (["image_camera"], ["video_camera"])
    assert loader.any_camera_ids == ["image_camera", "video_camera"]
    video = loader.get_any_camera_sensor("video_camera")
    assert isinstance(video, compat.AsyncVideoCameraSensorProtocol)
    assert isinstance(loader.get_any_camera_sensor("image_camera"), compat.AsyncCameraSensorProtocol)
    assert not isinstance(video, compat.CameraSensorProtocol)
    with pytest.raises(KeyError, match="get_video_camera_sensor"):
        loader.get_camera_sensor("video_camera")
    with pytest.raises(KeyError, match="get_camera_sensor"):
        loader.get_video_camera_sensor("image_camera")
    with pytest.raises(KeyError):
        loader.get_any_camera_sensor("unknown")


def test_video_camera_reads(loader: SequenceLoaderV4) -> None:
    sensor_decoder, read_decoder = FakeDecoder(1), FakeDecoder(2)
    camera = loader.get_video_camera_sensor("video_camera", decoders={"video": sensor_decoder})
    assert (camera.video_encoding, camera.frames_count) == (ENCODING, 6)
    assert camera.get_frame_generic_data_names(0) == []
    # (per-read decoders take precedence over per-sensor ones; "image" decoders don't apply)
    assert _values(camera.get_images([4, 1])) == [41, 11]
    assert _values(camera.get_images([4], decoders={"video": read_decoder})) == [42]
    assert _values([camera.get_image(5, decoders={"image": PILImageDecoder()})]) == [51]
    assert [c.wanted_frame_indices for c in camera.get_encoded_video_clips([5, 0])] == [(0,), (5,)]
    assert _values(asyncio.run(camera.get_images_async([2]))) == [21]
    clips = asyncio.run(camera.get_encoded_video_clips_async([3]))
    assert [rank for _, rank, _ in clips[0].packets] == [3, 5, 4]
    # (decoded images are read-only)
    assert not camera.get_image(0).to_numpy().flags.writeable
    # (image cameras decode with the "image" decoder only)
    image_camera = loader.get_any_camera_sensor("image_camera", decoders={"video": sensor_decoder})
    assert _values(image_camera.get_images([0])) == [77]


class TorchDecoder(FakeDecoder):
    """Decodes to (writable) torch tensors, as decoders on other devices"""

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        return [cast(DLPackArray, torch.from_numpy(np.asarray(image))) for image in super().decode_clip(clip)]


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
    camera = loader.get_video_camera_sensor("video_camera", decoders={"video": decoder_type(1)})
    image = camera.get_image(4)
    tensor = torch.from_dlpack(image)
    tensor += 7
    assert torch.from_dlpack(image).data_ptr() == tensor.data_ptr()  # (one copy per image)
    assert int(torch.from_dlpack(camera.get_image(4))[0, 0, 0]) == 41
    # (RGB views of shared images are shared as well)
    cached = torch.zeros(1, 1, 4, dtype=torch.uint8)
    torch.from_dlpack(DecodedImage._shared_image(cast(DLPackArray, cached)).as_rgb()).fill_(1)
    assert int(cached.sum()) == 0
    # (to_numpy of shared images is read-only, also of decoders returning other arrays than numpy's)
    if hasattr(np, "from_dlpack"):
        with pytest.raises(ValueError, match="read-only"):
            camera.get_image(4).to_numpy()[0, 0, 0] = 0
        assert int(camera.get_image(4).to_numpy()[0, 0, 0]) == 41


@pytest.mark.parametrize("video_cache_gops, decoded", [(2, [(0,), (1, 2)]), (0, [(0,), (1,), (2,)])])
def test_video_cache_size(loader: SequenceLoaderV4, video_cache_gops: int, decoded: List[tuple]) -> None:
    """Sequential reads decode each GOP once with the default cache, every read decodes without a cache"""
    sized = SequenceLoaderV4(
        loader._reader,
        masks_component_group_name=None,
        cuboids_component_group_name=None,
        video_cache_gops=video_cache_gops,
    )
    decoder = FakeDecoder()
    camera = sized.get_video_camera_sensor("video_camera", decoders={"video": decoder})
    assert _values([camera.get_image(i) for i in (0, 1, 2)]) == [0, 10, 20]
    assert [clip.wanted_frame_indices for clip in decoder.clips] == decoded


def test_duplicate_camera_ids_are_rejected(loader: SequenceLoaderV4, monkeypatch: pytest.MonkeyPatch) -> None:
    readers = loader._reader
    original = readers.open_component_readers

    def open_component_readers(reader_type: Type[ComponentReader]) -> Dict[str, ComponentReader]:
        if reader_type is VideoCameraSensorComponent.Reader:
            return {"image_camera": original(CameraSensorComponent.Reader)["image_camera"]}
        return original(reader_type)

    monkeypatch.setattr(readers, "open_component_readers", open_component_readers)
    with pytest.raises(ValueError, match="both as image cameras and as video cameras"):
        SequenceLoaderV4(readers, masks_component_group_name=None, cuboids_component_group_name=None)
