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

"""The camera component on image and video cameras (headless: a mock viser client, a fake video decoder)"""

import concurrent.futures
import logging

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest import mock

import numpy as np
import pytest

from ncore.data import DLPackArray
from ncore.data.camera_codecs import CameraDecoders, EncodedVideoClip, ImageForm, VideoEncoding
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs import decoders
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder, write_image_and_video_camera_sequence
from tools.ncore_vis.components.camera import CameraComponent
from tools.ncore_vis.data_loader import DataLoader


def _reset_optional_dependencies() -> None:
    """Forgets the cached imports of all optional dependencies"""
    for dependency in vars(optional_deps).values():
        if isinstance(dependency, optional_deps.OptionalDependency):
            dependency.reset()


@pytest.fixture(autouse=True)
def _forget_missing_optional_dependencies() -> Iterator[None]:
    """Tests mock the imports of optional dependencies: forget the ones found missing before and after each test"""
    _reset_optional_dependencies()
    yield
    _reset_optional_dependencies()


class FakeDecoder(FakeVideoDecoder):
    """Decodes each wanted frame to an image filled with 10 * its frame index + 1"""

    def __init__(self) -> None:
        super().__init__(offset=1)


def _show_cameras(directory: Path, camera_decoders: Optional[CameraDecoders]) -> mock.MagicMock:
    """Builds the camera component's GUI and scene on a mock client (camera sensors decoding with the given decoders,
    None: the built-in ones)"""
    client = mock.MagicMock()
    # Sliders hold their initial value
    client.gui.add_slider.side_effect = lambda *args, initial_value, **kwargs: mock.MagicMock(value=initial_value)
    renderer = mock.MagicMock()
    reader = SequenceComponentGroupsReader(write_image_and_video_camera_sequence(str(directory)))
    loader = SequenceLoaderV4(reader, masks_component_group_name=None, cuboids_component_group_name=None)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        renderer._executor = executor
        component = CameraComponent(client, DataLoader(loader, decoders=camera_decoders), renderer)
        component.create_gui(mock.MagicMock())
        component.populate_scene()
        # Later updates of an undecodable camera don't retry
        component.populate_scene()
    return client


def _frustum_images(client: mock.MagicMock) -> Dict[str, np.ndarray]:
    return {call.args[0].split("/")[2]: call.kwargs["image"] for call in client.scene.add_camera_frustum.call_args_list}


def test_video_camera_shown(tmp_path: Path) -> None:
    """Video cameras are shown like image cameras, with their images decoded by the video decoder"""
    client = _show_cameras(tmp_path, {"video": FakeDecoder()})
    folders = [call.args[0] for call in client.gui.add_folder.call_args_list]
    assert "image_camera" in folders and "video_camera" in folders
    images = _frustum_images(client)
    assert sorted(images) == ["image_camera", "video_camera"]
    assert images["image_camera"].shape == (4, 8, 3) and (images["image_camera"] == 77).all()
    assert images["video_camera"].shape == (4, 8, 3) and (images["video_camera"] == 1).all()
    client.add_notification.assert_not_called()


def test_video_camera_without_video_decoder(tmp_path: Path) -> None:
    """Without a video decoder (the built-in one without the nvdec and pyav extras), video cameras are reported once
    and not shown, image cameras still are"""
    import_module = optional_deps.importlib.import_module

    def without_video_decoders(name: str) -> Any:
        if name in ("PyNvVideoCodec", "av"):
            raise ImportError(f"no {name}")
        return import_module(name)

    decoders.BUILTIN_VIDEO_DECODER.reset()
    try:
        with mock.patch.object(optional_deps.importlib, "import_module", side_effect=without_video_decoders):
            client = _show_cameras(tmp_path, None)
    finally:
        decoders.BUILTIN_VIDEO_DECODER.reset()
    assert sorted(_frustum_images(client)) == ["image_camera"]
    client.add_notification.assert_called_once()
    title, body = client.add_notification.call_args.args
    assert "video_camera" in title and "nvidia-ncore[pyav]" in body and "nvidia-ncore[nvdec]" in body


def test_video_camera_of_unsupported_encoding(tmp_path: Path) -> None:
    """Video cameras of encodings the video decoder doesn't decode are reported once and not shown"""
    client = _show_cameras(tmp_path, {"video": FakeVideoDecoder(codecs=[VideoEncoding.Codec.AV1])})
    assert sorted(_frustum_images(client)) == ["image_camera"]
    client.add_notification.assert_called_once()
    title, body = client.add_notification.call_args.args
    assert "video_camera" in title and "doesn't decode h264 8x4 yuv420 8-bit video to rgb8: only av1 video" in body


class _FailingDecoder(FakeDecoder):
    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        raise KeyError("a bug, not an undecodable camera")


def test_video_camera_read_errors_surface(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Errors of reads of decodable cameras (e.g., KeyError, a LookupError) are logged as errors of each update, the
    camera isn't reported as undecodable"""
    with caplog.at_level(logging.ERROR):
        client = _show_cameras(tmp_path, {"video": _FailingDecoder()})
    client.add_notification.assert_not_called()
    errors = [record for record in caplog.records if record.exc_info and record.exc_info[0] is KeyError]
    assert len(errors) == 2  # both updates retried the camera
