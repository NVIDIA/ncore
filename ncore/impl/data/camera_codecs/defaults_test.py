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

from __future__ import annotations

from typing import Any, Iterator, List, Sequence, cast

import pytest

from ncore.impl.data.camera_codecs import defaults
from ncore.impl.data.camera_codecs.defaults import (
    CameraDecoders,
    _decoders_for,
    get_default_decoders,
    set_default_decoders,
)
from ncore.impl.data.camera_codecs.image import (
    EncodedImage,
    ImageDecoder,
    ImageEncoding,
    PILImageDecoder,
    image_decoders,
)
from ncore.impl.data.camera_codecs.registry import DecoderRegistry
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoDecoder, video_decoders
from ncore.impl.data.types import Device, DLPackArray


class _ImageDecoder:
    """An image decoder of the tests (decodes nothing)"""

    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f"_ImageDecoder({self.label!r})"

    @property
    def device(self) -> Device:
        return Device.CPU

    def supports(self, encoding: ImageEncoding) -> bool:
        return True

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        return []


class _VideoDecoder:
    """A video decoder of the tests (decodes nothing)"""

    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f"_VideoDecoder({self.label!r})"

    @property
    def device(self) -> Device:
        return Device.CPU

    def supports(self, encoding: VideoEncoding) -> bool:
        return True

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        return []


@pytest.fixture(autouse=True)
def _restore_default_decoders() -> Iterator[None]:
    yield
    set_default_decoders(None)


def _builtin_image_decoders() -> List[ImageDecoder]:
    return list(image_decoders._builtin_decoders())


def _builtin_video_decoders() -> List[VideoDecoder]:
    """The built-in video decoders (none if the optional built-in video decoder is not installed)"""
    return list(video_decoders._builtin_decoders())


def test_builtin_default_decoders() -> None:
    """Without a configured default, reads decode images with the built-in PIL decoder, and videos with the built-in
    video decoder (if installed)"""
    default = get_default_decoders()
    assert list(default) == ["image", "video"]
    assert default["video"] == _builtin_video_decoders()
    assert len(default["image"]) == 1 and isinstance(default["image"][0], PILImageDecoder)
    assert default["image"][0] is _builtin_image_decoders()[0]
    assert list(_decoders_for(None, "image")) == _builtin_image_decoders()
    assert list(_decoders_for({}, "image")) == _builtin_image_decoders()


def test_video_decoders_are_a_camera_kind() -> None:
    """The video decoders of video cameras are a kind of CameraDecoders: given lists are used, missing kinds use the
    default decoders of the kind, decoders of other kinds are ignored"""
    image, video = _ImageDecoder("image"), _VideoDecoder("video")
    decoders: CameraDecoders = {"image": [image], "video": [video]}
    assert list(_decoders_for(decoders, "video")) == [video]
    assert list(_decoders_for(decoders, "image")) == [image]
    set_default_decoders({"video": [video]})
    assert list(_decoders_for({"image": [image]}, "video")) == [video]
    assert list(_decoders_for(None, "video")) == [video]
    assert list(_decoders_for({"video": []}, "video")) == []
    assert get_default_decoders() == {"image": _builtin_image_decoders(), "video": [video]}
    with pytest.raises(TypeError, match="'video'"):
        _decoders_for(cast(CameraDecoders, {"video": video}), "video")


def test_set_default_decoders() -> None:
    a, b = _ImageDecoder("a"), _ImageDecoder("b")
    set_default_decoders({"image": [a, b]})
    assert get_default_decoders() == {"image": [a, b], "video": _builtin_video_decoders()}
    # (reads without decoders, and reads with decoders without the "image" key, use the default list)
    assert list(_decoders_for(None, "image")) == [a, b]
    assert list(_decoders_for({}, "image")) == [a, b]
    # (a given list is used as is: never extended by the default list)
    c = _ImageDecoder("c")
    assert list(_decoders_for({"image": [c]}, "image")) == [c]
    assert list(_decoders_for({"image": []}, "image")) == []
    # (None restores the built-in default)
    set_default_decoders(None)
    assert list(_decoders_for(None, "image")) == _builtin_image_decoders()
    assert get_default_decoders()["image"] == _builtin_image_decoders()


def test_default_decoders_missing_key_is_the_builtin_list() -> None:
    """A kind missing from the configured default decodes with the built-in decoders of the kind"""
    set_default_decoders({})
    assert list(_decoders_for(None, "image")) == _builtin_image_decoders()
    assert get_default_decoders() == {"image": _builtin_image_decoders(), "video": _builtin_video_decoders()}


def test_default_decoders_are_copied() -> None:
    """Changing the dict / list passed to set_default_decoders, or returned by get_default_decoders, doesn't change
    the default"""
    a, b = _ImageDecoder("a"), _ImageDecoder("b")
    decoders: CameraDecoders = {"image": [a]}
    set_default_decoders(decoders)
    cast(List[ImageDecoder], decoders["image"]).append(b)
    del decoders["image"]
    returned = get_default_decoders()
    cast(List[ImageDecoder], returned["image"]).append(b)
    assert get_default_decoders() == {"image": [a], "video": _builtin_video_decoders()}


def test_decoders_for_ignores_other_kinds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decoders of other camera kinds are ignored (one dict configures the decoders of cameras of all kinds)"""
    other_builtin = _ImageDecoder("other built-in")
    other_registry: DecoderRegistry[ImageDecoder, ImageEncoding] = DecoderRegistry("video", builtin="builtin")
    other_registry.register("builtin", lambda: other_builtin)
    monkeypatch.setitem(defaults._REGISTRIES, "other", other_registry)
    a, b = _ImageDecoder("a"), _ImageDecoder("b")
    decoders = cast(CameraDecoders, {"image": [a], "other": [b]})
    assert list(_decoders_for(decoders, "image")) == [a]
    assert list(_decoders_for(decoders, cast(Any, "other"))) == [b]
    # (a given kind of decoders doesn't replace the default decoders of other kinds)
    only_other = cast(CameraDecoders, {"other": [b]})
    assert list(_decoders_for(only_other, "image")) == _builtin_image_decoders()
    assert list(_decoders_for({"image": [a]}, cast(Any, "other"))) == [other_builtin]
    set_default_decoders(only_other)
    assert list(_decoders_for(None, "image")) == _builtin_image_decoders()
    assert list(_decoders_for(None, cast(Any, "other"))) == [b]
    assert get_default_decoders() == {
        "image": _builtin_image_decoders(),
        "video": _builtin_video_decoders(),
        "other": [b],
    }


@pytest.mark.parametrize("key", ["images", "Image", "audio", ""])
def test_unknown_keys_raise(key: str) -> None:
    decoders = cast(CameraDecoders, {key: [_ImageDecoder("a")]})
    with pytest.raises(ValueError, match=repr(key)):
        _decoders_for(decoders, "image")
    with pytest.raises(ValueError, match=repr(key)):
        set_default_decoders(decoders)


@pytest.mark.parametrize("value", [_ImageDecoder("a"), "pil", None])
def test_non_list_values_raise(value: object) -> None:
    """The decoders of a kind are a list (an ordered fallback chain), not a single decoder"""
    decoders = cast(CameraDecoders, {"image": value})
    with pytest.raises(TypeError, match="'image'"):
        _decoders_for(decoders, "image")
    with pytest.raises(TypeError, match="'image'"):
        set_default_decoders(decoders)
