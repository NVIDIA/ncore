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

import ncore.data as data
import ncore.data.camera_codecs as public

from ncore.impl.data.camera_codecs import decoded_images, defaults, image, registry, video, video_frames, yuv


def test_public_names() -> None:
    """The package exposes the codec APIs of the implementation (the same objects)"""
    expected = {
        "ImageEncoding": image.ImageEncoding,
        "EncodedImage": image.EncodedImage,
        "ImageDecoder": image.ImageDecoder,
        "ImageValuesDecoder": image.ImageValuesDecoder,
        "CameraDecoders": defaults.CameraDecoders,
        "set_default_decoders": defaults.set_default_decoders,
        "get_default_decoders": defaults.get_default_decoders,
        "DecoderRegistry": registry.DecoderRegistry,
        "image_decoders": image.image_decoders,
        "DecodedImage": decoded_images.DecodedImage,
        "VideoEncoding": video.VideoEncoding,
        "EncodedVideoClip": video.EncodedVideoClip,
        "VideoDecoder": video_frames.VideoDecoder,
        "video_decoders": video_frames.video_decoders,
        "VideoFrameCache": video_frames.VideoFrameCache,
        "YuvToRgb": yuv.YuvToRgb,
    }
    assert len(public.__all__) == len(set(public.__all__))
    assert sorted(public.__all__) == sorted(expected)
    for name, value in expected.items():
        assert getattr(public, name) is value, name


def test_device_types_are_exposed_by_ncore_data() -> None:
    """Devices and DLPack arrays are general data types: exposed by ncore.data, not by ncore.data.camera_codecs"""
    for name in ("Device", "DLPackArray"):
        assert name in data.__all__, name
        assert name not in public.__all__, name
