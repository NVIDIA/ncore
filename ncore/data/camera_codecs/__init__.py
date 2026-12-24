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

"""Codecs of camera images: encodings, encoded images and videos, decoders and decoded images (guide:
:ref:`camera_codecs`).

Image cameras store encoded images (:class:`EncodedImage` of an :class:`ImageEncoding`), video cameras the video
bitstream of their recording (:class:`VideoEncoding`, read as :class:`EncodedVideoClip` s). Decoded reads (images,
masks, image-encoded labels) decode with the decoder of the camera's kind of a :class:`CameraDecoders` dict (per read,
per sensor, else the built-in :class:`PILImageDecoder` / :class:`PyNvVideoCodecDecoder`), returned as
:class:`DecodedImage` in an :class:`ImageForm` (RGB8 by default; DLPack, ``to_numpy()``, ``to_pil_image()``).

Writers of video cameras store an :class:`EncodedVideo`: of a container file (:meth:`EncodedVideo.create`), or of an
encoder's / their own demuxer's packets (:meth:`EncodedVideo.of_packets`).
Writers of camera labels stored as video encode them with :class:`LabelVideoEncoder` and an encoder of their choice.
"""

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import CameraDecoders, DecoderSupport, ImageForm, UndecodableError
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding
from ncore.impl.data.camera_codecs.label_video import LabelVideoEncoder
from ncore.impl.data.camera_codecs.native import NativeToRgb
from ncore.impl.data.camera_codecs.nvdec import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.pil import PILImageDecoder
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.video import (
    EncodedVideo,
    EncodedVideoClip,
    VideoDecoder,
    VideoEncoding,
    VideoPacket,
)
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.camera_codecs.yuv import YuvToRgb


__all__ = [
    "ImageEncoding",
    "EncodedImage",
    "ImageDecoder",
    "PILImageDecoder",
    "VideoEncoding",
    "VideoPacket",
    "EncodedVideoClip",
    "VideoDecoder",
    "PyNvVideoCodecDecoder",
    "PyAVDecoder",
    "EncodedVideo",
    "LabelVideoEncoder",
    "VideoFrameCache",
    "YuvToRgb",
    "NativeToRgb",
    "ImageForm",
    "CameraDecoders",
    "DecodedImage",
    "UndecodableError",
    "DecoderSupport",
]
