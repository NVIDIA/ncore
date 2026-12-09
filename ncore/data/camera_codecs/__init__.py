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

"""Codecs of camera images: encodings, encoded images, decoders, and decoded images.

Decoded camera images (:class:`DecodedImage`) are arrays of shape ``[H, W, C]`` (uint8) in the memory of the device of
their decoder, exchanged via DLPack: consume them without copies with any array library, e.g., via
``torch.from_dlpack(image)``, or convert images in CPU memory with :meth:`DecodedImage.to_numpy` /
:meth:`DecodedImage.to_pil_image`.

Images are described by their :class:`ImageEncoding`, of an :class:`ImageEncoding.Codec` (codec names parse with
:meth:`ImageEncoding.parse`, ignoring case and aliases such as "jpg"); :class:`EncodedImage` holds the data of an
encoded image with its encoding.

Camera images are decoded by the decoders of their camera kind (:class:`CameraDecoders`): the decoders passed to a read,
else the process-wide default decoders (:func:`set_default_decoders`), else the built-in decoders. Each kind's decoders
are an ordered fallback chain: the first decoder supporting the encoding of the camera's images decodes them. Decoder
types are registered by name in the :class:`DecoderRegistry` of their camera kind and created with their options.

Images are decoded by :class:`ImageDecoder` instances, registered in :data:`image_decoders`. The built-in image decoder
``"pil"`` decodes with PIL on the CPU to read-only numpy arrays: grayscale images with C = 1, RGB (and palette, CMYK,
YCbCr) images with C = 3, and RGBA images, grayscale images with alpha and palette images with transparency with C = 4
(RGB and grayscale images with a transparent color keep C = 3 / C = 1), all uint8; 16-bit, 32-bit integer and float
single-band images to arrays [H, W, 1] of uint16, int32 and float32. Multi-band images of more than 8 bits per channel
and images of other color spaces (e.g., LAB) are not supported.

Camera masks and image-encoded camera labels hold values (e.g., palette indices, class ids), not colors: decoders
implementing :class:`ImageValuesDecoder` decode their stored values (their reads take ``decoders=``; the built-in PIL
decoder implements it).

Videos are described by their :class:`VideoEncoding` (codec, resolution, chroma format, bit depth and the colour
description the stream states). The images of video frames are decoded from :class:`EncodedVideoClip` s (runs of whole
GOPs decodable on their own) by :class:`VideoDecoder` instances, registered in :data:`video_decoders`, to RGB images
with C = 3; video decoders convert their YUV images to RGB with the reference conversions of :class:`YuvToRgb`.
:class:`VideoFrameCache` decodes the images of the frames of videos GOP-wise and caches them. The built-in video decoder
``"pynvvideocodec"`` (installed with the ``video`` extra of the package) decodes on the GPU (NVDEC).
"""

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders, get_default_decoders, set_default_decoders
from ncore.impl.data.camera_codecs.image import (
    EncodedImage,
    ImageDecoder,
    ImageEncoding,
    ImageValuesDecoder,
    image_decoders,
)
from ncore.impl.data.camera_codecs.registry import DecoderRegistry
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoDecoder, VideoFrameCache, video_decoders
from ncore.impl.data.camera_codecs.yuv import YuvToRgb


__all__ = [
    # image encodings / encoded images
    "ImageEncoding",
    "EncodedImage",
    # decoders
    "ImageDecoder",
    "ImageValuesDecoder",
    "CameraDecoders",
    "set_default_decoders",
    "get_default_decoders",
    "DecoderRegistry",
    "image_decoders",
    # decoded images
    "DecodedImage",
    # video encodings / clips / decoders
    "VideoEncoding",
    "EncodedVideoClip",
    "VideoDecoder",
    "video_decoders",
    "VideoFrameCache",
    # YUV to RGB conversions of decoded video images
    "YuvToRgb",
]
