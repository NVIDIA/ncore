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

"""The decoders of camera reads (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import functools

from typing import List, Optional, Sequence, Union

from typing_extensions import TypedDict

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, PILImageDecoder
from ncore.impl.data.camera_codecs.nvc import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.video import VideoDecoder, VideoEncoding


class CameraDecoders(TypedDict, total=False):
    """The decoders of camera reads, by camera kind (missing kinds: the built-in decoders)"""

    #: The decoder of images (built-in: :class:`PILImageDecoder`)
    image: ImageDecoder
    #: The decoder of videos (built-in: :class:`PyNvVideoCodecDecoder`, installed with the ``video`` extra)
    video: VideoDecoder


_BUILTIN_IMAGE_DECODER = PILImageDecoder()


def _decode_images(images: Sequence[EncodedImage], decoders: Optional[CameraDecoders]) -> List[DecodedImage]:
    """Decodes images (of one encoding) with the image decoder of ``decoders``, else the built-in one.

    Raises LookupError if the decoder doesn't support the encoding of the images.
    """
    if not images:
        return []
    decoder = (decoders or {}).get("image") or _BUILTIN_IMAGE_DECODER
    encoding = images[0].encoding
    if not decoder.supports(encoding):
        raise LookupError(f"The image decoder {decoder!r} doesn't support {encoding.codec.value} images")
    return [DecodedImage(array) for array in decoder.decode_images(images)]


@functools.lru_cache(maxsize=None)
def _builtin_video_decoder() -> Union[VideoDecoder, Exception]:
    """The built-in video decoder, or why it can't be created (without the ``video`` extra or CUDA; created once)"""
    try:
        return PyNvVideoCodecDecoder()
    except (ImportError, RuntimeError) as error:
        return error


def _video_decoder(encoding: VideoEncoding, decoders: Optional[CameraDecoders]) -> VideoDecoder:
    """The video decoder of ``decoders``, else the built-in one. Raises LookupError if it doesn't support the encoding
    (or if there is none)."""
    decoder = (decoders or {}).get("video") or _builtin_video_decoder()
    if isinstance(decoder, Exception):
        raise LookupError(f"No video decoder ({decoder}): pass one as decoders={{'video': ...}}")
    if not decoder.supports(encoding):
        raise LookupError(f"The video decoder {decoder!r} doesn't support {encoding.codec.value} video")
    return decoder


def _merge_decoders(read: Optional[CameraDecoders], sensor: Optional[CameraDecoders]) -> Optional[CameraDecoders]:
    """The decoders of a read of a sensor: per kind, the read's decoder takes precedence over the sensor's"""
    if not sensor:
        return read
    return {**sensor, **(read or {})}
