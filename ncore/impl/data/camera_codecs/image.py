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

"""Encoded camera images and the image decoder protocol (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import enum
import functools

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional, Protocol, Sequence, Union

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.support import DecoderSupport, UndecodableError
from ncore.impl.data.types import DLPackArray


if TYPE_CHECKING:
    from ncore.impl.data.camera_codecs.decoders import CameraDecoders


@dataclass(frozen=True)
class ImageEncoding:
    """The encoding of the images of a camera"""

    class Codec(str, enum.Enum):
        """Image codecs (values as stored)"""

        JPEG = "jpeg"
        PNG = "png"
        WEBP = "webp"
        TIFF = "tiff"
        BMP = "bmp"

    codec: ImageEncoding.Codec

    #: Aliases of codec names
    _ALIASES = {"jpg": "jpeg", "jpe": "jpeg", "tif": "tiff"}

    @staticmethod
    def parse(name: str) -> ImageEncoding:
        """Returns the encoding of a codec name, ignoring case and resolving aliases ("jpg", "jpe", "tif").

        Raises ValueError for unsupported codecs.
        """
        lower = name.lower()
        codec = ImageEncoding._ALIASES.get(lower, lower)
        names = [codec.value for codec in ImageEncoding.Codec]
        if codec not in names:
            raise ValueError(f"Unsupported image codec {name!r} (supported: {', '.join(names)})")
        return ImageEncoding(ImageEncoding.Codec(codec))


@dataclass(frozen=True)
class EncodedImage:
    """An encoded camera image (codecs and codec names, e.g. ``"jpg"``, are normalized to an :class:`ImageEncoding`)"""

    #: The encoded image data
    data: bytes = field(repr=False)
    #: The encoding of the data
    encoding: ImageEncoding

    def __init__(self, data: bytes, encoding: Union[ImageEncoding, ImageEncoding.Codec, str]) -> None:
        if isinstance(encoding, str):  # also codecs: a str enum
            encoding = ImageEncoding.parse(encoding)
        elif not isinstance(encoding, ImageEncoding):
            raise TypeError(f"Image encodings are ImageEncoding / codec names, got {encoding!r}")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "encoding", encoding)

    def decode(self, decoders: Optional[CameraDecoders] = None) -> DecodedImage:
        """Returns the decoded image.

        Args:
            decoders: The image decoder (``"image"``), else the built-in one (:class:`PILImageDecoder`)

        Raises :class:`UndecodableError` if the decoder doesn't support the image's encoding.
        """
        return EncodedImage.decode_all([self], decoders)[0]

    @staticmethod
    def decode_all(images: Sequence[EncodedImage], decoders: Optional[CameraDecoders] = None) -> List[DecodedImage]:
        """Returns the decoded images of images of one encoding, in their order.

        Args:
            images: The images, of one encoding
            decoders: The image decoder (``"image"``), else the built-in one (:class:`PILImageDecoder`)

        Raises :class:`UndecodableError` if the decoder doesn't support the encoding of the images.
        """
        if not images:
            return []
        decoder = (decoders or {}).get("image") or EncodedImage._builtin_decoder()
        encoding = images[0].encoding
        if not (support := decoder.supports(encoding)):
            raise UndecodableError(
                f"The image decoder {decoder!r} doesn't decode {encoding.codec.value} images: {support.reason}"
            )
        return [DecodedImage(array) for array in decoder.decode_images(images)]

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _builtin_decoder() -> ImageDecoder:
        """Returns the built-in image decoder, created on first use: Pillow is imported by reads only"""
        from ncore.impl.data.camera_codecs.pil import PILImageDecoder

        return PILImageDecoder()


class ImageDecoder(Protocol):
    """A decoder of encoded images (see :mod:`ncore.data.camera_codecs`)"""

    def supports(self, encoding: ImageEncoding) -> DecoderSupport:
        """Returns whether the decoder decodes images of the encoding (true if it does), else why not
        (``DecoderSupport.no(reason)``), the reason of the :class:`UndecodableError` of reads"""
        raise NotImplementedError

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Returns the decoded images (in their order): their stored values as arrays [H, W, C], C the number of stored
        bands"""
        raise NotImplementedError
