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

"""Encoded camera images and image decoders (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import enum
import io

from dataclasses import dataclass, field
from typing import List, Protocol, Sequence, Union, cast

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data.types import DLPackArray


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

    @staticmethod
    def parse(name: str) -> ImageEncoding:
        """Returns the encoding of a codec name, ignoring case and resolving aliases ("jpg", "jpe", "tif").

        Raises ValueError for unsupported codecs.
        """
        lower = name.lower()
        try:
            return ImageEncoding(ImageEncoding.Codec(_CODEC_ALIASES.get(lower, lower)))
        except ValueError:
            supported = ", ".join(codec.value for codec in ImageEncoding.Codec)
            raise ValueError(f"Unsupported image codec {name!r} (supported: {supported})") from None


_CODEC_ALIASES = {"jpg": "jpeg", "jpe": "jpeg", "tif": "tiff"}


@dataclass(frozen=True)
class EncodedImage:
    """An encoded camera image (codecs and codec names, e.g. ``"jpg"``, are normalized to an :class:`ImageEncoding`)"""

    #: The encoded image data
    data: bytes = field(repr=False)
    #: The encoding of the data
    encoding: ImageEncoding

    def __init__(self, data: bytes, encoding: Union[ImageEncoding, ImageEncoding.Codec, str]) -> None:
        if isinstance(encoding, str):  # (also codecs: a str enum)
            encoding = ImageEncoding.parse(encoding)
        elif not isinstance(encoding, ImageEncoding):
            raise TypeError(f"Image encodings are ImageEncoding / codec names, got {encoding!r}")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "encoding", encoding)


class ImageDecoder(Protocol):
    """A decoder of encoded images (see :mod:`ncore.data.camera_codecs`)"""

    def supports(self, encoding: ImageEncoding) -> bool:
        """Returns true if the decoder decodes images of the encoding"""
        raise NotImplementedError

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes images (in their order) to their stored values as arrays [H, W, C], C the number of stored bands"""
        raise NotImplementedError


#: PIL modes of images returned as their stored bands (others raise ValueError)
_PIL_MODES = ("1", "L", "P", "LA", "PA", "RGB", "RGBA", "RGBX", "RGBa", "CMYK", "YCbCr", "I", "F")


class PILImageDecoder:
    """Decodes images with Pillow on the CPU (the built-in image decoder).

    Returns read-only numpy arrays [H, W, C] of the images as Pillow opens them, without copies: palette images as
    their indices, bilevel images as uint8 0 / 1, 16-bit images as uint16 (Pillow < 11: int32), multi-band images as
    their stored bands (e.g., CMYK). Raises ValueError for other modes (e.g., LAB).
    """

    def supports(self, encoding: ImageEncoding) -> bool:
        """Returns true if the installed Pillow opens images of the encoding"""
        PILImage.init()
        return encoding.codec.value.upper() in PILImage.OPEN

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes images one by one (see the class documentation)"""
        return [self._decode(image) for image in images]

    @staticmethod
    def _decode(image: EncodedImage) -> DLPackArray:
        with PILImage.open(io.BytesIO(image.data), formats=[image.encoding.codec.value.upper()]) as decoded:
            if decoded.mode not in _PIL_MODES and not decoded.mode.startswith("I;16"):
                raise ValueError(f"Unsupported image mode {decoded.mode!r}")
            array = np.asarray(decoded)
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        elif not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        if array.ndim == 2:
            array = array[..., np.newaxis]
        # (also the converted copies: all decoded arrays are read-only)
        array.flags.writeable = False
        return cast(DLPackArray, array)
