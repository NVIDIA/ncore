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

"""Images of camera frames: their encodings (:class:`ImageEncoding`), encoded image data, and image decoders (the
protocol, the built-in PIL decoder and the registry of image decoder types; see :mod:`ncore.data.frame_codecs` for
their documentation)"""

from __future__ import annotations

import enum
import io

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Union, cast

import numpy as np
import PIL.Image as PILImage

from typing_extensions import runtime_checkable

from ncore.impl.data.frame_codecs.registry import DecoderRegistry, _to_numpy
from ncore.impl.data.types import CPU_DEVICE, Device, DLPackArray


@dataclass(frozen=True)
class ImageEncoding:
    """The encoding of the images of a camera (constant per camera)"""

    class Codec(str, enum.Enum):
        """Image codecs of camera frames (values as stored; supporting further codecs is an update of NCore)"""

        JPEG = "jpeg"
        PNG = "png"
        WEBP = "webp"
        TIFF = "tiff"
        BMP = "bmp"

    codec: ImageEncoding.Codec

    @staticmethod
    def parse(image_format: Union[str, ImageEncoding.Codec, ImageEncoding]) -> ImageEncoding:
        """Returns the encoding of an image format name (ignoring case and resolving aliases, e.g., "JPG": JPEG
        images), codec or encoding; raises ValueError for unsupported formats"""
        if isinstance(image_format, ImageEncoding):
            return image_format
        if isinstance(image_format, ImageEncoding.Codec):
            return ImageEncoding(image_format)
        canonical = image_format.lower()
        canonical = _IMAGE_CODEC_ALIASES.get(canonical, canonical)
        try:
            return ImageEncoding(ImageEncoding.Codec(canonical))
        except ValueError:
            raise ValueError(
                f"Unsupported image format {image_format!r} (supported: "
                f"{', '.join(c.value for c in ImageEncoding.Codec)})"
            ) from None

    def __str__(self) -> str:
        return f"{self.codec.value} images"


_IMAGE_CODEC_ALIASES = {"jpg": "jpeg", "jpe": "jpeg", "tif": "tiff"}


#: PIL names of the image codecs
_PIL_FORMATS = {
    ImageEncoding.Codec.JPEG: "JPEG",
    ImageEncoding.Codec.PNG: "PNG",
    ImageEncoding.Codec.WEBP: "WEBP",
    ImageEncoding.Codec.TIFF: "TIFF",
    ImageEncoding.Codec.BMP: "BMP",
}


class EncodedImageData:
    """Represents encoded image data of a specific format in memory"""

    def __init__(self, encoded_image_data: bytes, encoded_image_format: str) -> None:
        self._encoded_image_data = encoded_image_data
        self._encoded_image_format = encoded_image_format
        self._decoded_image: Optional[PILImage.Image] = None

    def get_encoded_image_data(self) -> bytes:
        """Returns encoded image data"""
        return self._encoded_image_data

    def get_encoded_image_format(self) -> str:
        """Returns encoded image format (as stored)"""
        return self._encoded_image_format

    @property
    def encoding(self) -> Optional[ImageEncoding]:
        """Returns the encoding of the image (None for image formats not supported by NCore, stored by earlier
        versions: they are decoded by PIL only)"""
        try:
            return ImageEncoding.parse(self._encoded_image_format)
        except ValueError:
            return None

    def get_decoded_image(self) -> PILImage.Image:
        """Returns decoded image from image data.

        The result is memoized per instance. (Using ``functools.lru_cache`` on a
        method is avoided here: it keys the cache on ``self`` and keeps a global,
        process-wide strong reference to the instance, which both leaks memory and
        survives ``fork()`` into DataLoader workers in whatever state it held.)
        """
        if self._decoded_image is None:
            # (PIL names formats without aliases, e.g., "JPEG" for "jpg"; formats NCore doesn't support are passed to
            # PIL as stored, as by earlier versions)
            encoding = self.encoding
            pil_format = _PIL_FORMATS[encoding.codec] if encoding is not None else self._encoded_image_format
            self._decoded_image = PILImage.open(io.BytesIO(self.get_encoded_image_data()), formats=[pil_format])
        return self._decoded_image


@runtime_checkable
class ImageDecoder(Protocol):
    """A decoder of encoded images"""

    @property
    def device(self) -> Device:
        """Returns the device the decoder runs on and returns its decoded images on"""
        ...

    def supports(self, encoding: ImageEncoding) -> bool:
        """Returns true if the decoder decodes images of the given encoding"""
        ...

    def decode(self, data: EncodedImageData) -> DLPackArray:
        """Decodes an image to an array of shape ``[H, W, C]`` (in the memory of the decoder's device)"""
        ...

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[DLPackArray]:
        """Decodes multiple images (decoders may decode batches more efficiently than single images)"""
        ...


class PILImageDecoder:
    """Decodes images with PIL on the CPU (the built-in image decoder, registered as "pil")"""

    @property
    def device(self) -> Device:
        return CPU_DEVICE

    def supports(self, encoding: ImageEncoding) -> bool:
        # (PIL loads its format plugins on first use, ~100 ms; later calls only check a flag. Loading them on
        # construction would add it to every import of ncore, which constructs the built-in decoder)
        PILImage.init()
        return _PIL_FORMATS[encoding.codec] in PILImage.OPEN

    def decode(self, data: EncodedImageData) -> DLPackArray:
        """Decodes an image to a numpy array of shape ``[H, W, C]``"""
        return cast(DLPackArray, np.asarray(data.get_decoded_image()))

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[DLPackArray]:
        return [self.decode(d) for d in data]


#: The registry of the image decoder types (built-in: "pil", see :class:`PILImageDecoder`)
image_decoders: DecoderRegistry[ImageDecoder, ImageEncoding] = DecoderRegistry("image", builtin="pil")
image_decoders.register("pil", PILImageDecoder)


def _decode_images(
    datas: Sequence[EncodedImageData], decoder: Optional[ImageDecoder], *, pil: bool
) -> Union[List[PILImage.Image], List[np.ndarray]]:
    """Decodes encoded images (as one batch) on the CPU, with the given decoder, else the default image decoder, to PIL
    images or numpy arrays [H,W,C].

    Images of formats not supported by NCore (stored by earlier versions) are decoded by PIL, as by earlier versions.
    """
    if not datas:
        return []
    encodings = [data.encoding for data in datas]
    if any(encoding is None for encoding in encodings):
        if decoder is not None:
            raise LookupError(f"The image decoder {decoder!r} doesn't support {datas[0].get_encoded_image_format()!r}")
        images = [data.get_decoded_image() for data in datas]
        return images if pil else [np.asarray(image) for image in images]
    resolved = image_decoders.resolve(cast(ImageEncoding, encodings[0]), decoder, require_cpu=True)
    for encoding in set(encodings[1:]):
        if not resolved.supports(cast(ImageEncoding, encoding)):
            raise LookupError(f"The image decoder {resolved!r} doesn't support {encoding}")
    if isinstance(resolved, PILImageDecoder):
        # (PIL images without a round trip through arrays)
        images = [data.get_decoded_image() for data in datas]
        return images if pil else [np.asarray(image) for image in images]
    # (single images with decode(), batches with decode_batch())
    arrays = (
        [_to_numpy(resolved.decode(datas[0]))]
        if len(datas) == 1
        else [_to_numpy(array) for array in resolved.decode_batch(datas)]
    )
    return [PILImage.fromarray(array) for array in arrays] if pil else arrays
