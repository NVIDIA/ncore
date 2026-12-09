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

"""Images of camera frames: their encodings (:class:`ImageEncoding`), encoded images (:class:`EncodedImage`), and image
decoders (the protocol, the built-in PIL decoder, and the registry of image decoder types); see
:mod:`ncore.data.camera_codecs` for their documentation"""

from __future__ import annotations

import enum
import io

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union, cast

import numpy as np
import PIL.Image as PILImage
import PIL.ImageMode as PILImageMode


# (typing_extensions' protocols: users' isinstance checks against the decoder protocol don't evaluate the decoders'
# properties, which typing's protocols do before Python 3.12)
from typing_extensions import Protocol, runtime_checkable

from ncore.impl.data.camera_codecs.registry import DecoderRegistry
from ncore.impl.data.types import Device, DLPackArray


@dataclass(frozen=True)
class ImageEncoding:
    """The encoding of the images of a camera (constant per camera)"""

    class Codec(str, enum.Enum):
        """Image codecs of camera images (values as stored; supporting further codecs is an update of NCore)"""

        JPEG = "jpeg"
        PNG = "png"
        WEBP = "webp"
        TIFF = "tiff"
        BMP = "bmp"

    codec: ImageEncoding.Codec

    @staticmethod
    def parse(encoding: Union[str, ImageEncoding.Codec, ImageEncoding]) -> ImageEncoding:
        """Returns the encoding of an image codec name (ignoring case and resolving aliases, e.g., "JPG" for JPEG
        images), of a codec, or the given encoding. Raises ValueError for unsupported codecs."""
        if isinstance(encoding, ImageEncoding):
            return encoding
        if isinstance(encoding, ImageEncoding.Codec):
            return ImageEncoding(encoding)
        name = encoding.lower()
        name = _IMAGE_CODEC_ALIASES.get(name, name)
        try:
            return ImageEncoding(ImageEncoding.Codec(name))
        except ValueError:
            raise ValueError(
                f"Unsupported image codec {encoding!r} (supported: {', '.join(c.value for c in ImageEncoding.Codec)})"
            ) from None

    def __str__(self) -> str:
        return f"{self.codec.value} images"


#: Aliases of the names of image codecs (lower case)
_IMAGE_CODEC_ALIASES = {"jpg": "jpeg", "jpe": "jpeg", "tif": "tiff"}


@dataclass(frozen=True, init=False)
class EncodedImage:
    """An encoded image of a camera frame: its data and encoding.

    Args:
        data: The encoded image data
        encoding: The encoding of the data: an encoding, a codec, or a codec name (see :meth:`ImageEncoding.parse`)
    """

    #: The encoded image data (not in the repr: images are large)
    data: bytes = field(repr=False)
    #: The encoding of the data
    encoding: ImageEncoding

    def __init__(self, data: bytes, encoding: Union[ImageEncoding, ImageEncoding.Codec, str]) -> None:
        # (frozen dataclass: fields are set via object.__setattr__)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "encoding", ImageEncoding.parse(encoding))


@runtime_checkable
class ImageDecoder(Protocol):
    """A decoder of encoded images.

    Decoders decode lists of images (single images as one-element lists), so decoders decoding multiple images more
    efficiently than single images (e.g., batched decoding on accelerators) do so for all reads of the images of
    multiple frames.
    """

    @property
    def device(self) -> Device:
        """Returns the device the decoder decodes on, holding the decoded images in its memory"""
        raise NotImplementedError

    def supports(self, encoding: ImageEncoding) -> bool:
        """Returns true if the decoder decodes images of the given encoding"""
        raise NotImplementedError

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes images (in their order) to uint8 arrays of shape ``[H, W, C]`` with C in {1, 3, 4} (grayscale, RGB,
        RGBA), in the memory of the decoder's device (single-band images of more than 8 bits may decode to arrays of
        shape ``[H, W, 1]`` of their dtype, e.g., uint16).

        The arrays are DLPack arrays with a ``shape`` attribute (e.g., numpy arrays, torch tensors): reads wrap them in
        :class:`~ncore.data.camera_codecs.DecodedImage` and raise TypeError for arrays without either. Arrays may be
        read-only (e.g., numpy arrays of the decoders' own buffers, without copies): decoded images copy them on demand
        for consumers that need writable arrays.
        """
        raise NotImplementedError


@runtime_checkable
class ImageValuesDecoder(Protocol):
    """The optional capability of image decoders to decode the stored values of images, for images holding values
    rather than colors: camera masks and image-encoded camera labels (e.g., palette indices, class ids, bilevel 0 / 1).

    Masks and labels decode with the image decoders of their reads (``decoders={"image": [...]}``), considering only
    the decoders implementing this capability (and supporting the encoding): a color conversion (e.g., of palette
    indices to their colors) would change the values. This is a check of a capability of image decoders, not an
    inference of the camera kind of decoders: the ``"image"`` key still states their kind.
    """

    def decode_image_values(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes the stored values of images (in their order), as arrays of shape ``[H, W, C]`` (C: the number
        of stored bands, e.g., 1 for palette indices, without conversions) in the memory of the decoder's device"""
        raise NotImplementedError


#: PIL names of the image codecs
_PIL_FORMATS: Dict[ImageEncoding.Codec, str] = {
    ImageEncoding.Codec.JPEG: "JPEG",
    ImageEncoding.Codec.PNG: "PNG",
    ImageEncoding.Codec.WEBP: "WEBP",
    ImageEncoding.Codec.TIFF: "TIFF",
    ImageEncoding.Codec.BMP: "BMP",
}

#: The PIL modes of decoded images by the PIL modes of images (None: decoded as is). Palette images ("P") are decoded
#: to RGB, or to RGBA if they have a transparent color (see :meth:`PILImageDecoder._decoded_mode`)
_PIL_DECODED_MODES: Dict[str, Optional[str]] = {
    "1": "L",
    "L": None,
    "LA": "RGBA",
    "P": "RGB",
    "PA": "RGBA",
    "RGB": None,
    # (RGB with a padding band: Pillow < 11 opens some RGB TIFFs as RGBX, later versions as RGB)
    "RGBX": "RGB",
    "RGBA": None,
    # (RGBA with premultiplied alpha: converting to RGBA un-premultiplies the colors)
    "RGBa": "RGBA",
    "CMYK": "RGB",
    "YCbCr": "RGB",
    # single-band images of more than 8 bits: decoded as is, to arrays [H, W, 1] of their dtype (see _PIL_DTYPES)
    "I;16": None,
    "I;16L": None,
    "I;16B": None,
    "I;16N": None,
    "I": None,
    "F": None,
}

#: The dtypes of the decoded arrays of single-band images of more than 8 bits, by their PIL mode (in native byte order,
#: also of images of big-endian modes)
_PIL_DTYPES: Dict[str, np.dtype] = {
    "I;16": np.dtype(np.uint16),
    "I;16L": np.dtype(np.uint16),
    "I;16B": np.dtype(np.uint16),
    "I;16N": np.dtype(np.uint16),
    "I": np.dtype(np.int32),
    "F": np.dtype(np.float32),
}


def _is_8_bit_mode(mode: str) -> bool:
    """Returns true if the bands of images of a PIL mode have 8 bits (unknown modes count as 8-bit)"""
    try:
        typestr = PILImageMode.getmode(mode).typestr
    except KeyError:
        return True
    return np.dtype(typestr).itemsize == 1


class PILImageDecoder:
    """Decodes images with PIL on the CPU (the built-in image decoder, registered as "pil").

    Images decode to numpy arrays of shape ``[H, W, C]`` in CPU memory:

    ==================================================  =========  =====
    PIL mode of the image                               dtype      C
    ==================================================  =========  =====
    "L", "1" (grayscale, bilevel)                       uint8      1
    "RGB", "P" without transparency, "CMYK", "YCbCr"    uint8      3
    "RGBA", "LA", "P" with transparency, "PA"           uint8      4
    "I;16", "I;16L", "I;16B", "I;16N" (16-bit)          uint16     1
    "I" (32-bit integers)                               int32      1
    "F" (32-bit floats)                                 float32    1
    ==================================================  =========  =====

    The stored values of masks and labels decode with :meth:`decode_image_values` (see
    :class:`ImageValuesDecoder`): the bands of the image as PIL opens it, without conversions (as
    ``np.asarray(PIL.Image.open(...))`` of ncore 20.1), with C the number of bands:

    ==================================================  =========  ==================
    PIL mode of the image                               dtype      C
    ==================================================  =========  ==================
    "P", "L" (palette indices, values)                  uint8      1
    "1" (bilevel)                                       uint8      1 (values 0 / 1)
    "I;16", "I;16L", "I;16B", "I;16N", "I", "F"         as above   1
    multi-band (e.g., "LA", "RGB", "RGBA", "CMYK")      uint8      the number of bands
    ==================================================  =========  ==================

    The dtype follows the mode PIL opens an image as: Pillow < 11 (e.g., of python 3.8) opens 16-bit PNG images as
    mode "I", so they decode to int32 arrays there (uint16 with later versions). Images of other modes (e.g., of
    other color spaces such as LAB or HSV, or multi-band images of more than 8 bits) raise ValueError when decoded to
    colors (:meth:`decode_images`); :meth:`decode_image_values` returns their stored bands. The arrays
    are read-only: they are PIL's buffers of new images, without further copies (decoded images copy them on demand
    where numpy can't export them read-only, see :class:`~ncore.data.camera_codecs.DecodedImage`).
    """

    @property
    def device(self) -> Device:
        """Returns the CPU"""
        return Device.CPU

    def supports(self, encoding: ImageEncoding) -> bool:
        """Returns true if the installed PIL decodes images of the given encoding"""
        # (PIL loads its format plugins on first use; later calls only check a flag)
        PILImage.init()
        return _PIL_FORMATS[encoding.codec] in PILImage.OPEN

    @staticmethod
    def _decoded_mode(image: PILImage.Image) -> Optional[str]:
        """Returns the PIL mode to convert a decoded image to (None: as is); raises ValueError for unsupported modes"""
        if image.mode not in _PIL_DECODED_MODES:
            if not _is_8_bit_mode(image.mode):
                raise ValueError(
                    f"Only 8-bit grayscale, RGB, RGBA, palette, CMYK and YCbCr images and single-band images of more "
                    f"than 8 bits (16-bit, 32-bit integer and float images) decode, got an image of PIL mode "
                    f"{image.mode!r}"
                )
            # (e.g., LAB / HSV images: their bands aren't RGB colors)
            raise ValueError(f"Unsupported image mode {image.mode!r}")
        if image.mode == "P" and "transparency" in image.info:
            return "RGBA"
        return _PIL_DECODED_MODES[image.mode]

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes images one by one to read-only, C-contiguous numpy arrays of shape ``[H, W, C]`` in CPU memory (see
        the class documentation for their dtypes and C)"""
        return [self._decode(image) for image in images]

    def decode_image_values(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Decodes the stored values of images one by one (see the class documentation), as read-only numpy
        arrays of shape ``[H, W, C]`` in CPU memory"""
        return [self._decode_values(image) for image in images]

    def _decode_values(self, image: EncodedImage) -> DLPackArray:
        """Decodes the stored values of an image (see :meth:`decode_image_values`)"""
        with PILImage.open(io.BytesIO(image.data), formats=[_PIL_FORMATS[image.encoding.codec]]) as decoded:
            array = np.asarray(decoded)
            dtype = _PIL_DTYPES.get(decoded.mode)
            if dtype is not None and array.dtype != dtype:
                # (e.g., big-endian 16-bit images: to native byte order)
                array = array.astype(dtype)
            elif array.dtype == np.bool_:
                # (bilevel images: 0 / 1 values as uint8; PIL's boolean arrays may hold other nonzero bytes for true)
                array = array.astype(np.uint8)
        if array.ndim == 2:
            array = array[..., np.newaxis]
        return cast(DLPackArray, array)

    def _decode(self, image: EncodedImage) -> DLPackArray:
        """Decodes an image (see :meth:`decode_images`)"""
        with PILImage.open(io.BytesIO(image.data), formats=[_PIL_FORMATS[image.encoding.codec]]) as decoded:
            mode = self._decoded_mode(decoded)
            converted = decoded.convert(mode) if mode is not None else decoded
            # (a read-only array of the image's buffer: PIL has no supported API to decode into a caller's buffer, so
            # this is the one copy out of PIL; decoded images copy it again only for consumers needing writable arrays)
            array = np.asarray(converted)
            dtype = _PIL_DTYPES.get(converted.mode)
            if dtype is not None and array.dtype != dtype:
                # (e.g., big-endian 16-bit images: to native byte order)
                array = array.astype(dtype)
        if array.ndim == 2:
            array = array[..., np.newaxis]
        # (numpy arrays are DLPack arrays; numpy < 1.22, of python 3.8, implements the numpy array interface instead)
        return cast(DLPackArray, array)


#: The registry of the image decoder types (built-in: "pil", see :class:`PILImageDecoder`)
image_decoders: DecoderRegistry[ImageDecoder, ImageEncoding] = DecoderRegistry("image", builtin="pil")
image_decoders.register("pil", PILImageDecoder)
