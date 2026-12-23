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

"""The Pillow image decoder (documented in :mod:`ncore.data.camera_codecs`)"""

import io

from typing import List, Sequence, cast

import numpy as np

from ncore.impl.common.optional_deps import PILLOW
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding
from ncore.impl.data.camera_codecs.native import NativeToRgb
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.types import DLPackArray


class PILImageDecoder(ImageDecoder):
    """Decodes images with Pillow on the CPU (the built-in image decoder, requires the ``pillow`` extra:
    ``pip install nvidia-ncore[pillow]``; without it, it decodes no images and reads with it raise
    :class:`~ncore.data.camera_codecs.UndecodableError` naming the extra).

    Returns read-only numpy arrays. :attr:`~ncore.data.camera_codecs.ImageForm.NATIVE`: [H, W, C] of the images as
    Pillow opens them, without copies: palette images as their indices, bilevel images as uint8 0 / 1, 16-bit images
    as uint16 (Pillow < 11: int32), multi-band images as their stored bands (e.g., CMYK). Raises ValueError for other
    modes (e.g., LAB). :attr:`~ncore.data.camera_codecs.ImageForm.RGB8`: the native image converted by
    :class:`~ncore.data.camera_codecs.NativeToRgb` (ValueError for images it doesn't convert, e.g., 16-bit images),
    ValueError for palette images (their RGB needs the palette: read them as NATIVE).
    """

    #: PIL modes of images returned as their stored bands (others raise ValueError)
    _MODES = ("1", "L", "P", "LA", "PA", "RGB", "RGBA", "RGBX", "RGBa", "CMYK", "YCbCr", "I", "F")

    def __init__(self) -> None:
        if PILLOW.available():
            import PIL.Image

            # Registers Pillow's image plugins (once per process)
            PIL.Image.init()

    def supports(self, encoding: ImageEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether the decoder decodes images of the encoding to the form, else why not: Pillow isn't
        installed (the ``pillow`` extra), has no plugin of the encoding, or the form is unknown"""
        if form not in (ImageForm.NATIVE, ImageForm.RGB8):
            return DecoderSupport.no(f"no {form!r} form")
        if not (pillow := PILLOW.available()):
            return DecoderSupport.no(f"The built-in image decoder {pillow.reason}")
        import PIL.Image

        if encoding.codec.value.upper() in PIL.Image.OPEN:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"the installed Pillow has no {encoding.codec.value} plugin")

    def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[DLPackArray]:
        """Returns the decoded images in the form, decoded one by one (see the class documentation)"""
        if form not in (ImageForm.NATIVE, ImageForm.RGB8):
            raise ValueError(f"PILImageDecoder has no {form!r} form")
        if form is ImageForm.NATIVE:
            return [self._decode(image) for image in images]
        return [PILImageDecoder._read_only(NativeToRgb.convert(self._decode(image, rgb=True))) for image in images]

    @staticmethod
    def _read_only(array: DLPackArray) -> DLPackArray:
        """The array, read-only (as all arrays the decoder returns; views of read-only arrays already are)"""
        cast(np.ndarray, array).flags.writeable = False
        return array

    @staticmethod
    def _decode(image: EncodedImage, rgb: bool = False) -> DLPackArray:
        """The NATIVE image (``rgb``: of an RGB8 read; raises ValueError for palette images, whose indices
        :class:`NativeToRgb` can't tell from gray values)"""
        PILLOW.require("The built-in image decoder")
        import PIL.Image

        with PIL.Image.open(io.BytesIO(image.data), formats=[image.encoding.codec.value.upper()]) as decoded:
            if decoded.mode not in PILImageDecoder._MODES and not decoded.mode.startswith("I;16"):
                raise ValueError(f"Unsupported image mode {decoded.mode!r}")
            if rgb and decoded.mode in ("P", "PA"):
                raise ValueError(
                    f"Palette images ({decoded.mode}) don't convert to RGB: their RGB needs the palette (read them as "
                    "NATIVE, their palette indices)"
                )
            array = np.asarray(decoded)
        if array.dtype == np.bool_:
            array = array.astype(np.uint8)
        elif not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        if array.ndim == 2:
            array = array[..., np.newaxis]
        # Also the converted copies: all decoded arrays are read-only
        array.flags.writeable = False
        return cast(DLPackArray, array)


def _encode_png(array: np.ndarray, user: str) -> EncodedImage:
    """Returns the array encoded losslessly as PNG with Pillow, as ``PIL.Image.fromarray(array).save(buffer,
    format="png")`` encodes it (a trailing channel of size 1 dropped): bool [H, W] (bilevel), uint8 [H, W] / [H, W, 2 |
    3 | 4] (gray, gray with alpha, RGB, RGBA), uint16 [H, W]. Raises ValueError for other arrays (their values don't
    round-trip through PNG), :class:`~ncore.data.OptionalDependencyError` without Pillow (``user`` requires it).
    """
    shape, dtype = array.shape, array.dtype
    if array.ndim == 3 and shape[-1] == 1:
        array = array[..., 0]
    channels = 1 if array.ndim == 2 else (shape[-1] if array.ndim == 3 else 0)
    if not (
        (dtype == np.bool_ and channels == 1)
        or (dtype == np.uint8 and channels in (1, 2, 3, 4))
        or (dtype == np.uint16 and channels == 1)
    ):
        raise ValueError(
            f"Arrays encoded as PNG are bool [H, W], uint8 [H, W] / [H, W, 2 | 3 | 4] or uint16 [H, W] (a trailing "
            f"channel of size 1 allowed), got {dtype} {shape}"
        )
    PILLOW.require(user)
    import PIL.Image

    with io.BytesIO() as buffer:
        PIL.Image.fromarray(np.ascontiguousarray(array)).save(buffer, format="png")
        return EncodedImage(buffer.getvalue(), ImageEncoding.Codec.PNG)
