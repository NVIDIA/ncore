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
from ncore.impl.data.camera_codecs.support import DecoderSupport
from ncore.impl.data.types import DLPackArray


class PILImageDecoder(ImageDecoder):
    """Decodes images with Pillow on the CPU (the built-in image decoder, requires the ``pillow`` extra:
    ``pip install nvidia-ncore[pillow]``; without it, it decodes no images and reads with it raise
    :class:`~ncore.data.camera_codecs.UndecodableError` naming the extra).

    Returns read-only numpy arrays [H, W, C] of the images as Pillow opens them, without copies: palette images as
    their indices, bilevel images as uint8 0 / 1, 16-bit images as uint16 (Pillow < 11: int32), multi-band images as
    their stored bands (e.g., CMYK). Raises ValueError for other modes (e.g., LAB).
    """

    #: PIL modes of images returned as their stored bands (others raise ValueError)
    _MODES = ("1", "L", "P", "LA", "PA", "RGB", "RGBA", "RGBX", "RGBa", "CMYK", "YCbCr", "I", "F")

    def __init__(self) -> None:
        if PILLOW.available():
            import PIL.Image

            # Registers Pillow's image plugins (once per process)
            PIL.Image.init()

    def supports(self, encoding: ImageEncoding) -> DecoderSupport:
        """Returns whether the decoder decodes images of the encoding, else why not: Pillow isn't installed (the
        ``pillow`` extra), or has no plugin of the encoding"""
        if not (pillow := PILLOW.available()):
            return DecoderSupport.no(f"The built-in image decoder {pillow.reason}")
        import PIL.Image

        if encoding.codec.value.upper() in PIL.Image.OPEN:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"the installed Pillow has no {encoding.codec.value} plugin")

    def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
        """Returns the decoded images, decoded one by one (see the class documentation)"""
        return [self._decode(image) for image in images]

    @staticmethod
    def _decode(image: EncodedImage) -> DLPackArray:
        PILLOW.require("The built-in image decoder")
        import PIL.Image

        with PIL.Image.open(io.BytesIO(image.data), formats=[image.encoding.codec.value.upper()]) as decoded:
            if decoded.mode not in PILImageDecoder._MODES and not decoded.mode.startswith("I;16"):
                raise ValueError(f"Unsupported image mode {decoded.mode!r}")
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
