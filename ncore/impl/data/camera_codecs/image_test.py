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

from __future__ import annotations

import dataclasses
import io

from typing import cast

import numpy as np
import PIL.Image as PILImage
import pytest

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.image import (
    EncodedImage,
    ImageDecoder,
    ImageEncoding,
    PILImageDecoder,
    image_decoders,
)
from ncore.impl.data.types import Device, DLPackArray


Codec = ImageEncoding.Codec


@pytest.mark.parametrize(
    "name, codec",
    [
        ("jpeg", Codec.JPEG),
        ("JPG", Codec.JPEG),
        ("jpe", Codec.JPEG),
        ("PNG", Codec.PNG),
        ("webp", Codec.WEBP),
        ("tif", Codec.TIFF),
        ("TIFF", Codec.TIFF),
        ("bmp", Codec.BMP),
    ],
)
def test_image_encoding_parse(name: str, codec: ImageEncoding.Codec) -> None:
    encoding = ImageEncoding.parse(name)
    assert encoding == ImageEncoding(codec)
    assert ImageEncoding.parse(codec) == encoding
    assert ImageEncoding.parse(encoding) is encoding


def test_image_encoding_parse_rejects_unsupported() -> None:
    with pytest.raises(ValueError, match="'ppm'"):
        ImageEncoding.parse("ppm")


def test_encoded_image_normalizes_encoding() -> None:
    data = b"\xff\xd8"
    image = EncodedImage(data, "JPG")
    assert image.encoding == ImageEncoding(Codec.JPEG)
    assert image.data is data
    assert EncodedImage(data, Codec.JPEG) == image
    assert EncodedImage(data, ImageEncoding(Codec.JPEG)) == image
    with pytest.raises(ValueError, match="'ppm'"):
        EncodedImage(data, "ppm")
    with pytest.raises(dataclasses.FrozenInstanceError):
        image.data = b""  # ty: ignore[invalid-assignment]


def test_encoded_image_repr_omits_the_data() -> None:
    data = b"encoded-image-bytes" * 100
    text = repr(EncodedImage(data, "png"))
    assert "encoded-image-bytes" not in text
    assert "png" in text


def _random_bytes(size: int, seed: int) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8).tobytes()


def _image(mode: str, width: int = 24, height: int = 16) -> PILImage.Image:
    """Returns an image of noise of the given mode"""
    if mode == "P":
        rgb = PILImage.frombytes("RGB", (width, height), _random_bytes(width * height * 3, 1))
        return rgb.quantize(colors=16)
    if mode == "1":
        return PILImage.frombytes("L", (width, height), _random_bytes(width * height, 2)).convert("1")
    if mode == "PA":
        rgba = PILImage.frombytes("RGBA", (width, height), _random_bytes(width * height * 4, 3))
        return rgba.convert("PA")
    bands = len(PILImage.new(mode, (1, 1)).getbands())
    return PILImage.frombytes(mode, (width, height), _random_bytes(width * height * bands, 4))


def _encode(image: PILImage.Image, codec: ImageEncoding.Codec, **options: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=codec.value.upper(), **options)
    return buffer.getvalue()


def _check_decoded(array: object, data: bytes, mode: str, channels: int) -> np.ndarray:
    """Checks a decoded image: a C-contiguous uint8 numpy array [H, W, C], pixel-equal to PIL's conversion of the image
    to the given mode"""
    assert isinstance(array, np.ndarray)
    assert array.dtype == np.uint8
    assert array.ndim == 3
    assert array.shape[-1] == channels
    assert array.flags.c_contiguous
    expected = np.asarray(PILImage.open(io.BytesIO(data)).convert(mode))
    if expected.ndim == 2:
        expected = expected[..., None]
    np.testing.assert_array_equal(array, expected)
    return array


@pytest.mark.parametrize(
    "mode, codec, decoded_mode, channels",
    [
        ("L", Codec.JPEG, "L", 1),
        ("L", Codec.PNG, "L", 1),
        ("L", Codec.TIFF, "L", 1),
        ("L", Codec.BMP, "L", 1),
        ("L", Codec.WEBP, "RGB", 3),  # (WebP has no grayscale images)
        ("1", Codec.PNG, "L", 1),
        ("1", Codec.TIFF, "L", 1),
        ("1", Codec.BMP, "L", 1),
        ("RGB", Codec.JPEG, "RGB", 3),
        ("RGB", Codec.PNG, "RGB", 3),
        ("RGB", Codec.WEBP, "RGB", 3),
        ("RGB", Codec.TIFF, "RGB", 3),
        ("RGB", Codec.BMP, "RGB", 3),
        ("RGBA", Codec.PNG, "RGBA", 4),
        ("RGBA", Codec.WEBP, "RGBA", 4),
        ("RGBA", Codec.TIFF, "RGBA", 4),
        ("P", Codec.PNG, "RGB", 3),
        ("P", Codec.TIFF, "RGB", 3),
        ("PA", Codec.TIFF, "RGBA", 4),
        ("LA", Codec.PNG, "RGBA", 4),
        ("LA", Codec.TIFF, "RGBA", 4),
        ("CMYK", Codec.JPEG, "RGB", 3),
        ("CMYK", Codec.TIFF, "RGB", 3),
    ],
)
def test_pil_decodes_modes(mode: str, codec: ImageEncoding.Codec, decoded_mode: str, channels: int) -> None:
    data = _encode(_image(mode), codec)
    _check_decoded(_decode(EncodedImage(data, codec)), data, decoded_mode, channels)


def test_pil_decodes_palette_images_to_palette_colors() -> None:
    image = _image("P")
    data = _encode(image, Codec.PNG)
    array = _check_decoded(_decode(EncodedImage(data, Codec.PNG)), data, "RGB", 3)
    palette = np.asarray(image.getpalette(), dtype=np.uint8).reshape(-1, 3)
    np.testing.assert_array_equal(array, palette[np.asarray(image)])


def test_pil_decodes_palette_images_with_transparency_to_rgba() -> None:
    image = _image("P")
    data = _encode(image, Codec.PNG, transparency=0)
    array = _check_decoded(_decode(EncodedImage(data, Codec.PNG)), data, "RGBA", 4)
    indices = np.asarray(image)
    assert (indices == 0).any() and (indices != 0).any()
    palette = np.asarray(image.getpalette(), dtype=np.uint8).reshape(-1, 3)
    np.testing.assert_array_equal(array[..., :3], palette[indices])
    np.testing.assert_array_equal(array[..., 3], np.where(indices == 0, 0, 255))


@pytest.mark.parametrize(
    "mode, codec, dtype",
    [
        ("I;16", Codec.PNG, "uint16"),
        ("I;16", Codec.TIFF, "uint16"),
        ("I;16B", Codec.TIFF, "uint16"),
        ("I", Codec.TIFF, "int32"),
        ("F", Codec.TIFF, "float32"),
    ],
)
def test_pil_decodes_single_band_images_of_more_than_8_bits(mode: str, codec: ImageEncoding.Codec, dtype: str) -> None:
    """16-bit images (e.g., of 16-bit cameras, or of image-encoded labels such as depth), 32-bit integer and float
    images decode to arrays [H, W, 1] of their dtype (in native byte order), and round-trip through PIL images"""
    rng = np.random.default_rng(5)
    if dtype == "float32":
        values = rng.normal(0, 1000, size=(4, 8)).astype(np.float32)
    elif dtype == "int32":
        values = rng.integers(-(2**31), 2**31 - 1, size=(4, 8), dtype=np.int64).astype(np.int32)
    else:
        values = rng.integers(0, 2**16, size=(4, 8), dtype=np.int64).astype(np.uint16)
    if mode == "I;16B":
        image = PILImage.frombytes(mode, (8, 4), values.astype(">u2").tobytes())
    else:
        image = PILImage.fromarray(values)
        if image.mode != mode:
            image = image.convert(mode)
    assert image.mode == mode
    data = _encode(image, codec)
    # (the mode PIL opens the image as: e.g., Pillow < 11 opens 16-bit PNG images as 32-bit integer images "I")
    opened_mode = PILImage.open(io.BytesIO(data)).mode
    expected_dtype = np.dtype({"I": "int32", "F": "float32"}.get(opened_mode, "uint16"))
    array = _decode(EncodedImage(data, codec))
    assert isinstance(array, np.ndarray)
    assert array.shape == (4, 8, 1)
    assert array.dtype == expected_dtype and array.dtype.isnative
    np.testing.assert_array_equal(array[..., 0], values)
    # (through decoded images: PIL images of the mode of the array's dtype, with the same values)
    pil_image = DecodedImage(array).to_pil_image()
    assert pil_image.mode == {"uint16": "I;16", "int32": "I", "float32": "F"}[expected_dtype.name]
    np.testing.assert_array_equal(np.asarray(pil_image).astype(dtype), values)


@pytest.mark.parametrize("mode", ["I;32", "I;32B"])
def test_pil_rejects_images_of_other_modes_of_more_than_8_bits(mode: str) -> None:
    """Images of other modes of more than 8 bits than the decoded ones raise ValueError (checked on the modes: PIL's
    codecs open e.g. 48-bit RGB images as 8-bit RGB images, and other modes are rare)"""

    class _Image:
        def __init__(self, mode: str) -> None:
            self.mode = mode

    with pytest.raises(ValueError, match="more than 8 bits"):
        PILImageDecoder._decoded_mode(cast(PILImage.Image, _Image(mode)))


def test_pil_decodes_rgbx_tiffs_to_rgb() -> None:
    # (Pillow < 11, of python 3.8, opens RGBX TIFFs as RGBX, later versions as RGB: both decode to the RGB bands)
    rgb = _image("RGB")
    rgbx = PILImage.merge("RGBX", (*rgb.split(), PILImage.new("L", rgb.size, 255)))
    data = _encode(rgbx, Codec.TIFF)
    array = _decode(EncodedImage(data, Codec.TIFF))
    assert isinstance(array, np.ndarray)
    assert array.shape == (rgb.height, rgb.width, 3)
    np.testing.assert_array_equal(array, np.asarray(rgb))


@pytest.mark.parametrize("mode, decoded_mode", [("RGBX", "RGB"), ("RGBa", "RGBA")])
def test_pil_decoded_modes_of_padded_and_premultiplied_images(mode: str, decoded_mode: str) -> None:
    # (independent of how the installed Pillow opens files: no codec writes RGBa images)
    assert PILImageDecoder._decoded_mode(PILImage.new(mode, (2, 1))) == decoded_mode


def test_pil_decodes_premultiplied_rgba_images_unpremultiplied(monkeypatch: pytest.MonkeyPatch) -> None:
    # (premultiplied RGBA images only come from decoders of some formats: open an in-memory image instead of a file)
    premultiplied = PILImage.frombytes("RGBa", (2, 1), bytes([100, 50, 20, 128, 10, 10, 10, 255]))
    monkeypatch.setattr(PILImage, "open", lambda *args, **kwargs: premultiplied)
    array = _decode(EncodedImage(b"", Codec.TIFF))
    assert isinstance(array, np.ndarray)
    np.testing.assert_array_equal(array, [[[199, 99, 39, 128], [10, 10, 10, 255]]])


def test_pil_rejects_images_of_other_color_spaces() -> None:
    data = _encode(PILImage.new("LAB", (8, 4)), Codec.TIFF)
    with pytest.raises(ValueError, match="Unsupported image mode 'LAB'"):
        _decode(EncodedImage(data, Codec.TIFF))
    for mode in ("HSV", "La"):
        with pytest.raises(ValueError, match=f"Unsupported image mode '{mode}'"):
            PILImageDecoder._decoded_mode(PILImage.new(mode, (2, 1)))


def test_pil_decode_images_order() -> None:
    images = [EncodedImage(_encode(_image("RGB", width=8 + i), Codec.PNG), Codec.PNG) for i in range(4)]
    decoder = PILImageDecoder()
    arrays = decoder.decode_images(images)
    assert len(arrays) == len(images)
    for array, image in zip(arrays, images):
        np.testing.assert_array_equal(np.asarray(array), np.asarray(_decode(image)))
    assert [np.asarray(array).shape[1] for array in arrays] == [8, 9, 10, 11]
    assert decoder.decode_images([]) == []


def test_image_decoder_protocol_members() -> None:
    """Image decoders decode lists of images only (single images decode as one-element lists)"""
    assert isinstance(PILImageDecoder(), ImageDecoder)
    assert not hasattr(PILImageDecoder, "decode")
    assert not hasattr(PILImageDecoder, "decode_batch")


def test_image_decoder_protocol_members_raise_not_implemented() -> None:
    """Explicit implementations of the protocol missing a member raise NotImplementedError (not return None)"""

    class _Incomplete(ImageDecoder):
        pass

    # (type checkers report the missing members of the class as abstract)
    decoder = _Incomplete()  # ty: ignore[abstract-class-instantiation]
    with pytest.raises(NotImplementedError):
        decoder.device
    with pytest.raises(NotImplementedError):
        decoder.supports(ImageEncoding(Codec.PNG))
    with pytest.raises(NotImplementedError):
        decoder.decode_images([])


def test_pil_supports_all_codecs() -> None:
    decoder = PILImageDecoder()
    assert decoder.device == Device.CPU
    for codec in Codec:
        assert decoder.supports(ImageEncoding(codec)), codec


def test_pil_decodes_with_the_codec_of_the_encoding() -> None:
    data = _encode(_image("RGB"), Codec.PNG)
    with pytest.raises(PILImage.UnidentifiedImageError):
        _decode(EncodedImage(data, Codec.JPEG))


def test_image_decoders_builtin_is_pil() -> None:
    assert "pil" in image_decoders.names
    assert isinstance(image_decoders.create("pil"), PILImageDecoder)
    builtin = image_decoders._builtin_decoders()
    assert len(builtin) == 1 and isinstance(builtin[0], PILImageDecoder)
    assert isinstance(builtin[0], ImageDecoder)
    assert image_decoders._builtin_decoders()[0] is builtin[0]
    assert image_decoders.resolve(ImageEncoding(Codec.PNG), builtin) is builtin[0]


def test_decoded_arrays_are_read_only_and_distinct() -> None:
    """The PIL decoder returns read-only arrays (PIL's buffers, without further copies), one per image (not shared)"""
    image = EncodedImage(_encode(_image("RGB"), Codec.PNG), Codec.PNG)
    decoder = PILImageDecoder()
    first, second = (np.asarray(array) for array in decoder.decode_images([image, image]))
    assert not first.flags.writeable and not second.flags.writeable
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, second)


def _decode(image: EncodedImage) -> DLPackArray:
    """Decodes an image with the PIL decoder (as a one-element list: image decoders decode lists of images)"""
    (array,) = PILImageDecoder().decode_images([image])
    return array
