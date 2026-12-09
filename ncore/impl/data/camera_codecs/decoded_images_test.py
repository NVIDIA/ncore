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

import os

from typing import TYPE_CHECKING, Callable, Tuple

import numpy as np
import PIL.Image as PILImage
import pytest
import torch

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.types import Device, DLPackArray


if TYPE_CHECKING:
    from typing_extensions import CapsuleType


class _GpuArray:
    """A DLPack array in (fake) CUDA memory"""

    shape = (4, 5, 3)

    def __dlpack__(self, *, stream: None = None) -> CapsuleType:
        raise AssertionError("arrays on other devices than the CPU must not be exported")

    def __dlpack_device__(self) -> Tuple[int, int]:
        return (2, 1)  # kDLCUDA, device 1


def _array(channels: int) -> np.ndarray:
    return np.arange(4 * 5 * channels, dtype=np.uint8).reshape(4, 5, channels)


#: The array libraries of the decoded arrays wrapped by the images in the tests (CPU memory)
_MAKERS: Tuple[Callable[[np.ndarray], DLPackArray], ...] = (lambda a: a, torch.from_numpy)
_MAKER_IDS = ["numpy", "torch"]


def _gpu_tests_disabled() -> bool:
    return os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE") or not torch.cuda.is_available()


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_image_properties(make: Callable[[np.ndarray], DLPackArray]) -> None:
    image = DecodedImage(make(_array(3)))
    assert image.device == Device.CPU
    assert image.shape == (4, 5, 3)
    assert all(type(size) is int for size in image.shape)
    assert repr(image) == "DecodedImage(shape=(4, 5, 3), device=cpu)"


def test_gpu_image_properties() -> None:
    image = DecodedImage(_GpuArray())
    assert image.device == Device("cuda", 1)
    assert image.shape == (4, 5, 3)
    assert image.__dlpack_device__() == (2, 1)


def test_images_reject_non_dlpack_objects() -> None:
    with pytest.raises(TypeError, match="not a DLPack array"):
        DecodedImage([[1, 2], [3, 4]])  # ty: ignore[invalid-argument-type]


def test_images_reject_arrays_without_shape() -> None:
    """Arrays without a shape fail at the read decoding them, not at a later use of the image"""

    class _ShapelessArray:
        def __dlpack__(self, *, stream: None = None) -> CapsuleType:
            raise NotImplementedError

        def __dlpack_device__(self) -> Tuple[int, int]:
            return (1, 0)  # kDLCPU

    with pytest.raises(TypeError, match="_ShapelessArray has no shape"):
        DecodedImage(_ShapelessArray())


def test_images_reject_unsupported_dlpack_devices() -> None:
    class _VulkanArray(_GpuArray):
        def __dlpack_device__(self) -> Tuple[int, int]:
            return (7, 0)  # kDLVulkan

    with pytest.raises(ValueError, match=r"DLPack device \(7, 0\)"):
        DecodedImage(_VulkanArray())


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_torch_from_dlpack(make: Callable[[np.ndarray], DLPackArray]) -> None:
    expected = _array(3)
    tensor = torch.from_dlpack(DecodedImage(make(expected.copy())))
    assert tensor.device == torch.device("cpu")
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_dlpack_shares_memory() -> None:
    """Images are consumed without copies"""
    array = _array(3)
    tensor = torch.from_dlpack(DecodedImage(array))
    tensor[0, 0, 0] = 200
    assert array[0, 0, 0] == 200


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_to_numpy(make: Callable[[np.ndarray], DLPackArray]) -> None:
    expected = _array(3)
    array = DecodedImage(make(expected.copy())).to_numpy()
    assert isinstance(array, np.ndarray)
    assert array.shape == (4, 5, 3)
    np.testing.assert_array_equal(array, expected)


def test_to_numpy_of_numpy_images_is_the_array() -> None:
    array = _array(3)
    assert DecodedImage(array).to_numpy() is array


@pytest.mark.parametrize("channels, mode", [(1, "L"), (3, "RGB"), (4, "RGBA")])
@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_to_pil_image(make: Callable[[np.ndarray], DLPackArray], channels: int, mode: str) -> None:
    expected = _array(channels)
    image = DecodedImage(make(expected.copy())).to_pil_image()
    assert isinstance(image, PILImage.Image)
    assert image.mode == mode
    assert image.size == (5, 4)
    np.testing.assert_array_equal(np.asarray(image).reshape(expected.shape), expected)


@pytest.mark.parametrize("shape", [(4, 5, 5), (4, 5)])
def test_to_pil_image_rejects_other_shapes(shape: Tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"\[H, W, C\]"):
        DecodedImage(np.zeros(shape, dtype=np.uint8)).to_pil_image()


def test_to_pil_image_rejects_other_dtypes() -> None:
    with pytest.raises(ValueError, match=r"\[H, W, 1\] of float32"):
        DecodedImage(np.zeros((4, 5, 3), dtype=np.float32)).to_pil_image()


def test_gpu_images_dont_convert_to_cpu_types() -> None:
    image = DecodedImage(_GpuArray())
    with pytest.raises(TypeError, match=r"CPU memory.*\(2, 1\)"):
        image.to_numpy()
    with pytest.raises(TypeError, match=r"CPU memory.*\(2, 1\)"):
        image.to_pil_image()


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_to_rgb(make: Callable[[np.ndarray], DLPackArray]) -> None:
    gray, rgb, rgba = _array(1), _array(3), _array(4)

    # (grayscale: broadcast to 3 channels)
    image = DecodedImage(make(gray.copy())).to_rgb()
    assert isinstance(image, DecodedImage)
    assert image.shape == (4, 5, 3)
    assert image.device == Device.CPU
    np.testing.assert_array_equal(image.to_numpy(), np.concatenate([gray, gray, gray], axis=-1))

    # (alpha dropped)
    image = DecodedImage(make(rgba.copy())).to_rgb()
    assert image.shape == (4, 5, 3)
    np.testing.assert_array_equal(image.to_numpy(), rgba[..., :3])

    # (RGB unchanged)
    rgb_image = DecodedImage(make(rgb.copy()))
    image = rgb_image.to_rgb()
    assert image.shape == (4, 5, 3)
    np.testing.assert_array_equal(image.to_numpy(), rgb)


def test_to_rgb_keeps_the_array_library() -> None:
    """Images convert to RGB with the array library of their array: numpy arrays with numpy, others with torch (on the
    device of the image)"""
    numpy_image = DecodedImage(_array(1)).to_rgb()
    assert isinstance(numpy_image._array, np.ndarray)
    torch_image = DecodedImage(torch.from_numpy(_array(1))).to_rgb()
    assert isinstance(torch_image._array, torch.Tensor)


def test_to_rgb_images_are_owned_by_the_caller() -> None:
    """Grayscale images broadcast to new (writable) arrays"""
    gray = _array(1)
    image = DecodedImage(gray).to_rgb().to_numpy()
    image[0, 0, :] = 255
    assert gray[0, 0, 0] == 0


@pytest.mark.parametrize("shape", [(4, 5, 5), (4, 5)])
@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_to_rgb_rejects_other_shapes(make: Callable[[np.ndarray], DLPackArray], shape: Tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"\[H, W, C\]"):
        DecodedImage(make(np.zeros(shape, dtype=np.uint8))).to_rgb()


@pytest.mark.skipif(_gpu_tests_disabled(), reason="GPU tests disabled via NCORE_NO_GPU_TESTS (or no GPU)")
def test_to_rgb_of_gpu_images_stays_on_the_gpu() -> None:
    rgba = _array(4)
    image = DecodedImage(torch.from_numpy(rgba.copy()).cuda()).to_rgb()
    assert image.device == Device("cuda", 0)
    tensor = torch.from_dlpack(image)
    assert tensor.is_cuda
    np.testing.assert_array_equal(tensor.cpu().numpy(), rgba[..., :3])
    with pytest.raises(TypeError, match="CPU memory"):
        image.to_numpy()


def _read_only(channels: int) -> np.ndarray:
    array = _array(channels)
    array.flags.writeable = False
    return array


def test_read_only_images_import_into_torch() -> None:
    """Read-only arrays (e.g., of the PIL decoder) import into torch: without copies via DLPack 1.0 (which flags them
    read-only), else as writable copies"""
    expected = _read_only(3)
    tensor = torch.from_dlpack(DecodedImage(expected))
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_read_only_images_export_copies_to_legacy_dlpack_consumers() -> None:
    """Consumers of DLPack versions before 1.0 (calling __dlpack__ without max_version, e.g., numpy < 2 and older torch
    versions) can't import read-only arrays: they get a writable copy, made once per image"""
    from torch.utils.dlpack import from_dlpack

    expected = _read_only(3)
    image = DecodedImage(expected)
    first = from_dlpack(image.__dlpack__())
    np.testing.assert_array_equal(first.numpy(), expected)
    first[0, 0, 0] = 200
    assert expected[0, 0, 0] == 0
    # (the same copy for further consumers)
    assert from_dlpack(image.__dlpack__()).data_ptr() == first.data_ptr()
    # (writable arrays export as they are)
    writable = _array(3)
    assert from_dlpack(DecodedImage(writable).__dlpack__()).data_ptr() == writable.ctypes.data


@pytest.mark.skipif(not np.lib.NumpyVersion(np.__version__) >= "2.1.0", reason="DLPack 1.0 export of numpy >= 2.1")
def test_read_only_images_export_without_copies_to_dlpack_1_consumers() -> None:
    image = DecodedImage(_read_only(3))
    image.__dlpack__(max_version=(1, 0))
    assert image._writable_array is None


def test_to_numpy_of_read_only_images_is_read_only() -> None:
    array = _read_only(3)
    assert DecodedImage(array).to_numpy() is array


@pytest.mark.parametrize("dtype, mode", [(np.uint16, "I;16"), (np.int32, "I"), (np.float32, "F")])
def test_to_pil_image_of_single_band_images_of_more_than_8_bits(dtype: type, mode: str) -> None:
    values = (np.arange(4 * 5).reshape(4, 5, 1) * 1_000).astype(dtype)
    image = DecodedImage(values).to_pil_image()
    assert image.mode == mode
    np.testing.assert_array_equal(np.asarray(image).astype(dtype), values[..., 0])
    with pytest.raises(ValueError, match=r"\[H, W, 1\]"):
        DecodedImage(np.zeros((4, 5, 3), dtype=dtype)).to_pil_image()


def test_to_pil_image_rejects_images_of_unsupported_dtypes() -> None:
    with pytest.raises(ValueError, match="uint8, uint16, int32 or float32"):
        DecodedImage(np.zeros((4, 5, 1), dtype=np.float64)).to_pil_image()


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_to_rgb_rejects_images_of_more_than_8_bits(make: Callable[[np.ndarray], DLPackArray]) -> None:
    """Single-band images of other dtypes than uint8 don't convert to RGB (their values need a choice of scaling)"""
    with pytest.raises(ValueError, match="Only uint8 images convert to RGB"):
        DecodedImage(make(np.zeros((4, 5, 1), dtype=np.int32))).to_rgb()


@pytest.mark.parametrize("make", _MAKERS, ids=_MAKER_IDS)
def test_grayscale_with_alpha_images(make: Callable[[np.ndarray], DLPackArray]) -> None:
    """Images of C = 2 (grayscale with alpha, e.g., masks as stored) convert to PIL images of mode "LA", and to RGB as
    their gray values broadcast to 3 channels (alpha dropped)"""
    la = _array(2)
    image = DecodedImage(make(la.copy())).to_pil_image()
    assert image.mode == "LA"
    np.testing.assert_array_equal(np.asarray(image), la)
    rgb = DecodedImage(make(la.copy())).to_rgb()
    assert rgb.shape == (4, 5, 3)
    np.testing.assert_array_equal(rgb.to_numpy(), np.repeat(la[..., :1], 3, axis=-1))
