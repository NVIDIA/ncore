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

"""Conversions of decoded camera images in CPU memory to numpy arrays / PIL images (used by
:class:`~ncore.data.camera_codecs.DecodedImage`)"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data.types import DLPackArray


if TYPE_CHECKING:
    import numpy.typing as npt  # (not available at runtime with the numpy versions of python 3.8)


#: The DLPack device type of the CPU (``kDLCPU`` of ``DLDeviceType``)
_DLPACK_CPU = 1

#: The numbers of channels C of the uint8 images convertible to PIL images (modes "L", "LA", "RGB", "RGBA")
_PIL_CHANNELS = (1, 2, 3, 4)

#: The PIL modes of single-band images of other dtypes than uint8 (images [H, W, 1]), by dtype
_PIL_SINGLE_BAND_MODES = {np.dtype(np.uint16): "I;16", np.dtype(np.int32): "I", np.dtype(np.float32): "F"}


def _require_cpu(image: DLPackArray, target: str) -> None:
    """Raises TypeError for arrays in the memory of other devices than the CPU"""
    if isinstance(image, np.ndarray):
        # (numpy arrays are in CPU memory; numpy < 1.22, of python 3.8, doesn't implement DLPack)
        return
    dlpack_device = getattr(image, "__dlpack_device__", None)
    if dlpack_device is None:
        raise TypeError(
            f"Only DLPack arrays convert to {target}, got {type(image).__name__} (which is not a DLPack array)"
        )
    device_type, device_index = dlpack_device()
    if device_type != _DLPACK_CPU:
        raise TypeError(
            f"Only arrays in CPU memory convert to {target}, got an array on DLPack device ({device_type}, "
            f"{device_index}) (consume arrays of other devices with their array library, e.g., torch.from_dlpack())"
        )


def _as_numpy(image: DLPackArray) -> np.ndarray:
    """Returns an array in CPU memory as numpy array, without copies where possible"""
    if isinstance(image, np.ndarray):
        return image
    # (numpy < 1.22, of python 3.8, has no np.from_dlpack(); the array libraries of python 3.8 implement the numpy
    # array interface instead)
    if hasattr(np, "from_dlpack"):
        return np.from_dlpack(image)
    return np.asarray(cast("npt.ArrayLike", image))


def _to_numpy(image: DLPackArray) -> np.ndarray:
    """Returns a decoded image in CPU memory as numpy array, without copies where possible (read-only for read-only
    images).

    Raises TypeError for arrays in the memory of other devices than the CPU (e.g., of GPU decoders): consume those with
    the array library of the device instead, e.g., via ``torch.from_dlpack()``.
    """
    _require_cpu(image, "numpy arrays")
    return _as_numpy(image)


def _to_pil_image(image: DLPackArray) -> PILImage.Image:
    """Returns a decoded image in CPU memory as PIL image: a uint8 array of shape ``[H, W, C]`` with C = 1 (mode "L"),
    2 ("LA"), 3 ("RGB") or 4 ("RGBA"), or an array of shape ``[H, W, 1]`` of uint16 (mode "I;16"), int32 ("I") or
    float32 ("F").

    Raises TypeError for arrays in the memory of other devices than the CPU (see :func:`_to_numpy`), and ValueError for
    other shapes or dtypes.
    """
    _require_cpu(image, "PIL images")
    array = _as_numpy(image)
    if array.dtype != np.uint8:
        mode = _PIL_SINGLE_BAND_MODES.get(array.dtype)
        if mode is None:
            raise ValueError(f"Only arrays of uint8, uint16, int32 or float32 convert to PIL images, got {array.dtype}")
        if array.ndim != 3 or array.shape[-1] != 1:
            raise ValueError(
                f"Only arrays of shape [H, W, 1] of {array.dtype} convert to PIL images, got {array.shape}"
            )
        pil_image = PILImage.fromarray(array[..., 0])
        if pil_image.mode != mode:
            # (e.g., Pillow versions inferring other modes for these dtypes)
            pil_image = pil_image.convert(mode)
        return pil_image
    if array.ndim != 3 or array.shape[-1] not in _PIL_CHANNELS:
        raise ValueError(
            f"Only arrays of shape [H, W, C] with C in {list(_PIL_CHANNELS)} convert to PIL images, got {array.shape}"
        )
    if array.shape[-1] == 2:
        # (grayscale with alpha, e.g., masks as stored: PIL doesn't infer "LA" from the shape)
        return PILImage.merge("LA", [PILImage.fromarray(np.ascontiguousarray(array[..., i])) for i in range(2)])
    # (PIL infers the mode from the shape: "L" for [H, W], "RGB" for [H, W, 3], "RGBA" for [H, W, 4])
    return PILImage.fromarray(array[..., 0] if array.shape[-1] == 1 else array)
