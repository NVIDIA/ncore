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

"""Native image channels to RGB (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

from typing import Any, TypeVar

from ncore.impl.data.types import DLPackArray


#: The array type of a conversion (its input's: numpy arrays convert to numpy arrays, tensors to tensors)
_Array = TypeVar("_Array", bound=DLPackArray)


class NativeToRgb:
    """Converts decoded images in their native channels ([H, W, C], :attr:`ImageForm.NATIVE`) to RGB [H, W, 3] uint8
    (:attr:`ImageForm.RGB8`), the counterpart of :class:`YuvToRgb` for images: uint8 RGB as it is, gray repeated to 3
    channels, gray with alpha (2 channels) / RGBA / RGBX without their last channel. Raises ValueError for other images
    (e.g., 16-bit or float images, CMYK: their RGB needs scaling / a colour model). Palette indices [H, W, 1] look like
    gray values: decoders of palette images raise for RGB8 instead of converting them (their RGB needs the palette).

    Works on numpy arrays and torch tensors (on their device), without copies where it can: RGB is returned as it is,
    RGBA / RGBX as a view. Gray images are repeated to a new array.

    .. code-block:: python

        rgb = NativeToRgb.convert(native)
    """

    @staticmethod
    def convert(array: _Array) -> _Array:
        """Returns the RGB [H, W, 3] uint8 image of a native image [H, W, C], of its array type (numpy array or torch
        tensor)"""
        # Indexing and dtypes of numpy arrays and torch tensors alike
        image: Any = array
        shape = tuple(int(size) for size in image.shape)
        if not str(image.dtype).endswith("uint8") or len(shape) != 3 or shape[-1] not in (1, 2, 3, 4):
            raise ValueError(f"Only uint8 images [H, W, 1 | 2 | 3 | 4] convert to RGB, got {image.dtype} {shape}")
        channels = shape[-1]
        if channels == 3:
            return image
        if channels == 4:
            return image[..., :3]
        # Gray (with alpha): luma repeated
        return image[..., [0, 0, 0]]
