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

"""Decoded camera images (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, cast

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data.types import DLPackArray


if TYPE_CHECKING:
    from typing_extensions import CapsuleType


#: The DLPack device type of the CPU
_DLPACK_CPU = 1


class DecodedImage:
    """A decoded camera image: the array [H, W, C] returned by its decoder, in the decoder's device memory.

    Decoded images are DLPack arrays: consume them, e.g., via ``torch.from_dlpack(image)``, without copies (images
    shared with other reads, i.e., of video cameras, export a private copy, made once per image).
    """

    def __init__(self, array: DLPackArray) -> None:
        self._array = array
        # (shared with other reads, e.g., cached video images: DLPack consumers get a private copy, as they may write)
        self._shared = False
        # (the copy exported via DLPack: of shared arrays, or of read-only numpy arrays numpy < 2 can't export)
        self._writable: Optional[DLPackArray] = None

    @classmethod
    def _shared_image(cls, array: DLPackArray) -> DecodedImage:
        """An image of an array shared with other reads (e.g., cached): exported via a copy, read-only to numpy"""
        image = cls(array)
        image._shared = True
        return image

    def __repr__(self) -> str:
        return f"DecodedImage(shape={self.shape})"

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of the image, (H, W, C)"""
        return tuple(int(size) for size in cast(np.ndarray, self._array).shape)

    def __dlpack__(self, **kwargs: object) -> CapsuleType:
        """Exports the image as a DLPack capsule (a copy, made once, of images shared with other reads, and of
        read-only numpy arrays where numpy can't export them, e.g., numpy < 2)"""
        if self._writable is None and not self._shared:
            try:
                return self._array.__dlpack__(**kwargs)  # ty: ignore[invalid-argument-type]
            except BufferError:
                if not isinstance(self._array, np.ndarray) or self._array.flags.writeable:
                    raise
        if self._writable is None:
            self._writable = _copy(self._array)
        return self._writable.__dlpack__(**kwargs)  # ty: ignore[invalid-argument-type]

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Returns the DLPack device of the image"""
        if isinstance(self._array, np.ndarray):
            # (numpy < 1.22 has no __dlpack_device__)
            return (_DLPACK_CPU, 0)
        return self._array.__dlpack_device__()

    def to_numpy(self) -> np.ndarray:
        """Returns the image as numpy array [H, W, C] in CPU memory, without copies (read-only if the decoder's array
        is). Raises TypeError for images in the memory of other devices."""
        if isinstance(self._array, np.ndarray):
            return self._array
        device = self.__dlpack_device__()
        if device[0] != _DLPACK_CPU:
            raise TypeError(f"Only images in CPU memory convert to numpy, got DLPack device {device}")
        array = np.from_dlpack(self._array)
        if self._shared:
            array.flags.writeable = False  # (a view of the shared array)
        return array

    def as_rgb(self) -> DecodedImage:
        """Returns the camera image as RGB [H, W, 3] uint8: RGB images as they are (the usual case), grayscale repeated
        to 3 channels, RGBA without alpha; as an array of the image's library on its device. Raises ValueError
        otherwise. Not for masks or labels, which hold stored values."""
        array = cast(np.ndarray, self._array)
        shape = tuple(array.shape)
        if not str(array.dtype).endswith("uint8") or len(shape) != 3 or shape[-1] not in (1, 3, 4):
            raise ValueError(f"Only uint8 camera images [H, W, 1 | 3 | 4] convert to RGB, got {array.dtype} {self!r}")
        if shape[-1] == 3:
            return self
        # (indexing of numpy arrays and torch tensors alike: grayscale to a new array, RGBA to a view, shared like the
        # image)
        if shape[-1] == 1:
            return DecodedImage(cast(DLPackArray, array[..., [0, 0, 0]]))
        rgb = DecodedImage(cast(DLPackArray, array[..., :3]))
        rgb._shared = self._shared
        return rgb

    def to_pil_image(self) -> PILImage.Image:
        """Returns the image as PIL image (C = 1 as single-band image, e.g., mode "L" for uint8). Raises TypeError for
        images in the memory of other devices."""
        array = self.to_numpy()
        return PILImage.fromarray(array[..., 0] if array.shape[-1] == 1 else array)


def _copy(array: DLPackArray) -> DLPackArray:
    """A copy of an array on its device: numpy arrays via numpy, others via their ``clone()`` (torch) / ``copy()``"""
    if isinstance(array, np.ndarray):
        return np.array(array)
    copy = getattr(array, "clone", None) or getattr(array, "copy", None)
    if copy is None:
        raise TypeError(f"Can't copy decoded images of type {type(array).__name__}")
    return copy()
