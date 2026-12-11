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

from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

from ncore.impl.data.types import DLPackArray


if TYPE_CHECKING:
    import PIL.Image as PILImage

    from typing_extensions import CapsuleType


class DecodedImage:
    """A decoded camera image: the array [H, W, C] returned by its decoder, in the decoder's device memory.

    Decoded images are DLPack arrays: consume them without copies, e.g., via ``torch.from_dlpack(image)``.
    """

    #: The DLPack device type of the CPU
    _DLPACK_CPU = 1
    #: numpy exports read-only arrays via DLPack from numpy 2 on, to consumers of DLPack 1.0 or newer only
    _NUMPY_EXPORTS_READ_ONLY = np.lib.NumpyVersion(np.__version__) >= "2.0.0"

    def __init__(self, array: DLPackArray) -> None:
        self._array = array
        # A writable copy of a read-only numpy array, for DLPack consumers with numpy < 2
        self._writable: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        return f"DecodedImage(shape={self.shape})"

    @property
    def shape(self) -> Tuple[int, ...]:
        """Returns the shape of the image, (H, W, C)"""
        return tuple(int(size) for size in self._array.shape)

    def __dlpack__(self, **kwargs: Any) -> CapsuleType:
        """Exports the image as a DLPack capsule (read-only numpy arrays as a writable copy, made once, where numpy
        can't export them: numpy < 2, or consumers of DLPack < 1.0)"""
        # The keywords of the consumer's DLPack version, passed on as given (the protocol states DLPack 0.x's only)
        array: Any = self._array
        if isinstance(array, np.ndarray) and not array.flags.writeable and not self._exports_read_only(kwargs):
            if self._writable is None:
                self._writable = array.copy()
            array = self._writable
        return array.__dlpack__(**kwargs)

    @staticmethod
    def _exports_read_only(kwargs: Dict[str, Any]) -> bool:
        """Whether numpy exports read-only arrays to a consumer passing these keywords"""
        max_version = kwargs.get("max_version")
        return DecodedImage._NUMPY_EXPORTS_READ_ONLY and max_version is not None and max_version[0] >= 1

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Returns the DLPack device of the image"""
        if isinstance(self._array, np.ndarray):
            # numpy < 1.22 has no __dlpack_device__
            return (DecodedImage._DLPACK_CPU, 0)
        return self._array.__dlpack_device__()

    def to_numpy(self) -> np.ndarray:
        """Returns the image as numpy array [H, W, C] in CPU memory, without copies (read-only if the decoder's array
        is). Raises TypeError for images in the memory of other devices."""
        if isinstance(self._array, np.ndarray):
            return self._array
        device = self.__dlpack_device__()
        if device[0] != DecodedImage._DLPACK_CPU:
            raise TypeError(f"Only images in CPU memory convert to numpy, got DLPack device {device}")
        return np.from_dlpack(self._array)

    def as_rgb(self) -> DecodedImage:
        """Returns the camera image as RGB [H, W, 3] uint8: RGB images as they are (the usual case), grayscale repeated
        to 3 channels, RGBA without alpha; as an array of the image's library on its device. Raises ValueError
        otherwise. Not for masks or labels, which hold stored values."""
        # Indexing and dtypes of numpy arrays and torch tensors alike
        array: Any = self._array
        shape = self.shape
        if not str(array.dtype).endswith("uint8") or len(shape) != 3 or shape[-1] not in (1, 3, 4):
            raise ValueError(f"Only uint8 camera images [H, W, 1 | 3 | 4] convert to RGB, got {array.dtype} {self!r}")
        if shape[-1] == 3:
            return self
        # Grayscale to a new array, RGBA to a view
        return DecodedImage(array[..., [0, 0, 0]] if shape[-1] == 1 else array[..., :3])

    def to_pil_image(self) -> PILImage.Image:
        """Returns the image as PIL image (C = 1 as single-band image, e.g., mode "L" for uint8). Raises TypeError for
        images in the memory of other devices."""
        array = self.to_numpy()
        import PIL.Image as PILImage  # Pillow is imported on use

        return PILImage.fromarray(array[..., 0] if array.shape[-1] == 1 else array)
