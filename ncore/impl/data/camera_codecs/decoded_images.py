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

"""Decoded camera images (see :mod:`ncore.data.camera_codecs` for their documentation)"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Literal, Optional, Tuple, Union, cast

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data.camera_codecs.arrays import _DLPACK_CPU, _to_numpy, _to_pil_image
from ncore.impl.data.types import Device, DLPackArray


if TYPE_CHECKING:
    import torch

    from typing_extensions import CapsuleType


#: The device kinds of the DLPack device types of decoded images (``DLDeviceType`` of the DLPack specification)
_DLPACK_DEVICE_KINDS: Dict[int, Literal["cpu", "cuda"]] = {_DLPACK_CPU: "cpu", 2: "cuda"}

#: The numbers of channels C of decoded images convertible to RGB: grayscale, grayscale with alpha, RGB, RGBA
_RGB_CONVERTIBLE_CHANNELS = (1, 2, 3, 4)

#: The number of channels of RGB images
_RGB_CHANNELS = 3

#: The names of the uint8 dtypes of numpy arrays and torch tensors (the dtype of images convertible to RGB)
_UINT8_DTYPE_NAMES = ("uint8", "torch.uint8")


class DecodedImage:
    """A decoded camera image: a uint8 array of shape ``[H, W, C]`` (C = 1, 3 or 4 for grayscale, RGB and RGBA images)
    in the memory of the device of its decoder (single-band images of more than 8 bits: arrays of shape ``[H, W, 1]``
    of their dtype, e.g., uint16).

    Images are DLPack arrays (they implement ``__dlpack__`` / ``__dlpack_device__``, delegating to the decoded
    array), so any array library consumes them without copies, also in GPU memory, e.g., ``torch.from_dlpack(image)``.
    Images in CPU memory also convert to numpy arrays (:meth:`to_numpy`) and PIL images (:meth:`to_pil_image`).

    Images are returned by the decoded reads of cameras (e.g.,
    :meth:`~ncore.data.AnyCameraSensorProtocol.get_decoded_image`), wrapping the arrays decoded by their decoder.
    Decoders may return read-only arrays (e.g., the built-in PIL decoder, without copies): :meth:`to_numpy` then
    returns a read-only array (copy it to modify it). Read-only numpy arrays export via DLPack only with numpy >= 2
    (DLPack 1.0, which flags them read-only); with numpy < 2, every DLPack consumer gets a writable copy instead (made
    once per image). Consumers ignoring the read-only flag (e.g., torch) import images without copies as writable
    arrays: their in-place operations write into the image's buffer (private to the image).
    """

    def __init__(self, array: DLPackArray) -> None:
        """Wraps a decoded array (of a decoder) in CPU or CUDA memory.

        Raises TypeError for objects that aren't DLPack arrays or have no shape, and ValueError for arrays in the
        memory of other devices.
        """
        self._array = array
        self._device = self._device_of(array)
        self._shape = self._shape_of(array)
        # (the writable copy of a read-only array, made on demand for DLPack consumers, see __dlpack__)
        self._writable_array: Optional[np.ndarray] = None

    @staticmethod
    def _device_of(array: DLPackArray) -> Device:
        """The device holding an array in its memory"""
        if isinstance(array, np.ndarray):
            # (numpy arrays are in CPU memory; numpy < 1.22, of python 3.8, doesn't implement DLPack)
            return Device.CPU
        dlpack_device = getattr(array, "__dlpack_device__", None)
        if dlpack_device is None:
            raise TypeError(f"Decoded images are DLPack arrays, got {type(array).__name__} (not a DLPack array)")
        device_type, device_index = dlpack_device()
        kind = _DLPACK_DEVICE_KINDS.get(device_type)
        if kind is None:
            raise ValueError(
                f"Decoded images are in CPU or CUDA memory, got an array on DLPack device ({device_type}, "
                f"{device_index})"
            )
        return Device(kind, int(device_index))

    @staticmethod
    def _shape_of(array: DLPackArray) -> Tuple[int, ...]:
        """The shape of an array (checked when wrapping: a decoder returning arrays without shape fails at its read)"""
        shape = getattr(array, "shape", None)
        if shape is None:
            raise TypeError(f"The decoded array of type {type(array).__name__} has no shape")
        return tuple(int(size) for size in shape)

    def __repr__(self) -> str:
        return f"DecodedImage(shape={self.shape}, device={self.device})"

    @property
    def device(self) -> Device:
        """The device holding the image in its memory (the device of its decoder)"""
        return self._device

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of the image: ``(H, W, C)``"""
        return self._shape

    def __dlpack__(self, *, stream: Union[None, int] = None, **kwargs: object) -> CapsuleType:
        """Exports the image as a DLPack capsule (delegating to the decoded array, see
        :class:`~ncore.data.DLPackArray`).

        Read-only numpy arrays export as they are where numpy exports them (numpy >= 2: DLPack 1.0 flags them
        read-only), else as writable copies (made once per image): numpy < 2 can't export read-only arrays to any
        consumer.
        """
        # (kwargs forwards the keywords of newer DLPack versions, e.g., max_version and copy, to the decoded array)
        dlpack = getattr(self._array, "__dlpack__", None)
        if dlpack is None:
            # (numpy < 1.22, of python 3.8, doesn't implement DLPack: export via torch, sharing the array's memory, of
            # a writable copy of read-only arrays: torch tensors are writable)
            from torch.utils.dlpack import to_dlpack

            if isinstance(self._array, np.ndarray) and not self._array.flags.writeable:
                import torch

                return to_dlpack(torch.from_numpy(self._writable()))
            return to_dlpack(self._torch_tensor())
        try:
            return cast(Callable[..., "CapsuleType"], dlpack)(stream=stream, **kwargs)
        except BufferError:
            # (numpy < 2 doesn't export read-only arrays, and numpy >= 2 not to consumers of DLPack versions before
            # 1.0, which can't flag them read-only)
            if not isinstance(self._array, np.ndarray) or self._array.flags.writeable:
                raise
            return cast(Callable[..., "CapsuleType"], self._writable().__dlpack__)(stream=stream, **kwargs)

    def _writable(self) -> np.ndarray:
        """A writable copy of the image's read-only numpy array (made once, kept with the image)"""
        if self._writable_array is None:
            self._writable_array = np.array(cast(np.ndarray, self._array))
        return self._writable_array

    def __dlpack_device__(self) -> Tuple[int, int]:
        """Returns the DLPack device of the image (see :class:`~ncore.data.DLPackArray`)"""
        if isinstance(self._array, np.ndarray) and not hasattr(self._array, "__dlpack_device__"):
            return (_DLPACK_CPU, 0)
        return self._array.__dlpack_device__()

    def to_numpy(self) -> np.ndarray:
        """Returns the image in CPU memory as numpy array of shape ``[H, W, C]``, without copies where possible: the
        decoded array (read-only if the decoder returned a read-only array, e.g., the built-in PIL decoder; copy it to
        modify it, e.g., ``image.to_numpy().copy()``).

        Raises TypeError for images in the memory of other devices than the CPU (e.g., of GPU decoders): consume those
        with the array library of the device instead, e.g., via ``torch.from_dlpack(image)``.
        """
        return _to_numpy(self._array)

    def to_pil_image(self) -> PILImage.Image:
        """Returns the image in CPU memory as PIL image: mode "L" for C = 1, "LA" for C = 2, "RGB" for C = 3, "RGBA"
        for C = 4 (uint8 images), and "I;16" / "I" / "F" for single-band uint16 / int32 / float32 images.

        Raises TypeError for images in the memory of other devices than the CPU (see :meth:`to_numpy`).
        """
        return _to_pil_image(self._array)

    def to_rgb(self) -> DecodedImage:
        """Returns the image as RGB image of shape ``[H, W, 3]`` on the image's device: grayscale images broadcast to 3
        channels (new arrays), grayscale images with alpha (C = 2, e.g., masks as stored) as their gray values broadcast
        to 3 channels without their alpha channel (new arrays), RGBA images without their alpha channel (new arrays),
        RGB images unchanged (the image itself, sharing its array).

        Converts numpy arrays with numpy, arrays of other libraries with torch (on the device of the image, without
        copies to the CPU). Raises ValueError for images of other shapes than ``[H, W, C]`` with C in {1, 2, 3, 4}, and
        for single-band images of other dtypes than uint8 (e.g., 16-bit images: their values don't map to RGB colors
        without a choice of scaling).
        """
        shape = self.shape
        if len(shape) != 3 or shape[-1] not in _RGB_CONVERTIBLE_CHANNELS:
            raise ValueError(
                f"Only images of shape [H, W, C] with C in {list(_RGB_CONVERTIBLE_CHANNELS)} convert to RGB, "
                f"got {shape}"
            )
        channels = shape[-1]
        if channels == _RGB_CHANNELS:
            return self
        dtype = self._array.dtype if isinstance(self._array, np.ndarray) else self._torch_tensor().dtype
        if str(dtype) not in _UINT8_DTYPE_NAMES:
            raise ValueError(
                f"Only uint8 images convert to RGB, got an image of {dtype} (scale it to uint8 with the scaling of its "
                "values)"
            )
        if isinstance(self._array, np.ndarray):
            array = self._array
            if channels <= 2:
                # (grayscale, with alpha: the gray values)
                return DecodedImage(np.repeat(array[..., :1], _RGB_CHANNELS, axis=-1))
            return DecodedImage(np.ascontiguousarray(array[..., :_RGB_CHANNELS]))
        tensor = self._torch_tensor()
        if channels <= 2:
            return DecodedImage(tensor[..., :1].expand(-1, -1, _RGB_CHANNELS).contiguous())
        return DecodedImage(tensor[..., :_RGB_CHANNELS].contiguous())

    def _torch_tensor(self) -> torch.Tensor:
        """The image as torch tensor on its device, sharing its memory (torch is imported on use only)"""
        import torch

        if isinstance(self._array, torch.Tensor):
            return self._array
        if isinstance(self._array, np.ndarray):
            return torch.from_numpy(self._array)
        return torch.from_dlpack(cast("torch.Tensor", self._array))
