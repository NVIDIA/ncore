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

"""Pluggable decoders of camera frame data.

Decoders are *instances* carrying their own options (e.g., an output resolution, a decoding device). Camera frame
reads (:meth:`~ncore.data.CameraSensorProtocol.get_frame_image` and its variants) decode with

1. the decoder passed to the call (``decoder=``), else
2. the process-wide default decoder (:func:`set_default_image_decoder`), else
3. the built-in default decoder (:class:`PILImageDecoder` for images).

Decoders return decoded images as arrays of shape ``[H, W, C]`` implementing the DLPack protocol (``__dlpack__`` /
``__dlpack_device__``, e.g., numpy arrays for decoders on the CPU, or GPU arrays), so that no array library beyond
numpy is required, and GPU-decoded images can be consumed without copies, e.g., via ``torch.from_dlpack()``. Camera
frame reads returning PIL images / numpy arrays require decoders on the CPU.

Decoder types are registered by name with :func:`register_image_decoder` (out-of-tree decoders register on import of
their module) and created with their options with :func:`create_image_decoder`.
"""

from __future__ import annotations

import threading

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence

import numpy as np
import PIL.Image as PILImage

from typing_extensions import runtime_checkable

from ncore.impl.data.types import EncodedImageData


#: A decoded image of shape ``[H, W, C]``: any array implementing the DLPack protocol (``__dlpack__`` /
#: ``__dlpack_device__``), e.g., a numpy array, or a GPU array of the decoding device
DLPackArray = Any


@dataclass(frozen=True)
class DecodeDevice:
    """The device a decoder runs on and returns its decoded images on"""

    kind: Literal["cpu", "cuda"]
    index: int = 0

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"

    def __str__(self) -> str:
        return "cpu" if self.is_cpu else f"{self.kind}:{self.index}"


#: The CPU decoding device
CPU_DEVICE = DecodeDevice("cpu")


@dataclass(frozen=True)
class ImageEncoding:
    """The encoding of the images of a camera (constant per camera)"""

    #: Image format (as stored with the frames, e.g., "jpeg", "png")
    format: str


@runtime_checkable
class ImageDecoder(Protocol):
    """A decoder of encoded images"""

    @property
    def device(self) -> DecodeDevice:
        """The device the decoder runs on and returns its decoded images on"""
        ...

    def supports(self, encoding: ImageEncoding) -> bool:
        """Signals if the decoder decodes images of the given encoding"""
        ...

    def decode(self, data: EncodedImageData) -> DLPackArray:
        """Decodes an image to an array of shape ``[H, W, C]``"""
        ...

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[DLPackArray]:
        """Decodes multiple images (decoders may decode batches more efficiently than single images)"""
        ...


class PILImageDecoder:
    """Decodes images with PIL on the CPU (the default image decoder)"""

    @property
    def device(self) -> DecodeDevice:
        return CPU_DEVICE

    def supports(self, encoding: ImageEncoding) -> bool:
        PILImage.init()
        return encoding.format.upper() in PILImage.OPEN

    def decode_image(self, data: EncodedImageData) -> PILImage.Image:
        """Decodes an image to a PIL image (avoids converting the decoded array back to a PIL image)"""
        return data.get_decoded_image()

    def decode(self, data: EncodedImageData) -> np.ndarray:
        return np.asarray(self.decode_image(data))

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[np.ndarray]:
        return [self.decode(d) for d in data]


_IMAGE_DECODER_FACTORIES: Dict[str, Callable[..., ImageDecoder]] = {}
_default_image_decoder: Optional[ImageDecoder] = None
_lock = threading.Lock()


def register_image_decoder(name: str, factory: Callable[..., ImageDecoder]) -> None:
    """Registers an image decoder type by name (raises ValueError for names registered to another factory).

    The factory creates decoder instances from the decoder's options (see :func:`create_image_decoder`), e.g., the
    decoder class itself.
    """
    with _lock:
        existing = _IMAGE_DECODER_FACTORIES.get(name)
        if existing is not None and existing is not factory:
            raise ValueError(f"Image decoder {name!r} is already registered to {existing!r}")
        _IMAGE_DECODER_FACTORIES[name] = factory


def create_image_decoder(name: str, **options: Any) -> ImageDecoder:
    """Creates an image decoder of a registered type with the given options (raises KeyError for unknown types)"""
    with _lock:
        factory = _IMAGE_DECODER_FACTORIES.get(name)
        if factory is None:
            raise KeyError(f"Unknown image decoder {name!r}, registered: {sorted(_IMAGE_DECODER_FACTORIES)}")
    return factory(**options)


def set_default_image_decoder(decoder: Optional[ImageDecoder]) -> None:
    """Sets the process-wide default image decoder (None: restores the built-in :class:`PILImageDecoder`)"""
    global _default_image_decoder
    _default_image_decoder = decoder


_BUILTIN_IMAGE_DECODER = PILImageDecoder()


def resolve_image_decoder(encoding: ImageEncoding, decoder: Optional[ImageDecoder] = None) -> ImageDecoder:
    """The decoder to decode images of the given encoding with: the given decoder, else the default decoder (raises
    LookupError if it doesn't support the encoding)"""
    resolved = decoder if decoder is not None else _default_image_decoder
    if resolved is None:
        resolved = _BUILTIN_IMAGE_DECODER
    if not resolved.supports(encoding):
        raise LookupError(f"Image decoder {resolved!r} doesn't support image format {encoding.format!r}")
    return resolved


def require_cpu_decoder(decoder: ImageDecoder) -> None:
    """Raises TypeError for decoders not decoding to the CPU (for reads returning PIL images / numpy arrays)"""
    if not decoder.device.is_cpu:
        raise TypeError(
            f"Decoder {decoder!r} decodes on {decoder.device}, but PIL images / numpy arrays require a CPU decoder "
            "(decode the encoded frame data with the decoder directly instead)"
        )


def to_pil_image(decoder: ImageDecoder, data: EncodedImageData) -> PILImage.Image:
    """Decodes an image to a PIL image with a CPU decoder"""
    if isinstance(decoder, PILImageDecoder):
        return decoder.decode_image(data)
    return PILImage.fromarray(to_numpy(decoder.decode(data)))


def to_numpy(array: DLPackArray) -> np.ndarray:
    """A decoded CPU image as numpy array (without copies if possible)"""
    if isinstance(array, np.ndarray):
        return array
    return np.from_dlpack(array) if _has_dlpack() else np.asarray(array)


def _has_dlpack() -> bool:
    # numpy < 1.22 (python 3.8) has no np.from_dlpack()
    return hasattr(np, "from_dlpack")


register_image_decoder("pil", PILImageDecoder)
