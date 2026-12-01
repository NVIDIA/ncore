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

"""Registries of the decoders of camera frames (see :mod:`ncore.data.frame_codecs` for their documentation)"""

from __future__ import annotations

import importlib
import threading

from typing import TYPE_CHECKING, Callable, Dict, Generic, List, Mapping, Optional, Protocol, TypeVar, cast

import numpy as np

from ncore.impl.data.types import Device, DLPackArray


if TYPE_CHECKING:
    import numpy.typing as npt  # (not available at runtime with the numpy versions of python 3.8)


EncodingT_contra = TypeVar("EncodingT_contra", contravariant=True)


class _Decoder(Protocol[EncodingT_contra]):
    """A decoder of any frame type (of frames of an encoding type)"""

    @property
    def device(self) -> Device: ...

    def supports(self, encoding: EncodingT_contra, /) -> bool: ...


#: The decoders of a registry, the encodings of their frames
DecoderT = TypeVar("DecoderT")
EncodingT = TypeVar("EncodingT")


class DecoderRegistry(Generic[DecoderT, EncodingT]):
    """The registry of the decoder types of a frame type, and its process-wide default decoder.

    Decoder types are registered by name (:meth:`register`, e.g., by out-of-tree decoders on import of their module)
    and created with their options (:meth:`create`). Frames are decoded with the decoder passed to a read, else the
    process-wide default decoder (:meth:`set_default`), else the built-in decoder (see :meth:`resolve`).

    Args:
        kind: The frame type of the decoders (e.g., "image"), for messages
        builtin: The name of the built-in decoder type (created on first use, without options)
        builtin_modules: Modules registering decoder types of optional dependencies, by name (imported on first use,
            e.g., of the built-in decoder)
        builtin_hint: How to make the built-in decoder available if its module can't be imported (for messages)
    """

    def __init__(
        self,
        kind: str,
        builtin: str,
        *,
        builtin_modules: Optional[Mapping[str, str]] = None,
        builtin_hint: str = "",
    ) -> None:
        self._kind = kind
        self._builtin = builtin
        self._builtin_modules: Dict[str, str] = dict(builtin_modules or {})
        self._builtin_hint = builtin_hint
        self._factories: Dict[str, Callable[..., DecoderT]] = {}
        self._default: Optional[DecoderT] = None
        self._builtin_instance: Optional[DecoderT] = None
        self._lock = threading.Lock()

    def register(self, name: str, factory: Callable[..., DecoderT]) -> None:
        """Registers a decoder type by name: its factory creating decoders from their options (e.g., the decoder class
        itself); raises ValueError for names registered to another factory"""
        with self._lock:
            existing = self._factories.get(name)
            if existing is not None and existing is not factory:
                raise ValueError(f"The {self._kind} decoder {name!r} is already registered to {existing!r}")
            self._factories[name] = factory

    @property
    def names(self) -> List[str]:
        """Returns the names of the registered decoder types"""
        with self._lock:
            return sorted(self._factories)

    def create(self, name: str, **options: object) -> DecoderT:
        """Creates a decoder of a registered type with the given options (raises KeyError for unknown types, and for
        decoder types of optional dependencies which are not installed)"""
        if name not in self._factories and (module := self._builtin_modules.get(name)) is not None:
            try:
                # (an optional dependency: imported on use, the core library doesn't depend on it)
                importlib.import_module(module)
            except ImportError as error:
                raise KeyError(
                    f"The {self._kind} decoder {name!r} is not installed ({self._builtin_hint}): {error}"
                ) from error
        with self._lock:
            factory = self._factories.get(name)
            if factory is None:
                raise KeyError(f"Unknown {self._kind} decoder {name!r}, registered: {sorted(self._factories)}")
        return factory(**options)

    def set_default(self, decoder: Optional[DecoderT]) -> None:
        """Sets the process-wide default decoder (None: restores the built-in decoder)"""
        self._default = decoder

    def _builtin_decoder(self) -> Optional[DecoderT]:
        """Returns the built-in decoder, if available (created on first use)"""
        if self._builtin_instance is None:
            try:
                self._builtin_instance = self.create(self._builtin)
            except KeyError:
                return None
        return self._builtin_instance

    def resolve(
        self, encoding: EncodingT, decoder: Optional[DecoderT] = None, *, require_cpu: bool = False
    ) -> DecoderT:
        """Returns the decoder to decode frames of the given encoding with: the given decoder, else the default
        decoder, else the built-in decoder.

        Raises LookupError if no decoder is available, or if it doesn't support the encoding, and TypeError for
        decoders not decoding to the CPU if required (for reads returning PIL images / numpy arrays).
        """
        resolved_decoder = decoder if decoder is not None else self._default
        if resolved_decoder is None:
            resolved_decoder = self._builtin_decoder()
        if resolved_decoder is None:
            raise LookupError(
                f"No {self._kind} decoder available: install the built-in {self._kind} decoder "
                f"({self._builtin_hint}), or configure a {self._kind} decoder (decoder=..., or set_default())"
            )
        # (decoders are of the structural type of their frame type's decoder protocol)
        resolved = cast("_Decoder[EncodingT]", resolved_decoder)
        if not resolved.supports(encoding):
            raise LookupError(f"The {self._kind} decoder {resolved!r} doesn't support {encoding}")
        if require_cpu and not resolved.device.is_cpu:
            raise TypeError(
                f"The {self._kind} decoder {resolved!r} decodes on {resolved.device}, but PIL images / numpy arrays "
                "require a decoder decoding to the CPU (decode the encoded frames with the decoder directly instead)"
            )
        return resolved_decoder


def _to_numpy(array: DLPackArray) -> np.ndarray:
    """Returns a decoded CPU array as numpy array (without copies if possible)"""
    if isinstance(array, np.ndarray):
        return array
    # (numpy < 1.22, of python 3.8, has no np.from_dlpack())
    return np.from_dlpack(array) if hasattr(np, "from_dlpack") else np.asarray(cast("npt.ArrayLike", array))
