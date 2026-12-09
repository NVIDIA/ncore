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

"""Registries of the decoders of camera images (see :mod:`ncore.data.camera_codecs` for their documentation)"""

from __future__ import annotations

import importlib
import threading

from typing import Callable, Dict, Generic, List, Literal, Mapping, Optional, Protocol, Sequence, Tuple, TypeVar, cast


EncodingT_contra = TypeVar("EncodingT_contra", contravariant=True)


class _Decoder(Protocol[EncodingT_contra]):
    """The part of the decoder protocols of all camera kinds the registries use"""

    def supports(self, encoding: EncodingT_contra, /) -> bool:
        raise NotImplementedError


DecoderT = TypeVar("DecoderT")
EncodingT = TypeVar("EncodingT")


class _MissingBuiltinDecoders(Tuple[DecoderT, ...]):
    """No built-in decoders, because the built-in decoder type is not available (e.g., an optional dependency which is
    not installed): an empty sequence carrying the reason, so resolving with it names how to install the decoder"""

    #: Why the built-in decoder type is not available
    error: KeyError

    def __new__(cls, error: KeyError) -> _MissingBuiltinDecoders[DecoderT]:
        missing = super().__new__(cls)
        missing.error = error
        return missing


_KINDS = ("image", "video")


class DecoderRegistry(Generic[DecoderT, EncodingT]):
    """The registry of the decoder types of a camera kind, by name.

    Decoder types are registered by name (:meth:`register`, e.g., by out-of-tree decoders on import of their module)
    and created with their options (:meth:`create`). Which decoders decode the images of a read is configured per read
    (``decoders=``) and process-wide (:func:`~ncore.data.camera_codecs.set_default_decoders`), not by the registry.

    Args:
        kind: The camera kind of the decoders, for messages
        builtin: The name of the built-in decoder type (created on first use, without options)
        builtin_modules: Modules registering the decoder types of optional dependencies, by name (imported on first
            use, so the core library doesn't depend on them)
        builtin_hint: How to make the built-in decoder available if its module can't be imported, for messages
    """

    def __init__(
        self,
        kind: Literal["image", "video"],
        builtin: str,
        *,
        builtin_modules: Optional[Mapping[str, str]] = None,
        builtin_hint: str = "",
    ) -> None:
        if kind not in _KINDS:
            raise ValueError(f"Unsupported decoder kind {kind!r} (supported: {', '.join(map(repr, _KINDS))})")
        self._kind = kind
        self._builtin = builtin
        self._builtin_modules: Dict[str, str] = dict(builtin_modules or {})
        self._builtin_hint = builtin_hint
        self._factories: Dict[str, Callable[..., DecoderT]] = {}
        self._builtin_instance: Optional[DecoderT] = None
        # (the built-in decoders if the built-in decoder type wasn't available: cached until a decoder type is
        # registered, so reads don't retry the failed import of an optional dependency each time)
        self._missing_builtin: Optional[_MissingBuiltinDecoders[DecoderT]] = None
        self._lock = threading.Lock()
        # (a separate lock: creating the built-in decoder may register decoder types, e.g., on import of its module)
        self._builtin_lock = threading.Lock()

    def register(self, name: str, factory: Callable[..., DecoderT]) -> None:
        """Registers a decoder type by name: its factory creating decoders from their options (e.g., the decoder class
        itself). Raises ValueError for names registered to another factory."""
        with self._lock:
            existing = self._factories.get(name)
            if existing is not None and existing is not factory:
                raise ValueError(f"The {self._kind} decoder {name!r} is already registered to {existing!r}")
            self._factories[name] = factory
            # (the built-in decoder type may be available now)
            self._missing_builtin = None

    @property
    def names(self) -> List[str]:
        """Returns the names of the registered decoder types"""
        with self._lock:
            return sorted(self._factories)

    def create(self, name: str, **options: object) -> DecoderT:
        """Creates a decoder of a registered type with the given options.

        Raises KeyError for unknown decoder types, and for decoder types of optional dependencies which are not
        installed.
        """
        return self._factory(name)(**options)

    def _hint(self) -> str:
        """Returns the hint how to make the built-in decoder available, for messages (empty without a hint)"""
        return f" ({self._builtin_hint})" if self._builtin_hint else ""

    def _factory(self, name: str) -> Callable[..., DecoderT]:
        """Returns the factory of a registered decoder type, importing the module of decoder types of optional
        dependencies on first use.

        Raises KeyError for unknown decoder types, and for decoder types of optional dependencies which are not
        installed (chained to the import error).
        """
        module = self._builtin_modules.get(name)
        if module is not None and name not in self._factories:
            try:
                importlib.import_module(module)
            except ImportError as error:
                raise KeyError(f"The {self._kind} decoder {name!r} is not installed{self._hint()}: {error}") from error
        with self._lock:
            factory = self._factories.get(name)
            if factory is None:
                raise KeyError(f"Unknown {self._kind} decoder {name!r}, registered: {sorted(self._factories)}")
            return factory

    def _builtin_decoders(self) -> Sequence[DecoderT]:
        """Returns the built-in decoders of the kind: the built-in decoder, created on first use (once, also by
        concurrent first uses), or none if its decoder type is not available (e.g., an optional dependency which is
        not installed; :meth:`resolve` then names the cause). An unavailable decoder type is retried only after a
        decoder type was registered. Errors of creating the built-in decoder propagate."""
        with self._builtin_lock:
            if self._builtin_instance is None:
                missing = self._missing_builtin
                if missing is not None:
                    return missing
                try:
                    factory = self._factory(self._builtin)
                except KeyError as error:
                    self._missing_builtin = _MissingBuiltinDecoders[DecoderT](error)
                    return self._missing_builtin
                self._builtin_instance = factory()
            return [self._builtin_instance]

    def resolve(self, encoding: EncodingT, decoders: Sequence[DecoderT]) -> DecoderT:
        """Returns the first of the decoders supporting the given encoding (the decoders are an ordered fallback chain).

        Raises LookupError naming the encoding and the decoders tried if none of them supports the encoding (also if
        there are none); never falls back to other decoders.
        """
        for decoder in decoders:
            # (decoders are of the structural type of the decoder protocol of their camera kind)
            if cast("_Decoder[EncodingT]", decoder).supports(encoding):
                return decoder
        if decoders:
            raise LookupError(
                f"None of the {self._kind} decoders supports {encoding}, tried: {', '.join(map(repr, decoders))}"
            )
        if isinstance(decoders, _MissingBuiltinDecoders):
            # (the built-in decoders of a kind whose built-in decoder type is not available)
            raise LookupError(
                f"No {self._kind} decoders to decode {encoding} with: install the built-in {self._kind} decoder"
                f"{self._hint()}, or configure {self._kind} decoders (decoders=..., or set_default_decoders()): "
                f"{decoders.error.args[0]}"
            ) from decoders.error
        raise LookupError(f"No {self._kind} decoders to decode {encoding} with (an empty list of decoders)")
