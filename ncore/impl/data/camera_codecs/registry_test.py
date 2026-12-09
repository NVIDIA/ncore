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

import importlib
import sys
import threading
import time

from dataclasses import dataclass
from typing import List

import pytest

from ncore.impl.data.camera_codecs.registry import DecoderRegistry


@dataclass(frozen=True)
class _Encoding:
    codec: str

    def __str__(self) -> str:
        return f"{self.codec} frames"


class _Decoder:
    """Decodes images of the given codecs"""

    def __init__(self, codecs: str = "a", label: str = "") -> None:
        self.codecs = codecs
        self.label = label

    def supports(self, encoding: _Encoding) -> bool:
        return encoding.codec in self.codecs


class _OtherDecoder(_Decoder):
    pass


A = _Encoding("a")


def _registry() -> DecoderRegistry[_Decoder, _Encoding]:
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry("image", builtin="builtin")
    registry.register("builtin", _Decoder)
    return registry


def test_registry_register_create() -> None:
    registry = _registry()
    registry.register("other", _OtherDecoder)
    # (re-registering the same factory is fine, e.g., on module reloads)
    registry.register("other", _OtherDecoder)
    with pytest.raises(ValueError, match="'other'"):
        registry.register("other", _Decoder)
    assert registry.names == ["builtin", "other"]

    created = registry.create("other", codecs="ab", label="created")
    assert isinstance(created, _OtherDecoder)
    assert (created.codecs, created.label) == ("ab", "created")
    with pytest.raises(KeyError, match="unknown"):
        registry.create("unknown")


def test_registry_has_no_per_registry_default() -> None:
    """The process-wide default decoders are one object (set_default_decoders), not a default per registry"""
    registry = _registry()
    assert not hasattr(registry, "set_default")
    assert not hasattr(registry, "default")


def test_registry_builtin_decoders() -> None:
    """The built-in decoders are created on first use, then reused"""
    registry = _registry()
    builtin = registry._builtin_decoders()
    assert len(builtin) == 1 and type(builtin[0]) is _Decoder
    assert registry._builtin_decoders()[0] is builtin[0]


def test_registry_resolve_first_supporting_decoder() -> None:
    registry = _registry()
    first = _Decoder("ab", label="first")
    second = _Decoder("a", label="second")
    third = _Decoder("bc", label="third")
    assert registry.resolve(A, [first, second]) is first
    assert registry.resolve(A, [second, first]) is second
    # (decoders not supporting the encoding are skipped)
    assert registry.resolve(_Encoding("b"), [second, first, third]) is first
    assert registry.resolve(_Encoding("c"), [first, second, third]) is third
    # (any sequence)
    assert registry.resolve(A, (second, first)) is second


def test_registry_resolve_no_supporting_decoder_raises() -> None:
    """No supporting decoder raises LookupError naming the encoding and the decoders tried (no fallback to other
    decoders, e.g., the built-in ones)"""
    registry = _registry()
    first = _Decoder("a", label="first")
    second = _Decoder("ac", label="second")
    with pytest.raises(LookupError) as raised:
        registry.resolve(_Encoding("b"), [first, second])
    message = str(raised.value)
    assert "b frames" in message
    assert repr(first) in message and repr(second) in message
    # (never falls back to the built-in decoders, also if they support the encoding)
    registry_b: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry("image", builtin="builtin")
    registry_b.register("builtin", lambda: _Decoder("ab"))
    assert registry_b._builtin_decoders()[0].supports(_Encoding("b"))
    with pytest.raises(LookupError, match="b frames"):
        registry_b.resolve(_Encoding("b"), [first])


def test_registry_resolve_empty_raises() -> None:
    registry = _registry()
    with pytest.raises(LookupError, match="a frames") as raised:
        registry.resolve(A, [])
    assert "No image decoders" in str(raised.value)


def test_registry_optional_builtin_module_missing() -> None:
    """Built-in decoders of optional dependencies which are not installed: no built-in decoders, and resolving with no
    decoders names how to install them (chained to the import error)"""
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry(
        "video",
        builtin="optional",
        builtin_modules={"optional": "ncore_test_module_which_does_not_exist"},
        builtin_hint="install the optional-decoder extra",
    )
    with pytest.raises(KeyError, match="install the optional-decoder extra"):
        registry.create("optional")
    assert len(registry._builtin_decoders()) == 0
    with pytest.raises(LookupError, match="install the optional-decoder extra") as raised:
        registry.resolve(A, registry._builtin_decoders())
    # (the cause of the missing built-in decoder is kept)
    assert isinstance(raised.value.__cause__, KeyError)
    assert isinstance(raised.value.__cause__.__cause__, ImportError)
    # (configured decoders don't need the built-in decoder)
    decoder = _Decoder()
    assert registry.resolve(A, [decoder]) is decoder


def test_registry_kind_is_literal() -> None:
    DecoderRegistry("image", builtin="builtin")
    DecoderRegistry("video", builtin="builtin")
    with pytest.raises(ValueError, match="audio"):
        DecoderRegistry("audio", builtin="builtin")  # ty: ignore[invalid-argument-type]


def test_registry_builtin_import_error_is_the_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    """The error of importing the module of an optional built-in decoder is the cause of the LookupError"""
    finder_calls: List[str] = []

    class _FailingFinder:
        @staticmethod
        def find_spec(name: str, path: object = None, target: object = None) -> None:
            if name == "ncore_test_failing_decoder_module":
                finder_calls.append(name)
                raise ImportError("boom")
            return None

    monkeypatch.setattr(sys, "meta_path", [_FailingFinder(), *sys.meta_path])
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry(
        "video", builtin="optional", builtin_modules={"optional": "ncore_test_failing_decoder_module"}
    )
    builtin = registry._builtin_decoders()
    assert len(builtin) == 0
    with pytest.raises(LookupError, match="boom") as raised:
        registry.resolve(A, builtin)
    assert finder_calls
    cause = raised.value.__cause__
    assert isinstance(cause, KeyError) and isinstance(cause.__cause__, ImportError)
    assert str(cause.__cause__) == "boom"


def test_registry_builtin_factory_errors_propagate() -> None:
    """Errors of the built-in factory propagate unchanged (they are not reported as a missing built-in decoder)"""
    error = KeyError("missing option of the built-in decoder")

    def factory() -> _Decoder:
        raise error

    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry("image", builtin="builtin")
    registry.register("builtin", factory)
    with pytest.raises(KeyError) as raised:
        registry._builtin_decoders()
    assert raised.value is error


def test_registry_builtin_created_once_by_concurrent_uses() -> None:
    calls: List[int] = []

    def slow_factory() -> _Decoder:
        calls.append(1)
        time.sleep(0.1)
        return _Decoder()

    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry("image", builtin="builtin")
    registry.register("builtin", slow_factory)
    resolved: List[_Decoder] = []
    threads = [threading.Thread(target=lambda: resolved.extend(registry._builtin_decoders())) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len(resolved) == 4 and all(decoder is resolved[0] for decoder in resolved)


def test_registry_messages_without_hint() -> None:
    """Messages omit the hint (and its parentheses) of registries without a hint"""
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry(
        "image", builtin="optional", builtin_modules={"optional": "ncore_test_module_which_does_not_exist"}
    )
    with pytest.raises(KeyError) as created:
        registry.create("optional")
    with pytest.raises(LookupError) as resolved:
        registry.resolve(A, registry._builtin_decoders())
    for message in (str(created.value), str(resolved.value)):
        # (an empty hint in parentheses, e.g., "is not installed ():")
        assert " ()" not in message, message
        assert "not installed:" in message, message


def test_registry_missing_builtin_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """A built-in decoder type which is not available isn't imported again on each use (e.g., each read without
    decoders), only after a decoder type was registered"""
    imports: List[str] = []
    import_module = importlib.import_module

    def recording_import_module(name: str) -> object:
        imports.append(name)
        return import_module(name)

    monkeypatch.setattr(importlib, "import_module", recording_import_module)
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry(
        "video", builtin="optional", builtin_modules={"optional": "ncore_test_module_which_does_not_exist"}
    )
    for _ in range(3):
        assert len(registry._builtin_decoders()) == 0
    assert imports == ["ncore_test_module_which_does_not_exist"]
    # (registering a decoder type, e.g., the built-in one by a module imported otherwise, makes it available)
    registry.register("optional", _Decoder)
    builtin = registry._builtin_decoders()
    assert len(builtin) == 1 and type(builtin[0]) is _Decoder
    assert imports == ["ncore_test_module_which_does_not_exist"]


def test_registry_resolve_empty_messages() -> None:
    """Resolving with the (empty) built-in decoders of a kind whose built-in decoder is missing names how to install
    it; resolving with an empty list given by the caller doesn't (also if the built-in decoder is missing)"""
    registry: DecoderRegistry[_Decoder, _Encoding] = DecoderRegistry(
        "video",
        builtin="optional",
        builtin_modules={"optional": "ncore_test_module_which_does_not_exist"},
        builtin_hint="install the optional-decoder extra",
    )
    with pytest.raises(LookupError) as builtin:
        registry.resolve(A, registry._builtin_decoders())
    assert "install the built-in video decoder (install the optional-decoder extra)" in str(builtin.value)
    assert isinstance(builtin.value.__cause__, KeyError)
    with pytest.raises(LookupError) as given:
        registry.resolve(A, [])
    assert "a frames" in str(given.value)
    assert "install" not in str(given.value), str(given.value)
    assert given.value.__cause__ is None
