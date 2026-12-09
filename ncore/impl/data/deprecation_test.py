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

import warnings

import pytest

from typing_extensions import deprecated

from ncore.impl.data.deprecation import NCoreDeprecationWarning, deprecation_message


@deprecated(deprecation_message("old()", "new()"), category=NCoreDeprecationWarning)
def _old() -> None:
    pass


def _deprecated() -> None:
    _old()  # ty: ignore[deprecated]


def test_message() -> None:
    assert deprecation_message("old()", "new()") == (
        "old() is deprecated and will be removed in the next major version of NCore, use new() instead"
    )
    assert getattr(_old, "__deprecated__") == deprecation_message("old()", "new()")  # ty: ignore[deprecated]


def test_warning_category() -> None:
    """NCore's deprecations are DeprecationWarnings of their own category (filterable apart from others)"""
    assert issubclass(NCoreDeprecationWarning, DeprecationWarning)
    with pytest.warns(NCoreDeprecationWarning, match=r"old\(\) is deprecated .* use new\(\) instead") as caught:
        _deprecated()
    assert [w.category for w in caught] == [NCoreDeprecationWarning]
    # (attributed to the caller of the deprecated function)
    assert caught[0].filename == __file__
    assert caught[0].lineno == _deprecated.__code__.co_firstlineno + 1


def test_category_filters() -> None:
    """Filters of the category (and of DeprecationWarning) match NCore's deprecations, filters of other deprecations
    don't"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", NCoreDeprecationWarning)
        with pytest.raises(NCoreDeprecationWarning):
            _deprecated()
        # (other deprecations aren't errors)
        with pytest.warns(DeprecationWarning):
            warnings.warn("other", DeprecationWarning, stacklevel=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(NCoreDeprecationWarning):
            _deprecated()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NCoreDeprecationWarning)
        warnings.simplefilter("error", FutureWarning)
        _deprecated()
