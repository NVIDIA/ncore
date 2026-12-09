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

import importlib.util
import sys

from typing import List

import pytest


#: The module of the warning category of deprecated NCore APIs (``NCoreDeprecationWarning``, public as
#: ``ncore.data.NCoreDeprecationWarning``; its implementation module has no dependencies, so it imports in every test)
_NCORE_DEPRECATION_MODULE = "ncore.impl.data.deprecation"


def _deprecation_error_filters() -> List[str]:
    """Warning filters turning deprecation warnings of NCore into errors (pytest "filterwarnings" syntax): NCore's own
    code (library, tools, converters, tests) must not use deprecated NCore APIs. Tests of deprecated APIs check their
    warnings explicitly (pytest.warns / assertWarns / warnings.catch_warnings), which takes precedence over these
    filters."""
    filters = [
        # deprecation warnings attributed to NCore's own modules (e.g., of third-party APIs used by NCore)
        r"error::DeprecationWarning:(ncore|tools)(\..*)?$",
    ]
    # uses of deprecated NCore APIs, by any caller (also tests), by their category (tests without NCore in their
    # dependencies can't use NCore APIs: pytest can't import the category there)
    if _module_exists(_NCORE_DEPRECATION_MODULE):
        filters.append(f"error::{_NCORE_DEPRECATION_MODULE}.NCoreDeprecationWarning")
    return filters


def _module_exists(name: str) -> bool:
    """True if a module can be imported (its parent packages are imported to find it)"""
    try:
        return importlib.util.find_spec(name) is not None
    except ImportError:
        return False


class _DeprecationErrorsPlugin:
    """Adds the deprecation warning filters to the configured filters"""

    @staticmethod
    def pytest_configure(config: pytest.Config) -> None:
        for warning_filter in _deprecation_error_filters():
            config.addinivalue_line("filterwarnings", warning_filter)


# if using 'bazel test ...'
if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv[1:], plugins=[_DeprecationErrorsPlugin()]))
