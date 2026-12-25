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

import ast
import os
import re
import unittest

from typing import Dict, List
from unittest import mock

from python.runfiles import Runfiles

from ncore.impl.common import optional_deps
from ncore.impl.common.optional_deps import OptionalDependency, OptionalDependencyError
from ncore.impl.common.support import Support


def _wheel_extras() -> Dict[str, List[str]]:
    """The extras of the wheel (``EXTRA_REQUIRES`` of ``ncore/extras.bzl``, a Starlark dict literal)"""
    runfiles = Runfiles.Create()
    assert runfiles is not None
    paths = [runfiles.Rlocation(f"{repo}/ncore/extras.bzl") for repo in ("_main", "ncore_repo")]
    path = next((p for p in paths if p and os.path.exists(p)), None)
    assert path, f"ncore/extras.bzl not in the runfiles ({paths})"
    with open(path) as file:
        module = ast.parse(file.read())
    for statement in module.body:
        if isinstance(statement, ast.Assign) and [getattr(t, "id", None) for t in statement.targets] == [
            "EXTRA_REQUIRES"
        ]:
            return ast.literal_eval(statement.value)
    raise AssertionError("EXTRA_REQUIRES not found in ncore/extras.bzl")


def _distribution(requirement: str) -> str:
    """The distribution name of a requirement specifier (e.g. "av" of "av>=12")"""
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    assert match, requirement
    return match.group(0).lower()


#: The distribution installing each optional module
_DISTRIBUTIONS = {"av": "av", "PyNvVideoCodec": "pynvvideocodec", "PIL": "pillow", "torch": "torch"}

_MISSING = "ncore_missing_module"


class TestExtras(unittest.TestCase):
    def test_dependencies_match_the_wheel_extras(self) -> None:
        """The optional dependencies are the extras of the wheel: each extra installs its module"""
        dependencies = [value for value in vars(optional_deps).values() if isinstance(value, OptionalDependency)]
        wheel = _wheel_extras()
        self.assertEqual({dependency.extra: dependency.module_name for dependency in dependencies}.keys(), wheel.keys())
        self.assertEqual(len(dependencies), len(wheel))
        for dependency in dependencies:
            with self.subTest(dependency.module_name):
                requirements = {_distribution(r) for r in wheel[dependency.extra]}
                self.assertIn(_DISTRIBUTIONS[dependency.module_name], requirements)


class TestOptionalDependency(unittest.TestCase):
    def test_available(self) -> None:
        self.assertEqual(OptionalDependency("json", extra="json-extra").available(), Support.yes())
        self.assertEqual(
            OptionalDependency(_MISSING, extra="missing").available(),
            Support.no(f"requires {_MISSING}: pip install nvidia-ncore[missing]"),
        )

    def test_modules_failing_to_import(self) -> None:
        """Installed modules failing to import with other errors (e.g., native modules without their driver) are not
        available, naming the error, instead of raising from available()"""
        failure = RuntimeError("no NVIDIA driver")
        dependency = OptionalDependency(_MISSING, extra="missing")
        with mock.patch.object(optional_deps.importlib, "import_module", side_effect=failure):
            self.assertEqual(
                dependency.available(),
                Support.no(f"requires {_MISSING}, which fails to import (RuntimeError: no NVIDIA driver)"),
            )
            with self.assertRaises(OptionalDependencyError) as raised:
                dependency.require("The test")
        self.assertIs(raised.exception.__cause__, failure)

    def test_import_is_attempted_once(self) -> None:
        """The import is attempted once per instance, also of missing modules: later calls answer from the cache, until
        reset()"""
        for module, outcome in (("json", None), (_MISSING, ModuleNotFoundError(f"No module named {_MISSING!r}"))):
            with self.subTest(module):
                dependency = OptionalDependency(module, extra="extra")
                with mock.patch.object(optional_deps.importlib, "import_module", side_effect=outcome) as imported:
                    results = [dependency.available() for _ in range(3)]
                    if outcome is not None:
                        for _ in range(2):
                            with self.assertRaises(OptionalDependencyError):
                                dependency.require("The test")
                    imported.assert_called_once_with(module)
                    self.assertEqual(len(set(results)), 1)
                    dependency.reset()
                    dependency.available()
                    self.assertEqual(imported.call_count, 2)

    def test_require(self) -> None:
        OptionalDependency("json", extra="json-extra").require("The test")
        missing = ModuleNotFoundError(f"No module named {_MISSING!r}", name=_MISSING)
        dependency = OptionalDependency(_MISSING, extra="missing")
        with mock.patch.object(optional_deps.importlib, "import_module", side_effect=missing):
            errors = []
            for user in ("The test", "Another test"):
                with self.assertRaises(OptionalDependencyError) as raised:
                    dependency.require(user)
                errors.append(raised.exception)
        self.assertEqual(
            [str(error) for error in errors],
            [f"{user} requires {_MISSING}: pip install nvidia-ncore[missing]" for user in ("The test", "Another test")],
        )
        for error in errors:
            self.assertIsInstance(error, ImportError)
            self.assertIs(error.__cause__, missing)
            self.assertEqual(error.name, _MISSING)

    def test_module(self) -> None:
        import json

        self.assertIs(OptionalDependency("json", extra="json-extra").module(), json)


if __name__ == "__main__":
    unittest.main()
