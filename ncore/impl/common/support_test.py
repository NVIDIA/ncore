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

import unittest

from typing import Type

from typing_extensions import assert_type

from ncore.impl.common.support import Support


class _Named(Support):
    pass


class TestSupport(unittest.TestCase):
    def test_yes_and_no(self) -> None:
        self.assertTrue(Support.yes())
        self.assertEqual((Support.yes().supported, Support.yes().reason), (True, None))
        no = Support.no("why")
        self.assertFalse(no)
        self.assertEqual((no.supported, no.reason), (False, "why"))

    def test_reasons(self) -> None:
        """Unsupported needs a reason, supported takes none"""
        for reason in (None, ""):
            with self.assertRaisesRegex(ValueError, "needs a reason"):
                Support(False, reason)
        with self.assertRaisesRegex(ValueError, "needs a reason"):
            Support.no("")
        with self.assertRaisesRegex(ValueError, "takes no reason"):
            Support(True, "a reason")

    def test_subclasses_create_their_own_type(self) -> None:
        """yes() / no() of subclasses return the subclass (statically and at runtime)"""
        yes, no = _Named.yes(), _Named.no("why")
        assert_type(yes, _Named)
        assert_type(no, _Named)
        for support in (yes, no):
            self.assertIs(type(support), _Named)
        self.assertNotEqual(_Named.yes(), Support.yes())  # (dataclass equality compares the classes)
        cls: Type[Support] = _Named
        self.assertIsInstance(cls.no("why"), _Named)


if __name__ == "__main__":
    unittest.main()
