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

"""Whether something is supported (or available), and why not: a private building block of the public results (e.g.,
:class:`~ncore.data.camera_codecs.DecoderSupport`)"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from typing_extensions import Self


@dataclass(frozen=True)
class Support:
    """Whether something is supported, and why not: true if it is (``if support:`` checks it). Subclasses name what
    is supported; :meth:`yes` / :meth:`no` create instances of the class they are called on."""

    #: Whether it is supported
    supported: bool
    #: Why it isn't (required if not supported, None if supported)
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.supported and not self.reason:
            raise ValueError(f"{type(self).__name__}: unsupported needs a reason")
        if self.supported and self.reason is not None:
            raise ValueError(f"{type(self).__name__}: supported takes no reason, got {self.reason!r}")

    @classmethod
    def yes(cls) -> Self:
        """Supported"""
        return cls(True)

    @classmethod
    def no(cls, reason: str) -> Self:
        """Not supported, for a reason (named by errors)"""
        return cls(False, reason)

    def __bool__(self) -> bool:
        return self.supported
