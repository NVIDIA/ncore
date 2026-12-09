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

"""Warnings of deprecated NCore APIs"""

from __future__ import annotations

from typing_extensions import LiteralString


class NCoreDeprecationWarning(DeprecationWarning):
    """The warning of uses of deprecated NCore APIs (a DeprecationWarning).

    Filter NCore's deprecations by this category: in pytest's configuration (``filterwarnings =
    error::ncore.data.NCoreDeprecationWarning``), on pytest's command line (``pytest -W
    error::ncore.data.NCoreDeprecationWarning``), or in code (``warnings.simplefilter("error",
    NCoreDeprecationWarning)``). Python's own ``-W`` option and ``PYTHONWARNINGS`` don't work for installed packages:
    Python parses them before site-packages are importable, and ignores filters of categories it can't import. Filters
    by module don't match either: the warnings are attributed to the code calling the deprecated API.

    Deprecated APIs are marked with ``typing_extensions.deprecated`` (PEP 702): type checkers and IDEs flag their uses
    as well.
    """


def deprecation_message(old: LiteralString, new: LiteralString) -> LiteralString:
    """The message of a deprecated API, naming its replacement: "<old> is deprecated and will be removed in the next
    major version of NCore, use <new> instead".

    Deprecated APIs (functions, methods, the getters of properties under ``@property``, overloads, classes) are
    decorated with ``typing_extensions.deprecated`` (PEP 702) of this message and the category
    :class:`NCoreDeprecationWarning`::

        @deprecated(deprecation_message("old()", "new()"), category=NCoreDeprecationWarning)
        def old() -> None: ...

    Uses then warn at runtime, attributed to the code using the deprecated API (decorated classes warn on construction
    and subclassing), and type checkers and IDEs flag them statically (they recognize the decorator itself only, with a
    literal message: no decorator factories). Python's default filters ignore DeprecationWarnings outside
    ``__main__``; test runners (e.g., pytest) and ``-W default`` show them, once per call site of the calling code (see
    :class:`NCoreDeprecationWarning` for filtering them).

    Deprecated asynchronous functions are plain functions returning the coroutine of their replacement: they warn when
    called, not when awaited, so their warnings point at the caller, not at the event loop.

    Args:
        old: The deprecated API, e.g., "CameraSensorProtocol.get_frame_image()"
        new: Its replacement, e.g., "get_decoded_image().to_pil_image()"
    """
    return old + " is deprecated and will be removed in the next major version of NCore, use " + new + " instead"
