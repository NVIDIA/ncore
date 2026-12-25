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

"""Optional dependencies: modules installed by extras of the wheel (``ncore/extras.bzl``), imported on use"""

from __future__ import annotations

import importlib

from typing import Any, Optional

from ncore.impl.common.support import Support


class OptionalDependencyError(ImportError):
    """Raised by uses of an optional dependency that isn't installed, naming the extra of the wheel installing it (an
    ImportError: handlers of failing imports keep working)"""


class OptionalDependency:
    """An optional dependency: a top-level module installed by an extra of the wheel.

    Its import is attempted once per process (per instance), on the first :meth:`available` / :meth:`require`: later
    calls answer from the cached result, also for missing modules (an extra installed while the process runs takes
    effect after a restart, or after :meth:`reset`). Users check it, then import the module with a typed import at the
    use site (from ``sys.modules`` then):

    .. code-block:: python

        PILLOW.require("Converting images to PIL images")
        import PIL.Image
    """

    def __init__(self, module: str, *, extra: str) -> None:
        #: The top-level module
        self.module_name = module
        #: The extra of the wheel installing it
        self.extra = extra
        self.reset()

    def __repr__(self) -> str:
        return f"OptionalDependency({self.module_name!r}, extra={self.extra!r})"

    def reset(self) -> None:
        """Forgets the cached result of the import (e.g., in tests mocking imports)"""
        self._availability: Optional[Support] = None
        self._error: Optional[Exception] = None

    def available(self) -> Support:
        """Returns whether the module imports, else why not (``requires <module>: pip install
        nvidia-ncore[<extra>]``; installed modules failing to import with other errors, e.g. native modules without
        their driver: ``requires <module>, which fails to import (<error>)``), without raising"""
        if self._availability is None:
            try:
                importlib.import_module(self.module_name)
                self._availability = Support.yes()
            except ImportError as error:
                self._error = error
                self._availability = Support.no(f"requires {self.module_name}: pip install nvidia-ncore[{self.extra}]")
            except Exception as error:  # (installed, but failing to import, e.g., without its native libraries)
                self._error = error
                self._availability = Support.no(
                    f"requires {self.module_name}, which fails to import ({type(error).__name__}: {error})"
                )
        return self._availability

    def require(self, user: str) -> None:
        """Raises :class:`OptionalDependencyError` (``<user> requires <module>: pip install nvidia-ncore[<extra>]``,
        chaining the original error) unless the module is available

        Args:
            user: What requires it, the subject of the error message (e.g., "The PyAV video decoder")
        """
        if not (availability := self.available()):
            raise OptionalDependencyError(f"{user} {availability.reason}", name=self.module_name) from self._error

    def module(self) -> Any:
        """Returns the module (from ``sys.modules`` once imported; call :meth:`require` first, for the error naming
        the user). For modules without type stubs only (PyNvVideoCodec, a native module): others use typed imports."""
        return importlib.import_module(self.module_name)


#: The PyAV video decoder
PYAV = OptionalDependency("av", extra="pyav")
#: The NVDEC video decoder and demuxing videos
NVDEC = OptionalDependency("PyNvVideoCodec", extra="nvdec")
#: The built-in image decoder and PIL images of decoded images
PILLOW = OptionalDependency("PIL", extra="pillow")
#: The sensor models (ncore.sensors) and the YUV to RGB conversion of the video decoders
TORCH = OptionalDependency("torch", extra="torch")
