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

"""The CUDA fork guard of GPU decoders: CUDA calls fail or crash in processes forked after their parent used CUDA"""

from __future__ import annotations

import os
import threading

from typing import Optional

from ncore.impl.common.optional_deps import TORCH


class _ForkGuard:
    """The process which used CUDA for decoding (processes forked from it can't use CUDA)"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid: Optional[int] = None

    def mark_cuda_used(self) -> None:
        """Records that this process used CUDA (the first process doing so is the one CUDA works in)"""
        with self._lock:
            self._pid = self._pid or os.getpid()

    #: Why processes forked after their parent used CUDA can't decode on the GPU
    FORKED_REASON = (
        "GPU video decoding is not possible in processes forked after the parent used the GPU (e.g., data loader "
        "workers): use the 'spawn' / 'forkserver' start method, or the CPU video decoder PyAVDecoder in them"
    )

    def is_forked(self) -> bool:
        """Returns whether this process was forked after its parent used CUDA (via a decoder or torch), without
        touching CUDA (CUDA calls in such processes fail)"""
        TORCH.require("GPU video decoding")
        import torch

        # torch's private check of processes forked after their parent initialized CUDA via torch (no public API;
        # without it, only forks after NCore's decoders used CUDA are detected)
        torch_in_bad_fork = getattr(torch.cuda, "_is_in_bad_fork", lambda: False)()
        return (self._pid is not None and self._pid != os.getpid()) or bool(torch_in_bad_fork)

    def check_not_forked(self) -> None:
        """Raises RuntimeError in processes forked after their parent used CUDA (see :meth:`is_forked`)"""
        if self.is_forked():
            raise RuntimeError(_ForkGuard.FORKED_REASON)


#: The fork guard of the process (inherited by forked processes, with the pid of the parent)
FORK_GUARD = _ForkGuard()
