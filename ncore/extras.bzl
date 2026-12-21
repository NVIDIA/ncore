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

"""The extras of the wheel: its optional dependencies, imported on use (``ncore/impl/common/optional_deps.py`` maps
the modules to the extras; a test checks both agree). A plain dict literal: the test parses it."""

EXTRA_REQUIRES = {
    # the built-in video decoders of video cameras:
    # - nvdec: NVDEC (PyNvVideoCodec 2.1+: GetDecoderCaps, OutputColorType.NATIVE; wheels for python >= 3.10)
    "nvdec": ["PyNvVideoCodec>=2.1; python_version>='3.10'"],
    # - pyav: PyAV, the CPU decoder (12 is the oldest PyAV with wheels of the supported pythons; no upper bound, local
    #   rebuilds as e.g. 19.1.0+lgpl1 included)
    "pyav": ["av>=12"],
}
