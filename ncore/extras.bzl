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
    #   (with torch: the YUV to RGB conversion of the decoders)
    "nvdec": ["PyNvVideoCodec>=2.1; python_version>='3.10'", "torch>=1.12"],
    # - pyav: PyAV, the CPU decoder (12 is the oldest PyAV with wheels of the supported pythons; no upper bound, local
    #   rebuilds as e.g. 19.1.0+lgpl1 included)
    "pyav": ["av>=12", "torch>=1.12"],
    # the built-in image decoder of image cameras, masks and image-encoded labels, and PIL images of decoded images:
    # - pillow: Pillow (12.2.0 fixes CVE-2026-42311, an out-of-bounds write in decode.c / encode.c; 12.x dropped
    #   python 3.8, whose last compatible version is 10.4.0)
    "pillow": [
        "pillow>=12.2.0; python_version>='3.9'",
        "pillow; python_version<'3.9'",
    ],
    # the sensor models (ncore.sensors: camera / lidar models, rectification) and the YUV to RGB conversion of the
    # video decoders (nvdec, pyav):
    # - torch: 1.12 is the oldest tested version (the python 3.8 test environment); DLPack (1.10), bitwise shifts (1.11)
    "torch": ["torch>=1.12"],
}
