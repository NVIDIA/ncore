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

from ncore.impl.data.frame_codecs import image, registry, video, video_frames, yuv


def test_public_names():
    """The package exposes the codec APIs of the implementation (the same objects)"""
    import ncore.data.frame_codecs as public

    assert len(public.__all__) == len(set(public.__all__))
    for name in public.__all__:
        assert any(
            getattr(public, name) is getattr(module, name, None)
            for module in (image, registry, video, video_frames, yuv)
        ), name


def test_types_are_public_in_ncore_data():
    """Devices and DLPack arrays are general data types, exposed by ncore.data (not by ncore.data.frame_codecs)"""
    import ncore.data as data
    import ncore.data.frame_codecs as public

    from ncore.impl.data import types

    for name in ("Device", "CPU_DEVICE", "DLPackArray"):
        assert getattr(data, name) is getattr(types, name), name
        assert name not in public.__all__, name
