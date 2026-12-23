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

"""The video format enums of :class:`~ncore.data.camera_codecs.VideoEncoding` (public as its nested names, e.g.
``VideoEncoding.ChromaFormat``). A leaf module: it imports no other module of NCore, so the label schema
(``ncore.impl.data.types``) can use the chroma format without an import cycle. Stored by member name."""

from __future__ import annotations

import enum

from typing import Type, TypeVar


_E = TypeVar("_E", bound=enum.Enum)


def resolve_name(cls: Type[_E], name: str) -> _E:
    """The member of an enum by its name as stored (ValueError for other names)"""
    try:
        return cls[name]
    except KeyError:
        raise ValueError(f"Unknown {cls.__qualname__} {name!r} (written by a newer version of NCore?)") from None


class Codec(str, enum.Enum):
    """Video codecs"""

    H264 = "h264"
    HEVC = "hevc"
    AV1 = "av1"


class ChromaFormat(str, enum.Enum):
    """Chroma subsampling of video frames (video cameras store 4:2:0 video)"""

    MONO = "mono"
    YUV420 = "yuv420"
    YUV422 = "yuv422"
    YUV444 = "yuv444"


class Matrix(str, enum.Enum):
    """The YUV to RGB matrix"""

    BT709 = "bt709"
    BT601 = "bt601"
    #: The identity matrix: RGB coded as YUV 4:4:4 (Y = G, U = B, V = R, e.g. of sRGB AV1 streams); the YUV to RGB
    #: conversion doesn't convert it
    IDENTITY = "identity"
    #: Not stated by the stream, or another matrix
    UNSPECIFIED = "unspecified"


class Range(str, enum.Enum):
    """The value range of the YUV samples"""

    #: Luma in [16, 235], chroma in [16, 240] (8-bit), the usual range of camera video
    LIMITED = "limited"
    #: Samples in [0, 255] (8-bit)
    FULL = "full"
    UNSPECIFIED = "unspecified"
