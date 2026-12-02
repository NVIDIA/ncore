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

"""Package exposing NCore's pluggable decoders of camera frame data (see :mod:`ncore.impl.data.decoders` for how
decoders are selected)"""

from ncore.impl.data.decoders import (
    CPU_DEVICE,
    ColorConversion,
    DecodeDevice,
    DLPackArray,
    ImageDecoder,
    ImageEncoding,
    PILImageDecoder,
    VideoDecoder,
    VideoFrameDecoder,
    create_image_decoder,
    create_video_decoder,
    register_image_decoder,
    register_video_decoder,
    set_default_image_decoder,
    set_default_video_decoder,
)
from ncore.impl.data.video import (
    DECODE_ONLY_TAG,
    ChromaFormat,
    ColorInfo,
    ColorRange,
    EncodedVideoClip,
    PacketTag,
    VideoCodec,
    VideoEncoding,
)
from ncore.impl.data.yuv import Rounding, YuvMatrix, YuvRange, YuvToRgb, nv12_to_rgb, yuv420_to_rgb


__all__ = [
    # decoding devices / outputs
    "DecodeDevice",
    "CPU_DEVICE",
    "DLPackArray",
    # image decoders
    "ImageEncoding",
    "ImageDecoder",
    "PILImageDecoder",
    "register_image_decoder",
    "create_image_decoder",
    "set_default_image_decoder",
    # video encodings / clips
    "VideoCodec",
    "ChromaFormat",
    "ColorInfo",
    "ColorRange",
    "VideoEncoding",
    "EncodedVideoClip",
    "PacketTag",
    "DECODE_ONLY_TAG",
    # video decoders
    "VideoDecoder",
    "register_video_decoder",
    "create_video_decoder",
    "set_default_video_decoder",
    "VideoFrameDecoder",
    # YUV to RGB conversions
    "ColorConversion",
    "YuvToRgb",
    "YuvMatrix",
    "YuvRange",
    "Rounding",
    "yuv420_to_rgb",
    "nv12_to_rgb",
]
