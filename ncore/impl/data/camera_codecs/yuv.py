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

"""YUV to RGB conversion of decoded video images (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import enum

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

from ncore.impl.common.optional_deps import TORCH
from ncore.impl.data.camera_codecs.support import DecoderSupport
from ncore.impl.data.camera_codecs.video import VideoEncoding


if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class YuvToRgb:
    """Converts YUV 4:2:0 images of 8 to 12 bits to 8-bit RGB with fixed-point arithmetic in torch, on the device of
    the samples (identical results on CPUs and GPUs, within one of the exact conversion).
    """

    class Rounding(str, enum.Enum):
        NEAREST = "nearest"
        TRUNCATE = "truncate"

    #: The YUV to RGB matrix (None: the one the stream states, unstated: BT.709)
    matrix: Optional[VideoEncoding.Color.Matrix] = None
    #: The range of the YUV samples (None: the one the stream states, unstated: limited range); RGB is full range
    sample_range: Optional[VideoEncoding.Color.Range] = None
    #: The rounding of the RGB samples
    rounding: YuvToRgb.Rounding = Rounding.NEAREST
    #: The bit depth of the RGB samples. Only 8 (uint8) is supported, other values raise ValueError: the parameter is
    #: the extension point of RGB output of more than 8 bits (e.g., of 10- / 12-bit video)
    output_bit_depth: int = 8

    #: (Kr, Kb) luma weights of the matrices
    _LUMA_WEIGHTS = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114)}
    #: Fixed-point precision (bits). The products of samples and coefficients fit into int32: the coefficients scale
    #: samples of any bit depth to 8 bits, so the terms stay below about 2^9 * 2^16 (sums below 2^26)
    _FIXED_POINT_BITS = 16

    def __post_init__(self) -> None:
        if self.output_bit_depth != 8:
            raise ValueError(f"YuvToRgb converts to 8-bit RGB only, got output_bit_depth={self.output_bit_depth}")
        if self.matrix is VideoEncoding.Color.Matrix.IDENTITY:
            raise ValueError("YuvToRgb converts with a YUV matrix, not IDENTITY (RGB coded as YUV 4:4:4)")
        unspecified = (VideoEncoding.Color.Matrix.UNSPECIFIED, VideoEncoding.Color.Range.UNSPECIFIED)
        if self.matrix in unspecified or self.sample_range in unspecified:
            raise ValueError("YuvToRgb converts with a stated matrix and range (None: the stream's), not UNSPECIFIED")

    def nv12(self, nv12: torch.Tensor, color: Optional[VideoEncoding.Color] = None) -> torch.Tensor:
        """Converts an NV12 image [H * 3/2, W] uint8 (luma, then interleaved chroma) of a stream stating ``color``
        (None: none) to RGB [H, W, 3] uint8"""
        return self._convert(nv12, 8, color or VideoEncoding.Color())

    def p016(self, p016: torch.Tensor, bit_depth: int, color: Optional[VideoEncoding.Color] = None) -> torch.Tensor:
        """Converts a P016 image [H * 3/2, W] (NV12 layout, 16-bit samples) of a ``bit_depth``-bit stream (10 or 12)
        stating ``color`` (None: none) to RGB [H, W, 3] uint8.

        P016 holds samples in the high bits (MSB-aligned, as NVDEC outputs them); the tensor may be of any 16 / 32-bit
        integer type, e.g., int16 viewing the unsigned samples (torch < 2.3 has no uint16).
        """
        # torch is a dependency, imported where used: importing the data API doesn't load it
        TORCH.require("YUV to RGB conversion")
        import torch

        if bit_depth not in (10, 12):
            raise ValueError(f"P016 images are of 10 or 12-bit streams, got {bit_depth} bits")
        # Unsigned 16-bit samples, also of int16 views, shifted to their bit depth
        samples = p016.to(torch.int32) & 0xFFFF
        return self._convert(samples >> (16 - bit_depth), bit_depth, color or VideoEncoding.Color())

    def _convert(self, yuv: torch.Tensor, bit_depth: int, color: VideoEncoding.Color) -> torch.Tensor:
        """Converts an image [H * 3/2, W] of NV12 layout with samples of ``bit_depth`` bits"""
        TORCH.require("YUV to RGB conversion")
        import torch

        # The stated matrix and range, else BT.709 and limited range (the usual ones of camera video)
        if color.matrix is VideoEncoding.Color.Matrix.UNSPECIFIED:
            color = replace(color, matrix=VideoEncoding.Color.Matrix.BT709)
        if color.sample_range is VideoEncoding.Color.Range.UNSPECIFIED:
            color = replace(color, sample_range=VideoEncoding.Color.Range.LIMITED)
        matrix = self.matrix or color.matrix
        if matrix is VideoEncoding.Color.Matrix.IDENTITY:
            raise ValueError("YuvToRgb converts 4:2:0 video of a YUV matrix, not of the IDENTITY matrix (RGB as YUV)")
        limited_range = (self.sample_range or color.sample_range) is VideoEncoding.Color.Range.LIMITED
        kr, kb = YuvToRgb._LUMA_WEIGHTS[matrix.value]
        kg = 1.0 - kr - kb
        # Samples of n bits: limited range is 16 / 235 (luma), 16 / 240 (chroma) times 2^(n - 8), full range is
        # 0 to 2^n - 1 (H.273). The scales map them to 8-bit RGB: as for 8 bits, divided by 2^(n - 8) (full range: by
        # (2^n - 1) / 255)
        shift = bit_depth - 8
        if limited_range:
            y_scale, c_scale = 255 / (219 << shift), 255 / (224 << shift)
        else:
            y_scale = c_scale = 255 / ((1 << bit_depth) - 1)
        y_offset = 16 << shift if limited_range else 0
        c_offset = 128 << shift
        bits = YuvToRgb._FIXED_POINT_BITS

        def fixed(value: float) -> int:
            return round(value * (1 << bits))

        height, width = yuv.shape[0] * 2 // 3, yuv.shape[1]
        y = (yuv[:height].to(torch.int32) - y_offset) * fixed(y_scale)
        if self.rounding is YuvToRgb.Rounding.NEAREST:
            y += 1 << (bits - 1)
        uv = yuv[height:].reshape(height // 2, width // 2, 2).to(torch.int32) - c_offset
        cb, cr = uv[..., 0], uv[..., 1]
        chroma = torch.stack(
            [
                cr * fixed(c_scale * (2 - 2 * kr)),
                -(cb * fixed(c_scale * (kb / kg) * (2 - 2 * kb)) + cr * fixed(c_scale * (kr / kg) * (2 - 2 * kr))),
                cb * fixed(c_scale * (2 - 2 * kb)),
            ],
            dim=-1,
        )
        # Chroma computed at its resolution, broadcast onto the 2x2 luma blocks of its samples
        rgb = y.view(height // 2, 2, width // 2, 2, 1) + chroma[:, None, :, None, :]
        # An arithmetic shift: floor division, also of negative values
        return rgb.bitwise_right_shift_(bits).clamp_(0, 255).to(torch.uint8).view(height, width, 3)


def rgb8_support(encoding: VideoEncoding) -> DecoderSupport:
    """Whether :class:`YuvToRgb` converts videos of the encoding to RGB8 (the support of the built-in video decoders'
    RGB8 form): 4:2:0 video of 8 to 12 bits of a YUV matrix. The identity matrix codes RGB as YUV 4:4:4: not
    converted (decode it as NATIVE)."""
    if encoding.chroma_format is not VideoEncoding.ChromaFormat.YUV420 or encoding.bit_depth not in (8, 10, 12):
        return DecoderSupport.no("only yuv420 video of 8, 10 or 12 bits decodes to rgb8")
    if encoding.color.matrix is VideoEncoding.Color.Matrix.IDENTITY:
        return DecoderSupport.no("video of the identity matrix (RGB coded as YUV) doesn't decode to rgb8")
    return DecoderSupport.yes()
