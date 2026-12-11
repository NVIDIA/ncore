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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from ncore.impl.data.camera_codecs.video import VideoEncoding


if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class YuvToRgb:
    """Converts 8-bit YUV 4:2:0 images to RGB with fixed-point arithmetic in torch, on the device of the samples
    (identical results on CPUs and GPUs, within one of the exact conversion).

    ``matrix`` / ``range`` None convert with the matrix / range the stream states (unstated: BT.709 / limited range).
    """

    class Matrix(str, enum.Enum):
        BT709 = "bt709"
        BT601 = "bt601"

    class Range(str, enum.Enum):
        """The range of the input samples (RGB is always full range)"""

        LIMITED = "limited"
        FULL = "full"

    class Rounding(str, enum.Enum):
        NEAREST = "nearest"
        TRUNCATE = "truncate"

    matrix: Optional[YuvToRgb.Matrix] = None
    range: Optional[YuvToRgb.Range] = None
    rounding: YuvToRgb.Rounding = Rounding.NEAREST

    def nv12(self, nv12: torch.Tensor, color: VideoEncoding.Color = VideoEncoding.Color()) -> torch.Tensor:
        """Converts an NV12 image [H * 3/2, W] uint8 (luma, then interleaved chroma) of a stream stating ``color`` to
        RGB [H, W, 3] uint8"""
        import torch

        unspecified_matrix = color.matrix is VideoEncoding.Color.Matrix.UNSPECIFIED
        unspecified_range = color.range is VideoEncoding.Color.Range.UNSPECIFIED
        matrix = self.matrix or (YuvToRgb.Matrix.BT709 if unspecified_matrix else YuvToRgb.Matrix(color.matrix.value))
        input_range = self.range or (YuvToRgb.Range.LIMITED if unspecified_range else YuvToRgb.Range(color.range.value))
        kr, kb = _LUMA_WEIGHTS[matrix]
        kg = 1.0 - kr - kb
        y_scale, c_scale = (255 / 219, 255 / 224) if input_range is YuvToRgb.Range.LIMITED else (1.0, 1.0)
        y_offset = 16 if input_range is YuvToRgb.Range.LIMITED else 0

        def fixed(value: float) -> int:
            return round(value * (1 << _BITS))

        height, width = nv12.shape[0] * 2 // 3, nv12.shape[1]
        y = (nv12[:height].to(torch.int32) - y_offset) * fixed(y_scale)
        if self.rounding is YuvToRgb.Rounding.NEAREST:
            y += 1 << (_BITS - 1)
        uv = nv12[height:].reshape(height // 2, width // 2, 2).to(torch.int32) - 128
        cb, cr = uv[..., 0], uv[..., 1]
        chroma = torch.stack(
            [
                cr * fixed(c_scale * (2 - 2 * kr)),
                -(cb * fixed(c_scale * (kb / kg) * (2 - 2 * kb)) + cr * fixed(c_scale * (kr / kg) * (2 - 2 * kr))),
                cb * fixed(c_scale * (2 - 2 * kb)),
            ],
            dim=-1,
        )
        # (chroma computed at its resolution, broadcast onto the 2x2 luma blocks of its samples)
        rgb = y.view(height // 2, 2, width // 2, 2, 1) + chroma[:, None, :, None, :]
        # (an arithmetic shift: floor division, also of negative values)
        return rgb.bitwise_right_shift_(_BITS).clamp_(0, 255).to(torch.uint8).view(height, width, 3)


#: (Kr, Kb) luma weights of the matrices
_LUMA_WEIGHTS = {YuvToRgb.Matrix.BT709: (0.2126, 0.0722), YuvToRgb.Matrix.BT601: (0.299, 0.114)}
#: Fixed-point precision (bits): products of 8-bit samples and coefficients fit into int32
_BITS = 16
