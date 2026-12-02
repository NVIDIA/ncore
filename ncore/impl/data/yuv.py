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

"""Reference YUV to RGB conversions of decoded video frames (decoder independent, on CPUs and GPUs).

Converting the YUV samples of a video frame to RGB takes three choices:

- the *matrix* mixing luma (Y) and chroma (U, V) into R, G and B (:class:`YuvMatrix`: BT.709 for HD video, BT.601 for
  SD video, BT.2020 for UHD / HDR video),
- the value *range of the input samples* (:class:`YuvRange`): "limited" range samples (luma in [16, 235], chroma in
  [16, 240], the usual range of camera video) are stretched to [0, 255], "full" range samples ([0, 255]) are not,
- the *rounding* of the results to 8-bit values (:class:`Rounding`).

Video streams may state their matrix and range (see :class:`~ncore.impl.data.video.ColorInfo`); video cameras store
what the stream states, and nothing else. Decoders fill in unstated fields with their fallbacks (by default:
limited range, as the H.264 / HEVC specifications assume for streams without range, and the BT.709 matrix, the usual
convention for HD video), and may override stated fields for streams known to mislabel themselves, see
:func:`resolve`.

Converting limited-range video as full range is a common pitfall: its black level stays at 16 (and its white level
at 235), i.e., the images look washed out. Storing videos rather than converted images defers this choice to
decoding time, so that it isn't baked into datasets.

The conversions run with torch on the device of their inputs (torch is imported on use only). Fixed-point arithmetic
(the default) gives identical results on CPUs and GPUs, within one of the exact conversion; floating-point
arithmetic is provided for reference.
"""

from __future__ import annotations

import enum

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple

from ncore.impl.data.video import ColorInfo, ColorRange


if TYPE_CHECKING:
    import torch


class YuvMatrix(str, enum.Enum):
    """Matrices mixing luma and chroma into RGB"""

    BT709 = "bt709"
    BT601 = "bt601"
    #: BT.2020 non-constant luminance
    BT2020_NCL = "bt2020"


class YuvRange(str, enum.Enum):
    """Value ranges of the *input* YUV samples (the RGB output is always full range)"""

    #: Limited / TV range input: luma in [16, 235], chroma in [16, 240], stretched to [0, 255]
    LIMITED = "limited"
    #: Full / PC range input: samples in [0, 255] (applied to limited-range video, black stays at 16)
    FULL = "full"


class Rounding(str, enum.Enum):
    """Rounding of the converted values to 8-bit values"""

    #: Round to the nearest value (the default)
    NEAREST = "nearest"
    #: Round down (e.g., to reproduce pipelines truncating their results)
    TRUNCATE = "truncate"


@dataclass(frozen=True)
class YuvToRgb:
    """A YUV to RGB conversion"""

    matrix: YuvMatrix
    input_range: YuvRange
    rounding: Rounding = Rounding.NEAREST

    @property
    def name(self) -> str:
        """The conversion's name ``<matrix>-<input range>[-<rounding>]`` (rounding omitted for the default)"""
        name = f"{self.matrix.value}-{self.input_range.value}"
        return name if self.rounding is Rounding.NEAREST else f"{name}-{self.rounding.value}"

    @staticmethod
    def parse(name: str) -> YuvToRgb:
        """The conversion of a name ``<matrix>-<input range>[-<rounding>]``, e.g., ``"bt709-limited"``"""
        parts = name.split("-")
        try:
            if len(parts) not in (2, 3):
                raise ValueError
            return YuvToRgb(
                YuvMatrix(parts[0]), YuvRange(parts[1]), Rounding(parts[2]) if len(parts) == 3 else Rounding.NEAREST
            )
        except ValueError:
            raise ValueError(
                f"Invalid YUV to RGB conversion {name!r}, expected <matrix>-<input range>[-<rounding>] with matrix in "
                f"{[m.value for m in YuvMatrix]}, input range in {[r.value for r in YuvRange]}, rounding in "
                f"{[r.value for r in Rounding]}"
            ) from None


# H.273 matrix coefficients code points of the matrices
_H273_MATRICES: Dict[int, YuvMatrix] = {
    1: YuvMatrix.BT709,
    5: YuvMatrix.BT601,
    6: YuvMatrix.BT601,
    9: YuvMatrix.BT2020_NCL,
}
_COLOR_RANGES: Dict[ColorRange, YuvRange] = {ColorRange.LIMITED: YuvRange.LIMITED, ColorRange.FULL: YuvRange.FULL}

#: H.273 code point of unspecified matrix coefficients
_H273_UNSPECIFIED = 2


def resolve(
    color: ColorInfo,
    *,
    fallback_matrix: Optional[YuvMatrix] = YuvMatrix.BT709,
    fallback_range: Optional[YuvRange] = YuvRange.LIMITED,
    override_matrix: Optional[YuvMatrix] = None,
    override_range: Optional[YuvRange] = None,
    rounding: Rounding = Rounding.NEAREST,
) -> YuvToRgb:
    """The conversion of a stream's colour description: per field, the override, else the stream's value, else the
    fallback (None: unspecified fields fail with ValueError)"""
    matrix = override_matrix
    if matrix is None:
        if color.matrix != _H273_UNSPECIFIED:
            matrix = _H273_MATRICES.get(color.matrix)
            if matrix is None:
                raise ValueError(
                    f"Unsupported matrix coefficients {color.matrix} of the video (H.273), override the matrix"
                )
        elif (matrix := fallback_matrix) is None:
            raise ValueError("The video doesn't state its YUV to RGB matrix and no fallback matrix is configured")
    input_range = override_range or _COLOR_RANGES.get(color.range) or fallback_range
    if input_range is None:
        raise ValueError("The video doesn't state its sample range and no fallback range is configured")
    return YuvToRgb(matrix, input_range, rounding)


# (Kr, Kb) luma weights of the matrices
_LUMA_WEIGHTS: Dict[YuvMatrix, Tuple[float, float]] = {
    YuvMatrix.BT709: (0.2126, 0.0722),
    YuvMatrix.BT601: (0.299, 0.114),
    YuvMatrix.BT2020_NCL: (0.2627, 0.0593),
}

# Fixed-point precision of the coefficients (bits): products of 8-bit samples and coefficients fit into int32
_FIXED_BITS = 16


def _coefficients(conversion: YuvToRgb) -> Tuple[float, float, float, float, float, float, float]:
    """(luma offset, luma scale, chroma scale, R-Cr, G-Cb, G-Cr, B-Cb) mapping 8-bit samples to [0, 255] RGB"""
    kr, kb = _LUMA_WEIGHTS[conversion.matrix]
    kg = 1.0 - kr - kb
    if conversion.input_range is YuvRange.LIMITED:
        y_offset, y_scale, c_scale = 16.0, 255.0 / 219.0, 255.0 / 224.0
    else:
        y_offset, y_scale, c_scale = 0.0, 1.0, 1.0
    return (
        y_offset,
        y_scale,
        c_scale,
        2.0 - 2.0 * kr,
        (kb / kg) * (2.0 - 2.0 * kb),
        (kr / kg) * (2.0 - 2.0 * kr),
        2.0 - 2.0 * kb,
    )


def _as_tensor(array: Any) -> Any:
    """A tensor of an array (without copies; read-only numpy arrays are fine, the conversions don't write to inputs)"""
    import warnings

    import torch

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.as_tensor(array)


def _check(y: Any, uv: Any) -> None:
    import torch

    if y.dtype != torch.uint8 or uv.dtype != torch.uint8:
        raise ValueError("YUV to RGB conversions take 8-bit (uint8) samples")
    height, width = y.shape
    if height % 2 or width % 2 or tuple(uv.shape) != (height // 2, width // 2, 2):
        raise ValueError(f"Invalid YUV 4:2:0 plane shapes {tuple(y.shape)} / {tuple(uv.shape)}")


def yuv420_to_rgb(y: Any, uv: Any, conversion: YuvToRgb, *, arithmetic: Literal["fixed", "float"] = "fixed") -> Any:
    """Converts an 8-bit YUV 4:2:0 frame to RGB, on the device of its planes.

    Args:
        y: [H, W] uint8 luma plane (a torch tensor, or any array convertible to one, e.g., numpy arrays)
        uv: [H/2, W/2, 2] uint8 interleaved chroma planes (U, V), each sample covering a 2x2 block of luma samples
        conversion: the YUV to RGB conversion
        arithmetic: fixed-point (identical on CPUs and GPUs) or floating-point (for reference) arithmetic

    Returns:
        [H, W, 3] uint8 RGB image (a torch tensor on the device of the planes; numpy arrays for numpy inputs)
    """
    import numpy as np

    numpy_inputs = isinstance(y, np.ndarray)
    y, uv = _as_tensor(y), _as_tensor(uv)
    _check(y, uv)
    rgb = _convert(y, uv, conversion, arithmetic)
    return rgb.numpy() if numpy_inputs else rgb


def nv12_to_rgb(nv12: Any, conversion: YuvToRgb, *, arithmetic: Literal["fixed", "float"] = "fixed") -> Any:
    """Converts an 8-bit NV12 frame ([H * 3/2, W] uint8: the luma plane followed by the interleaved chroma plane, the
    output of hardware decoders) to RGB, see :func:`yuv420_to_rgb`"""
    import numpy as np

    numpy_inputs = isinstance(nv12, np.ndarray)
    nv12 = _as_tensor(nv12)
    rows, width = nv12.shape
    height = rows * 2 // 3
    y, uv = nv12[:height], nv12[height:].reshape(height // 2, width // 2, 2)
    _check(y, uv)
    rgb = _convert(y, uv, conversion, arithmetic)
    return rgb.numpy() if numpy_inputs else rgb


def _convert(y: "torch.Tensor", uv: "torch.Tensor", conversion: YuvToRgb, arithmetic: str) -> "torch.Tensor":
    import torch

    y_offset, y_scale, c_scale, r_cr, g_cb, g_cr, b_cb = _coefficients(conversion)
    height, width = y.shape
    # The chroma terms are computed at chroma resolution, and broadcast onto the 2x2 luma blocks of their samples:
    # luma [H/2, 2, W/2, 2, 1] + chroma [H/2, 1, W/2, 1, 3] -> RGB [H, W, 3]

    if arithmetic == "float":
        yf = (y.to(torch.float32) - y_offset) * y_scale
        cb = (uv[..., 0].to(torch.float32) - 128.0) * c_scale
        cr = (uv[..., 1].to(torch.float32) - 128.0) * c_scale
        if conversion.rounding is Rounding.NEAREST:
            yf += 0.5
        chroma = torch.stack([r_cr * cr, -(g_cb * cb + g_cr * cr), b_cb * cb], dim=-1)
        rgb = yf.view(height // 2, 2, width // 2, 2, 1) + chroma[:, None, :, None, :]
        return rgb.floor_().clamp_(0.0, 255.0).to(torch.uint8).view(height, width, 3)
    if arithmetic != "fixed":
        raise ValueError(f"Invalid arithmetic {arithmetic!r}, expected 'fixed' or 'float'")

    def fixed(value: float) -> int:
        return int(round(value * (1 << _FIXED_BITS)))

    yi = (y.to(torch.int32) - int(y_offset)) * fixed(y_scale)
    if conversion.rounding is Rounding.NEAREST:
        yi += 1 << (_FIXED_BITS - 1)
    cb = uv[..., 0].to(torch.int32) - 128
    cr = uv[..., 1].to(torch.int32) - 128
    chroma = torch.stack(
        [
            cr * fixed(c_scale * r_cr),
            -(cb * fixed(c_scale * g_cb) + cr * fixed(c_scale * g_cr)),
            cb * fixed(c_scale * b_cb),
        ],
        dim=-1,
    )
    rgb = yi.view(height // 2, 2, width // 2, 2, 1) + chroma[:, None, :, None, :]
    # (an arithmetic shift: floor division by the fixed-point scale, also for negative values)
    return rgb.bitwise_right_shift_(_FIXED_BITS).clamp_(0, 255).to(torch.uint8).view(height, width, 3)
