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

"""Reference YUV to RGB conversions of decoded video images (decoder independent, with torch on the device of their
inputs, imported on use only): the conversions (matrix, input range, rounding), the conversion options of decoders
resolving them from the colour description of streams, and fixed-point (default, identical on CPUs and GPUs) /
floating-point conversions (see :mod:`ncore.data.camera_codecs` for their documentation)"""

from __future__ import annotations

import enum

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Literal, Optional, Tuple, Union, overload

from ncore.impl.data.camera_codecs.video import _H273_UNSPECIFIED, VideoEncoding


if TYPE_CHECKING:
    import numpy as np
    import torch

#: Arrays of the conversions: torch tensors (converted on their device), or numpy arrays (converted on the CPU)
YuvArray = Union["np.ndarray", "torch.Tensor"]


@dataclass(frozen=True)
class YuvToRgb:
    """A YUV to RGB conversion: its matrix, the range of its input samples and its rounding.

    Conversions run with torch on the device of their inputs (torch is imported on use only): fixed-point arithmetic
    (the default) gives identical results on CPUs and GPUs, within one of the exact conversion, floating-point
    arithmetic is provided for reference.
    """

    class Matrix(str, enum.Enum):
        """Matrices mixing luma and chroma into RGB"""

        BT709 = "bt709"
        BT601 = "bt601"
        #: BT.2020 non-constant luminance
        BT2020_NCL = "bt2020"

    class Range(str, enum.Enum):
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

    matrix: YuvToRgb.Matrix
    input_range: YuvToRgb.Range
    rounding: YuvToRgb.Rounding = Rounding.NEAREST

    @property
    def name(self) -> str:
        """The conversion's name ``<matrix>-<input range>[-<rounding>]`` (rounding omitted for the default)"""
        name = f"{self.matrix.value}-{self.input_range.value}"
        return name if self.rounding is YuvToRgb.Rounding.NEAREST else f"{name}-{self.rounding.value}"

    @dataclass(frozen=True)
    class Options:
        """The YUV to RGB conversion options of video decoders: how to convert the images of a stream.

        Per field, the conversion uses the override, else what the stream states, else the fallback (None: streams not
        stating the field fail to decode). The default fallbacks (limited range, BT.709) are the H.264 / HEVC default
        range and the usual matrix of HD video.
        """

        fallback_matrix: Optional[YuvToRgb.Matrix] = field(default_factory=lambda: YuvToRgb.Matrix.BT709)
        fallback_range: Optional[YuvToRgb.Range] = field(default_factory=lambda: YuvToRgb.Range.LIMITED)
        #: Forces the matrix / range (e.g., for streams known to mislabel themselves)
        override_matrix: Optional[YuvToRgb.Matrix] = None
        override_range: Optional[YuvToRgb.Range] = None
        rounding: YuvToRgb.Rounding = field(default_factory=lambda: YuvToRgb.Rounding.NEAREST)
        #: Fixed-point (default: identical on CPUs and GPUs) or floating-point (reference) arithmetic
        arithmetic: Literal["fixed", "float"] = "fixed"

        @staticmethod
        def forcing(conversion: Union[str, YuvToRgb]) -> YuvToRgb.Options:
            """Returns options forcing a conversion (e.g., ``"bt709-limited"``), whatever the stream states"""
            if isinstance(conversion, str):
                conversion = YuvToRgb.parse(conversion)
            return YuvToRgb.Options(
                override_matrix=conversion.matrix, override_range=conversion.input_range, rounding=conversion.rounding
            )

        def resolve(self, color: VideoEncoding.Color) -> YuvToRgb:
            """Returns the conversion of a stream's colour description (raises ValueError for fields the stream
            doesn't state without a fallback, and for matrices of the stream which aren't supported)"""
            matrix = self.override_matrix
            if matrix is None:
                if color.matrix != _H273_UNSPECIFIED:
                    matrix = _H273_MATRICES.get(color.matrix)
                    if matrix is None:
                        raise ValueError(
                            f"Unsupported matrix coefficients {color.matrix} of the video (H.273), override the matrix"
                        )
                elif (matrix := self.fallback_matrix) is None:
                    raise ValueError(
                        "The video doesn't state its YUV to RGB matrix and no fallback matrix is configured"
                    )
            input_range = self.override_range or _COLOR_RANGES.get(color.range) or self.fallback_range
            if input_range is None:
                raise ValueError("The video doesn't state its sample range and no fallback range is configured")
            return YuvToRgb(matrix, input_range, self.rounding)

    @staticmethod
    def parse(name: str) -> YuvToRgb:
        """The conversion of a name ``<matrix>-<input range>[-<rounding>]``, e.g., ``"bt709-limited"``"""
        parts = name.split("-")
        try:
            if len(parts) not in (2, 3):
                raise ValueError
            return YuvToRgb(
                YuvToRgb.Matrix(parts[0]),
                YuvToRgb.Range(parts[1]),
                YuvToRgb.Rounding(parts[2]) if len(parts) == 3 else YuvToRgb.Rounding.NEAREST,
            )
        except ValueError:
            raise ValueError(
                f"Invalid YUV to RGB conversion {name!r}, expected <matrix>-<input range>[-<rounding>] with matrix in "
                f"{[m.value for m in YuvToRgb.Matrix]}, input range in {[r.value for r in YuvToRgb.Range]}, rounding "
                f"in {[r.value for r in YuvToRgb.Rounding]}"
            ) from None

    @overload
    def yuv420(
        self, y: np.ndarray, uv: np.ndarray, *, arithmetic: Literal["fixed", "float"] = "fixed"
    ) -> np.ndarray: ...

    @overload
    def yuv420(
        self, y: torch.Tensor, uv: torch.Tensor, *, arithmetic: Literal["fixed", "float"] = "fixed"
    ) -> torch.Tensor: ...

    def yuv420(self, y: YuvArray, uv: YuvArray, *, arithmetic: Literal["fixed", "float"] = "fixed") -> YuvArray:
        """Converts an 8-bit YUV 4:2:0 image to RGB, on the device of its planes.

        Args:
            y: [H, W] uint8 luma plane (a torch tensor, or a numpy array)
            uv: [H/2, W/2, 2] uint8 interleaved chroma planes (U, V), each sample covering a 2x2 block of luma
                samples
            arithmetic: fixed-point (identical on CPUs and GPUs) or floating-point (for reference) arithmetic

        Returns:
            [H, W, 3] uint8 RGB image (a torch tensor on the device of the planes; numpy arrays for numpy inputs)
        """
        import numpy as np

        numpy_inputs = isinstance(y, np.ndarray)
        y_samples, uv_samples = _as_tensor(y), _as_tensor(uv)
        _check(y_samples, uv_samples)
        rgb = _convert(y_samples, uv_samples, self, arithmetic)
        return rgb.numpy() if numpy_inputs else rgb

    @overload
    def nv12(self, nv12: np.ndarray, *, arithmetic: Literal["fixed", "float"] = "fixed") -> np.ndarray: ...

    @overload
    def nv12(self, nv12: torch.Tensor, *, arithmetic: Literal["fixed", "float"] = "fixed") -> torch.Tensor: ...

    def nv12(self, nv12: YuvArray, *, arithmetic: Literal["fixed", "float"] = "fixed") -> YuvArray:
        """Converts an 8-bit NV12 image ([H * 3/2, W] uint8: the luma plane followed by the interleaved chroma plane,
        the output of hardware decoders) to RGB, see :meth:`yuv420`"""
        import numpy as np

        numpy_inputs = isinstance(nv12, np.ndarray)
        samples = _as_tensor(nv12)
        rows, width = samples.shape
        height = rows * 2 // 3
        y, uv = samples[:height], samples[height:].reshape(height // 2, width // 2, 2)
        _check(y, uv)
        rgb = _convert(y, uv, self, arithmetic)
        return rgb.numpy() if numpy_inputs else rgb


_YuvMatrix = YuvToRgb.Matrix
_YuvRange = YuvToRgb.Range
_Rounding = YuvToRgb.Rounding


# H.273 matrix coefficients code points of the matrices
_H273_MATRICES: Dict[int, _YuvMatrix] = {
    1: _YuvMatrix.BT709,
    5: _YuvMatrix.BT601,
    6: _YuvMatrix.BT601,
    9: _YuvMatrix.BT2020_NCL,
}
_COLOR_RANGES: Dict[VideoEncoding.Color.Range, _YuvRange] = {
    VideoEncoding.Color.Range.LIMITED: _YuvRange.LIMITED,
    VideoEncoding.Color.Range.FULL: _YuvRange.FULL,
}


# (Kr, Kb) luma weights of the matrices
_LUMA_WEIGHTS: Dict[_YuvMatrix, Tuple[float, float]] = {
    _YuvMatrix.BT709: (0.2126, 0.0722),
    _YuvMatrix.BT601: (0.299, 0.114),
    _YuvMatrix.BT2020_NCL: (0.2627, 0.0593),
}

# Fixed-point precision of the coefficients (bits): products of 8-bit samples and coefficients fit into int32
_FIXED_BITS = 16


def _coefficients(conversion: YuvToRgb) -> Tuple[float, float, float, float, float, float, float]:
    """(luma offset, luma scale, chroma scale, R-Cr, G-Cb, G-Cr, B-Cb) mapping 8-bit samples to [0, 255] RGB"""
    kr, kb = _LUMA_WEIGHTS[conversion.matrix]
    kg = 1.0 - kr - kb
    if conversion.input_range is _YuvRange.LIMITED:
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


def _as_tensor(array: YuvArray) -> torch.Tensor:
    """A tensor of an array (without copies; read-only numpy arrays are fine, the conversions don't write to inputs)"""
    import warnings

    import torch

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.as_tensor(array)


def _check(y: torch.Tensor, uv: torch.Tensor) -> None:
    import torch

    if y.dtype != torch.uint8 or uv.dtype != torch.uint8:
        raise ValueError("YUV to RGB conversions take 8-bit (uint8) samples")
    height, width = y.shape
    if height % 2 or width % 2 or tuple(uv.shape) != (height // 2, width // 2, 2):
        raise ValueError(f"Invalid YUV 4:2:0 plane shapes {tuple(y.shape)} / {tuple(uv.shape)}")


def _convert(y: torch.Tensor, uv: torch.Tensor, conversion: YuvToRgb, arithmetic: str) -> torch.Tensor:
    import torch

    y_offset, y_scale, c_scale, r_cr, g_cb, g_cr, b_cb = _coefficients(conversion)
    height, width = y.shape
    # The chroma terms are computed at chroma resolution, and broadcast onto the 2x2 luma blocks of their samples:
    # luma [H/2, 2, W/2, 2, 1] + chroma [H/2, 1, W/2, 1, 3] -> RGB [H, W, 3]

    if arithmetic == "float":
        yf = (y.to(torch.float32) - y_offset) * y_scale
        cb = (uv[..., 0].to(torch.float32) - 128.0) * c_scale
        cr = (uv[..., 1].to(torch.float32) - 128.0) * c_scale
        if conversion.rounding is _Rounding.NEAREST:
            yf += 0.5
        chroma = torch.stack([r_cr * cr, -(g_cb * cb + g_cr * cr), b_cb * cb], dim=-1)
        rgb = yf.view(height // 2, 2, width // 2, 2, 1) + chroma[:, None, :, None, :]
        return rgb.floor_().clamp_(0.0, 255.0).to(torch.uint8).view(height, width, 3)
    if arithmetic != "fixed":
        raise ValueError(f"Invalid arithmetic {arithmetic!r}, expected 'fixed' or 'float'")

    def fixed(value: float) -> int:
        return int(round(value * (1 << _FIXED_BITS)))

    yi = (y.to(torch.int32) - int(y_offset)) * fixed(y_scale)
    if conversion.rounding is _Rounding.NEAREST:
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
