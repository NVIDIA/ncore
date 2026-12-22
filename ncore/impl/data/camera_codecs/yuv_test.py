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


import cv2
import numpy as np
import PIL.Image as PILImage
import pytest
import torch

from ncore.impl.data.camera_codecs.testing import gpu_tests_enabled
from ncore.impl.data.camera_codecs.video import VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb


Color = VideoEncoding.Color


#: The stated matrices and ranges
_MATRICES = [matrix for matrix in Color.Matrix if matrix not in (Color.Matrix.UNSPECIFIED, Color.Matrix.IDENTITY)]
_RANGES = [sample_range for sample_range in Color.Range if sample_range is not Color.Range.UNSPECIFIED]


def _nv12(y: np.ndarray, uv: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([y, uv.reshape(y.shape[0] // 2, y.shape[1])]))


def _p016(y: np.ndarray, uv: np.ndarray, bit_depth: int) -> torch.Tensor:
    """P016 samples (MSB-aligned) of samples of ``bit_depth`` bits, as int32"""
    return torch.from_numpy(np.concatenate([y, uv.reshape(y.shape[0] // 2, y.shape[1])]).astype(np.int32)) << (
        16 - bit_depth
    )


def _reference(y: np.ndarray, uv: np.ndarray, conversion: YuvToRgb, bit_depth: int = 8) -> np.ndarray:
    """The textbook conversion in float64 (H.273: limited range scaled by 2^(n - 8), full range to 2^n - 1)"""
    kr, kb = (0.2126, 0.0722) if conversion.matrix is Color.Matrix.BT709 else (0.299, 0.114)
    scale = 1 << (bit_depth - 8)
    c = uv.repeat(2, 0).repeat(2, 1).astype(np.float64) - 128 * scale
    if conversion.sample_range is Color.Range.LIMITED:
        yn, c = (y - 16.0 * scale) / (219.0 * scale), c / (224.0 * scale)
    else:
        yn, c = y / ((1 << bit_depth) - 1), c / ((1 << bit_depth) - 1)
    pb, pr = c[..., 0], c[..., 1]
    kg = 1 - kr - kb
    rgb = np.stack(
        [
            yn + (2 - 2 * kr) * pr,
            yn - (kb / kg) * (2 - 2 * kb) * pb - (kr / kg) * (2 - 2 * kr) * pr,
            yn + (2 - 2 * kb) * pb,
        ],
        -1,
    )
    rgb = np.clip(rgb, 0, 1) * 255
    return (np.floor(rgb + 0.5) if conversion.rounding is YuvToRgb.Rounding.NEAREST else np.floor(rgb)).astype(int)


_RNG = np.random.default_rng(0)
_Y = _RNG.integers(0, 256, (32, 48), dtype=np.uint8)
_UV = _RNG.integers(0, 256, (16, 24, 2), dtype=np.uint8)


@pytest.mark.parametrize("matrix", _MATRICES)
@pytest.mark.parametrize("input_range", _RANGES)
@pytest.mark.parametrize("rounding", list(YuvToRgb.Rounding))
def test_matches_the_reference(matrix: Color.Matrix, input_range: Color.Range, rounding: YuvToRgb.Rounding) -> None:
    conversion = YuvToRgb(matrix, input_range, rounding)
    rgb = conversion.nv12(_nv12(_Y, _UV)).numpy().astype(int)
    reference = _reference(_Y, _UV, conversion)
    assert rgb.shape == (32, 48, 3)
    assert np.abs(rgb - reference).max() <= 1
    assert np.mean(rgb == reference) > 0.99


@pytest.mark.parametrize("bit_depth", [10, 12])
@pytest.mark.parametrize("matrix", _MATRICES)
@pytest.mark.parametrize("input_range", _RANGES)
def test_high_bit_depths_match_the_reference(bit_depth: int, matrix: Color.Matrix, input_range: Color.Range) -> None:
    """P016 images of 10 / 12-bit streams (also as int16 views of the samples, as torch < 2.3 has no uint16)"""
    y = _RNG.integers(0, 1 << bit_depth, (32, 48))
    uv = _RNG.integers(0, 1 << bit_depth, (16, 24, 2))
    conversion = YuvToRgb(matrix, input_range)
    reference = _reference(y, uv, conversion, bit_depth)
    p016 = _p016(y, uv, bit_depth)
    rgb = conversion.p016(p016, bit_depth).numpy().astype(int)
    assert np.abs(rgb - reference).max() <= 1
    assert np.mean(rgb == reference) > 0.99
    int16_view = torch.from_numpy(p016.numpy().astype(np.uint16).view(np.int16))
    assert torch.equal(conversion.p016(int16_view, bit_depth), conversion.p016(p016, bit_depth))
    # The same image at 8 bits (the low bits dropped) converts to about the same colours
    rgb8 = conversion.nv12(_nv12((y >> (bit_depth - 8)).astype(np.uint8), (uv >> (bit_depth - 8)).astype(np.uint8)))
    assert np.abs(rgb8.numpy().astype(int) - rgb).max() <= 3


@pytest.mark.parametrize(
    "matrix, input_range, rgb",
    [
        (Color.Matrix.BT709, Color.Range.LIMITED, [255, 1, 0]),
        (Color.Matrix.BT709, Color.Range.FULL, [239, 15, 15]),
        (Color.Matrix.BT601, Color.Range.LIMITED, [233, 0, 2]),
        (Color.Matrix.BT601, Color.Range.FULL, [220, 0, 17]),
    ],
)
def test_reference_values(matrix: Color.Matrix, input_range: Color.Range, rgb: list) -> None:
    """BT.709 red (Y 63, U 102, V 240) converted with each matrix and range"""
    y, uv = np.full((2, 2), 63, dtype=np.uint8), np.array([[[102, 240]]], dtype=np.uint8)
    assert YuvToRgb(matrix, input_range).nv12(_nv12(y, uv))[0, 0].tolist() == rgb
    # Gray Y 125 limited: 126.92, rounded to 127, truncated to 126
    y, uv = np.full((2, 2), 125, dtype=np.uint8), np.full((1, 1, 2), 128, dtype=np.uint8)
    for rounding, value in ((YuvToRgb.Rounding.NEAREST, 127), (YuvToRgb.Rounding.TRUNCATE, 126)):
        assert YuvToRgb(matrix, Color.Range.LIMITED, rounding).nv12(_nv12(y, uv))[0, 0].tolist() == [value] * 3


def test_independent_implementations() -> None:
    """The conversions agree with independent implementations where one exists: OpenCV's NV12 to RGB (BT.601 limited
    range) and PIL's YCbCr to RGB (JPEG: BT.601 full range); OpenCV of in-range samples only (it clamps out-of-range
    intermediate values differently)"""
    rng = np.random.default_rng(1)
    y, uv = rng.integers(16, 236, (64, 96), dtype=np.uint8), rng.integers(16, 241, (32, 48, 2), dtype=np.uint8)
    nv12 = _nv12(y, uv)
    opencv = cv2.cvtColor(nv12.numpy(), cv2.COLOR_YUV2RGB_NV12).astype(int)
    limited = YuvToRgb(Color.Matrix.BT601, Color.Range.LIMITED).nv12(nv12).numpy().astype(int)
    assert np.abs(limited - opencv).max() <= 1
    y, uv = rng.integers(0, 256, (64, 96), dtype=np.uint8), rng.integers(0, 256, (32, 48, 2), dtype=np.uint8)
    ycbcr = np.concatenate([y[..., None], uv.repeat(2, 0).repeat(2, 1)], axis=-1)
    pil = np.asarray(PILImage.fromarray(ycbcr, "YCbCr").convert("RGB")).astype(int)
    full = YuvToRgb(Color.Matrix.BT601, Color.Range.FULL).nv12(_nv12(y, uv)).numpy().astype(int)
    assert np.abs(full - pil).max() <= 1


def test_stream_color() -> None:
    """None converts with the stream's matrix / range, unstated ones with BT.709 / limited range"""
    nv12 = _nv12(_Y, _UV)
    stated = Color(Color.Matrix.BT601, Color.Range.FULL)
    expected = YuvToRgb(Color.Matrix.BT601, Color.Range.FULL).nv12(nv12)
    assert torch.equal(YuvToRgb().nv12(nv12, stated), expected)
    assert torch.equal(YuvToRgb().nv12(nv12), YuvToRgb(Color.Matrix.BT709, Color.Range.LIMITED).nv12(nv12))
    assert torch.equal(
        YuvToRgb(sample_range=Color.Range.LIMITED).nv12(nv12, stated), YuvToRgb(Color.Matrix.BT601).nv12(nv12)
    )


@pytest.mark.skipif(not gpu_tests_enabled(), reason="requires a GPU")
def test_identical_on_the_gpu() -> None:
    nv12 = _nv12(_Y, _UV)
    assert torch.equal(YuvToRgb().nv12(nv12.cuda()).cpu(), YuvToRgb().nv12(nv12))


def test_output_bit_depth() -> None:
    assert YuvToRgb(output_bit_depth=8).nv12(_nv12(_Y, _UV)).dtype == torch.uint8
    with pytest.raises(ValueError, match="8-bit RGB only, got output_bit_depth=16"):
        YuvToRgb(output_bit_depth=16)


@pytest.mark.parametrize(
    "parameters", [{"matrix": Color.Matrix.UNSPECIFIED}, {"sample_range": Color.Range.UNSPECIFIED}]
)
def test_unspecified_conversions(parameters: dict) -> None:
    with pytest.raises(ValueError, match="not UNSPECIFIED"):
        YuvToRgb(**parameters)


def test_identity_matrix_is_not_converted() -> None:
    """The identity matrix (RGB coded as YUV 4:4:4) is no YUV matrix: YuvToRgb rejects it, as stated and as parameter"""
    nv12 = torch.zeros((6, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="IDENTITY"):
        YuvToRgb().nv12(nv12, Color(Color.Matrix.IDENTITY, Color.Range.FULL))
    with pytest.raises(ValueError, match="IDENTITY"):
        YuvToRgb(Color.Matrix.IDENTITY)
