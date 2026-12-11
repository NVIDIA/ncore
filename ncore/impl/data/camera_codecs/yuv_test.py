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

import os

import numpy as np
import pytest
import torch

from ncore.impl.data.camera_codecs.video import VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb


Color = VideoEncoding.Color


def _nv12(y: np.ndarray, uv: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([y, uv.reshape(y.shape[0] // 2, y.shape[1])]))


def _reference(y: np.ndarray, uv: np.ndarray, conversion: YuvToRgb) -> np.ndarray:
    """The textbook conversion in float64"""
    kr, kb = (0.2126, 0.0722) if conversion.matrix is YuvToRgb.Matrix.BT709 else (0.299, 0.114)
    c = uv.repeat(2, 0).repeat(2, 1).astype(np.float64) - 128
    if conversion.range is YuvToRgb.Range.LIMITED:
        yn, c = (y - 16.0) / 219.0, c / 224.0
    else:
        yn, c = y / 255.0, c / 255.0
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


@pytest.mark.parametrize("matrix", list(YuvToRgb.Matrix))
@pytest.mark.parametrize("input_range", list(YuvToRgb.Range))
@pytest.mark.parametrize("rounding", list(YuvToRgb.Rounding))
def test_matches_the_reference(
    matrix: YuvToRgb.Matrix, input_range: YuvToRgb.Range, rounding: YuvToRgb.Rounding
) -> None:
    conversion = YuvToRgb(matrix, input_range, rounding)
    rgb = conversion.nv12(_nv12(_Y, _UV)).numpy().astype(int)
    reference = _reference(_Y, _UV, conversion)
    assert rgb.shape == (32, 48, 3)
    assert np.abs(rgb - reference).max() <= 1
    assert np.mean(rgb == reference) > 0.99


@pytest.mark.parametrize(
    "matrix, input_range, rgb",
    [
        (YuvToRgb.Matrix.BT709, YuvToRgb.Range.LIMITED, [255, 1, 0]),
        (YuvToRgb.Matrix.BT709, YuvToRgb.Range.FULL, [239, 15, 15]),
        (YuvToRgb.Matrix.BT601, YuvToRgb.Range.LIMITED, [233, 0, 2]),
        (YuvToRgb.Matrix.BT601, YuvToRgb.Range.FULL, [220, 0, 17]),
    ],
)
def test_reference_values(matrix: YuvToRgb.Matrix, input_range: YuvToRgb.Range, rgb: list) -> None:
    """BT.709 red (Y 63, U 102, V 240) converted with each matrix and range"""
    y, uv = np.full((2, 2), 63, dtype=np.uint8), np.array([[[102, 240]]], dtype=np.uint8)
    assert YuvToRgb(matrix, input_range).nv12(_nv12(y, uv))[0, 0].tolist() == rgb
    # (gray Y 125 limited: 126.92, rounded to 127, truncated to 126)
    y, uv = np.full((2, 2), 125, dtype=np.uint8), np.full((1, 1, 2), 128, dtype=np.uint8)
    for rounding, value in ((YuvToRgb.Rounding.NEAREST, 127), (YuvToRgb.Rounding.TRUNCATE, 126)):
        assert YuvToRgb(matrix, YuvToRgb.Range.LIMITED, rounding).nv12(_nv12(y, uv))[0, 0].tolist() == [value] * 3


def test_stream_color() -> None:
    """None converts with the stream's matrix / range, unstated ones with BT.709 / limited range"""
    nv12 = _nv12(_Y, _UV)
    stated = Color(Color.Matrix.BT601, Color.Range.FULL)
    expected = YuvToRgb(YuvToRgb.Matrix.BT601, YuvToRgb.Range.FULL).nv12(nv12)
    assert torch.equal(YuvToRgb().nv12(nv12, stated), expected)
    assert torch.equal(YuvToRgb().nv12(nv12), YuvToRgb(YuvToRgb.Matrix.BT709, YuvToRgb.Range.LIMITED).nv12(nv12))
    assert torch.equal(
        YuvToRgb(range=YuvToRgb.Range.LIMITED).nv12(nv12, stated), YuvToRgb(YuvToRgb.Matrix.BT601).nv12(nv12)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or os.environ.get("NCORE_NO_GPU_TESTS") == "1", reason="requires a GPU"
)
def test_identical_on_the_gpu() -> None:
    nv12 = _nv12(_Y, _UV)
    assert torch.equal(YuvToRgb().nv12(nv12.cuda()).cpu(), YuvToRgb().nv12(nv12))
