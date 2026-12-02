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

"""YUV to RGB conversions of decoded video frames"""

from __future__ import annotations

import subprocess
import sys
import unittest
import warnings

from typing import Any, Tuple

import numpy as np
import torch

from parameterized import parameterized

from ncore.impl.data import yuv
from ncore.impl.data.video import ColorInfo, ColorRange
from ncore.impl.data.yuv import Rounding, YuvMatrix, YuvRange, YuvToRgb


CUDA = torch.cuda.is_available()


def _frame(y: int, u: int, v: int, height: int = 2, width: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.full((height, width), y, dtype=torch.uint8),
        torch.tensor([u, v], dtype=torch.uint8).repeat(height // 2, width // 2, 1),
    )


def _random_frame(seed: int = 0, height: int = 64, width: int = 96) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    return (
        torch.from_numpy(rng.integers(0, 256, (height, width), dtype=np.uint8)),
        torch.from_numpy(rng.integers(0, 256, (height // 2, width // 2, 2), dtype=np.uint8)),
    )


def _float64_reference(y: np.ndarray, uv: np.ndarray, conversion: YuvToRgb) -> np.ndarray:
    """Textbook conversion in float64 (independent of the implementation)"""
    kr, kb = {
        YuvMatrix.BT709: (0.2126, 0.0722),
        YuvMatrix.BT601: (0.299, 0.114),
        YuvMatrix.BT2020_NCL: (0.2627, 0.0593),
    }[conversion.matrix]
    kg = 1 - kr - kb
    c = uv.repeat(2, 0).repeat(2, 1).astype(np.float64) - 128
    if conversion.input_range is YuvRange.LIMITED:
        yn, c = (y - 16.0) / 219.0, c / 224.0
    else:
        yn, c = y / 255.0, c / 255.0
    pb, pr = c[..., 0], c[..., 1]
    rgb = np.stack(
        [
            yn + (2 - 2 * kr) * pr,
            yn - (kb / kg) * (2 - 2 * kb) * pb - (kr / kg) * (2 - 2 * kr) * pr,
            yn + (2 - 2 * kb) * pb,
        ],
        -1,
    )
    rgb = np.clip(rgb, 0, 1) * 255
    return (np.floor(rgb + 0.5) if conversion.rounding is Rounding.NEAREST else np.floor(rgb)).astype(np.uint8)


def _convert_frame(planes: Tuple[torch.Tensor, torch.Tensor], conversion: YuvToRgb, **kwargs: Any) -> torch.Tensor:
    return yuv.yuv420_to_rgb(planes[0], planes[1], conversion, **kwargs)


CONVERSIONS = [
    YuvToRgb(matrix, input_range, rounding) for matrix in YuvMatrix for input_range in YuvRange for rounding in Rounding
]


class TestYuvToRgbOptions(unittest.TestCase):
    def test_parse(self) -> None:
        self.assertEqual(YuvToRgb.parse("bt709-limited"), YuvToRgb(YuvMatrix.BT709, YuvRange.LIMITED))
        self.assertEqual(
            YuvToRgb.parse("bt601-full-truncate"), YuvToRgb(YuvMatrix.BT601, YuvRange.FULL, Rounding.TRUNCATE)
        )
        self.assertEqual(YuvToRgb.parse("bt2020-limited-nearest").matrix, YuvMatrix.BT2020_NCL)
        for conversion in CONVERSIONS:
            self.assertEqual(YuvToRgb.parse(conversion.name), conversion)
        for invalid in ("bt709", "bt708-limited", "bt709-tv", "bt709-limited-up", ""):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "YUV to RGB"):
                YuvToRgb.parse(invalid)

    def test_resolution_from_the_stream(self) -> None:
        """Stated stream fields win over fallbacks, overrides win over the stream"""
        stream = ColorInfo(matrix=6, range=ColorRange.FULL)
        self.assertEqual(yuv.resolve(stream), YuvToRgb(YuvMatrix.BT601, YuvRange.FULL))
        # (PAI-like streams state their range only: the matrix falls back)
        self.assertEqual(yuv.resolve(ColorInfo(range=ColorRange.LIMITED)), YuvToRgb(YuvMatrix.BT709, YuvRange.LIMITED))
        self.assertEqual(yuv.resolve(ColorInfo()), YuvToRgb(YuvMatrix.BT709, YuvRange.LIMITED))
        self.assertEqual(
            yuv.resolve(ColorInfo(), fallback_matrix=YuvMatrix.BT601, fallback_range=YuvRange.FULL),
            YuvToRgb(YuvMatrix.BT601, YuvRange.FULL),
        )
        self.assertEqual(
            yuv.resolve(stream, override_matrix=YuvMatrix.BT709, rounding=Rounding.TRUNCATE),
            YuvToRgb(YuvMatrix.BT709, YuvRange.FULL, Rounding.TRUNCATE),
        )
        self.assertEqual(yuv.resolve(stream, override_range=YuvRange.LIMITED).input_range, YuvRange.LIMITED)
        self.assertEqual(yuv.resolve(ColorInfo(matrix=9)).matrix, YuvMatrix.BT2020_NCL)

    def test_unsupported_stream_matrices_require_an_override(self) -> None:
        with self.assertRaisesRegex(ValueError, "matrix coefficients 4"):
            yuv.resolve(ColorInfo(matrix=4))
        self.assertEqual(yuv.resolve(ColorInfo(matrix=4), override_matrix=YuvMatrix.BT601).matrix, YuvMatrix.BT601)

    def test_without_fallbacks_unspecified_fields_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "matrix"):
            yuv.resolve(ColorInfo(range=ColorRange.LIMITED), fallback_matrix=None)
        with self.assertRaisesRegex(ValueError, "range"):
            yuv.resolve(ColorInfo(matrix=1), fallback_range=None)


class TestYuvToRgbConversion(unittest.TestCase):
    @parameterized.expand([(c.name,) for c in CONVERSIONS])
    def test_float_matches_the_float64_reference(self, name: str) -> None:
        conversion = YuvToRgb.parse(name)
        y, uv = _random_frame()
        rgb = yuv.yuv420_to_rgb(y, uv, conversion, arithmetic="float")
        expected = _float64_reference(y.numpy(), uv.numpy(), conversion)
        # (float32 vs. float64: samples exactly at rounding boundaries may differ by one)
        self.assertLessEqual(np.abs(rgb.numpy().astype(int) - expected.astype(int)).max(), 1)
        self.assertGreater((rgb.numpy() == expected).mean(), 0.999)

    @parameterized.expand([(c.name,) for c in CONVERSIONS])
    def test_fixed_point_is_within_one_of_the_reference(self, name: str) -> None:
        conversion = YuvToRgb.parse(name)
        y, uv = _random_frame(1)
        rgb = yuv.yuv420_to_rgb(y, uv, conversion)
        expected = _float64_reference(y.numpy(), uv.numpy(), conversion)
        self.assertLessEqual(np.abs(rgb.numpy().astype(int) - expected.astype(int)).max(), 1)

    def test_reference_levels(self) -> None:
        for name, black, white in (
            ("bt709-limited", 16, 235),
            ("bt601-limited", 16, 235),
            ("bt709-full", 0, 255),
            ("bt601-full", 0, 255),
        ):
            conversion = YuvToRgb.parse(name)
            for arithmetic in ("fixed", "float"):
                with self.subTest(conversion=name, arithmetic=arithmetic):
                    rgb = _convert_frame(_frame(black, 128, 128), conversion, arithmetic=arithmetic)
                    self.assertEqual((rgb.shape, rgb.dtype), ((2, 4, 3), torch.uint8))
                    self.assertEqual(int(rgb.max()), 0)
                    self.assertEqual(int(_convert_frame(_frame(white, 128, 128), conversion).min()), 255)

    def test_full_range_conversion_of_limited_video_keeps_black_at_16(self) -> None:
        """The documented pitfall: converting limited-range video as full range doesn't stretch its levels"""
        rgb = _convert_frame(_frame(16, 128, 128), YuvToRgb.parse("bt709-full"))
        self.assertEqual(int(rgb.max()), 16)

    def test_matrices_differ(self) -> None:
        """A saturated red (BT.709 limited: Y=63, U=102, V=240, rounded from 62.56 / 102.34 / 240) converts to (nearly)
        pure red with its own matrix only"""
        y, uv = _frame(63, 102, 240)
        bt709 = yuv.yuv420_to_rgb(y, uv, YuvToRgb.parse("bt709-limited"))[0, 0].to(torch.int32)
        self.assertLessEqual(int((bt709 - torch.tensor([255, 0, 0])).abs().max()), 1)
        bt601 = yuv.yuv420_to_rgb(y, uv, YuvToRgb.parse("bt601-limited"))[0, 0].to(torch.int32)
        self.assertGreater(int((bt601 - torch.tensor([255, 0, 0])).abs().max()), 10)

    def test_truncation(self) -> None:
        """Truncating rounds fractional results down, nearest rounding rounds them to the closest value"""
        y, uv = _random_frame(5)
        nearest = yuv.yuv420_to_rgb(y, uv, YuvToRgb.parse("bt709-limited")).to(torch.int32)
        truncate = yuv.yuv420_to_rgb(y, uv, YuvToRgb.parse("bt709-limited-truncate")).to(torch.int32)
        self.assertTrue(bool(((nearest - truncate) >= 0).all()) and bool(((nearest - truncate) <= 1).all()))
        self.assertTrue(bool((nearest != truncate).any()))

    def test_chroma_is_upsampled_per_2x2_block(self) -> None:
        y = torch.full((2, 4), 128, dtype=torch.uint8)
        uv = torch.tensor([[[128, 128], [128, 240]]], dtype=torch.uint8)
        rgb = yuv.yuv420_to_rgb(y, uv, YuvToRgb.parse("bt709-full"))
        self.assertTrue(bool((rgb[:, :2] == rgb[0, 0]).all()))
        self.assertGreater(int(rgb[0, 2, 0]), int(rgb[0, 0, 0]))

    def test_nv12_input(self) -> None:
        """Decoders return NV12 frames: the luma plane followed by the interleaved chroma plane, [H * 3 / 2, W]"""
        y, uv = _random_frame(2)
        nv12 = torch.cat([y, uv.reshape(y.shape[0] // 2, y.shape[1])])
        conversion = YuvToRgb.parse("bt709-limited")
        self.assertTrue(bool((yuv.nv12_to_rgb(nv12, conversion) == yuv.yuv420_to_rgb(y, uv, conversion)).all()))

    def test_numpy_inputs(self) -> None:
        """numpy inputs (also read-only ones, e.g., of decoders' buffers) convert to numpy outputs, without warnings"""
        y, uv = _random_frame(3)
        conversion = YuvToRgb.parse("bt601-limited")
        y_np, uv_np = y.numpy().copy(), uv.numpy().copy()
        y_np.setflags(write=False)
        uv_np.setflags(write=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rgb = yuv.yuv420_to_rgb(y_np, uv_np, conversion)
        self.assertIsInstance(rgb, np.ndarray)
        self.assertTrue(bool((torch.as_tensor(rgb) == yuv.yuv420_to_rgb(y, uv, conversion)).all()))

    def test_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            yuv.yuv420_to_rgb(
                torch.zeros((2, 4), dtype=torch.uint8),
                torch.zeros((2, 2, 2), dtype=torch.uint8),
                YuvToRgb.parse("bt709-full"),
            )
        with self.assertRaisesRegex(ValueError, "uint8"):
            yuv.yuv420_to_rgb(torch.zeros((2, 4)), torch.zeros((1, 2, 2)), YuvToRgb.parse("bt709-full"))

    @unittest.skipUnless(CUDA, "requires a GPU")
    def test_gpu_conversion_is_identical_to_cpu(self) -> None:
        """Fixed-point conversions are integer arithmetic: identical on CPU and GPU"""
        y, uv = _random_frame(4, 1080, 1920)
        for conversion in CONVERSIONS:
            gpu = yuv.yuv420_to_rgb(y.cuda(), uv.cuda(), conversion)
            self.assertEqual(gpu.device.type, "cuda")
            self.assertTrue(bool((gpu.cpu() == yuv.yuv420_to_rgb(y, uv, conversion)).all()), conversion.name)


class TestTorchImports(unittest.TestCase):
    def test_data_apis_dont_import_torch(self) -> None:
        """Importing the data APIs (incl. decoders and video components) doesn't import torch (slow to import)"""
        code = (
            "import sys\n"
            "import ncore.impl.data.compat, ncore.impl.data.decoders, ncore.impl.data.video, ncore.impl.data.yuv\n"
            "import ncore.impl.data.v4.components, ncore.impl.data.v4.compat\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
