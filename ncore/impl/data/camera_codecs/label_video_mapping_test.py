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

from typing import Dict, List, Tuple, Union

import numpy as np
import pytest
import torch

from ncore.impl.data.camera_codecs.label_video_mapping import (
    CompressedMask,
    Planes,
    ValueMapping,
    fill_invalid,
    pack_mask,
    pack_planes,
    raw_frames,
    unpack_mask,
    unpack_planes,
)


Kind = ValueMapping.Kind

#: Mappings of the tests: each kind at each bit depth, with typical ranges
_MAPPINGS = [
    ValueMapping(kind, bits, lo, hi)
    for bits in (8, 10, 12)
    for kind, lo, hi in [
        (Kind.LINEAR, -256.0, 256.0),
        (Kind.LOG, 0.25, 1024.0),
        (Kind.INVERSE, 0.5, 1000.0),
        (Kind.IDENTITY, 0.0, float((1 << bits) - 1)),
    ]
]


def _ids(mapping: ValueMapping) -> str:
    return f"{mapping.kind.value}{mapping.bits}"


def _devices() -> List[str]:
    gpu = os.environ.get("NCORE_NO_GPU_TESTS", "0") not in ("1", "true", "True", "TRUE") and torch.cuda.is_available()
    return ["cpu", "cuda"] if gpu else ["cpu"]


def _values(mapping: ValueMapping, shape=(3, 37, 53), seed=0) -> np.ndarray:
    """Values covering the range densely (and every code exactly, by the code table, plus the boundaries)"""
    rng = np.random.default_rng(seed)
    if mapping.kind is Kind.IDENTITY:
        return rng.integers(0, mapping.max_code + 1, size=shape).astype(np.uint16)
    t = rng.random(shape)
    values = mapping.table[0] + t * (mapping.table[-1] - mapping.table[0])
    if mapping.kind in (Kind.LOG, Kind.INVERSE):
        values = mapping.lo * np.exp(t * np.log(mapping.hi / mapping.lo))
    flat = values.reshape(-1)
    n = min(flat.size, mapping.max_code + 1)
    flat[:n] = mapping.table[:n]
    flat[n : n + min(flat.size - n, mapping.max_code)] = mapping.boundaries[: min(flat.size - n, mapping.max_code)]
    return values.astype(np.float64)


@pytest.mark.parametrize("mapping", _MAPPINGS, ids=_ids)
def test_codes_round_trip(mapping: ValueMapping) -> None:
    """Every code decodes to its table value and encodes back to itself; values encode to the nearest code"""
    codes = np.arange(mapping.max_code + 1, dtype=np.uint16)
    table = mapping.decode(codes, np.float64)
    np.testing.assert_array_equal(table, mapping.table)
    if mapping.kind is Kind.IDENTITY:
        np.testing.assert_array_equal(mapping.encode(codes).codes, codes)
        return
    np.testing.assert_array_equal(mapping.encode(table).codes, codes)
    # values on a decision boundary round up (ties up): boundary k is the lowest value of code k + 1
    np.testing.assert_array_equal(mapping.encode(mapping.boundaries).codes, codes[1:])
    # the error of values is at most half the step around them (in the mapping's domain: t)
    values = _values(mapping)
    encoded = mapping.encode(values)
    assert encoded.clipped == 0
    decoded = mapping.decode(encoded.codes, np.float64)
    t = {
        Kind.LINEAR: lambda v: (v - mapping.lo) / (mapping.hi - mapping.lo),
        Kind.LOG: lambda v: np.log(v / mapping.lo) / np.log(mapping.hi / mapping.lo),
        Kind.INVERSE: lambda v: (1 / mapping.lo - 1 / v) / (1 / mapping.lo - 1 / mapping.hi),
    }[mapping.kind]
    assert np.abs(t(decoded) - t(values)).max() * mapping.max_code <= 0.5 + 1e-9


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_relative_step_of_log_mappings(bits: int) -> None:
    """Log mappings have a constant relative step: consecutive codes' values differ by a factor exp(ln(hi / lo) / M)
    (12-bit, 0.25 to 256 m: 0.17 %)"""
    mapping = ValueMapping(Kind.LOG, bits, 0.25, 256.0)
    ratios = mapping.table[1:] / mapping.table[:-1]
    np.testing.assert_allclose(ratios, np.exp(np.log(1024.0) / mapping.max_code), rtol=1e-12)
    for value in (0.5, 10.0, 100.0):
        code = int(np.searchsorted(mapping.boundaries, value, side="right"))
        assert mapping.step_at(value) == pytest.approx(mapping.table[code] - mapping.table[code - 1], rel=1e-12)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("mapping", _MAPPINGS, ids=_ids)
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_numpy_and_torch_identical(mapping: ValueMapping, device: str, dtype: str) -> None:
    """Torch inputs encode as their numpy arrays; torch codes decode identically on their device (CPU and GPU)"""
    values = _values(mapping, (2, 41, 67, 3), seed=1)
    if mapping.kind is not Kind.IDENTITY:
        values = values.astype(dtype)
        values[0, :5] = np.nan
        values[1, 7, :9, 1] = np.inf
        values[1, -3:, -4:] = mapping.hi * 3  # clipped
    valid = np.random.default_rng(2).random(values.shape[:-1]) > 0.3
    numpy_result = mapping.encode(values, valid)
    # (ids as int32: torch < 2.3 has no uint16 tensors)
    torch_values = torch.from_numpy(values.astype(np.int32) if mapping.kind is Kind.IDENTITY else values)
    torch_result = mapping.encode(torch_values.to(device), torch.from_numpy(valid).to(device))
    np.testing.assert_array_equal(torch_result.codes, numpy_result.codes)
    np.testing.assert_array_equal(torch_result.valid, numpy_result.valid)
    assert torch_result.clipped == numpy_result.clipped
    filled = fill_invalid(numpy_result.codes, numpy_result.valid)
    out_dtype = np.float16 if dtype == "float16" else np.float32
    torch_filled = torch.from_numpy(filled.astype(np.int16)).to(device)
    for valid_of_decode in (None, valid, torch.from_numpy(valid).to(device)):
        torch_decoded = mapping.decode(torch_filled, out_dtype, valid_of_decode, -1.0)
        assert str(torch_decoded.device).startswith(device)
        expected = mapping.decode(filled, out_dtype, None if valid_of_decode is None else valid, -1.0)
        np.testing.assert_array_equal(torch_decoded.cpu().numpy(), expected)


@pytest.mark.parametrize("device", _devices())
def test_unsigned_values_of_torch_codes(device: str) -> None:
    """uint16 labels decoded from torch codes: int32 tensors of the same values (torch has no uint16 indexing)"""
    mapping = ValueMapping(Kind.IDENTITY, 12, 0.0, 4095.0)
    codes = np.array([[0, 1, 4095]], dtype=np.int32)
    values = mapping.decode(torch.from_numpy(codes).to(device), np.uint16)
    assert values.dtype == torch.int32 and str(values.device).startswith(device)
    np.testing.assert_array_equal(values.cpu().numpy(), mapping.decode(codes, np.uint16))
    assert mapping.decode(torch.from_numpy(codes), np.uint8).dtype == torch.uint8


@pytest.mark.parametrize("device", _devices())
def test_codes_outside_the_range_decode_to_the_nearest_code(device: str) -> None:
    mapping = ValueMapping(Kind.LINEAR, 10, 0.0, 1023.0)
    codes = np.array([-5, -1, 0, 1, 1022, 1023, 1024, 65535], dtype=np.int64)
    expected = np.array([0, 0, 0, 1, 1022, 1023, 1023, 1023], dtype=np.float32)
    np.testing.assert_array_equal(mapping.decode(codes), expected)
    np.testing.assert_array_equal(mapping.decode(torch.from_numpy(codes).to(device)).cpu().numpy(), expected)


def test_invalid_and_clipped_values() -> None:
    mapping = ValueMapping(Kind.LOG, 12, 0.25, 256.0)
    values = np.array([[0.0, np.nan, 0.1, 1.0], [np.inf, 300.0, 256.0, 0.25]], dtype=np.float32)
    valid = values > 0
    encoded = mapping.encode(values, valid)
    # invalid: 0 (masked) and non-finite values; clipped: 0.1 and 300 (valid, outside the range)
    np.testing.assert_array_equal(encoded.valid, [[False, False, True, True], [False, True, True, True]])
    assert encoded.clipped == 2
    np.testing.assert_array_equal(encoded.codes, [[0, 0, 0, encoded.codes[0, 3]], [0, 4095, 4095, 0]])
    decoded = mapping.decode(encoded.codes, np.float32, encoded.valid, float("nan"))
    assert np.isnan(decoded[0, :2]).all() and np.isnan(decoded[1, 0])
    assert decoded[0, 2] == np.float32(0.25) and decoded[1, 1] == np.float32(256.0)
    assert mapping.decode(encoded.codes, np.float32, encoded.valid, 0.0)[1, 0] == 0.0


def test_identity_mappings_clip_ids_to_their_range() -> None:
    """Ids outside [lo, hi] (also beyond the bit depth, or negative) are counted and clipped to the range, as values of
    the other kinds; invalid pixels aren't counted"""
    mapping = ValueMapping(Kind.IDENTITY, 8, 0.0, 200.0)
    encoded = mapping.encode(np.array([[0, 200, 220, 256, 999]], dtype=np.int32))
    assert encoded.clipped == 3
    np.testing.assert_array_equal(encoded.codes, [[0, 200, 200, 200, 200]])
    encoded = ValueMapping(Kind.IDENTITY, 8, 5.0, 255.0).encode(torch.tensor([[-1, 3, 7]]))
    assert encoded.clipped == 2
    np.testing.assert_array_equal(encoded.codes, [[5, 5, 7]])
    with pytest.raises(ValueError, match="integer values"):
        mapping.encode(np.array([[0.0, 1.0]]))
    encoded = mapping.encode(np.array([[0, 999]], dtype=np.int32), np.array([[True, False]]))
    np.testing.assert_array_equal(encoded.codes, [[0, 0]])
    assert encoded.clipped == 0
    with pytest.raises(ValueError, match=r"IDENTITY mappings map ids in \[0, 255\]"):
        ValueMapping(Kind.IDENTITY, 8, 0.0, 256.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(kind=Kind.LINEAR, bits=16), "bits"),
        (dict(kind=Kind.LINEAR, bits=12, lo=1.0, hi=1.0), "lo < hi"),
        (dict(kind=Kind.LOG, bits=12, lo=0.0, hi=10.0), "positive range"),
        (dict(kind=Kind.INVERSE, bits=12, lo=-1.0, hi=10.0), "positive range"),
        (dict(kind=Kind.LINEAR, bits=12, lo=0.0, hi=float("inf")), "finite"),
        (dict(kind="log", bits=12, lo=1.0, hi=10.0), "ValueMapping.Kind"),
    ],
)
def test_invalid_mappings(kwargs: Dict[str, Union[Kind, str, int, float]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ValueMapping(**kwargs)  # ty: ignore[invalid-argument-type]  (deliberately ill-typed arguments)


def test_fill_invalid() -> None:
    # a 2x2 block: invalid pixels get the mean of its valid codes, rounded half up ((1 + 2) / 2 -> 2)
    block = fill_invalid(np.array([[1, 2], [0, 0]], np.uint16), np.array([[True, True], [False, False]]))
    np.testing.assert_array_equal(block, [[1, 2], [2, 2]])
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 4096, size=(2, 33, 47)).astype(np.uint16)
    valid = rng.random(codes.shape) > 0.6
    valid[1] = False  # a frame without valid pixels
    filled = fill_invalid(codes, valid)
    assert filled.dtype == np.uint16
    np.testing.assert_array_equal(filled[valid], codes[valid])
    np.testing.assert_array_equal(filled[1], 0)
    # invalid pixels take values from the range of their valid neighbours (smooth: a constant field stays constant)
    constant = np.full((19, 23), 1234, dtype=np.uint16)
    holes = rng.random(constant.shape) > 0.5
    np.testing.assert_array_equal(fill_invalid(constant, holes), constant)
    # all valid: unchanged copy
    np.testing.assert_array_equal(fill_invalid(codes[0], np.ones(codes.shape[1:], bool)), codes[0])
    # fills are means of valid codes: within their range (no new extremes), and near the valid codes around holes
    ramp = np.tile(np.arange(64, dtype=np.int32) * 8, (16, 1))
    mask = np.ones(ramp.shape, bool)
    mask[:, 20:40] = False
    ramp_filled = fill_invalid(ramp, mask)
    assert np.min(ramp_filled) >= 0 and np.max(ramp_filled) <= 63 * 8
    assert 0 < np.min(ramp_filled[:, 20:40]) and np.max(ramp_filled[:, 20:40]) < 63 * 8
    np.testing.assert_array_equal(ramp_filled[:, :20], ramp[:, :20])
    with pytest.raises(ValueError, match="doesn't match"):
        fill_invalid(codes, valid[:, 1:])


@pytest.mark.parametrize("shape", [(720, 1280), (5, 3), (1, 1), (7, 13)])
def test_mask_round_trip(shape: Tuple[int, int]) -> None:
    """Masks packed along W (numpy.packbits, the stored rows), compressed in memory; all-valid masks: None"""
    rng = np.random.default_rng(4)
    for valid in (rng.random(shape) > 0.5, np.zeros(shape, bool), np.ones(shape, bool)):
        packed = pack_mask(valid)
        assert (packed is None) == bool(valid.all())
        if packed is not None:
            assert packed.shape == (shape[0], (shape[1] + 7) // 8) and packed.dtype == np.uint8
            np.testing.assert_array_equal(packed, np.packbits(valid, axis=-1))
        np.testing.assert_array_equal(unpack_mask(packed, shape), valid)
        compressed = CompressedMask.of(valid)
        assert (compressed is None) == bool(valid.all())
        if compressed is not None and packed is not None:
            assert compressed.shape == shape
            np.testing.assert_array_equal(compressed.packed(), packed)
            np.testing.assert_array_equal(compressed.unpacked(), valid)
    with pytest.raises(ValueError, match="doesn't match"):
        unpack_mask(pack_mask(np.zeros((4, 4), bool)), (8, 8))
    with pytest.raises(ValueError, match="bool"):
        pack_mask(np.zeros((4, 4), np.uint8))


@pytest.mark.parametrize("bits", [8, 10, 12])
def test_planes(bits: int) -> None:
    grey = 1 << (bits - 1)
    rng = np.random.default_rng(5)
    scalar = rng.integers(0, 1 << bits, size=(2, 4, 6)).astype(np.uint16)
    for planes in (Planes.YUV420, Planes.MONO):
        packed = pack_planes(scalar, planes, bits)
        assert packed.shape == (2, 4, 6, 1)
        np.testing.assert_array_equal(unpack_planes(packed, planes, 1), scalar)
        # (decoders may return the chroma planes too: single-channel labels are the first, the luma)
        with_chroma = np.concatenate([packed, np.full_like(packed, grey), np.full_like(packed, grey)], axis=-1)
        np.testing.assert_array_equal(unpack_planes(with_chroma, planes, 1), scalar)
    for channels in (2, 3):
        labels = rng.integers(0, 1 << bits, size=(2, 4, 6, channels)).astype(np.uint16)
        packed = pack_planes(labels, Planes.YUV444, bits)
        assert packed.shape == (2, 4, 6, 3)
        np.testing.assert_array_equal(packed[..., :channels], labels)
        if channels == 2:
            np.testing.assert_array_equal(packed[..., 2], grey)
        np.testing.assert_array_equal(unpack_planes(packed, Planes.YUV444, channels), labels)
        # (decoded planes: torch tensors unpack on their device)
        torch_unpacked = unpack_planes(torch.from_numpy(packed.astype(np.int32)), Planes.YUV444, channels)
        np.testing.assert_array_equal(torch_unpacked.numpy(), labels)
    # raw frames in ffmpeg's planar layouts
    raw = np.frombuffer(
        raw_frames(pack_planes(scalar, Planes.YUV420, bits), Planes.YUV420, bits), np.uint8 if bits == 8 else "<u2"
    )
    per_frame = 4 * 6 + 2 * 2 * 3
    np.testing.assert_array_equal(raw.reshape(2, per_frame)[:, :24].reshape(2, 4, 6), scalar)
    np.testing.assert_array_equal(raw.reshape(2, per_frame)[:, 24:], grey)
    labels = rng.integers(0, 1 << bits, size=(2, 4, 6, 3)).astype(np.uint16)
    raw = np.frombuffer(raw_frames(labels, Planes.YUV444, bits), np.uint8 if bits == 8 else "<u2")
    np.testing.assert_array_equal(raw.reshape(2, 3, 4, 6), np.moveaxis(labels, -1, 1))
    assert Planes.YUV420.ffmpeg_pixel_format(bits) == ("yuv420p" if bits == 8 else f"yuv420p{bits}le")


@pytest.mark.parametrize(
    "planes, channels", [(Planes.YUV444, 1), (Planes.YUV420, 2), (Planes.MONO, 3), (Planes.YUV444, 4)]
)
def test_planes_reject_channel_counts(planes: Planes, channels: int) -> None:
    with pytest.raises(ValueError, match="planes store"):
        planes.check_channels(channels)


def test_raw_frames_reject_odd_420_sizes() -> None:
    with pytest.raises(ValueError, match="even size"):
        raw_frames(np.zeros((1, 3, 4, 1), np.uint16), Planes.YUV420, 10)


def test_end_to_end_without_video() -> None:
    """depth with invalid pixels -> codes -> filled planes -> (lossless "video") -> values with the mask applied"""
    rng = np.random.default_rng(6)
    depth = np.exp(rng.uniform(np.log(0.5), np.log(200.0), size=(3, 24, 32))).astype(np.float16)
    depth[:, :8] = 0  # invalid (sky)
    mapping = ValueMapping(Kind.LOG, 12, 0.25, 256.0)
    encoded = mapping.encode(depth, depth > 0)
    planes = pack_planes(fill_invalid(encoded.codes, encoded.valid), Planes.YUV420, 12)
    masks = [pack_mask(valid) for valid in encoded.valid]
    decoded_valid = np.stack([unpack_mask(mask, (24, 32)) for mask in masks])
    values = mapping.decode(unpack_planes(planes, Planes.YUV420, 1), np.float32, decoded_valid, 0.0)
    np.testing.assert_array_equal(decoded_valid, depth > 0)
    np.testing.assert_array_equal(values[:, :8], 0)
    relative = np.abs(values[depth > 0] - depth[depth > 0].astype(np.float32)) / depth[depth > 0]
    # half the relative step (ln(1024) / 4095 / 2 = 0.085 %) plus float16 rounding of the input (0.05 %)
    assert relative.max() < 0.0014
