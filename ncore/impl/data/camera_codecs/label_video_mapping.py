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

"""Label values <-> video samples (private): value mappings, the fill of invalid pixels, planes and packed masks.

Encoding (values -> codes -> raw frames for a CPU encoder) runs on numpy: torch tensors given as values or masks are
copied to the CPU once (:func:`to_numpy`). Decoding (codes -> values) is a lookup in the mapping's table of values and
runs on numpy arrays or on torch tensors on their device (GPU reads stay on the GPU).
"""

from __future__ import annotations

import dataclasses
import enum
import functools

from typing import TYPE_CHECKING, List, Optional, Tuple, Union, cast, overload

import numcodecs
import numpy as np

from ncore.impl.data.camera_codecs.video_formats import ChromaFormat
from ncore.impl.data.types import DLPackArray, VideoLabelValueMapping, VideoLabelValueMappingKind


if TYPE_CHECKING:
    import numpy.typing as npt
    import torch

#: An array: a numpy array, or a torch tensor on any device
AnyArray = Union[np.ndarray, "torch.Tensor"]

BIT_DEPTHS = (8, 10, 12)


def is_tensor(array: object) -> bool:
    """Whether ``array`` is a torch tensor (without importing torch)"""
    return type(array).__module__.split(".", 1)[0] == "torch"


def to_numpy(array: Union[AnyArray, DLPackArray]) -> np.ndarray:
    """A numpy array of an array (torch tensors: copied to the CPU)"""
    if is_tensor(array):
        return cast("torch.Tensor", array).detach().cpu().numpy()
    return np.asarray(array)


# ---------------------------------------------------------------------------------------------------- value mappings


@dataclasses.dataclass(frozen=True)
class Encoded:
    """The codes of label values (:meth:`ValueMapping.encode`)"""

    #: Codes uint16 shaped as the values, 0 at invalid pixels
    codes: npt.NDArray[np.uint16]
    #: Valid pixels: the given ones whose channels are all finite ([..., H, W]; without given ones, the finite values)
    valid: npt.NDArray[np.bool_]
    #: The number of valid values outside of the range (clipped to the nearest code)
    clipped: int


@dataclasses.dataclass(frozen=True)
class ValueMapping:
    """Label values <-> codes in [0, 2^bits - 1] (see :class:`~ncore.data.VideoLabelValueMappingKind`).

    A value's code is the number of decision boundaries at or below it (``round(t * M)``, ties up), a code's value its
    entry of :attr:`table`; both computed once in float64.
    """

    class Kind(enum.Enum):
        LINEAR = "linear"
        LOG = "log"
        INVERSE = "inverse"
        IDENTITY = "identity"

    kind: ValueMapping.Kind
    bits: int
    lo: float = 0.0
    hi: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ValueMapping.Kind):
            raise ValueError(f"kind must be a ValueMapping.Kind, got {self.kind!r}")
        if self.bits not in BIT_DEPTHS:
            raise ValueError(f"Labels are stored as video samples of {BIT_DEPTHS} bits, got {self.bits} bits")
        if self.kind is ValueMapping.Kind.IDENTITY:
            if not 0 <= self.lo <= self.hi <= self.max_code:
                raise ValueError(f"IDENTITY mappings map ids in [0, {self.max_code}], got [{self.lo}, {self.hi}]")
            return
        if not (np.isfinite(self.lo) and np.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError(f"The range of values must be finite with lo < hi, got [{self.lo}, {self.hi}]")
        if self.kind is not ValueMapping.Kind.LINEAR and not self.lo > 0:
            raise ValueError(f"{self.kind.value} mappings need a positive range, got lo = {self.lo}")

    @staticmethod
    def of(mapping: VideoLabelValueMapping) -> ValueMapping:
        """The mapping of a label schema (ValueError for kinds of newer versions of NCore)"""
        if mapping.kind == VideoLabelValueMappingKind.UNKNOWN or mapping.lo is None or mapping.hi is None:
            raise ValueError("The value mapping of the labels is unknown to this version of NCore")
        return _mapping(ValueMapping.Kind[mapping.kind.name], mapping.bits, float(mapping.lo), float(mapping.hi))

    @property
    def max_code(self) -> int:
        return (1 << self.bits) - 1

    def _value(self, t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """The values at positions ``t`` in [0, 1] of the range (not of identity mappings)"""
        lo, hi = self.lo, self.hi
        if self.kind is ValueMapping.Kind.LINEAR:
            return lo + t * (hi - lo)
        if self.kind is ValueMapping.Kind.LOG:
            return lo * np.exp(t * np.log(hi / lo))
        return 1.0 / (1.0 / lo - t * (1.0 / lo - 1.0 / hi))

    @functools.cached_property
    def boundaries(self) -> npt.NDArray[np.float64]:
        """The decision boundaries [M] of the codes"""
        middles = np.arange(self.max_code, dtype=np.float64) + 0.5
        return middles if self.kind is ValueMapping.Kind.IDENTITY else self._value(middles / self.max_code)

    @functools.cached_property
    def table(self) -> npt.NDArray[np.float64]:
        """The values [M + 1] of the codes (the range's ends exact)"""
        codes = np.arange(self.max_code + 1, dtype=np.float64)
        if self.kind is ValueMapping.Kind.IDENTITY:
            return codes
        table = self._value(codes / self.max_code)
        table[0], table[-1] = self.lo, self.hi
        return table

    def step_at(self, value: float) -> float:
        """The quantization step at ``value``: the difference of the values of the codes around it"""
        code = int(np.clip(np.searchsorted(self.boundaries, value, side="right"), 1, self.max_code))
        return float(self.table[code] - self.table[code - 1])

    def encode(self, values: AnyArray, valid: Optional[AnyArray] = None) -> Encoded:
        """The codes of values [..., H, W(, C)] (torch tensors: copied to the CPU).

        Pixels are valid where ``valid`` [..., H, W] is (default: all) and all channels are finite; invalid pixels get
        code 0. Valid values outside the range [lo, hi] are clipped to it (counted), ids of identity mappings too."""
        x = to_numpy(values)
        finite = np.isfinite(x)
        if valid is None:
            valid_pixels = finite
        else:
            mask = to_numpy(valid).astype(bool)
            if mask.shape == x.shape:
                valid_pixels = finite & mask
            elif mask.shape == x.shape[:-1]:
                valid_pixels = finite.all(-1) & mask
            else:
                raise ValueError(f"The valid mask {mask.shape} doesn't match the values {x.shape}")
        selected = _channels(valid_pixels, x.shape)
        if self.kind is ValueMapping.Kind.IDENTITY:
            if x.dtype.kind not in "iu":
                raise ValueError(f"IDENTITY mappings map integer values, got {x.dtype}")
            ids = x.astype(np.int64)
            clipped = int(np.count_nonzero(((ids < self.lo) | (ids > self.hi)) & selected))
            codes = np.where(selected, np.clip(ids, int(self.lo), int(self.hi)), 0)
            return Encoded(codes.astype(np.uint16), valid_pixels, clipped)
        as_float = x.astype(np.float64)
        clipped = int(np.count_nonzero(((as_float < self.lo) | (as_float > self.hi)) & selected))
        codes = np.searchsorted(self.boundaries, np.where(selected, as_float, self.lo), side="right")
        return Encoded(codes.astype(np.uint16), valid_pixels, clipped)

    @overload
    def decode(
        self, codes: np.ndarray, dtype: npt.DTypeLike = ..., valid: Optional[AnyArray] = ..., fill: float = ...
    ) -> np.ndarray: ...
    @overload
    def decode(
        self, codes: torch.Tensor, dtype: npt.DTypeLike = ..., valid: Optional[AnyArray] = ..., fill: float = ...
    ) -> torch.Tensor: ...
    def decode(
        self, codes: AnyArray, dtype: npt.DTypeLike = np.float32, valid: Optional[AnyArray] = None, fill: float = 0.0
    ) -> AnyArray:
        """Values of ``dtype`` of codes [..., H, W(, C)] (any integer dtype; codes outside the range count as the
        nearest one): ``table[codes]``, with ``fill`` where ``valid`` [..., H, W] isn't (None: all valid). Torch
        tensors stay on their device (uint16 / uint32 values: int32 / int64 tensors, torch doesn't index unsigned)."""
        if isinstance(codes, np.ndarray):
            values = self.table.astype(dtype)[np.clip(codes.astype(np.int64), 0, self.max_code)]
            if valid is not None:
                values[~to_numpy(valid).astype(bool)] = fill
            return values
        import torch

        device_values = _device_table(self, np.dtype(dtype).str, codes.device)[codes.long().clamp(0, self.max_code)]
        if valid is not None:
            device_values[~torch.as_tensor(valid, dtype=torch.bool, device=codes.device)] = fill
        return device_values

    def quantize(self, values: np.ndarray, dtype: npt.DTypeLike = np.float32) -> np.ndarray:
        """``decode(encode(values))``: the values as stored"""
        return self.decode(self.encode(values).codes, dtype)


@functools.lru_cache(maxsize=64)
def _mapping(kind: ValueMapping.Kind, bits: int, lo: float, hi: float) -> ValueMapping:
    """The mappings of schemas, created once (their tables on first use)"""
    return ValueMapping(kind, bits, lo, hi)


@functools.lru_cache(maxsize=64)
def _device_table(mapping: ValueMapping, dtype: str, device: torch.device) -> torch.Tensor:
    """The table of values of a mapping as a tensor on a device (created once)"""
    import torch

    table = mapping.table.astype(np.dtype(dtype))
    if table.dtype in (np.uint16, np.uint32):
        table = table.astype(np.int32 if table.dtype == np.uint16 else np.int64)
    return torch.from_numpy(table).to(device)


def _channels(valid: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Valid pixels [..., H, W] broadcast onto values [..., H, W(, C)]"""
    return valid if valid.shape == shape else valid[..., None]


def fill_invalid(codes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Codes [..., H, W(, C)] with invalid pixels filled smoothly from valid ones (cheap to encode): push-pull over a
    pyramid of 2x2 means of valid codes (integer, rounded half up). Valid codes unchanged, all-invalid frames 0."""
    if codes.shape != valid.shape and codes.shape[:-1] != valid.shape:
        raise ValueError(f"The valid mask {valid.shape} doesn't match the codes {codes.shape}")
    if valid.all():
        return codes.copy()
    height, width = valid.shape[-2:]
    channels = 1 if codes.shape == valid.shape else codes.shape[-1]
    # Pull: per level, the means of the valid codes of 2x2 blocks (odd sizes padded with invalid pixels)
    present = valid.astype(np.int64).reshape(-1, height, width, 1)
    levels: List[Tuple[np.ndarray, np.ndarray]] = [
        (codes.astype(np.int64).reshape(-1, height, width, channels) * present, present)
    ]
    while levels[-1][0].shape[1] > 1 or levels[-1][0].shape[2] > 1:
        mean, present = levels[-1]
        n, h, w = mean.shape[:3]
        padding = ((0, 0), (0, h % 2), (0, w % 2), (0, 0))
        sums = np.pad(mean * present, padding).reshape(n, (h + 1) // 2, 2, (w + 1) // 2, 2, channels).sum((2, 4))
        counts = np.pad(present, padding).reshape(n, (h + 1) // 2, 2, (w + 1) // 2, 2, 1).sum((2, 4))
        levels.append(((sums * 2 + counts) // np.maximum(counts * 2, 1), (counts > 0).astype(np.int64)))
    # Push: invalid pixels take the mean of their block at the next coarser level
    filled = levels[-1][0]
    for mean, present in reversed(levels[:-1]):
        coarse = filled.repeat(2, axis=1).repeat(2, axis=2)[:, : mean.shape[1], : mean.shape[2]]
        filled = np.where(present > 0, mean, coarse)
    return filled.reshape(codes.shape).astype(codes.dtype)


# ---------------------------------------------------------------------------------------------------- planes


class Planes(enum.Enum):
    """How the channels of labels are the planes of video frames (the chroma formats of label videos)"""

    MONO = "mono"  #: one channel: the luma of monochrome video
    YUV420 = "yuv420"  #: one channel: the luma of 4:2:0 video (chroma mid-grey)
    YUV444 = "yuv444"  #: two or three channels: the Y, U, V planes of 4:4:4 video (an unused plane mid-grey)

    @staticmethod
    def of(chroma_format: Optional[ChromaFormat]) -> Planes:
        """The planes of a schema's chroma format (ValueError for unknown / unsupported ones)"""
        if chroma_format is None or chroma_format is ChromaFormat.YUV422:
            raise ValueError(f"Labels aren't stored as {chroma_format} video by this version of NCore")
        return Planes(chroma_format.value)

    @property
    def chroma_format(self) -> ChromaFormat:
        return ChromaFormat(self.value)

    @property
    def plane_count(self) -> int:
        """The planes of decoded frames in planar form [H, W, P] (4:2:0: the luma only)"""
        return 3 if self is Planes.YUV444 else 1

    def check_channels(self, channels: int) -> None:
        if self is Planes.YUV444 and channels not in (2, 3):
            raise ValueError(f"4:4:4 planes store labels of 2 or 3 channels, got {channels}")
        if self is not Planes.YUV444 and channels != 1:
            raise ValueError(f"{self.value} planes store single-channel labels, got {channels} channels")

    def ffmpeg_pixel_format(self, bits: int) -> str:
        """ffmpeg's name of the pixel format of :func:`raw_frames`, e.g. ``yuv420p12le``"""
        if bits not in BIT_DEPTHS:
            raise ValueError(f"Labels are stored as video samples of {BIT_DEPTHS} bits, got {bits} bits")
        base = {Planes.MONO: "gray", Planes.YUV420: "yuv420p", Planes.YUV444: "yuv444p"}[self]
        return base if bits == 8 else f"{base}{bits}le"


def pack_planes(codes: np.ndarray, planes: Planes, bits: int) -> np.ndarray:
    """The planes [..., H, W, P] of codes [..., H, W] / [..., H, W, C] (unused 4:4:4 planes mid-grey)"""
    if planes is not Planes.YUV444:
        return codes[..., None]
    planes.check_channels(codes.shape[-1])
    if codes.shape[-1] == 3:
        return codes
    return np.concatenate([codes, np.full_like(codes[..., :1], 1 << (bits - 1))], axis=-1)


@overload
def unpack_planes(planes_array: np.ndarray, planes: Planes, channels: int) -> np.ndarray: ...
@overload
def unpack_planes(planes_array: torch.Tensor, planes: Planes, channels: int) -> torch.Tensor: ...
def unpack_planes(planes_array: AnyArray, planes: Planes, channels: int) -> AnyArray:
    """The codes [..., H, W] / [..., H, W, C] of decoded planes [..., H, W, P] (numpy, or torch on their device)"""
    planes.check_channels(channels)
    if planes_array.shape[-1] < planes.plane_count:
        raise ValueError(f"{planes.value} frames have {planes.plane_count} planes, got {planes_array.shape[-1]}")
    return planes_array[..., 0] if channels == 1 else planes_array[..., :channels]


def raw_frames(planes_array: np.ndarray, planes: Planes, bits: int) -> bytes:
    """Raw frames of planes [T, H, W, P] in :meth:`Planes.ffmpeg_pixel_format` (4:2:0: mid-grey chroma, even sizes)"""
    if planes_array.ndim != 4 or planes_array.shape[-1] != planes.plane_count:
        raise ValueError(f"Expected planes [T, H, W, {planes.plane_count}], got {planes_array.shape}")
    sample = np.dtype(np.uint8 if bits == 8 else "<u2")
    frames, height, width = planes_array.shape[:3]
    planar = np.ascontiguousarray(np.moveaxis(planes_array, -1, 1)).astype(sample)
    if planes is not Planes.YUV420:
        return planar.tobytes()
    if height % 2 or width % 2:
        raise ValueError(f"4:2:0 frames need an even size, got {width}x{height}")
    chroma = np.full((frames, 2 * (height // 2) * (width // 2)), 1 << (bits - 1), dtype=sample)
    return np.concatenate([planar.reshape(frames, -1), chroma], axis=1).tobytes()


# ---------------------------------------------------------------------------------------------------- masks

#: The compressor of packed masks in memory (between encoding and storing)
_MASK_CODEC = numcodecs.Zstd(level=9)


def pack_mask(valid: np.ndarray) -> Optional[npt.NDArray[np.uint8]]:
    """Valid pixels [H, W] bool as stored: bits packed along W [H, ceil(W / 8)] uint8 (``numpy.packbits``), None if all
    are valid (nothing stored: the masks array's fill value)"""
    if valid.ndim != 2 or valid.dtype != np.bool_:
        raise ValueError(f"Masks are [H, W] bool, got {valid.shape} {valid.dtype}")
    return None if valid.all() else np.packbits(valid, axis=-1)


def unpack_mask(packed: Optional[npt.NDArray[np.uint8]], shape: Tuple[int, int]) -> npt.NDArray[np.bool_]:
    """Valid pixels [H, W] of :func:`pack_mask` (None: all valid)"""
    height, width = shape
    if packed is None:
        return np.ones(shape, dtype=bool)
    if packed.shape != (height, (width + 7) // 8):
        raise ValueError(f"The stored mask {packed.shape} doesn't match the frame size {width}x{height}")
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


@dataclasses.dataclass(frozen=True)
class CompressedMask:
    """A packed mask compressed in memory (label videos carry one per frame with invalid pixels: a few KB, not H x W)"""

    data: bytes
    shape: Tuple[int, int]

    @staticmethod
    def of(valid: np.ndarray) -> Optional[CompressedMask]:
        """The compressed mask of valid pixels [H, W] bool (None if all are valid)"""
        packed = pack_mask(valid)
        if packed is None:
            return None
        return CompressedMask(bytes(_MASK_CODEC.encode(packed)), (valid.shape[0], valid.shape[1]))

    def packed(self) -> npt.NDArray[np.uint8]:
        """The packed mask [H, ceil(W / 8)]"""
        height, width = self.shape
        return np.frombuffer(_MASK_CODEC.decode(self.data), np.uint8).reshape(height, (width + 7) // 8)

    def unpacked(self) -> npt.NDArray[np.bool_]:
        """The valid pixels [H, W]"""
        return unpack_mask(self.packed(), self.shape)
