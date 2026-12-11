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

import json
import os
import re
import threading

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Hashable,
    Iterable,
    List,
    Literal,
    Optional,
    TypeVar,
    Union,
    cast,
)

import dataclasses_json
import numpy as np

from numpy.polynomial.polynomial import Polynomial
from upath import UPath


if TYPE_CHECKING:
    import numpy.typing as npt

## Constants
INDEX_DIGITS = 6  # the number of integer digits to pad counters in output filenames


## Types
@dataclass
class FOV:
    """Represents a field-of-view with start and span in radians"""

    start_rad: float  #: Start angle of the field-of-view in radians
    span_rad: float  #: Span of the valid field-of-view region in radians in [0, 2π]
    direction: Literal[
        "cw", "ccw"
    ]  #: Direction of the valid field-of-view region, either clockwise or counter-clockwise


## Functions
def padded_index_string(index: int, index_digits=INDEX_DIGITS) -> str:
    """Pads an integer with leading zeros to a fixed number of digits"""
    return str(index).zfill(index_digits)


def closest_index_sorted(sorted_array: np.ndarray, value: int) -> int:
    """Returns the index of the closest value within a *sorted* array relative to a query value.

    Where the query falls exactly between its two neighbours, the later one wins.

    Note: we are *not* checking that the input is sorted
    """
    if not len(sorted_array):
        raise ValueError("input array is empty")

    sorted_array = np.asarray(sorted_array)
    # Normalise the query to a python int up front, so the bounds check below and
    # the dtype conversion after it see exactly the same value. A numpy scalar
    # would instead be compared under numpy's own promotion rules -- lossy above
    # 2**53 -- and a float would round differently in the two places, which can
    # push the search past the end of the array.
    value = int(value)

    # Answer out-of-range queries from the ends. That also leaves `value` within
    # the array's own range, so it is representable in the array's dtype and the
    # search below can run in that dtype -- which is what keeps it exact. Searching
    # with the python int instead let numpy pick the common type: numpy 1 converts
    # both to float64, which is lossy above 2**53, so searchsorted landed next to
    # the true insertion point on uint64 timestamps. The upper bound is strict so a
    # query equal to a repeated last element still resolves to the start of that run.
    if value <= sorted_array[0].item():
        return 0
    if value > sorted_array[-1].item():
        return len(sorted_array) - 1

    idx = int(np.searchsorted(sorted_array, sorted_array.dtype.type(value), side="left"))

    # `value` is above the first element and no greater than the last, so
    # 0 < idx < len(sorted_array) and both neighbours exist. Comparing them as
    # python scalars keeps the differences exact: `.item()` yields an
    # arbitrary-precision int for integer dtypes, where subtracting in the array
    # dtype would instead wrap on an unsigned type (numpy 2 keeps uint64 under
    # NEP 50; numpy 1 hid that by promoting to float64) and silently pick the
    # further neighbour.
    if abs(value - sorted_array[idx - 1].item()) < abs(sorted_array[idx].item() - value):
        return idx - 1

    return idx


def numpy_array_field(
    datatype: "npt.DTypeLike",
    default: Optional["npt.ArrayLike"] = None,
    exclude_if: Optional[Callable[[np.ndarray], bool]] = None,
) -> Any:
    """Provides encoder / decoder functionality for numpy arrays into field types compatible with dataclass-JSON

    Args:
        datatype: dtype the decoded array is cast to
        default: optional default value; each instance receives its own copy (cast to ``datatype``)
        exclude_if: optional predicate on the (unencoded) field value; if it returns True the field is omitted when
            serializing
    """

    def decoder(*args, **kwargs) -> np.ndarray:
        return np.array(*args, **kwargs).astype(datatype)

    if exclude_if is not None:
        metadata = dataclasses_json.config(encoder=np.ndarray.tolist, decoder=decoder, exclude=exclude_if)
    else:
        metadata = dataclasses_json.config(encoder=np.ndarray.tolist, decoder=decoder)

    if default is not None:
        return field(default_factory=lambda: np.array(default, dtype=datatype), metadata=metadata)
    else:
        return field(default=None, metadata=metadata)


SerializedT = TypeVar("SerializedT")
DecodedT = TypeVar("DecodedT")


class DecodedValueCache(Generic[SerializedT, DecodedT]):
    """Thread-safe least-recently-used cache of decoded values, keyed by their serialized form.

    Avoids repeatedly running an expensive decoder (e.g., the generic dataclasses-json ``from_dict``) for
    identical serialized values. The decoded values are shared between all callers, so they need to be
    immutable (e.g., frozen dataclasses).

    By default, serialized values are keyed by their canonical JSON form, which requires them to be
    JSON-serializable; other serialized forms need a custom ``key`` function returning a hashable key.

    ``max_size`` follows the :func:`functools.lru_cache` convention: ``None`` caches without bound, ``0``
    disables caching, and a positive value bounds the number of cached values. It can be changed at any time
    (shrinking evicts the least recently used values).
    """

    def __init__(
        self,
        decode: Callable[[SerializedT], DecodedT],
        max_size: Optional[int] = 256,
        # Canonical key of a JSON-serializable value, independent of the key order of its mappings
        key: Callable[[SerializedT], Hashable] = lambda v: json.dumps(v, sort_keys=True),
    ) -> None:
        self._decode = decode
        self._key = key
        self._values: OrderedDict[Hashable, DecodedT] = OrderedDict()
        self._lock = threading.Lock()
        self._max_size: Optional[int] = None
        self.max_size = max_size

    @property
    def max_size(self) -> Optional[int]:
        """Maximum number of cached values (``None``: unbounded, ``0``: caching disabled)"""
        return self._max_size

    @max_size.setter
    def max_size(self, max_size: Optional[int]) -> None:
        if max_size is not None and max_size < 0:
            raise ValueError(f"max_size needs to be None or non-negative, got {max_size}")
        with self._lock:
            self._max_size = max_size
            self._evict()

    def __call__(self, serialized: SerializedT) -> DecodedT:
        """Returns the decoded value of ``serialized``, decoding it only if not cached"""
        key = self._key(serialized)
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                return self._values[key]

        # Decode outside of the lock (concurrent misses of the same key decode redundantly, but equivalently)
        value = self._decode(serialized)

        with self._lock:
            self._values[key] = value
            self._values.move_to_end(key)
            self._evict()
        return value

    def __len__(self) -> int:
        with self._lock:
            return len(self._values)

    def clear(self) -> None:
        """Removes all cached values"""
        with self._lock:
            self._values.clear()

    def _evict(self) -> None:
        # Note: needs to be called while holding the lock
        if self._max_size is not None:
            while len(self._values) > self._max_size:
                self._values.popitem(last=False)


def enum_field(enum_class, default=None) -> Any:
    """Provides encoder / decoder functionality for enum types into field types compatible with dataclass-JSON"""

    def encoder(variant) -> str:
        """encode enum as name's string representation. This way values in JSON are "human-readable"""
        return variant.name

    def decoder(variant) -> Any:
        """load enum variant from name's string to value map of the enumeration type"""
        return enum_class.__members__[variant]

    return field(default=default, metadata=dataclasses_json.config(encoder=encoder, decoder=decoder))


def dtype_field(default: Optional[np.dtype] = None) -> Any:
    """Provides encoder / decoder functionality for numpy dtype fields into field types compatible with dataclass-JSON.

    Serializes as the dtype's string name (e.g., ``"float32"``, ``"uint8"``).
    """

    return field(
        default=default,
        metadata=dataclasses_json.config(
            encoder=lambda d: str(d),
            decoder=lambda s: np.dtype(s),
        ),
    )


def local_file_path(path: Union[str, os.PathLike, UPath]) -> str:
    """Returns the local file system path of a path, for libraries opening files by name.

    Args:
        path: A str, ``pathlib`` or local ``UPath`` path

    Raises ValueError for paths of remote file systems (e.g., ``s3://``: copy the file to a local one first).
    """
    if isinstance(path, UPath):
        if path.protocol not in ("", "file", "local"):
            raise ValueError(f"{path} is not a local file (copy it to a local file first)")
        return path.path
    return os.fspath(path)


def evaluate_file_pattern(pattern: str, skip_suffixes: Iterable[str] = ()) -> List[str]:
    """Given a file-pattern returns a list of matching and existing files

    Supported patterns (mutually exclusive):
    - integer-ranges: '/some/path/file-[1-3]' will be expanded to [/some/path/file-1, /some/path/file-2, /some/path/file-3]

    """

    pattern_basepath = UPath(pattern).parent
    pattern_name = UPath(pattern).name

    evaluated_name_patterns = []

    # expand integer ranges like '[1-13]'
    if range_match := re.search(r"\[(\d+)-(\d+)\]", pattern_name):
        low = int(range_match.group(1))
        high = int(range_match.group(2))

        for i in range(low, high + 1):
            evaluated_name_patterns.append(pattern_name.replace(f"[{low}-{high}]", str(i) + "-"))
    else:
        evaluated_name_patterns.append(pattern_name)

    matches: set[UPath] = set()
    for evaluated_pattern in evaluated_name_patterns:
        for candidate in pattern_basepath.iterdir():
            if candidate.name.startswith(evaluated_pattern):
                skip = False
                for skip_suffix in skip_suffixes:
                    if str(candidate).endswith(skip_suffix):
                        skip = True
                        break
                if not skip:
                    matches.add(candidate)

    return [str(match) for match in list(matches)]


# A generic type supporting basic artithmetic operations like +, -, *, /, etc. - in particular implemented by float, torch.Tensor, np.ndarray, etc.
# Used here to not depend on torch.Tensor in the public data API
TensorLike = TypeVar("TensorLike", bound=Any)


@dataclass
class RelativeAngleResult(Generic[TensorLike]):
    relative_angle_rad: TensorLike
    wrap_around_flag: TensorLike


def relative_angle(
    ref_angle_rad: float, angle_rad: TensorLike, direction: Literal["cw", "ccw"]
) -> "RelativeAngleResult[TensorLike]":
    """
    Compute the relative angle from ref_angle_rad to angle_rad in the specified direction

    'angle_rad' must be a floating-point numpy array/scalar or torch tensor; the
    result carries its dtype, independently of the installed numpy version. The
    reference is a plain python float and is converted into that dtype.

    Args:
        ref_angle_rad: reference angle in radians [float]
        angle_rad: tensor of angles to compute relative angles for, in radians
        direction: If "cw", measure clockwise; if "ccw", measure counter-clockwise
    Returns:
        A RelativeAngleResult containing:
        - relative_angle: Tensor of relative angles [same dimension as 'angle_rad', always positive in range [0, 2π)]
        - wrap_around_flag: Tensor of flags whether the relative angle computation required a wrap-around at multiples of 2π
    """

    two_pi = 2 * np.pi

    # The angles carry the precision of the computation, so they must be a dtype-
    # bearing float type (numpy array/scalar or torch tensor) rather than a bare
    # python scalar -- otherwise there is nothing to pin the reduction to, and the
    # result would silently fall back to whatever python/numpy promotion yields.
    # The dtype is read duck-typed so this stays generic over numpy and torch
    # without importing torch.
    dtype = getattr(angle_rad, "dtype", None)
    assert dtype is not None, (
        f"relative_angle expects numpy/torch angles carrying a dtype, got '{type(angle_rad).__name__}'"
    )

    # Angles are floats by contract, for numpy and torch alike. A non-float dtype
    # would silently mis-reduce: numpy would truncate the 2π period below to 6 and
    # return wrong angles, while torch would quietly promote to float32 and narrow
    # a float64-precision caller. Reject both loudly instead. numpy spells
    # float-ness as dtype.kind, torch as dtype.is_floating_point (present since
    # torch 1.12, the oldest version this package supports).
    is_floating = dtype.kind == "f" if isinstance(dtype, np.dtype) else dtype.is_floating_point
    assert is_floating, f"relative_angle expects floating-point angles, got dtype '{dtype}'"

    # Carry the angles' float dtype through the whole computation, including the
    # 2π period. numpy promotes a numpy *scalar* mixed with a python float
    # differently across major versions -- numpy 1 used value-based promotion and
    # widened `float32_scalar % python_float` to float64, while numpy 2 (NEP 50)
    # keeps it float32 -- so leaving the period as a python float makes the result
    # depend on the installed numpy version. That shifted, e.g., the float32
    # `span_rad` of a structured lidar model's vertical FOV by ~1 ULP, which moves
    # the angle grid and thus reassigns boundary cells of its angles-to-columns map.
    # Pinning the dtype here makes the result version-independent by construction
    # rather than by accident. Arrays are unaffected either way (a python scalar
    # does not upcast a numpy/torch array), and torch needs no coercion at all: it
    # is already dtype-preserving against python scalars.
    if isinstance(dtype, np.dtype):
        ref_angle_rad = cast(float, dtype.type(ref_angle_rad))
        two_pi = dtype.type(two_pi)

    # Signed difference between ref and angle, then a single reduction to [0, 2π).
    # We subtract before reducing rather than reducing each operand separately:
    # reducing them independently made the same value reduce to results ~1 ULP
    # apart, so for ref == angle_rad[i] the relative angle wrapped to ~2π instead
    # of 0 and broke, e.g., the strict-monotonicity check on a structured lidar
    # model's column azimuths whose reference reduces near the ±π boundary.
    # (a - b) mod 2π == (a mod 2π - b mod 2π) mod 2π, so this is exact.
    if direction == "cw":
        # Clockwise: going from ref to angle in CW direction.
        signed_diff = ref_angle_rad - angle_rad
    elif direction == "ccw":
        # Counter-clockwise: going from ref to angle in CCW direction.
        signed_diff = angle_rad - ref_angle_rad
    else:
        raise ValueError(f"Invalid spinning direction: {direction}")

    # Wrap-around: the absolute separation spans at least a full revolution.
    wrap_around_flag = abs(angle_rad - ref_angle_rad) >= two_pi

    return RelativeAngleResult(
        relative_angle_rad=cast(TensorLike, signed_diff % two_pi), wrap_around_flag=wrap_around_flag
    )


def compute_max_angle_with_monotonicity(
    fw_poly_coeffs: np.ndarray,
    max_radius: float,
    newton_iterations: int = 20,
) -> float:
    """Find the maximum angle where a forward polynomial is monotonically increasing
    and its output does not exceed ``max_radius``.

    A forward distortion polynomial maps incidence angles (in radians) to radial
    pixel distances from the principal point (in normalized image units, i.e. pixels
    divided by focal length):

    .. math::
        r(\\theta) = c_0 + c_1\\,\\theta + c_2\\,\\theta^2 + \\cdots + c_n\\,\\theta^n

    where :math:`\\theta` is the angle between the camera ray and the optical axis,
    and :math:`r` is the resulting radial distance in the image plane.  The parameter
    ``max_radius`` is the largest such distance that still falls within the image
    (e.g. the distance from the principal point to the farthest image corner, in the
    same normalized units).

    This function returns

    .. math::
        \\theta^* = \\min(\\theta_{\\text{mono}},\\; \\theta_{\\text{radius}})

    where :math:`\\theta_{\\text{mono}}` is the smallest positive angle at which
    the polynomial ceases to be monotonically increasing, and
    :math:`\\theta_{\\text{radius}}` is the angle at which the polynomial output
    first reaches ``max_radius``.

    **Step 1 -- Monotonicity limit via analytical root-finding:**

    The derivative polynomial is

    .. math::
        r'(\\theta) = c_1 + 2\\,c_2\\,\\theta + 3\\,c_3\\,\\theta^2 + \\cdots + n\\,c_n\\,\\theta^{n-1}

    The monotonicity limit :math:`\\theta_{\\text{mono}}` is the smallest positive
    real root of :math:`r'(\\theta) = 0`.  Roots are found via the companion-matrix
    eigenvalue method (``Polynomial.roots()``), which yields all :math:`n-1` roots of the
    degree-:math:`(n-1)` derivative polynomial.  Only real positive roots are
    retained; the smallest one is the monotonicity limit.  If no such root exists,
    the polynomial is globally monotone and :math:`\\theta_{\\text{mono}} = \\infty`.

    For the OpenCV fisheye model the forward polynomial is degree 9 with only odd
    terms, so its derivative is degree 8 with only even terms.  Substituting
    :math:`u = \\theta^2` reduces this to a degree-4 polynomial in :math:`u`, making
    the eigenvalue problem a 4x4 (or equivalently 8x8 in ``Polynomial.roots()`` without the
    substitution -- both are negligible cost).

    **Step 2 -- Deciding the limiting condition:**

    If :math:`r(\\theta_{\\text{mono}}) \\le` ``max_radius``, the polynomial folds
    before reaching the image boundary, and :math:`\\theta_{\\text{mono}}` is returned
    directly.

    **Step 3 -- Newton-Raphson inversion (image-boundary case):**

    Otherwise we solve :math:`r(\\theta) = ` ``max_radius`` via Newton-Raphson:

    .. math::
        \\theta_{k+1} = \\theta_k - \\frac{r(\\theta_k) - r_{\\text{max}}}{r'(\\theta_k)}

    The initial guess is :math:`\\theta_0 = \\min(r_{\\text{max}},\\;
    (1-\\epsilon)\\,\\theta_{\\text{mono}})` where :math:`\\epsilon` is a small
    safety margin.  This is safe because for near-equidistant lenses
    :math:`r \\approx \\theta`, so ``max_radius`` is a good approximation of the
    solution, and we are guaranteed to start within the monotone region.  Each iterate
    is clamped to :math:`(1-\\epsilon)\\,\\theta_{\\text{mono}}` to prevent the solver
    from crossing into the non-monotone region where the Newton step would diverge.
    Convergence is typically achieved in 3-5 iterations (quadratic convergence of
    Newton's method on a smooth monotone function with non-vanishing derivative).

    Note: internal computation is done in float64 for numerical stability of the
    root-finding and Newton iteration, regardless of the input dtype.

    Parameters
    ----------
    fw_poly_coeffs : np.ndarray
        Forward polynomial coefficients ``[c0, c1, c2, ...]`` in ascending order
        of degree, mapping incidence angle (rad) to radial pixel distance
        (normalized by focal length).
    max_radius : float
        Maximum radial pixel distance from the principal point to the image
        boundary (in the same normalized units as the polynomial output).
    newton_iterations : int
        Maximum number of Newton-Raphson iterations for the inversion step.

    Returns
    -------
    float
        Maximum valid angle in radians.
    """
    # Safety margin to keep Newton iterates strictly inside the monotone region.
    # The exact value is not critical -- it only needs to prevent the solver from
    # landing exactly on the root of r'(theta)=0 where the Newton step is undefined.
    _MONO_MARGIN = 1e-3

    # float64 is required for the companion-matrix eigenvalue computation in
    # Polynomial.roots() -- the eigenvalue solver subtracts nearly-equal values
    # and needs the extra precision to distinguish real roots from complex ones.
    coeffs = np.asarray(fw_poly_coeffs, dtype=np.float64)
    degree = len(coeffs) - 1
    if degree < 1:
        return 0.0

    # Build the forward polynomial and its derivative using the modern numpy API
    fw_poly = Polynomial(coeffs)
    d_poly = fw_poly.deriv()

    # Step 1: Find monotonicity limit -- smallest positive real root of r'(theta) = 0
    # Polynomial.roots() computes eigenvalues of the companion matrix, yielding all
    # (degree-1) roots of the derivative polynomial simultaneously.
    monotonicity_limit = np.inf
    if degree >= 2:
        roots = d_poly.roots()
        # Filter to real positive roots (imaginary part below tolerance)
        for root in roots:
            if np.isreal(root) and root.real > 0.0:
                monotonicity_limit = min(monotonicity_limit, root.real)

    # Step 2: Check if the polynomial folds before reaching max_radius
    r_at_limit = float(fw_poly(monotonicity_limit)) if np.isfinite(monotonicity_limit) else np.inf
    if r_at_limit <= max_radius:
        return float(monotonicity_limit)

    # Step 3: Newton-Raphson inversion of r(theta) = max_radius
    mono_clamp = float(monotonicity_limit) * (1.0 - _MONO_MARGIN)
    theta = min(float(max_radius), mono_clamp)
    for _ in range(newton_iterations):
        r = float(fw_poly(theta))
        dr = float(d_poly(theta))
        if abs(dr) < 1e-12:
            break
        theta = theta - (r - max_radius) / dr
        # Clamp to stay strictly within the monotone region
        theta = min(theta, mono_clamp)
        if theta < 0.0:
            theta = 0.0
        if abs(r - max_radius) < 1e-10:
            break

    return float(theta)
