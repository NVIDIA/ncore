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

"""Groups and arrays of NCore data stores.

:class:`Group` and :class:`Array` wrap zarr-python groups and arrays with a restricted, typed API, implemented by a
backend of the installed zarr-python version (see :mod:`ncore.impl.data.backend`). The wrapped zarr-python objects
are accessible via the ``zarr`` properties (for APIs of the installed zarr-python version not exposed by NCore).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import threading

from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generator,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import zarr

from zarr import Array as ZarrArray
from zarr import Group as ZarrGroup

from ncore.impl.data.backend import (
    ZARR_PYTHON_MAJOR,
    Attributes,
    Backend,
    BloscCompression,
    FillValue,
    ReadResult,
    Selection,
    ZarrFormat,
    ZarrNode,
    ZarrStore,
)
from ncore.impl.data.itar import RecordExistsError
from ncore.impl.data.json_types import Json, JsonDocument


if TYPE_CHECKING:
    import numpy.typing as npt

    from ncore.impl.data.stores import Store


def _installed_backend() -> Backend[ZarrStore]:
    """The backend of the installed zarr-python version"""
    if ZARR_PYTHON_MAJOR >= 3:
        from ncore.impl.data.backend_zarr3 import backend as zarr3_backend

        return zarr3_backend

    from ncore.impl.data.backend_zarr2 import backend as zarr2_backend

    return zarr2_backend


_backend: Backend[ZarrStore] = _installed_backend()

#: zarr formats supported by the installed zarr-python version
SUPPORTED_ZARR_FORMATS: Tuple[ZarrFormat, ...] = _backend.supported_zarr_formats


def check_zarr_format(zarr_format: int) -> ZarrFormat:
    """Validates that a zarr format is supported by the installed zarr-python version (raises ValueError otherwise)"""
    if zarr_format not in SUPPORTED_ZARR_FORMATS:
        raise ValueError(
            f"zarr format v{zarr_format} is not supported by zarr-python {zarr.__version__} "
            f"(supported: {', '.join(f'v{f}' for f in SUPPORTED_ZARR_FORMATS)})"
        )
    return zarr_format


def _resolve_chunks(
    shape: Tuple[int, ...], chunks: Union[Tuple[int, ...], Literal["single", "auto"]]
) -> Union[Tuple[int, ...], Literal["auto"]]:
    """The chunk shape of an array of a shape as :meth:`Group.create_array` takes it ("auto" is resolved by the
    backend, zero-sized dimensions are clamped to 1)"""
    if chunks == "auto":
        return chunks
    return tuple(max(1, int(size)) for size in (shape if chunks == "single" else chunks))


@dataclasses.dataclass(frozen=True)
class EncodedArray:
    """An array encoded into chunk records, produced by :meth:`EncodedArray.encode` (e.g., on worker threads) and
    stored by passing it to :meth:`Group.create_encoded_array`"""

    #: Shape of the array
    shape: Tuple[int, ...]
    #: dtype of the array
    dtype: np.dtype
    #: Chunk shape (resolved, also for "single" and "auto")
    chunks: Tuple[int, ...]
    #: Blosc compression of the chunks (None: uncompressed)
    compression: Optional[BloscCompression]
    #: zarr format of the records
    zarr_format: ZarrFormat
    #: Fill value of the array's node metadata (a numpy scalar of the array's dtype)
    fill_value: FillValue
    #: Records of the stored chunks, by chunk coordinates
    chunk_records: Dict[Tuple[int, ...], bytes]

    @classmethod
    def encode(
        cls,
        data: npt.ArrayLike,
        *,
        dtype: Optional[npt.DTypeLike] = None,
        chunks: Union[Tuple[int, ...], Literal["single", "auto"]] = "single",
        compression: Optional[BloscCompression] = BloscCompression(),
        zarr_format: ZarrFormat = 2,
    ) -> EncodedArray:
        """Encodes the chunks of an array as :meth:`Group.create_array` writes them, to be stored by
        :meth:`Group.create_encoded_array`.

        Uses no store and no shared state, so arrays can be encoded concurrently on worker threads (e.g., to compress
        the arrays of a group in parallel, and store them in order).

        Parameters
        ----------
        data
            Data of the array (defines the shape of the array, and its dtype if ``dtype`` isn't given).
        dtype
            Optional dtype of the array (the data is converted to it).
        chunks
            Chunk shape (zero-sized dimensions are clamped to 1, as zarr requires positive chunk sizes): "single"
            stores the array as a single chunk (default), "auto" uses the chunk shape heuristic of zarr-python (both
            are resolved in :attr:`EncodedArray.chunks`).
        compression
            Blosc compression of the chunks (default: lz4, level 5, bit-shuffle), or None for uncompressed chunks.
        zarr_format
            zarr format of the records (the zarr format of the group the array is stored in, raises ValueError for
            zarr formats unsupported by the installed zarr-python version).
        """
        zarr_format = check_zarr_format(zarr_format)
        values = np.asarray(data, dtype=dtype)
        encoded = _backend.encode_chunks(values, zarr_format, _resolve_chunks(values.shape, chunks), compression)
        return cls(
            tuple(values.shape),
            values.dtype,
            encoded.chunks,
            compression,
            zarr_format,
            encoded.fill_value,
            encoded.records,
        )


T = TypeVar("T")


class NodeCache:
    """Cache of the opened nodes of a hierarchy, by node path.

    Opening a node constructs its zarr-python object (decoding its metadata), which dominates repeated reads of small
    arrays (e.g., of frames). Cached nodes reference their metadata only, never array data. ``max_entries=None`` caches
    all opened nodes, ``max_entries=N`` the N most recently used nodes (evicted nodes are re-opened on access).
    For hierarchies opened for writing, cached nodes don't see writes made through other group objects, and nodes
    created via groups are not added to the cache.

    All methods are thread-safe.
    """

    def __init__(self, max_entries: Optional[int] = None) -> None:
        """Creates an empty cache of at most ``max_entries`` nodes (None: unbounded; raises ValueError if not
        positive)"""
        if max_entries is not None and max_entries < 1:
            raise ValueError(f"max_entries needs to be positive or None (unbounded), got {max_entries}")
        self._max_entries = max_entries
        self._nodes: collections.OrderedDict[str, ZarrNode] = collections.OrderedDict()
        self._lock = threading.Lock()

    @property
    def max_entries(self) -> Optional[int]:
        """The maximum number of cached nodes (None if unbounded)"""
        return self._max_entries

    def __len__(self) -> int:
        """The number of cached nodes"""
        return len(self._nodes)

    def keys(self) -> List[str]:
        """The paths of the cached nodes, from least to most recently used"""
        with self._lock:
            return list(self._nodes)

    def _open(self, group: ZarrGroup, path: str) -> ZarrNode:
        """Returns the cached node at ``path`` relative to ``group``, opening and caching it if not cached (evicting the
        least recently used node if full; raises KeyError if it doesn't exist)"""
        key = _Node._join(group.path, path)
        with self._lock:
            if (node := self._nodes.get(key)) is not None:
                self._nodes.move_to_end(key)
                return node

        # (concurrent first accesses open nodes redundantly, which is cheaper than serializing all accesses)
        node = _backend.open_member(group, path)

        with self._lock:
            self._nodes[key] = node
            # (at most one entry is added per call, so at most the least recently used node is evicted)
            if self._max_entries is not None and len(self._nodes) > self._max_entries:
                self._nodes.popitem(last=False)
        return node


class _Node:
    """Common functionality of groups and arrays"""

    def __init__(self, node: ZarrNode) -> None:
        """Wraps a zarr-python group or array"""
        self._node = node

    @property
    def path(self) -> str:
        """The path of the node within its store ("" for root groups)"""
        return self._node.path

    @property
    def name(self) -> str:
        """The name of the node as zarr-python names it (its path with a leading slash, "/" for root groups)"""
        return "/" + self.path

    @property
    def zarr_format(self) -> ZarrFormat:
        """The zarr format of the node"""
        return _backend.zarr_format(self._node)

    @property
    def attrs(self) -> JsonDocument:
        """A copy of the attributes of the node"""
        return cast(JsonDocument, dict(self._node.attrs.asdict()))

    def attr_str(self, name: str) -> str:
        """Returns a string attribute (raises KeyError if missing, TypeError for other types)"""
        return self._typed_attr(name, str)

    def attr_int(self, name: str) -> int:
        """Returns an integer attribute (raises KeyError if missing, TypeError for other types, also for booleans)"""
        return self._typed_attr(name, int)

    def attr_float(self, name: str) -> float:
        """Returns a number attribute as float (JSON numbers: floats and integers, raises KeyError if missing,
        TypeError for other types, also for booleans)"""
        value = self._node.attrs[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Attribute {name!r} of {self.path!r} is not of type float: {value!r}")
        return float(value)

    def attr_bool(self, name: str) -> bool:
        """Returns a boolean attribute (raises KeyError if missing, TypeError for other types)"""
        return self._typed_attr(name, bool)

    def attr_dict(self, name: str) -> JsonDocument:
        """Returns a dictionary attribute (raises KeyError if missing, TypeError for other types)"""
        return self._typed_attr(name, dict)

    def attr_list(self, name: str) -> List[Json]:
        """Returns a list attribute (raises KeyError if missing, TypeError for other types)"""
        return self._typed_attr(name, list)

    def update_attrs(self, attributes: Attributes) -> None:
        """Updates (merges) attributes of the node (raises ValueError for nodes of stores opened for reading)"""
        self._check_writable()
        _backend.update_attributes(self._node, attributes)

    def _check_writable(self) -> None:
        """Raises ValueError for nodes of stores opened for reading"""
        if self._node.read_only:
            raise ValueError(f"Node {self.path!r} is opened for reading and doesn't support writing")

    def _typed_attr(self, name: str, expected: Type[T]) -> T:
        """Returns attribute ``name`` if it is of type ``expected`` (raises KeyError if missing, TypeError for other
        types, also for booleans if ``expected`` is int)"""
        value = self._node.attrs[name]
        if not isinstance(value, expected) or (isinstance(value, bool) and expected is int):
            raise TypeError(f"Attribute {name!r} of {self.path!r} is not of type {expected.__name__}: {value!r}")
        return cast(T, value)

    @staticmethod
    def _join(parent: str, path: str) -> str:
        """The path of a (nested) member of a node within its store"""
        return f"{parent}/{path}" if parent else path

    def __repr__(self) -> str:
        """The type, path and zarr format of the node"""
        return f"{type(self).__name__}({self.path!r}, zarr_format={self.zarr_format})"


class Array(_Node):
    """An array of an NCore data store"""

    def __init__(self, array: ZarrArray, *, store: Optional[Store] = None) -> None:
        """Wraps a zarr-python array of ``store`` (None if not opened / created via a store)"""
        super().__init__(array)
        self._array = array
        self._store = store

    @property
    def zarr(self) -> ZarrArray:
        """The wrapped zarr-python array"""
        return self._array

    @property
    def store(self) -> Optional[Store]:
        """The store of the array (None for arrays not opened / created via a :class:`~ncore.data.stores.Store`)"""
        return self._store

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of the array"""
        return tuple(self._array.shape)

    @property
    def ndim(self) -> int:
        """The number of dimensions of the array"""
        return len(self._array.shape)

    @property
    def dtype(self) -> np.dtype:
        """The numpy dtype of the array"""
        return np.dtype(self._array.dtype)

    @property
    def chunks(self) -> Tuple[int, ...]:
        """The chunk shape of the array"""
        return tuple(int(size) for size in self._array.chunks)

    @property
    def fill_value(self) -> Optional[FillValue]:
        """The fill value of the array (read for elements of chunks not stored) as a numpy scalar of the array's dtype,
        None if the array has none"""
        if (value := self._array.fill_value) is None:
            return None
        # (zarr-python 2 reports Python scalars for some dtypes, e.g. str for "<U")
        return np.array([value], dtype=self.dtype)[0]

    @property
    def compression(self) -> Optional[BloscCompression]:
        """The blosc compression of the array (None if uncompressed, raises ValueError for other compressors)"""
        return _backend.compression(self._array)

    def read(self, selection: Selection = Ellipsis, *, out: Optional[npt.NDArray[Any]] = None) -> npt.NDArray[Any]:
        """Reads (a selection of) the data of the array.

        Returns a read-only array of the array's dtype with the shape of the selection (0-dimensional for selections of
        single elements). Complete reads of arrays stored as a single uncompressed chunk (e.g., encoded images) are
        views of the chunk record (no copies), all other reads are decoded by zarr-python (or by ncore's direct reads
        of indexed tar archives with zarr-python 3).

        With ``out``, a writeable C-contiguous array of the array's dtype and the selection's shape, the data is read
        into ``out``, which is returned itself (it stays writeable, and keeps its type, e.g., :class:`numpy.memmap`).
        Raises ValueError for other output arrays.
        """
        result = _backend.read(self._array, selection, out)
        if out is not None:
            return out
        array = np.asarray(result)
        array.setflags(write=False)  # (numpy scalars are converted to new 0-dimensional arrays)
        return array

    async def read_async(
        self, selection: Selection = Ellipsis, *, out: Optional[npt.NDArray[Any]] = None
    ) -> npt.NDArray[Any]:
        """Reads (a selection of) the data of the array asynchronously, see :meth:`read`.

        Concurrent reads (e.g., via ``asyncio.gather``) overlap their I/O (e.g., range requests of remote archives) and
        decompression, the running event loop isn't blocked (blocking work runs on worker threads).
        """
        result = await _backend.read_async(self._array, selection, out)
        if out is not None:
            return out
        array = np.asarray(result)
        array.setflags(write=False)  # (numpy scalars are converted to new 0-dimensional arrays)
        return array

    def write(self, selection: Selection, data: npt.ArrayLike) -> None:
        """Writes data to a basic selection of the array (integers, slices with unit step, Ellipsis), e.g., of arrays
        created by :meth:`Group.create_empty_array`.

        The chunks the selection touches are stored (also chunks equal to the fill value), partially selected chunks are
        completed with the array's current data (the fill value if not written yet). Records of indexed tar archives
        are write-once: each chunk can be written once, so callers write whole chunks (or chunk-aligned blocks). Writes
        of multiple chunks that fail (e.g., on a chunk written already) can leave other chunks of the selection stored
        (zarr-python 3 writes them concurrently).

        Raises :class:`~ncore.data.stores.RecordExistsError` (a ValueError) for chunks written already (indexed tar
        archives), and ValueError for other selections and for arrays of stores opened for reading (checked before
        writing, with either zarr-python version).
        """
        if not _backend.is_basic_selection(selection):
            raise ValueError(f"Writes of array {self.path!r} need basic selections, got {selection!r}")
        self._check_writable()
        with self._write_once():
            _backend.write(self._array, selection, data)

    @contextlib.contextmanager
    def _write_once(self) -> Generator[None, None, None]:
        """Raises :class:`RecordExistsError` naming the array and the chunk for chunks written already (indexed tar
        archives)"""
        try:
            yield
        except RecordExistsError as e:
            raise RecordExistsError(
                e.key, f"Chunk {e.key!r} of array {self.path!r} is written already (records are write-once)"
            ) from e

    def read_bytes(self) -> bytes:
        """Reads a binary blob stored by :meth:`Group.create_bytes_array`.

        Blobs stored as a single uncompressed chunk (all blobs written by ncore, e.g. of indexed tar archives) are their
        chunk record (no copies), other blobs (e.g., of multiple chunks) are copied once from the read array. Raises
        TypeError for arrays that don't store a binary blob (0-dimensional fixed-length bytes arrays in zarr format v2,
        1-dimensional ``uint8`` arrays in zarr format v3).
        """
        return self._blob(_backend.read(self._array, ()))

    async def read_bytes_async(self) -> bytes:
        """Reads a binary blob asynchronously, see :meth:`read_bytes` and :meth:`read_async`"""
        return self._blob(await _backend.read_async(self._array, ()))

    def _blob(self, value: ReadResult) -> bytes:
        """The bytes of a read binary blob (raises TypeError if the array doesn't store one)"""
        try:
            return _backend.blob(value)
        except TypeError:
            raise TypeError(f"Array {self.path!r} doesn't store a binary blob ({self.dtype})") from None


class Group(_Node):
    """A group of an NCore data store.

    Members of groups using a :class:`NodeCache` are opened via the cache (also members of member groups). Listings of
    members (:meth:`keys`, :meth:`items`, iteration, :meth:`groups`, :meth:`arrays`) are ordered by name (string
    order, e.g. "10" before "9").
    """

    def __init__(self, group: ZarrGroup, *, cache: Optional[NodeCache] = None, store: Optional[Store] = None) -> None:
        """Wraps a zarr-python group of ``store`` (None if not opened / created via a store), opening its members via
        ``cache`` (shared with its member groups; None to open them uncached)"""
        super().__init__(group)
        self._group = group
        self._cache = cache
        self._store = store

    @property
    def zarr(self) -> ZarrGroup:
        """The wrapped zarr-python group"""
        return self._group

    @property
    def store(self) -> Optional[Store]:
        """The store of the group (None for groups not opened / created via a :class:`~ncore.data.stores.Store`)"""
        return self._store

    @property
    def cache(self) -> Optional[NodeCache]:
        """The node cache used to open members (None if not cached)"""
        return self._cache

    def with_cache(self, cache: Optional[NodeCache]) -> Group:
        """Returns the group, using the given node cache to open its members"""
        return Group(self._group, cache=cache, store=self._store)

    # -- reading ---------------------------------------------------------------

    def _open(self, path: str) -> ZarrNode:
        """Opens the (nested) member at ``path``, via the cache if any (raises KeyError if it doesn't exist)"""
        if self._cache is not None:
            return self._cache._open(self._group, path)
        return _backend.open_member(self._group, path)

    def node(self, path: str) -> Union[Group, Array]:
        """Returns a (nested) member group or array (raises KeyError if it doesn't exist)"""
        node = self._open(path)
        return self._wrap(node)

    def group(self, path: str) -> Group:
        """Returns a (nested) member group (raises KeyError if it doesn't exist or isn't a group)"""
        if not isinstance(node := self._open(path), ZarrGroup):
            raise KeyError(f"{_Node._join(self.path, path)} is not a group")
        return self._wrap_group(node)

    def array(self, path: str) -> Array:
        """Returns a (nested) member array (raises KeyError if it doesn't exist or isn't an array)"""
        if not isinstance(node := self._open(path), ZarrArray):
            raise KeyError(f"{_Node._join(self.path, path)} is not an array")
        return self._wrap_array(node)

    def _wrap(self, node: ZarrNode) -> Union[Group, Array]:
        """A member group or array, with the group's cache and store"""
        return self._wrap_group(node) if isinstance(node, ZarrGroup) else self._wrap_array(node)

    def _wrap_group(self, group: ZarrGroup) -> Group:
        """A member group, with the group's cache and store"""
        return Group(group, cache=self._cache, store=self._store)

    def _wrap_array(self, array: ZarrArray) -> Array:
        """A member array, with the group's store"""
        return Array(array, store=self._store)

    def __contains__(self, name: str) -> bool:
        """True if the group has a direct member with the given name"""
        return _backend.has_member(self._group, name)

    def groups(self) -> Iterator[Tuple[str, Group]]:
        """Iterates over the direct member groups (ordered by name: string order, e.g. "10" before "9")"""
        for name, group in sorted(_backend.member_groups(self._group), key=lambda member: member[0]):
            yield name, self._wrap_group(group)

    def arrays(self) -> Iterator[Tuple[str, Array]]:
        """Iterates over the direct member arrays (ordered by name: string order, e.g. "10" before "9")"""
        for name, array in sorted(_backend.member_arrays(self._group), key=lambda member: member[0]):
            yield name, self._wrap_array(array)

    # (zarr-python style read access, without the equality semantics of mappings: groups compare by identity)

    def __getitem__(self, path: str) -> Union[Group, Array]:
        """Returns a (nested) member group or array (raises KeyError if it doesn't exist), see :meth:`node`"""
        return self.node(path)

    def get(self, path: str) -> Optional[Union[Group, Array]]:
        """Returns a (nested) member group or array, or None if it doesn't exist"""
        try:
            return self.node(path)
        except KeyError:
            return None

    def keys(self) -> List[str]:
        """Names of all direct members (ordered by name: string order, e.g. "10" before "9")"""
        return sorted(_backend.member_names(self._group))

    def items(self) -> Iterator[Tuple[str, Union[Group, Array]]]:
        """Iterates over the direct members (ordered by name: string order, e.g. "10" before "9", opened on iteration)"""
        for name in self.keys():
            yield name, self.node(name)

    def __iter__(self) -> Iterator[str]:
        """Iterates over the names of the direct members (ordered by name: string order, e.g. "10" before "9")"""
        return iter(self.keys())

    def __len__(self) -> int:
        """The number of direct members (groups without members are falsy, as zarr-python groups)"""
        return len(_backend.member_names(self._group))

    # -- writing ---------------------------------------------------------------

    # (all writing methods raise ValueError for nodes of stores opened for reading, checked before writing with either
    # zarr-python version)

    def create_group(self, name: str, *, attributes: Optional[Attributes] = None) -> Group:
        """Creates a member group (raises if a member with the name exists already, ValueError for groups of stores
        opened for reading)"""
        self._check_writable()
        return self._wrap_group(_backend.create_group(self._group, name, attributes))

    def require_group(self, name: str, *, attributes: Optional[Attributes] = None) -> Group:
        """Returns a member group, creating it (with ``attributes``) if it doesn't exist yet. The attributes of an
        existing group are not changed (see :meth:`update_attrs`). Raises ValueError for groups of stores opened for
        reading (also if the member group exists) and if the member is an array. Not atomic: concurrent calls for the same name can both try to
        create the group."""
        self._check_writable()
        if not _backend.has_member(self._group, name):
            if attributes is not None:
                return self.create_group(name, attributes=attributes)
        elif not isinstance(self._open(name), ZarrGroup):
            raise ValueError(f"{_Node._join(self.path, name)!r} is an array, not a group")
        return self._wrap_group(_backend.require_group(self._group, name))

    def create_array(
        self,
        name: str,
        data: npt.ArrayLike,
        *,
        dtype: Optional[npt.DTypeLike] = None,
        chunks: Union[Tuple[int, ...], Literal["single", "auto"]] = "single",
        compression: Optional[BloscCompression] = BloscCompression(),
        attributes: Optional[Attributes] = None,
    ) -> Array:
        """Creates a member array initialized with data.

        Parameters
        ----------
        name
            Name of the array within the group.
        data
            Data of the array (defines the shape of the array, and its dtype if ``dtype`` isn't given).
        dtype
            Optional dtype of the array (the data is converted to it).
        chunks
            Chunk shape (zero-sized dimensions are clamped to 1, as zarr requires positive chunk sizes): "single"
            stores the array as a single chunk (default), "auto" uses the chunk shape heuristic of zarr-python.
        compression
            Blosc compression of the chunks (default: lz4, level 5, bit-shuffle), or None for uncompressed chunks.
        attributes
            Optional attributes of the array.

        Raises
        ------
        ValueError
            For groups of stores opened for reading.
        """
        self._check_writable()
        values = np.asarray(data, dtype=dtype)
        chunks = _resolve_chunks(values.shape, chunks)
        return self._wrap_array(_backend.create_array(self._group, name, values, chunks, compression, attributes))

    def create_empty_array(
        self,
        name: str,
        *,
        shape: Tuple[int, ...],
        dtype: npt.DTypeLike,
        chunks: Tuple[int, ...],
        compression: Optional[BloscCompression] = BloscCompression(),
        fill_value: Optional[FillValue] = None,
        attributes: Optional[Attributes] = None,
    ) -> Array:
        """Creates a member array without data, whose chunks are written by :meth:`Array.write` (chunks not written
        are not stored, and read as ``fill_value``).

        The node metadata is the one :meth:`create_array` writes for the same dtype, chunks and compression (and fill
        value), and so are the records of written chunks.

        Parameters
        ----------
        name
            Name of the array within the group.
        shape
            Shape of the array.
        dtype
            dtype of the array.
        chunks
            Chunk shape (zero-sized dimensions are clamped to 1, as zarr requires positive chunk sizes).
        compression
            Blosc compression of the chunks (default: lz4, level 5, bit-shuffle), or None for uncompressed chunks.
        fill_value
            Value of the elements of chunks not written (default: the fill value :meth:`create_array` writes for the
            dtype, i.e. zero, False, or empty bytes / strings).
        attributes
            Optional attributes of the array.

        Raises
        ------
        ValueError
            For groups of stores opened for reading, and for chunks that don't match the shape.
        """
        self._check_writable()
        shape = tuple(int(size) for size in shape)
        chunks = tuple(max(1, int(size)) for size in chunks)
        if len(chunks) != len(shape):
            raise ValueError(f"Chunks {chunks} don't match the dimensions of shape {shape}")
        dtype = np.dtype(dtype)
        resolved: FillValue = np.zeros(1, dtype=dtype)[0] if fill_value is None else fill_value
        return self._wrap_array(
            _backend.create_empty_array(self._group, name, shape, dtype, chunks, compression, resolved, attributes)
        )

    def create_encoded_array(
        self, name: str, encoded: EncodedArray, *, attributes: Optional[Attributes] = None
    ) -> Array:
        """Creates a member array from chunks encoded by :meth:`EncodedArray.encode` (e.g., on worker threads).

        The records are the ones :meth:`create_array` writes for the same data, chunks and compression. The encoded
        array is validated before creating the array.

        Parameters
        ----------
        name
            Name of the array within the group.
        encoded
            The encoded array (of the group's zarr format).
        attributes
            Optional attributes of the array.

        Raises
        ------
        ValueError
            For groups of stores opened for reading, and for encoded arrays of another zarr format than the group's,
            whose chunk shape doesn't match their shape, or with records outside of their chunk grid.
        ncore.data.stores.RecordExistsError
            For chunks written already (indexed tar archives; a ValueError).
        """
        self._check_writable()
        if encoded.zarr_format != self.zarr_format:
            raise ValueError(
                f"Array {name!r} is encoded in zarr format v{encoded.zarr_format}, "
                f"the group {self.path!r} is of zarr format v{self.zarr_format}"
            )
        if len(encoded.chunks) != len(encoded.shape):
            raise ValueError(
                f"Chunks {encoded.chunks} of encoded array {name!r} don't match the dimensions of shape {encoded.shape}"
            )
        grid = _backend.chunk_grid_shape(encoded.shape, encoded.chunks)
        for coords in encoded.chunk_records:
            if len(coords) != len(grid) or not all(0 <= c < n for c, n in zip(coords, grid)):
                raise ValueError(
                    f"Chunk {coords} of encoded array {name!r} is outside of its chunk grid {grid} "
                    f"(shape {encoded.shape}, chunks {encoded.chunks})"
                )
        array = self._wrap_array(
            _backend.create_empty_array(
                self._group,
                name,
                encoded.shape,
                encoded.dtype,
                encoded.chunks,
                encoded.compression,
                encoded.fill_value,
                attributes,
            )
        )
        for coords, record in encoded.chunk_records.items():
            with array._write_once():
                _backend.write_chunk_record(array.zarr, coords, record)
        return array

    def create_bytes_array(self, name: str, data: bytes, *, attributes: Optional[Attributes] = None) -> Array:
        """Stores a binary blob (e.g., an encoded image) as uncompressed member array.

        zarr format v2: 0-dimensional fixed-length bytes array (``|S<N>``, the layout of ncore <= 19.8). zarr format v3:
        1-dimensional ``uint8`` array (fixed-length bytes are not part of the zarr format v3 specification). Raises
        ValueError for groups of stores opened for reading.
        """
        self._check_writable()
        value = np.asarray(data) if self.zarr_format == 2 else np.frombuffer(data, dtype=np.uint8)
        return self.create_array(name, value, compression=None, attributes=attributes)
