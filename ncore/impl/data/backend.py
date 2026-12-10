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

"""Interface of the zarr-python version specific backends of :mod:`ncore.impl.data.nodes` / :mod:`.stores`, and
types shared by the backends"""

from __future__ import annotations

import dataclasses
import math
import sys
import typing

from abc import ABC, abstractmethod
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Generic,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numcodecs
import numpy as np
import zarr

from typing_extensions import TypedDict
from upath import UPath

from ncore.impl.data.encoding import decode_cbor_xz, encode_cbor_xz
from ncore.impl.data.itar import IndexedTarArchive
from ncore.impl.data.json_types import JsonDocument, JsonDocumentLike


if sys.version_info >= (3, 10):
    from types import EllipsisType
else:  # pragma: no cover
    EllipsisType = type(Ellipsis)

#: Major version of the installed zarr-python
ZARR_PYTHON_MAJOR = int(zarr.__version__.split(".", 1)[0])

if TYPE_CHECKING:
    import numpy.typing as npt

    from zarr.abc.store import Store as _ZarrStore  # (type checking runs against zarr-python 3)
elif ZARR_PYTHON_MAJOR >= 3:
    from zarr.abc.store import Store as _ZarrStore
else:
    from zarr._storage.store import BaseStore as _ZarrStore

#: The store base class of the installed zarr-python version (zarr-python 2: ``zarr._storage.store.BaseStore``,
#: zarr-python 3: ``zarr.abc.store.Store``, which have no common base class)
ZarrStore = _ZarrStore


# Consolidation: after writing all nodes of a hierarchy, ncore stores the node metadata of all its members in a single
# compressed record (its consolidated metadata, written by Backend.consolidate), from which the hierarchy is opened
# without reading individual node metadata records. The records have ncore specific keys: zarr-python itself can open
# such hierarchies only as unconsolidated hierarchies (from their node metadata records, which are complete as well).

#: Key of the consolidated metadata of ncore zarr format v2 hierarchies (the ``.zmetadata`` document of zarr-python 2's
#: ``consolidate_metadata``, CBOR + LZMA encoded)
V2_CONSOLIDATED_METADATA_KEY = ".zmetadata.cbor.xz"

#: Key of the consolidated metadata of ncore zarr format v3 hierarchies (the root ``zarr.json`` document with the inline
#: consolidated metadata of all members, as written by zarr-python 3's ``consolidate_metadata``, CBOR + zlib encoded;
#: zlib decodes several times faster than LZMA)
V3_CONSOLIDATED_METADATA_KEY = "zarr.json.cbor.zlib"


class V2ConsolidatedMetadata(TypedDict):
    """zarr-python 2's consolidated metadata document (``.zmetadata``)"""

    zarr_consolidated_format: int
    #: node metadata documents by node metadata key (e.g., ``a/.zarray``)
    metadata: Dict[str, JsonDocument]


def encode_v2_consolidated_metadata(metadata: Mapping[str, JsonDocument]) -> bytes:
    """The consolidated metadata record of a zarr format v2 hierarchy (see :data:`V2_CONSOLIDATED_METADATA_KEY`) of the
    node metadata documents by node metadata key"""
    document: V2ConsolidatedMetadata = {"zarr_consolidated_format": 1, "metadata": dict(metadata)}
    return encode_cbor_xz(cast(JsonDocument, document)).data


def decode_v2_consolidated_metadata(record: bytes) -> Dict[str, JsonDocument]:
    """The node metadata documents by node metadata key of a consolidated metadata record of a zarr format v2 hierarchy
    (raises ValueError for unsupported consolidated metadata formats)"""
    document = cast(V2ConsolidatedMetadata, decode_cbor_xz(record))
    if (consolidated_format := document.get("zarr_consolidated_format")) != 1:
        raise ValueError(f"Unsupported zarr consolidated metadata format: {consolidated_format}")
    return document["metadata"]


#: zarr formats (on-disk format versions of zarr hierarchies)
ZarrFormat = Literal[2, 3]

#: Basic selections of array data (integers, slices and Ellipsis)
Selection = Union[int, slice, EllipsisType, Tuple[Union[int, slice, EllipsisType], ...]]

#: Fill values of arrays (read for elements of chunks not stored): numpy scalars (e.g., ``numpy.integer``,
#: ``numpy.floating``, ``numpy.bool_``, ``numpy.bytes_``, ``numpy.str_``), or Python scalars converted to the array's
#: dtype
FillValue = Union[np.generic, bool, int, float, complex, bytes, str]

#: Results of reads of (selections of) arrays: a read-only numpy array of the array's dtype with the shape of the
#: selection, or a numpy scalar of the array's dtype if the selection is a single element (zarr-python versions differ in
#: whether they return 0-dimensional arrays or scalars, e.g., ``numpy.bytes_`` for fixed-length bytes). Arrays stored as
#: a single uncompressed chunk are read as views of their chunk record (no copies, see :meth:`Backend.chunk_view`).
#: :class:`ncore.impl.data.nodes.Array` normalizes results (to arrays, or bytes)
ReadResult = Union["npt.NDArray[Any]", np.generic]

#: Attributes of nodes to write (written as plain JSON, read back as :data:`~ncore.impl.data.json_types.JsonDocument`, see
#: :func:`~ncore.impl.data.json_types.to_json`)
Attributes = JsonDocumentLike

#: The zarr-python store type of a backend (zarr-python 2: ``zarr._storage.store.BaseStore``, zarr-python 3:
#: ``zarr.abc.store.Store``, which have no common base class). :data:`ZarrStore` is the store type of the installed
#: zarr-python version (statically the one type checking runs against)
StoreT = TypeVar("StoreT")


#: Blosc compressors supported by zarr-python 2 (numcodecs ``Blosc``) and zarr-python 3 (``BloscCodec``)
BloscCname = Literal["blosclz", "lz4", "lz4hc", "zlib", "zstd"]

#: Blosc shuffle modes (numcodecs ``Blosc`` encodes them as 0 / 1 / 2)
BloscShuffle = Literal["noshuffle", "shuffle", "bitshuffle"]

_BLOSC_SHUFFLES: List[BloscShuffle] = ["noshuffle", "shuffle", "bitshuffle"]


class BloscConfigV3(TypedDict):
    """Configuration of the ``blosc`` codec of zarr format v3 (as in zarr-python 3's ``BloscCodec.to_dict()``)"""

    cname: BloscCname
    clevel: int
    shuffle: BloscShuffle
    blocksize: int


@dataclasses.dataclass(frozen=True)
class BloscCompression:
    """Blosc compression of array chunks"""

    #: Compressor used by blosc
    cname: BloscCname = "lz4"
    #: Compression level (0: no compression, 9: maximum compression)
    clevel: int = 5
    #: Shuffle filter applied before compression
    shuffle: BloscShuffle = "bitshuffle"
    #: Block size in bytes (0: automatic)
    blocksize: int = 0

    def __post_init__(self) -> None:
        if self.cname not in typing.get_args(BloscCname):
            raise ValueError(f"Unsupported blosc compressor {self.cname!r}, supported: {typing.get_args(BloscCname)}")
        if not 0 <= self.clevel <= 9:
            raise ValueError(f"Blosc compression level needs to be in [0, 9], got {self.clevel}")
        if self.shuffle not in _BLOSC_SHUFFLES:
            raise ValueError(f"Unsupported blosc shuffle {self.shuffle!r}, supported: {_BLOSC_SHUFFLES}")
        if self.blocksize < 0:
            raise ValueError(f"Blosc block size needs to be non-negative, got {self.blocksize}")

    def to_numcodecs(self) -> numcodecs.Blosc:
        return numcodecs.Blosc(
            cname=self.cname,
            clevel=self.clevel,
            shuffle=_BLOSC_SHUFFLES.index(self.shuffle),
            blocksize=self.blocksize,
        )

    @staticmethod
    def from_numcodecs(compressor: numcodecs.Blosc) -> BloscCompression:
        config = compressor.get_config()
        return BloscCompression(
            cname=config["cname"],
            clevel=config["clevel"],
            shuffle=_BLOSC_SHUFFLES[config["shuffle"]],
            blocksize=config["blocksize"],
        )

    @staticmethod
    def from_config_v3(config: BloscConfigV3) -> BloscCompression:
        """From the configuration of a zarr format v3 ``blosc`` codec"""
        return BloscCompression(
            cname=config["cname"], clevel=config["clevel"], shuffle=config["shuffle"], blocksize=config["blocksize"]
        )


ZarrNode = Union[zarr.Group, zarr.Array]


class EncodedChunks(NamedTuple):
    """The chunk records of an array encoded by :meth:`Backend.encode_chunks`"""

    #: Chunk shape (resolved, also for automatic chunk shapes)
    chunks: Tuple[int, ...]
    #: Fill value of the array's node metadata (a numpy scalar of the array's dtype)
    fill_value: FillValue
    #: Records of the stored chunks, by chunk coordinates
    records: Dict[Tuple[int, ...], bytes]


class Backend(ABC, Generic[StoreT]):
    """zarr-python version specific operations of nodes and stores (implemented by the backend of each zarr-python
    version, for the store type of its zarr-python version)"""

    #: zarr formats supported by the zarr-python version
    supported_zarr_formats: Tuple[ZarrFormat, ...]

    # -- nodes -----------------------------------------------------------------

    @abstractmethod
    def zarr_format(self, node: ZarrNode) -> ZarrFormat:
        """The zarr format of a node"""
        ...

    @abstractmethod
    def open_member(self, group: zarr.Group, path: str) -> ZarrNode:
        """Opens a (nested) member of a group (raises KeyError if it doesn't exist)"""
        ...

    @abstractmethod
    def member_names(self, group: zarr.Group) -> List[str]:
        """Names of the direct members of a group"""
        ...

    @abstractmethod
    def has_member(self, group: zarr.Group, name: str) -> bool:
        """True if a group has a direct member with the given name"""
        ...

    @abstractmethod
    def member_groups(self, group: zarr.Group) -> List[Tuple[str, zarr.Group]]:
        """Direct member groups of a group"""
        ...

    @abstractmethod
    def member_arrays(self, group: zarr.Group) -> List[Tuple[str, zarr.Array]]:
        """Direct member arrays of a group"""
        ...

    @abstractmethod
    def create_group(self, group: zarr.Group, name: str, attributes: Optional[Attributes]) -> zarr.Group:
        """Creates a member group (raises if a member with the name exists already)"""
        ...

    @abstractmethod
    def update_attributes(self, node: ZarrNode, attributes: Attributes) -> None:
        """Updates (merges) the attributes of a node"""
        ...

    @abstractmethod
    def require_group(self, group: zarr.Group, name: str) -> zarr.Group:
        """Returns a member group, creating it if it doesn't exist yet"""
        ...

    @abstractmethod
    def create_array(
        self,
        group: zarr.Group,
        name: str,
        data: npt.NDArray[np.generic],
        chunks: Union[Tuple[int, ...], Literal["auto"]],
        compression: Optional[BloscCompression],
        attributes: Optional[Attributes],
    ) -> zarr.Array:
        """Creates a member array initialized with data"""
        ...

    @abstractmethod
    def create_empty_array(
        self,
        group: zarr.Group,
        name: str,
        shape: Tuple[int, ...],
        dtype: np.dtype,
        chunks: Tuple[int, ...],
        compression: Optional[BloscCompression],
        fill_value: FillValue,
        attributes: Optional[Attributes],
    ) -> zarr.Array:
        """Creates a member array without chunks (read as the fill value until written, see :meth:`write`), with the
        node metadata :meth:`create_array` writes for the same dtype, chunks and compression.

        Callers pass a writable group, a resolved chunk shape (positive sizes, one per dimension of ``shape``) and a
        resolved fill value (the dtype's zero if not given). Implementations store no chunk records, and configure the
        array so that later writes store chunks equal to the fill value (as :meth:`create_array` does).
        """
        ...

    @abstractmethod
    def encode_chunks(
        self,
        data: npt.NDArray[np.generic],
        zarr_format: ZarrFormat,
        chunks: Union[Tuple[int, ...], Literal["auto"]],
        compression: Optional[BloscCompression],
    ) -> EncodedChunks:
        """Encodes the chunks of an array as :meth:`create_array` writes them (into an in-memory store of the call, so
        concurrent calls share no state).

        Callers pass a numpy array, a zarr format and a chunk shape resolved as for :meth:`create_array`.
        Implementations may run on any thread and share no state between calls. They return the resolved chunk shape,
        the fill value of the node metadata as a numpy scalar of the array's dtype, and the records
        :meth:`create_array` stores for the same data, dtype, chunks and compression (byte-identical), by chunk
        coordinates. Raises ValueError for zarr formats the zarr-python version doesn't support.
        """
        ...

    @staticmethod
    @abstractmethod
    def chunk_grid_shape(shape: Tuple[int, ...], chunks: Tuple[int, ...]) -> Tuple[int, ...]:
        """The number of chunks of an array per dimension (the range of the chunk coordinates of its records).

        Callers pass a shape and a chunk shape of the same dimensions. The coordinates of the records of
        :meth:`encode_chunks` lie in this range (e.g., zarr-python 2 stores 0-dimensional arrays at ``(0,)``).
        """
        ...

    @abstractmethod
    def write_chunk_record(self, array: zarr.Array, coords: Tuple[int, ...], record: bytes) -> None:
        """Stores an encoded chunk record (see :meth:`encode_chunks`) of an array at the chunk's key.

        Callers pass arrays of writable stores created by :meth:`create_empty_array` with the dtype, chunks,
        compression and fill value of the encoding, and coordinates within :meth:`chunk_grid_shape`. Implementations
        store the record unchanged. Rewrites of records of indexed tar archives raise the archive's
        :class:`~ncore.impl.data.itar.RecordExistsError` (propagated unchanged).
        """
        ...

    @abstractmethod
    def write(self, array: zarr.Array, selection: Selection, data: npt.ArrayLike) -> None:
        """Writes data to a basic selection of an array (see :meth:`is_basic_selection`). The chunks the selection
        touches are stored (also chunks equal to the fill value), all other chunks are not written.

        Callers pass basic selections only, of arrays of writable stores. Implementations store the touched chunks with
        the records :meth:`create_array` writes for the same data (also for arrays opened with zarr-python's default
        configuration, which skips chunks equal to the fill value). Rewrites of records of indexed tar archives raise
        the archive's :class:`~ncore.impl.data.itar.RecordExistsError` (propagated unchanged).
        """
        ...

    @staticmethod
    def is_basic_selection(selection: Selection) -> bool:
        """True for selections of (tuples of) integers, slices with unit step, and Ellipsis"""
        for item in selection if isinstance(selection, tuple) else (selection,):
            if item is Ellipsis or (isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_))):
                continue
            if isinstance(item, slice) and item.step in (None, 1):
                continue
            return False
        return True

    @staticmethod
    def read_result(value: npt.ArrayLike) -> ReadResult:
        """The result of a read of zarr-python as :data:`ReadResult`.

        numpy scalars are returned as is (they are immutable). Arrays are returned without copies and marked read-only.
        Other values (python scalars, array-likes, which zarr-python's result types include, but its numpy buffers
        don't return) are converted to read-only numpy arrays.
        """
        if isinstance(value, np.generic):
            return value
        array: npt.NDArray[Any] = np.asarray(value)
        array.setflags(write=False)
        return array

    @staticmethod
    def chunk_view(record: bytes, dtype: np.dtype, shape: Tuple[int, ...]) -> Optional[npt.NDArray[Any]]:
        """The data of an array stored as a single uncompressed chunk (a read-only view of the chunk record, no copies),
        None if the record doesn't match the array"""
        if len(record) != dtype.itemsize * math.prod(shape):
            return None
        return np.frombuffer(record, dtype=dtype).reshape(shape)

    @staticmethod
    def blob(value: ReadResult) -> bytes:
        """A binary blob from the result of a complete read of a blob array (see
        :meth:`ncore.impl.data.nodes.Group.create_bytes_array`).

        Blob arrays are 0-dimensional fixed-length bytes arrays (zarr format v2), or 1-dimensional ``uint8`` arrays
        (zarr format v3). Results that are views of a chunk record (see :meth:`chunk_view`) return this record (no
        copy), all other results are copied once. Raises TypeError for results of other arrays.
        """
        if isinstance(value, bytes):  # fixed-length bytes scalar (numpy.bytes_, trailing NUL bytes are stripped)
            return value
        if not isinstance(value, np.ndarray) or not (
            (value.dtype == np.uint8 and value.ndim == 1) or (value.dtype.kind == "S" and value.ndim == 0)
        ):
            raise TypeError(f"Not a binary blob: {getattr(value, 'dtype', type(value).__name__)}")
        record = value.base
        while isinstance(record, np.ndarray):  # (views of views, e.g. reshaped)
            record = record.base
        if isinstance(record, bytes) and len(record) == value.nbytes:
            blob = record  # (the chunk record the array is a view of: no copy)
        else:
            blob = value.tobytes()  # (the copy, e.g. of blobs of multiple chunks)
        # (fixed-length bytes strip trailing NUL bytes, as numpy: no copy without trailing NUL bytes)
        return blob.rstrip(b"\x00") if value.dtype.kind == "S" else blob

    @staticmethod
    def check_read_out(out: np.ndarray, shape: Tuple[int, ...], dtype: np.dtype) -> None:
        """Validates an output array of a read of the given shape and dtype (raises ValueError unless it has this shape
        and dtype, and is C-contiguous and writeable)"""
        if out.shape != shape or out.dtype != dtype:
            raise ValueError(f"Output array of {out.shape} {out.dtype} doesn't match the read ({shape} {dtype})")
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("Output arrays of reads need to be C-contiguous and writeable")

    @abstractmethod
    def read(self, array: zarr.Array, selection: Selection, out: Optional[np.ndarray] = None) -> ReadResult:
        """Reads (a selection of) the data of an array (see :data:`ReadResult`).

        Fast path: complete reads of arrays stored as a single uncompressed chunk return a read-only view of the chunk
        record (see :meth:`chunk_view`, no copies). Fallback: all other reads (partial reads, compressed / multi-chunk
        arrays, chunks not stored, which read as the fill value) are decoded by zarr-python (see :meth:`read_result`).

        Callers pass ``out`` unvalidated. Implementations validate it with :meth:`check_read_out` before any I/O
        (raising its ValueError), write the data into it and return ``out`` itself (writeable, also for single
        uncompressed chunks, which are copied). Without ``out``, results are read-only (views or new arrays).
        """
        ...

    @abstractmethod
    async def read_async(self, array: zarr.Array, selection: Selection, out: Optional[np.ndarray] = None) -> ReadResult:
        """Reads (a selection of) the data of an array asynchronously, with the results and the contract of
        :meth:`read` (also for ``out``), without blocking the running event loop (blocking work runs on worker
        threads)"""
        ...

    @abstractmethod
    def compression(self, array: zarr.Array) -> Optional[BloscCompression]:
        """The blosc compression of an array (None if uncompressed, raises ValueError for other compressors)"""
        ...

    # -- stores ----------------------------------------------------------------

    @abstractmethod
    def zarr_store(self, store: object) -> StoreT:
        """A zarr-python store of the backend's zarr-python version (raises TypeError for other objects, e.g. stores of
        other zarr-python versions)"""
        ...

    @abstractmethod
    def is_read_only(self, store: StoreT) -> bool:
        """Whether a store is opened for reading only (e.g., indexed tar archives opened for reading)"""
        ...

    @abstractmethod
    def indexed_tar_store(self, archive: IndexedTarArchive) -> StoreT:
        """A zarr-python store of the records of an indexed tar archive"""
        ...

    @abstractmethod
    def directory_store(self, path: UPath) -> StoreT:
        """A zarr-python store of a local directory (a directory per group / array, a file per record)"""
        ...

    @abstractmethod
    def create_root_group(self, store: StoreT, zarr_format: ZarrFormat, attributes: Attributes) -> zarr.Group:
        """Creates the root group of a hierarchy in a store"""
        ...

    @abstractmethod
    def open_root_group(self, store: StoreT, consolidated: bool) -> zarr.Group:
        """Opens the root group of a hierarchy for reading: from its consolidated metadata record if consolidated
        (raises KeyError if the hierarchy has none), otherwise from its node metadata records"""
        ...

    @abstractmethod
    def has_consolidated_metadata(self, store: StoreT) -> bool:
        """Whether a store has a consolidated metadata record this backend can open (see :meth:`open_root_group`).

        Implementations check for the record's key only (no reads of node metadata), and return True only for records
        :meth:`open_root_group` opens with ``consolidated=True``.
        """
        ...

    @abstractmethod
    def consolidate(self, store: StoreT) -> None:
        """Stores the consolidated metadata record of the hierarchy of a store (after writing all nodes)"""
        ...
