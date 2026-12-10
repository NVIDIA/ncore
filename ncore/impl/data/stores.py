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

from __future__ import annotations

import io
import logging
import lzma
import os
import struct
import tarfile

from dataclasses import dataclass, field
from enum import IntEnum, auto, unique
from pathlib import Path
from threading import Lock, RLock
from typing import IO, Any, Dict, Iterable, Iterator, List, Literal, NamedTuple, Optional, Set, Union, cast

import cbor2
import zarr

from numcodecs import compat
from upath import UPath
from zarr._storage.store import Store
from zarr.util import json_loads, normalize_storage_path


_logger = logging.getLogger(__name__)


class InvalidArchiveError(ValueError):
    """A file opened by :class:`IndexedTarStore` for reading is not a valid indexed tar file (e.g., truncated or
    corrupt): its index header or tar index is invalid"""


class IndexedTarStore(Store):
    """A zarr store over *indexed* tar files

    Parameters
    ----------
    itar_path : string
        Location of the tar file (needs to end with '.itar').
    mode : string, optional, default 'r'
        One of 'r' to read an existing file, or 'w' to truncate and write a new
        file.
    index_tail_read_size : int or None, optional, default 1 << 20 (1 MiB)
        Maximum bytes read from the tail of the file in a single I/O call to load the tar index.
        Covers both the small index header and (ideally) the compressed index payload.
        If not specified, perform separate reads for header and payload,
        which is more robust for large indices, but requires two I/O calls.
        Will be increased to at least one tar block size if specified smaller,
        since the header is located in the last block.
        Default 1 MiB size fits typical use cases, but may be increased if the compressed
        index size is expected to be larger or decreased if remote access chunk sizes are smaller.

    Read mode retains the byte range loaded for the index (the tail read) as an in-memory
    cache. Any store key whose payload lies entirely in that range is served from the cache
    without an additional read, so overlapping zarr chunks near the end of the archive do
    not repeat the same high-latency tail I/O.

    After modifying a IndexedTarStore, the ``close()`` method must be called, otherwise
    essential data will not be written to the underlying files. The IndexedTarStore
    class also supports the context manager protocol, which ensures the ``close()``
    method is called on leaving the context, e.g.::

        >>> with IndexedTarStore('data/array.itar', mode='w') as store:
        ...     z = zarr.zeros((10, 10), chunks=(5, 5), store=store)
        ...     z[...] = 42
        ...     # no need to call store.close()

    """

    _erasable = False

    @dataclass
    class TarRecord:
        """A file record within a tar file"""

        offset_data: int
        size: int

    @dataclass
    class TarRecordIndex:
        """All file records within a tar file"""

        records: Dict[str, IndexedTarStore.TarRecord] = field(default_factory=dict)

    class TailBuffer(NamedTuple):
        """Cached byte range from the tail of the archive file.

        Retains the raw bytes of the single tail I/O read performed when the
        index is loaded so that payloads falling entirely within that range can
        be served from memory without an additional file read.
        """

        start: int  #: File byte offset where the tail read began
        data: bytes  #: Raw bytes read from *start* to the end of the file

    def __init__(
        self,
        itar_path: Union[str, Path, UPath],
        mode: Literal["r", "w"] = "r",
        index_tail_read_size: Optional[int] = 1 << 20,  # 1 MiB by default
    ) -> None:
        if mode not in ["r", "w"]:
            raise ValueError("TarRecordIndex: only r/w modes supported")

        # store properties
        self.mode = mode

        # Current understanding is that tarfile module in stdlib is not thread-safe,
        # and so locking is required for both read and write. However, this has not
        # been investigated in detail, perhaps no lock is needed if mode='r'.
        self.mutex = RLock()

        # convert str / Path to absolute UPath uncondtionally
        itar_upath = UPath(itar_path)
        if itar_upath.protocol == "":
            # use UPath-internal `file://` protocol for local files
            itar_upath = UPath("file://" + str(itar_upath))

        self.itar_upath = itar_upath.absolute()

        self._tail_buffer: Optional[IndexedTarStore.TailBuffer] = None

        # open file object (require file to be both writeable and readable when writing) and
        # tar file (only required for write mode, read mode directly uses file object)
        self.tar_file_object: IO[Any]
        self.tar_file: Optional[tarfile.TarFile] = None
        if self.mode == "r":
            self.tar_file_object = self.itar_upath.open("rb")
        else:
            # universal_path for Python 3.8 (<=0.2.6) doesn't expose a
            # write/read mode in it's static type-hints, although "wb+" is still accepted
            # if the FS supports it, so ignore type-checker here
            self.tar_file_object = self.itar_upath.open("wb+")  # type: ignore[call-overload]

            self.tar_file = tarfile.TarFile(fileobj=self.tar_file_object, mode="w")

        # init / load index table
        if self.mode == "r":
            self.index, self._tail_buffer = self._load_tar_index(self.tar_file_object, index_tail_read_size)
        else:
            self.index = self.TarRecordIndex()

    def __delitem__(self, _: str) -> None:
        raise NotImplementedError("Deleting items is not supported")

    def __iter__(self) -> Iterator[str]:
        with self.mutex:
            return iter(self.index.records.keys())

    def __len__(self) -> int:
        with self.mutex:
            return len(self.index.records)

    def __contains__(self, item: object) -> bool:
        with self.mutex:
            return item in self.index.records

    def __getitem__(self, item: str) -> bytes:
        with self.mutex:
            # Query index for file record
            record = self.index.records[item]  # raises KeyError if not in archive

            # Check if payload is contained in tail buffer
            if (tail := self._tail_buffer) is not None:
                tail_start = tail.start
                tail_end = tail_start + len(tail.data)
                offset_data = record.offset_data
                if offset_data >= tail_start and offset_data + record.size <= tail_end:
                    return tail.data[offset_data - tail_start : offset_data - tail_start + record.size]

            # Remember current tar file position
            current_position = self.tar_file_object.tell()

            # Read the value
            self.tar_file_object.seek(record.offset_data)
            value = self.tar_file_object.read(record.size)

            # Return tar file to previous location
            self.tar_file_object.seek(current_position)

            return value

    def __setitem__(self, item: str, value) -> None:
        if self.mode != "w":
            raise zarr.errors.ReadOnlyError

        with self.mutex:
            if item in self.index.records:
                raise ValueError(f"{item} already exists, update is not supported")

            value_bytes: bytes = compat.ensure_bytes(value)
            value_size: int = len(value_bytes)

            # Remember current tar file position, which is the start of the header
            header_start_position = self.tar_file_object.tell()

            # Store value in tar-file (will pre-pend a potentially *multi*-block header depending on item path-lengths)
            tarinfo = tarfile.TarInfo(item)
            tarinfo.size = value_size

            cast(tarfile.TarFile, self.tar_file).addfile(tarinfo, fileobj=io.BytesIO(value_bytes))

            # End position after writing both header and payload
            end_position = self.tar_file_object.tell()

            # Determine the effective value's payload size as a multiple of blocksize
            payload_size = value_size
            if remainder := payload_size % tarfile.BLOCKSIZE:
                payload_size += tarfile.BLOCKSIZE - remainder

            # Determine the effective header-size (can be multiple blocks for long path names)
            header_size = end_position - header_start_position - payload_size

            # Construct record from reconstructed size-information
            record = self.TarRecord(
                # Effective start of the data in the tar file (current tar file position + header-size)
                header_start_position + header_size,
                # Length of the data
                value_size,
            )

            self.index.records[item] = record

    def __enter__(self) -> IndexedTarStore:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Needs to be called after finishing updating the store"""
        with self.mutex:
            if self.mode == "w":
                # Closing the tar file appends two finishing blocks to the end of the file
                # if in write mode, but doesn't close the internal file object yet
                cast(tarfile.TarFile, self.tar_file).close()

                # Add index if writing
                self._save_tar_index(self.tar_file_object, self.index)

            self.tar_file_object.close()

    def reload_resources(self) -> None:
        """Reloads the tar file object *only* - useful to re-initialize the store in multi-process 'fork()' settings"""
        with self.mutex:
            # get current tar file path and seek positions, and close file object
            current_position = self.tar_file_object.tell()
            self.tar_file_object.close()

            # reload file object (require file to be both writeable and readable when writing)
            if self.mode == "r":
                self.tar_file_object = self.itar_upath.open("rb")
            else:
                # universal_path for Python 3.8 (<=0.2.6) doesn't expose a
                # write/read mode in it's static type-hints, although "rb+" is still accepted
                # if the FS supports it, so ignore type-checker here
                self.tar_file_object = self.itar_upath.open("rb+")  # type: ignore[call-overload]

            if self.mode == "w":
                # assign the new file object to the tar file (only required for write mode)
                cast(tarfile.TarFile, self.tar_file).fileobj = self.tar_file_object

            # seek to previous position
            self.tar_file_object.seek(current_position)

    # Methods / constants for storing index header and payload
    INDEX_HEADER_MAGIC = b"itar"

    # Index header binary format (20-bytes)
    #
    # <little-endian
    # IndexMagic  - 4s - 4xchar             - 4bytes
    # IndexType   - I  - unsigned int       - 4bytes
    # IndexOffset - Q  - unsigned long long - 8bytes
    # IndexSize   - I  - unsigned int       - 4bytes
    INDEX_HEADER_FORMAT = "<4sIQI"

    class IndexHeader(NamedTuple):
        """A decoded index header"""

        magic: bytes
        type: int
        offset: int
        size: int

    @unique
    class IndexType(IntEnum):
        """Enumerates different possible index storage types"""

        CBOR_LZMA_XZ_V1 = auto()

    # Maximum decompressed size of loaded indices (4 GiB): larger indices (e.g., decompression bombs of corrupt or
    # malicious files) are rejected while decompressing, unless disabled via INDEX_NO_SIZE_CHECK_ENV
    INDEX_MAX_DECOMPRESSED_SIZE = 4 << 30

    # Environment variable disabling the decompressed size check of loaded indices if set to 1, true, yes or on
    INDEX_NO_SIZE_CHECK_ENV = "NCORE_ITAR_NO_INDEX_SIZE_CHECK"

    @classmethod
    def _index_max_decompressed_size(cls) -> Optional[int]:
        """The maximum decompressed size of loaded indices (None if disabled via INDEX_NO_SIZE_CHECK_ENV)"""
        if os.environ.get(cls.INDEX_NO_SIZE_CHECK_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
            return None
        return cls.INDEX_MAX_DECOMPRESSED_SIZE

    @classmethod
    def _decode_index(cls, index_binary: bytes) -> Dict[str, IndexedTarStore.TarRecord]:
        """The records of a lzma-compressed (xz archive format) CBOR index, decompressing at most
        :meth:`_index_max_decompressed_size` bytes. Raises InvalidArchiveError for invalid indices (checks of the
        structure only: the records aren't validated, which would iterate them)."""
        max_size = cls._index_max_decompressed_size()
        decompressor = lzma.LZMADecompressor()
        try:
            decompressed = decompressor.decompress(index_binary, -1 if max_size is None else max_size + 1)
        except lzma.LZMAError as error:
            raise InvalidArchiveError(f"IndexedTarStore: invalid index, not an xz stream: {error}") from error
        if max_size is not None and len(decompressed) > max_size:
            raise InvalidArchiveError(
                f"IndexedTarStore: invalid index, decompressed size exceeds the maximum of {max_size} bytes (set "
                f"{cls.INDEX_NO_SIZE_CHECK_ENV}=1 to load larger indices)"
            )
        if not decompressor.eof:
            raise InvalidArchiveError("IndexedTarStore: invalid index, truncated xz stream")
        if decompressor.unused_data:
            raise InvalidArchiveError(
                f"IndexedTarStore: invalid index, {len(decompressor.unused_data)} bytes of trailing data after the xz "
                "stream"
            )
        try:
            document: object = cbor2.loads(decompressed)
        except cbor2.CBORDecodeError as error:
            raise InvalidArchiveError(f"IndexedTarStore: invalid index, not a CBOR document: {error}") from error
        if not isinstance(document, dict):
            raise InvalidArchiveError(f"IndexedTarStore: invalid index, not a CBOR map: {type(document).__name__}")
        table = cast(Dict[str, object], document)
        items, offset_datas, sizes = table.get("items"), table.get("offset_datas"), table.get("sizes")
        if not (isinstance(items, list) and isinstance(offset_datas, list) and isinstance(sizes, list)):
            raise InvalidArchiveError("IndexedTarStore: invalid index, expected lists items, offset_datas and sizes")
        if not len(items) == len(offset_datas) == len(sizes):
            raise InvalidArchiveError(
                f"IndexedTarStore: invalid index, {len(items)} keys, {len(offset_datas)} offsets and {len(sizes)} sizes"
            )
        # (checks of the structure only: the types of the record keys, offsets and sizes aren't validated, which would
        # iterate the records)
        return {
            item: cls.TarRecord(offset, size)
            for item, offset, size in zip(cast(List[str], items), cast(List[int], offset_datas), cast(List[int], sizes))
        }

    @classmethod
    def _load_tar_index(
        cls, tar_file_object: IO[Any], index_tail_read_size: Optional[int]
    ) -> tuple[TarRecordIndex, TailBuffer]:
        """Loads a tar record index from the end of a tar file object.

        Returns the parsed index and a :class:`TailBuffer` representing the
        single tail read used to locate the index.  Callers may reuse the
        buffer to satisfy reads for payloads that fall entirely within that range.
        """
        # Determine tail read size
        if index_tail_read_size is None or index_tail_read_size < tarfile.BLOCKSIZE:
            index_tail_read_size = tarfile.BLOCKSIZE  # explicit separate reads

        original_file_position = tar_file_object.tell()

        # Determine file size
        tar_file_object.seek(0, os.SEEK_END)
        file_size = tar_file_object.tell()

        # Read up to index_tail_read_size from the tail in one read call
        tail_buffer_size = min(file_size, index_tail_read_size)
        tar_file_object.seek(file_size - tail_buffer_size)
        tail_buffer = tar_file_object.read(tail_buffer_size)

        # (files smaller than a block don't hold an index header)
        if len(tail_buffer) < tarfile.BLOCKSIZE:
            raise InvalidArchiveError("IndexedTarStore: invalid index header, can't load indexed tar file")

        # Extract the header from the last 512-byte block (it's guaranteed that the header fits into a single block)
        header_binary_size = struct.calcsize(cls.INDEX_HEADER_FORMAT)
        header_offset_in_tail_buffer = tail_buffer_size - tarfile.BLOCKSIZE
        header = cls.IndexHeader._make(
            struct.unpack(
                cls.INDEX_HEADER_FORMAT,
                tail_buffer[header_offset_in_tail_buffer : header_offset_in_tail_buffer + header_binary_size],
            )
        )

        if header.magic != cls.INDEX_HEADER_MAGIC:
            raise InvalidArchiveError("IndexedTarStore: invalid index header, can't load indexed tar file")

        # (the index starts at a block boundary, and ends before the index header in the last block)
        if header.offset % tarfile.BLOCKSIZE:
            raise InvalidArchiveError(
                f"IndexedTarStore: invalid index header, index offset {header.offset} not at a tar block boundary"
            )
        if (index_end := header.offset + header.size) > (header_start := file_size - tarfile.BLOCKSIZE):
            raise InvalidArchiveError(
                f"IndexedTarStore: invalid index header, index ends at {index_end}, after the index header at "
                f"{header_start} (truncated archive?)"
            )

        # Try to extract the compressed index payload from the tail buffer
        index_start_in_file = file_size - tail_buffer_size
        if header.offset >= index_start_in_file:
            # Payload is fully within the buffer we already read
            index_start_in_tail_buffer = header.offset - index_start_in_file
            index_binary = tail_buffer[index_start_in_tail_buffer : index_start_in_tail_buffer + header.size]
        else:
            # Rare: compressed index > index_tail_read_size — fall back to a second read
            tar_file_object.seek(header.offset)
            index_binary = tar_file_object.read(header.size)

        tar_file_object.seek(original_file_position)

        if len(index_binary) != header.size:
            raise InvalidArchiveError(
                f"IndexedTarStore: read {len(index_binary)} bytes of the index of {header.size} bytes (truncated "
                "archive?)"
            )

        if header.type == cls.IndexType.CBOR_LZMA_XZ_V1.value:
            _logger.debug(f"IndexedTarStore: lzma-compressed (xz archive format) index load size={len(index_binary)}")

            # load table (SOA)
            records = cls._decode_index(index_binary)
        else:
            raise TypeError(f"IndexedTarStore: unsupported header type {header.type}")

        # Construct record index from loaded table
        index = cls.TarRecordIndex(records)
        return index, cls.TailBuffer(start=index_start_in_file, data=tail_buffer)

    @classmethod
    def _save_tar_index(cls, tar_file_object: IO[Any], index: TarRecordIndex) -> None:
        """Saves a tar record index at the end of a tar file object (needs to be finalized / have two empty blocks appended already)"""

        def fill_block() -> None:
            # Fill up block with zeros
            _, remainder = divmod(tar_file_object.tell(), tarfile.BLOCKSIZE)
            if remainder > 0:
                tar_file_object.write(tarfile.NUL * (tarfile.BLOCKSIZE - remainder))

            assert tar_file_object.tell() % tarfile.BLOCKSIZE == 0, "Tar file not at block boundary"

        # Remember where we are storing the index
        index_offset = tar_file_object.tell()

        assert index_offset % tarfile.BLOCKSIZE == 0, "Tar file not at block boundary"

        # Reformat index table as SOA (sorted by offset)
        table = [(item, record.offset_data, record.size) for (item, record) in index.records.items()]
        items, offset_datas, sizes = list(zip(*sorted(table, key=lambda data: data[1]))) if len(table) else ([], [], [])

        # Append compressed table to tar file
        with io.BytesIO() as index_buffer:
            # Compress table to in-memory buffer
            with lzma.open(index_buffer, "wb", format=lzma.FORMAT_XZ) as lzma_file:
                cbor2.dump({"items": items, "offset_datas": offset_datas, "sizes": sizes}, lzma_file)
                decompressed_size = lzma_file.tell()

            index_binary = index_buffer.getvalue()
            index_size = len(index_binary)

            _logger.debug(f"IndexedTarStore lzma-compressed index store size={index_size}")
            if decompressed_size > cls.INDEX_MAX_DECOMPRESSED_SIZE:
                _logger.warning(
                    f"IndexedTarStore: the index of {len(items)} records decompresses to {decompressed_size} bytes, "
                    f"more than the maximum of {cls.INDEX_MAX_DECOMPRESSED_SIZE} bytes of loaded indices: loading the archive "
                    f"requires {cls.INDEX_NO_SIZE_CHECK_ENV}=1"
                )

            # Append buffer to tar file
            tar_file_object.write(index_binary)

            fill_block()

        # Create index header block
        assert struct.calcsize(cls.INDEX_HEADER_FORMAT) <= tarfile.BLOCKSIZE, (
            "Index header larger than single block size"
        )
        header_binary = struct.pack(
            cls.INDEX_HEADER_FORMAT,
            cls.INDEX_HEADER_MAGIC,
            cls.IndexType.CBOR_LZMA_XZ_V1.value,
            index_offset,
            index_size,
        )
        _logger.debug(f"IndexedTarStore: header store size={len(header_binary)}")

        # Append index header to tar file
        tar_file_object.write(header_binary)
        fill_block()


def consolidate_compressed_metadata(store: zarr.storage.BaseStore, metadata_key=".zmetadata.cbor.xz") -> None:
    """Consolidate all metadata for groups and arrays within the given store
    into a single compressed cbor resource and put it under the given key.

    See Also
    --------
    zarr.consolidate_metadata
    """
    store = zarr.storage.normalize_store_arg(store, mode="w")

    version = store._store_version

    if version == 2:

        def is_zarr_key(key) -> bool:
            return key.endswith(".zarray") or key.endswith(".zgroup") or key.endswith(".zattrs")

    else:
        raise NotImplementedError("Only supporting V2 stores")

    # Collect all meta-data
    out = {
        "zarr_consolidated_format": 1,
        "metadata": {key: json_loads(store[key]) for key in store if is_zarr_key(key)},
    }

    with io.BytesIO() as metadata_buffer:
        # Compress meta-data to in-memory buffer
        with lzma.open(metadata_buffer, "wb") as lzma_file:
            cbor2.dump(out, lzma_file)

        store[metadata_key] = metadata_buffer.getvalue()


class ConsolidatedCompressedMetadataStore(zarr.storage.ConsolidatedMetadataStore):
    """A layer over other storage, where the metadata has been consolidated into a single compressed key.

    Group listings (``listdir``, used by zarr-python for ``Group.keys()`` / ``groups()`` / ``arrays()``) are served
    from an index of the children of all paths of the node metadata keys. zarr-python's key-value store, which holds
    the decoded metadata, has no listing of its own: it scans all node metadata keys of the hierarchy per listing,
    which makes every listing cost time proportional to the size of the whole hierarchy (e.g., ~10 ms per listing of a
    frame's group for sequences of ~36,000 node metadata keys) instead of to the size of the listed group.

    The index is built once, on the first listing (a single pass over all keys), and kept for the lifetime of the store
    (its size is proportional to the number of keys, as the decoded metadata itself). The consolidated metadata is
    read-only, so the index never needs to be invalidated. Hierarchies opened without consolidated metadata list groups
    via the underlying store and don't use this index (zarr-python then scans the keys of all records of the store per
    listing).
    """

    # Overwrite constructor to perform decompression of metadata
    def __init__(self, store: zarr.storage.StoreLike, metadata_key=".zmetadata.cbor.xz") -> None:
        self.store = Store._ensure_store(store)

        # retrieve consolidated metadata
        meta = cbor2.loads(lzma.LZMADecompressor().decompress(self.store[metadata_key]))

        # check format of consolidated metadata
        consolidated_format = meta.get("zarr_consolidated_format", None)
        if consolidated_format != 1:
            raise zarr.MetadataError("unsupported zarr consolidated metadata format: %s" % consolidated_format)

        # decode metadata
        self.meta_store: zarr.storage.Store = zarr.KVStore(meta["metadata"])
        # (the sorted children names by path, built on the first listing: see listdir)
        self._children: Optional[Dict[str, List[str]]] = None
        self._children_lock = Lock()

    def listdir(self, path: Optional[str] = None) -> List[str]:
        """The names of the children of a path, as zarr-python's key-value store lists them, from the index of the node
        metadata keys (built on the first listing, thread-safe; copies, so callers may modify them)"""
        if self._children is None:
            with self._children_lock:
                if self._children is None:
                    self._children = self._index_children(self.meta_store)
        return list(self._children.get(normalize_storage_path(path), []))

    @staticmethod
    def _index_children(keys: Iterable[str]) -> Dict[str, List[str]]:
        """The sorted names of the children of all paths of the keys (all prefixes of each key, as zarr-python's
        key-value store lists them)"""
        children: Dict[str, Set[str]] = {}
        for key in keys:
            parts = key.split("/")
            for depth in range(len(parts)):
                children.setdefault("/".join(parts[:depth]), set()).add(parts[depth])
        return {path: sorted(names) for path, names in children.items()}


def open_compressed_consolidated(
    store: zarr.storage.StoreLike, metadata_key=".zmetadata.cbor.xz", mode="r+", **kwargs
) -> zarr.hierarchy.Group:
    """Open group using metadata previously consolidated and compressed into a single key.

    See Also
    --------
    consolidate_compressed_metadata
    zarr.open_consolidated
    """

    # normalize parameters
    zarr_version = kwargs.get("zarr_version")
    store = zarr.storage.normalize_store_arg(
        store, storage_options=kwargs.get("storage_options"), mode=mode, zarr_version=zarr_version
    )
    if mode not in {"r", "r+"}:
        raise ValueError("invalid mode, expected either 'r' or 'r+'; found {!r}".format(mode))

    path = kwargs.pop("path", None)
    if store._store_version == 2:
        ConsolidatedStoreClass = ConsolidatedCompressedMetadataStore
    else:
        raise NotImplementedError("Only supporting V2 stores")

    # setup metadata store
    meta_store = ConsolidatedStoreClass(store, metadata_key=metadata_key)

    # pass through
    chunk_store = kwargs.pop("chunk_store", None) or store
    return zarr.convenience.open(store=meta_store, chunk_store=chunk_store, mode=mode, path=path, **kwargs)
