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

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import gc
import hashlib
import importlib.metadata
import io
import json
import lzma
import os
import struct
import sys
import tarfile
import tempfile
import threading
import types
import typing
import unittest

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, Iterator, List, Mapping, Optional, Tuple, Union, cast
from unittest import mock

import cbor2
import fsspec.asyn
import numcodecs
import numpy as np
import parameterized
import zarr
import zarr.errors
import zarr.storage

from typing_extensions import Buffer
from upath import UPath

from ncore.impl.common.util import unpack_optional
from ncore.impl.data import encoding, itar, nodes
from ncore.impl.data.backend import V2_CONSOLIDATED_METADATA_KEY, V3_CONSOLIDATED_METADATA_KEY, Backend, ZarrFormat
from ncore.impl.data.encoding import decode_cbor_xz, decode_cbor_zlib, encode_cbor_xz
from ncore.impl.data.itar import IndexedTarArchive, IndexFormat, IndexTailRetention, is_node_metadata_key
from ncore.impl.data.json_types import JsonDocument, JsonLike, to_json, to_json_document
from ncore.impl.data.stores import IndexedTarZarrStore, Store, ZarrStoreAdapter
from ncore.impl.data.testing_fs import MscRemoteFileSystem, ReadOnlyBuffer, RemoteFileSystem, SyncRemoteFileSystem


#: None / values < 512 (separate reads of index header and index), 1 KiB, 1 MiB (default), edge cases around 512
INDEX_TAIL_READ_SIZES = [None, 1, 512, 513, 1 << 10, 1 << 20]

_ROOT_ATTRIBUTES = {"some": "thing"}

ZARR_PYTHON_3 = int(zarr.__version__.split(".", 1)[0]) >= 3

if ZARR_PYTHON_3:
    import zarr.codecs

    # (zarr-python 3 codecs, resolved at runtime: type checking also runs against zarr-python 2)
    TransposeCodec: Any = getattr(zarr.codecs, "TransposeCodec")
    ZstdCodec: Any = getattr(zarr.codecs, "ZstdCodec")
    LocalStore: Any = getattr(importlib.import_module("zarr.storage"), "LocalStore")

    from ncore.impl.data import backend_zarr3
    from ncore.impl.data.backend_zarr3 import (
        OffsetByteRequest,
        RangeByteRequest,
        SuffixByteRequest,
        default_buffer_prototype,
        run,
    )
else:
    from ncore.impl.data import backend_zarr2


#: All zarr formats (tests of zarr formats unsupported by the installed zarr-python version are skipped)
ZARR_FORMATS: Tuple[ZarrFormat, ...] = typing.get_args(ZarrFormat)


def _require(test: unittest.TestCase, zarr_format: ZarrFormat) -> None:
    if zarr_format not in nodes.SUPPORTED_ZARR_FORMATS:
        test.skipTest(f"zarr format v{zarr_format} requires zarr-python 3")


def _fill_reference(root: nodes.Group) -> None:
    rng = np.random.default_rng(0)
    root.create_array("foo", rng.random((3, 3, 3)), chunks=(2, 3, 3))
    sub = root.create_group("subgroup", attributes={"other": [1, 2, 3]})
    sub.create_array("foo", rng.random((5, 5, 5)), attributes={"unit": "m"})
    sub.create_array("empty", np.zeros((0, 3), dtype=np.float32))
    sub.create_bytes_array("blob", b"\x89PNG\x00some binary data", attributes={"format": "png"})


def _check_reference(test: unittest.TestCase, root: nodes.Group) -> None:
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(root.array("foo").read(), rng.random((3, 3, 3)))
    np.testing.assert_array_equal(root.array("subgroup/foo").read(), rng.random((5, 5, 5)))
    test.assertEqual(root.array("subgroup/empty").shape, (0, 3))
    test.assertEqual(root.array("subgroup/blob").read_bytes(), b"\x89PNG\x00some binary data")
    test.assertEqual(root.attrs, _ROOT_ATTRIBUTES)
    test.assertEqual(root.group("subgroup").attrs, {"other": [1, 2, 3]})
    test.assertEqual(root.array("subgroup/foo").attrs, {"unit": "m"})
    test.assertEqual(root.keys(), ["foo", "subgroup"])
    test.assertEqual(root.group("subgroup").keys(), ["blob", "empty", "foo"])
    test.assertEqual([name for name, _ in root.groups()], ["subgroup"])
    test.assertIn("blob", root.group("subgroup"))
    test.assertNotIn("missing", root.group("subgroup"))
    with test.assertRaises(KeyError):
        root.group("foo")
    with test.assertRaises(KeyError):
        root.array("subgroup")
    with test.assertRaises(KeyError):
        root.array("missing")


def _write(store: Store, consolidate: bool = True, zarr_format: ZarrFormat = 2) -> None:
    with store:
        _fill_reference(store.create_root_group(_ROOT_ATTRIBUTES, zarr_format=zarr_format))
        if consolidate:
            store.consolidate()


class TestIndexedTarArchive(unittest.TestCase):
    """Records of indexed tar archives"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    def test_read_async_of_local_archives(self):
        """Records of local archives are read asynchronously on worker threads (not on the running event loop), records
        held in memory directly"""
        records = {"a": b"0123456789", "empty": b"", "large": bytes(range(256)) * 64}
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in records.items():
                archive[key] = value
        archive = IndexedTarArchive(self.path, index_tail_read_size=None)
        self.assertFalse(archive.is_remote)
        pread = os.pread
        threads: Dict[int, str] = {}  # (by read size)

        def recording_pread(fd: int, size: int, offset: int) -> bytes:
            threads[size] = threading.current_thread().name
            return pread(fd, size, offset)

        async def reads() -> Dict[str, bytes]:
            return dict(zip(records, await asyncio.gather(*(archive.read_async(key) for key in records))))

        with mock.patch("os.pread", recording_pread):
            self.assertEqual(asyncio.run(reads()), records)
        # (positional reads of "a" and "large", empty records are held in memory)
        self.assertEqual(sorted(threads), sorted([len(records["a"]), len(records["large"])]))
        self.assertNotIn(threading.current_thread().name, threads.values())
        with self.assertRaises(KeyError):
            asyncio.run(archive.read_async("missing"))

    def test_read(self):
        """read() is the synchronous read of the mapping interface (archive[key]), incl. empty records and records of the
        index tail read"""
        records = {"a": b"0123456789", "empty": b"", "large": bytes(range(256)) * 64}
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in records.items():
                archive[key] = value
        for tail in (None, 1 << 20):  # (records read from the file, records of the tail read)
            archive = IndexedTarArchive(self.path, index_tail_read_size=tail)
            for key, value in records.items():
                self.assertEqual(archive.read(key), value, key)
                self.assertEqual(archive[key], value, key)
            with self.assertRaises(KeyError):
                archive.read("missing")

    def test_records(self):
        records = {"a": b"0123456789", "dir/b": b"x" * 513, "empty": b"", "l" * 150 + "/long-key": bytes(range(256))}
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in records.items():
                archive[key] = value
            self.assertEqual(archive["dir/b"], records["dir/b"])  # readable while writing
            with self.assertRaises(ValueError):  # write-once
                archive["a"] = b"again"

        archive = IndexedTarArchive(self.path)
        self.assertEqual(archive.keys(), list(records))
        self.assertEqual(len(archive), len(records))
        self.assertEqual({key: archive[key] for key in archive}, records)
        self.assertIn("a", archive)
        self.assertNotIn("missing", archive)
        with self.assertRaises(KeyError):
            archive["missing"]
        with self.assertRaises(ValueError):  # read-only
            archive["c"] = b"c"
        with self.assertRaises(NotImplementedError):
            del archive["a"]

        # archives are regular tar archives
        with tarfile.open(self.path) as tar:
            self.assertEqual({m.name: _read_member(tar, m) for m in tar.getmembers()}, records)

    @parameterized.parameterized.expand([(size,) for size in INDEX_TAIL_READ_SIZES])
    def test_index_tail_read_sizes(self, index_tail_read_size: Optional[int]):
        records = {f"r{i}": bytes([i]) * (i * 97) for i in range(40)}
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in records.items():
                archive[key] = value

        archive = IndexedTarArchive(self.path, index_tail_read_size=index_tail_read_size)
        self.assertEqual({key: archive[key] for key in archive}, records)

    def test_records_within_the_index_tail_read_require_no_reads(self):
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["first"] = b"1" * 1000
            archive["last"] = b"2" * 1000

        archive = IndexedTarArchive(self.path, index_tail_read_size=Path(self.path).stat().st_size)
        with mock.patch("os.pread", side_effect=AssertionError("unexpected read")):
            self.assertEqual(archive["first"], b"1" * 1000)
            self.assertEqual(archive["last"], b"2" * 1000)

    def test_records_partially_within_the_index_tail_read(self):
        """Records starting before the index tail read are read from the archive file"""
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["large"] = bytes(range(256)) * 64  # 16 KiB
            archive["small"] = b"s"

        file_size = Path(self.path).stat().st_size
        archive = IndexedTarArchive(self.path, index_tail_read_size=file_size - 1024)  # ends within "large"
        self.assertEqual(archive["large"], bytes(range(256)) * 64)
        self.assertEqual(archive["small"], b"s")

    def _write_two_records(self) -> None:
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["first"] = b"1" * 1000
            archive["last"] = b"2" * 1000

    @parameterized.parameterized.expand(
        [
            # (retention, tail read of the whole archive, opened from consolidated metadata, tail read kept)
            (retention, complete, consolidated, kept)
            for retention, kept_by in (
                ("release_if_consolidated", lambda complete, consolidated: not consolidated),
                ("release_after_opening", lambda complete, consolidated: False),
                ("keep_complete_archives", lambda complete, consolidated: complete),
                ("keep", lambda complete, consolidated: True),
            )
            for complete in (False, True)
            for consolidated in (False, True)
            for kept in (kept_by(complete, consolidated),)
        ]
    )
    def test_release_index_tail(self, retention: IndexTailRetention, complete: bool, consolidated: bool, kept: bool):
        """Released index tail reads free their memory, their records are read from the archive file after"""
        self._write_two_records()
        size = Path(self.path).stat().st_size
        last = _index(IndexedTarArchive(self.path)).records["last"]
        # (a tail read of the whole archive, or starting at the last record: "first" lies before it)
        archive = IndexedTarArchive(self.path, index_tail_read_size=size if complete else size - last.offset)
        index = _index(archive)
        self.assertEqual(index.tail.start == 0, complete)
        self.assertIsNotNone(index.in_memory(index.records["last"]))
        self.assertEqual(index.in_memory(index.records["first"]) is not None, complete)

        archive.release_index_tail(retention, consolidated=consolidated)
        tail = _index(archive).tail
        self.assertEqual(len(tail.data) > 0, kept)
        self.assertEqual(tail.start + len(tail.data), size)  # (still ends at the end of the archive)
        with mock.patch("os.pread", side_effect=os.pread) as pread:
            self.assertEqual(archive["last"], b"2" * 1000)
            self.assertEqual(asyncio.run(archive.read_async("last")), b"2" * 1000)
            self.assertEqual(archive["first"], b"1" * 1000)
        # (kept: records before the tail read are read from the file, released: all records)
        self.assertEqual(pread.call_count, (0 if complete else 1) if kept else 3)

    def test_release_index_tail_of_archives_opened_for_writing(self):
        """Releasing is a no-op for archives opened for writing"""
        with IndexedTarArchive(self.path, mode="w") as writing:
            writing["a"] = b"a"
            writing.release_index_tail("release_after_opening", consolidated=True)
            self.assertEqual(writing["a"], b"a")

    def test_release_index_tail_drops_unread_prefetched_records(self):
        self._write_two_records()
        archive = asyncio.run(IndexedTarArchive.open_async(self.path, prefetch_keys=("first",)))
        self.assertTrue(_index(archive)._prefetched)
        archive.release_index_tail("release_after_opening", consolidated=True)
        self.assertFalse(_index(archive)._prefetched)
        self.assertEqual(archive["first"], b"1" * 1000)

    def test_positional_reads(self):
        """Local archives are read via positional reads"""
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["a"] = b"a" * 4096

        archive = IndexedTarArchive(self.path, index_tail_read_size=None)
        with mock.patch("os.pread", side_effect=os.pread) as pread:
            self.assertEqual(archive["a"], b"a" * 4096)
        self.assertGreater(pread.call_count, 0)

    def test_dropped_stores_release_file_descriptors(self):
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["a"] = b"a"

        def open_fds() -> int:
            return len(os.listdir(f"/proc/{os.getpid()}/fd"))

        IndexedTarArchive(self.path)["a"]
        gc.collect()
        before = open_fds()
        for _ in range(20):
            IndexedTarArchive(self.path)["a"]
        gc.collect()
        self.assertEqual(open_fds(), before)

    def test_reads_of_closed_archives(self):
        """Records of closed archives can't be read (their file resources are released)"""
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["a"] = b"a" * 4096
        archive = IndexedTarArchive(self.path, index_tail_read_size=None)
        archive.close()
        with open(self.path, "rb"):  # (a file opened after closing the archive may reuse its file descriptor)
            with self.assertRaisesRegex(ValueError, "closed"):
                archive.read("a")
            with self.assertRaisesRegex(ValueError, "closed"):
                asyncio.run(archive.read_async("a"))
        archive.close()  # (closing twice is fine)

    def test_reload_resources(self):
        """Reloading resources neither truncates archives opened for writing nor affects reads"""
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["first"] = b"first payload"
            archive.reload_resources()
            self.assertEqual(archive["first"], b"first payload")
            archive["second"] = b"second payload"

        archive = IndexedTarArchive(self.path, index_tail_read_size=None)
        archive.reload_resources()
        self.assertEqual(archive["first"], b"first payload")
        self.assertEqual(archive["second"], b"second payload")

    def test_invalid_archives(self):
        invalid_mode: Any = "a"
        with self.assertRaises(ValueError):
            IndexedTarArchive(self.path, mode=invalid_mode)
        Path(self.path).write_bytes(b"\0" * 2048)
        with self.assertRaises(ValueError):
            IndexedTarArchive(self.path)

    def test_unsupported_index_types(self):
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["a"] = b"a"
        data = bytearray(Path(self.path).read_bytes())
        header = len(data) - tarfile.BLOCKSIZE  # (the index header is stored in the last tar block)
        magic, _, offset, size = struct.unpack_from(IndexFormat.HEADER_FORMAT, data, header)
        struct.pack_into(IndexFormat.HEADER_FORMAT, data, header, magic, 99, offset, size)
        Path(self.path).write_bytes(bytes(data))
        with self.assertRaisesRegex(TypeError, "unsupported index type 99"):
            IndexedTarArchive(self.path)

    def test_empty(self):
        with IndexedTarArchive(self.path, mode="w"):
            pass
        self.assertEqual(IndexedTarArchive(self.path).keys(), [])

    def test_node_metadata_records(self):
        """Node metadata records can be rewritten while writing, they are appended when closing (parents first)"""
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["g/a/zarr.json"] = b"a v1"
            archive["g/a/c/0"] = b"chunk"
            archive["zarr.json"] = b"root v1"
            archive["g/a/zarr.json"] = b"a v2"  # rewritten
            archive[".zattrs"] = b"attrs"
            self.assertEqual(archive["g/a/zarr.json"], b"a v2")  # readable while writing
            self.assertEqual(len(archive), 4)
            self.assertIn("zarr.json", archive)
            with self.assertRaises(ValueError):  # other records are write-once
                archive["g/a/c/0"] = b"again"
        with self.assertRaises(ValueError):  # closed
            archive["zarr.json"] = b"root v2"

        archive = IndexedTarArchive(self.path)
        self.assertEqual(archive.keys(), ["g/a/c/0", ".zattrs", "zarr.json", "g/a/zarr.json"])
        self.assertEqual(archive["g/a/zarr.json"], b"a v2")
        self.assertEqual(archive["zarr.json"], b"root v1")
        with tarfile.open(self.path) as tar:  # (written once each)
            self.assertEqual([m.name for m in tar.getmembers()], archive.keys())

    def test_node_metadata_keys(self):
        for key in (".zarray", ".zgroup", ".zattrs", "zarr.json", "a/b/.zarray", "a/zarr.json"):
            self.assertTrue(is_node_metadata_key(key), key)
        for key in ("zarr.json.cbor.zlib", ".zmetadata.cbor.xz", "a/0.0", "a/c/0/0", "a/x.zarray", "a/zarr.json/0"):
            self.assertFalse(is_node_metadata_key(key), key)


def _xz(document: object) -> bytes:
    """`document` encoded as CBOR + LZMA (xz container format), not validated (any CBOR value)"""
    return lzma.compress(cbor2.dumps(document), format=lzma.FORMAT_XZ)


def _archive(index: bytes, *, offset: Optional[int] = None, size: Optional[int] = None, padding: int = 1024) -> bytes:
    """An archive of `padding` zero bytes (in place of records) followed by the serialized `index` and its header (of
    the index's offset and size if not overridden)"""
    data = bytearray(b"\0" * padding + index)
    data += b"\0" * (-len(data) % tarfile.BLOCKSIZE)
    header = struct.pack(
        IndexFormat.HEADER_FORMAT,
        IndexFormat.HEADER_MAGIC,
        IndexFormat.INDEX_TYPE,
        padding if offset is None else offset,
        len(index) if size is None else size,
    )
    return bytes(data + header + b"\0" * (tarfile.BLOCKSIZE - len(header)))


_VALID_INDEX = _xz({"items": ["a"], "offset_datas": [512], "sizes": [1]})

#: Invalid archives (by case: the archive, and a regular expression of the message of the InvalidArchiveError of opening
#: it, lowercase)
_INVALID_ARCHIVES: Dict[str, Tuple[bytes, str]] = {
    "empty": (b"", "invalid index header"),
    "shorter_than_a_block": (b"itar" + b"\0" * 100, "invalid index header"),
    "no_magic": (b"\0" * 2048, "invalid index header"),
    "unaligned_index_offset": (_archive(_VALID_INDEX, offset=1000), "not at a tar block boundary"),
    "index_offset_past_end": (_archive(_VALID_INDEX, offset=1 << 30), "truncated archive"),
    "index_size_past_end": (_archive(_VALID_INDEX, size=1 << 20), "truncated archive"),
    # (remote archives of small tail reads derive the archive's size from the index location: the index then lies
    # before the index header, but its read extends into it)
    "index_overlapping_header": (
        _archive(_VALID_INDEX, size=tarfile.BLOCKSIZE + 1),
        "truncated archive|trailing data",
    ),
    "index_not_xz": (_archive(b"junk" * 16), "not an xz stream"),
    "index_truncated_xz": (_archive(_VALID_INDEX[:-8]), "truncated xz stream"),
    "index_trailing_data": (_archive(_VALID_INDEX + b"junk"), "trailing data"),
    "index_not_cbor": (_archive(lzma.compress(b"\x1c", format=lzma.FORMAT_XZ)), "not a cbor document"),
    "index_not_a_map": (_archive(_xz([1, 2, 3])), "not an encoded json document"),
    "index_missing_keys": (_archive(_xz({"items": []})), "expected lists"),
    "index_columns_not_lists": (_archive(_xz({"items": 1, "offset_datas": 2, "sizes": 3})), "expected lists"),
    "index_columns_of_different_lengths": (
        _archive(_xz({"items": ["a", "b"], "offset_datas": [0], "sizes": [1, 1]})),
        "2 keys, 1 offsets and 2 sizes",
    ),
}


class TestInvalidArchives(unittest.TestCase):
    """Opening archives that aren't valid indexed tar archives (e.g., truncated, corrupt or malicious ones) raises
    InvalidArchiveError, for local and remote archives, with tail reads holding the index or not"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    def _open(self, location: str, tail_read_size: Optional[int]) -> IndexedTarArchive:
        path: Union[str, UPath] = self.path
        if location == "remote":
            path = UPath(f"{RemoteFileSystem.protocol}://{self.path}")
        if location == "async":
            return asyncio.run(IndexedTarArchive.open_async(self.path, index_tail_read_size=tail_read_size))
        if location == "remote_async":
            path = UPath(f"{RemoteFileSystem.protocol}://{self.path}")
            return asyncio.run(IndexedTarArchive.open_async(path, index_tail_read_size=tail_read_size))
        return IndexedTarArchive(path, index_tail_read_size=tail_read_size)

    @parameterized.parameterized.expand(
        [
            (case, location, tail_read_size)
            for case in _INVALID_ARCHIVES
            for location in ("local", "remote", "async", "remote_async")
            for tail_read_size in (None, 1 << 20)
        ]
    )
    def test_invalid_archives(self, case: str, location: str, tail_read_size: Optional[int]):
        data, message = _INVALID_ARCHIVES[case]
        Path(self.path).write_bytes(data)
        with self.assertRaises(itar.InvalidArchiveError) as raised:
            self._open(location, tail_read_size)
        self.assertRegex(str(raised.exception).lower(), message)
        self.assertIsInstance(raised.exception, ValueError)

    @parameterized.parameterized.expand(
        [
            (case, location)
            for case in ("index_offset_past_end", "index_size_past_end")
            for location in ("local", "async")
        ]
    )
    def test_index_past_end_not_read(self, case: str, location: str):
        """Local archives of index locations past the index header are rejected by the index location (before reading
        the index)"""
        Path(self.path).write_bytes(_INVALID_ARCHIVES[case][0])
        for tail_read_size in (None, 1 << 20):
            with self.assertRaisesRegex(itar.InvalidArchiveError, "after the index header"):
                self._open(location, tail_read_size)

    @parameterized.parameterized.expand([(location,) for location in ("local", "remote", "async", "remote_async")])
    def test_valid_archives(self, location: str):
        """The archives of the test cases are valid with a valid index (the cases test their invalid parts only)"""
        Path(self.path).write_bytes(_archive(_VALID_INDEX))
        for tail_read_size in (None, 1 << 20):
            self.assertEqual(self._open(location, tail_read_size).keys(), ["a"])

    @parameterized.parameterized.expand([(location,) for location in ("local", "remote")])
    def test_index_size_check(self, location: str):
        """Indices decompressing to more than the maximum index size are rejected while decompressing (decompression
        bombs don't allocate more), unless disabled via the environment"""
        index = _xz({"items": ["a" * 4096], "offset_datas": [512], "sizes": [1]})
        Path(self.path).write_bytes(_archive(index))
        with mock.patch.object(IndexFormat, "MAX_DECOMPRESSED_SIZE", 4000), mock.patch.dict(os.environ):
            os.environ.pop(IndexFormat.NO_SIZE_CHECK_ENV, None)
            with _recording_decompressor() as calls:
                with self.assertRaisesRegex(
                    itar.InvalidArchiveError, f"maximum of 4000 bytes.*{IndexFormat.NO_SIZE_CHECK_ENV}=1"
                ):
                    self._open(location, None)
            self.assertEqual(calls, [(4001, 4001)])  # (bounded output: decompression stops past the maximum)
            for value in ("1", "true", " ON "):
                os.environ[IndexFormat.NO_SIZE_CHECK_ENV] = value
                self.assertEqual(self._open(location, None).keys(), ["a" * 4096])
            for value in ("0", "", "no"):
                os.environ[IndexFormat.NO_SIZE_CHECK_ENV] = value
                with self.assertRaises(itar.InvalidArchiveError):
                    self._open(location, None)

    def test_default_index_size_check(self):
        """The default maximum index size is 4 GiB (indices of archives within it load)"""
        self.assertEqual(IndexFormat.MAX_DECOMPRESSED_SIZE, 4 << 30)
        with mock.patch.dict(os.environ):
            os.environ.pop(IndexFormat.NO_SIZE_CHECK_ENV, None)
            self.assertEqual(IndexFormat.max_decompressed_size(), 4 << 30)

    def test_decompression_bomb(self):
        """A small index decompressing to a large size (a decompression bomb) is rejected without decompressing it"""
        bomb = lzma.compress(b"\0" * (64 << 20), format=lzma.FORMAT_XZ)  # (~10 KB)
        Path(self.path).write_bytes(_archive(bomb))
        with mock.patch.object(IndexFormat, "MAX_DECOMPRESSED_SIZE", 1 << 20), mock.patch.dict(os.environ):
            os.environ.pop(IndexFormat.NO_SIZE_CHECK_ENV, None)
            with _recording_decompressor() as calls:
                with self.assertRaisesRegex(itar.InvalidArchiveError, "exceeds the maximum"):
                    self._open("local", None)
        self.assertEqual(calls, [((1 << 20) + 1, (1 << 20) + 1)])  # (not the 64 MiB of the bomb)

    def test_index_size_warning(self):
        """Closing an archive whose index decompresses to more than the maximum index size warns"""
        with mock.patch.object(IndexFormat, "MAX_DECOMPRESSED_SIZE", 100):
            with self.assertLogs(itar._logger, "WARNING") as logs:
                with IndexedTarArchive(self.path, mode="w") as archive:
                    for i in range(10):
                        archive[f"record-{i}"] = b"payload"
            self.assertIn(IndexFormat.NO_SIZE_CHECK_ENV, "".join(logs.output))
            with mock.patch.object(itar._logger, "warning") as warning:
                with IndexedTarArchive(self.path, mode="w") as archive:
                    archive["a"] = b"payload"
            warning.assert_not_called()


class _RecordingDecompressor:
    """An LZMADecompressor recording the output limits and output sizes of its calls (in `calls` of the class)"""

    calls: List[Tuple[int, int]] = []

    #: The recorded (unpatched) decompressor
    decompressor_type = lzma.LZMADecompressor

    def __init__(self) -> None:
        self._decompressor = self.decompressor_type()

    def decompress(self, data: bytes, max_length: int = -1) -> bytes:
        output = self._decompressor.decompress(data, max_length)
        self.calls.append((max_length, len(output)))
        return output

    @property
    def eof(self) -> bool:
        return self._decompressor.eof

    @property
    def unused_data(self) -> bytes:
        return self._decompressor.unused_data


@contextlib.contextmanager
def _recording_decompressor() -> Generator[List[Tuple[int, int]], None, None]:
    """Records the calls of LZMADecompressor.decompress of the encoding module (output limit, output size)"""
    calls: List[Tuple[int, int]] = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(encoding.lzma, "LZMADecompressor", _RecordingDecompressor))
        stack.enter_context(mock.patch.object(_RecordingDecompressor, "calls", calls))
        yield calls


class TestStores(unittest.TestCase):
    """zarr hierarchies in indexed tar archives and directories"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.itar_path = os.path.join(self._tmp.name, "store.itar")
        self.directory_path = os.path.join(self._tmp.name, "store.zarr")

    def tearDown(self):
        self._tmp.cleanup()

    def _store(self, store_type: str, mode: str) -> Store:
        if store_type == "itar":
            return IndexedTarZarrStore(self.itar_path, mode="w" if mode == "w" else "r")
        return ZarrStoreAdapter.directory(self.directory_path)

    @parameterized.parameterized.expand(
        [
            (store_type, consolidated, zarr_format)
            for store_type in ("itar", "directory")
            for consolidated in (True, False)
            for zarr_format in ZARR_FORMATS
        ]
    )
    def test_reserialization(self, store_type: str, consolidated: bool, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        _write(self._store(store_type, "w"), zarr_format=zarr_format)

        with self._store(store_type, "r") as store:
            root = store.open_root_group(consolidated=consolidated)
            _check_reference(self, root)
            self.assertEqual(root.zarr_format, zarr_format)
            self.assertEqual(root.array("subgroup/foo").zarr_format, zarr_format)

            self.assertIs(root.store, store)
            self.assertIs(root.group("subgroup").store, store)
            store.reload_resources()
            _check_reference(self, root)

    @parameterized.parameterized.expand(
        [(size, zarr_format) for size in INDEX_TAIL_READ_SIZES for zarr_format in ZARR_FORMATS]
    )
    def test_consolidated_open_reads_no_node_metadata(
        self, index_tail_read_size: Optional[int], zarr_format: ZarrFormat
    ):
        _require(self, zarr_format)
        _write(self._store("itar", "w"), zarr_format=zarr_format)

        store = IndexedTarZarrStore(self.itar_path, index_tail_read_size=index_tail_read_size)
        with mock.patch.object(IndexedTarArchive, "read", autospec=True, side_effect=IndexedTarArchive.read) as getitem:
            _check_reference(self, store.open_root_group(consolidated=True))
        read_keys = [call.args[1] for call in getitem.call_args_list]
        self.assertIn(V2_CONSOLIDATED_METADATA_KEY if zarr_format == 2 else V3_CONSOLIDATED_METADATA_KEY, read_keys)
        self.assertEqual([key for key in read_keys if is_node_metadata_key(key)], [])

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_missing_consolidated_metadata(self, store_type: str, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        _write(self._store(store_type, "w"), consolidate=False, zarr_format=zarr_format)
        with self.assertRaises(KeyError):
            self._store(store_type, "r").open_root_group(consolidated=True)
        _check_reference(self, self._store(store_type, "r").open_root_group(consolidated=False))

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_unconsolidated_open_reads_node_metadata(self, zarr_format: ZarrFormat):
        """Hierarchies opened without consolidated metadata are resolved from their node metadata records (e.g., nodes
        added after consolidating, as component writers extending existing directory stores)"""
        _require(self, zarr_format)
        with self._store("directory", "w") as store:
            root = store.create_root_group(_ROOT_ATTRIBUTES, zarr_format=zarr_format)
            root.create_array("before", np.zeros(2))
            store.consolidate()
        root.create_array("after", np.ones(2))

        self.assertEqual(
            sorted(self._store("directory", "r").open_root_group(consolidated=False).keys()), ["after", "before"]
        )
        self.assertEqual(sorted(self._store("directory", "r").open_root_group(consolidated=True).keys()), ["before"])

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_auto_open_of_consolidated_stores_reads_no_node_metadata(self, store_type: str, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        if store_type == "itar":
            _write(self._store("itar", "w"), zarr_format=zarr_format)
            store = self._store("itar", "r")
            with mock.patch.object(
                IndexedTarArchive, "read", autospec=True, side_effect=IndexedTarArchive.read
            ) as getitem:
                _check_reference(self, store.open_root_group(consolidated="auto"))
            read_keys = [call.args[1] for call in getitem.call_args_list]
            # (resolving "auto" is an index lookup, the consolidated metadata record is read once)
            consolidated_key = V2_CONSOLIDATED_METADATA_KEY if zarr_format == 2 else V3_CONSOLIDATED_METADATA_KEY
            self.assertEqual(read_keys.count(consolidated_key), 1)
            self.assertEqual([key for key in read_keys if is_node_metadata_key(key)], [])
        else:
            # (nodes added after consolidating are members of the node metadata records only)
            with self._store("directory", "w") as store:
                root = store.create_root_group(_ROOT_ATTRIBUTES, zarr_format=zarr_format)
                root.create_array("before", np.zeros(2))
                store.consolidate()
            root.create_array("after", np.ones(2))
            self.assertEqual(
                sorted(self._store("directory", "r").open_root_group(consolidated="auto").keys()), ["before"]
            )

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_auto_open_of_unconsolidated_stores_reads_node_metadata(self, store_type: str, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        _write(self._store(store_type, "w"), consolidate=False, zarr_format=zarr_format)
        _check_reference(self, self._store(store_type, "r").open_root_group(consolidated="auto"))

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, consolidate)
            for store_type in ("itar", "directory")
            for zarr_format in ZARR_FORMATS
            for consolidate in (True, False)
        ]
    )
    def test_auto_opens_are_read_only(self, store_type: str, zarr_format: ZarrFormat, consolidate: bool):
        _require(self, zarr_format)
        _write(self._store(store_type, "w"), consolidate=consolidate, zarr_format=zarr_format)
        root = self._store(store_type, "r").open_root_group(consolidated="auto")
        writes = {
            "write": lambda: root.array("foo").write(slice(0, 2), np.ones((2, 3, 3))),
            "create_empty_array": lambda: root.create_empty_array("x", shape=(2,), dtype=np.float32, chunks=(2,)),
            "create_encoded_array": lambda: root.create_encoded_array(
                "x", nodes.EncodedArray.encode(np.ones(2), zarr_format=zarr_format)
            ),
        }
        for name, write in writes.items():
            with self.subTest(name):
                with self.assertRaises(ValueError) as raised:
                    write()
                self.assertEqual(type(raised.exception), ValueError)
                self.assertIn("is opened for reading", str(raised.exception))
        self.assertNotIn("x", self._store(store_type, "r").open_root_group(consolidated=False))

    @parameterized.parameterized.expand([("yes",), (None,), (1,), (0,)])
    def test_invalid_consolidated_values_raise(self, consolidated: object):
        _write(self._store("directory", "w"))
        with self.assertRaisesRegex(ValueError, "True, False or 'auto'"):
            self._store("directory", "r").open_root_group(consolidated=cast(Any, consolidated))

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_stores_are_identical(self, zarr_format: ZarrFormat):
        """Indexed tar archives and directories store the same records"""
        _require(self, zarr_format)
        _write(self._store("itar", "w"), zarr_format=zarr_format)
        _write(self._store("directory", "w"), zarr_format=zarr_format)

        archive = IndexedTarArchive(self.itar_path)
        files = {
            str(path.relative_to(self.directory_path)): path.read_bytes()
            for path in Path(self.directory_path).rglob("*")
            if path.is_file()
        }
        self.assertEqual(sorted(archive.keys()), sorted(files))
        for key in archive.keys():
            if key == V2_CONSOLIDATED_METADATA_KEY:  # (ordered by the record order of the stores)
                self.assertEqual(decode_cbor_xz(archive[key]), decode_cbor_xz(files[key]))
            elif key == V3_CONSOLIDATED_METADATA_KEY:
                self.assertEqual(decode_cbor_zlib(archive[key]), decode_cbor_zlib(files[key]))
            else:
                self.assertEqual(archive[key], files[key], key)

    def test_directory_stores_are_not_truncated(self):
        Path(self.directory_path).mkdir()
        (Path(self.directory_path) / "other").write_bytes(b"other")
        _write(self._store("directory", "w"))
        self.assertEqual((Path(self.directory_path) / "other").read_bytes(), b"other")

    #: sha256 of the records of the hierarchy of :meth:`_write_golden` written by ncore 19.8 (zarr-python 2)
    GOLDEN_RECORDS = {
        ".zattrs": "0e326aaa71db8ecc9051e106a4a70695515ad95a95ff348445699fd79f907623",
        ".zgroup": "2383746e67b4bcc2762b3f100f06c3fa2d5f149ab5a8e5da5d33521464a01959",
        ".zmetadata.cbor.xz": "245a85421d308c67ea2e452746f0628fe0b3bb3a337af3fec3b46e75b044a4cc",
        "foo/.zarray": "28db182434d2702c2ccc384e0c1d386359f308bd275821655377b09a40c610fa",
        "foo/0.0.0": "e9361a616760d41ac367d54b2349f18184e8a226563ca34047e691cf393a9610",
        "foo/1.0.0": "8611647425ac52bdfd586f7342bdb768d363ae139aadafa7130c7a4368015614",
        "subgroup/.zattrs": "b638e55387a56bef81862ccd44889e0068a67b04cf00a4c4e90783cf2940e160",
        "subgroup/.zgroup": "2383746e67b4bcc2762b3f100f06c3fa2d5f149ab5a8e5da5d33521464a01959",
        "subgroup/bar/.zarray": "6c83cd89670edfe4f9f12cf48f7de5f55ed9cefbfa38b168f1ab14dfb082c449",
        "subgroup/bar/0": "3c7acfa845b57df9e3a46779d4f17c7eb9d697d63dd8b2c30c176c6fec90051b",
        "subgroup/blob/.zarray": "dcb9ebabd3bb2d803fd59453b16ba414f6d55d4451ba597170b4a90fae4e749b",
        "subgroup/blob/0": "5399a4c8461dd3fd590854ff73ec4e88db9462165e9160375113dfec0c741e0c",
    }

    def _write_golden(self) -> IndexedTarArchive:
        with IndexedTarZarrStore(self.itar_path, mode="w") as store:
            root = store.create_root_group({"some": "thing", "nested": {"a": [1, 2.5, None]}})
            root.create_array(
                "foo",
                np.arange(27, dtype=np.float64).reshape(3, 3, 3),
                chunks=(2, 3, 3),
                compression=nodes.BloscCompression(shuffle="shuffle"),
            )
            sub = root.create_group("subgroup", attributes={"other": [1, 2, 3]})
            sub.create_array("bar", np.arange(10, dtype=np.uint16), compression=None)
            sub.create_bytes_array("blob", b"\x89PNG\x00data")
            store.consolidate()
        return IndexedTarArchive(self.itar_path)

    @unittest.skipIf(ZARR_PYTHON_3, "zarr-python 2 metadata serialization")
    def test_archives_of_ncore_19_8(self):
        """Records are byte-identical to records written by ncore 19.8, archives are deterministic (node metadata
        records are appended when closing archives)"""
        store = self._write_golden()
        self.assertEqual({key: hashlib.sha256(store[key]).hexdigest() for key in store}, self.GOLDEN_RECORDS)
        # data records in creation order, followed by node metadata records (parents first)
        self.assertEqual(
            store.keys(),
            [
                "foo/0.0.0",
                "foo/1.0.0",
                "subgroup/bar/0",
                "subgroup/blob/0",
                ".zmetadata.cbor.xz",
                ".zattrs",
                ".zgroup",
                "foo/.zarray",
                "subgroup/.zattrs",
                "subgroup/.zgroup",
                "subgroup/bar/.zarray",
                "subgroup/blob/.zarray",
            ],
        )
        digest = hashlib.sha256(Path(self.itar_path).read_bytes()).hexdigest()
        self.assertIn(
            digest,
            {
                # (python's tarfile module encodes the device numbers of tar headers differently before python 3.9)
                "f2f98df32a018a2f178f3561e21bb14eb3bba9da51e00956bb09ed53177000ea",  # python 3.8
                "10c02f6fdbaad3c048af23c47eb50fcb539d660d1487df6c42c6e14c14b98a13",  # python >= 3.9
            },
        )

    def test_archives_equivalent_to_ncore_19_8(self):
        """Chunk records are byte-identical to chunk records written by ncore 19.8, node metadata documents are
        equivalent (zarr-python 3 serializes them differently, and stores empty attributes of arrays)"""
        store = self._write_golden()
        # (zarr-python 3 writes the chunks of an array concurrently, in any order)
        chunks = sorted(key for key in store if not is_node_metadata_key(key) and key != ".zmetadata.cbor.xz")
        self.assertEqual(chunks, ["foo/0.0.0", "foo/1.0.0", "subgroup/bar/0", "subgroup/blob/0"])
        self.assertEqual(
            {key: hashlib.sha256(store[key]).hexdigest() for key in chunks},
            {key: self.GOLDEN_RECORDS[key] for key in chunks},
        )

        metadata = cast(Dict[str, JsonDocument], decode_cbor_xz(store[".zmetadata.cbor.xz"])["metadata"])
        self.assertEqual(metadata, {key: json.loads(store[key]) for key in store if is_node_metadata_key(key)})
        self.assertEqual(metadata[".zattrs"], {"some": "thing", "nested": {"a": [1, 2.5, None]}})
        self.assertEqual(metadata["subgroup/.zattrs"], {"other": [1, 2, 3]})
        self.assertEqual(metadata.get("foo/.zattrs", {}), {})
        self.assertEqual(
            {key: value for key, value in metadata["foo/.zarray"].items() if key != "dimension_separator"},
            {
                "shape": [3, 3, 3],
                "chunks": [2, 3, 3],
                "dtype": "<f8",
                "fill_value": 0.0,
                "order": "C",
                "filters": None,
                "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
                "zarr_format": 2,
            },
        )
        self.assertEqual(metadata["subgroup/blob/.zarray"]["dtype"], "|S9")
        self.assertEqual(metadata["subgroup/blob/.zarray"]["shape"], [])

    @parameterized.parameterized.expand([("itar",), ("directory",)])
    def test_chunks_of_fill_values_are_stored(self, store_type: str):
        """Chunks equal to the fill value are stored (zarr-python 3 omits them by default, zarr-python 2 doesn't)"""
        with self._store(store_type, "w") as store:
            root = store.create_root_group({})
            root.create_array("zeros", np.zeros((4, 3), dtype=np.float32), chunks=(2, 3))
            root.create_bytes_array("blob", b"\x00\x00")
            store.consolidate()

        if store_type == "itar":
            keys = set(IndexedTarArchive(self.itar_path).keys())
        else:
            keys = {
                str(p.relative_to(self.directory_path)) for p in Path(self.directory_path).rglob("*") if p.is_file()
            }
        self.assertLessEqual({"zeros/0.0", "zeros/1.0", "blob/0"}, keys)

    @parameterized.parameterized.expand([("itar",), ("directory",)])
    def test_zarr_format_v3_layout(self, store_type: str):
        """Consolidated zarr format v3 hierarchies: all node metadata records as written by zarr-python (incl. the root
        zarr.json), and the consolidated metadata record (CBOR + zlib encoded root zarr.json with the consolidated
        metadata of all members)"""
        _require(self, 3)
        _write(self._store(store_type, "w"), zarr_format=3)
        if store_type == "itar":
            records = {key: IndexedTarArchive(self.itar_path)[key] for key in IndexedTarArchive(self.itar_path)}
        else:
            root_path = Path(self.directory_path)
            records = {str(p.relative_to(root_path)): p.read_bytes() for p in root_path.rglob("*") if p.is_file()}

        self.assertIn(V3_CONSOLIDATED_METADATA_KEY, records)
        self.assertNotIn(V2_CONSOLIDATED_METADATA_KEY, records)
        self.assertFalse(any(key.endswith((".zarray", ".zgroup", ".zattrs")) for key in records))
        node_documents = {
            key[: -len("/zarr.json")]: json.loads(value) for key, value in records.items() if key.endswith("/zarr.json")
        }
        self.assertEqual(sorted(node_documents), ["foo", "subgroup", "subgroup/blob", "subgroup/empty", "subgroup/foo"])

        root = decode_cbor_zlib(records[V3_CONSOLIDATED_METADATA_KEY])
        self.assertEqual((root["zarr_format"], root["node_type"], root["attributes"]), (3, "group", _ROOT_ATTRIBUTES))
        self.assertEqual(
            json.loads(records["zarr.json"]), {k: v for k, v in root.items() if k != "consolidated_metadata"}
        )
        consolidated = cast(JsonDocument, root["consolidated_metadata"])
        self.assertEqual((consolidated["kind"], consolidated["must_understand"]), ("inline", False))
        self.assertEqual(consolidated["metadata"], node_documents)

        # binary blobs are uint8 arrays, compression is the blosc codec of zarr format v3
        self.assertEqual(
            (node_documents["subgroup/blob"]["data_type"], node_documents["subgroup/blob"]["shape"]), ("uint8", [21])
        )
        self.assertEqual([codec["name"] for codec in node_documents["subgroup/foo"]["codecs"]], ["bytes", "blosc"])
        self.assertEqual(
            {k: v for k, v in node_documents["subgroup/foo"]["codecs"][1]["configuration"].items() if k != "typesize"},
            {"cname": "lz4", "clevel": 5, "shuffle": "bitshuffle", "blocksize": 0},
        )

    def test_zarr_format_v3_requires_zarr_python_3(self):
        if ZARR_PYTHON_3:
            self.skipTest("zarr-python 2 only")
        with self.assertRaisesRegex(ValueError, "zarr format v3 is not supported"):
            self._store("itar", "w").create_root_group({}, zarr_format=3)

    def test_unsupported_zarr_formats(self):
        with self.assertRaisesRegex(ValueError, "zarr format v4 is not supported"):
            self._store("directory", "w").create_root_group({}, zarr_format=cast(ZarrFormat, 4))

    def test_empty(self):
        """Stores without a root group can be consolidated, but not opened"""
        with IndexedTarZarrStore(self.itar_path, mode="w") as store:
            store.consolidate()
        with self.assertRaises(Exception):  # (zarr-python's error of missing groups)
            IndexedTarZarrStore(self.itar_path).open_root_group(consolidated=True)

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, consolidated)
            for store_type in ("itar", "directory")
            for zarr_format in ZARR_FORMATS
            for consolidated in (True, False)
        ]
    )
    def test_read_only(self, store_type: str, zarr_format: ZarrFormat, consolidated: bool):
        """All writing methods of groups and arrays of stores opened for reading raise the same ValueError with both
        zarr-python versions, before writing"""
        _require(self, zarr_format)
        _write(self._store(store_type, "w"), zarr_format=zarr_format)
        store = self._store(store_type, "r")
        root = store.open_root_group(consolidated=consolidated)
        writes = {
            "Group.create_group": lambda: root.create_group("x"),
            "Group.require_group": lambda: root.require_group("x"),
            "Group.require_group (existing)": lambda: root.require_group("subgroup"),
            "Group.require_group (attributes)": lambda: root.require_group("x", attributes={"a": 1}),
            "Group.create_array": lambda: root.create_array("x", np.ones(2)),
            "Group.create_empty_array": lambda: root.create_empty_array("x", shape=(2,), dtype=np.float32, chunks=(2,)),
            "Group.create_encoded_array": lambda: root.create_encoded_array(
                "x", nodes.EncodedArray.encode(np.ones(2), zarr_format=zarr_format)
            ),
            "Group.create_bytes_array": lambda: root.create_bytes_array("x", b"blob"),
            "Group.update_attrs": lambda: root.update_attrs({"some": "other"}),
            "Array.update_attrs": lambda: root.array("foo").update_attrs({"unit": "km"}),
            "Array.write": lambda: root.array("foo").write(slice(0, 2), np.ones((2, 3, 3))),
        }
        if store_type == "itar":  # (directory stores have no read-only mode, their hierarchies are opened for reading)
            writes["Store.create_root_group"] = lambda: store.create_root_group(zarr_format=zarr_format)
            writes["Store.consolidate"] = lambda: store.consolidate()
        for name, write in writes.items():
            with self.subTest(name):
                with self.assertRaises(ValueError) as raised:
                    write()
                self.assertIs(type(raised.exception), ValueError)
                self.assertIn("is opened for reading", str(raised.exception))
        reopened = self._store(store_type, "r").open_root_group(consolidated=False)
        self.assertNotIn("x", reopened)
        _check_reference(self, reopened)

    def test_store_writes_of_read_only_zarr_stores(self):
        """Store-level writes of adapters of read-only zarr-python stores raise ValueError before writing"""
        if ZARR_PYTHON_3:
            # (untyped: checked against the zarr-python 2 MemoryStore signature as well)
            zarr_store = cast(Any, zarr.storage.MemoryStore)(read_only=True)
        else:

            class ReadOnlyMemoryStore(zarr.storage.MemoryStore):
                _writeable = False

            zarr_store = ReadOnlyMemoryStore()
        store = ZarrStoreAdapter(zarr_store)
        for name, write in (("create_root_group", store.create_root_group), ("consolidate", store.consolidate)):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, "is opened for reading"):
                    write()
        self.assertFalse(Backend.is_read_only(nodes._backend, zarr.storage.MemoryStore()))

    @parameterized.parameterized.expand(
        [(zarr_format, consolidated) for zarr_format in ZARR_FORMATS for consolidated in (True, False)]
    )
    def test_require_group_of_an_array(self, zarr_format: ZarrFormat, consolidated: bool):
        """require_group of an existing array raises ValueError naming its path with both zarr-python versions"""
        _require(self, zarr_format)
        with self._store("itar", "w") as store:
            root = store.create_root_group(zarr_format=zarr_format)
            root.create_group("g").create_array("a", np.ones(2))
            for attributes in (None, {"a": 1}):
                with self.subTest(attributes=attributes):
                    with self.assertRaises(ValueError) as raised:
                        root.group("g").require_group("a", attributes=attributes)
                    self.assertIs(type(raised.exception), ValueError)
                    self.assertIn("'g/a' is an array", str(raised.exception))
            store.consolidate()
        self.assertEqual(self._store("itar", "r").open_root_group(consolidated=consolidated).group("g").keys(), ["a"])

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_writes_of_stores_opened_for_writing(self, store_type: str, zarr_format: ZarrFormat):
        """All writing methods of groups and arrays of stores opened for writing write"""
        _require(self, zarr_format)
        with self._store(store_type, "w") as store:
            root = store.create_root_group(zarr_format=zarr_format)
            root.update_attrs({"root": True})
            root.create_group("g", attributes={"a": 1})
            root.require_group("g").require_group("h", attributes={"b": 2})
            root.require_group("g", attributes={"ignored": True})  # (existing: attributes unchanged)
            root.create_array("a", np.arange(3)).update_attrs({"unit": "m"})
            root.create_empty_array("e", shape=(4,), dtype=np.int32, chunks=(2,)).write(slice(0, 2), np.array([1, 2]))
            root.create_encoded_array("c", nodes.EncodedArray.encode(np.ones(2), zarr_format=zarr_format))
            root.create_bytes_array("b", b"blob")
            store.consolidate()
        root = self._store(store_type, "r").open_root_group()
        self.assertEqual(root.attrs, {"root": True})
        self.assertEqual(root.group("g").attrs, {"a": 1})
        self.assertEqual(root.group("g/h").attrs, {"b": 2})
        self.assertEqual(root.array("a").attrs, {"unit": "m"})
        np.testing.assert_array_equal(root.array("e").read(), [1, 2, 0, 0])
        np.testing.assert_array_equal(root.array("c").read(), [1, 1])
        self.assertEqual(root.array("b").read_bytes(), b"blob")

    def test_root_groups_without_attributes(self):
        with self._store("itar", "w") as store:
            self.assertEqual(store.create_root_group().attrs, {})
            store.consolidate()
        self.assertEqual(self._store("itar", "r").open_root_group().attrs, {})

    def test_open_root_group_consolidated_is_keyword_only(self):
        _write(self._store("itar", "w"))
        with self.assertRaisesRegex(TypeError, "positional argument"):
            cast(Any, self._store("itar", "r")).open_root_group(True)

    def test_stores_are_not_constructible(self):
        """Store is a base class only, zarr-python stores are wrapped by ZarrStoreAdapter"""
        with self.assertRaisesRegex(TypeError, "ZarrStoreAdapter"):
            Store(zarr.storage.MemoryStore())

        class Custom(Store):
            pass

        _write(Custom(zarr.storage.MemoryStore()))

    @parameterized.parameterized.expand(
        [
            # (retention, opened from consolidated metadata (None: not opened), tail read kept)
            ("release_if_consolidated", True, False),
            ("release_if_consolidated", False, True),
            ("release_if_consolidated", None, True),
            ("release_if_consolidated", "auto", False),
            ("release_after_opening", False, False),
            ("keep", True, True),
        ]
    )
    def test_release_index_tail(self, retention: IndexTailRetention, consolidated: Any, kept: bool):
        """Stores release the index tail read of their archive as recorded by opening their hierarchy"""
        _write(self._store("itar", "w"))
        store = IndexedTarZarrStore(self.itar_path)
        if consolidated is not None:
            store.open_root_group(consolidated=consolidated)
        store.release_index_tail(retention)
        self.assertEqual(len(_index(store.archive).tail.data) > 0, kept)
        _check_reference(self, store.open_root_group(consolidated=consolidated or False))

    def test_release_index_tail_records_the_last_opening(self):
        _write(self._store("itar", "w"))
        store = IndexedTarZarrStore(self.itar_path)
        store.open_root_group(consolidated=True)
        store.open_root_group(consolidated=False)
        store.release_index_tail("release_if_consolidated")
        self.assertTrue(_index(store.archive).tail.data)
        store.open_root_group(consolidated=True)
        store.release_index_tail("release_if_consolidated")
        self.assertFalse(_index(store.archive).tail.data)

    def test_release_index_tail_of_other_stores(self):
        """A no-op for stores of other zarr-python stores, and of archives opened for writing"""
        _write(self._store("directory", "w"))
        store = self._store("directory", "r")
        store.release_index_tail("release_after_opening")
        _check_reference(self, store.open_root_group())
        with self._store("itar", "w") as writing:
            writing.release_index_tail("release_after_opening")

    def test_open_async(self):
        """Stores opened asynchronously open their hierarchy from the prefetched consolidated metadata record"""
        _write(self._store("itar", "w"))
        store = asyncio.run(IndexedTarZarrStore.open_async(self.itar_path, index_tail_read_size=None))
        self.assertEqual((store.archive.mode, store.archive.itar_upath.path), ("r", os.path.abspath(self.itar_path)))
        self.assertEqual(sorted(_index(store.archive)._prefetched), [V2_CONSOLIDATED_METADATA_KEY])
        with mock.patch("os.pread", side_effect=AssertionError("read")):
            root = store.open_root_group()
        _check_reference(self, root)
        self.assertIs(root.store, store)
        store.close()

    def test_default_index_tail_read_size(self):
        _write(self._store("itar", "w"))
        for opened in (
            IndexedTarZarrStore(self.itar_path),
            asyncio.run(IndexedTarZarrStore.open_async(self.itar_path)),
        ):
            # (the whole archive lies within the default tail read)
            self.assertEqual(_index(opened.archive).tail.start, 0)
        self.assertEqual(itar.DEFAULT_INDEX_TAIL_READ_SIZE, 1 << 20)

    def test_context_managers_return_the_store(self):
        with IndexedTarZarrStore(self.itar_path, mode="w") as store:
            store.create_root_group(_ROOT_ATTRIBUTES)
            store.consolidate()
            self.assertEqual(store.archive.mode, "w")  # (typed as IndexedTarZarrStore)
        with IndexedTarArchive(self.itar_path) as archive:
            self.assertIn(V2_CONSOLIDATED_METADATA_KEY, archive.keys())

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_consolidated_metadata_keys(self, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        with IndexedTarZarrStore(self.itar_path, mode="w") as store:
            _write(store, zarr_format=zarr_format)
            keys = store.archive.keys()
        consolidated_key = V2_CONSOLIDATED_METADATA_KEY if zarr_format == 2 else V3_CONSOLIDATED_METADATA_KEY
        self.assertEqual([key for key in keys if Store.is_consolidated_metadata_key(key)], [consolidated_key])

    def test_consolidated_metadata_key_names(self):
        for key in (V2_CONSOLIDATED_METADATA_KEY, V3_CONSOLIDATED_METADATA_KEY, ".zmetadata"):
            self.assertTrue(Store.is_consolidated_metadata_key(key), key)
        for key in (".zgroup", ".zattrs", "zarr.json", "a/.zmetadata", "a/.zmetadata.cbor.xz", "a/zarr.json.cbor.zlib"):
            self.assertFalse(Store.is_consolidated_metadata_key(key), key)

    def test_remote_directory_stores_are_rejected(self):
        with self.assertRaises(ValueError):
            ZarrStoreAdapter.directory("memory://bucket/store.zarr")

    def test_other_zarr_stores(self):
        """Hierarchies in other zarr-python stores (e.g., in-memory stores)"""
        store = ZarrStoreAdapter(zarr.storage.MemoryStore())
        _write(store)
        _check_reference(self, store.open_root_group())


class TestHierarchies(unittest.TestCase):
    """Hierarchies created in arbitrary order (e.g., by multiple component writers)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    @parameterized.parameterized.expand(
        [(consolidated, zarr_format) for consolidated in (True, False) for zarr_format in ZARR_FORMATS]
    )
    def test_interleaved_hierarchy(self, consolidated: bool, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        with IndexedTarZarrStore(self.path, mode="w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            a, b = root.create_group("a"), root.create_group("b")
            for i in range(3):  # members of a and b created alternately
                a.create_array(f"x{i}", np.full(2, i))
                b.create_group(f"g{i}").create_array("y", np.full(2, 10 + i))
            root.create_array("z", np.zeros(1))
            store.consolidate()

        root = IndexedTarZarrStore(self.path).open_root_group(consolidated=consolidated)
        self.assertEqual(root.keys(), ["a", "b", "z"])
        self.assertEqual(root.group("a").keys(), ["x0", "x1", "x2"])
        self.assertEqual(root.group("b").keys(), ["g0", "g1", "g2"])
        for i in range(3):
            np.testing.assert_array_equal(root.array(f"a/x{i}").read(), [i, i])
            np.testing.assert_array_equal(root.group("b").group(f"g{i}").array("y").read(), [10 + i] * 2)


@unittest.skipUnless(ZARR_PYTHON_3, "zarr-python 3 backend")
class TestZarr3Backend(unittest.TestCase):
    """Execution of zarr-python 3 coroutines, and the zarr-python 3 store of indexed tar archives"""

    def test_coroutines_run_on_the_calling_thread(self):
        async def thread() -> int:
            return threading.get_ident()

        def run_in_thread() -> int:
            return backend_zarr3.run(thread())

        self.assertEqual(backend_zarr3.run(thread()), threading.get_ident())
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for future in [pool.submit(run_in_thread) for _ in range(4)]:
                self.assertNotEqual(future.result(), threading.get_ident())

        # offloaded work (e.g., of codecs) runs inline
        async def offloaded() -> int:
            return await asyncio.get_running_loop().run_in_executor(None, threading.get_ident)

        self.assertEqual(backend_zarr3.run(offloaded()), threading.get_ident())

    def test_coroutines_within_event_loops(self):
        async def value() -> int:
            return 42

        async def main() -> int:
            return backend_zarr3.run(value())  # (runs on zarr-python's I/O loop)

        self.assertEqual(asyncio.run(main()), 42)

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_forked_processes(self):
        """Forked processes don't reuse the event loop of the forking thread (its selector is shared with the parent)"""

        async def loop_and_pid() -> Tuple[int, int]:
            return id(asyncio.get_running_loop()), os.getpid()

        parent_loop, _ = backend_zarr3.run(loop_and_pid())  # (creates the loop of this thread)
        read_fd, write_fd = os.pipe()
        if (pid := os.fork()) == 0:  # child (continues on this thread)
            try:
                child_loop, child_pid = backend_zarr3.run(loop_and_pid())
                os.write(write_fd, b"ok" if child_loop != parent_loop and child_pid == os.getpid() else b"reused")
            finally:
                os._exit(0)
        os.close(write_fd)
        result = os.read(read_fd, 16)
        os.close(read_fd)
        os.waitpid(pid, 0)
        self.assertEqual(result, b"ok")
        self.assertEqual(backend_zarr3.run(loop_and_pid())[0], parent_loop)  # (the parent keeps its loop)

        # the parent's loop is still woken by other threads (children don't close the selector shared with the parent)
        async def woken_by_thread() -> int:
            loop, future = asyncio.get_running_loop(), asyncio.get_running_loop().create_future()
            timer = threading.Timer(0.05, lambda: loop.call_soon_threadsafe(future.set_result, 42))
            timer.start()
            return await asyncio.wait_for(future, timeout=5)

        self.assertEqual(backend_zarr3.run(woken_by_thread()), 42)

    def test_thread_pools_are_sized_from_the_usable_cpus(self):
        """The backend's thread pools are sized from the CPUs the process may run on (e.g., its share of a node in a
        batch job), not from all CPUs of the machine (os.cpu_count)"""
        saved = backend_zarr3._Loop._executor, backend_zarr3._ParallelReads._state
        try:
            for usable, expected_reads, expected_chunks in ((2, 6, 2), (16, 20, 8), (64, 32, 8)):
                backend_zarr3._Loop._executor, backend_zarr3._ParallelReads._state = None, None
                with self.subTest(usable=usable), contextlib.ExitStack() as patches:
                    cpus = set(range(usable))
                    patches.enter_context(mock.patch.object(os, "sched_getaffinity", return_value=cpus, create=True))
                    patches.enter_context(mock.patch.object(os, "cpu_count", return_value=96))
                    self.assertEqual(backend_zarr3._Loop.executor()._max_workers, expected_reads)
                    self.assertEqual(backend_zarr3._ParallelReads.get().pool()._max_workers, expected_chunks)
        finally:
            backend_zarr3._Loop._executor, backend_zarr3._ParallelReads._state = saved

    def test_concurrent_first_reads_of_directory_stores(self):
        """Threads reading a freshly opened directory store concurrently all read it: the read-only view of the
        writable LocalStore is opened when it is created, not by the first reads (LocalStore of zarr-python 3.1
        opens on each first read, and all but the first concurrent open raise "store is already open"). The opens of
        the view wait for each other (a barrier), so that concurrent first reads of the view would always overlap."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store")
            _write(ZarrStoreAdapter.directory(path), zarr_format=3)
            threads = 4
            arrived = threading.Barrier(threads, timeout=0.5)
            open_view = LocalStore._open

            async def overlapping_open(store: Any, *args: Any, **kwargs: Any) -> None:
                if store.read_only:
                    with contextlib.suppress(threading.BrokenBarrierError):  # (a single open: not concurrent)
                        arrived.wait()
                await open_view(store, *args, **kwargs)

            with mock.patch.object(LocalStore, "_open", overlapping_open):
                root = ZarrStoreAdapter.directory(path).open_root_group()
                with concurrent.futures.ThreadPoolExecutor(threads) as pool:
                    reads = [pool.submit(root.array("subgroup/blob").read_bytes) for _ in range(threads)]
                    self.assertEqual({read.result() for read in reads}, {b"\x89PNG\x00some binary data"})

    def test_byte_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.itar")
            with IndexedTarArchive(path, mode="w") as archive:
                archive["r"] = b"0123456789"
            tar_store = backend_zarr3._IndexedTarStore(IndexedTarArchive(path))

            def get(byte_range: Any) -> Optional[bytes]:
                value = backend_zarr3.run(tar_store.get("r", default_buffer_prototype(), byte_range))
                return None if value is None else value.to_bytes()

            self.assertEqual(get(None), b"0123456789")
            self.assertEqual(get(RangeByteRequest(2, 5)), b"234")
            self.assertEqual(get(RangeByteRequest(8, 20)), b"89")
            self.assertEqual(get(OffsetByteRequest(7)), b"789")
            self.assertEqual(get(SuffixByteRequest(3)), b"789")
            self.assertEqual(get(SuffixByteRequest(30)), b"0123456789")
            self.assertIsNone(backend_zarr3.run(tar_store.get("missing", default_buffer_prototype())))

    def test_archive_store_adapter(self):
        """The zarr-python 3 store of archives (as used by zarr-python)"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.itar")
            prototype = default_buffer_prototype()
            writing = backend_zarr3._IndexedTarStore(IndexedTarArchive(path, mode="w"))
            run(writing.set("a/0", prototype.buffer.from_bytes(b"0123")))
            run(writing.set_if_not_exists("a/0", prototype.buffer.from_bytes(b"other")))  # (exists: unchanged)
            run(writing.set_if_not_exists("a/b/1", prototype.buffer.from_bytes(b"45")))
            with self.assertRaises(NotImplementedError):
                writing.with_read_only(True)  # (the mode of archives can't be changed)
            self.assertIs(writing.with_read_only(False), writing)
            writing.close()
            self.assertEqual(IndexedTarArchive(path)["a/0"], b"0123")  # (not overwritten by set_if_not_exists)

            store = backend_zarr3._IndexedTarStore(IndexedTarArchive(path))
            self.assertTrue(store.read_only)
            self.assertEqual(store, backend_zarr3._IndexedTarStore(IndexedTarArchive(path)))
            self.assertEqual(len({store, backend_zarr3._IndexedTarStore(IndexedTarArchive(path))}), 1)

            async def collect(iterator: Any) -> List[str]:
                return sorted([key async for key in iterator])

            self.assertEqual(run(collect(store.list())), ["a/0", "a/b/1"])
            self.assertEqual(run(collect(store.list_prefix("a/b"))), ["a/b/1"])
            self.assertEqual(run(collect(store.list_dir("a"))), ["0", "b"])
            self.assertEqual(run(collect(store.list_dir(""))), ["a"])
            self.assertTrue(run(store.exists("a/0")))
            self.assertFalse(run(store.exists("a")))
            values = run(
                store.get_partial_values(
                    prototype, [("a/0", RangeByteRequest(1, 3)), ("missing", None), ("a/b/1", None)]
                )
            )
            self.assertEqual([None if v is None else v.to_bytes() for v in values], [b"12", None, b"45"])
            with self.assertRaises(ValueError):  # (zarr-python's read-only store error)
                run(store.set("new", prototype.buffer.from_bytes(b"x")))
            with self.assertRaises(ValueError):
                run(store.delete("a/0"))


@unittest.skipUnless(ZARR_PYTHON_3, "zarr-python 3 backend")
class TestDirectReads(unittest.TestCase):
    """Direct chunk reads of arrays of indexed tar archives (zarr-python 3) are identical to zarr-python's reads"""

    #: Arrays (dtype, shape, chunks, compression, missing chunks) of all supported kinds
    ARRAYS = {
        "f4_multi": (np.float32, (7, 5, 3), (3, 2, 3), nodes.BloscCompression(), ()),
        "u2_single_uncompressed": (np.uint16, (11,), (11,), None, ()),
        "i8_multi_uncompressed": (np.int64, (9, 4), (4, 3), None, ()),
        "bool": (np.bool_, (6, 6), (4, 4), nodes.BloscCompression(cname="zstd", shuffle="noshuffle"), ()),
        "u1_partial_last": (np.uint8, (13,), (5,), nodes.BloscCompression(shuffle="shuffle"), ()),
        "f8_missing": (np.float64, (6, 2), (2, 2), nodes.BloscCompression(), ("1.0", "c/1/0")),
        "f4_empty": (np.float32, (0, 3), (1, 3), nodes.BloscCompression(), ()),
    }

    SELECTIONS = [
        Ellipsis,
        (),
        0,
        -1,
        (slice(1, 4),),
        (slice(None), 1),
        (2, slice(0, 2)),
        (slice(2, 2),),
        (Ellipsis, 0),
        (slice(-3, None),),
        (0, slice(None), slice(1, 2)),  # (dropped axes next to selected single elements)
        (slice(0, 3), slice(0, 2), 1),  # (complete chunks, not complete arrays)
    ]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, zarr_format: ZarrFormat, skip_records: Tuple[str, ...] = ()) -> str:
        """Writes all arrays (chunks of `missing chunks` dropped from the archive) and returns the archive path"""
        rng = np.random.default_rng(1)
        path = os.path.join(self._tmp.name, f"v{zarr_format}.itar")
        full = os.path.join(self._tmp.name, f"v{zarr_format}.full.itar")
        with IndexedTarZarrStore(full, mode="w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            for name, (dtype, shape, chunks, compression, _) in self.ARRAYS.items():
                data = rng.random(shape) > 0.5 if dtype == np.bool_ else (rng.random(shape) * 1000).astype(dtype)
                root.create_array(name, data, chunks=chunks, compression=compression)
            root.create_bytes_array("blob", b"\x89PNG\x00binary")
            root.create_bytes_array("blob_missing", b"some bytes")
            store.consolidate()

        # copy without the missing chunks (stores of hierarchies written partially, e.g. by other writers)
        source = IndexedTarArchive(full)
        missing = {f"{name}/{key}" for name, spec in self.ARRAYS.items() for key in spec[4]}
        missing |= {"blob_missing/0", "blob_missing/c/0"}
        with IndexedTarArchive(path, mode="w") as copy:
            for key in source.keys():
                if key not in missing:
                    copy[key] = source[key]
        return path

    def _reads(self, path: str) -> Dict[str, Any]:
        root = IndexedTarZarrStore(path).open_root_group()
        out: Dict[str, Any] = {}
        for name, (_, shape, *_rest) in self.ARRAYS.items():
            array = root.array(name)
            for selection in self.SELECTIONS:
                try:
                    out[f"{name}[{selection!r}]"] = array.read(selection)
                except IndexError as e:  # (e.g., integer selections of empty arrays)
                    out[f"{name}[{selection!r}]"] = type(e)
        out["blob"] = root.array("blob").read_bytes()
        # (fill value of missing chunks; zarr-python returns empty fixed-length bytes of dtype |S0)
        out["blob_missing"] = root.array("blob_missing").read_bytes()
        return out

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_direct_reads_match_zarr(self, zarr_format: ZarrFormat):
        path = self._write(zarr_format)
        with mock.patch.object(
            backend_zarr3._DirectRead, "read", autospec=True, side_effect=backend_zarr3._DirectRead.read
        ) as direct:
            actual = self._reads(path)
        self.assertGreater(direct.call_count, len(actual) - 10)  # (direct reads were used)
        with mock.patch.dict(os.environ, {backend_zarr3.DIRECT_READS_ENV: "0"}):
            with mock.patch.object(backend_zarr3._DirectRead, "read", side_effect=AssertionError("direct read")):
                expected = self._reads(path)

        self.assertEqual(sorted(actual), sorted(expected))
        for key, value in expected.items():
            if isinstance(value, type):
                self.assertIs(actual[key], value, key)
                continue
            actual_value = actual[key]
            if isinstance(value, bytes):
                self.assertEqual(actual_value, value, key)
                continue
            value = np.asarray(value)
            self.assertEqual((actual_value.dtype, actual_value.shape), (value.dtype, value.shape), key)
            np.testing.assert_array_equal(actual_value, value, key)
            self.assertFalse(actual_value.flags.writeable, key)

    def test_missing_chunks_of_fixed_length_bytes(self):
        """Missing chunks of fixed-length bytes read as the fill value (empty bytes), as with zarr-python"""
        root = IndexedTarZarrStore(self._write(2)).open_root_group()
        self.assertEqual(root.array("blob_missing").read_bytes(), b"")

    def test_unsupported_selections_use_zarr(self):
        root = IndexedTarZarrStore(self._write(3)).open_root_group()
        array = root.array("f4_multi")
        with mock.patch.object(backend_zarr3._DirectRead, "read", side_effect=AssertionError("direct read")):
            expected = array.read((slice(0, 6, 2),))  # (non-unit step)
        np.testing.assert_array_equal(expected, array.read()[0:6:2])

    def test_partial_chunk_selections(self):
        """Selections of parts of compressed chunks of the output array (no in-place decompression)"""
        root = IndexedTarZarrStore(self._write(2)).open_root_group()
        data = root.array("f4_multi").read()
        for selection in [(slice(1, 3), slice(0, 2)), (slice(0, 3), slice(0, 2), slice(0, 2)), (slice(3, 7),)]:
            np.testing.assert_array_equal(root.array("f4_multi").read(selection), data[selection], str(selection))

    @parameterized.parameterized.expand(["v2_fortran_order", "v2_filters", "v2_zstd", "v3_zstd", "v3_transpose"])
    def test_unsupported_layouts_use_zarr(self, layout: str):
        """Arrays of other layouts (e.g., written by other zarr writers) are read by zarr-python, with identical data"""
        path = os.path.join(self._tmp.name, f"{layout}.itar")
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        kwargs: Dict[str, Any] = {
            "v2_fortran_order": {"order": "F"},
            "v2_filters": {"filters": [numcodecs.Delta(dtype="<f4")]},
            "v2_zstd": {"compressors": numcodecs.Zstd()},
            "v3_zstd": {"compressors": ZstdCodec()},
            "v3_transpose": {"filters": [TransposeCodec(order=(1, 0))], "compressors": None},
        }[layout]
        with IndexedTarZarrStore(path, mode="w") as store:
            root = store.create_root_group({}, zarr_format=2 if layout.startswith("v2") else 3)
            root.zarr.create_array("a", data=data, chunks=(3, 4), **kwargs)
            store.consolidate()
        array = IndexedTarZarrStore(path).open_root_group().array("a")
        self.assertIsNone(backend_zarr3._DirectRead.plan(array.zarr))
        with mock.patch.object(backend_zarr3._DirectRead, "read", side_effect=AssertionError("direct read")):
            np.testing.assert_array_equal(array.read(), data)
            np.testing.assert_array_equal(array.read((1,)), data[1])

    def test_stores_opened_for_writing_use_zarr(self):
        """(node metadata of archives opened for writing is not final)"""
        with IndexedTarZarrStore(os.path.join(self._tmp.name, "w.itar"), mode="w") as store:
            root = store.create_root_group({})
            self.assertIsNone(backend_zarr3._DirectRead.plan(root.create_array("a", np.arange(4)).zarr))

    def test_non_native_byte_order_uses_zarr(self):
        path = os.path.join(self._tmp.name, "be.itar")
        data = np.arange(6, dtype=">u4")
        with IndexedTarZarrStore(path, mode="w") as store:
            store.create_root_group({}).create_array("a", data)
            store.consolidate()
        array = IndexedTarZarrStore(path).open_root_group().array("a")
        self.assertIsNone(backend_zarr3._DirectRead.plan(array.zarr))
        np.testing.assert_array_equal(array.read(), data)

    def test_other_v3_layouts_use_zarr(self):
        """zarr format v3 arrays of non-native byte order or irregular (rectilinear) chunk grids are read by zarr-python"""
        root = ZarrStoreAdapter.directory(os.path.join(self._tmp.name, "dir")).create_root_group({}, zarr_format=3)
        group: Any = root.zarr  # (zarr-python 3 API: untyped)
        endian = "little" if sys.byteorder == "big" else "big"
        group.create_array(
            "other_endian",
            data=np.arange(6, dtype=np.uint32),
            serializer={"name": "bytes", "configuration": {"endian": endian}},
            compressors=None,
        )
        config: Any = getattr(zarr, "config")  # (zarr-python 3 only)
        arrays = [("other_endian", np.arange(6))]
        if "rectilinear_chunks" in config.get("array"):  # (rectilinear chunk grids: zarr-python >= 3.4, experimental)
            with config.set({"array.rectilinear_chunks": True}):
                group.create_array(
                    "rectilinear", data=np.arange(10, dtype=np.float32), chunks=[[3, 7]], compressors=None
                )
            arrays.append(("rectilinear", np.arange(10)))
        with config.set({"array.rectilinear_chunks": True}):
            for name, data in arrays:
                array = root.array(name)
                self.assertIsNone(backend_zarr3._DirectRead.plan(array.zarr), name)
                np.testing.assert_array_equal(array.read(), data, name)

    def test_chunk_grids_of_array_metadata(self):
        """zarr-python < 3.2 has the chunk grid in the array metadata (no array attribute), >= 3.2 on the array"""
        grid = object()
        with_attribute = SimpleNamespace(async_array=SimpleNamespace(_chunk_grid=grid), metadata=SimpleNamespace())
        in_metadata = SimpleNamespace(async_array=SimpleNamespace(), metadata=SimpleNamespace(chunk_grid=grid))
        self.assertIs(backend_zarr3._DirectRead.chunk_grid(cast(Any, with_attribute)), grid)
        self.assertIs(backend_zarr3._DirectRead.chunk_grid(cast(Any, in_metadata)), grid)

    @parameterized.parameterized.expand([("in_place", (8, 3)), ("copied", (2, 3)), ("partial_rows", (2, 3))])
    def test_chunk_decoding(self, case: str, chunks: Tuple[int, ...]):
        """Compressed chunks are decompressed in place into the output array if their complete chunk is selected into a
        contiguous block of the output array (chunks along the first dimension), otherwise decompressed and copied"""
        data = np.arange(24 * 3, dtype=np.float32).reshape(24, 3)
        path = os.path.join(self._tmp.name, f"{case}.itar")
        with IndexedTarZarrStore(path, mode="w") as store:
            store.create_root_group({}).create_array("a", data, chunks=chunks if case != "copied" else (8, 1))
            store.consolidate()
        array = IndexedTarZarrStore(path).open_root_group().array("a")
        selection = (slice(1, 23),) if case == "partial_rows" else Ellipsis
        decode = numcodecs.Blosc.decode
        in_place: List[bool] = []

        def recording_decode(codec: Any, buf: Any, out: Any = None) -> Any:
            in_place.append(out is not None)
            return decode(codec, buf, out)

        with mock.patch.object(numcodecs.Blosc, "decode", recording_decode):
            np.testing.assert_array_equal(array.read(selection), data[selection])
        self.assertTrue(in_place)
        if case == "in_place":  # (complete chunks along the first dimension: contiguous blocks of the output array)
            self.assertTrue(all(in_place), in_place)
        elif case == "copied":  # (chunks along the second dimension: strided parts of the output array)
            self.assertFalse(any(in_place), in_place)
        else:  # (the first and last chunk are selected partially)
            self.assertEqual((in_place[0], in_place[-1]), (False, False))
            self.assertTrue(all(in_place[1:-1]), in_place)

    def test_single_chunk_arrays_are_single_projections(self):
        """Arrays stored as a single chunk (e.g., frames of lidar rays) are read as a single chunk projection, however
        large, so they are never decoded concurrently"""
        data = np.arange(3 * (1 << 20), dtype=np.float32).reshape(-1, 3)  # (12 MiB)
        path = os.path.join(self._tmp.name, "single.itar")
        with IndexedTarZarrStore(path, mode="w") as store:
            store.create_root_group({}).create_array("a", data)
            store.consolidate()
        array = IndexedTarZarrStore(path).open_root_group().array("a")
        with mock.patch.object(backend_zarr3._ParallelReads, "pool", side_effect=AssertionError("parallel")):
            np.testing.assert_array_equal(array.read(), data)

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_direct_reads_of_other_stores(self, zarr_format: ZarrFormat):
        """Arrays of other zarr-python stores (e.g., directories) are read directly via the store, identical to
        zarr-python's reads"""
        path = os.path.join(self._tmp.name, "dir")
        archive = IndexedTarZarrStore(self._write(zarr_format)).open_root_group()
        with ZarrStoreAdapter.directory(path) as store:  # (a directory copy of the archive, incl. missing chunks)
            root = store.create_root_group({}, zarr_format=zarr_format)
            for name, (_, _, chunks, compression, _) in self.ARRAYS.items():
                root.create_array(name, archive.array(name).read(), chunks=chunks, compression=compression)
            store.consolidate()
        for name, spec in self.ARRAYS.items():
            for key in spec[4]:
                Path(path, name, *key.split("/")).unlink(missing_ok=True)
        root = ZarrStoreAdapter.directory(path).open_root_group()
        plan = backend_zarr3._DirectRead.plan(root.array("f4_multi").zarr)
        assert plan is not None
        self.assertIsInstance(plan.records, backend_zarr3._StoreRecords)

        def reads() -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for name in self.ARRAYS:
                for selection in self.SELECTIONS:
                    try:
                        out[f"{name}[{selection!r}]"] = root.array(name).read(selection)
                    except IndexError as e:  # (e.g., integer selections of empty arrays)
                        out[f"{name}[{selection!r}]"] = type(e)
            return out

        with mock.patch.object(
            backend_zarr3._DirectRead, "read", autospec=True, side_effect=backend_zarr3._DirectRead.read
        ) as direct:
            actual = reads()
        self.assertGreater(direct.call_count, len(actual) - 10)  # (direct reads were used)
        with mock.patch.dict(os.environ, {backend_zarr3.DIRECT_READS_ENV: "0"}):
            expected = reads()
        self.assertEqual(sorted(actual), sorted(expected))
        for key, value in expected.items():
            if isinstance(value, type):
                self.assertIs(actual[key], value, key)
            else:
                np.testing.assert_array_equal(actual[key], value, key)

    def test_large_chunks_are_decoded_concurrently(self):
        path = os.path.join(self._tmp.name, "large.itar")
        data = np.arange(4 * (1 << 20), dtype=np.float32).reshape(4, -1)  # (4 chunks of 4 MiB)
        with IndexedTarZarrStore(path, mode="w") as store:
            store.create_root_group({}).create_array("a", data, chunks=(1, data.shape[1]))
            store.consolidate()

        array = IndexedTarZarrStore(path).open_root_group().array("a")
        threads: List[str] = []
        decode = np.frombuffer

        def record(*args: Any, **kwargs: Any) -> Any:
            threads.append(threading.current_thread().name)
            return decode(*args, **kwargs)

        with mock.patch.object(backend_zarr3.np, "frombuffer", side_effect=record):
            np.testing.assert_array_equal(array.read((slice(None), slice(0, 10))), data[:, :10])
        self.assertEqual(len(threads), 4)
        self.assertTrue(all(name.startswith("ncore_zarr3_chunks") for name in threads), threads)

        # reads beyond the bound decode their chunks on the calling thread
        threads.clear()
        parallel = backend_zarr3._ParallelReads.get()
        for _ in range(backend_zarr3._PARALLEL_READS):
            parallel.semaphore.acquire()
        try:
            with mock.patch.object(backend_zarr3.np, "frombuffer", side_effect=record):
                array.read((slice(None), slice(0, 10)))
        finally:
            for _ in range(backend_zarr3._PARALLEL_READS):
                parallel.semaphore.release()
        self.assertEqual(threads, [threading.current_thread().name] * 4)

    @unittest.skipUnless(hasattr(os, "fork"), "requires fork")
    def test_forked_processes(self):
        """Forked processes don't inherit the parallel reads state (its locks / threads are unusable in children)"""
        parent = backend_zarr3._ParallelReads.get()
        read_fd, write_fd = os.pipe()
        if (pid := os.fork()) == 0:
            try:
                os.write(write_fd, b"ok" if backend_zarr3._ParallelReads.get() is not parent else b"inherited")
            finally:
                os._exit(0)
        os.close(write_fd)
        result = os.read(read_fd, 16)
        os.close(read_fd)
        os.waitpid(pid, 0)
        self.assertEqual(result, b"ok")
        self.assertIs(backend_zarr3._ParallelReads.get(), parent)


class TestAsyncReads(unittest.TestCase):
    """Asynchronous reads return the same data as synchronous reads, without blocking the running event loop"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.zarr_format = max(nodes.SUPPORTED_ZARR_FORMATS)
        self.path = os.path.join(self._tmp.name, "store.itar")
        _write(IndexedTarZarrStore(self.path, mode="w"), zarr_format=self.zarr_format)

    def tearDown(self):
        self._tmp.cleanup()

    def _reads(self, root: nodes.Group) -> List[Any]:
        return [
            root.array("foo").read(),
            root.array("subgroup/foo").read((slice(1, 3),)),
            root.array("subgroup/foo").read((2, slice(None), 0)),
            root.array("subgroup/empty").read(),
            root.array("subgroup/blob").read_bytes(),
        ]

    async def _reads_async(self, root: nodes.Group) -> List[Any]:
        return list(
            await asyncio.gather(
                root.array("foo").read_async(),
                root.array("subgroup/foo").read_async((slice(1, 3),)),
                root.array("subgroup/foo").read_async((2, slice(None), 0)),
                root.array("subgroup/empty").read_async(),
                root.array("subgroup/blob").read_bytes_async(),
            )
        )

    def _assert_equal(self, actual: List[Any], expected: List[Any]) -> None:
        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected):
            if isinstance(e, bytes):
                self.assertEqual(a, e)
            else:
                self.assertEqual((a.dtype, a.shape), (e.dtype, e.shape))
                np.testing.assert_array_equal(a, e)

    @parameterized.parameterized.expand([("direct",), ("zarr",)])
    def test_async_reads(self, mode: str):
        root = IndexedTarZarrStore(self.path).open_root_group()
        expected = self._reads(root)
        with mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if mode == "direct" else "0"}):
            self._assert_equal(asyncio.run(self._reads_async(root)), expected)  # (an application's event loop)
            if ZARR_PYTHON_3:
                self._assert_equal(
                    backend_zarr3.run(self._reads_async(root)), expected
                )  # (the loop of the calling thread)

    @unittest.skipUnless(ZARR_PYTHON_3, "direct reads (zarr-python 3)")
    def test_async_direct_reads_of_other_stores(self):
        """Asynchronous direct reads of other zarr-python stores (e.g., directories) fetch their chunks concurrently via
        the store's asynchronous API, identical to synchronous reads"""
        path = os.path.join(self._tmp.name, "dir")
        _write(ZarrStoreAdapter.directory(path), zarr_format=self.zarr_format)
        root = ZarrStoreAdapter.directory(path).open_root_group()
        expected = self._reads(root)
        records = backend_zarr3._StoreRecords
        get_async = records.get_async
        fetched: List[str] = []

        async def recording_get_async(self: Any, key: str) -> Optional[bytes]:
            fetched.append(key)
            return await get_async(self, key)

        with mock.patch.object(records, "get_async", recording_get_async):
            self._assert_equal(asyncio.run(self._reads_async(root)), expected)
            self._assert_equal(backend_zarr3.run(self._reads_async(root)), expected)
        self.assertTrue(fetched)

    @parameterized.parameterized.expand([("direct",), ("zarr",)])
    def test_async_reads_dont_block_event_loops(self, mode: str):
        """Blocking parts of reads awaited on event loops of applications (record reads, decompression) run on
        worker threads"""
        root = IndexedTarZarrStore(self.path).open_root_group()
        expected = self._reads(root)
        threads = set()
        getitem = IndexedTarArchive.read

        def recording_getitem(archive: IndexedTarArchive, key: str) -> bytes:
            threads.add(threading.current_thread().name)
            return getitem(archive, key)

        with mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if mode == "direct" else "0"}):
            with mock.patch.object(IndexedTarArchive, "read", recording_getitem):
                self._assert_equal(asyncio.run(self._reads_async(root)), expected)
        self.assertTrue(threads, "no record reads")
        self.assertNotIn(threading.current_thread().name, threads)

    @parameterized.parameterized.expand([("direct",), ("zarr",)])
    def test_async_reads_on_the_loop_of_the_calling_thread_run_inline(self, mode: str):
        """Reads awaited on the event loop of the calling thread (see backend_zarr3.run) don't hand off to threads"""
        if not ZARR_PYTHON_3:
            self.skipTest("event loops of the calling threads (zarr-python 3)")

        root = IndexedTarZarrStore(self.path).open_root_group()
        expected = self._reads(root)
        threads = set()
        getitem = IndexedTarArchive.read

        def recording_getitem(archive: IndexedTarArchive, key: str) -> bytes:
            threads.add(threading.current_thread().name)
            return getitem(archive, key)

        with mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if mode == "direct" else "0"}):
            with mock.patch.object(IndexedTarArchive, "read", recording_getitem):
                self._assert_equal(backend_zarr3.run(self._reads_async(root)), expected)
        self.assertEqual(threads, {threading.current_thread().name})

    def test_sync_reads_within_event_loops(self):
        """Synchronous reads also work within running event loops"""
        root = IndexedTarZarrStore(self.path).open_root_group()
        expected = self._reads(root)

        async def main() -> List[Any]:
            return self._reads(IndexedTarZarrStore(self.path).open_root_group())

        self._assert_equal(asyncio.run(main()), expected)

    def _remote(self, store: IndexedTarZarrStore) -> Any:
        """A local archive read as remote archive (asynchronous range requests via an fsspec filesystem)"""

        class LocalAsyncFileSystem(fsspec.asyn.AsyncFileSystem):
            async_impl = True

            async def _cat_file(self, path: str, start: Optional[int] = None, end: Optional[int] = None, **_: Any):
                with open(path, "rb") as f:
                    f.seek(start or 0)
                    return f.read(None if end is None else end - (start or 0))

        return _read_as_remote(store.archive, LocalAsyncFileSystem(loop=fsspec.asyn.get_loop()))

    def test_remote_missing_chunks(self):
        """Chunks not stored in remote archives read as the fill value, also via asynchronous reads"""
        path = os.path.join(self._tmp.name, "missing.itar")
        source = IndexedTarArchive(self.path)
        with IndexedTarArchive(path, mode="w") as copy:
            for key in source.keys():
                if not (key.startswith("subgroup/foo/") and key.rpartition("/")[2] not in (".zarray", ".zattrs")):
                    if key != "subgroup/foo/zarr.json":
                        copy[key] = source[key]
        store = IndexedTarZarrStore(path, index_tail_read_size=None)
        root = store.open_root_group()
        expected = root.array("subgroup/foo").read()
        np.testing.assert_array_equal(expected, np.zeros_like(expected))
        with self._remote(store):
            self.assertTrue(store.archive.is_remote)
            actual = asyncio.run(root.array("subgroup/foo").read_async())
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(actual.flags.writeable)

    def test_remote_reads_decode_on_worker_threads(self):
        """Decoding of chunks of remote archives read on event loops of applications runs on worker threads"""
        if not ZARR_PYTHON_3:
            self.skipTest("direct reads (zarr-python 3)")

        store = IndexedTarZarrStore(self.path, index_tail_read_size=None)
        root = store.open_root_group()
        expected = self._reads(root)
        threads = set()
        decode = numcodecs.Blosc.decode

        def recording_decode(codec: Any, *args: Any, **kwargs: Any) -> Any:
            threads.add(threading.current_thread().name)
            return decode(codec, *args, **kwargs)

        with self._remote(store), mock.patch.object(numcodecs.Blosc, "decode", recording_decode):
            self._assert_equal(asyncio.run(self._reads_async(root)), expected)
        self.assertTrue(threads)
        self.assertNotIn(threading.current_thread().name, threads)

    @unittest.skipUnless(ZARR_PYTHON_3, "range requests of remote archives (zarr-python 3)")
    def test_remote_range_requests(self):
        """Chunks of remote archives are read via asynchronous range requests on the event loop of their filesystem,
        also when awaited on other event loops (e.g., fsspec's http filesystem binds its sessions to fsspec's I/O
        loop)"""

        class LoopBoundFileSystem(fsspec.asyn.AsyncFileSystem):
            """A filesystem whose coroutines only work on its own event loop (as fsspec's http filesystem)"""

            async_impl = True

            async def _cat_file(self, path: str, start: Optional[int] = None, end: Optional[int] = None, **_: Any):
                if asyncio.get_running_loop() is not self.loop:
                    raise RuntimeError("Timeout context manager should be used inside a task")
                requests.append((start, end))
                with open(path, "rb") as f:
                    f.seek(start or 0)
                    return f.read(None if end is None else end - (start or 0))

        requests: List[Tuple[Optional[int], Optional[int]]] = []
        fs = LoopBoundFileSystem(loop=fsspec.asyn.get_loop())
        store = IndexedTarZarrStore(self.path, index_tail_read_size=None)  # (chunks aren't read with the index)
        root = store.open_root_group()
        expected = self._reads(root)
        with _read_as_remote(store.archive, fs):
            self.assertTrue(store.archive.is_remote)
            self._assert_equal(asyncio.run(self._reads_async(root)), expected)
        self.assertGreaterEqual(len(requests), 4)  # (range requests of the chunks)
        self.assertFalse(IndexedTarArchive(self.path).is_remote)  # (local archives use positional reads)


def _index(archive: IndexedTarArchive) -> itar.RecordIndex:
    """The record index of an archive opened for reading"""
    return unpack_optional(archive._index)


def _read_as_remote(archive: IndexedTarArchive, fs: fsspec.asyn.AsyncFileSystem) -> Any:
    """Reads an opened local archive as remote archive (via range requests of the filesystem) while active"""
    source = itar._RemoteSource(fs, archive.itar_upath.path, archive._open_file, range_reads=False)
    return mock.patch.object(archive, "_source", source)


class TestRemoteRangeReads(unittest.TestCase):
    """Synchronous reads of remote archives with exact range requests (opt-in), concurrent for multiple threads"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")
        rng = np.random.default_rng(0)
        with IndexedTarZarrStore(self.path, mode="w") as store:
            root = store.create_root_group({})
            for i in range(8):
                # (uncompressed frames of 192 KiB, larger than the archive's tail read, which is served from memory)
                root.create_array(f"frame{i}", rng.random((16384, 3)).astype(np.float32), compression=None)
            store.consolidate()
        self.expected = {
            f"frame{i}": IndexedTarZarrStore(self.path).open_root_group().array(f"frame{i}").read() for i in range(8)
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _open(self, latency: float = 0.0, **kwargs: Any) -> Tuple[nodes.Group, IndexedTarArchive, RemoteFileSystem]:
        """The root group of the archive, opened as remote archive (via RemoteFileSystem), the archive, and its
        filesystem (recording the range requests of reads, not of opening the archive)"""
        store = IndexedTarZarrStore(
            UPath(f"{RemoteFileSystem.protocol}://{self.path}", latency=latency), index_tail_read_size=1024, **kwargs
        )
        root = store.open_root_group()
        fs = cast(RemoteFileSystem, store.archive.itar_upath.fs)
        self.assertTrue(store.archive.is_remote)
        fs.requests.clear()
        return root, store.archive, fs

    def _reads(self, root: nodes.Group, threads: int) -> Dict[str, np.ndarray]:
        with concurrent.futures.ThreadPoolExecutor(threads) as pool:
            arrays = {name: pool.submit(root.array(name).read) for name in self.expected}
            return {name: future.result() for name, future in arrays.items()}

    def _assert_expected(self, actual: Dict[str, np.ndarray]) -> None:
        self.assertEqual(actual.keys(), self.expected.keys())
        for name, value in self.expected.items():
            np.testing.assert_array_equal(actual[name], value, name)

    def test_range_reads(self):
        """Records are read via exact range requests, not via the buffered file object"""
        root, archive, fs = self._open(remote_range_reads=True)
        fs.file_reads = 0
        self._assert_expected(self._reads(root, threads=1))
        self.assertEqual(fs.file_reads, 0)
        chunks = [_index(archive).records[f"frame{i}/0.0"] for i in range(8)]  # (single-chunk arrays, zarr format v2)
        self.assertEqual(sorted(fs.requests), sorted((r.offset, r.offset + r.size) for r in chunks))

    def test_concurrent_range_reads_of_threads(self):
        """Synchronous reads of multiple threads fetch their records concurrently (not serialized by the archive)"""
        root, _, fs = self._open(latency=0.05, remote_range_reads=True)
        self._assert_expected(self._reads(root, threads=8))
        self.assertEqual(len(fs.requests), 8)
        self.assertGreater(fs.max_in_flight, 1)

    def test_default_reads_use_the_file_object(self):
        """Without remote range reads, synchronous reads of remote archives use the buffered file object"""
        root, archive, fs = self._open()
        self.assertFalse(archive.remote_range_reads)
        fs.file_reads = 0
        self._assert_expected(self._reads(root, threads=4))
        self.assertEqual(fs.requests, [])
        self.assertGreater(fs.file_reads, 0)

    @parameterized.parameterized.expand([(False,), (True,)])
    def test_async_reads_use_range_requests(self, remote_range_reads: bool):
        """Asynchronous reads fetch their records via exact range requests with all zarr-python versions, independent of
        remote_range_reads (which only selects how synchronous reads fetch)"""
        root, archive, fs = self._open(remote_range_reads=remote_range_reads)
        fs.file_reads = 0
        fs.calls.clear()

        async def reads() -> Dict[str, np.ndarray]:
            arrays = await asyncio.gather(*(root.array(name).read_async() for name in self.expected))
            return dict(zip(self.expected, arrays))

        self._assert_expected(asyncio.run(reads()))
        self.assertNotIn(("open",), fs.calls)  # (no buffered file object)
        self.assertEqual(fs.file_reads, 0)
        chunks = [_index(archive).records[f"frame{i}/0.0"] for i in range(8)]  # (single-chunk arrays, zarr format v2)
        self.assertEqual(sorted(fs.requests), sorted((r.offset, r.offset + r.size) for r in chunks))

    def test_concurrent_async_reads_overlap_their_requests(self):
        """Asynchronous reads awaited concurrently have their range requests in flight at once (default options)"""
        root, _, fs = self._open(latency=0.05)

        async def reads() -> List[np.ndarray]:
            return await asyncio.gather(*(root.array(name).read_async() for name in self.expected))

        self._assert_expected(dict(zip(self.expected, asyncio.run(reads()))))
        self.assertEqual(len(fs.requests), 8)
        self.assertGreater(fs.max_in_flight, 1)

    def test_async_reads_of_all_array_kinds(self):
        """Asynchronous reads of remote archives return the synchronous reads' results (and fill output arrays) for
        multi-chunk, compressed, 0-dimensional and partially stored arrays, partial selections and binary blobs"""
        path = os.path.join(self._tmp.name, "kinds.itar")
        rng = np.random.default_rng(1)
        with IndexedTarZarrStore(path, mode="w") as store:
            root = store.create_root_group({})
            root.create_array("multi", rng.random((40, 30)).astype(np.float32), chunks=(16, 16))
            root.create_array("compressed", rng.random((50, 3)), compression=nodes.BloscCompression())
            root.create_array("scalar", np.array(7, dtype=np.int64))
            root.create_bytes_array("blob", b"\x89PNG binary data")
            sparse = root.create_empty_array("sparse", shape=(32,), dtype=np.float32, chunks=(8,), fill_value=0.5)
            sparse.write(slice(8, 16), np.arange(8, dtype=np.float32))  # (only the second chunk is stored)
            store.consolidate()
        store = IndexedTarZarrStore(UPath(f"{RemoteFileSystem.protocol}://{path}"), index_tail_read_size=1024)
        root = store.open_root_group()
        fs = cast(RemoteFileSystem, store.archive.itar_upath.fs)
        fs.calls.clear()
        cases = [
            ("multi", ...),
            ("multi", (slice(3, 21), slice(5, 17))),
            ("multi", (2, 4)),
            ("compressed", ...),
            ("scalar", ()),
            ("sparse", ...),
        ]
        for name, selection in cases:
            with self.subTest(name=name, selection=selection):
                array = root.array(name)
                expected = array.read(selection)
                actual = asyncio.run(array.read_async(selection))
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual((actual.dtype, actual.shape), (expected.dtype, expected.shape))
                out = np.empty(expected.shape, expected.dtype)
                asyncio.run(array.read_async(selection, out=out))
                np.testing.assert_array_equal(out, expected)
        self.assertEqual(asyncio.run(root.array("blob").read_bytes_async()), b"\x89PNG binary data")
        with self.assertRaises(IndexError):
            asyncio.run(root.array("multi").read_async((99, 0)))
        self.assertNotIn(("open",), fs.calls)  # (range requests only)

    def test_local_archives_use_positional_reads(self):
        """Local archives are read via positional reads, also with remote range reads"""
        archive = IndexedTarArchive(self.path, index_tail_read_size=1024, remote_range_reads=True)
        self.assertFalse(archive.is_remote)
        with mock.patch("os.pread", side_effect=os.pread) as pread:
            archive.read("frame0/0.0")  # (192 KiB, outside of the tail read)
        self.assertGreater(pread.call_count, 0)


class TestRemoteOpening(unittest.TestCase):
    """Remote archives are opened with a single (suffix) range request of their end, if the index lies within the tail
    read, without requests of the archive's size or file object"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(0)
        self.records = {f"record{i:03}": rng.bytes(int(n)) for i, n in enumerate(rng.integers(0, 3000, size=200))}
        self.path = os.path.join(self._tmp.name, "store.itar")
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in self.records.items():
                archive[key] = value

    def tearDown(self):
        self._tmp.cleanup()

    def _open(self, **kwargs: Any) -> Tuple[IndexedTarArchive, RemoteFileSystem]:
        archive = IndexedTarArchive(UPath(f"{RemoteFileSystem.protocol}://{self.path}"), **kwargs)
        self.assertTrue(archive.is_remote)
        return archive, cast(RemoteFileSystem, archive.itar_upath.fs)

    def _assert_records(self, archive: IndexedTarArchive) -> None:
        self.assertEqual(sorted(archive.keys()), sorted(self.records))
        for key, value in self.records.items():
            self.assertEqual(archive.read(key), value, key)

    def test_single_request(self):
        size = os.path.getsize(self.path)
        for tail_read_size in (size + 4096, size, 1 << 20, 64 * 1024, tarfile.BLOCKSIZE * 8):
            with self.subTest(tail_read_size=tail_read_size):
                archive, fs = self._open(index_tail_read_size=tail_read_size)
                self.assertEqual(fs.calls, [("cat", -tail_read_size, None)])  # (no file object opened)
                # the tail read covers the end of the archive (records within it are served from memory)
                tail = _index(archive).tail
                self.assertEqual(tail.start + len(tail.data), size)
                self.assertEqual(tail.start, max(0, size - tail_read_size))
                self._assert_records(archive)

    def test_index_outside_of_the_tail_read(self):
        """A second range request reads the index, if it doesn't fit into the tail read"""
        for tail_read_size in (None, 0, tarfile.BLOCKSIZE):
            with self.subTest(tail_read_size=tail_read_size):
                archive, fs = self._open(index_tail_read_size=tail_read_size)
                self.assertEqual(len(fs.calls), 2)
                self.assertEqual(fs.calls[0], ("cat", -tarfile.BLOCKSIZE, None))
                self.assertEqual(fs.calls[1][0], "cat")
                self._assert_records(archive)

    def test_same_index_and_tail_as_the_file_object_based_loading(self):
        for tail_read_size in (None, 64 * 1024, 1 << 20):
            with self.subTest(tail_read_size=tail_read_size):
                remote, _ = self._open(index_tail_read_size=tail_read_size)
                local = IndexedTarArchive(self.path, index_tail_read_size=tail_read_size)
                self.assertEqual(_index(remote).records, _index(local).records)
                self.assertEqual(_index(remote).tail, _index(local).tail)

    def test_buffered_reads_open_the_file_object_on_first_use(self):
        archive, fs = self._open(index_tail_read_size=tarfile.BLOCKSIZE)
        self._assert_records(archive)
        self.assertEqual(fs.calls.count(("open",)), 1)
        archive.reload_resources()
        archive.close()
        with self.assertRaises(ValueError):
            archive.read("record000")

    def test_open_async(self):
        """Asynchronous opening: the same index and tail with the same requests, records of `prefetch_keys` fetched
        concurrently and served from memory"""
        for tail_read_size in (None, tarfile.BLOCKSIZE * 8, 1 << 20):
            with self.subTest(tail_read_size=tail_read_size):
                path = UPath(f"{RemoteFileSystem.protocol}://{self.path}")
                RemoteFileSystem.all_requests = []
                try:
                    # (no blocking opening or index load, e.g. on a worker thread waiting for the requests)
                    with mock.patch.object(IndexedTarArchive, "__init__", side_effect=AssertionError("blocking open")):
                        with mock.patch.object(
                            itar._RemoteSource, "load_index", side_effect=AssertionError("blocking index load")
                        ):
                            archive = asyncio.run(
                                IndexedTarArchive.open_async(path, index_tail_read_size=tail_read_size)
                            )
                    requests = list(RemoteFileSystem.all_requests)
                finally:
                    RemoteFileSystem.all_requests = None
                expected, expected_fs = self._open(index_tail_read_size=tail_read_size)
                self.assertEqual(
                    (_index(archive).records, _index(archive).tail), (_index(expected).records, _index(expected).tail)
                )
                # (the requests of synchronous opening: one range request if the index lies within the tail read, else
                # two, no file object)
                self.assertEqual([kind for kind, _ in requests], [call[0] for call in expected_fs.calls])
                self.assertEqual([kind for kind, _ in requests], ["cat"] * (2 if tail_read_size is None else 1))
                self._assert_records(archive)

        archive = asyncio.run(
            IndexedTarArchive.open_async(
                UPath(f"{RemoteFileSystem.protocol}://{self.path}"),
                index_tail_read_size=None,
                prefetch_keys=("record000", "record001", "missing"),
            )
        )
        self.assertEqual(sorted(_index(archive)._prefetched), ["record000", "record001"])
        RemoteFileSystem.all_requests = []
        try:
            self.assertEqual(archive.read("record000"), self.records["record000"])
            self.assertEqual(asyncio.run(archive.read_async("record001")), self.records["record001"])
            self.assertEqual(RemoteFileSystem.all_requests, [])  # (served from memory)
            # (single-use: not held in memory anymore, read again from the archive)
            self.assertEqual(_index(archive)._prefetched, {})
            self.assertEqual(archive.read("record000"), self.records["record000"])
            self.assertIsNone(
                _index(archive).in_memory(_index(archive).records["record000"])
            )  # (tail: last block only)
            self.assertEqual(len(RemoteFileSystem.all_requests), 1)
        finally:
            RemoteFileSystem.all_requests = None

    def test_open_async_local(self):
        """Local archives are opened synchronously on a worker thread (positional reads)"""
        archive = asyncio.run(IndexedTarArchive.open_async(self.path, index_tail_read_size=None))
        self.assertFalse(archive.is_remote)
        with mock.patch("os.pread", side_effect=os.pread) as pread:
            self._assert_records(archive)
        self.assertGreater(pread.call_count, 0)

    def test_open_async_errors(self):
        with self.assertRaises(FileNotFoundError):
            asyncio.run(IndexedTarArchive.open_async(UPath(f"{RemoteFileSystem.protocol}://{self._tmp.name}/x.itar")))
        with self.assertRaises(FileNotFoundError):
            asyncio.run(IndexedTarArchive.open_async(os.path.join(self._tmp.name, "x.itar")))

    def test_errors(self):
        with self.assertRaises(FileNotFoundError):
            IndexedTarArchive(UPath(f"{RemoteFileSystem.protocol}://{self._tmp.name}/missing.itar"))
        not_indexed = os.path.join(self._tmp.name, "plain.tar")
        with tarfile.open(not_indexed, "w") as tar:
            info = tarfile.TarInfo("a")
            info.size = 3
            tar.addfile(info, fileobj=io.BytesIO(b"abc"))
        with self.assertRaisesRegex(ValueError, "invalid index header"):
            IndexedTarArchive(UPath(f"{RemoteFileSystem.protocol}://{not_indexed}"))
        tiny = os.path.join(self._tmp.name, "tiny.itar")
        with open(tiny, "wb") as f:
            f.write(b"itar")
        with self.assertRaisesRegex(ValueError, "invalid index header"):
            IndexedTarArchive(UPath(f"{RemoteFileSystem.protocol}://{tiny}"))


class TestMscVersionCheck(unittest.TestCase):
    """Remote archives of multi-storage-client filesystems require multi-storage-client >= 1.4.0 (earlier versions
    ignore the byte ranges of range requests and read whole archives), checked before any request"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")
        with IndexedTarArchive(self.path, mode="w") as archive:
            archive["a"] = b"payload"
        RemoteFileSystem.all_requests = []

    def tearDown(self):
        RemoteFileSystem.all_requests = None
        self._tmp.cleanup()

    def _open(
        self,
        version: Optional[str],
        protocol: Union[str, Tuple[str, ...]] = MscRemoteFileSystem.protocol,
        use_async: bool = False,
    ):
        side_effect = importlib.metadata.PackageNotFoundError("multi-storage-client") if version is None else None
        with mock.patch.object(itar, "_msc_version", return_value=version, side_effect=side_effect):
            upath = UPath(f"{protocol}://{self.path}")
            if use_async:
                return asyncio.run(IndexedTarArchive.open_async(upath))
            return IndexedTarArchive(upath)

    @parameterized.parameterized.expand(
        [
            (version, use_async)
            for version in ("1.1.0", "1.2.0", "1.3.0", "1.3.9", "0.50.0", None)
            for use_async in (False, True)
        ]
    )
    def test_unsupported_versions_raise_before_any_request(self, version: Optional[str], use_async: bool):
        with self.assertRaisesRegex(RuntimeError, r"multi-storage-client>=1\.4\.0") as context:
            self._open(version, use_async=use_async)
        self.assertIn(f"multi-storage-client {version or 'unknown'} ", str(context.exception))
        self.assertEqual(RemoteFileSystem.all_requests, [])

    @parameterized.parameterized.expand(
        [
            (version, use_async)
            for version in ("1.4.0", "1.4", "1.10.0", "2.0.0", "1.4.1rc1")
            for use_async in (False, True)
        ]
    )
    def test_supported_versions(self, version: str, use_async: bool):
        archive = self._open(version, use_async=use_async)
        self.assertTrue(archive.is_remote)
        self.assertEqual(archive.read("a"), b"payload")
        self.assertEqual(RemoteFileSystem.all_requests, [("cat", "store.itar")])  # (single suffix range request)

    def test_other_filesystems_are_not_checked(self):
        archive = self._open("1.1.0", protocol=RemoteFileSystem.protocol)
        self.assertEqual(archive.read("a"), b"payload")


#: Buffer types filesystems may return for range requests and file object reads (other than the ``bytes`` of the fsspec
#: API): e.g., native clients return buffer-protocol objects that aren't ``bytes``
PAYLOAD_TYPES = [bytes, bytearray, memoryview, ReadOnlyBuffer]


@parameterized.parameterized_class(
    ("payload_type",),
    [(payload_type,) for payload_type in PAYLOAD_TYPES],
    class_name_func=lambda cls, _, params: f"{cls.__name__}_{params['payload_type'].__name__}",
)
class TestRemotePayloadTypes(unittest.TestCase):
    """Reads of remote archives return ``bytes`` whatever buffer type their filesystem returns for range requests and
    file object reads (e.g. buffer-protocol objects of native clients), for records of the tail read, prefetched
    records and records read from the source"""

    payload_type: Callable[[bytes], Buffer]

    #: The tail read when opening: it holds the small record, not the others (checked in setUp)
    TAIL_READ_SIZE = 16384

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")
        rng = np.random.default_rng(0)
        # (the consolidated metadata record is prefetched when opening asynchronously, the small record lies within
        # the tail read, the large one outside of it)
        self.records = {
            V2_CONSOLIDATED_METADATA_KEY: rng.bytes(19920),
            "large": rng.bytes(300000),
            "small": rng.bytes(16),
        }
        with IndexedTarArchive(self.path, mode="w") as archive:
            for key, value in self.records.items():
                archive[key] = value
        index = _index(IndexedTarArchive(self.path, index_tail_read_size=self.TAIL_READ_SIZE))
        in_tail = {key for key, record in index.records.items() if index.in_memory(record) is not None}
        self.assertEqual(in_tail, {"small"})

    def tearDown(self):
        self._tmp.cleanup()

    def _assert_records(self, values: Dict[str, bytes]) -> None:
        for key, value in values.items():
            self.assertIs(type(value), bytes, key)
            self.assertEqual(value, self.records[key], key)

    @parameterized.parameterized.expand([(range_reads,) for range_reads in (False, True)])
    def test_reads(self, range_reads: bool):
        upath = UPath(f"{RemoteFileSystem.protocol}://{self.path}", payload_type=self.payload_type)
        archive = IndexedTarArchive(upath, index_tail_read_size=self.TAIL_READ_SIZE, remote_range_reads=range_reads)
        self._assert_records({key: archive.read(key) for key in self.records})

    @parameterized.parameterized.expand([(range_reads,) for range_reads in (False, True)])
    def test_async_reads(self, range_reads: bool):
        upath = UPath(f"{RemoteFileSystem.protocol}://{self.path}", payload_type=self.payload_type)

        async def read() -> Dict[str, bytes]:
            archive = await IndexedTarArchive.open_async(
                upath,
                index_tail_read_size=self.TAIL_READ_SIZE,
                remote_range_reads=range_reads,
                prefetch_keys=[V2_CONSOLIDATED_METADATA_KEY],
            )
            # (the prefetched record read both ways: synchronously, then from the source asynchronously)
            values = {V2_CONSOLIDATED_METADATA_KEY: archive.read(V2_CONSOLIDATED_METADATA_KEY)}
            values.update({key: await archive.read_async(key) for key in self.records})
            return values

        self._assert_records(asyncio.run(read()))

    def test_reads_of_synchronous_filesystems(self):
        """Archives of synchronous filesystems load their index and read records via the file object"""
        archive = IndexedTarArchive(
            UPath(f"{SyncRemoteFileSystem.protocol}://{self.path}", payload_type=self.payload_type),
            index_tail_read_size=self.TAIL_READ_SIZE,
        )
        self.assertFalse(archive.is_remote)
        self._assert_records({key: archive.read(key) for key in self.records})


class TestAsBytes(unittest.TestCase):
    """``bytes`` are passed through without a copy, other buffers are copied"""

    def test_bytes_are_not_copied(self):
        data = b"payload"
        self.assertIs(itar.as_bytes(data), data)

    @parameterized.parameterized.expand(
        [(payload_type.__name__, payload_type) for payload_type in PAYLOAD_TYPES if payload_type is not bytes]
    )
    def test_buffers_are_copied_to_bytes(self, _: str, payload_type: Callable[[bytes], Buffer]):
        value = itar.as_bytes(payload_type(b"payload"))
        self.assertIs(type(value), bytes)
        self.assertEqual(value, b"payload")


@parameterized.parameterized_class(("zarr_format",), [(zarr_format,) for zarr_format in ZARR_FORMATS])
class TestNodes(unittest.TestCase):
    """Typed node API"""

    zarr_format: ZarrFormat

    def setUp(self):
        _require(self, self.zarr_format)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = ZarrStoreAdapter.directory(self._tmp.name).create_root_group(
            {"s": "x", "i": 3, "b": True, "l": [1], "d": {"k": 1}}, zarr_format=self.zarr_format
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_typed_attributes(self):
        self.assertEqual(self.root.attr_str("s"), "x")
        self.assertEqual(self.root.attr_int("i"), 3)
        self.assertEqual(self.root.attr_list("l"), [1])
        self.assertEqual(self.root.attr_dict("d"), {"k": 1})
        with self.assertRaises(TypeError):
            self.root.attr_int("b")  # (booleans aren't integers)
        with self.assertRaises(TypeError):
            self.root.attr_str("i")
        with self.assertRaises(KeyError):
            self.root.attr_str("missing")

        self.root.update_attrs({"i": 4, "new": None})
        self.assertEqual(self.root.attrs, {"s": "x", "i": 4, "b": True, "l": [1], "d": {"k": 1}, "new": None})

    def test_float_and_bool_attributes(self):
        """Floats are read from JSON numbers (floats and integers, not booleans), booleans only from booleans"""
        self.root.update_attrs({"f": 2.5, "zero": 0})
        self.assertEqual(self.root.attr_float("f"), 2.5)
        self.assertEqual(self.root.attr_float("i"), 3.0)
        self.assertIs(type(self.root.attr_float("i")), float)
        self.assertIs(self.root.attr_bool("b"), True)
        for name, getter in (("b", self.root.attr_float), ("s", self.root.attr_float), ("zero", self.root.attr_bool)):
            with self.subTest(name), self.assertRaises(TypeError):
                getter(name)
        for getter in (self.root.attr_float, self.root.attr_bool):
            with self.assertRaises(KeyError):
                getter("missing")

    def test_attributes_of_abstract_collections(self):
        """Attribute values of any mappings / sequences are written (and read back) as plain dicts / lists"""

        class CustomMapping(Mapping[str, JsonLike]):
            def __init__(self, **items: JsonLike) -> None:
                self._items = items

            def __getitem__(self, key: str) -> JsonLike:
                return self._items[key]

            def __iter__(self) -> Iterator[str]:
                return iter(self._items)

            def __len__(self) -> int:
                return len(self._items)

        ints: List[int] = [1, 2]
        attributes: Dict[str, JsonLike] = {
            "tuple": (1, ("nested", 2.5)),
            "proxy": types.MappingProxyType({"k": (True, None), "m": CustomMapping(x=(1,))}),
            "custom": CustomMapping(a=types.MappingProxyType({"b": [()]})),
            "ints": ints,
        }
        expected: JsonDocument = {
            "tuple": [1, ["nested", 2.5]],
            "proxy": {"k": [True, None], "m": {"x": [1]}},
            "custom": {"a": {"b": [[]]}},
            "ints": [1, 2],
        }

        def plain(value: Any) -> bool:
            """True for values of plain JSON types only (as read from JSON, e.g., no tuples or other mappings)"""
            if isinstance(value, (dict, list)):
                return type(value) in (dict, list) and all(
                    map(plain, value.values() if isinstance(value, dict) else value)
                )
            return value is None or type(value) in (str, int, float, bool)

        def check(attrs: JsonDocument, reference: JsonDocument) -> None:
            self.assertEqual(attrs, reference)  # (tuples compare unequal to lists)
            self.assertTrue(plain(attrs), attrs)

        check(to_json_document(attributes), expected)
        self.assertEqual(to_json(b"ab"), b"ab")  # (bytes aren't JSON values, writing them fails)

        group = self.root.create_group("g", attributes=attributes)
        array = self.root.create_array("a", np.arange(2), attributes=attributes)
        check(group.attrs, expected)
        check(array.attrs, expected)
        group.update_attrs({"tuple": (3,), "added": types.MappingProxyType({"t": ("x",)})})
        check(group.attrs, {**expected, "tuple": [3], "added": {"t": ["x"]}})

        assert (store := self.root.store) is not None
        store.consolidate()
        reopened = store.open_root_group()
        check(reopened.group("g").attrs, {**expected, "tuple": [3], "added": {"t": ["x"]}})
        check(reopened.array("a").attrs, expected)

        root = ZarrStoreAdapter.directory(os.path.join(self._tmp.name, "other")).create_root_group(
            attributes, zarr_format=self.zarr_format
        )
        check(root.attrs, expected)

    def test_arrays(self):
        array = self.root.create_array("a", [1.5, 2.5], dtype=np.float32, attributes={"unit": "m"})
        self.assertEqual((array.shape, array.dtype, array.attrs), ((2,), np.dtype(np.float32), {"unit": "m"}))
        self.assertEqual(array.compression, nodes.BloscCompression())
        np.testing.assert_array_equal(array.read((slice(1, 2),)), [2.5])
        self.assertEqual(array.read((0,)).shape, ())  # 0-d arrays for scalar selections

        self.assertIsNone(self.root.create_array("u", np.arange(3), compression=None).compression)
        self.assertEqual(self.root.create_array("c", np.zeros((10, 0)), chunks=(4, 0)).zarr.chunks, (4, 1))
        # (zero-sized chunk dimensions are clamped to 1, also of single chunks)
        self.assertEqual(self.root.create_array("s", np.zeros((0, 3))).zarr.chunks, (1, 3))
        self.assertEqual(self.root.create_array("s0", np.zeros((0, 3))).read().shape, (0, 3))
        self.assertEqual(self.root.create_array("auto", np.zeros(4096), chunks="auto").zarr.chunks, (4096,))
        with self.assertRaises(TypeError):
            array.read_bytes()

    def test_array_properties(self):
        array = self.root.create_array("a", np.zeros((5, 3), dtype=np.int16), chunks=(2, 3))
        self.assertEqual((array.ndim, array.chunks), (2, (2, 3)))
        self.assertEqual(self.root.create_array("s", np.float32(1.5)).ndim, 0)
        self.assertIs(array.store, self.root.store)
        self.assertIsNotNone(array.store)
        self.assertIs(self.root.array("a").store, self.root.store)
        self.assertIs(cast(nodes.Array, self.root["a"]).store, self.root.store)

        fill_value = array.fill_value
        self.assertEqual((fill_value, type(fill_value)), (0, np.int16))
        empty = self.root.create_empty_array("e", shape=(4,), dtype=np.float32, chunks=(2,), fill_value=np.nan)
        self.assertEqual(type(empty.fill_value), np.float32)
        self.assertTrue(np.isnan(cast(np.float32, empty.fill_value)))
        empty = self.root.create_empty_array("u", shape=(2,), dtype="<U3", chunks=(2,), fill_value="ab")
        self.assertEqual((empty.fill_value, type(empty.fill_value)), ("ab", np.str_))

        assert (store := self.root.store) is not None
        store.consolidate()
        reopened = store.open_root_group().array("a")
        self.assertEqual((reopened.ndim, reopened.chunks, reopened.fill_value), (2, (2, 3), 0))
        self.assertIs(reopened.store, store)

    def test_bytes_arrays(self):
        for data in (b"\x89PNG\x00binary", b"", b"\x00"):
            array = self.root.create_bytes_array(f"blob{len(data)}", data, attributes={"format": "png"})
            self.assertEqual(array.zarr_format, self.zarr_format)
            self.assertEqual(array.read_bytes(), data.rstrip(b"\x00") if self.zarr_format == 2 else data)
            self.assertEqual(array.attrs, {"format": "png"})
            self.assertIsNone(array.compression)
            # (zarr format v2: empty bytes of the fixed-length bytes dtype, v3: zero of uint8)
            fill_value = array.fill_value
            if self.zarr_format == 2:
                self.assertEqual((fill_value, type(fill_value)), (b"", np.bytes_))
            else:
                self.assertEqual((fill_value, type(fill_value)), (0, np.uint8))
        # (zarr format v2: fixed-length bytes, as ncore <= 19.8, which strip trailing NUL bytes)
        self.assertEqual(self.root.array("blob11").dtype, np.dtype("S11") if self.zarr_format == 2 else np.uint8)

    @parameterized.parameterized.expand(
        [(None,), (nodes.BloscCompression(),), (nodes.BloscCompression("zstd", 3, "shuffle", 256),)]
    )
    def test_compression(self, compression: Optional[nodes.BloscCompression]):
        array = self.root.create_array("a", np.arange(1000, dtype=np.int32), compression=compression)
        self.assertEqual(array.compression, compression)
        np.testing.assert_array_equal(array.read(), np.arange(1000))

    def test_require_group_attributes(self):
        """Attributes of required groups are written if the group is created only"""
        created = self.root.require_group("g", attributes={"a": 1})
        self.assertEqual(created.attrs, {"a": 1})
        self.assertEqual(self.root.require_group("g", attributes={"a": 2, "b": 3}).attrs, {"a": 1})
        self.assertEqual(self.root.require_group("h").attrs, {})
        self.assertEqual(self.root.require_group("h", attributes={"c": 1}).attrs, {})

    def test_member_listings_are_ordered_by_name(self):
        for name in ("c", "a", "b"):
            self.root.create_group(f"g{name}")
            self.root.create_array(f"x{name}", np.arange(2))
        expected = ["ga", "gb", "gc", "xa", "xb", "xc"]
        assert (store := self.root.store) is not None
        store.consolidate()
        for consolidated in (True, False):
            root = store.open_root_group(consolidated=consolidated)
            with self.subTest(consolidated=consolidated):
                self.assertEqual(root.keys(), expected)
                self.assertEqual(list(root), expected)
                self.assertEqual([name for name, _ in root.items()], expected)
                self.assertEqual([name for name, _ in root.groups()], expected[:3])
                self.assertEqual([name for name, _ in root.arrays()], expected[3:])
                self.assertTrue(all(isinstance(array, nodes.Array) for _, array in root.arrays()))
                self.assertEqual([array.path for _, array in root.arrays()], expected[3:])
                self.assertIs(next(root.arrays())[1].store, store)
        self.assertFalse(hasattr(self.root, "members"))

    def test_keyword_only_group_construction(self):
        with self.assertRaisesRegex(TypeError, "positional argument"):
            cast(Any, nodes.Group)(self.root.zarr, nodes.NodeCache())
        group = nodes.Group(self.root.zarr, cache=(cache := nodes.NodeCache()), store=self.root.store)
        self.assertIs(group.cache, cache)
        self.assertIs(group.store, self.root.store)

    def test_created_groups_share_the_cache_and_store(self):
        root = self.root.with_cache(cache := nodes.NodeCache())
        for group in (
            root.create_group("a"),
            root.require_group("a"),
            root.require_group("b"),
            root.require_group("c", attributes={"x": 1}),
            root.group("a"),
        ):
            with self.subTest(group.path):
                self.assertIs(group.cache, cache)
                self.assertIs(group.store, self.root.store)
        self.assertIsNotNone(self.root.store)

    def test_groups(self):
        self.root.create_group("b")
        self.root.create_group("a").create_group("nested")
        self.assertEqual([name for name, _ in self.root.groups()], ["a", "b"])
        self.assertEqual(self.root.require_group("a").group("nested").path, "a/nested")
        self.assertEqual(self.root.group("a/nested").path, "a/nested")
        with self.assertRaises(Exception):
            self.root.create_group("a")

    def test_nodes(self):
        """Members of unknown kind (groups or arrays)"""
        self.root.create_group("g").create_array("a", np.arange(3))
        assert isinstance(group := self.root.node("g"), nodes.Group)
        self.assertEqual(group.path, "g")
        assert isinstance(array := self.root.node("g/a"), nodes.Array)
        np.testing.assert_array_equal(array.read(), np.arange(3))
        with self.assertRaises(KeyError):
            self.root.node("g/missing")

    def test_zarr_python_style_read_access(self):
        """Members via indexing, get, iteration, len, keys and items (as zarr-python groups)"""
        group = self.root.create_group("g")
        group.create_group("b").create_group("nested")
        group.create_array("a", np.arange(3))
        empty = group.create_group("empty")

        assert isinstance(nested := self.root["g/b/nested"], nodes.Group)
        self.assertEqual(nested.path, "g/b/nested")
        assert isinstance(array := group["a"], nodes.Array)
        np.testing.assert_array_equal(array.read(), np.arange(3))
        with self.assertRaises(KeyError):
            group["missing"]
        with self.assertRaises(KeyError):
            self.root["g/b/missing"]

        assert isinstance(member := group.get("b"), nodes.Group)
        self.assertEqual(member.path, "g/b")
        self.assertIsInstance(self.root.get("g/a"), nodes.Array)
        self.assertIsNone(group.get("missing"))
        self.assertIsNone(self.root.get("g/b/missing"))

        self.assertEqual(list(group), ["a", "b", "empty"])
        self.assertEqual(group.keys(), ["a", "b", "empty"])
        self.assertEqual(len(group), 3)
        self.assertEqual(len(self.root), 1)
        self.assertEqual((len(empty), list(empty), empty.keys(), list(empty.items())), (0, [], [], []))
        self.assertFalse(empty)  # (empty groups are falsy, as zarr-python groups)
        self.assertTrue(group)

        items = dict(group.items())
        self.assertEqual(list(items), ["a", "b", "empty"])
        self.assertIsInstance(items["a"], nodes.Array)
        self.assertIsInstance(items["b"], nodes.Group)
        self.assertEqual((items["a"].path, items["b"].path), ("g/a", "g/b"))

        # (groups are not mappings: they compare by identity)
        self.assertNotEqual(self.root.group("g/empty"), empty)

    def test_membership_checks_do_not_list_members(self):
        """Membership checks look up the name only (listing members opens all of them with zarr-python 3), in
        consolidated and unconsolidated hierarchies"""
        group = self.root.create_group("g")
        group.create_group("b").create_array("nested", np.arange(2))
        group.create_array("a", np.arange(3))
        assert (store := self.root.store) is not None
        store.consolidate()
        for consolidated in (True, False):
            group = store.open_root_group(consolidated=consolidated).group("g")
            listing = mock.patch.object(nodes._backend, "member_names", side_effect=AssertionError("members listed"))
            with self.subTest(consolidated=consolidated), listing:
                self.assertEqual([name in group for name in ("a", "b", "missing")], [True, True, False])
                self.assertEqual(["nested" in group.group("b"), "a" in group.group("b")], [True, False])

    def test_names(self):
        """Node names as zarr-python names them (paths with a leading slash)"""
        self.assertEqual((self.root.path, self.root.name), ("", "/"))
        nested = self.root.create_group("a").create_group("b")
        self.assertEqual((nested.path, nested.name), ("a/b", "/a/b"))
        self.assertEqual(self.root.group("a/b").name, "/a/b")
        array = nested.create_array("c", np.arange(2))
        self.assertEqual(array.name, "/a/b/c")
        self.assertEqual(self.root["a/b/c"].name, "/a/b/c")


class TestNodeCache(unittest.TestCase):
    """Node caches of groups (disabled / unbounded / least recently used)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        path = os.path.join(self._tmp.name, "store.itar")
        with IndexedTarZarrStore(path, mode="w") as store:
            sub = store.create_root_group({}).create_group("g")
            for i in range(8):
                sub.create_array(f"a{i}", np.full(3, i))
            store.consolidate()
        self.root = IndexedTarZarrStore(path).open_root_group()

    def tearDown(self):
        self._tmp.cleanup()

    def test_uncached(self):
        self.assertIsNone(self.root.cache)
        self.assertIsNot(self.root.array("g/a1").zarr, self.root.array("g/a1").zarr)

    def test_unbounded(self):
        root = self.root.with_cache(cache := nodes.NodeCache())
        for i in range(8):
            np.testing.assert_array_equal(root.array(f"g/a{i}").read(), [i] * 3)
        self.assertEqual(len(cache), 8)
        self.assertIs(root.array("g/a3").zarr, root.array("g/a3").zarr)

    def test_member_groups_share_the_cache(self):
        root = self.root.with_cache(cache := nodes.NodeCache())
        group = root.group("g")
        self.assertIs(group.cache, cache)
        node = root.node("g")
        assert isinstance(node, nodes.Group)
        self.assertIs(node.cache, cache)
        self.assertIs(cast(nodes.Array, root.node("g/a2")).zarr, root.array("g/a2").zarr)
        self.assertIs(group.array("a3").zarr, root.array("g/a3").zarr)
        self.assertIs(next(root.groups())[1].cache, cache)
        self.assertEqual(cache.keys(), ["g", "g/a2", "g/a3"])

    def test_zarr_python_style_access_uses_the_cache(self):
        root = self.root.with_cache(cache := nodes.NodeCache())
        assert isinstance(group := root["g"], nodes.Group)
        self.assertIs(group.cache, cache)
        self.assertIs(cast(nodes.Array, root["g/a1"]).zarr, cast(nodes.Array, group.get("a1")).zarr)
        self.assertIsNone(group.get("missing"))
        members = dict(group.items())
        self.assertIs(cast(nodes.Array, members["a2"]).zarr, root.array("g/a2").zarr)
        self.assertEqual(sorted(cache.keys()), ["g"] + [f"g/a{i}" for i in range(8)])

    def test_least_recently_used(self):
        root = self.root.with_cache(cache := nodes.NodeCache(max_entries=3))
        a0 = root.array("g/a0").zarr
        root.array("g/a1")
        root.array("g/a2")
        self.assertIs(root.array("g/a0").zarr, a0)  # (a1 is the least recently used node now)
        root.array("g/a3")
        self.assertEqual(cache.keys(), ["g/a2", "g/a0", "g/a3"])
        for i in range(8):  # evicted nodes are re-opened
            np.testing.assert_array_equal(root.array(f"g/a{i}").read(), [i] * 3)
        self.assertEqual(len(cache), 3)

    def test_missing_nodes_are_not_cached(self):
        root = self.root.with_cache(cache := nodes.NodeCache())
        with self.assertRaises(KeyError):
            root.array("g/missing")
        self.assertEqual(len(cache), 0)

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            nodes.NodeCache(max_entries=0)


class TestZeroCopyReads(unittest.TestCase):
    """Read results are read-only, arrays stored as a single uncompressed chunk are read as views of their records"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, zarr_format: ZarrFormat) -> None:
        with IndexedTarZarrStore(self.path, mode="w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            root.create_bytes_array("blob", b"\x89PNG\x00data")
            root.create_array("single", np.arange(6, dtype=np.float32).reshape(2, 3), compression=None)
            root.create_array("compressed", np.arange(6, dtype=np.float32).reshape(2, 3))
            root.create_array("chunked", np.arange(6, dtype=np.float32), chunks=(4,), compression=None)
            store.consolidate()

    def _reads(self, root: nodes.Group) -> Dict[str, Tuple[Any, Dict[str, bytes]]]:
        """Read results, and the records read for them"""
        out: Dict[str, Tuple[Any, Dict[str, bytes]]] = {}
        getitem = IndexedTarArchive.read
        for name, read in [
            ("blob_bytes", lambda: root.array("blob").read_bytes()),
            ("blob", lambda: root.array("blob").read()),
            ("single", lambda: root.array("single").read()),
            ("single_row", lambda: root.array("single").read((1,))),
            ("compressed", lambda: root.array("compressed").read()),
            ("chunked", lambda: root.array("chunked").read()),
        ]:
            reads: Dict[str, bytes] = {}

            def recording_getitem(archive: IndexedTarArchive, key: str, reads: Dict[str, bytes] = reads) -> bytes:
                reads[key] = value = getitem(archive, key)
                return value

            with mock.patch.object(IndexedTarArchive, "read", autospec=True, side_effect=recording_getitem):
                out[name] = read(), reads
        return out

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in nodes.SUPPORTED_ZARR_FORMATS])
    def test_reads(self, zarr_format: ZarrFormat):
        self._write(zarr_format)
        reads = self._reads(IndexedTarZarrStore(self.path).open_root_group())

        def record(name: str) -> bytes:
            (value,) = [v for k, v in reads[name][1].items() if not k.endswith((".zarray", ".zattrs", "zarr.json"))]
            return value

        # read_bytes: the chunk record of the blob
        blob, _ = reads["blob_bytes"]
        self.assertEqual(blob, b"\x89PNG\x00data")
        self.assertIs(blob, record("blob_bytes"))

        # complete reads of single uncompressed chunks: read-only views of their records
        for name in ("blob", "single"):
            array, _ = reads[name]
            base = array
            while isinstance(base, np.ndarray):
                base = base.base
            self.assertIs(base, record(name), name)
        np.testing.assert_array_equal(reads["single"][0], np.arange(6, dtype=np.float32).reshape(2, 3))

        # all results are read-only arrays, also of partial reads, compressed and multi-chunk arrays
        for name, (value, _) in reads.items():
            if name != "blob_bytes":
                self.assertIsInstance(value, np.ndarray, name)
                self.assertFalse(value.flags.writeable, name)
        np.testing.assert_array_equal(reads["single_row"][0], [3, 4, 5])
        np.testing.assert_array_equal(reads["chunked"][0], np.arange(6, dtype=np.float32))

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in nodes.SUPPORTED_ZARR_FORMATS])
    def test_missing_single_chunks_read_as_fill_value(self, zarr_format: ZarrFormat):
        """(chunks equal to the fill value aren't stored by default by other zarr writers)"""
        self._write(zarr_format)
        source = IndexedTarArchive(self.path)
        copy_path = os.path.join(self._tmp.name, "copy.itar")
        with IndexedTarArchive(copy_path, mode="w") as copy:
            for key in source.keys():
                if not key.startswith("single/") or key.endswith((".zarray", ".zattrs", "zarr.json")):
                    copy[key] = source[key]
        array = IndexedTarZarrStore(copy_path).open_root_group().array("single").read()
        np.testing.assert_array_equal(array, np.zeros((2, 3), dtype=np.float32))
        self.assertFalse(array.flags.writeable)


#: Arrays of :class:`TestReadOut` (data, chunks, compression) and the selections read from them, by layout
_READ_OUT_LAYOUTS: Dict[str, Tuple[np.ndarray, Tuple[int, ...], bool, Any]] = {
    "multi_chunk_blosc": (np.arange(24, dtype=np.float32).reshape(6, 4), (2, 4), True, Ellipsis),
    "single_chunk_raw": (np.arange(15, dtype=np.uint8).reshape(5, 3), (5, 3), False, Ellipsis),
    "partial_selection": (np.arange(24, dtype=np.float32).reshape(6, 4), (4, 4), True, (slice(1, 5), 2)),
    "scalar": (np.arange(24, dtype=np.int64).reshape(6, 4), (2, 4), True, (3, 1)),
}


class TestReadOut(unittest.TestCase):
    """Reads into preallocated output arrays (``out``)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _array(self, store_type: str, zarr_format: ZarrFormat, layout: str) -> Tuple[nodes.Array, Any]:
        """The array of a layout (written to and opened from a store of the given type), and its selection"""
        _require(self, zarr_format)
        data, chunks, compressed, selection = _READ_OUT_LAYOUTS[layout]
        if store_type == "itar":
            path = os.path.join(self._tmp.name, "store.itar")
            writer: Store = IndexedTarZarrStore(path, mode="w")
        else:
            path = os.path.join(self._tmp.name, "store.zarr")
            writer = ZarrStoreAdapter.directory(path)
        with writer:
            root = writer.create_root_group({}, zarr_format=zarr_format)
            root.create_array("a", data, chunks=chunks, compression=nodes.BloscCompression() if compressed else None)
            writer.consolidate()
        reader = IndexedTarZarrStore(path) if store_type == "itar" else ZarrStoreAdapter.directory(path)
        return reader.open_root_group().array("a"), selection

    def _direct_reads(self, direct: bool) -> Any:
        """zarr-python 3: direct reads, or reads via zarr-python's codec pipeline"""
        if not direct and not ZARR_PYTHON_3:
            self.skipTest("reads via zarr-python's codec pipeline (zarr-python 3)")
        return mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if direct else "0"})

    _CASES = [
        (store_type, zarr_format, layout, direct)
        for store_type in ("itar", "directory")
        for zarr_format in ZARR_FORMATS
        for layout in _READ_OUT_LAYOUTS
        for direct in (True, False)
    ]

    @parameterized.parameterized.expand(_CASES)
    def test_read_into_out_matches_read(self, store_type: str, zarr_format: ZarrFormat, layout: str, direct: bool):
        array, selection = self._array(store_type, zarr_format, layout)
        with self._direct_reads(direct):
            expected = array.read(selection)
            out = np.empty(expected.shape, dtype=array.dtype)
            result = array.read(selection, out=out)
        self.assertIs(result, out)
        self.assertTrue(out.flags.writeable)
        np.testing.assert_array_equal(out, expected)

    @parameterized.parameterized.expand(_CASES)
    def test_read_async_into_out_matches_read(
        self, store_type: str, zarr_format: ZarrFormat, layout: str, direct: bool
    ):
        array, selection = self._array(store_type, zarr_format, layout)
        with self._direct_reads(direct):
            expected = array.read(selection)
            out = np.empty(expected.shape, dtype=array.dtype)
            result = asyncio.run(array.read_async(selection, out=out))
            self.assertIs(result, out)
            self.assertTrue(out.flags.writeable)
            np.testing.assert_array_equal(out, expected)
            if ZARR_PYTHON_3:  # (the loop of the calling thread)
                out = np.empty(expected.shape, dtype=array.dtype)
                self.assertIs(run(array.read_async(selection, out=out)), out)
                np.testing.assert_array_equal(out, expected)

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_read_out_returns_subclasses_of_ndarray(self, store_type: str, zarr_format: ZarrFormat):
        """Output arrays are returned themselves, also instances of subclasses of numpy arrays (e.g., memory maps)"""
        array, selection = self._array(store_type, zarr_format, "multi_chunk_blosc")
        expected = array.read(selection)
        path = os.path.join(self._tmp.name, "out.npy")
        out = np.memmap(path, dtype=array.dtype, mode="w+", shape=expected.shape)
        self.assertIs(array.read(selection, out=out), out)
        np.testing.assert_array_equal(out, expected)
        out[...] = 0
        self.assertIs(asyncio.run(array.read_async(selection, out=out)), out)
        np.testing.assert_array_equal(out, expected)
        del out

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, direct)
            for store_type in ("itar", "directory")
            for zarr_format in ZARR_FORMATS
            for direct in (True, False)
        ]
    )
    def test_read_out_of_0d_arrays(self, store_type: str, zarr_format: ZarrFormat, direct: bool):
        """Reads of 0-dimensional arrays (numeric arrays, and blobs of zarr format v2) into 0-dimensional outputs"""
        _require(self, zarr_format)
        path = os.path.join(self._tmp.name, "store.itar" if store_type == "itar" else "store.zarr")
        writer: Store = (
            IndexedTarZarrStore(path, mode="w") if store_type == "itar" else ZarrStoreAdapter.directory(path)
        )
        with writer:
            root = writer.create_root_group({}, zarr_format=zarr_format)
            root.create_array("number", np.float32(3.5))
            root.create_bytes_array("blob", b"abc\x00def")
            writer.consolidate()
        reader = IndexedTarZarrStore(path) if store_type == "itar" else ZarrStoreAdapter.directory(path)
        root = reader.open_root_group()
        names = ["number", "blob"] if zarr_format == 2 else ["number"]  # (blobs of zarr format v3 are 1-dimensional)
        with self._direct_reads(direct):
            for name in names:
                array = root.array(name)
                self.assertEqual(array.shape, (), name)
                expected = array.read()
                out = np.empty((), dtype=array.dtype)
                self.assertIs(array.read(out=out), out)
                np.testing.assert_array_equal(out, expected)
                out = np.empty((), dtype=array.dtype)
                self.assertIs(asyncio.run(array.read_async(out=out)), out)
                np.testing.assert_array_equal(out, expected)
        if zarr_format == 2:
            self.assertEqual(out.item(), b"abc\x00def")

    @parameterized.parameterized.expand(
        [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]
    )
    def test_read_out_of_single_raw_chunk_copies(self, store_type: str, zarr_format: ZarrFormat):
        """Reads of arrays stored as a single uncompressed chunk copy the chunk into ``out`` (no view of the record)"""
        array, _ = self._array(store_type, zarr_format, "single_chunk_raw")
        expected = _READ_OUT_LAYOUTS["single_chunk_raw"][0]
        out = np.empty(array.shape, dtype=np.uint8)
        self.assertIs(array.read(out=out), out)
        out[...] = 0
        np.testing.assert_array_equal(array.read(), expected)
        out = np.empty(array.shape, dtype=np.uint8)
        self.assertIs(asyncio.run(array.read_async(out=out)), out)
        out[...] = 0
        np.testing.assert_array_equal(array.read(), expected)

    @parameterized.parameterized.expand(_CASES)
    def test_read_out_rejects_mismatched_out(self, store_type: str, zarr_format: ZarrFormat, layout: str, direct: bool):
        array, selection = self._array(store_type, zarr_format, layout)
        with self._direct_reads(direct):
            shape = array.read(selection).shape
            read_only = np.empty(shape, dtype=array.dtype)
            read_only.setflags(write=False)
            mismatched = [
                np.empty(shape + (1,), dtype=array.dtype),  # (wrong shape)
                np.empty(shape, dtype=np.float64 if array.dtype != np.float64 else np.float32),  # (wrong dtype)
                read_only,
            ]
            if shape:  # (not contiguous)
                mismatched.append(np.empty(shape[:-1] + (2 * shape[-1],), dtype=array.dtype)[..., ::2])
            for out in mismatched:
                with self.assertRaises(ValueError, msg=f"{out.shape} {out.dtype} {out.strides}"):
                    array.read(selection, out=out)
                with self.assertRaises(ValueError, msg=f"{out.shape} {out.dtype} {out.strides} (async)"):
                    asyncio.run(array.read_async(selection, out=out))


#: dtypes of the tests of records written by other APIs than :meth:`nodes.Group.create_array` (``|S``: zarr format v2)
_BYTE_IDENTITY_DTYPES = ("float32", "int32", "bool", "|S5")


def _byte_identity_data(shape: Tuple[int, ...], dtype: str) -> np.ndarray:
    """Random data of a dtype, whose rows 10 to 19 are zero (chunks of the fill value, which are stored as well)"""
    rng = np.random.default_rng(0)
    if dtype.startswith("|S"):
        x = rng.integers(ord("a"), ord("z"), size=shape + (5,), dtype=np.uint8).view("|S5")[..., 0]
    elif dtype == "bool":
        x = rng.random(shape) < 0.5
    elif dtype == "int32":
        x = rng.integers(-1000, 1000, size=shape, dtype=np.int32)
    else:
        x = rng.random(shape).astype(dtype)
    x[10:20] = np.zeros((), dtype=x.dtype)
    return x


class TestPartialWrites(unittest.TestCase):
    """Arrays created without data (``create_empty_array``), written in selections (``Array.write``)"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _path(self, store_type: str, name: str = "store") -> str:
        return os.path.join(self._tmp.name, f"{name}.itar" if store_type == "itar" else f"{name}.zarr")

    def _store(self, store_type: str, mode: str, name: str = "store") -> Store:
        if store_type == "itar":
            return IndexedTarZarrStore(self._path(store_type, name), mode="w" if mode == "w" else "r")
        return ZarrStoreAdapter.directory(self._path(store_type, name))

    def _records(self, store_type: str, name: str = "store") -> Dict[str, bytes]:
        """All records of a store (by key)"""
        path = self._path(store_type, name)
        if store_type == "itar":
            archive = IndexedTarArchive(path)
            return {key: archive[key] for key in archive.keys()}
        return {str(p.relative_to(path)): p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}

    @staticmethod
    def _chunk_key(zarr_format: ZarrFormat, path: str, coords: Tuple[int, ...]) -> str:
        """The record key of a chunk (default chunk key encodings of zarr format v2 and v3)"""
        if zarr_format == 2:
            return f"{path}/{'.'.join(map(str, coords))}"
        return f"{path}/c/{'/'.join(map(str, coords))}"

    def _create(
        self, store_type: str, zarr_format: ZarrFormat, write: Any, chunks: Tuple[int, ...] = (10, 3), **kwargs: Any
    ) -> None:
        """Creates the array ``a`` (25 x 3 float32, chunks of 10 x 3) and writes it with ``write(array)``"""
        _require(self, zarr_format)
        with self._store(store_type, "w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            write(root.create_empty_array("a", shape=(25, 3), dtype=np.float32, chunks=chunks, **kwargs))
            store.consolidate()

    def _read_root(self, store_type: str) -> nodes.Group:
        return self._store(store_type, "r").open_root_group()

    _CASES = [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]

    @parameterized.parameterized.expand(
        [(store_type, zarr_format, direct) for store_type, zarr_format in _CASES for direct in (True, False)]
    )
    def test_unwritten_chunks_are_not_stored(self, store_type: str, zarr_format: ZarrFormat, direct: bool):
        if not direct and not ZARR_PYTHON_3:
            self.skipTest("reads via zarr-python's codec pipeline (zarr-python 3)")
        rng = np.random.default_rng(0)
        a = rng.random((10, 3), dtype=np.float32)
        b = rng.random((5, 3), dtype=np.float32)

        def write(array: nodes.Array) -> None:
            array.write(slice(0, 10), a)
            array.write(slice(20, 25), b)

        self._create(store_type, zarr_format, write)
        keys = set(self._records(store_type))
        self.assertIn(self._chunk_key(zarr_format, "a", (0, 0)), keys)
        self.assertIn(self._chunk_key(zarr_format, "a", (2, 0)), keys)
        self.assertNotIn(self._chunk_key(zarr_format, "a", (1, 0)), keys)

        expected = np.concatenate([a, np.zeros((10, 3), dtype=np.float32), b])
        with mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if direct else "0"}):
            array = self._read_root(store_type).array("a")
            np.testing.assert_array_equal(array.read(), expected)
            np.testing.assert_array_equal(asyncio.run(array.read_async()), expected)
            np.testing.assert_array_equal(array.read((slice(8, 22), 1)), expected[8:22, 1])

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, dtype)
            for store_type, zarr_format in _CASES
            for dtype in _BYTE_IDENTITY_DTYPES
            if zarr_format == 2 or not dtype.startswith("|S")
        ]
    )
    def test_written_records_match_create_array(self, store_type: str, zarr_format: ZarrFormat, dtype: str):
        _require(self, zarr_format)
        x = _byte_identity_data((25, 3), dtype)
        compression = nodes.BloscCompression(cname="zstd", shuffle="shuffle")
        attributes = {"unit": "m"}

        def write(array: nodes.Array) -> None:
            for start in (20, 0, 10):  # (in any order)
                array.write((slice(start, start + 10), Ellipsis), x[start : start + 10])

        with self._store(store_type, "w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            write(
                root.create_empty_array(
                    "a",
                    shape=x.shape,
                    dtype=x.dtype,
                    chunks=(10, 3),
                    compression=compression,
                    attributes=attributes,
                )
            )
            store.consolidate()
        with self._store(store_type, "w", "reference") as store:
            store.create_root_group({}, zarr_format=zarr_format).create_array(
                "a", x, chunks=(10, 3), compression=compression, attributes=attributes
            )
            store.consolidate()

        records, reference = self._records(store_type), self._records(store_type, "reference")
        self.assertEqual(sorted(records), sorted(reference))
        self.assertIn(self._chunk_key(zarr_format, "a", (1, 0)), records)
        for key, value in reference.items():
            if key == V2_CONSOLIDATED_METADATA_KEY:  # (ordered by the record order of the stores)
                self.assertEqual(decode_cbor_xz(records[key]), decode_cbor_xz(value))
            elif key == V3_CONSOLIDATED_METADATA_KEY:
                self.assertEqual(decode_cbor_zlib(records[key]), decode_cbor_zlib(value))
            else:
                self.assertEqual(records[key], value, key)
        array = self._read_root(store_type).array("a")
        np.testing.assert_array_equal(array.read(), x)
        self.assertEqual((array.compression, array.attrs), (compression, attributes))

    @parameterized.parameterized.expand(_CASES)
    def test_chunks_of_fill_values_written_via_opened_arrays_are_stored(self, store_type: str, zarr_format: ZarrFormat):
        """Arrays opened from their group (with zarr-python's default configuration) store written chunks of the fill
        value too"""
        _require(self, zarr_format)
        with self._store(store_type, "w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            root.create_empty_array("a", shape=(25, 3), dtype=np.float32, chunks=(10, 3))
            root.array("a").write(slice(10, 20), np.zeros((10, 3)))
            store.consolidate()
        self.assertIn(self._chunk_key(zarr_format, "a", (1, 0)), self._records(store_type))

    @parameterized.parameterized.expand(
        [(store_type, zarr_format, direct) for store_type, zarr_format in _CASES for direct in (True, False)]
    )
    def test_fill_value_is_read_for_unwritten_chunks(self, store_type: str, zarr_format: ZarrFormat, direct: bool):
        if not direct and not ZARR_PYTHON_3:
            self.skipTest("reads via zarr-python's codec pipeline (zarr-python 3)")
        self._create(store_type, zarr_format, lambda array: None, fill_value=0.5)
        self.assertFalse([key for key in self._records(store_type) if key.startswith(("a/0", "a/1", "a/2", "a/c/"))])
        with mock.patch.dict(os.environ, {"NCORE_ZARR3_DIRECT_READS": "1" if direct else "0"}):
            array = self._read_root(store_type).array("a")
            np.testing.assert_array_equal(array.read(), np.full((25, 3), 0.5, dtype=np.float32))
            np.testing.assert_array_equal(asyncio.run(array.read_async()), np.full((25, 3), 0.5, dtype=np.float32))

    @parameterized.parameterized.expand(
        [(store_type, zarr_format, dtype) for store_type, zarr_format in _CASES for dtype in ("|S5", "<U3")]
    )
    def test_default_fill_value_of_strings_is_empty(self, store_type: str, zarr_format: ZarrFormat, dtype: str):
        _require(self, zarr_format)
        with self._store(store_type, "w") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            array = root.create_empty_array("a", shape=(5,), dtype=dtype, chunks=(2,))
            array.write(slice(0, 2), np.array(["ab", "cd"], dtype=dtype))
            store.consolidate()
        empty = np.zeros((), dtype=dtype)[()]
        self.assertEqual(empty, b"" if dtype.startswith("|S") else "")
        array = self._read_root(store_type).array("a")
        np.testing.assert_array_equal(array.read(), np.array(["ab", "cd", empty, empty, empty], dtype=dtype))

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_rewriting_a_chunk_of_an_archive_raises(self, zarr_format: ZarrFormat):
        def write(array: nodes.Array) -> None:
            array.write(slice(0, 5), np.ones((5, 3)))
            with self.assertRaises(ValueError) as raised:
                array.write(slice(5, 10), np.ones((5, 3)))
            key = self._chunk_key(zarr_format, "a", (0, 0))
            self.assertIsInstance(raised.exception, itar.RecordExistsError)
            self.assertEqual(cast(itar.RecordExistsError, raised.exception).key, key)
            self.assertIn(repr(key), str(raised.exception))
            self.assertIn("'a'", str(raised.exception))
            self.assertIsInstance(raised.exception.__cause__, itar.RecordExistsError)
            self.assertEqual(cast(itar.RecordExistsError, raised.exception.__cause__).key, key)

        self._create("itar", zarr_format, write)

    @parameterized.parameterized.expand(_CASES)
    def test_partial_chunk_writes_of_directories(self, store_type: str, zarr_format: ZarrFormat):
        """Directories allow rewriting chunks: partial chunk writes complete the chunk with its current data"""
        if store_type != "directory":
            self.skipTest("records of indexed tar archives are write-once")
        self._create(
            store_type,
            zarr_format,
            lambda array: (array.write(slice(0, 5), np.ones((5, 3))), array.write((slice(5, 10), 1), np.full(5, 2))),
        )
        expected = np.zeros((25, 3), dtype=np.float32)
        expected[:5] = 1
        expected[5:10, 1] = 2
        np.testing.assert_array_equal(self._read_root(store_type).array("a").read(), expected)

    #: (store type, zarr format, consolidated) of stores opened for reading
    _READING_CASES = [
        (store_type, zarr_format, consolidated) for store_type, zarr_format in _CASES for consolidated in (True, False)
    ]

    @parameterized.parameterized.expand(_READING_CASES)
    def test_write_to_store_opened_for_reading_raises(
        self, store_type: str, zarr_format: ZarrFormat, consolidated: bool
    ):
        self._create(store_type, zarr_format, lambda array: None)
        array = self._store(store_type, "r").open_root_group(consolidated=consolidated).array("a")
        with self.assertRaises(ValueError) as raised:
            array.write(slice(0, 10), np.ones((10, 3)))
        # (the same error with both zarr-python versions and all stores, raised before writing)
        self.assertEqual(type(raised.exception), ValueError)
        self.assertIn("'a' is opened for reading", str(raised.exception))
        self.assertNotIn(self._chunk_key(zarr_format, "a", (0, 0)), self._records(store_type))

    @parameterized.parameterized.expand(_READING_CASES)
    def test_create_empty_array_in_store_opened_for_reading_raises(
        self, store_type: str, zarr_format: ZarrFormat, consolidated: bool
    ):
        self._create(store_type, zarr_format, lambda array: None)
        root = self._store(store_type, "r").open_root_group(consolidated=consolidated)
        with self.assertRaises(ValueError) as raised:
            root.create_empty_array("b", shape=(5,), dtype=np.float32, chunks=(5,))
        self.assertEqual(type(raised.exception), ValueError)
        self.assertIn("is opened for reading", str(raised.exception))
        self.assertNotIn("b", root)
        self.assertFalse([key for key in self._records(store_type) if key.startswith("b/")])

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_consolidated_opens_keep_direct_reads(self, zarr_format: ZarrFormat):
        """Read-only views of stores (of nodes opened from consolidated metadata) keep direct reads"""
        if not ZARR_PYTHON_3:
            self.skipTest("direct reads of zarr-python 3")
        self._create("itar", zarr_format, lambda array: array.write(slice(0, 10), np.ones((10, 3))))
        array = self._read_root("itar").array("a")
        plan = backend_zarr3._DirectRead.plan(array.zarr)
        assert plan is not None
        self.assertIsInstance(plan.records, backend_zarr3._ArchiveRecords)
        self._create("directory", zarr_format, lambda array: array.write(slice(0, 10), np.ones((10, 3))))
        array = self._read_root("directory").array("a")
        self.assertTrue(array.zarr.read_only)
        plan = backend_zarr3._DirectRead.plan(array.zarr)
        assert plan is not None
        self.assertIsInstance(plan.records, backend_zarr3._StoreRecords)

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_writable_stores_without_read_only_views_are_rejected(self, zarr_format: ZarrFormat):
        """Opening writable stores of types without read-only views raises, consolidated or not (read-only stores of
        those types open)"""
        if not ZARR_PYTHON_3:
            self.skipTest("read-only views of zarr-python 3 stores")
        _require(self, zarr_format)

        class NoReadOnlyViews(zarr.storage.MemoryStore):
            def with_read_only(self, read_only: bool = False) -> Any:
                raise NotImplementedError

        records: Dict[str, Any] = {}
        _write(ZarrStoreAdapter(NoReadOnlyViews(records)), zarr_format=zarr_format)
        for consolidated in (True, "auto"):
            with self.subTest(consolidated=consolidated):
                with self.assertRaisesRegex(ValueError, "writable NoReadOnlyViews"):
                    ZarrStoreAdapter(NoReadOnlyViews(records)).open_root_group(consolidated=consolidated)
        with self.assertRaisesRegex(ValueError, "not read-only"):  # (raised by zarr-python)
            ZarrStoreAdapter(NoReadOnlyViews(records)).open_root_group(consolidated=False)
        read_only: Dict[str, Any] = {"read_only": True}  # (a keyword of zarr-python 3 stores only)
        root = ZarrStoreAdapter(NoReadOnlyViews(records, **read_only)).open_root_group(consolidated=True)
        _check_reference(self, root)

    @parameterized.parameterized.expand(
        [("indices", [0, 1]), ("mask", np.ones(25, dtype=bool)), ("step", slice(0, 10, 2)), ("bool", True)]
    )
    def test_writes_of_other_selections_raise(self, _: str, selection: Any):
        def write(array: nodes.Array) -> None:
            with self.assertRaisesRegex(ValueError, "basic selections"):
                array.write(selection, 1.0)

        self._create("directory", 2, write)
        self.assertNotIn("a/0.0", self._records("directory"))

    def test_chunks_are_required_to_match_the_shape(self):
        with self.assertRaisesRegex(ValueError, "don't match"):
            self._create("directory", 2, lambda array: None, chunks=(10,))


class TestEncodedArrays(unittest.TestCase):
    """Arrays created from chunks encoded elsewhere (``EncodedArray.encode``, ``create_encoded_array``)"""

    #: (shape, chunks) of the layouts
    _LAYOUTS: Dict[str, Tuple[Tuple[int, ...], Any]] = {
        "single_chunk": ((20, 7), (20, 7)),
        "multi_chunk": ((20, 8), (10, 4)),
        "edge_chunks": ((25, 7), (10, 4)),
        "auto": ((25, 7), "auto"),
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def _store(self, store_type: str, name: str, mode: str = "w") -> Store:
        path = os.path.join(self._tmp.name, f"{name}.itar" if store_type == "itar" else f"{name}.zarr")
        if store_type == "itar":
            return IndexedTarZarrStore(path, mode="w" if mode == "w" else "r")
        return ZarrStoreAdapter.directory(path)

    def _records(self, store_type: str, name: str) -> Dict[str, bytes]:
        """All records of a store (by key), without the consolidated metadata"""
        path = os.path.join(self._tmp.name, f"{name}.itar" if store_type == "itar" else f"{name}.zarr")
        if store_type == "itar":
            archive = IndexedTarArchive(path)
            records = {key: archive[key] for key in archive.keys()}
        else:
            records = {str(p.relative_to(path)): p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}
        return {key: value for key, value in records.items() if not Store.is_consolidated_metadata_key(key)}

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, layout)
            for store_type in ("itar", "directory")
            for zarr_format in ZARR_FORMATS
            for layout in ("single_chunk", "multi_chunk", "edge_chunks", "auto")
        ]
    )
    def test_encoded_array_matches_create_array(self, store_type: str, zarr_format: ZarrFormat, layout: str):
        _require(self, zarr_format)
        shape, chunks = self._LAYOUTS[layout]
        x = np.random.default_rng(0).random(shape).astype(np.float32)
        x[:10, :4] = 0  # (a chunk of the fill value: stored as well)
        compression = nodes.BloscCompression(cname="zstd", shuffle="shuffle")
        attributes = {"unit": "m"}

        encoded = nodes.EncodedArray.encode(x, chunks=chunks, compression=compression, zarr_format=zarr_format)
        self.assertNotEqual(encoded.chunks, "auto")
        with self._store(store_type, "encoded") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            created = root.create_encoded_array("x", encoded, attributes=attributes)
            store.consolidate()
        with self._store(store_type, "reference") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            reference = root.create_array("x", x, chunks=chunks, compression=compression, attributes=attributes)
            store.consolidate()

        self.assertEqual(created.zarr.chunks, reference.zarr.chunks)
        records, expected = self._records(store_type, "encoded"), self._records(store_type, "reference")
        self.assertEqual(sorted(records), sorted(expected))
        self.assertGreater(len(records), 2)
        for key, value in expected.items():
            self.assertEqual(records[key], value, key)
        array = self._store(store_type, "encoded", "r").open_root_group().array("x")
        np.testing.assert_array_equal(array.read(), x)
        self.assertEqual((array.compression, array.attrs), (compression, attributes))

    @parameterized.parameterized.expand([(zarr_format,) for zarr_format in ZARR_FORMATS])
    def test_encoding_on_worker_threads(self, zarr_format: ZarrFormat):
        _require(self, zarr_format)
        rng = np.random.default_rng(0)
        inputs = [rng.random((25 + i, 7)).astype(np.float32) for i in range(8)]
        with concurrent.futures.ThreadPoolExecutor(4) as executor:
            encoded = list(
                executor.map(lambda x: nodes.EncodedArray.encode(x, chunks=(10, 4), zarr_format=zarr_format), inputs)
            )
        with self._store("itar", "encoded") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            for i, array in enumerate(encoded):
                root.create_encoded_array(f"x{i}", array)
            store.consolidate()
        root = self._store("itar", "encoded", "r").open_root_group()
        for i, x in enumerate(inputs):
            np.testing.assert_array_equal(root.array(f"x{i}").read(), x)

    def test_zarr_format_mismatch_raises(self):
        _require(self, 3)
        encoded = nodes.EncodedArray.encode(np.ones((5, 3)), zarr_format=2)
        with self._store("directory", "encoded") as store:
            root = store.create_root_group({}, zarr_format=3)
            with self.assertRaisesRegex(ValueError, "zarr format v2"):
                root.create_encoded_array("x", encoded)
            self.assertNotIn("x", root)

    def test_unsupported_zarr_format_raises(self):
        if ZARR_PYTHON_3:
            self.skipTest("zarr format v3 is supported by zarr-python 3")
        with self.assertRaisesRegex(ValueError, "not supported by zarr-python"):
            nodes.EncodedArray.encode(np.ones(3), zarr_format=3)

    def test_rewriting_an_encoded_chunk_of_an_archive_raises(self):
        encoded = nodes.EncodedArray.encode(np.ones((20, 3)), chunks=(10, 3))
        with self._store("itar", "encoded") as store:
            array = store.create_root_group({}).create_encoded_array("x", encoded)
            with self.assertRaises(ValueError) as raised:
                array.write(slice(0, 10), np.zeros((10, 3)))
            self.assertIsInstance(raised.exception, itar.RecordExistsError)
            self.assertIn("'x/0.0'", str(raised.exception))
            self.assertIsInstance(raised.exception.__cause__, itar.RecordExistsError)

    def _assert_same_records(self, store_type: str) -> None:
        """The records of the stores "encoded" and "reference" are identical"""
        records, expected = self._records(store_type, "encoded"), self._records(store_type, "reference")
        self.assertEqual(sorted(records), sorted(expected))
        for key, value in expected.items():
            self.assertEqual(records[key], value, key)

    _CASES = [(store_type, zarr_format) for store_type in ("itar", "directory") for zarr_format in ZARR_FORMATS]

    @parameterized.parameterized.expand(_CASES)
    def test_defaults_match_create_array(self, store_type: str, zarr_format: ZarrFormat):
        """EncodedArray.encode and create_array resolve their default chunk shapes alike"""
        _require(self, zarr_format)
        # (large enough for zarr-python's heuristic to split it into multiple chunks)
        x = np.random.default_rng(0).integers(0, 100, size=(1024, 1024), dtype=np.int32)
        # (blosc compresses the blocks of large chunks on multiple threads, storing them in the order they complete)
        with mock.patch.object(numcodecs.blosc, "use_threads", False):
            encoded = nodes.EncodedArray.encode(x, zarr_format=zarr_format)
            self.assertEqual(encoded.chunks, x.shape)
            self.assertEqual(list(encoded.chunk_records), [(0, 0)])
            with self._store(store_type, "encoded") as store:
                store.create_root_group({}, zarr_format=zarr_format).create_encoded_array("x", encoded)
                store.consolidate()
            with self._store(store_type, "reference") as store:
                store.create_root_group({}, zarr_format=zarr_format).create_array("x", x)
                store.consolidate()
        self._assert_same_records(store_type)

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, dtype)
            for store_type, zarr_format in _CASES
            for dtype in _BYTE_IDENTITY_DTYPES
            if zarr_format == 2 or not dtype.startswith("|S")
        ]
    )
    def test_encoded_dtypes_match_create_array(self, store_type: str, zarr_format: ZarrFormat, dtype: str):
        _require(self, zarr_format)
        x = _byte_identity_data((25, 3), dtype)
        compression = nodes.BloscCompression(cname="zstd", shuffle="shuffle")
        encoded = nodes.EncodedArray.encode(x, chunks=(10, 3), compression=compression, zarr_format=zarr_format)
        with self._store(store_type, "encoded") as store:
            store.create_root_group({}, zarr_format=zarr_format).create_encoded_array("x", encoded)
            store.consolidate()
        with self._store(store_type, "reference") as store:
            root = store.create_root_group({}, zarr_format=zarr_format)
            root.create_array("x", x, chunks=(10, 3), compression=compression)
            store.consolidate()
        self._assert_same_records(store_type)
        np.testing.assert_array_equal(self._store(store_type, "encoded", "r").open_root_group().array("x").read(), x)

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, kind)
            for store_type, zarr_format in _CASES
            for kind in ("number", "bytes")
            if zarr_format == 2 or kind == "number"
        ]
    )
    def test_encoded_0d_arrays_match_create_array(self, store_type: str, zarr_format: ZarrFormat, kind: str):
        """0-dimensional arrays (numbers, and blobs of zarr format v2)"""
        _require(self, zarr_format)
        x = np.float32(3.5) if kind == "number" else np.asarray(b"abc\x00def")
        encoded = nodes.EncodedArray.encode(x, zarr_format=zarr_format)
        self.assertEqual((encoded.shape, encoded.chunks, len(encoded.chunk_records)), ((), (), 1))
        with self._store(store_type, "encoded") as store:
            store.create_root_group({}, zarr_format=zarr_format).create_encoded_array("x", encoded)
            store.consolidate()
        with self._store(store_type, "reference") as store:
            store.create_root_group({}, zarr_format=zarr_format).create_array("x", x)
            store.consolidate()
        self._assert_same_records(store_type)
        array = self._store(store_type, "encoded", "r").open_root_group().array("x")
        np.testing.assert_array_equal(array.read(), x)
        if kind == "bytes":
            self.assertEqual(array.read_bytes(), b"abc\x00def")

    @parameterized.parameterized.expand(
        [
            (zarr_format, dtype)
            for zarr_format in ZARR_FORMATS
            for dtype in ("float32", "int32", "bool", "|S5", "<U3")
            if zarr_format == 2 or dtype != "|S5"
        ]
    )
    def test_fill_values_are_numpy_scalars_of_the_dtype(self, zarr_format: ZarrFormat, dtype: str):
        _require(self, zarr_format)
        encoded = nodes.EncodedArray.encode(np.zeros((5, 3), dtype=dtype), zarr_format=zarr_format)
        # (scalars of fixed-length bytes / strings have the length of their value, not of the array's dtype)
        self.assertIs(type(encoded.fill_value), np.dtype(dtype).type)

    def test_encoded_arrays_are_frozen(self):
        encoded = nodes.EncodedArray.encode(np.ones((5, 3)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            setattr(encoded, "chunks", (1, 3))

    @parameterized.parameterized.expand(
        [
            ("dimensions", dict(chunks=(10,)), "don't match the dimensions"),
            ("beyond_grid", dict(chunk_records={(2, 0): b"x"}), "outside of its chunk grid"),
            ("negative", dict(chunk_records={(-1, 0): b"x"}), "outside of its chunk grid"),
            ("coords_dimensions", dict(chunk_records={(0,): b"x"}), "outside of its chunk grid"),
            ("0d", dict(shape=(), chunks=(), chunk_records={(1,): b"x"}), "outside of its chunk grid"),
            ("0d_coords", dict(shape=(), chunks=(), chunk_records={(0, 0): b"x"}), "outside of its chunk grid"),
        ]
    )
    def test_invalid_encoded_arrays_raise(self, _: str, changes: Dict[str, Any], message: str):
        """Encoded arrays are validated before the array is created"""
        encoded = dataclasses.replace(nodes.EncodedArray.encode(np.ones((20, 3)), chunks=(10, 3)), **changes)
        with self._store("directory", "encoded") as store:
            root = store.create_root_group({})
            with self.assertRaisesRegex(ValueError, message):
                root.create_encoded_array("x", encoded)
            self.assertNotIn("x", root)

    @parameterized.parameterized.expand(
        [
            (store_type, zarr_format, consolidated)
            for store_type, zarr_format in _CASES
            for consolidated in (True, False)
        ]
    )
    def test_create_encoded_array_in_store_opened_for_reading_raises(
        self, store_type: str, zarr_format: ZarrFormat, consolidated: bool
    ):
        _require(self, zarr_format)
        with self._store(store_type, "encoded") as store:
            store.create_root_group({}, zarr_format=zarr_format)
            store.consolidate()
        root = self._store(store_type, "encoded", "r").open_root_group(consolidated=consolidated)
        encoded = nodes.EncodedArray.encode(np.ones((5, 3)), zarr_format=zarr_format)
        with self.assertRaises(ValueError) as raised:
            root.create_encoded_array("x", encoded)
        self.assertEqual(type(raised.exception), ValueError)
        self.assertIn("is opened for reading", str(raised.exception))
        self.assertFalse([key for key in self._records(store_type, "encoded") if key.startswith("x/")])


@parameterized.parameterized_class(("zarr_format",), [(zarr_format,) for zarr_format in nodes.SUPPORTED_ZARR_FORMATS])
class TestEdgeCases(unittest.TestCase):
    """Edge cases of reads (blobs, fast-path fallbacks) and error paths of the backends"""

    zarr_format: ZarrFormat

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    def _root(self, fill: Any) -> nodes.Group:
        zarr_format = self.zarr_format  # noqa: F841 (used by stores of zarr format v3)
        with IndexedTarZarrStore(self.path, mode="w") as store:
            fill(store.create_root_group({}, zarr_format=zarr_format))
            store.consolidate()
        return IndexedTarZarrStore(self.path).open_root_group()

    def test_blobs_of_multiple_chunks(self):
        """Blobs of multiple chunks are copied once (not views of a single chunk record)"""
        data = bytes(range(256)) * 3

        def fill(root: nodes.Group) -> None:
            root.create_array("multi", np.frombuffer(data, dtype=np.uint8), chunks=(100,), compression=None)
            root.create_array("compressed", np.frombuffer(data, dtype=np.uint8))  # (single compressed chunk)

        root = self._root(fill)
        for name in ("multi", "compressed"):
            blob = root.array(name).read_bytes()
            self.assertEqual(blob, data, name)
            self.assertNotIn(blob, IndexedTarArchive(self.path).keys())  # (sanity: a blob, not a key)
            array = root.array(name).read()
            self.assertFalse(array.flags.writeable, name)
            base = array
            while isinstance(base, np.ndarray):
                base = base.base
            self.assertNotIsInstance(base, bytes, name)  # (decoded, not a view of a record)

    def test_non_blob_arrays(self):
        """read_bytes raises TypeError for arrays that aren't blob arrays"""

        def fill(root: nodes.Group) -> None:
            root.create_array("floats", np.arange(4, dtype=np.float32))
            root.create_array("scalar", np.asarray(3, dtype=np.int64))
            root.create_array("matrix", np.zeros((2, 2), dtype=np.uint8))

        root = self._root(fill)
        for name in ("floats", "scalar", "matrix"):
            with self.assertRaisesRegex(TypeError, "doesn't store a binary blob"):
                root.array(name).read_bytes()

    def test_mismatching_single_chunk_records(self):
        """Single chunk records not matching their array (e.g., truncated by other writers) aren't read as views (of
        wrong shape): reads raise"""

        def fill(root: nodes.Group) -> None:
            root.create_array("a", np.arange(6, dtype=np.float32), compression=None)

        self._root(fill)
        source = IndexedTarArchive(self.path)
        path = os.path.join(self._tmp.name, "truncated.itar")
        with IndexedTarArchive(path, mode="w") as copy:
            for key in source.keys():
                chunk = key.startswith("a/") and not key.endswith((".zarray", ".zattrs", "zarr.json"))
                copy[key] = source[key][:-4] if chunk else source[key]
        with mock.patch.object(Backend, "chunk_view", wraps=Backend.chunk_view) as chunk_view:
            with self.assertRaises(ValueError):
                IndexedTarZarrStore(path).open_root_group().array("a").read()
        # (the truncated record is rejected, not viewed)
        self.assertEqual([len(call.args[0]) for call in chunk_view.call_args_list][:1], [20])
        self.assertIsNone(Backend.chunk_view(bytes(20), np.dtype(np.float32), (6,)))
        self.assertIsNone(Backend.chunk_view(bytes(28), np.dtype(np.float32), (6,)))
        view = Backend.chunk_view(bytes(24), np.dtype(np.float32), (6,))
        assert view is not None
        self.assertEqual((view.shape, view.flags.writeable), ((6,), False))

    def test_unsupported_compressors(self):
        """Compression of arrays not compressed with blosc can't be represented"""
        with tempfile.TemporaryDirectory() as tmp:
            zarr_format = self.zarr_format
            root = ZarrStoreAdapter.directory(tmp).create_root_group({}, zarr_format=zarr_format)
            group: Any = root.zarr  # (zarr-python 2 / 3 APIs: untyped)
            if ZARR_PYTHON_3:
                group.create_array(
                    "zstd",
                    data=np.arange(4),
                    compressors=numcodecs.Zstd() if zarr_format == 2 else ZstdCodec(),
                )
            else:
                group.create_dataset("zstd", data=np.arange(4), compressor=numcodecs.Zstd())
            with self.assertRaisesRegex(ValueError, "Unsupported compressor"):
                _ = root.array("zstd").compression
            self.assertEqual(group["zstd"][...].tolist(), [0, 1, 2, 3])  # (readable nonetheless)

    def test_unsupported_consolidated_metadata_formats(self):
        def fill(root: nodes.Group) -> None:
            root.create_array("a", np.arange(3))

        self._root(fill)
        if self.zarr_format == 3:
            self.skipTest("(zarr format v3: the consolidated metadata is the root document)")
        source = IndexedTarArchive(self.path)
        path = os.path.join(self._tmp.name, "future.itar")
        with IndexedTarArchive(path, mode="w") as copy:
            for key in source.keys():
                if key == V2_CONSOLIDATED_METADATA_KEY:
                    document = decode_cbor_xz(source[key])
                    copy[key] = encode_cbor_xz({**document, "zarr_consolidated_format": 2}).data
                else:
                    copy[key] = source[key]
        with self.assertRaisesRegex(Exception, "consolidated metadata format: 2"):
            IndexedTarZarrStore(path).open_root_group(consolidated=True)
        IndexedTarZarrStore(path).open_root_group(consolidated=False)  # (node metadata records are still valid)

    def test_archive_adapter_errors(self):
        """The zarr-python store of archives: records of archives opened for reading can't be written, records can't
        be deleted (records of archives are write-once)"""

        def fill(root: nodes.Group) -> None:
            root.create_array("a", np.arange(3))

        self._root(fill)
        backend = nodes._backend
        # (the zarr-python store of the installed zarr-python version: untyped)
        reading: Any = backend.indexed_tar_store(IndexedTarArchive(self.path))
        writing: Any = backend.indexed_tar_store(IndexedTarArchive(os.path.join(self._tmp.name, "w.itar"), mode="w"))
        if ZARR_PYTHON_3:
            value = default_buffer_prototype().buffer.from_bytes(b"x")
            with self.assertRaises(ValueError):  # (zarr-python's read-only store error)
                run(reading.set("new", value))
            run(writing.set("b", value))
            with self.assertRaises(NotImplementedError):
                run(writing.delete("b"))
            with self.assertRaises(NotImplementedError):
                run(writing.delete_dir(""))
            run(writing.delete("missing"))  # (no-op for records that don't exist)
            run(writing.delete_dir("missing"))
        else:
            with self.assertRaises(getattr(zarr.errors, "ReadOnlyError")):  # (zarr-python 2 only)
                reading["new"] = b"x"
            writing["b"] = b"x"
            with self.assertRaises(NotImplementedError):
                del writing["b"]
        writing.close()

    @unittest.skipIf(ZARR_PYTHON_3, "zarr-python 2 backend")
    def test_zarr_python_2_consolidated_listings_do_not_scan_all_keys(self):
        """Listings of groups of consolidated hierarchies are the listings of zarr-python 2's consolidated metadata
        store, without scanning all node metadata keys per listing (as zarr-python 2's key-value store does)"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "store.itar")
            with IndexedTarZarrStore(path, mode="w") as store:
                frames = store.create_root_group({}).create_group("frames")
                for i in range(3):
                    generic_data = frames.create_group(str(i)).create_group("generic_data")
                    for name in ("a", "b")[: 2 - i % 2]:
                        generic_data.create_array(name, np.zeros(2))
                store.consolidate()

            root = IndexedTarZarrStore(path).open_root_group(consolidated=True)
            consolidated_store: Any = root.zarr.store
            # (zarr-python 2 APIs, resolved at runtime: type checking runs against zarr-python 3)
            reference = getattr(zarr.storage, "ConsolidatedMetadataStore").listdir
            paths: List[Optional[str]] = [
                "",
                "frames",
                "frames/0",
                "frames/0/generic_data",
                "frames/1/generic_data",
                "frames/0/generic_data/a",
                "missing",
                "frames/missing",
                None,
            ]
            expected = {path: reference(consolidated_store, path) for path in paths}

            with mock.patch.object(
                importlib.import_module("zarr._storage.store"),
                "_listdir_from_keys",
                side_effect=AssertionError("all keys scanned"),
            ):
                for path in paths:
                    with self.subTest(path=path):
                        self.assertEqual(consolidated_store.listdir(path), expected[path])
                self.assertEqual(root.group("frames/0/generic_data").keys(), ["a", "b"])
                self.assertEqual(root.group("frames/1/generic_data").keys(), ["a"])
                self.assertEqual([name for name, _ in root.group("frames").groups()], ["0", "1", "2"])

    @unittest.skipIf(ZARR_PYTHON_3, "zarr-python 2 backend")
    def test_zarr_python_2_backend(self):
        with self.assertRaisesRegex(ValueError, "only supports zarr format v2"):
            backend_zarr2.backend.create_root_group(zarr.storage.MemoryStore(), 3, {})
        with self.assertRaisesRegex(TypeError, "Not a zarr-python 2 store"):
            ZarrStoreAdapter(cast(Any, object()))  # (untyped callers: stores are also validated at runtime)


class TestEncoding(unittest.TestCase):
    _DOCUMENT: Any = {"a": [1, 2.5, None, True], "b": {"c": "d"}, "e": b"bytes"}  # (bytes aren't JSON values)

    def test_round_trips_xz(self):
        encoded = encoding.encode_cbor_xz(self._DOCUMENT)
        self.assertEqual(encoding.decode_cbor_xz(encoded.data), self._DOCUMENT)
        self.assertEqual(encoded.decoded_size, len(cbor2.dumps(self._DOCUMENT)))
        with self.assertRaises(ValueError):
            encoding.decode_cbor_xz(b"not encoded")

    def test_round_trips_zlib(self):
        self.assertEqual(encoding.decode_cbor_zlib(encoding.encode_cbor_zlib(self._DOCUMENT)), self._DOCUMENT)
        with self.assertRaises(Exception):
            encoding.decode_cbor_zlib(b"not encoded")


class TestBloscCompression(unittest.TestCase):
    @parameterized.parameterized.expand(
        [({"cname": "snappy"},), ({"clevel": 10},), ({"clevel": -1},), ({"shuffle": "byte"},), ({"blocksize": -1},)]
    )
    def test_invalid_parameters(self, kwargs: Any):
        with self.assertRaises(ValueError):
            nodes.BloscCompression(**kwargs)

    @parameterized.parameterized.expand([(shuffle,) for shuffle in ("noshuffle", "shuffle", "bitshuffle")])
    def test_numcodecs(self, shuffle: Any):
        compression = nodes.BloscCompression(cname="zstd", clevel=3, shuffle=shuffle, blocksize=1024)
        self.assertEqual(nodes.BloscCompression.from_numcodecs(compression.to_numcodecs()), compression)


def _read_member(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    file = tar.extractfile(member)
    assert file is not None
    return file.read()
