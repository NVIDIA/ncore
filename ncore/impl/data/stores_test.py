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

import io
import itertools
import lzma
import os
import struct
import tarfile
import tempfile
import unittest

from pathlib import Path
from typing import IO, Any, Dict, List, Optional, Tuple
from unittest import mock

import cbor2
import numpy as np
import parameterized
import zarr
import zarr._storage.store

from ncore.impl.data import stores
from ncore.impl.data.stores import IndexedTarStore, consolidate_compressed_metadata, open_compressed_consolidated


COMPRESSED_CONSOLIDATED_VALUES = [False, True]
INDEX_TAIL_READ_SIZES = [
    None,
    1 << 10,
    1 << 20,
    1,
    512,
    513,
]  # None (explicit separate reads), 0.5 MiB, 1 MiB (default), 1 byte / 512 / 513 bytes (edge cases resulting in separate reads)


class TestIndexedTarStore(unittest.TestCase):
    """Test to verify functionality of IndexedTarStore"""

    def setUp(self):
        # Fill a reference group with an in-memory store
        self.g_ref = zarr.open(store=zarr.MemoryStore())
        self.g_ref.create_dataset("foo", data=np.random.default_rng().random((3, 3, 3)))
        self.g_ref.attrs.update({"some": "thing"})
        self.g_ref.require_group("subgroup").create_dataset("foo", data=np.random.default_rng().random((5, 5, 5)))

    def check_with_reference(self, group):
        """Verifies all values of a group against the reference"""
        self.assertIsNone(np.testing.assert_array_equal(self.g_ref["foo"][()], group["foo"][()]))
        self.assertIsNone(
            np.testing.assert_array_equal(self.g_ref["subgroup"]["foo"][()], group["subgroup"]["foo"][()])
        )
        self.assertDictEqual(self.g_ref.attrs.asdict(), group.attrs.asdict())

    @parameterized.parameterized.expand(
        itertools.product(
            INDEX_TAIL_READ_SIZES,
        )
    )
    def test_reserialization(self, index_tail_read_size: Optional[int]):
        """Make sure storing / loading of regular zarr data to .itar files works correctly"""

        # re-serialize to .itar archive
        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            with IndexedTarStore(f.name, mode="w") as s_itar_out:  # closes file on exit
                zarr.copy_store(self.g_ref.store, s_itar_out)

            # reload store from file
            store = IndexedTarStore(f.name, index_tail_read_size=index_tail_read_size)
            g_reload = zarr.open(store=store, mode="r")

            # check all data was correctly serialized / deserialized
            self.check_with_reference(g_reload)

            # check reloading resources is functional
            store.reload_resources()
            self.check_with_reference(g_reload)

    @parameterized.parameterized.expand(
        itertools.product(
            INDEX_TAIL_READ_SIZES,
        )
    )
    def test_compressed_consolidated(self, index_tail_read_size: Optional[int]):
        """Make sure compressed consolidated meta data is stored/loaded correctly"""

        # serialize to .itar archive (will also serialize compressed-consolidated meta-data)
        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            with IndexedTarStore(f.name, mode="w") as s_itar_out:  # closes file on exit
                zarr.copy_store(self.g_ref.store, s_itar_out)

                # consolidate compress meta-data
                consolidate_compressed_metadata(s_itar_out)

            # reload store from file with compressed consolidated meta-data
            store = IndexedTarStore(f.name, index_tail_read_size=index_tail_read_size)
            g_reload = open_compressed_consolidated(store=store, mode="r")

            # check all data was correctly serialized / deserialized
            self.check_with_reference(g_reload)

            # check reloading resources is functional
            store.reload_resources()
            self.check_with_reference(g_reload)

    @parameterized.parameterized.expand(
        itertools.product(
            COMPRESSED_CONSOLIDATED_VALUES,
            INDEX_TAIL_READ_SIZES,
        )
    )
    def test_empty(self, compressed_consolidate: bool, index_tail_read_size: Optional[int]):
        """Verify edge case of serialization of empty store is possible without errors"""
        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            with IndexedTarStore(f.name, mode="w") as s_itar_out:  # closes file on exit
                # Don't write any zarr data (still serializes empty tar / seek tables)

                if compressed_consolidate:
                    consolidate_compressed_metadata(s_itar_out)

            with IndexedTarStore(f.name, index_tail_read_size=index_tail_read_size) as s_itar_in:
                # Loading store should work without errors

                # But loading a non-existing group should then fail
                with self.assertRaises(zarr.errors.PathNotFoundError):
                    if compressed_consolidate:
                        open_compressed_consolidated(s_itar_in, mode="r")
                    else:
                        zarr.open(store=s_itar_in, mode="r")

    def test_reload_resources_preserves_write_mode_archive(self):
        """Verify writer resource reload does not truncate already-written archive data."""
        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            with IndexedTarStore(f.name, mode="w") as store:
                store["first"] = b"first payload"
                store.tar_file_object.flush()

                size_before_reload = Path(f.name).stat().st_size
                self.assertGreater(size_before_reload, 0)

                store.reload_resources()

                self.assertEqual(Path(f.name).stat().st_size, size_before_reload)
                self.assertEqual(store["first"], b"first payload")

                store["second"] = b"second payload"
                self.assertEqual(store["first"], b"first payload")
                self.assertEqual(store["second"], b"second payload")

            with IndexedTarStore(f.name, mode="r") as store:
                self.assertEqual(store["first"], b"first payload")
                self.assertEqual(store["second"], b"second payload")

    def test_index_tail_cache_avoids_extra_file_reads(self):
        """Payloads fully covered by the index tail read must not trigger further ``read()`` calls."""

        class _CountingReader(IO[Any]):
            __slots__ = ("_f", "read_calls")

            def __init__(self, f: IO[Any]):
                self._f = f
                self.read_calls = 0

            def read(self, n=-1):
                self.read_calls += 1
                return self._f.read(n)

            def seek(self, *args, **kwargs):
                return self._f.seek(*args, **kwargs)

            def tell(self):
                return self._f.tell()

            def close(self):
                return self._f.close()

            def __getattr__(self, name):
                return getattr(self._f, name)

        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            g_ref = zarr.open(store=zarr.MemoryStore())
            g_ref.create_dataset("x", data=np.array([1.0, 2.0]))
            with IndexedTarStore(f.name, mode="w") as s_out:
                zarr.copy_store(g_ref.store, s_out)

            file_size = Path(f.name).stat().st_size
            self.assertGreater(file_size, 0)
            store = IndexedTarStore(f.name, index_tail_read_size=file_size)

            # Wrap the file object to intercept read counts
            inner = store.tar_file_object
            counter = _CountingReader(inner)
            store.tar_file_object = counter
            self.assertEqual(counter.read_calls, 0)

            # Read every key via the tail buffer and verify no extra file reads occurred
            values = {key: store[key] for key in store}
            self.assertEqual(counter.read_calls, 0)

            # Verify actual data was served from the store
            self.assertGreater(len(values), 0)
            g_reload = zarr.open(store=store, mode="r")
            self.assertIsNone(np.testing.assert_array_equal(g_ref["x"][()], g_reload["x"][()]))


def _xz(document: object) -> bytes:
    """`document` encoded as CBOR + LZMA (xz container format), not validated (any CBOR value)"""
    return lzma.compress(cbor2.dumps(document), format=lzma.FORMAT_XZ)


def _archive(index: bytes, *, offset: Optional[int] = None, size: Optional[int] = None, padding: int = 1024) -> bytes:
    """An archive of `padding` zero bytes (in place of records) followed by the serialized `index` and its header (of
    the index's offset and size if not overridden)"""
    data = bytearray(b"\0" * padding + index)
    data += b"\0" * (-len(data) % tarfile.BLOCKSIZE)
    header = struct.pack(
        IndexedTarStore.INDEX_HEADER_FORMAT,
        IndexedTarStore.INDEX_HEADER_MAGIC,
        IndexedTarStore.IndexType.CBOR_LZMA_XZ_V1.value,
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
    "index_offset_past_end": (_archive(_VALID_INDEX, offset=1 << 30), "after the index header"),
    "index_size_past_end": (_archive(_VALID_INDEX, size=1 << 20), "after the index header"),
    "index_overlapping_header": (_archive(_VALID_INDEX, size=tarfile.BLOCKSIZE + 1), "after the index header"),
    "index_not_xz": (_archive(b"junk" * 16), "not an xz stream"),
    "index_truncated_xz": (_archive(_VALID_INDEX[:-8]), "truncated xz stream"),
    "index_trailing_data": (_archive(_VALID_INDEX + b"junk"), "trailing data"),
    "index_not_cbor": (_archive(lzma.compress(b"\x1c", format=lzma.FORMAT_XZ)), "not a cbor document"),
    "index_not_a_map": (_archive(_xz([1, 2, 3])), "not a cbor map"),
    "index_missing_keys": (_archive(_xz({"items": []})), "expected lists"),
    "index_columns_not_lists": (_archive(_xz({"items": 1, "offset_datas": 2, "sizes": 3})), "expected lists"),
    "index_columns_of_different_lengths": (
        _archive(_xz({"items": ["a", "b"], "offset_datas": [0], "sizes": [1, 1]})),
        "2 keys, 1 offsets and 2 sizes",
    ),
}


class _RecordingDecompressor:
    """An LZMADecompressor recording the output limits and output sizes of its calls (in `calls`)"""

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


class TestInvalidArchives(unittest.TestCase):
    """Opening files that aren't valid indexed tar files (e.g., truncated, corrupt or malicious ones) raises
    InvalidArchiveError, with tail reads holding the index or not"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "store.itar")

    def tearDown(self):
        self._tmp.cleanup()

    def _recording_decompressor(self) -> List[Tuple[int, int]]:
        """Records the calls of LZMADecompressor.decompress of the stores module (output limit, output size)"""
        calls: List[Tuple[int, int]] = []
        for patch in (
            mock.patch.object(stores.lzma, "LZMADecompressor", _RecordingDecompressor),
            mock.patch.object(_RecordingDecompressor, "calls", calls),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        return calls

    @parameterized.parameterized.expand(
        [(case, tail_read_size) for case in _INVALID_ARCHIVES for tail_read_size in (None, 1 << 20)]
    )
    def test_invalid_archives(self, case: str, tail_read_size: Optional[int]):
        data, message = _INVALID_ARCHIVES[case]
        Path(self.path).write_bytes(data)
        with self.assertRaises(stores.InvalidArchiveError) as raised:
            IndexedTarStore(self.path, index_tail_read_size=tail_read_size)
        self.assertRegex(str(raised.exception).lower(), message)
        self.assertIsInstance(raised.exception, ValueError)

    def test_valid_archives(self):
        """The archives of the test cases are valid with a valid index (the cases test their invalid parts only)"""
        Path(self.path).write_bytes(_archive(_VALID_INDEX))
        for tail_read_size in (None, 1 << 20):
            self.assertEqual(list(IndexedTarStore(self.path, index_tail_read_size=tail_read_size)), ["a"])

    def test_truncated_index_read(self):
        """Index reads of fewer bytes than the index size (e.g., of files truncated while reading) are rejected"""
        Path(self.path).write_bytes(_archive(_VALID_INDEX))

        class TruncatingFile(io.FileIO):
            def read(self, size: Optional[int] = -1, /) -> bytes:
                data = super().read(size)
                return data[:-1] if size == len(_VALID_INDEX) else data

        with mock.patch.object(stores.UPath, "open", lambda *args, **kwargs: TruncatingFile(self.path, "rb")):
            with self.assertRaisesRegex(stores.InvalidArchiveError, "truncated archive"):
                IndexedTarStore(self.path, index_tail_read_size=None)

    def test_index_size_check(self):
        """Indices decompressing to more than the maximum index size are rejected while decompressing (decompression
        bombs don't allocate more), unless disabled via the environment"""
        Path(self.path).write_bytes(_archive(_xz({"items": ["a" * 4096], "offset_datas": [512], "sizes": [1]})))
        with mock.patch.object(IndexedTarStore, "INDEX_MAX_DECOMPRESSED_SIZE", 4000), mock.patch.dict(os.environ):
            os.environ.pop(IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV, None)
            calls = self._recording_decompressor()
            with self.assertRaisesRegex(
                stores.InvalidArchiveError, f"maximum of 4000 bytes.*{IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV}=1"
            ):
                IndexedTarStore(self.path)
            self.assertEqual(calls, [(4001, 4001)])  # (bounded output: decompression stops past the maximum)
            for value in ("1", "true", " ON "):
                os.environ[IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV] = value
                self.assertEqual(list(IndexedTarStore(self.path)), ["a" * 4096])
            for value in ("0", "", "no"):
                os.environ[IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV] = value
                with self.assertRaises(stores.InvalidArchiveError):
                    IndexedTarStore(self.path)

    def test_default_index_size_check(self):
        """The default maximum index size is 4 GiB"""
        self.assertEqual(IndexedTarStore.INDEX_MAX_DECOMPRESSED_SIZE, 4 << 30)
        with mock.patch.dict(os.environ):
            os.environ.pop(IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV, None)
            self.assertEqual(IndexedTarStore._index_max_decompressed_size(), 4 << 30)

    def test_decompression_bomb(self):
        """A small index decompressing to a large size (a decompression bomb) is rejected without decompressing it"""
        bomb = lzma.compress(b"\0" * (64 << 20), format=lzma.FORMAT_XZ)  # (~10 KB)
        Path(self.path).write_bytes(_archive(bomb))
        with mock.patch.object(IndexedTarStore, "INDEX_MAX_DECOMPRESSED_SIZE", 1 << 20), mock.patch.dict(os.environ):
            os.environ.pop(IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV, None)
            calls = self._recording_decompressor()
            with self.assertRaisesRegex(stores.InvalidArchiveError, "exceeds the maximum"):
                IndexedTarStore(self.path)
        self.assertEqual(calls, [((1 << 20) + 1, (1 << 20) + 1)])  # (not the 64 MiB of the bomb)

    def test_index_size_warning(self):
        """Closing a store whose index decompresses to more than the maximum index size warns"""
        with mock.patch.object(IndexedTarStore, "INDEX_MAX_DECOMPRESSED_SIZE", 100):
            with self.assertLogs(stores._logger, "WARNING") as logs:
                with IndexedTarStore(self.path, mode="w") as store:
                    for i in range(10):
                        store[f"record-{i}"] = b"payload"
            self.assertIn(IndexedTarStore.INDEX_NO_SIZE_CHECK_ENV, "".join(logs.output))
            with mock.patch.object(stores._logger, "warning") as warning:
                with IndexedTarStore(self.path, mode="w") as store:
                    store["a"] = b"payload"
            warning.assert_not_called()


class TestConsolidatedCompressedMetadataStore(unittest.TestCase):
    """Listings of the compressed consolidated metadata store"""

    def test_listings_do_not_scan_all_keys(self):
        """Listings of the consolidated store are the listings of zarr-python's consolidated metadata store, without
        scanning all node metadata keys per listing (as zarr-python's key-value store does)"""
        with tempfile.NamedTemporaryFile(suffix=".itar") as f:
            with IndexedTarStore(f.name, mode="w") as store:
                frames = zarr.group(store=store).create_group("frames")
                for i in range(3):
                    generic_data = frames.create_group(str(i)).create_group("generic_data")
                    for name in ("a", "b")[: 2 - i % 2]:
                        generic_data.create_dataset(name, data=np.zeros(2))
                consolidate_compressed_metadata(store)

            root = open_compressed_consolidated(IndexedTarStore(f.name), mode="r")
            consolidated_store: Any = root.store
            reference = zarr.storage.ConsolidatedMetadataStore.listdir
            paths = [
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
                zarr._storage.store, "_listdir_from_keys", side_effect=AssertionError("all keys scanned")
            ):
                for path in paths:
                    with self.subTest(path=path):
                        self.assertEqual(consolidated_store.listdir(path), expected[path])
                self.assertEqual(list(root["frames/0/generic_data"].keys()), ["a", "b"])
                self.assertEqual(list(root["frames/1/generic_data"].keys()), ["a"])
                self.assertEqual(list(root["frames"].group_keys()), ["0", "1", "2"])
