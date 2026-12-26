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

import ast
import asyncio
import base64
import concurrent.futures
import functools
import hashlib
import json
import logging
import os
import struct
import sys
import threading

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    NamedTuple,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

import dataclasses_json
import numpy as np

from typing_extensions import Concatenate, ParamSpec, TypedDict
from upath import UPath

from ncore.impl.common.async_util import run_in_thread
from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import MD5Hasher, unpack_optional
from ncore.impl.data import nodes, stores, types, util
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import CameraDecoders, ImageForm, video_decoder
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.label_video_mapping import (
    AnyArray,
    CompressedMask,
    Planes,
    ValueMapping,
    unpack_mask,
    unpack_planes,
)
from ncore.impl.data.camera_codecs.pil import _encode_png
from ncore.impl.data.camera_codecs.video import (
    EncodedVideo,
    EncodedVideoClip,
    VideoEncoding,
    VideoPacket,
    _TimestampsKind,
)
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.compat import CameraKind
from ncore.impl.data.itar import DEFAULT_INDEX_TAIL_READ_SIZE, IndexTailRetention, check_index_tail_retention
from ncore.impl.data.json_types import JsonDocument, JsonDocumentLike, to_json_document
from ncore.impl.data.types import DLPackArray, PointCloud


if TYPE_CHECKING:
    import numpy.typing as npt
    import torch

if sys.version_info >= (3, 11):
    # Older python versions have issues with type-hints for nested types in
    # combination with typing.get_type_hints() (used by, e.g., 'dataclasses_json')
    # - alias these globally as a workaround
    from typing import Self

_logger = logging.getLogger(__name__)

VERSION = "v4"


@dataclass
class SequenceMeta(dataclasses_json.DataClassJsonMixin):
    """Strongly typed representation for V4 sequence metadata"""

    @dataclass
    class TimestampInterval(dataclasses_json.DataClassJsonMixin):
        """Timestamp interval with start and stop times in microseconds"""

        start: int
        stop: int

    @dataclass
    class ComponentInstanceMeta(dataclasses_json.DataClassJsonMixin):
        """Component instance metadata"""

        version: str
        generic_meta_data: Dict[str, Any]

    @dataclass
    class ComponentStoreMeta(dataclasses_json.DataClassJsonMixin):
        """Component store metadata"""

        path: str
        md5: str
        components: Dict[str, Dict[str, "SequenceMeta.ComponentInstanceMeta"]]

    sequence_id: str
    sequence_timestamp_interval_us: SequenceMeta.TimestampInterval
    generic_meta_data: Dict[str, Any]
    version: str
    component_stores: List[SequenceMeta.ComponentStoreMeta]


class SequenceComponentGroupsWriter:
    """SequenceComponentGroupsWriter manages store groups for writing for NCore V4 / zarr data components for a single NCore sequence"""

    @staticmethod
    def from_reader(
        output_dir_path: UPath,
        store_base_name: str,
        sequence_reader: SequenceComponentGroupsReader,
        *,
        store_type: Literal["itar", "directory"] = "itar",  # valid values: ['itar', 'directory']
        zarr_format: nodes.ZarrFormat = 2,
    ) -> SequenceComponentGroupsWriter:
        """Creates a SequenceComponentGroupsWriter from an existing SequenceComponentGroupsReader instance to share consistent per-sequence meta-data"""

        return SequenceComponentGroupsWriter(
            output_dir_path=output_dir_path,
            store_base_name=store_base_name,
            sequence_id=sequence_reader.sequence_id,
            sequence_timestamp_interval_us=sequence_reader.sequence_timestamp_interval_us,
            generic_meta_data=sequence_reader.generic_meta_data,
            store_type=store_type,
            zarr_format=zarr_format,
        )

    def __init__(
        self,
        output_dir_path: UPath,
        store_base_name: str,
        # Identifier of the sequence
        sequence_id: str,
        # The time range for the sequence
        sequence_timestamp_interval_us: HalfClosedInterval,
        # Generic sequence meta-data (needs to be json-serializable) - will be stored into each component store group
        # (None: empty)
        generic_meta_data: Optional[JsonDocumentLike] = None,
        *,
        # Zarr store type: either serialize as .itar archive store (default / production) or plain "directory" store (simpler for introspection / asynchronous / external setup)
        store_type: Literal["itar", "directory"] = "itar",  # valid values: ['itar', 'directory']
        # On-disk zarr format of the component stores: format v2 (default) is readable with all zarr-python versions
        # (and all ncore versions), format v3 requires zarr-python 3 for writing *and* reading
        zarr_format: nodes.ZarrFormat = 2,
    ):
        """
        Instantiate sequence component groups writer and initialize the default data groups and file stores for a given sequence and sensor IDs
        """

        self._output_dir_path = output_dir_path
        self._store_base_name = store_base_name

        self._sequence_id = sequence_id
        self._sequence_timestamp_interval_us = sequence_timestamp_interval_us
        self._generic_meta_data = to_json_document(unpack_optional(generic_meta_data, default={}))

        # Individual stores for each group are initialized lazily on-demand (indexed tar file or zarr directories)
        self._stores_rootgroups: dict[
            str, Tuple[stores.Store, nodes.Group, UPath]
        ] = {}  # maps component group names to stores, base groups, and store paths
        self._store_type = store_type
        self._zarr_format = nodes.check_zarr_format(zarr_format)

        # registered component writers
        self._component_writers: dict[
            str, ComponentWriter
        ] = {}  # maps from component id to associated component writer

    @property
    def sequence_id(self) -> str:
        return self._sequence_id

    @property
    def sequence_timestamp_interval_us(self) -> HalfClosedInterval:
        return self._sequence_timestamp_interval_us

    @property
    def generic_meta_data(self) -> JsonDocument:
        return self._generic_meta_data

    @property
    def zarr_format(self) -> nodes.ZarrFormat:
        """The on-disk zarr format of the written component stores"""
        return self._zarr_format

    def get_base_group(self, component_group_name: Optional[str]) -> nodes.Group:
        """Lazily initializes ncore base-groups and underlying stores on demand"""

        if component_group_name is None:
            # empty group name represents the default group
            component_group_name = ""

        if (store_rootgroup := self._stores_rootgroups.get(component_group_name)) is not None:
            # Store already initialized, return its root group
            return store_rootgroup[1]

        # Store doesn't exist yet, create it
        self._output_dir_path.mkdir(parents=True, exist_ok=True)

        # always use 'ncore4' as store name prefix
        store_name = "ncore4"
        if len(component_group_name):
            # append group name as suffix to store name if given
            store_name += f"-{component_group_name}"

        store: stores.Store
        if self._store_type == "itar":
            # container-based zarr stores <base-name>.<store_name>.zarr.itar
            store_path = self._output_dir_path / f"{self._store_base_name}.{store_name}.zarr.itar"
            store = stores.IndexedTarZarrStore(store_path, mode="w")
        elif self._store_type == "directory":
            # directory-based zarr stores <base-name>.<store_name>.zarr
            store_path = self._output_dir_path / f"{self._store_base_name}.{store_name}.zarr"
            store = stores.ZarrStoreAdapter.directory(store_path)
        else:
            raise ValueError(f"Unknown store type {self._store_type}")

        # Create root group in store, storing dataset associated meta-data to root
        root_group = store.create_root_group(
            {
                "sequence_id": self._sequence_id,
                "sequence_timestamp_interval_us": {
                    "start": self._sequence_timestamp_interval_us.start,
                    "stop": self._sequence_timestamp_interval_us.stop,
                },
                "generic_meta_data": self._generic_meta_data,
                "version": VERSION,
                "component_group_name": component_group_name,
            },
            zarr_format=self._zarr_format,
        )

        # Create store / base-group mapping
        self._stores_rootgroups[component_group_name] = store, root_group, store_path

        return root_group

    # To be called after all data was written
    def finalize(self) -> List[UPath]:
        """Finalize all writers, store their generic data and meta data, and close all stores after consolidating their meta data.

        Returns a list of the store paths
        """
        # Finalize all writers
        for component_writer in self._component_writers.values():
            component_writer.finalize()

        # Write deferred component metadata and generic data of all writers
        for component_writer in self._component_writers.values():
            # Merge generic_meta_data with regular component's meta data (component groups are created without
            # attributes by register_component_writer(), so this sets the complete component attributes)
            (cw_group := component_writer._group).update_attrs(
                {**component_writer._component_meta_data, "generic_meta_data": component_writer._generic_meta_data}
            )

            # Write generic data arrays if any
            if component_writer._generic_data:
                gd_group = cw_group.require_group("generic_data")
                for name, array in component_writer._generic_data.items():
                    gd_group.create_array(name, array, chunks="single")

        # Make sure the stores are consolidated and closed
        ret = []
        for store, _, store_path in self._stores_rootgroups.values():
            # Finish writing all files after consolidating
            with store:
                store.consolidate()

            ret.append(store_path)

        return ret

    def register_component_writer(
        self,
        component_writer_type: "Callable[Concatenate[nodes.Group, HalfClosedInterval, P], CW]",
        component_instance_name: str,
        group_name: Optional[str] = None,
        generic_meta_data: Optional[JsonDocumentLike] = None,
        *args: "P.args",
        **kwargs: "P.kwargs",
    ) -> CW:
        """Instantiates a component writer for the given type and instance name.

        The extra positional and keyword arguments are forwarded to the writer
        constructor.  Because the first parameter is typed with
        :data:`~typing.ParamSpec` + :data:`~typing.Concatenate`, type checkers
        can infer the correct extra-argument signature from the concrete writer
        class that is passed in.

        Extra positional arguments follow ``group_name`` and ``generic_meta_data``
        (which are then positional as well): pass writer arguments by keyword to
        keep ``group_name`` and ``generic_meta_data`` at their defaults."""
        generic_meta_data = unpack_optional(generic_meta_data, default={})

        if not component_instance_name:
            raise ValueError("Component instance name must not be empty")

        # The signature uses Callable[Concatenate[...], CW] for type-safe kwargs
        # inference, but we also need access to ComponentWriter static class attributes.
        writer_cls = cast(Type[ComponentWriter], component_writer_type)

        # Create component name from component base name and component instance name
        component_base_name = writer_cls.get_component_name()
        component_id = f"{component_base_name}:{component_instance_name}"

        if component_id in self._component_writers:
            raise ValueError(f"Component writer for {component_id} already registered")

        # Create the component in the requested group, separated by component base name
        component_group = (
            self.get_base_group(group_name).require_group(component_base_name).require_group(component_instance_name)
        )

        # Initialize writer instance
        self._component_writers[component_id] = (
            component_writer_instance := component_writer_type(
                component_group, self._sequence_timestamp_interval_us, *args, **kwargs
            )
        )

        # Prepare component meta-data and initial meta data
        component_meta_data: JsonDocument = {
            "component_name": component_base_name,
            "component_instance_name": component_instance_name,
            "component_version": writer_cls.get_component_version(),
        }

        component_writer_instance._component_meta_data = component_meta_data
        component_writer_instance._generic_meta_data = to_json_document(generic_meta_data)

        return component_writer_instance


class SequenceComponentGroupsReader:
    """SequenceComponentReader manages data component groups for reading for NCore V4 / zarr data for a single NCore sequence"""

    @staticmethod
    def expand_component_group_paths(
        component_group_paths: Sequence[Union[UPath, Path]],
    ) -> List[UPath]:
        """Expands possible sequence meta-data files in the given list of component group
        paths to the actual component group paths they reference"""

        ret: List[UPath] = []

        for component_group_path in component_group_paths:
            component_group_path = UPath(component_group_path).absolute()

            # (only .json paths can be sequence meta-data files: other paths, e.g. of remote stores, aren't checked)
            if component_group_path.suffix == ".json" and component_group_path.is_file():
                # sequence meta-data file - load and expand
                with component_group_path.open("r") as f:
                    sequence_meta = SequenceMeta.from_dict(json.load(f))

                for component_store_info in sequence_meta.component_stores:
                    ret.append(component_group_path.parent / UPath(component_store_info.path))
            else:
                # direct component group path
                ret.append(component_group_path)

        return ret

    def __init__(
        self,
        component_group_paths: Sequence[Union[UPath, Path]],
        *,
        open_consolidated: Union[bool, Literal["auto"]] = True,
        itar_index_tail_read_size: Optional[int] = DEFAULT_INDEX_TAIL_READ_SIZE,
        itar_index_tail_retention: IndexTailRetention = "release_if_consolidated",
        itar_remote_range_reads: bool = False,
        max_concurrent_requests: Optional[int] = None,
        node_cache_size: Optional[int] = None,
    ):
        """Initialize a SequenceComponentReader for a virtual sequence represented by a list of components.

        Opens the component stores synchronously (blocking, the stores concurrently on a thread pool), see
        :meth:`open_async` for opening them asynchronously.

        Args:
            component_group_paths: Universal paths / URLs to component groups to load (which may include sequence meta-data files),
                                   which need to represent a *single* sequence
            open_consolidated: If 'True', pre-load per-component meta-data when opening the components.
                               This is advisable if component data is accessed from *non-local*
                               storage to prevent latencies introduced when accessing the data.
                               If the component data is available on fast *local* storage, disabling
                               this option can speed up initial load times. "auto" opens each component store
                               from its consolidated meta-data if it has one, and from its node meta-data otherwise
                               (see :meth:`ncore.data.stores.Store.open_root_group`).
            itar_index_tail_read_size: When loading component groups from .itar files, the size of the tail buffer to read in a
                               single I/O call to initialize the tar file index to minimize reads.
                               Default 1 MiB size fits typical use cases, but may be increased if the compressed
                               index size is expected to be larger or decreased if remote access chunk sizes are smaller.
                               None reads the index header and the index separately.
            itar_index_tail_retention: Which index tail reads of .itar files (the end of the archives read when opening
                               them, see `itar_index_tail_read_size`) are kept in memory once the hierarchies are opened:
                               "release_if_consolidated" (default) releases them if the hierarchies are opened from
                               their consolidated metadata (`open_consolidated`), so readers only hold the decoded
                               indices (records near the end of the archives are read from storage when accessed), and
                               keeps them otherwise (node metadata records may lie within them). "release_after_opening"
                               releases them, "keep_complete_archives" keeps them only for archives which fit into them
                               completely (small stores are then read without requests), "keep" keeps them.
            itar_remote_range_reads: How the synchronous reader APIs fetch data of remote .itar files (e.g., on S3). By
                               default via a buffered file object (blocks of the filesystem's block size, one request at
                               a time, reads of multiple threads are serialized), which suits sequential reading. True
                               fetches each record via its own exact byte-range request, so reads of multiple threads
                               fetch their data concurrently (e.g., thread pools reading frames). Only applies to the
                               synchronous reader APIs: the asynchronous ones (``*_async``) always fetch exact byte
                               ranges.
            max_concurrent_requests: The maximum number of component stores opened concurrently: the number of
                               threads of the thread pool opening them (if None, the interpreter-default number of
                               threads of a ThreadPoolExecutor). :meth:`open_async` takes the same parameter (opening
                               the stores on the event loop, where it can also be a semaphore shared by readers).
            node_cache_size:   Number of opened groups / arrays (with their decoded meta-data, but not their data)
                               each component reader caches for repeated accesses (e.g., of frames). None caches
                               all accessed nodes for the lifetime of the reader, a positive number the most recently
                               used nodes only, and 0 disables caching.
        """

        self._init(node_cache_size, itar_index_tail_retention)

        component_group_upaths: List[UPath] = self.expand_component_group_paths(component_group_paths)

        if not component_group_upaths:
            raise ValueError("No component inputs provided")

        # Component stores are opened concurrently (hiding the latency of remote archive index reads), their
        # hierarchies are opened from their consolidated metadata sequentially on the calling thread (pure-Python CPU
        # work that threads only slow down), each as soon as its store is opened
        if max_concurrent_requests is not None and max_concurrent_requests < 1:
            raise ValueError(f"max_concurrent_requests needs to be positive, got {max_concurrent_requests}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent_requests) as executor:

            def thread_open_component_store(component_store_upath: UPath) -> Tuple[stores.Store, UPath]:
                """Thread-executed component store opening"""
                component_store_upath = component_store_upath.absolute()
                return (
                    self._open_component_store(
                        component_store_upath, itar_index_tail_read_size, itar_remote_range_reads
                    ),
                    component_store_upath,
                )

            # Hierarchies are opened as soon as their stores are opened, in order, while the remaining stores
            # are still being opened
            for component_store, component_store_path in executor.map(
                thread_open_component_store, component_group_upaths
            ):
                self._add_component_store(component_store, component_store_path, open_consolidated)

        self._check_version()

    @classmethod
    async def open_async(
        cls,
        component_group_paths: Sequence[Union[UPath, Path]],
        *,
        open_consolidated: Union[bool, Literal["auto"]] = True,
        itar_index_tail_read_size: Optional[int] = DEFAULT_INDEX_TAIL_READ_SIZE,
        itar_index_tail_retention: IndexTailRetention = "release_if_consolidated",
        itar_remote_range_reads: bool = False,
        max_concurrent_requests: Union[int, asyncio.Semaphore, None] = None,
        node_cache_size: Optional[int] = None,
    ) -> SequenceComponentGroupsReader:
        """Opens a reader asynchronously, without blocking the running event loop (see :meth:`__init__` for the
        parameters).

        The component stores of remote sequences (e.g. ``.zarr.itar`` archives on S3) are opened via asynchronous
        requests (one per archive, see :meth:`ncore.data.stores.IndexedTarArchive.open_async`), so opening the
        stores of a sequence, and of many sequences concurrently (e.g., via ``asyncio.gather``), overlaps their requests.

        Args:
            max_concurrent_requests: The maximum number of component stores opened concurrently (their requests in
                flight, on the event loop: no threads are used for remote archives): a number (for this sequence), a
                semaphore shared by readers opened concurrently (e.g., to bound the requests of many sequences opened
                via ``asyncio.gather``), or None (all component stores at once). The synchronous constructor takes
                the same parameter as the size of its thread pool (a number or None).
        """
        reader = cls.__new__(cls)
        reader._init(node_cache_size, itar_index_tail_retention)

        component_group_upaths = await run_in_thread(cls.expand_component_group_paths, component_group_paths)
        if not component_group_upaths:
            raise ValueError("No component inputs provided")

        semaphore = (
            asyncio.Semaphore(max_concurrent_requests)
            if isinstance(max_concurrent_requests, int)
            else max_concurrent_requests
        )
        if isinstance(max_concurrent_requests, int) and max_concurrent_requests < 1:
            raise ValueError(f"max_concurrent_requests needs to be positive, got {max_concurrent_requests}")

        open_store = functools.partial(
            cls._open_component_store_async,
            itar_index_tail_read_size=itar_index_tail_read_size,
            itar_remote_range_reads=itar_remote_range_reads,
        )

        async def open_component_store(component_store_upath: UPath) -> Tuple[stores.Store, UPath]:
            component_store_upath = component_store_upath.absolute()
            if semaphore is None:
                return await open_store(component_store_upath), component_store_upath
            async with semaphore:  # (python 3.8 has no asynchronous contextlib.nullcontext)
                return await open_store(component_store_upath), component_store_upath

        # (hierarchies are opened in order, each as soon as all stores before it are opened)
        opening = [asyncio.ensure_future(open_component_store(path)) for path in component_group_upaths]
        try:
            for opened in opening:
                component_store, component_store_path = await opened
                reader._add_component_store(component_store, component_store_path, open_consolidated)
        finally:
            for task in opening:
                task.cancel()
            await asyncio.gather(*opening, return_exceptions=True)

        reader._check_version()
        return reader

    def _init(self, node_cache_size: Optional[int], itar_index_tail_retention: IndexTailRetention) -> None:
        if node_cache_size is not None and node_cache_size < 0:
            raise ValueError(f"node_cache_size needs to be None or non-negative, got {node_cache_size}")
        self._node_cache_size = node_cache_size
        self._itar_index_tail_retention = check_index_tail_retention(itar_index_tail_retention)

        # Load component stores concurrently (to hide latency) and check for sequence consistency
        self._component_stores: Dict[str, Tuple[nodes.Group, UPath]] = {}  # use str as the generic path / URL type

    @staticmethod
    def _open_component_store(
        component_store_upath: UPath, itar_index_tail_read_size: Optional[int], itar_remote_range_reads: bool
    ) -> stores.Store:
        """Opens a component store (blocking)"""
        _logger.info(f"SequenceStoreReader: Loading component store {component_store_upath}")

        if component_store_upath.name.endswith(".zarr.itar"):
            # Opening the archive reads its index, a missing archive raises FileNotFoundError: no requests
            # check its existence beforehand, which add latency to opening remote archives
            return stores.IndexedTarZarrStore(
                component_store_upath,
                mode="r",
                index_tail_read_size=itar_index_tail_read_size,
                remote_range_reads=itar_remote_range_reads,
            )
        return SequenceComponentGroupsReader._open_directory_store(component_store_upath)

    @staticmethod
    async def _open_component_store_async(
        component_store_upath: UPath, itar_index_tail_read_size: Optional[int], itar_remote_range_reads: bool
    ) -> stores.Store:
        """Opens a component store asynchronously (see :meth:`_open_component_store`): archives via asynchronous
        requests, directory stores on a worker thread"""
        _logger.info(f"SequenceStoreReader: Loading component store {component_store_upath}")

        if component_store_upath.name.endswith(".zarr.itar"):
            return await stores.IndexedTarZarrStore.open_async(
                component_store_upath,
                index_tail_read_size=itar_index_tail_read_size,
                remote_range_reads=itar_remote_range_reads,
            )
        return await run_in_thread(SequenceComponentGroupsReader._open_directory_store, component_store_upath)

    @staticmethod
    def _open_directory_store(component_store_upath: UPath) -> stores.Store:
        """Opens a directory-based component store (blocking: checks its existence and type)"""
        if not component_store_upath.exists():
            raise FileNotFoundError(f"Component store {component_store_upath} doesn't exist")
        if component_store_upath.is_file():
            # not a supported file-based store format
            raise RuntimeError(f"Unsupported file-based store format {component_store_upath}, expected .zarr.itar")
        return stores.ZarrStoreAdapter.directory(component_store_upath)

    def _add_component_store(
        self,
        component_store: stores.Store,
        component_store_path: UPath,
        open_consolidated: Union[bool, Literal["auto"]],
    ) -> None:
        """Opens the hierarchy of an opened component store and checks its sequence compatibility"""
        component_root = component_store.open_root_group(consolidated=open_consolidated)
        component_store.release_index_tail(self._itar_index_tail_retention)

        # Check sequence compatibility
        component_root_version = component_root.attr_str("version")
        if component_root_version not in [VERSION]:
            raise RuntimeError(
                f"Can't load V4 component store {component_store_path} with incompatible data version {component_root_version}"
            )

        component_store_sequence_id = component_root.attr_str("sequence_id")
        sequence_timestamp_interval_us = component_root.attr_dict("sequence_timestamp_interval_us")
        component_store_sequence_timestamp_interval_us = HalfClosedInterval(
            cast(int, sequence_timestamp_interval_us["start"]),
            cast(int, sequence_timestamp_interval_us["stop"]),
        )
        component_store_generic_meta_data = component_root.attr_dict("generic_meta_data")

        if not self._component_stores:
            self._sequence_id: str = component_store_sequence_id
            self._sequence_timestamp_interval_us = component_store_sequence_timestamp_interval_us
            self._generic_meta_data: JsonDocument = component_store_generic_meta_data
            self._version: str = component_root_version

        if not self._sequence_id == component_store_sequence_id:
            raise RuntimeError("Can't load component store from different sequences")
        if not self._sequence_timestamp_interval_us == component_store_sequence_timestamp_interval_us:
            raise RuntimeError("Can't load component store with different sequence timestamp intervals")
        if not self._generic_meta_data == component_store_generic_meta_data:
            raise RuntimeError("Can't load component store with different generic meta-data")
        if not self._version == component_root_version:
            raise RuntimeError("Can't load shards from different data versions")

        component_group_name = component_root.attr_str("component_group_name")
        if component_group_name in self._component_stores:
            raise RuntimeError(f"Component group {component_group_name} loaded multiple times")

        self._component_stores[component_group_name] = (component_root, component_store_path)

    def _check_version(self) -> None:
        # Check version-compatibility
        if self._version != VERSION:
            raise ValueError(f"Loading incompatible version {self._version}, supporting {VERSION} only")

    def reload_resources(self) -> None:
        """Trigger a reload of each store - useful to re-initialize file objects in multi-process settings"""
        for component_root, _ in self._component_stores.values():
            if (store := component_root.store) is not None:
                store.reload_resources()

    @property
    def sequence_id(self) -> str:
        return self._sequence_id

    @property
    def sequence_timestamp_interval_us(self) -> HalfClosedInterval:
        return self._sequence_timestamp_interval_us

    @property
    def generic_meta_data(self) -> JsonDocument:
        return self._generic_meta_data

    @property
    def component_store_paths(self) -> List[UPath]:
        return [path for _, path in self._component_stores.values()]

    def open_component_readers(
        self,
        component_reader_type: Type[CR],
    ) -> Dict[str, CR]:
        """Instantiates all component readers for the given component of all associated stores, identified by the component instance names"""

        ret = {}

        for component_root_group, _ in self._component_stores.values():
            if (component_name := component_reader_type.get_component_name()) not in component_root_group:
                continue

            # instantiate a reader for each of the components
            for component_instance_name, component_group in component_root_group.group(component_name).groups():
                if component_instance_name in ret:
                    raise RuntimeError(f"Component instance {component_instance_name} encountered multiple times")

                # check if the reader supports the component version (components of other versions are skipped, e.g.,
                # of newer versions of NCore: logged, as they are missing from the readers returned)
                if not component_reader_type.supports_component_version(
                    component_version := component_group.attr_str("component_version")
                ):
                    _logger.warning(
                        f"Skipping component {component_name!r} instance {component_instance_name!r}: version "
                        f"{component_version!r} is not supported by {component_reader_type.__qualname__} (written by "
                        "another version of NCore?)"
                    )
                    continue

                # each reader caches the nodes of its component
                cache = None if self._node_cache_size == 0 else nodes.NodeCache(self._node_cache_size)
                ret[component_instance_name] = component_reader_type(
                    component_instance_name, component_group.with_cache(cache)
                )

        return ret

    def get_sequence_meta(self) -> SequenceMeta:
        """Returns full sequence meta-data summary as a :class:`SequenceMeta` (json-serializable via
        :meth:`SequenceMeta.to_dict`, the JSON document :meth:`SequenceLoaderV4.get_sequence_meta` returns)"""

        # collect component names and instances per store and component
        component_stores_info: List[SequenceMeta.ComponentStoreMeta] = []
        for component_root_group, component_store_path in self._component_stores.values():
            components: Dict[str, Dict[str, SequenceMeta.ComponentInstanceMeta]] = {}
            for component_name, component in component_root_group.groups():
                # collect component names and instances
                component_instances: Dict[str, SequenceMeta.ComponentInstanceMeta] = {}
                for component_instance_name, component_instance in component.groups():
                    component_instances[component_instance_name] = SequenceMeta.ComponentInstanceMeta(
                        version=component_instance.attr_str("component_version"),
                        generic_meta_data=component_instance.attr_dict("generic_meta_data"),
                    )

                components[component_name] = component_instances

            component_stores_info.append(
                SequenceMeta.ComponentStoreMeta(
                    path=component_store_path.name,
                    md5=MD5Hasher.hash(component_store_path),
                    components=components,
                )
            )

        # combine with sequence-wide information
        return SequenceMeta(
            sequence_id=self._sequence_id,
            sequence_timestamp_interval_us=SequenceMeta.TimestampInterval(
                start=self._sequence_timestamp_interval_us.start,
                stop=self._sequence_timestamp_interval_us.stop,
            ),
            generic_meta_data=self._generic_meta_data,
            version=self._version,
            component_stores=component_stores_info,
        )


class ComponentWriter(ABC):
    """Base class for V4 component writers.

    Subclasses must implement :meth:`get_component_name` and
    :meth:`get_component_version`, and may override :meth:`finalize` to flush
    buffered data.  All timestamps stored by the writer must fall within the
    sequence's ``sequence_timestamp_interval_us`` time range (available as
    ``self._sequence_timestamp_interval_us``).
    """

    @staticmethod
    def _check_nonzero_dims(shape: Tuple[int, ...], dims: Tuple[int, ...], name: str) -> None:
        """Checks that the given dimensions of the shape of the named data are non-zero.

        Other dimensions are allowed to be zero (arrays with zero-sized dimensions are supported).

        Args:
            shape: The shape of the data.
            dims: Indices of the dimensions that MUST be non-zero (raises ValueError otherwise).
            name: Name of the data (for error messages).
        """
        for d in dims:
            if shape[d] == 0:
                raise ValueError(f"Dimension {d} of {name} must be non-zero, got shape {shape}")

    @staticmethod
    @abstractmethod
    def get_component_name() -> str:
        """Returns the base name of the component writer"""
        ...

    @staticmethod
    @abstractmethod
    def get_component_version() -> str:
        """Returns the version of the current component writer"""
        ...

    def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
        """Initializes a component writer targeting the given component group and sequence time interval"""

        self._group = component_group
        self._sequence_timestamp_interval_us = sequence_timestamp_interval_us

        # Initialized by the SequenceComponentGroupsWriter.register_component_writer()
        self._component_meta_data: JsonDocument = {}
        self._generic_data: Dict[str, np.ndarray] = {}
        self._generic_meta_data: JsonDocument = {}

    def set_generic_data(
        self,
        data: Dict[str, np.ndarray],
        meta_data: Optional[JsonDocumentLike] = None,
    ) -> "Self":
        """Attach named generic data arrays (and optional metadata) to this component, returns the writer.

        Parameters
        ----------
        data : Dict[str, np.ndarray]
            Named numpy arrays to store under the component's ``generic_data/`` group (overwrites
            existing arrays with the same name, if any).
        meta_data : Optional[JsonDocumentLike]
            Keys provided here **replace** any init-time / previous ``generic_meta_data``
            keys set during component registration or earlier method calls.
        """

        # Merge generic data: new data overwrites existing data with the same name
        self._generic_data.update(data)

        if meta_data is not None:
            # Merge generic_meta_data: init-time / set_generic_data meta overwrites
            self._generic_meta_data.update(to_json_document(meta_data))

        return self

    def finalize(self) -> None:
        """Overwrite to perform final operations after all user-data was written.

        Called by :meth:`SequenceComponentGroupsWriter.finalize` before
        component metadata is persisted.  Override to flush buffered data
        (e.g., create arrays / groups).
        """
        pass


class ComponentReader(ABC):
    """Base class for V4 component readers.

    Subclasses must implement :meth:`get_component_name` and
    :meth:`supports_component_version`.  The underlying component group is
    accessible as ``self._group``; component metadata is available via the
    :attr:`instance_name`, :attr:`component_version`, and
    :attr:`generic_meta_data` properties.
    """

    @staticmethod
    @abstractmethod
    def get_component_name() -> str:
        """Returns the base name of the current component"""

    @staticmethod
    @abstractmethod
    def supports_component_version(version: str) -> bool:
        """Returns true if the component version is supported by the reader"""

    def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
        """Initializes a component reader for a given component instance name and group"""
        self._instance_name = component_instance_name
        self._group = component_group

        # Preload component meta-data and generic data group (if existing)
        self._component_meta_data: JsonDocument = self._group.attrs
        self._generic_data_group: Optional[nodes.Group] = (
            self._group.group("generic_data") if "generic_data" in self._group else None
        )

    @property
    def instance_name(self) -> str:
        """The user-defined name that distinguishes this component instance from others of the same type."""
        return self._instance_name

    @property
    def component_version(self) -> str:
        """Returns the component version of the loaded component"""
        return cast(str, self._component_meta_data["component_version"])

    @property
    def generic_meta_data(self) -> JsonDocument:
        """Returns the generic meta data of the loaded component"""
        return cast(JsonDocument, self._component_meta_data["generic_meta_data"])

    def has_generic_data(self, name: str) -> bool:
        """Returns True if a named generic data array exists on this component"""
        return name in self._generic_data_group if self._generic_data_group is not None else False

    def get_generic_data_names(self) -> List[str]:
        """Returns the list of all generic data array names on this component"""
        return self._generic_data_group.keys() if self._generic_data_group is not None else []

    def get_generic_data(self, name: str) -> np.ndarray:
        """Returns a named generic data array from this component.

        Raises KeyError if the name does not exist.
        """
        return self._generic_data_array(name).read()

    async def get_generic_data_async(self, name: str) -> np.ndarray:
        """Asynchronous :meth:`get_generic_data`"""
        return await self._generic_data_array(name).read_async()

    def _generic_data_array(self, name: str) -> nodes.Array:
        if self._generic_data_group is None:
            raise KeyError("Component has no generic_data")
        if name in self._generic_data_group:
            return self._generic_data_group.array(name)
        raise KeyError(f"Generic data '{name}' not found. Available: {self.get_generic_data_names()}")


CW = TypeVar("CW", bound=ComponentWriter)
CR = TypeVar("CR", bound=ComponentReader)
P = ParamSpec("P")


class PosesComponent:
    """Represents a generic set of static / dynamic poses (rigid transformations) between named coordinate frames"""

    COMPONENT_NAME: str = "poses"

    @staticmethod
    def validate_frame_name(name: str) -> str:
        """Checks if the given name is a valid frame name (not empty or whitespace only), returns it if valid, raises
        ValueError otherwise"""
        if not name or name.isspace():
            raise ValueError(f"Frame '{name}' is invalid, must not be empty or contain whitespace")

        return name

    class Writer(ComponentWriter):
        """Poses data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component'"""
            return PosesComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current component writer"""
            return "v1"

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            """Initializes the current component writer targeting the given component group and sequence time interval"""
            super().__init__(component_group, sequence_timestamp_interval_us)

            # json-encoded static / dynamic poses by (source, target) frame names
            self.data: Dict[str, JsonDocument] = {"static_poses": {}, "dynamic_poses": {}}

        def finalize(self) -> None:
            """Actually store the json-encoded pose data"""

            self._group.create_group("static_poses", attributes=self.data["static_poses"])
            self._group.create_group("dynamic_poses", attributes=self.data["dynamic_poses"])

        def store_static_pose(
            self,
            source_frame_id: str,
            target_frame_id: str,
            pose: npt.NDArray[np.floating],  #: Source-to-target SE3 transformation (float32/64, [4,4])
        ) -> "Self":
            """Store a static pose (rigid transformation) between two named coordinate frames.

            Makes sure the inverse transformation is not already stored."""

            # Sanity checks
            if pose.shape != (4, 4):
                raise ValueError(f"pose must have shape (4, 4), got shape {np.shape(pose)}")
            if not np.issubdtype(pose.dtype, np.floating):
                raise ValueError(f"Poses must be of float type, got {pose.dtype}")
            if not np.all(pose[3, :] == [0.0, 0.0, 0.0, 1.0]):
                raise ValueError("Invalid SE3 transformation")

            key = (
                PosesComponent.validate_frame_name(source_frame_id),
                PosesComponent.validate_frame_name(target_frame_id),
            )
            inv_key = key[::-1]

            if key in self.data["static_poses"]:
                raise ValueError(f"Static pose {key} already exists")
            if inv_key in self.data["static_poses"]:
                raise ValueError(f"Inverse static pose {inv_key} already exists")

            self.data["static_poses"][str(key)] = {"pose": pose.tolist(), "dtype": str(pose.dtype)}

            return self

        def store_dynamic_pose(
            self,
            source_frame_id: str,
            target_frame_id: str,
            poses: npt.NDArray[np.floating],  #: Source-to-target SE3 transformation trajectory (float32/64, [N,4,4])
            timestamps_us: npt.NDArray[
                np.uint64
            ],  #: All source-to-target transformation timestamps of the trajectory (uint64, [N,])
            #: If 'True', require that the dynamic poses fully cover the sequence time range -
            # setting this to 'False' can result in non-interpolatable poses outside the sequence time range in
            # downstream applications and is not advisable unless necessary
            require_sequence_time_coverage: bool = True,
        ) -> "Self":
            """Store a trajectory of dynamic poses (time-dependent rigid transformations) between two named coordinate frames.

            Makes sure the inverse transformation is not already stored."""

            # Sanity / timestamp consistency checks
            if poses.shape[1:] != (4, 4):
                raise ValueError(f"poses must have shape[1:] (4, 4), got shape {np.shape(poses)}")
            if not np.issubdtype(poses.dtype, np.floating):
                raise ValueError(f"Poses must be of float type, got {poses.dtype}")
            if not np.all(poses[:, 3, :] == [0.0, 0.0, 0.0, 1.0]):
                raise ValueError("Invalid SE3 transformations")

            if timestamps_us.ndim != 1:
                raise ValueError(f"timestamps_us must be 1-dimensional, got ndim={timestamps_us.ndim}")
            if timestamps_us.dtype != np.dtype("uint64"):
                raise ValueError(f"timestamps_us must be of dtype uint64, got {timestamps_us.dtype}")

            if len(poses) != len(timestamps_us):
                raise ValueError(
                    f"poses and timestamps_us must have the same length, got {len(poses)} and {len(timestamps_us)}"
                )

            if len(poses) < 2:
                raise ValueError(
                    f"At least two poses required for a dynamic pose trajectory to support interpolation, got {len(poses)}"
                )

            if not np.all(np.diff(timestamps_us) > 0):
                raise ValueError("Timestamps must be strictly increasing")

            if not (
                timestamps_us[0].item() in self._sequence_timestamp_interval_us
                and timestamps_us[-1].item() in self._sequence_timestamp_interval_us
            ):
                raise ValueError("Dynamic poses samples must be fully contained in the sequence time range")

            if require_sequence_time_coverage:
                if timestamps_us[0] != self._sequence_timestamp_interval_us.start:
                    raise ValueError(
                        "Dynamic poses must cover the full sequence time range: the first timestamp "
                        f"{timestamps_us[0]} is after the sequence start time {self._sequence_timestamp_interval_us.start}"
                    )
                if timestamps_us[-1] != self._sequence_timestamp_interval_us.stop - 1:
                    raise ValueError(
                        "Dynamic poses must cover the full sequence time range: the last timestamp "
                        f"{timestamps_us[-1]} is before the sequence end time "
                        f"{self._sequence_timestamp_interval_us.stop - 1}"
                    )

            key = (
                PosesComponent.validate_frame_name(source_frame_id),
                PosesComponent.validate_frame_name(target_frame_id),
            )
            inv_key = key[::-1]

            if key in self.data["dynamic_poses"]:
                raise ValueError(f"Dynamic poses {key} already exists")
            if inv_key in self.data["dynamic_poses"]:
                raise ValueError(f"Inverse dynamic poses {inv_key} already exists")

            self.data["dynamic_poses"][str(key)] = {
                "poses": poses.tolist(),
                "timestamps_us": timestamps_us.tolist(),
                "dtype": str(poses.dtype),
            }

            return self

    class StaticPoseRecord(TypedDict):
        """The json-encoded data of a static pose"""

        pose: List[List[float]]
        dtype: str

    class DynamicPosesRecord(TypedDict):
        """The json-encoded data of dynamic poses"""

        poses: List[List[List[float]]]
        timestamps_us: List[int]
        dtype: str

    class Reader(ComponentReader):
        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return PosesComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def _static_poses(self) -> Dict[str, PosesComponent.StaticPoseRecord]:
            """Returns the json-encoded static poses data"""
            return cast(Dict[str, PosesComponent.StaticPoseRecord], self._group.group("static_poses").attrs)

        def _dynamic_poses(self) -> Dict[str, PosesComponent.DynamicPosesRecord]:
            """Returns the json-encoded dynamic poses data"""
            return cast(Dict[str, PosesComponent.DynamicPosesRecord], self._group.group("dynamic_poses").attrs)

        def get_static_poses(self) -> Generator[Tuple[Tuple[str, str], npt.NDArray[np.floating]]]:
            """Returns all static poses (rigid transformations) between named coordinate frames, if available"""

            for key, static_pose in self._static_poses().items():
                yield ast.literal_eval(key), np.array(static_pose["pose"], dtype=static_pose["dtype"])

        def get_dynamic_poses(
            self,
        ) -> Generator[Tuple[Tuple[str, str], Tuple[npt.NDArray[np.floating], npt.NDArray[np.uint64]]]]:
            """Returns all dynamic poses (time-dependent rigid transformations) between named coordinate frames, if available"""

            for key, dynamic_poses in self._dynamic_poses().items():
                yield (
                    ast.literal_eval(key),
                    (
                        np.array(dynamic_poses["poses"], dtype=dynamic_poses["dtype"]),
                        np.array(dynamic_poses["timestamps_us"], dtype=np.uint64),
                    ),
                )

        def get_static_pose(self, source_frame_id: str, target_frame_id: str) -> npt.NDArray[np.floating]:
            """Returns static pose (rigid transformation) between two named coordinate frames, if available (of the
            stored dtype, float32 / float64)"""

            if (
                static_pose := self._static_poses().get(
                    key := str(
                        (
                            PosesComponent.validate_frame_name(source_frame_id),
                            PosesComponent.validate_frame_name(target_frame_id),
                        )
                    )
                )
            ) is None:
                raise KeyError(f"Static pose {key} not found")

            return np.array(static_pose["pose"], dtype=static_pose["dtype"])

        def get_dynamic_pose(
            self, source_frame_id: str, target_frame_id: str
        ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.uint64]]:
            """Returns dynamic poses (time-dependent rigid transformations) between two named coordinate frames, if
            available (poses of the stored dtype, float32 / float64)"""

            if (
                dynamic_poses := self._dynamic_poses().get(
                    key := str(
                        (
                            PosesComponent.validate_frame_name(source_frame_id),
                            PosesComponent.validate_frame_name(target_frame_id),
                        )
                    )
                )
            ) is None:
                raise KeyError(f"Dynamic poses {key} not found")

            return np.array(dynamic_poses["poses"], dtype=dynamic_poses["dtype"]), np.array(
                dynamic_poses["timestamps_us"], dtype=np.uint64
            )


class IntrinsicsComponent:
    """Sensor intrinsic calibration data component"""

    COMPONENT_NAME: str = "intrinsics"

    class Writer(ComponentWriter):
        """Sensor intrinsics data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current intrinsic calibration component"""
            return IntrinsicsComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current intrinsic calibration component"""
            return "v1"

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            """Initializes the current component writer targeting the given component group and sequence time interval"""
            super().__init__(component_group, sequence_timestamp_interval_us)

            self._cameras_group = self._group.create_group("cameras")
            self._lidars_group = self._group.create_group("lidars")

        def store_camera_intrinsics(
            self,
            camera_id: str,
            # intrinsics
            camera_model_parameters: types.CameraModelParameters,
        ) -> "Self":
            """Store camera-associated intrinsics"""

            # Prepare meta-data containing the serialization of the mandatory camera model / optional external distortion parameters

            meta_data = types.encode_camera_model_parameters(camera_model_parameters)

            self._cameras_group.create_group(camera_id, attributes=meta_data)

            return self

        def store_lidar_intrinsics(
            self,
            lidar_id: str,
            # intrinsics
            lidar_model_parameters: types.LidarModelParameters,
        ) -> "Self":
            """Store lidar-associated intrinsics"""

            # Prepare meta-data containing the serialization of the mandatory lidar model
            meta_data = types.encode_lidar_model_parameters(lidar_model_parameters)

            self._lidars_group.create_group(lidar_id, attributes=meta_data)

            return self

    class Reader(ComponentReader):
        """Sensor intrinsics data component reader"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return IntrinsicsComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def get_camera_model_parameters(self, camera_id: str) -> types.CameraModelParameters:
            """Returns the camera model associated with the requested camera sensor"""
            return types.decode_camera_model_parameters(self._group.group(f"cameras/{camera_id}").attrs)

        def get_lidar_model_parameters(self, lidar_id: str) -> Optional[types.LidarModelParameters]:
            """Returns the lidar model associated with the requested lidar sensor"""
            if lidar_id not in self._group.group("lidars"):
                return None

            return types.decode_lidar_model_parameters(self._group.group(f"lidars/{lidar_id}").attrs)


class MasksComponent:
    """Sensor masks data component"""

    COMPONENT_NAME: str = "masks"

    class Writer(ComponentWriter):
        """Sensor masks data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current sensor masks component"""
            return MasksComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current sensor masks component"""
            return "v1"

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            """Initializes the current component writer targeting the given component group and sequence time interval"""
            super().__init__(component_group, sequence_timestamp_interval_us)

            self._cameras_group = self._group.create_group("cameras")

        def store_camera_masks(
            self,
            camera_id: str,
            # named camera sensor masks: encoded images (stored as they are) or arrays (stored as PNG)
            mask_images: Mapping[str, Union[EncodedImage, npt.NDArray[Any]]],
        ) -> "Self":
            """Store camera-associated masks: encoded images as they are, arrays encoded losslessly as PNG (bool
            [H, W], uint8 [H, W] / [H, W, 2 | 3 | 4], uint16 [H, W]; a trailing channel of size 1, as masks decode,
            allowed; other arrays raise ValueError). Encoding arrays requires Pillow (the ``pillow`` extra,
            :class:`~ncore.data.OptionalDependencyError` without it)."""

            # Encode arrays first: masks raising store nothing
            mask_images = {
                name: mask if isinstance(mask, EncodedImage) else _encode_png(np.asarray(mask), "Storing mask arrays")
                for name, mask in mask_images.items()
            }

            # Store mask names
            camera_grp = self._cameras_group.create_group(
                camera_id, attributes={"mask_names": list(mask_images.keys())}
            )

            # Store mask images (uncompressed, as already encoded)
            for mask_name, mask_image in mask_images.items():
                camera_grp.create_bytes_array(
                    mask_name, mask_image.data, attributes={"format": mask_image.encoding.codec.value}
                )

            return self

    class Reader(ComponentReader):
        """Sensor masks data component reader"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return MasksComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def get_camera_mask_names(self, camera_id: str) -> List[str]:
            """Returns all constant camera mask names"""

            return list(cast(List[str], self._group.group(f"cameras/{camera_id}").attrs.get("mask_names", [])))

        def _mask_array(self, camera_id: str, mask_name: str) -> nodes.Array:
            return self._group.array(f"cameras/{camera_id}/{mask_name}")

        def get_camera_encoded_mask(self, camera_id: str, mask_name: str) -> EncodedImage:
            """Returns a constant named camera mask as stored (e.g., to copy it to another sequence)"""
            mask_array = self._mask_array(camera_id, mask_name)
            return EncodedImage(mask_array.read_bytes(), mask_array.attr_str("format"))

        async def get_camera_encoded_mask_async(self, camera_id: str, mask_name: str) -> EncodedImage:
            """Asynchronous :meth:`get_camera_encoded_mask`"""
            mask_array = self._mask_array(camera_id, mask_name)
            return EncodedImage(await mask_array.read_bytes_async(), mask_array.attr_str("format"))

        def get_camera_encoded_masks(self, camera_id: str) -> Dict[str, EncodedImage]:
            """Returns all constant named camera masks as stored (see :meth:`get_camera_encoded_mask`)"""
            return {
                name: self.get_camera_encoded_mask(camera_id, name) for name in self.get_camera_mask_names(camera_id)
            }

        async def get_camera_encoded_masks_async(self, camera_id: str) -> Dict[str, EncodedImage]:
            """Asynchronous :meth:`get_camera_encoded_masks` (read concurrently)"""
            names = self.get_camera_mask_names(camera_id)
            masks = await asyncio.gather(*(self.get_camera_encoded_mask_async(camera_id, name) for name in names))
            return dict(zip(names, masks))

        def get_camera_mask(
            self, camera_id: str, mask_name: str, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Returns a constant named camera mask, its stored values decoded (see :mod:`ncore.data.camera_codecs`)"""
            return self.get_camera_encoded_mask(camera_id, mask_name).decode(decoders, form=ImageForm.NATIVE)

        async def get_camera_mask_async(
            self, camera_id: str, mask_name: str, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Asynchronous :meth:`get_camera_mask` (decoded on a worker thread)"""
            image = await self.get_camera_encoded_mask_async(camera_id, mask_name)
            return await run_in_thread(image.decode, decoders, form=ImageForm.NATIVE)

        def get_camera_masks(
            self, camera_id: str, *, decoders: Optional[CameraDecoders] = None
        ) -> Dict[str, DecodedImage]:
            """Returns all constant named camera masks (see :meth:`get_camera_mask`)"""
            return {
                name: self.get_camera_mask(camera_id, name, decoders=decoders)
                for name in self.get_camera_mask_names(camera_id)
            }

        async def get_camera_masks_async(
            self, camera_id: str, *, decoders: Optional[CameraDecoders] = None
        ) -> Dict[str, DecodedImage]:
            """Asynchronous :meth:`get_camera_masks` (read concurrently)"""
            names = self.get_camera_mask_names(camera_id)
            masks = await asyncio.gather(
                *(self.get_camera_mask_async(camera_id, name, decoders=decoders) for name in names)
            )
            return dict(zip(names, masks))


class BaseSensorComponentWriter(ComponentWriter):
    """Base class for all sensor component writers"""

    @staticmethod
    def _frame_id(
        # end-of-frame timestamp, or start-of-frame / end-of-frame timestamps
        timestamps_us: Union[int, npt.NDArray[np.uint64]],
    ) -> int:
        """Returns the frame ID (the end-of-frame timestamp) of a frame"""

        if isinstance(timestamps_us, np.ndarray):
            return cast(np.ndarray, timestamps_us)[1].item()  # end-of-frame timestamp is frame ID

        return timestamps_us

    def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
        """Initializes the current component writer targeting the given component group and sequence time interval"""
        super().__init__(component_group, sequence_timestamp_interval_us)

        self._frames_group = self._group.create_group("frames")

        self._frames_timestamps_us: Dict[
            int, int
        ] = {}  # collect end-of-frame timestamps mapping to start of frame timestamps

    def finalize(self) -> None:
        """Perform final operations after all user-data was written to the sensor component"""

        # Collect all frame timestamps to be stored as global property (supporting no frames at all and out-of-order frames)
        frames_timestamps_us = np.array(
            [(self._frames_timestamps_us[end], end) for end in sorted(self._frames_timestamps_us.keys())],
            dtype=np.uint64,
        ).reshape((-1, 2))

        # Validate all start/end-of-frame timestamps to be monotonically increasing
        if not np.all(frames_timestamps_us[:-1, 0] < frames_timestamps_us[1:, 0]):
            raise ValueError("Start of frame timestamps are not monotonically increasing")
        if not np.all(frames_timestamps_us[:-1, 1] < frames_timestamps_us[1:, 1]):
            raise ValueError("End of frame timestamps are not monotonically increasing")

        # Store as meta-data of frames group
        self._frames_group.update_attrs({"frames_timestamps_us": frames_timestamps_us.tolist()})

    def _get_frame_group(
        self,
        # end-of-frame timestamp, or start-of-frame / end-of-frame timestamps
        timestamps_us: Union[int, npt.NDArray[np.uint64]],
    ) -> nodes.Group:
        """Returns the group of a frame, initializing it if required"""

        return self._frames_group.require_group(str(self._frame_id(timestamps_us)))

    def _store_base_frame(
        self,
        # start-of-frame / end-of-frame timestamps
        frame_timestamps_us: npt.NDArray[np.uint64],
        # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data (None: empty)
        generic_data: Optional[Dict[str, npt.NDArray[Any]]],
        generic_meta_data: Optional[JsonDocumentLike],
    ) -> nodes.Group:
        # Sanity / timestamp consistency checks
        if np.shape(frame_timestamps_us) != (2,):
            raise ValueError(f"frame_timestamps_us must have shape (2,), got shape {np.shape(frame_timestamps_us)}")
        if frame_timestamps_us.dtype != np.dtype("uint64"):
            raise ValueError(f"frame_timestamps_us must be of dtype uint64, got {frame_timestamps_us.dtype}")
        if frame_timestamps_us[1] < frame_timestamps_us[0]:
            raise ValueError(
                f"Frame end timestamp must not precede the frame start timestamp, got {frame_timestamps_us}"
            )

        if frame_timestamps_us[0].item() not in self._sequence_timestamp_interval_us:
            raise ValueError("Frame start timestamp must be contained in the sequence time range")
        if frame_timestamps_us[1].item() not in self._sequence_timestamp_interval_us:
            raise ValueError("Frame end timestamp must be contained in the sequence time range")

        # Initialize frame group
        frame_group = self._get_frame_group(frame_timestamps_us)

        # Store timestamp data
        if frame_timestamps_us[1].item() in self._frames_timestamps_us:
            raise ValueError("Frame with the same end-of-frame timestamp already exists")
        self._frames_timestamps_us[frame_timestamps_us[1].item()] = frame_timestamps_us[0].item()

        # Store additional generic frame data and meta-data (not dimension / dtype checked)
        frame_generic_data_group = frame_group.create_group(
            "generic_data", attributes=unpack_optional(generic_meta_data, default={})
        )
        for name, value in unpack_optional(generic_data, default={}).items():
            # we are not accessing sub-ranges, so store a single chunk - use the default compression,
            # which is fast to decode on modern hardware
            frame_generic_data_group.create_array(name, value, chunks="single")

        return frame_group


class BaseSensorComponentReader(ComponentReader):
    """Base class for all sensor component readers"""

    def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
        """Initializes a component reader for a given component instance name and group"""
        super().__init__(component_instance_name, component_group)

        if "frames" not in self._group:
            raise RuntimeError("Sensor component doesn't contain any frames")

        # preload frame timestamps and create map
        self._frames_timestamps_us = np.array(
            self._group.group("frames").attr_list("frames_timestamps_us"), dtype=np.uint64
        ).reshape((-1, 2))
        self._frames_timestamps_us.setflags(write=False)
        self._frame_end_to_frame_timestamps_us = {
            end: np.array([self._frames_timestamps_us[i, 0], end], dtype=np.uint64)
            for i, end in enumerate(self._frames_timestamps_us[:, 1])
        }
        # the index of each frame (its row of the frame timestamps) by its end-of-frame timestamp
        self._frame_end_to_frame_index: Dict[int, int] = {
            int(end): i for i, end in enumerate(self._frames_timestamps_us[:, 1])
        }

    @staticmethod
    def _frame_path(
        # end-of-frame timestamp, or start-of-frame / end-of-frame timestamps
        timestamps_us: Union[int, npt.NDArray[np.uint64]],
        # optional name of a frame member
        name: Optional[str] = None,
    ) -> str:
        """Returns the path of a frame group (or of one of its members) within the component group"""

        frame_path = f"frames/{BaseSensorComponentWriter._frame_id(timestamps_us)}"

        return frame_path if name is None else f"{frame_path}/{name}"

    def _get_frame_group(
        self,
        # end-of-frame timestamp, or start-of-frame / end-of-frame timestamps
        timestamps_us: Union[int, npt.NDArray[np.uint64]],
    ) -> nodes.Group:
        """Returns the group of a frame"""

        return self._group.group(self._frame_path(timestamps_us))

    def _get_frame_generic_data_group(self, timestamp_us: int) -> nodes.Group:
        """Returns the generic data group of a frame"""

        return self._group.group(self._frame_path(timestamp_us, "generic_data"))

    @property
    def frames_timestamps_us(self) -> npt.NDArray[np.uint64]:
        """The start / end timestamps of all frames [(N,2) array, read-only, loaded when opening the reader]"""
        return self._frames_timestamps_us

    @property
    def frames_count(self) -> int:
        return len(self._frames_timestamps_us)

    def get_frame_timestamps_us(self, timestamp_us: int) -> npt.NDArray[np.uint64]:
        return self._frame_end_to_frame_timestamps_us[timestamp_us]

    def _frame_index(self, timestamp_us: int) -> int:
        """The index of a frame (its row of :attr:`frames_timestamps_us`) by its end-of-frame timestamp, KeyError for
        other timestamps"""
        if (index := self._frame_end_to_frame_index.get(timestamp_us)) is None:
            raise KeyError(f"No frame with end-of-frame timestamp {timestamp_us}")
        return index

    # Generic per-frame data
    def get_frame_generic_data_names(self, timestamp_us: int) -> List[str]:
        """List of all generic frame-data names"""

        return self._get_frame_generic_data_group(timestamp_us).keys()

    def has_frame_generic_data(self, timestamp_us: int, name: str) -> bool:
        """Signals if named generic frame-data exists"""

        # A lookup of the name in the frame's generic data group, not a listing of all its names: listings are more
        # expensive with all backends, and listings of hierarchies opened without consolidated metadata scan the keys
        # of all records of the store (milliseconds per listing for large sequences), while a lookup checks the node
        # metadata keys of the name only.
        return name in self._get_frame_generic_data_group(timestamp_us)

    def get_frame_generic_data(self, timestamp_us: int, name: str) -> npt.NDArray[Any]:
        """Returns generic frame-data for a specific frame and name"""

        return self._get_frame_generic_data_group(timestamp_us).array(name).read()

    async def get_frame_generic_data_async(self, timestamp_us: int, name: str) -> npt.NDArray[Any]:
        """Asynchronous :meth:`get_frame_generic_data`"""

        return await self._get_frame_generic_data_group(timestamp_us).array(name).read_async()

    def get_frame_generic_meta_data(self, timestamp_us: int) -> JsonDocument:
        """Returns generic frame meta-data for a specific frame"""

        return self._get_frame_generic_data_group(timestamp_us).attrs


class BaseRayBundleSensorComponentWriter(BaseSensorComponentWriter):
    """Base class for all ray bundle sensor component writers"""

    def _store_frame_ray_bundle(
        self,
        # start-of-frame / end-of-frame timestamps
        frame_timestamps_us: npt.NDArray[np.uint64],
        # number of rays and returns per ray
        n_rays: int,
        n_returns: int,
        # per-ray data components with N leading dimension along with chunk specifiers
        ray_data: Dict[str, Tuple[npt.NDArray[Any], Tuple[int, ...]]],
        # per-return data components with (R, N) leading dimension along with chunk specifiers. Non-existing values are indicated via NaNs
        return_data: Dict[str, Tuple[npt.NDArray[np.float32], Tuple[int, ...]]],
    ) -> None:
        ## Initialize ray bundle group
        frame_group = self._get_frame_group(frame_timestamps_us)
        ray_bundle_group = frame_group.create_group("ray_bundle", attributes={"n_rays": n_rays})

        # Store per-ray data (zero-sized chunk dimensions are clamped to 1, default compression is fast to decode on
        # modern hardware)
        for name, (ray_data_data, chunks) in ray_data.items():
            if len(ray_data_data) != n_rays:
                raise ValueError(f"{name} doesn't have the required ray count {n_rays}, got {len(ray_data_data)}")
            ray_bundle_group.create_array(name, ray_data_data, chunks=chunks)

        ## Initialize ray bundle returns group
        ray_bundle_returns_group = frame_group.create_group("ray_bundle_returns", attributes={"n_returns": n_returns})

        # Store per-return data
        absent_mask = None
        for name, (return_data_data, chunks) in return_data.items():
            if return_data_data.shape[:2] != (n_returns, n_rays):
                raise ValueError(
                    f"{name} doesn't have the required return / ray count {(n_returns, n_rays)}, got shape "
                    f"{return_data_data.shape}"
                )

            # Determine local absent mask from NaN values,
            # which needs to be consistent over all dimensions of a return
            local_absent_mask = np.isnan(return_data_data)
            if return_data_data.ndim > 2:
                # reduce over all additional dimensions and check for consistency
                d_axes = tuple(range(2, return_data_data.ndim))
                all_nan = local_absent_mask.all(axis=d_axes)
                any_nan = local_absent_mask.any(axis=d_axes)
                if not np.array_equal(all_nan, any_nan):
                    raise ValueError(
                        f"Partial NaN detected at positions: {np.argwhere(all_nan != any_nan)[:5].tolist()} in higher-dimensional return data {name}"
                    )
                local_absent_mask = all_nan

            if local_absent_mask.shape != (n_returns, n_rays):
                raise ValueError(f"Invalid NaN mask shape {local_absent_mask.shape} for return data {name}")

            if absent_mask is None:
                # initialize absent mask from first return data
                absent_mask = local_absent_mask
            else:
                # validate absent mask consistency
                if not np.array_equal(absent_mask, local_absent_mask):
                    raise ValueError(f"Inconsistent NaN masks in return data {name}")

            ray_bundle_returns_group.create_array(name, return_data_data, chunks=chunks)

        if absent_mask is None:
            # Initialize empty absent mask if no per-return data was provided
            absent_mask = np.full((n_returns, n_rays), fill_value=False, dtype=bool)

        valid_mask_packed = np.packbits(~absent_mask)

        # we are not accessing sub-ranges, so store a single chunk
        frame_group.create_array(
            "ray_bundle_returns_valid_mask_packed",
            valid_mask_packed,
            chunks="single",
            attributes={"n_returns": n_returns, "n_rays": n_rays},
        )


class BaseRayBundleSensorComponentReader(BaseSensorComponentReader):
    """Base class for all ray bundle sensor component readers"""

    # per-ray data
    def _get_ray_bundle_group(self, timestamp_us: int) -> nodes.Group:
        """Returns the ray bundle group of a frame"""

        return self._group.group(self._frame_path(timestamp_us, "ray_bundle"))

    def get_frame_ray_bundle_count(self, timestamp_us: int) -> int:
        """Returns the number of rays and ray returns for a specific frame"""

        return self._get_ray_bundle_group(timestamp_us).attr_int("n_rays")

    def get_frame_ray_bundle_data_names(self, timestamp_us: int) -> List[str]:
        """List of all ray bundle data names for a frame"""

        return self._get_ray_bundle_group(timestamp_us).keys()

    def has_frame_ray_bundle_data(self, timestamp_us: int, name: str) -> bool:
        """Signals if named ray bundle data exists for a frame"""

        return name in self._get_ray_bundle_group(timestamp_us)

    def get_frame_ray_bundle_data(self, timestamp_us: int, name: str) -> npt.NDArray[Any]:
        """Returns named ray bundle data for a frame"""

        return self._get_ray_bundle_group(timestamp_us).array(name).read()

    async def get_frame_ray_bundle_data_async(self, timestamp_us: int, name: str) -> npt.NDArray[Any]:
        """Asynchronous :meth:`get_frame_ray_bundle_data`"""

        return await self._get_ray_bundle_group(timestamp_us).array(name).read_async()

    # per-ray return data
    def _get_ray_bundle_returns_group(self, timestamp_us: int) -> nodes.Group:
        """Returns the ray bundle returns group of a frame"""

        return self._group.group(self._frame_path(timestamp_us, "ray_bundle_returns"))

    def get_frame_ray_bundle_return_count(self, timestamp_us: int) -> int:
        """Returns the number of ray returns for a specific frame"""

        return self._get_ray_bundle_returns_group(timestamp_us).attr_int("n_returns")

    def get_frame_ray_bundle_return_data_names(self, timestamp_us: int) -> List[str]:
        """List of all ray bundle return data names for a frame"""

        return self._get_ray_bundle_returns_group(timestamp_us).keys()

    def has_frame_ray_bundle_return_data(self, timestamp_us: int, name: str) -> bool:
        """Signals if named ray bundle return data exists for a frame"""

        return name in self._get_ray_bundle_returns_group(timestamp_us)

    def get_frame_ray_bundle_return_valid_mask(self, timestamp_us: int) -> npt.NDArray[np.bool_]:
        """Returns the per-ray return valid mask for a frame"""

        valid_mask_packed = self._valid_mask_packed_array(timestamp_us)
        return self._unpack_valid_mask(valid_mask_packed, valid_mask_packed.read())

    async def get_frame_ray_bundle_return_valid_mask_async(self, timestamp_us: int) -> npt.NDArray[np.bool_]:
        """Asynchronous :meth:`get_frame_ray_bundle_return_valid_mask`"""

        valid_mask_packed = self._valid_mask_packed_array(timestamp_us)
        return self._unpack_valid_mask(valid_mask_packed, await valid_mask_packed.read_async())

    def _valid_mask_packed_array(self, timestamp_us: int) -> nodes.Array:
        return self._group.array(self._frame_path(timestamp_us, "ray_bundle_returns_valid_mask_packed"))

    @staticmethod
    def _unpack_valid_mask(valid_mask_packed: nodes.Array, packed: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
        n_returns, n_rays = valid_mask_packed.attr_int("n_returns"), valid_mask_packed.attr_int("n_rays")
        return np.unpackbits(packed, count=n_returns * n_rays).astype(np.bool_).reshape((n_returns, n_rays))

    def get_frame_ray_bundle_return_data(
        self, timestamp_us: int, name: str, return_index: Optional[int]
    ) -> npt.NDArray[np.float32]:
        """Returns named ray bundle return data for a frame, optionally indexed by return index to accelerate data-retrieval"""

        # only references the underlying array, don't load its data yet
        return_array = self._get_ray_bundle_returns_group(timestamp_us).array(name)

        if return_index is None:
            return return_array.read()  # load all returns
        else:
            return return_array.read((return_index, Ellipsis))  # load specific return only

    async def get_frame_ray_bundle_return_data_async(
        self, timestamp_us: int, name: str, return_index: Optional[int]
    ) -> npt.NDArray[np.float32]:
        """Asynchronous :meth:`get_frame_ray_bundle_return_data`"""

        return_array = self._get_ray_bundle_returns_group(timestamp_us).array(name)
        if return_index is None:
            return await return_array.read_async()
        return await return_array.read_async((return_index, Ellipsis))


class _VideoStreamFrame(Protocol):
    """A packet of a video to store, and the frame of its component it is (None, or timestamps outside of the sequence
    time range: a decode-only packet)"""

    @property
    def packet(self) -> VideoPacket: ...

    @property
    def frame_timestamps_us(self) -> Optional[npt.NDArray[np.uint64]]: ...


#: The frame type of the caller of :meth:`_VideoStream.Writer.store`: its own frames (e.g., with per-frame data), each
#: handed back to its ``store_frame`` with the frame's timestamps when the frame is stored as a frame of the component
_FrameT = TypeVar("_FrameT", bound=_VideoStreamFrame)


class _VideoStream:
    """The storage of a video stream in a ``video`` group: its packets GOP-wise as recorded (H.264 / HEVC / AV1, without
    re-encoding), with its packet index in the store's consolidated metadata (see :ref:`data_formats`).

    The building block of components storing their frames as video: the component stores its frames (timestamps,
    per-frame data), the stream the video of the frames, frames by frame index (the rank of their end-of-frame
    timestamps).
    """

    class _PacketIndexColumns:
        """The columns of the stored packet index: a row per packet, in decode order"""

        NAMES = ("gop", "offset", "size", "frame_index", "display_rank")
        GOP, OFFSET, SIZE, FRAME_INDEX, DISPLAY_RANK = range(len(NAMES))

    class Writer:
        """Stores a video stream (see :meth:`store`)"""

        class _StoredPacket(NamedTuple):
            """A video packet as stored"""

            data: bytes
            #: The start / end timestamps of the packet's frame, None for decode-only packets
            frame_timestamps_us: Optional[Tuple[int, int]]
            display_rank: int

            @property
            def frame_id(self) -> Optional[int]:
                """The ID (end-of-frame timestamp) of the packet's frame, None for decode-only packets"""
                return None if self.frame_timestamps_us is None else self.frame_timestamps_us[1]

        @dataclass
        class _PendingGop:
            """A complete GOP, not stored yet"""

            packets: List[_VideoStream.Writer._StoredPacket]
            #: Whether clips of the GOP decode from the previous GOP (open GOPs after a stored GOP)
            decodes_from_previous_gop: bool = False

            @property
            def has_frames(self) -> bool:
                return any(packet.frame_id is not None for packet in self.packets)

            @property
            def is_open(self) -> bool:
                """Whether the GOP has leading frames: displayed before its keyframe, they may reference the previous
                GOP"""
                keyframe_rank = self.packets[0].display_rank
                return any(packet.display_rank < keyframe_rank for packet in self.packets[1:])

        class _IndexedPacket(NamedTuple):
            """A row of the packet index (frame IDs become frame indices when finalized)"""

            gop: int
            #: The byte offset of the packet in its GOP
            offset: int
            size: int
            frame_id: Optional[int]
            display_rank: int

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            self._sequence_timestamp_interval_us = sequence_timestamp_interval_us
            self._video_group = component_group.create_group("video")
            self._gops_group = self._video_group.create_group("gops")
            self._video_attrs: Optional[JsonDocument] = None
            self._packets: List[_VideoStream.Writer._IndexedPacket] = []
            self._gop_decode_start: List[int] = []

        def store(
            self,
            encoding: VideoEncoding,
            codec_config: bytes,
            frames: Iterable[_FrameT],
            store_frame: Callable[[_FrameT, npt.NDArray[np.uint64]], None],
        ) -> None:
            """Stores the video: its packets in decode order, starting with a keyframe, each with the frame it is
            (consumed lazily, holding two GOPs in memory at a time).

            Packets with frame timestamps are frames, stored by ``store_frame`` (with their timestamps); packets without
            (None) are stored as decode-only packets where needed to decode frames. GOPs without frames are dropped,
            except before open GOPs with frames. Leading frames of an open first GOP can't be decoded and are
            decode-only. Raises ValueError for frames with timestamps outside of the sequence time range.
            """
            if self._video_attrs is not None:
                raise ValueError("The video of a camera is stored once")
            if not codec_config:
                raise ValueError("Missing codec configuration (parameter sets / sequence header)")
            # The stream's format is the one its configuration states, also in in-band configurations of packets
            stated = replace(VideoEncoding.parse(encoding.codec, codec_config), color=encoding.color)
            if encoding != stated:
                raise ValueError(f"The encoding {encoding} doesn't match its codec configuration ({stated})")
            encoding._check_supported()
            self._video_attrs = {
                "encoding": encoding._to_attrs(),
                "codec_config": base64.b64encode(codec_config).decode("ascii"),
            }
            # The digest of the video data: everything determining the decoded images and timestamps of its frames,
            # hashed while storing (the encoding and codec configuration, then each stored GOP and packet)
            self._video_hash = hashlib.sha256()
            for part in (json.dumps(self._video_attrs["encoding"], sort_keys=True).encode(), codec_config):
                self._video_hash.update(len(part).to_bytes(8, "little") + part)
            # A GOP is stored once the next one is known: whether it is needed depends on the next GOP
            previous: Optional[_VideoStream.Writer._PendingGop] = None
            gop: List[_VideoStream.Writer._StoredPacket] = []
            ranks: Set[int] = set()
            first_rank: Optional[int] = None
            for frame in frames:
                packet = frame.packet
                self._check_frame(frame, stated, is_first=first_rank is None, ranks=ranks)
                if first_rank is None:
                    first_rank = packet.display_rank
                if packet.is_keyframe and gop:
                    previous = self._finish_gop(previous, self._PendingGop(gop))
                    gop = []
                # Leading frames of the first GOP reference frames before the video: they can't be decoded
                decodable = previous is not None or packet.display_rank >= first_rank
                frame_timestamps_us = None
                timestamps = frame.frame_timestamps_us
                if timestamps is not None and not all(
                    int(timestamp_us) in self._sequence_timestamp_interval_us for timestamp_us in timestamps
                ):
                    raise ValueError(
                        f"The frame of display rank {packet.display_rank} ({[int(t) for t in timestamps]}) is outside "
                        f"of the sequence time range {self._sequence_timestamp_interval_us} (make frames outside of it "
                        "decode-only explicitly)"
                    )
                if timestamps is not None and decodable:
                    store_frame(frame, timestamps)
                    frame_timestamps_us = (int(timestamps[0]), int(timestamps[1]))
                gop.append(self._StoredPacket(packet.data, frame_timestamps_us, packet.display_rank))
            if gop:
                previous = self._finish_gop(previous, self._PendingGop(gop))
            if previous is not None and previous.has_frames:
                self._store_gop(previous)
            self._video_attrs["video_data_digest"] = self._video_hash.hexdigest()

        @staticmethod
        def _check_frame(frame: _VideoStreamFrame, encoding: VideoEncoding, is_first: bool, ranks: Set[int]) -> None:
            """Raises ValueError for frames that can't follow the frames before them (``ranks``: their display ranks,
            updated)"""
            packet = frame.packet
            if not packet.data:
                raise ValueError("Video packets must not be empty")
            for in_band in VideoEncoding._in_band_encodings(encoding.codec, packet.data):
                if replace(in_band, color=encoding.color) != encoding:
                    raise ValueError(
                        f"The video changes its format mid-stream ({in_band} after {encoding}): videos are stored in "
                        "one format (split the recording)"
                    )
            if is_first and not packet.is_keyframe:
                raise ValueError("The first packet of a video must be a keyframe")
            if packet.display_rank in ranks:
                raise ValueError(f"Duplicate display rank {packet.display_rank} of video packets")
            ranks.add(packet.display_rank)
            timestamps = frame.frame_timestamps_us
            if timestamps is not None and (np.shape(timestamps) != (2,) or timestamps.dtype != np.uint64):
                raise ValueError(f"frame_timestamps_us must be a uint64 array of shape (2,), got {timestamps!r}")

        def _finish_gop(
            self, previous: Optional[_VideoStream.Writer._PendingGop], gop: _VideoStream.Writer._PendingGop
        ) -> _VideoStream.Writer._PendingGop:
            """Stores the GOP before a complete GOP if it is needed, returning the complete GOP (stored once the GOP
            after it is complete).

            GOPs without frames are stored too if the next GOP is open and has frames: its leading frames reference
            the previous GOP, so its clips decode from there.
            """
            previous_stored = previous is not None and (previous.has_frames or (gop.is_open and gop.has_frames))
            if previous is not None and previous_stored:
                self._store_gop(previous)
            gop.decodes_from_previous_gop = gop.is_open and previous_stored
            return gop

        def _store_gop(self, gop: _VideoStream.Writer._PendingGop) -> None:
            index, offset = len(self._gop_decode_start), 0
            # The GOP structure (with the packets' sizes and order: the packet index), then each packet: its data,
            # display rank and frame timestamps (-1: decode-only)
            self._video_hash.update(struct.pack("<?q", gop.decodes_from_previous_gop, len(gop.packets)))
            for packet in gop.packets:
                start_us, end_us = packet.frame_timestamps_us or (-1, -1)
                self._video_hash.update(struct.pack("<qqqq", len(packet.data), packet.display_rank, start_us, end_us))
                self._video_hash.update(packet.data)
            for packet in gop.packets:
                self._packets.append(
                    self._IndexedPacket(index, offset, len(packet.data), packet.frame_id, packet.display_rank)
                )
                offset += len(packet.data)
            self._gop_decode_start.append(index - 1 if gop.decodes_from_previous_gop else index)
            self._gops_group.create_bytes_array(str(index), b"".join(packet.data for packet in gop.packets))

        @property
        def video_data_digest(self) -> str:
            """The SHA-256 digest (hex) of the stored video data (raises ValueError if the video wasn't stored)"""
            if self._video_attrs is None:
                raise ValueError("The video needs to be stored before its digest is known")
            return cast(str, self._video_attrs["video_data_digest"])

        def finalize(self) -> None:
            """Stores the packet index (raises ValueError if the video wasn't stored)"""
            if self._video_attrs is None:
                raise ValueError("The video needs to be stored (store_video) before finalizing")
            columns = _VideoStream._PacketIndexColumns
            # Frame indices are the ranks of the frames' end-of-frame timestamps (frame IDs)
            frame_ids = sorted(packet.frame_id for packet in self._packets if packet.frame_id is not None)
            frame_indices = {frame_id: index for index, frame_id in enumerate(frame_ids)}
            packets = np.array(
                [
                    (
                        packet.gop,
                        packet.offset,
                        packet.size,
                        frame_indices.get(packet.frame_id, -1),
                        packet.display_rank,
                    )
                    for packet in self._packets
                ],
                dtype=np.int64,
            ).reshape(-1, len(columns.NAMES))
            frames = packets[packets[:, columns.FRAME_INDEX] >= 0]
            frame_indices_in_display_order = frames[np.argsort(frames[:, columns.DISPLAY_RANK]), columns.FRAME_INDEX]
            if np.any(np.diff(frame_indices_in_display_order) <= 0):
                raise ValueError("The display order of video frames doesn't match the order of their timestamps")
            # The index is part of the consolidated metadata: opening the component reads no arrays
            self._video_group.update_attrs(
                {
                    **self._video_attrs,
                    "gop_decode_start": self._gop_decode_start,
                    "packets": packets.tolist(),
                }
            )

    class Reader:
        """Reads a stored video stream: encoded clips of frames by their end-of-frame timestamps, and decoded images via
        a :class:`~ncore.data.camera_codecs.VideoFrameCache` (see :meth:`set_video_frame_cache`).

        Frames are addressed by their end-of-frame timestamps; internally (the packet index, clips, the frame cache)
        by their frame index, the rank of their end-of-frame timestamp.
        """

        class _GopReads:
            """The executor reading the GOPs of synchronous multi-GOP reads concurrently (created on first use,
            re-created in forked processes: their executor threads don't exist there)"""

            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
                self._pid: Optional[int] = None

            def executor(self) -> concurrent.futures.ThreadPoolExecutor:
                with self._lock:
                    if self._executor is None or self._pid != os.getpid():
                        # Threads waiting on storage, not computing: as many as reads of remote GOPs overlap usefully
                        self._executor = concurrent.futures.ThreadPoolExecutor(
                            max_workers=16, thread_name_prefix="ncore_gops"
                        )
                        self._pid = os.getpid()
                    return self._executor

        #: The executor of the concurrent GOP reads of all video stream readers (of the process)
        _gop_reads = _GopReads()

        def __init__(
            self,
            component_group: nodes.Group,
            frames_end_timestamps_us: npt.NDArray[np.uint64],
            frame_end_to_frame_index: Dict[int, int],
            instance_name: str,
        ) -> None:
            video_group = component_group.group("video")
            # The end-of-frame timestamps of the frames, ascending, and the frame index of each (its rank), both of the
            # component reader (built once by it)
            self._frames_end_timestamps_us = frames_end_timestamps_us
            self._frame_end_to_frame_index = frame_end_to_frame_index
            self._frames_count = frames_count = len(frames_end_timestamps_us)
            self._gops_group = video_group.group("gops")
            self._encoding = VideoEncoding._from_attrs(video_group.attr_dict("encoding"))
            self._codec_config = base64.b64decode(video_group.attr_str("codec_config"))
            self._gop_decode_start = [int(gop) for gop in cast(List[int], video_group.attr_list("gop_decode_start"))]
            index = video_group.attr_list("packets")
            columns = _VideoStream._PacketIndexColumns
            # An index of another shape raises ValueError
            self._packets = packets = np.array(index, dtype=np.int64).reshape(len(index), len(columns.NAMES))
            frame_packets = np.nonzero(packets[:, columns.FRAME_INDEX] >= 0)[0]
            if not np.array_equal(np.sort(packets[frame_packets, columns.FRAME_INDEX]), np.arange(frames_count)):
                raise ValueError(f"The video index of {instance_name!r} doesn't match its frames")
            # The packet of each frame, and the first packet of each GOP (and the end of the last)
            self._frame_packets = np.empty(len(frame_packets), dtype=np.int64)
            self._frame_packets[packets[frame_packets, columns.FRAME_INDEX]] = frame_packets
            gops = np.arange(len(self._gop_decode_start) + 1)
            self._gop_packet_starts = np.searchsorted(packets[:, columns.GOP], gops)
            # The identity of the video for frame caches: the digest of its video data, written with it, which covers
            # the packet index and GOP decode starts too (the GOP structure, packet sizes and order, frame timestamps)
            self._video_data_digest = video_group.attr_str("video_data_digest")
            self.set_video_frame_cache(VideoFrameCache())

        @property
        def encoding(self) -> VideoEncoding:
            """The encoding of the video"""
            return self._encoding

        @property
        def video_data_digest(self) -> str:
            """The SHA-256 digest (hex) of the video data (see :ref:`data_formats`)"""
            return self._video_data_digest

        @property
        def video_frame_cache(self) -> VideoFrameCache:
            """The cache of decoded images of the reader (see :meth:`set_video_frame_cache`)"""
            return self._frame_cache

        def set_video_frame_cache(self, cache: VideoFrameCache) -> None:
            """Sets the cache of decoded images (raises ValueError for caches of another video)"""
            cache._bind(self._video_data_digest)
            self._frame_cache = cache

        # -- by end-of-frame timestamp (the public API) ----------------------------------------------------------

        def _frame_index(self, timestamp_us: int) -> int:
            """The frame index of a frame by its end-of-frame timestamp (KeyError for other timestamps)"""
            if (index := self._frame_end_to_frame_index.get(timestamp_us)) is None:
                raise KeyError(f"No frame with end-of-frame timestamp {timestamp_us}")
            return index

        def get_encoded_video_clips(self, timestamps_us: Sequence[int]) -> List[EncodedVideoClip]:
            """Returns the encoded video clips of frames by their end-of-frame timestamps (frames sharing GOPs share
            their clip; KeyError for other timestamps). Clips number their frames by frame index: the frame's row of
            the reader's ``frames_timestamps_us``."""
            return self._clips([self._frame_index(timestamp_us) for timestamp_us in timestamps_us])

        async def get_encoded_video_clips_async(self, timestamps_us: Sequence[int]) -> List[EncodedVideoClip]:
            """Asynchronous :meth:`get_encoded_video_clips` (reads the GOPs concurrently)"""
            return await self._clips_async([self._frame_index(timestamp_us) for timestamp_us in timestamps_us])

        def group_by_clip(self, timestamps_us: Sequence[int]) -> List[List[int]]:
            """Returns the positions in ``timestamps_us`` of frames grouped by the clips :meth:`get_encoded_video_clips`
            reads them in (in its order: decode order; positions ascending; KeyError for other timestamps), without
            reading video data. Reads of whole groups (e.g., one ``get_images_async`` call per group or batch of
            groups) read and decode each GOP once, also GOPs decoding from the previous GOP (open GOPs):

            .. code-block:: python

               for group in video_storage.group_by_clip(timestamps_us):
                   images = await reader.get_images_async([timestamps_us[position] for position in group])
            """
            frame_indices = [self._frame_index(timestamp_us) for timestamp_us in timestamps_us]
            positions_of_frame: Dict[int, List[int]] = {}
            for position, frame_index in enumerate(frame_indices):
                positions_of_frame.setdefault(frame_index, []).append(position)
            return [
                sorted(position for frame_index in set(frames) for position in positions_of_frame[frame_index])
                for _, _, frames in self._plan_clips(frame_indices)
            ]

        # -- by frame index (the frame cache's clip source, see VideoFrameCache._ClipSource) ---------------------

        def _gop_of_frame_index(self, frame_index: int) -> int:
            """The GOP of a frame by frame index"""
            gop_column = _VideoStream._PacketIndexColumns.GOP
            return int(self._packets[self._frame_packets[frame_index], gop_column])

        def _frame_indices_of_gop(self, gop: int) -> List[int]:
            """The frame indices of the frames of a GOP (not its decode-only packets), ascending"""
            frame_index_column = _VideoStream._PacketIndexColumns.FRAME_INDEX
            frame_indices = self._gop_packets(gop)[:, frame_index_column]
            return sorted(int(frame_index) for frame_index in frame_indices if frame_index >= 0)

        def _gop_packets(self, gop: int) -> np.ndarray:
            """The index rows of the packets of a GOP"""
            return self._packets[self._gop_packet_starts[gop] : self._gop_packet_starts[gop + 1]]

        def _plan_clips(self, frame_indices: Sequence[int]) -> List[Tuple[int, int, List[int]]]:
            """(first GOP, last GOP, frames) of the clips of frames (overlapping GOP ranges merged)"""
            ranges: Dict[Tuple[int, int], List[int]] = {}
            for frame_index in frame_indices:
                if not 0 <= frame_index < self._frames_count:
                    raise IndexError(f"Frame index {frame_index} out of range [0, {self._frames_count})")
                gop = self._gop_of_frame_index(frame_index)
                ranges.setdefault((self._gop_decode_start[gop], gop), []).append(int(frame_index))
            clips: List[Tuple[int, int, List[int]]] = []
            for (first, last), frames in sorted(ranges.items()):
                if clips and first <= clips[-1][1]:
                    clips[-1] = (clips[-1][0], max(clips[-1][1], last), clips[-1][2] + frames)
                else:
                    clips.append((first, last, frames))
            return clips

        def _clip(self, first: int, last: int, frames: List[int], gop_data: Dict[int, bytes]) -> EncodedVideoClip:
            """The clip of GOPs ``first`` to ``last`` (of data ``gop_data`` by GOP) decoding ``frames``"""
            columns = _VideoStream._PacketIndexColumns
            packets = []
            for gop in range(first, last + 1):
                rows = self._gop_packets(gop)[
                    :, [columns.OFFSET, columns.SIZE, columns.FRAME_INDEX, columns.DISPLAY_RANK]
                ]
                for offset, size, frame_index, display_rank in rows.tolist():
                    data = gop_data[gop][offset : offset + size]
                    packets.append(EncodedVideoClip.Packet(data, frame_index, display_rank))
            return EncodedVideoClip(self._encoding, self._codec_config, tuple(packets), tuple(sorted(set(frames))))

        def _clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
            """The encoded video clips of frames by frame index (frames sharing GOPs share their clip)"""
            clips = self._plan_clips(frame_indices)
            gops = sorted({gop for first, last, _ in clips for gop in range(first, last + 1)})

            def read(gop: int) -> bytes:
                return self._gops_group.array(str(gop)).read_bytes()

            # GOPs are read concurrently (remote storage: their latencies overlap); a single GOP directly
            data = (
                [read(gops[0])] if len(gops) == 1 else list(_VideoStream.Reader._gop_reads.executor().map(read, gops))
            )
            return [self._clip(*clip, dict(zip(gops, data))) for clip in clips]

        async def _clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
            """Asynchronous :meth:`_clips` (reads the GOPs concurrently)"""
            clips = self._plan_clips(frame_indices)
            gops = sorted({gop for first, last, _ in clips for gop in range(first, last + 1)})
            data = await asyncio.gather(*(self._gops_group.array(str(gop)).read_bytes_async() for gop in gops))
            return [self._clip(*clip, dict(zip(gops, data))) for clip in clips]

        def _decode_arrays(
            self, frame_indices: Sequence[int], decoders: Optional[CameraDecoders], form: ImageForm
        ) -> Dict[int, DLPackArray]:
            """The decoded arrays of frames by frame index, in a form (via the frame cache: shared with it, not to be
            modified)"""
            decoder = video_decoder(self._encoding, decoders, form)
            return self._frame_cache._decode_images(self, frame_indices, decoder, form)

        async def _decode_arrays_async(
            self, frame_indices: Sequence[int], decoders: Optional[CameraDecoders], form: ImageForm
        ) -> Dict[int, DLPackArray]:
            """Asynchronous :meth:`_decode_arrays`: reads the clips asynchronously (exact byte ranges), decodes on
            worker threads"""
            decoder = video_decoder(self._encoding, decoders, form)
            return await self._frame_cache._decode_images_async(self, frame_indices, decoder, form)

        def _get_images(
            self, frame_indices: Sequence[int], decoders: Optional[CameraDecoders], form: ImageForm
        ) -> List[DecodedImage]:
            """The decoded images of frames by frame index, in their order, in a form (via the frame cache)"""
            images = self._decode_arrays(frame_indices, decoders, form)
            return [
                DecodedImage.shared(images[frame_index], form=form, encoding=self._encoding)
                for frame_index in frame_indices
            ]

        async def _get_images_async(
            self, frame_indices: Sequence[int], decoders: Optional[CameraDecoders], form: ImageForm
        ) -> List[DecodedImage]:
            """Asynchronous :meth:`_get_images`: reads the clips asynchronously (exact byte ranges), decodes on worker
            threads"""
            images = await self._decode_arrays_async(frame_indices, decoders, form)
            return [
                DecodedImage.shared(images[frame_index], form=form, encoding=self._encoding)
                for frame_index in frame_indices
            ]


class _DisplayOrderData:
    """Per-frame data given in display order (lazy iterables, one entry per frame of a video), taken by frame index as
    the packets come in decode order: buffers only the entries of frames displayed before frames already taken (the
    reorder within GOPs)"""

    def __init__(self, frame_count: int, **iterables: Optional[Iterable[Any]]) -> None:
        self._frame_count = frame_count
        self._iterators = {name: iter(values) for name, values in iterables.items() if values is not None}
        #: The entries read ahead, by frame index, and the number of entries read of each iterable
        self._buffered: Dict[int, Dict[str, Any]] = {}
        self._read = 0

    def of_frame(self, index: int) -> Dict[str, Any]:
        """The entries of a frame (by display index) of each iterable"""
        if not self._iterators:
            return {}
        while self._read <= index:
            entries = {}
            for name, iterator in self._iterators.items():
                entry = next(iterator, _MISSING)
                if entry is _MISSING:
                    raise ValueError(
                        f"The {name} has {self._read} entries, but the video {self._frame_count} frames (one per frame)"
                    )
                entries[name] = entry
            self._buffered[self._read] = entries
            self._read += 1
        return self._buffered.pop(index)

    def checked(self, frames: Iterable[_T]) -> Iterator[_T]:
        """The frames, then raises ValueError if an iterable has more entries than the video frames"""
        yield from frames
        for name, iterator in self._iterators.items():
            if next(iterator, _MISSING) is not _MISSING:
                raise ValueError(f"The {name} has more entries than the video's {self._frame_count} frames")


#: The end of an iterator
_MISSING = object()

_T = TypeVar("_T")


class CameraSensorComponent:
    """Camera sensor data component: cameras storing each frame as an encoded image (*image cameras*, component
    version v1) or the video bitstream of their recording as is (*video cameras*, component version v2: H.264 / HEVC /
    AV1, without re-encoding, stored GOP-wise with its packet index in the store's consolidated metadata), see
    :ref:`data_formats` and :mod:`ncore.data.camera_codecs`.

    :class:`ImageWriter` and :class:`VideoWriter` write the kinds; :class:`Reader` reads both.
    """

    COMPONENT_NAME: str = "cameras"

    #: The component version of image cameras (private: the reader's kind tells the kinds apart)
    _IMAGE_VERSION: str = "v1"
    #: The component version of video cameras
    _VIDEO_VERSION: str = "v2"

    class ImageWriter(BaseSensorComponentWriter):
        """Writer of image cameras: each frame as an encoded image (see :meth:`store_image`)"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current camera sensor component"""
            return CameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the image camera sensor component"""
            return CameraSensorComponent._IMAGE_VERSION

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)

            # The image format of all frames (constant per component, set by the first frame)
            self._image_format: Optional[str] = None

        def finalize(self) -> None:
            super().finalize()

            if self._image_format is not None:
                self._frames_group.update_attrs({"image_format": self._image_format})

        def store_image(
            self,
            image: EncodedImage,
            # start-of-frame / end-of-frame timestamps
            frame_timestamps_us: npt.NDArray[np.uint64],
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data (None: empty)
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            """Stores a frame with its encoded image (all frames of a camera share their image encoding)"""
            image_format = image.encoding.codec.value

            # All frames of a camera share their image format
            if self._image_format is None:
                self._image_format = image_format
            elif image_format != self._image_format:
                raise ValueError(
                    f"All frames of a camera must share their image format, got image format {image_format!r} for a "
                    f"camera with frames of image format {self._image_format!r}"
                )

            # Initialize frame
            frame_group = self._store_base_frame(frame_timestamps_us, generic_data, generic_meta_data)

            # Store image data (uncompressed, as already encoded)
            frame_group.create_bytes_array("image", image.data, attributes={"format": image_format})

            return self

    class VideoWriter(BaseSensorComponentWriter):
        """Writer of video cameras: the camera's video bitstream as recorded (see :meth:`store_video`)"""

        @dataclass(frozen=True)
        class _Frame:
            """A packet of the video to store, and the camera frame it is (see :meth:`_store_packets`)"""

            packet: VideoPacket
            #: Start / end timestamps of the frame [2] uint64 (None, or outside of the sequence time range: a
            #: decode-only packet)
            frame_timestamps_us: Optional[npt.NDArray[np.uint64]] = None
            #: Generic data and meta-data of the frame
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None
            generic_meta_data: Optional[JsonDocumentLike] = None

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current camera sensor component"""
            return CameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the video camera sensor component"""
            return CameraSensorComponent._VIDEO_VERSION

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)
            self._video_stream = _VideoStream.Writer(self._group, sequence_timestamp_interval_us)

        def store_video(
            self,
            video: EncodedVideo,
            *,
            generic_data: Optional[Iterable[Optional[Dict[str, npt.NDArray[Any]]]]] = None,
            generic_meta_data: Optional[Iterable[Optional[JsonDocumentLike]]] = None,
        ) -> "Self":
            """Stores the camera's video (e.g., of a container file, see
            :meth:`~ncore.data.camera_codecs.EncodedVideo.create`) with the timestamps of its frames and the frames to
            store (:meth:`~ncore.data.camera_codecs.EncodedVideo.with_frame_timestamps`).

            .. code-block:: python

                video = EncodedVideo.create("camera_front.mp4")
                writer.store_video(video.with_frame_timestamps(frame_timestamps_us))

            The kept frames are frames of the camera; the decode-only ones are stored where needed to decode them. GOPs
            without frames are dropped, except before open GOPs with frames; leading frames of an open first GOP can't
            be decoded and are decode-only. Override the colour description the stream states (e.g., its sample range)
            with :meth:`~ncore.data.camera_codecs.EncodedVideo.with_color`. The packets and per-frame data are consumed
            lazily (holding two GOPs in memory at a time).

            Args:
                video: The camera's video, with frame timestamps
                generic_data: Generic data of each frame of the video in display order, one entry per frame (aligned
                    with the frame timestamps; the entries of decode-only frames are ignored). None: none
                generic_meta_data: Meta-data of each frame of the video in display order, as ``generic_data``

            The frames kept are the ones within ``keep`` of the frame timestamps, by default the sequence time range of
            the writer. Videos of which no frame is kept (e.g., of sequences shorter than a frame) are stored as video
            cameras without frames, with a warning naming the ranges. Raises ValueError for videos without frame
            timestamps (or with label timestamps / of labels), kept frames outside of the sequence time range (naming
            the frame), per-frame data of fewer / more entries than frames, and videos video cameras don't store (other
            than 4:2:0 video of 8, 10 or 12 bits).
            """
            interval = self._sequence_timestamp_interval_us
            if video._label_schema is not None:
                raise ValueError(
                    "The video is a label video (of LabelVideoEncoder): store it with CameraLabelsComponent"
                )
            rows = video._kept_timestamps(_TimestampsKind.FRAMES, interval)
            data = _DisplayOrderData(len(rows), generic_data=generic_data, generic_meta_data=generic_meta_data)

            def frame(
                packet: VideoPacket, index: int, timestamps: Optional[npt.NDArray[np.uint64]]
            ) -> CameraSensorComponent.VideoWriter._Frame:
                if timestamps is not None and not (int(timestamps[0]) in interval and int(timestamps[1]) in interval):
                    raise ValueError(
                        f"Frame {index} (display order) [{int(timestamps[0])}, {int(timestamps[1])}] is kept but "
                        f"outside of the sequence time range {interval} (keep only frames of the sequence: "
                        "with_frame_timestamps(..., keep=None))"
                    )
                per_frame = data.of_frame(index)
                return CameraSensorComponent.VideoWriter._Frame(
                    packet, timestamps, per_frame.get("generic_data"), per_frame.get("generic_meta_data")
                )

            frames = (frame(packet, index, timestamps) for packet, index, timestamps in video._timestamped_frames(rows))
            return self._store_packets(video.encoding, video.codec_config, data.checked(frames))

        def _store_packets(
            self,
            encoding: VideoEncoding,
            codec_config: bytes,
            frames: Iterable[CameraSensorComponent.VideoWriter._Frame],
        ) -> "Self":
            """Stores the camera's video: its packets in decode order, starting with a keyframe, each with the camera
            frame it is (consumed lazily, holding two GOPs in memory at a time; see :meth:`store_video`)"""

            def store_frame(
                frame: CameraSensorComponent.VideoWriter._Frame, timestamps: npt.NDArray[np.uint64]
            ) -> None:
                self._store_base_frame(timestamps, frame.generic_data, frame.generic_meta_data)

            # Video cameras store 4:2:0 video (their decoded reads convert it to RGB)
            encoding._check_camera_supported()
            self._video_stream.store(encoding, codec_config, frames, store_frame)
            return self

        def finalize(self) -> None:
            self._video_stream.finalize()
            super().finalize()
            # The layout of the frames' data: the discriminator of the storage layouts of a component version
            self._component_meta_data["storage"] = CameraKind.VIDEO.value

    class ImageStorageReader:
        """The storage of an image camera: an encoded image per frame (by its end-of-frame timestamp), see
        :attr:`CameraSensorComponent.Reader.image_storage`"""

        def __init__(self, reader: CameraSensorComponent.Reader) -> None:
            self._reader = reader

        @functools.cached_property
        def encoding(self) -> ImageEncoding:
            """The encoding of the camera's images. Raises ValueError for cameras without frames and unsupported
            codecs."""
            frames_attrs = self._reader._group.group("frames").attrs
            if "image_format" in frames_attrs:
                image_format = cast(str, frames_attrs["image_format"])
            else:
                # ncore <= 20.0 stores the format per frame only
                if not self._reader.frames_count:
                    raise ValueError(f"The camera {self._reader.instance_name!r} has no frames and no image encoding")
                image_format = self._image_array(int(self._reader.frames_timestamps_us[0, 1])).attr_str("format")
            return ImageEncoding.parse(image_format)

        def _image_array(self, timestamp_us: int) -> nodes.Array:
            return self._reader._group.array(self._reader._frame_path(timestamp_us, "image"))

        def get_encoded_image(self, timestamp_us: int) -> EncodedImage:
            """Returns the frame's encoded image"""
            return EncodedImage(self._image_array(timestamp_us).read_bytes(), self.encoding)

        async def get_encoded_image_async(self, timestamp_us: int) -> EncodedImage:
            """Asynchronous :meth:`get_encoded_image`"""
            return EncodedImage(await self._image_array(timestamp_us).read_bytes_async(), self.encoding)

    class VideoStorageReader(_VideoStream.Reader):
        """The storage of a video camera: its video, read as encoded clips of frames by their end-of-frame timestamps,
        see :attr:`CameraSensorComponent.Reader.video_storage` (decoded reads: :meth:`CameraSensorComponent.Reader.get_images`).

        Readers cache decoded images with the default :class:`~ncore.data.camera_codecs.VideoFrameCache.Parameters`
        (readers are created generically, by :meth:`SequenceComponentGroupsReader.open_component_readers`):
        :class:`~ncore.data.v4.SequenceLoaderV4` applies its ``video_cache_parameters`` to all its video cameras, and
        :meth:`set_video_frame_cache` changes them on a reader. Readers opened anew for each read (e.g., in data
        loaders) keep cached images across reads by reusing a cache: caches are bound to the video of the first reader
        they are set on (its :attr:`video_data_digest`), readers of stores of the same video data share caches, also
        of other stores (the images are the same), and caches of another video raise ValueError.
        """

    class Reader(BaseSensorComponentReader):
        """Camera sensor data component reader of cameras of all kinds (frames by their end-of-frame timestamps).

        :attr:`kind` tells the kinds apart; their encoded data is read via the storage of the camera's kind,
        :attr:`image_storage` or :attr:`video_storage` (None for the other kind). Decoded reads (:meth:`get_images`)
        read cameras of all kinds.
        """

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return CameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version in (CameraSensorComponent._IMAGE_VERSION, CameraSensorComponent._VIDEO_VERSION)

        def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
            super().__init__(component_instance_name, component_group)
            self._image_storage: Optional[CameraSensorComponent.ImageStorageReader] = None
            self._video_storage: Optional[CameraSensorComponent.VideoStorageReader] = None
            if self.component_version == CameraSensorComponent._IMAGE_VERSION:
                self._kind = CameraKind.IMAGE
                self._image_storage = CameraSensorComponent.ImageStorageReader(self)
            else:
                storage = self._component_meta_data.get("storage")
                if storage != CameraKind.VIDEO.value:
                    raise ValueError(
                        f"The camera {component_instance_name!r} (component version {self.component_version}) stores "
                        f"its frames as {storage!r}, not as 'video' (written by another version of NCore?)"
                    )
                self._kind = CameraKind.VIDEO
                self._video_storage = CameraSensorComponent.VideoStorageReader(
                    self._group,
                    self._frames_timestamps_us[:, 1],
                    self._frame_end_to_frame_index,
                    f"camera {component_instance_name!r}",
                )

        @property
        def kind(self) -> CameraKind:
            """The kind of the camera: image cameras (component version v1) or video cameras (v2)"""
            return self._kind

        @property
        def image_storage(self) -> Optional[CameraSensorComponent.ImageStorageReader]:
            """The storage of image cameras (None for video cameras)"""
            return self._image_storage

        @property
        def video_storage(self) -> Optional[CameraSensorComponent.VideoStorageReader]:
            """The storage of video cameras (None for image cameras)"""
            return self._video_storage

        def get_images(
            self,
            timestamps_us: Sequence[int],
            *,
            decoders: Optional[CameraDecoders] = None,
            form: ImageForm = ImageForm.RGB8,
        ) -> List[DecodedImage]:
            """Returns the decoded images of frames, in their order, in a form (RGB [H, W, 3] uint8 by default, or the
            decoded values, see :class:`~ncore.data.camera_codecs.ImageForm`) decoded to by the decoder (see
            :mod:`ncore.data.camera_codecs`)"""
            form = ImageForm(form)
            if self._video_storage is not None:
                frame_indices = [self._frame_index(timestamp_us) for timestamp_us in timestamps_us]
                return self._video_storage._get_images(frame_indices, decoders, form)
            image_storage = cast(CameraSensorComponent.ImageStorageReader, self._image_storage)
            return EncodedImage.decode_all(
                [image_storage.get_encoded_image(timestamp_us) for timestamp_us in timestamps_us], decoders, form=form
            )

        async def get_images_async(
            self,
            timestamps_us: Sequence[int],
            *,
            decoders: Optional[CameraDecoders] = None,
            form: ImageForm = ImageForm.RGB8,
        ) -> List[DecodedImage]:
            """Asynchronous :meth:`get_images`: reads concurrently (video cameras: their clips, exact byte ranges),
            decodes on worker threads"""
            form = ImageForm(form)
            if self._video_storage is not None:
                frame_indices = [self._frame_index(timestamp_us) for timestamp_us in timestamps_us]
                return await self._video_storage._get_images_async(frame_indices, decoders, form)
            image_storage = cast(CameraSensorComponent.ImageStorageReader, self._image_storage)
            images = await asyncio.gather(
                *(image_storage.get_encoded_image_async(timestamp_us) for timestamp_us in timestamps_us)
            )
            return await run_in_thread(EncodedImage.decode_all, list(images), decoders, form=form)

        def get_image(
            self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None, form: ImageForm = ImageForm.RGB8
        ) -> DecodedImage:
            """Returns the decoded image of a frame (see :meth:`get_images`)"""
            return self.get_images([timestamp_us], decoders=decoders, form=form)[0]

        async def get_image_async(
            self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None, form: ImageForm = ImageForm.RGB8
        ) -> DecodedImage:
            """Asynchronous :meth:`get_image`"""
            return (await self.get_images_async([timestamp_us], decoders=decoders, form=form))[0]


class LidarSensorComponent:
    """Lidar sensor data component"""

    COMPONENT_NAME: str = "lidars"

    class Writer(BaseRayBundleSensorComponentWriter):
        """Lidar sensor data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current lidar sensor component"""
            return LidarSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current lidar sensor component"""
            return "v1"

        def store_frame(
            self,
            # ray-associated data for N rays (data common to all returns)
            direction: npt.NDArray[
                np.float32
            ],  # per-ray unit-norm direction vectors in sensor frame at measure time (raw / not motion-compensated, needs to have unit norm) (float32, [N, 3])
            timestamp_us: npt.NDArray[np.uint64],  # per-ray timestamp in microseconds (uint64, [N])
            model_element: Optional[
                npt.NDArray[np.uint16]
            ],  # per-ray model element indices, if applicable (uint16, [N, 2])
            # per-ray return data for R returns - non-existing values are indicated via NaNs
            distance_m: npt.NDArray[
                np.float32
            ],  # per-point metric distance along the ray at measure time time (raw / not motion-compensated, needs to be non-negative) (float32, [R, N])
            intensity: npt.NDArray[np.float32],  # per-point intensity normalized to [0.0, 1.0] range (float32, [R, N])
            # start-of-frame / end-of-frame timestamps
            frame_timestamps_us: npt.NDArray[np.uint64],
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data (None: empty)
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            ## Sanity / consistency checks
            if direction.ndim != 2:
                raise ValueError(f"direction must be 2-dimensional, got ndim={direction.ndim}")
            if np.shape(direction)[1] != 3:
                raise ValueError(f"direction must have shape (N, 3), got shape {np.shape(direction)}")
            if direction.dtype != np.dtype("float32"):
                raise ValueError(f"direction must be of dtype float32, got {direction.dtype}")

            # make sure directions are unit-norm
            if not np.all(np.abs(np.sum(direction**2, axis=1) - 1.0) < 1e-4):
                raise ValueError("Direction vectors are not unit-norm")

            n_rays = len(direction)

            ## Initialize frame
            self._store_base_frame(frame_timestamps_us, generic_data, generic_meta_data)

            ## Per frame data
            ray_data: Dict[str, Tuple[npt.NDArray[Any], Tuple[int, ...]]] = {
                "direction": (direction, direction.shape),
            }

            if timestamp_us.dtype != np.dtype("uint64"):
                raise ValueError(f"timestamp_us must be of dtype uint64, got {timestamp_us.dtype}")
            if timestamp_us.shape != (n_rays,):
                raise ValueError(f"timestamp_us must have shape {(n_rays,)}, got shape {np.shape(timestamp_us)}")
            if n_rays:
                if not (
                    (frame_timestamps_us[0] <= timestamp_us.min()) and (timestamp_us.max() <= frame_timestamps_us[1])
                ):
                    raise ValueError(
                        f"Point timestamps [{timestamp_us.min()}, {timestamp_us.max()}] outside frame time bounds "
                        f"{frame_timestamps_us}"
                    )
            ray_data["timestamp_us"] = (timestamp_us, timestamp_us.shape)

            if model_element is not None:
                if model_element.shape != (n_rays, 2):
                    raise ValueError(
                        f"model_element must have shape {(n_rays, 2)}, got shape {np.shape(model_element)}"
                    )
                if model_element.dtype != np.dtype("uint16"):
                    raise ValueError(f"model_element must be of dtype uint16, got {model_element.dtype}")
                ray_data["model_element"] = (model_element, model_element.shape)

            ## Per return data

            return_data: Dict[str, Tuple[npt.NDArray[np.float32], Tuple[int, ...]]] = {}

            # distance
            if distance_m.ndim != 2:
                raise ValueError(f"distance_m must be 2-dimensional, got ndim={distance_m.ndim}")
            n_returns = distance_m.shape[0]
            if distance_m.shape[1] != n_rays:
                raise ValueError(
                    f"distance_m must have shape (R, {n_rays}) (the ray count of direction), got shape {distance_m.shape}"
                )
            if distance_m.dtype != np.dtype("float32"):
                raise ValueError(f"distance_m must be of dtype float32, got {distance_m.dtype}")
            distance_m_finite = distance_m[np.isfinite(distance_m)]
            if not np.all(distance_m_finite >= 0.0):
                raise ValueError("Distance contains negative values")
            return_data["distance_m"] = (distance_m, (1, n_rays))  # chunk along returns

            # intensity
            if intensity.shape != (n_returns, n_rays):
                raise ValueError(f"intensity must have shape {(n_returns, n_rays)}, got shape {np.shape(intensity)}")
            if intensity.dtype != np.dtype("float32"):
                raise ValueError(f"intensity must be of dtype float32, got {intensity.dtype}")
            intensity_finite = intensity[np.isfinite(intensity)]
            if not (np.all(0.0 <= intensity_finite) and np.all(intensity_finite <= 1.0)):
                raise ValueError("Intensity not normalized")
            return_data["intensity"] = (intensity, (1, n_rays))  # chunk along returns

            # Store point-clouds data
            self._store_frame_ray_bundle(frame_timestamps_us, n_rays, n_returns, ray_data, return_data)

            return self

    class Reader(BaseRayBundleSensorComponentReader):
        """Lidar sensor data component reader"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return LidarSensorComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"


class RadarSensorComponent:
    """Radar sensor data component"""

    COMPONENT_NAME: str = "radars"

    class Writer(BaseRayBundleSensorComponentWriter):
        """Radar sensor data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current radar sensor component"""
            return RadarSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current radar sensor component"""
            return "v1"

        def store_frame(
            self,
            # ray-associated data for N rays (data common to all returns)
            direction: npt.NDArray[
                np.float32
            ],  # per-point unit-norm direction vectors in sensor frame at measure time (raw / not motion-compensated, needs to have unit norm) (float32, [N, 3])
            timestamp_us: npt.NDArray[np.uint64],  # per-point timestamp in microseconds (uint64, [N])
            # per-ray return data for R returns - non-existing values are indicated via NaNs
            distance_m: npt.NDArray[
                np.float32
            ],  # per-point metric distance along the ray at measure time time (raw / not motion-compensated, needs to be non-negative) (float32, [R, N])
            # start-of-frame / end-of-frame timestamps
            frame_timestamps_us: npt.NDArray[np.uint64],
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data (None: empty)
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            ## Sanity / consistency checks
            if direction.ndim != 2:
                raise ValueError(f"direction must be 2-dimensional, got ndim={direction.ndim}")
            if np.shape(direction)[1] != 3:
                raise ValueError(f"direction must have shape (N, 3), got shape {np.shape(direction)}")
            if direction.dtype != np.dtype("float32"):
                raise ValueError(f"direction must be of dtype float32, got {direction.dtype}")

            # make sure directions are unit-norm
            if not np.all(np.abs(np.sum(direction**2, axis=1) - 1.0) < 1e-4):
                raise ValueError("Direction vectors are not unit-norm")

            n_rays = len(direction)

            ## Initialize frame
            self._store_base_frame(frame_timestamps_us, generic_data, generic_meta_data)

            ## Per frame data
            ray_data: Dict[str, Tuple[npt.NDArray[Any], Tuple[int, ...]]] = {
                "direction": (direction, direction.shape),
            }

            if timestamp_us.dtype != np.dtype("uint64"):
                raise ValueError(f"timestamp_us must be of dtype uint64, got {timestamp_us.dtype}")
            if timestamp_us.shape != (n_rays,):
                raise ValueError(f"timestamp_us must have shape {(n_rays,)}, got shape {np.shape(timestamp_us)}")
            if n_rays:
                if not (
                    (frame_timestamps_us[0] <= timestamp_us.min()) and (timestamp_us.max() <= frame_timestamps_us[1])
                ):
                    raise ValueError(
                        f"Point timestamps [{timestamp_us.min()}, {timestamp_us.max()}] outside frame time bounds "
                        f"{frame_timestamps_us}"
                    )
            ray_data["timestamp_us"] = (timestamp_us, timestamp_us.shape)

            ## Per return data

            return_data: Dict[str, Tuple[npt.NDArray[np.float32], Tuple[int, ...]]] = {}

            # distance
            if distance_m.ndim != 2:
                raise ValueError(f"distance_m must be 2-dimensional, got ndim={distance_m.ndim}")
            n_returns = distance_m.shape[0]
            if distance_m.shape[1] != n_rays:
                raise ValueError(
                    f"distance_m must have shape (R, {n_rays}) (the ray count of direction), got shape {distance_m.shape}"
                )
            if distance_m.dtype != np.dtype("float32"):
                raise ValueError(f"distance_m must be of dtype float32, got {distance_m.dtype}")
            distance_m_finite = distance_m[np.isfinite(distance_m)]
            if not np.all(distance_m_finite >= 0.0):
                raise ValueError("Distance contains negative values")
            return_data["distance_m"] = (distance_m, (1, n_rays))  # chunk along returns

            # Store point-clouds data
            self._store_frame_ray_bundle(frame_timestamps_us, n_rays, n_returns, ray_data, return_data)

            return self

    class Reader(BaseRayBundleSensorComponentReader):
        """Radar sensor data component reader"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return RadarSensorComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"


class CuboidsComponent:
    """Data component representing cuboid track observations"""

    COMPONENT_NAME: str = "cuboids"

    class Writer(ComponentWriter):
        """Cuboid track observations component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current lidar sensor component"""
            return CuboidsComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current lidar sensor component"""
            return "v1"

        def store_observations(
            self,
            cuboid_observations: List[types.CuboidTrackObservation],  # individual observation
        ) -> "Self":
            obs_dict_list = []
            for obs in cuboid_observations:
                # Check timestamp validity before serialization
                if obs.timestamp_us not in self._sequence_timestamp_interval_us:
                    raise ValueError(
                        f"Cuboid track observation timestamp {obs.timestamp_us} not in the sequence time range"
                    )
                if obs.reference_frame_timestamp_us not in self._sequence_timestamp_interval_us:
                    raise ValueError(
                        f"Cuboid track observation reference frame timestamp {obs.reference_frame_timestamp_us} not in the sequence time range"
                    )
                obs_dict_list.append(obs.to_dict())

            self._group.create_group("cuboids", attributes={"cuboid_track_observations": obs_dict_list})

            return self

    class Reader(ComponentReader):
        """Cuboid tracks component reader"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return CuboidsComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def get_observations(self) -> Generator[types.CuboidTrackObservation]:
            """Returns all stored cuboid track observations"""

            for obs in self._group.group("cuboids").attr_list("cuboid_track_observations"):
                yield self._decode_observation(cast(JsonDocument, obs))

        def get_observation_records(self) -> List[JsonDocument]:
            """Returns all stored cuboid track observations as raw, undecoded records.

            Each record has the layout of :meth:`CuboidTrackObservation.to_dict`, i.e., can be decoded with
            ``CuboidTrackObservation.from_dict(record)``. Use this to process many observations in bulk without
            decoding each of them, e.g., to load them into a dataframe and filter them by class, track, or time::

                df = pandas.json_normalize(reader.get_observation_records())
                pedestrians = df[df["class_id"] == "pedestrian"]

            The records are copies, i.e., modifying them doesn't affect the stored observations.
            """

            # Copy the records (the stored list is shared with the store's attribute cache): records are flat apart
            # from 'bbox3', which maps to lists of floats, so this is much cheaper than a generic deep copy
            return [
                {
                    **record,
                    "bbox3": {
                        key: list(values) for key, values in cast(Dict[str, List[float]], record["bbox3"]).items()
                    },
                }
                for record in cast(
                    List[Dict[str, Any]], self._group.group("cuboids").attr_list("cuboid_track_observations")
                )
            ]

        @staticmethod
        def _decode_observation(record: JsonDocument) -> types.CuboidTrackObservation:
            """Decodes a single stored cuboid track observation record.

            Equivalent to ``CuboidTrackObservation.from_dict(record)`` for the fixed record layout written by
            :meth:`CuboidsComponent.Writer.store_observations`, but constructs the dataclasses directly: the generic
            dataclass-JSON decoding is about two orders of magnitude slower and dominates the load time of sequences
            with many observations.
            """

            bbox3 = cast(Dict[str, List[float]], record["bbox3"])

            return types.CuboidTrackObservation(
                track_id=cast(str, record["track_id"]),
                class_id=cast(str, record["class_id"]),
                timestamp_us=int(cast(int, record["timestamp_us"])),
                reference_frame_id=cast(str, record["reference_frame_id"]),
                reference_frame_timestamp_us=int(cast(int, record["reference_frame_timestamp_us"])),
                bbox3=types.BBox3(
                    centroid=cast(Tuple[float, float, float], tuple(float(v) for v in bbox3["centroid"])),
                    dim=cast(Tuple[float, float, float], tuple(float(v) for v in bbox3["dim"])),
                    rot=cast(Tuple[float, float, float], tuple(float(v) for v in bbox3["rot"])),
                ),
                source=types.LabelSource.__members__[cast(str, record["source"])],
                source_version=cast(Optional[str], record.get("source_version")),
            )


class PointCloudsComponent:
    """Data component representing unstructured point clouds with optional typed attributes."""

    COMPONENT_NAME: str = "point_clouds"

    @dataclass(**({"slots": True, "frozen": True} if sys.version_info >= (3, 10) else {"frozen": True}))
    class AttributeSchema(dataclasses_json.DataClassJsonMixin):
        """Schema for a single per-point attribute (frozen / hashable).

        Serialization uses :class:`~dataclasses_json.DataClassJsonMixin`:

        * ``transform_type`` is stored as its uppercase enum name
          (``"INVARIANT"``, ``"DIRECTION"``, ``"POINT"``).
        * ``dtype`` is stored as a numpy dtype string (e.g. ``"float32"``).
        * ``shape_suffix`` is stored as a JSON array of ints.
        """

        transform_type: PointCloud.AttributeTransformType = util.enum_field(PointCloud.AttributeTransformType)
        dtype: np.dtype = util.dtype_field()
        shape_suffix: Tuple[int, ...] = field(
            default=(),
            metadata=dataclasses_json.config(encoder=list, decoder=tuple),
        )

    # --------------------------------------------------------------------------
    # Writer
    # --------------------------------------------------------------------------

    class Writer(ComponentWriter):
        """Point-clouds component writer."""

        @staticmethod
        def get_component_name() -> str:
            return PointCloudsComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            return "v1"

        def __init__(
            self,
            component_group: nodes.Group,
            sequence_timestamp_interval_us: HalfClosedInterval,
            coordinate_unit: PointCloud.CoordinateUnit,
            *,
            attribute_schemas: Optional[Dict[str, PointCloudsComponent.AttributeSchema]] = None,
        ) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)
            attribute_schemas = unpack_optional(attribute_schemas, default={})

            self._coordinate_unit = coordinate_unit
            self._attribute_schemas = attribute_schemas
            self._pc_timestamps: List[int] = []

            # Pre-create the pcs group
            self._pcs_group = self._group.require_group("pcs")
            self._pcs_group.update_attrs(
                {
                    "coordinate_unit": coordinate_unit.name,
                    "attribute_schemas": {name: s.to_dict() for name, s in self._attribute_schemas.items()},
                }
            )

        def store_pc(
            self,
            xyz: npt.NDArray[np.float32],
            reference_frame_id: str,
            reference_frame_timestamp_us: int,
            *,
            attributes: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            """Store a single point cloud.

            Attributes represent per-point data with a schema declared in the component-level ``attribute_schemas`` meta-data.
            Generic data and meta-data allow storing additional per-point-cloud information without a predefined schema.

            The ``reference_frame_timestamp_us`` is also collected into the
            source-level ``pc_timestamps_us`` array written by :meth:`finalize`.
            """
            attributes = unpack_optional(attributes, default={})
            generic_data = unpack_optional(generic_data, default={})
            generic_meta_data = unpack_optional(generic_meta_data, default={})

            # -- Validate xyz --
            if xyz.dtype != np.dtype("float32"):
                raise ValueError(f"xyz must be of dtype float32, got {xyz.dtype}")
            if not (xyz.ndim == 2 and xyz.shape[1] == 3):
                raise ValueError(f"xyz must be (N, 3), got {xyz.shape}")
            N = xyz.shape[0]

            # -- Validate timestamp --
            if reference_frame_timestamp_us not in self._sequence_timestamp_interval_us:
                raise ValueError(
                    f"reference_frame_timestamp_us {reference_frame_timestamp_us} not in sequence time range"
                )

            # -- Validate attributes against schema --
            if (provided_keys := set(attributes.keys())) != (schema_keys := set(self._attribute_schemas.keys())):
                raise ValueError(f"Attribute keys mismatch: expected {schema_keys}, got {provided_keys}")

            for attr_name, attr_array in attributes.items():
                schema = self._attribute_schemas[attr_name]
                expected_shape = (N,) + schema.shape_suffix
                if attr_array.shape != expected_shape:
                    raise ValueError(
                        f"Attribute '{attr_name}' shape mismatch: expected {expected_shape}, got {attr_array.shape}"
                    )
                if np.dtype(attr_array.dtype) != schema.dtype:
                    raise ValueError(
                        f"Attribute '{attr_name}' dtype mismatch: expected {schema.dtype}, got {attr_array.dtype}"
                    )

            # -- Create per-pc group --
            pc_group = self._pcs_group.require_group(str(len(self._pc_timestamps)))

            # Store per-pc metadata (timestamp lives in source-level pc_timestamps_us array)
            pc_group.update_attrs(
                {
                    "reference_frame_id": reference_frame_id,
                    "generic_meta_data": generic_meta_data,
                }
            )

            # Store xyz
            self._check_nonzero_dims(xyz.shape, (1,), "xyz")
            pc_group.create_array("xyz", xyz, chunks="single")

            # Store schema-declared attributes
            for attr_name, attr_array in attributes.items():
                pc_group.create_array(attr_name, attr_array, chunks="single")

            # Store generic data
            gd_group = pc_group.require_group("generic_data")
            for gd_name, gd_array in generic_data.items():
                gd_group.create_array(gd_name, gd_array, chunks="single")

            self._pc_timestamps.append(reference_frame_timestamp_us)

            return self

        def finalize(self) -> None:
            """Write pc_timestamps_us array (derived from per-pc reference_frame_timestamp_us values)."""
            self._group.create_array(
                "pc_timestamps_us", np.array(self._pc_timestamps, dtype=np.uint64), chunks="single"
            )

    # --------------------------------------------------------------------------
    # Reader
    # --------------------------------------------------------------------------

    class Reader(ComponentReader):
        """Point-clouds component reader."""

        @staticmethod
        def get_component_name() -> str:
            return PointCloudsComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            return version == "v1"

        # Timestamps (a chunk read) and attribute schemas (dataclass decodes) are loaded on first use rather than
        # in the constructor, so opening sequences with many point-cloud components stays cheap until they are accessed.

        @functools.cached_property
        def _pc_timestamps_us(self) -> npt.NDArray[np.uint64]:
            return self._group.array("pc_timestamps_us").read()

        @functools.cached_property
        def _coordinate_unit(self) -> PointCloud.CoordinateUnit:
            return PointCloud.CoordinateUnit[self._group.group("pcs").attr_str("coordinate_unit")]

        @functools.cached_property
        def _attribute_schemas(self) -> Dict[str, PointCloudsComponent.AttributeSchema]:
            return {
                name: PointCloudsComponent.AttributeSchema.from_dict(cast(JsonDocument, s))
                for name, s in self._group.group("pcs").attr_dict("attribute_schemas").items()
            }

        # -- properties --------------------------------------------------------

        @property
        def coordinate_unit(self) -> PointCloud.CoordinateUnit:
            return self._coordinate_unit

        @property
        def pcs_count(self) -> int:
            return len(self._pc_timestamps_us)

        @property
        def pc_timestamps_us(self) -> "npt.NDArray[np.uint64]":
            return self._pc_timestamps_us

        @property
        def attribute_names(self) -> List[str]:
            return list(self._attribute_schemas.keys())

        # -- schema access -----------------------------------------------------

        def get_attribute_schema(self, name: str) -> PointCloudsComponent.AttributeSchema:
            """Returns the schema of a named attribute (raises KeyError for unknown attributes)"""
            if (schema := self._attribute_schemas.get(name)) is None:
                raise KeyError(f"Unknown attribute: {name}")
            return schema

        # -- per-pc data access ------------------------------------------------

        @staticmethod
        def _pc_path(pc_index: int, name: Optional[str] = None) -> str:
            """Returns the path of a point cloud group (or of one of its members) within the component group"""
            return f"pcs/{pc_index}" if name is None else f"pcs/{pc_index}/{name}"

        def _pc_group(self, pc_index: int, name: Optional[str] = None) -> nodes.Group:
            return self._group.group(self._pc_path(pc_index, name))

        def _pc_array(self, pc_index: int, name: str) -> nodes.Array:
            return self._group.array(self._pc_path(pc_index, name))

        def get_pc_xyz(self, pc_index: int) -> npt.NDArray[np.float32]:
            return self._pc_array(pc_index, "xyz").read()

        async def get_pc_xyz_async(self, pc_index: int) -> npt.NDArray[np.float32]:
            """Asynchronous :meth:`get_pc_xyz`"""
            return await self._pc_array(pc_index, "xyz").read_async()

        def get_pc_attribute(self, pc_index: int, name: str) -> npt.NDArray[Any]:
            return self._pc_array(pc_index, name).read()

        async def get_pc_attribute_async(self, pc_index: int, name: str) -> npt.NDArray[Any]:
            """Asynchronous :meth:`get_pc_attribute`"""
            return await self._pc_array(pc_index, name).read_async()

        def get_pc_reference_frame_id(self, pc_index: int) -> str:
            return self._pc_group(pc_index).attr_str("reference_frame_id")

        def get_pc_reference_frame_timestamp_us(self, pc_index: int) -> int:
            # (from the cached timestamps of all point clouds, like pc_timestamps_us: no read per point cloud)
            return int(self._pc_timestamps_us[pc_index])

        def get_pc_generic_data_names(self, pc_index: int) -> List[str]:
            return self._pc_group(pc_index, "generic_data").keys()

        def has_pc_generic_data(self, pc_index: int, name: str) -> bool:
            return name in self._pc_group(pc_index, "generic_data")

        def get_pc_generic_data(self, pc_index: int, name: str) -> npt.NDArray[Any]:
            return self._pc_array(pc_index, f"generic_data/{name}").read()

        async def get_pc_generic_data_async(self, pc_index: int, name: str) -> npt.NDArray[Any]:
            """Asynchronous :meth:`get_pc_generic_data`"""
            return await self._pc_array(pc_index, f"generic_data/{name}").read_async()

        def get_pc_generic_meta_data(self, pc_index: int) -> JsonDocument:
            return cast(JsonDocument, self._pc_group(pc_index).attrs.get("generic_meta_data", {}))


def _is_torch_tensor(array: Any) -> bool:
    """Whether ``array`` is a torch tensor (without importing torch)"""
    return type(array).__module__.split(".", 1)[0] == "torch"


def _to_numpy(array: Any) -> npt.NDArray[Any]:
    """A numpy array of an array (torch tensors: copied to the CPU)"""
    if _is_torch_tensor(array):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _channels_mask(valid: npt.NDArray[np.bool_], values: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """The pixel mask [H, W] broadcast onto the channels of values [H, W] / [H, W, C]"""
    return valid if valid.shape == values.shape else valid[..., None]


class CameraLabelsComponent:
    """Data component for storing per-camera image-aligned labels (depth, segmentation, flow, etc.).

    Labels are stored as raw arrays / encoded images (component version v1, written by :class:`Writer`), or as the
    samples of a video (:attr:`~ncore.data.LabelEncoding.VIDEO_ENCODED`, component version v2, written by
    :class:`VideoWriter`, see :ref:`camera_labels_video`). :class:`Reader` reads both.
    """

    COMPONENT_NAME: str = "camera_labels"

    #: The component version of raw / image-encoded labels
    _VERSION: str = "v1"
    #: The component version of labels stored as video
    _VIDEO_VERSION: str = "v2"
    #: The storage layout of labels stored as video (the ``storage`` attribute of v2 components)
    _VIDEO_STORAGE: str = "video"

    # --------------------------------------------------------------------------
    # Writer
    # --------------------------------------------------------------------------

    class Writer(ComponentWriter):
        """Camera-labels component writer."""

        @staticmethod
        def get_component_name() -> str:
            return CameraLabelsComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            return CameraLabelsComponent._VERSION

        def __init__(
            self,
            component_group: nodes.Group,
            sequence_timestamp_interval_us: HalfClosedInterval,
            descriptor: types.CameraLabelDescriptor,
        ) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)

            if descriptor.label_schema.encoding not in (types.LabelEncoding.RAW, types.LabelEncoding.IMAGE_ENCODED):
                raise ValueError(
                    f"CameraLabelsComponent.Writer stores RAW and IMAGE_ENCODED labels, got "
                    f"{descriptor.label_schema.encoding.name} (VIDEO_ENCODED labels: CameraLabelsComponent.VideoWriter)"
                )
            self._descriptor = descriptor

            # Initialize labels group and timestamps list
            self._labels_group = self._group.require_group("labels")
            self._labels_group.update_attrs(
                {
                    "descriptor": descriptor.to_dict(),
                }
            )
            self._timestamps: List[int] = []

        def store_label(
            self,
            data: "Union[npt.NDArray[Any], bytes, EncodedImage]",
            timestamp_us: int,
            *,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            """Store a single camera label.

            Parameters
            ----------
            data
                 For RAW encoding: a numpy array of shape ``(H, W)`` or ``(H, W, *schema.shape_suffix)``
                 in the logical dtype (``schema.dtype``).  When quantization is configured, the
                 data is automatically quantized to the on-disk integer representation.
                 For IMAGE_ENCODED encoding: the encoded image, an :class:`~ncore.data.camera_codecs.EncodedImage`
                 of the schema's ``encoded_format`` (other formats raise ValueError; e.g., as
                 ``get_encoded_data()`` returns it), or its bytes in the schema's ``encoded_format``.
            timestamp_us
                Timestamp in microseconds - must fall within the sequence interval.
            generic_meta_data
                Optional per-label metadata.
            """
            generic_meta_data = unpack_optional(generic_meta_data, default={})

            # Sanity checks
            if timestamp_us not in self._sequence_timestamp_interval_us:
                raise ValueError(f"timestamp_us {timestamp_us} not in sequence time range")
            if timestamp_us in self._timestamps:
                raise ValueError(f"Duplicate timestamp_us: {timestamp_us}")

            # Store label-associated data in a dedicated subgroup named by the timestamp
            label_group = self._labels_group.require_group(str(timestamp_us))

            if self._descriptor.label_schema.encoding == types.LabelEncoding.RAW:
                if not isinstance(data, np.ndarray):
                    raise ValueError("RAW encoding requires a numpy array")

                # Validate shape: (H, W) for scalar, (H, W, *shape_suffix) for multi-channel
                if self._descriptor.label_schema.shape_suffix:
                    if data.ndim != 2 + len(self._descriptor.label_schema.shape_suffix):
                        raise ValueError(
                            f"Expected ndim={2 + len(self._descriptor.label_schema.shape_suffix)}, got {data.ndim}"
                        )
                    if data.shape[2:] != self._descriptor.label_schema.shape_suffix:
                        raise ValueError(
                            f"shape_suffix mismatch: expected {self._descriptor.label_schema.shape_suffix}, got {data.shape[2:]}"
                        )
                else:
                    if data.ndim != 2:
                        raise ValueError(f"Scalar label must be 2-D (H, W), got ndim={data.ndim}")

                # Validate dtype — caller must pass data in the expected dtype
                if np.dtype(data.dtype) != self._descriptor.label_schema.dtype:
                    raise ValueError(
                        f"dtype mismatch: expected {self._descriptor.label_schema.dtype}, got {data.dtype}"
                    )

                # Quantize if configured
                stored = data
                if (q := self._descriptor.label_schema.quantization) is not None:
                    stored = np.round((data.astype(q.intermediate_dtype) - q.offset) / q.scale).astype(
                        q.quantized_dtype
                    )

                self._check_nonzero_dims(stored.shape, (0, 1), "label data")
                label_group.create_array("data", stored, chunks="single")

            elif self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                if isinstance(data, EncodedImage):
                    schema_encoding = ImageEncoding.parse(unpack_optional(self._descriptor.label_schema.encoded_format))
                    if data.encoding != schema_encoding:
                        raise ValueError(
                            f"The encoded image is {data.encoding.codec.value}, the labels' schema stores "
                            f"{schema_encoding.codec.value} images (encoded_format "
                            f"{self._descriptor.label_schema.encoded_format!r})"
                        )
                    data = data.data
                if not isinstance(data, bytes):
                    raise ValueError("IMAGE_ENCODED encoding requires an EncodedImage or bytes")

                # store encoded image data as uncompressed 1-d uint8 array (as already encoded), with chunks
                # determined by zarr-python's chunk shape heuristic
                label_group.create_array(
                    "data",
                    np.frombuffer(data, dtype=np.uint8),
                    chunks="auto",
                    compression=None,
                    attributes={"format": self._descriptor.label_schema.encoded_format},
                )

            else:
                raise ValueError(f"Unsupported label encoding: {self._descriptor.label_schema.encoding}")

            label_group.update_attrs({"generic_meta_data": generic_meta_data})

            self._timestamps.append(timestamp_us)

            return self

        def finalize(self) -> None:
            """Write sorted timestamps_us array."""
            self._group.create_array(
                "timestamps_us", np.array(sorted(self._timestamps), dtype=np.uint64), chunks="single"
            )

    class VideoWriter(ComponentWriter):
        """Writer of camera labels stored as video (:attr:`~ncore.data.LabelEncoding.VIDEO_ENCODED`, component version
        v2): the label values mapped to the samples of a video (see :class:`~ncore.data.VideoLabelEncoding`), encoded with
        :class:`~ncore.data.camera_codecs.LabelVideoEncoder` and an encoder of the caller's, stored as is via
        :meth:`store_labels`, with an exact validity mask per frame (see :ref:`camera_labels_video`)"""

        @dataclass(frozen=True)
        class _Frame:
            """A packet of the label video, and the label it is (see :meth:`_store_packets`)"""

            packet: VideoPacket
            #: The timestamp of the label (None: a decode-only packet)
            timestamp_us: Optional[int] = None
            #: The valid pixels of the label, compressed (None: all valid); requires ``has_mask`` of the schema
            valid_mask: Optional[CompressedMask] = None
            #: Meta-data of the label
            generic_meta_data: Optional[JsonDocumentLike] = None

            @property
            def frame_timestamps_us(self) -> Optional[npt.NDArray[np.uint64]]:
                """The timestamps of the stream's frame: the label's timestamp as start and end of the frame"""
                if self.timestamp_us is None:
                    return None
                return np.array([self.timestamp_us, self.timestamp_us], dtype=np.uint64)

        @staticmethod
        def get_component_name() -> str:
            return CameraLabelsComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            return CameraLabelsComponent._VIDEO_VERSION

        def __init__(
            self,
            component_group: nodes.Group,
            sequence_timestamp_interval_us: HalfClosedInterval,
            descriptor: types.CameraLabelDescriptor,
        ) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)
            schema = descriptor.label_schema
            if (
                schema.encoding != types.LabelEncoding.VIDEO_ENCODED
                or schema.video is None
                or not schema.video.is_known
            ):
                raise ValueError(
                    f"CameraLabelsComponent.VideoWriter stores VIDEO_ENCODED labels, got {schema.encoding.name} (RAW "
                    "and IMAGE_ENCODED labels: CameraLabelsComponent.Writer)"
                )
            self._descriptor = descriptor
            self._video: types.VideoLabelEncoding = schema.video
            self._group.create_group("labels", attributes={"descriptor": descriptor.to_dict()})
            self._video_stream = _VideoStream.Writer(self._group, sequence_timestamp_interval_us)
            # The stored labels: their row of the masks array (by timestamp), their masks' digests and meta-data
            self._rows: Dict[int, int] = {}
            self._mask_digests: Dict[int, Optional[bytes]] = {}
            self._meta_data: Dict[int, JsonDocument] = {}
            self._masks_array: Optional[nodes.Array] = None

        def store_labels(
            self,
            video: EncodedVideo,
            *,
            generic_meta_data: Optional[Iterable[Optional[JsonDocumentLike]]] = None,
        ) -> "Self":
            """Stores the labels of a label video of :class:`~ncore.data.camera_codecs.LabelVideoEncoder` (:meth:`encode
            <ncore.data.camera_codecs.LabelVideoEncoder.encode>`, or :meth:`attach
            <ncore.data.camera_codecs.LabelVideoEncoder.attach>` of videos of other pipelines): the kept frames of the
            video are the labels, at their timestamps, with the video's valid pixels.

            .. code-block:: python

                video = LabelVideoEncoder(schema).encode(depths, timestamps_us, x265, valid_masks=masks)
                writer.store_labels(video)

            The video carries what is stored: its label schema (it must be the writer's: video, dtype, channels),
            label timestamps (the labels within ``keep`` of
            :meth:`~ncore.data.camera_codecs.EncodedVideo.with_label_timestamps`, by default the sequence time range of
            the writer) and valid pixels. Lossless videos are verified by
            :class:`~ncore.data.camera_codecs.LabelVideoEncoder`; this doesn't decode the video.

            Args:
                video: The label video
                generic_meta_data: Meta-data of each frame of the video in display order, one entry per frame (aligned
                    with the timestamps; entries of decode-only frames ignored), consumed lazily. None: none

            Videos of which no label is kept are stored without labels, with a warning naming the ranges. Raises
            ValueError for videos without a label schema (not of ``LabelVideoEncoder``) or of another schema than the
            writer's, without label timestamps, kept labels outside of the sequence time range (naming the label),
            meta-data of fewer / more entries than frames, and videos not of the schema's format.
            """
            if video._label_schema is None:
                raise ValueError(
                    "The video isn't a label video: encode labels with LabelVideoEncoder.encode, or attach the label "
                    "schema of videos of other pipelines with LabelVideoEncoder.attach"
                )
            schema, own = video._label_schema, self._descriptor.label_schema
            if (schema.video, np.dtype(schema.dtype), tuple(schema.shape_suffix)) != (
                self._video,
                np.dtype(own.dtype),
                tuple(own.shape_suffix),
            ):
                raise ValueError(
                    f"The video's label schema {schema} isn't the writer's {own} (encoded for other labels? Encode with "
                    "LabelVideoEncoder(the writer's schema))"
                )
            interval = self._sequence_timestamp_interval_us
            masks = video._valid_masks
            timestamps = video._kept_timestamps(_TimestampsKind.LABELS, interval)
            frames_of_video = video._timestamped_frames(timestamps)
            data = _DisplayOrderData(len(timestamps), generic_meta_data=generic_meta_data)
            # The rows of the masks array: the kept labels in timestamp order (frames are stored in decode order)
            kept = sorted(int(row[1]) for row in timestamps if row is not None)

            def frame(
                packet: VideoPacket, index: int, timestamps: Optional[npt.NDArray[np.uint64]]
            ) -> CameraLabelsComponent.VideoWriter._Frame:
                timestamp_us = None if timestamps is None else int(timestamps[1])
                if timestamp_us is not None and timestamp_us not in interval:
                    raise ValueError(
                        f"Label {index} (display order) at {timestamp_us} is kept but outside of the sequence time "
                        f"range {interval} (keep only labels of the sequence: with_label_timestamps(..., keep=None))"
                    )
                return CameraLabelsComponent.VideoWriter._Frame(
                    packet,
                    timestamp_us,
                    None if masks is None else masks[index],
                    data.of_frame(index).get("generic_meta_data"),
                )

            frames = (frame(packet, index, timestamps) for packet, index, timestamps in frames_of_video)
            return self._store_packets(video.encoding, video.codec_config, data.checked(frames), kept)

        def _store_packets(
            self,
            encoding: VideoEncoding,
            codec_config: bytes,
            frames: Iterable[CameraLabelsComponent.VideoWriter._Frame],
            timestamps_us: Sequence[int],
        ) -> "Self":
            """Stores the label video: its packets in decode order, starting with a keyframe, each with the label it is
            (None: decode-only) and its mask, the masks as rows of one array (``timestamps_us``: the labels' timestamps,
            ascending; see :meth:`store_labels`). The video's format must be the schema's."""
            video = self._video
            mapping, planes = ValueMapping.of(video.mapping), Planes.of(video.chroma_format)
            if (encoding.chroma_format, encoding.bit_depth) != (planes.chroma_format, mapping.bits):
                raise ValueError(
                    f"Labels of {mapping.bits}-bit codes are stored as {planes.chroma_format.value} {mapping.bits}-bit "
                    f"video, got {encoding}"
                )
            shape = (encoding.height, encoding.width)
            self._rows = {timestamp_us: row for row, timestamp_us in enumerate(timestamps_us)}
            # [N, H, ceil(W / 8)] packed masks, a chunk per label; labels without invalid pixels write none (0xFF)
            packed_shape = (shape[0], (shape[1] + 7) // 8)
            self._masks_array = masks_array = self._group.create_empty_array(
                "masks",
                shape=(len(timestamps_us), *packed_shape),
                dtype=np.uint8,
                chunks=(1, *packed_shape),
                compression=CameraLabelsComponent._MASK_COMPRESSION,
                fill_value=np.uint8(0xFF),
            )

            def store_frame(frame: CameraLabelsComponent.VideoWriter._Frame, _: npt.NDArray[np.uint64]) -> None:
                timestamp_us = int(cast(int, frame.timestamp_us))
                mask = frame.valid_mask
                if mask is not None and mask.shape != shape:
                    raise ValueError(f"The valid mask of the label {timestamp_us} isn't of the video's size {shape}")
                if mask is not None and not video.has_mask:
                    raise ValueError(
                        f"The label {timestamp_us} has invalid pixels, but the schema states none (has_mask=False)"
                    )
                packed = None if mask is None else mask.packed()
                if packed is not None:
                    masks_array.write(self._rows[timestamp_us], packed)
                self._mask_digests[timestamp_us] = None if packed is None else hashlib.sha256(packed.tobytes()).digest()
                if frame.generic_meta_data:
                    self._meta_data[timestamp_us] = to_json_document(frame.generic_meta_data)

            self._video_stream.store(encoding, codec_config, frames, store_frame)
            if sorted(self._mask_digests) != list(timestamps_us):
                raise ValueError(
                    "The stored labels aren't the kept labels of the video (leading frames of an open GOP?)"
                )
            return self

        def finalize(self) -> None:
            self._video_stream.finalize()
            timestamps_us = list(self._rows)
            self._group.create_array("timestamps_us", np.array(timestamps_us, dtype=np.uint64), chunks="single")
            # The layout of the labels' data (as cameras v2), per-label meta-data (if any) and the labels' digest
            self._component_meta_data["storage"] = CameraLabelsComponent._VIDEO_STORAGE
            if self._meta_data:
                self._component_meta_data["labels_generic_meta_data"] = [
                    self._meta_data.get(ts, {}) for ts in timestamps_us
                ]
            self._component_meta_data["label_data_digest"] = CameraLabelsComponent._label_data_digest(
                self._video_stream.video_data_digest,
                self._descriptor.label_schema,
                [self._mask_digests.get(ts) for ts in timestamps_us],
            )

    #: The compression of the masks' chunks (packed bits: zstd, no shuffle)
    _MASK_COMPRESSION = nodes.BloscCompression(cname="zstd", clevel=9, shuffle="noshuffle")

    @staticmethod
    def _label_data_digest(
        video_data_digest: str, schema: types.LabelSchema, mask_digests: Sequence[Optional[bytes]]
    ) -> str:
        """The digest of the data of labels stored as video: of their video (its digest), the mapping of its samples to
        values (the schema's ``video``, dtype and channels) and their masks (in timestamp order: the SHA-256 of each
        label's packed mask, its row of the masks array; None for labels without invalid pixels)"""
        digest = hashlib.sha256()
        storage = json.dumps(
            {
                "video": schema.to_dict().get("video"),
                "dtype": str(schema.dtype),
                "shape_suffix": list(schema.shape_suffix),
            },
            sort_keys=True,
        ).encode()
        for part in (video_data_digest.encode(), storage):
            digest.update(len(part).to_bytes(8, "little") + part)
        for mask_digest in mask_digests:
            digest.update(b"\x00" if mask_digest is None else b"\x01" + mask_digest)
        return digest.hexdigest()

    # --------------------------------------------------------------------------
    # Reader
    # --------------------------------------------------------------------------

    class VideoStorageReader(_VideoStream.Reader):
        """The video of labels stored as video (see :attr:`CameraLabelsComponent.Reader.video_storage`), read as encoded
        clips of labels by their timestamps, with a cache of decoded frames (see
        :meth:`~ncore.data.v4.CameraSensorComponent.VideoStorageReader`)"""

    class Reader(ComponentReader):
        """Camera-labels component reader of labels of all encodings: raw / image-encoded labels (component version
        v1) and labels stored as video (v2, see :ref:`camera_labels_video`)."""

        @staticmethod
        def get_component_name() -> str:
            return CameraLabelsComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            return version in (CameraLabelsComponent._VERSION, CameraLabelsComponent._VIDEO_VERSION)

        def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
            super().__init__(component_instance_name, component_group)
            self._is_video = self.component_version == CameraLabelsComponent._VIDEO_VERSION
            if self._is_video and (storage := self._component_meta_data.get("storage")) != (
                CameraLabelsComponent._VIDEO_STORAGE
            ):
                raise ValueError(
                    f"The camera labels {component_instance_name!r} (component version {self.component_version}) store "
                    f"their data as {storage!r}, not as 'video' (written by another version of NCore?)"
                )
            self._frame_cache_parameters: Optional[VideoFrameCache.Parameters] = None

        # Timestamps (a chunk read) and the descriptor (a dataclass decode) are loaded on first use rather than
        # in the constructor, so opening sequences with many label components stays cheap until they are accessed.

        @functools.cached_property
        def _timestamps_us(self) -> npt.NDArray[np.uint64]:
            return self._group.array("timestamps_us").read()

        @functools.cached_property
        def _timestamp_to_index(self) -> Dict[int, int]:
            return {int(ts): i for i, ts in enumerate(self._timestamps_us)}

        @functools.cached_property
        def _descriptor(self) -> types.CameraLabelDescriptor:
            return types.CameraLabelDescriptor.from_dict(self._group.group("labels").attr_dict("descriptor"))

        # -- properties --------------------------------------------------------

        @property
        def label_descriptor(self) -> types.CameraLabelDescriptor:
            return self._descriptor

        @property
        def labels_count(self) -> int:
            return len(self._timestamps_us)

        @property
        def timestamps_us(self) -> npt.NDArray[np.uint64]:
            return self._timestamps_us

        # -- per-label access --------------------------------------------------

        def _check_timestamp(self, timestamp_us: int) -> int:
            """The index of a label by its timestamp (KeyError for other timestamps)"""
            if (index := self._timestamp_to_index.get(timestamp_us)) is None:
                raise KeyError(
                    f"Unknown timestamp: {timestamp_us}. Available: {list(self._timestamp_to_index.keys())[:5]}..."
                )
            return index

        def _label_group(self, timestamp_us: int) -> nodes.Group:
            self._check_timestamp(timestamp_us)
            return self._group.group(f"labels/{timestamp_us}")

        # -- labels stored as video (component version v2) -----------------------

        @property
        def video_storage(self) -> Optional[CameraLabelsComponent.VideoStorageReader]:
            """The video of labels stored as video (None for raw / image-encoded labels)"""
            return self._video_storage if self._is_video else None

        @functools.cached_property
        def _video_storage(self) -> CameraLabelsComponent.VideoStorageReader:
            storage = CameraLabelsComponent.VideoStorageReader(
                self._group, self._timestamps_us, self._timestamp_to_index, f"camera labels {self.instance_name!r}"
            )
            if self._frame_cache_parameters is not None:
                storage.set_video_frame_cache(VideoFrameCache(self._frame_cache_parameters))
            return storage

        def _set_video_frame_cache_parameters(self, parameters: Optional[VideoFrameCache.Parameters]) -> None:
            """Sets the parameters of the cache of decoded frames of labels stored as video (applied when the video is
            opened, on first use)"""
            self._frame_cache_parameters = parameters
            if "_video_storage" in self.__dict__:
                self._video_storage.set_video_frame_cache(VideoFrameCache(parameters))

        @property
        def label_data_digest(self) -> Optional[str]:
            """The SHA-256 digest (hex) of the data of labels stored as video: their video, the mapping of its samples to
            values and their masks (None for raw / image-encoded labels)"""
            return cast(Optional[str], self._component_meta_data.get("label_data_digest")) if self._is_video else None

        @functools.cached_property
        def _masks(self) -> nodes.Array:
            """The packed masks [N, H, ceil(W / 8)] of the labels (one chunk each, read per label)"""
            return self._group.array("masks")

        @functools.cached_property
        def _labels_generic_meta_data(self) -> List[JsonDocument]:
            stored = self._component_meta_data.get("labels_generic_meta_data")
            if stored is None:
                return [{} for _ in range(self.labels_count)]
            return cast(List[JsonDocument], stored)

        def _video_label_encoding(self) -> types.VideoLabelEncoding:
            video = self._descriptor.label_schema.video
            if video is None or not video.is_known:
                raise ValueError(
                    f"The camera labels {self.instance_name!r} are stored as video of a value mapping / plane layout "
                    "unknown to this version of NCore"
                )
            return video

        def _shape(self) -> Tuple[int, int]:
            encoding = self._video_storage.encoding
            return encoding.height, encoding.width

        def get_valid_masks(self, timestamps_us: Sequence[int]) -> List[npt.NDArray[np.bool_]]:
            """Returns the valid pixels [H, W] bool of labels, in their order (labels stored as video: as stored; raw /
            image-encoded labels: all True)"""
            if not self._is_video:
                return [np.ones(self._label_shape(timestamp_us), dtype=bool) for timestamp_us in timestamps_us]
            shape = self._shape()
            return [unpack_mask(self._masks.read(self._check_timestamp(ts)), shape) for ts in timestamps_us]

        async def get_valid_masks_async(self, timestamps_us: Sequence[int]) -> List[npt.NDArray[np.bool_]]:
            """Asynchronous :meth:`get_valid_masks` (masks read concurrently)"""
            if not self._is_video:
                return self.get_valid_masks(timestamps_us)
            shape = self._shape()
            rows = [self._check_timestamp(ts) for ts in timestamps_us]
            packed = await asyncio.gather(*(self._masks.read_async(row) for row in rows))
            return [unpack_mask(mask, shape) for mask in packed]

        def _label_shape(self, timestamp_us: int) -> Tuple[int, int]:
            """The size [H, W] of a raw / image-encoded label (read)"""
            data = np.asarray(self.get_label(timestamp_us).get_data())
            return int(data.shape[0]), int(data.shape[1])

        def _fill(self, fill: Optional[float]) -> float:
            """The value of invalid pixels of reads: ``fill``, else the schema's, else NaN (float) / 0 (integer)"""
            if fill is not None:
                return fill
            video = self._video_label_encoding()
            if video.fill_value is not None:
                return video.fill_value
            return float("nan") if np.issubdtype(self._descriptor.label_schema.dtype, np.floating) else 0.0

        def _values(self, decoded: DLPackArray, packed: npt.NDArray[np.uint8], fill: float) -> DLPackArray:
            """The label values of a decoded frame (NATIVE planes, numpy or torch on its device), mask applied"""
            schema = self._descriptor.label_schema
            video = self._video_label_encoding()
            mapping, planes = ValueMapping.of(video.mapping), Planes.of(video.chroma_format)
            array: AnyArray = cast("torch.Tensor", decoded) if _is_torch_tensor(decoded) else np.asarray(decoded)
            valid = None if bool((packed == 0xFF).all()) else unpack_mask(packed, self._shape())
            return mapping.decode(unpack_planes(array, planes, schema.channels), schema.dtype, valid, fill)

        def get_labels_data(
            self,
            timestamps_us: Sequence[int],
            *,
            decoders: Optional[CameraDecoders] = None,
            fill: Optional[float] = None,
        ) -> List[DLPackArray]:
            """Returns the data of labels, in their order: [H, W] / [H, W, C] of the schema's dtype.

            Labels stored as video are decoded GOP-wise (frames sharing GOPs decoded together, via the cache of decoded
            frames) to their stored values (:attr:`~ncore.data.camera_codecs.ImageForm.NATIVE`), mapped to the label
            values on the decoder's device (numpy arrays of CPU decoders, torch tensors of decoders returning GPU
            tensors), with ``fill`` at invalid pixels (None: the schema's ``fill_value``, else NaN of float labels, 0
            of integer labels). Raw / image-encoded labels are read one by one (``fill`` doesn't apply).
            """
            if not self._is_video:
                return [self.get_label(timestamp_us).get_data(decoders=decoders) for timestamp_us in timestamps_us]
            fill_value = self._fill(fill)
            indices = [self._check_timestamp(timestamp_us) for timestamp_us in timestamps_us]
            decoded = self._video_storage._decode_arrays(indices, decoders, ImageForm.NATIVE)
            return [self._values(decoded[index], self._masks.read(index), fill_value) for index in indices]

        async def get_labels_data_async(
            self,
            timestamps_us: Sequence[int],
            *,
            decoders: Optional[CameraDecoders] = None,
            fill: Optional[float] = None,
        ) -> List[DLPackArray]:
            """Asynchronous :meth:`get_labels_data`: reads the clips and masks concurrently, decodes on worker threads"""
            if not self._is_video:
                return list(
                    await asyncio.gather(
                        *(
                            self.get_label(timestamp_us).get_data_async(decoders=decoders)
                            for timestamp_us in timestamps_us
                        )
                    )
                )
            fill_value = self._fill(fill)
            indices = [self._check_timestamp(timestamp_us) for timestamp_us in timestamps_us]
            decoded, masks = await asyncio.gather(
                self._video_storage._decode_arrays_async(indices, decoders, ImageForm.NATIVE),
                asyncio.gather(*(self._masks.read_async(index) for index in indices)),
            )
            return [self._values(decoded[index], mask, fill_value) for index, mask in zip(indices, masks)]

        class CameraLabelHandle:
            """References label data without eagerly loading it.

            Implements the :class:`CameraLabelHandleProtocol` protocol, providing access to the label
            data, schema, timestamp, and per-label metadata.
            """

            def __init__(
                self,
                label_group: Optional[nodes.Group],
                descriptor: types.CameraLabelDescriptor,
                timestamp_us: int,
                generic_meta_data: JsonDocument,
                *,
                reader: Optional[CameraLabelsComponent.Reader] = None,
            ) -> None:
                # (labels stored as video: no group, read via their reader)
                self._label_group = label_group
                self._descriptor = descriptor
                self._timestamp_us = timestamp_us
                self._generic_meta_data = generic_meta_data
                self._reader = reader

            def _group(self) -> nodes.Group:
                return cast(nodes.Group, self._label_group)

            @property
            def descriptor(self) -> types.CameraLabelDescriptor:
                return self._descriptor

            @property
            def timestamp_us(self) -> int:
                return self._timestamp_us

            @property
            def generic_meta_data(self) -> JsonDocument:
                return self._generic_meta_data

            def get_data(
                self, *, decoders: Optional[CameraDecoders] = None, fill: Optional[float] = None
            ) -> DLPackArray:
                """Load and return the label data, as an array of the decoder that decoded it (numpy arrays of raw
                labels and CPU decoders, torch tensors of decoders returning GPU tensors).

                For RAW encoding, applies de-quantization if specified in the schema.
                For IMAGE_ENCODED encoding, decodes the stored values of the image with the image decoder of
                ``decoders`` (see :mod:`ncore.data.camera_codecs`), single-band images as [H, W].
                For VIDEO_ENCODED encoding, decodes the label's frame with the video decoder of ``decoders`` and maps
                its samples to the label values on the decoder's device, with ``fill`` at invalid pixels (None: the
                schema's ``fill_value``, else NaN of float labels, 0 of integer labels); see
                :meth:`CameraLabelsComponent.Reader.get_labels_data`. ``fill`` applies to labels stored as video only.
                """
                if self._reader is not None:
                    return self._reader.get_labels_data([self._timestamp_us], decoders=decoders, fill=fill)[0]
                data = self._group().array("data")
                if self._descriptor.label_schema.encoding == types.LabelEncoding.RAW:
                    return self._decode_raw(data.read())
                elif self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return self._decode_image(data.read_bytes(), decoders)
                else:
                    raise ValueError(f"Unsupported label encoding: {self._descriptor.label_schema.encoding}")

            async def get_data_async(
                self, *, decoders: Optional[CameraDecoders] = None, fill: Optional[float] = None
            ) -> DLPackArray:
                """Asynchronous :meth:`get_data` (image-encoded labels and videos decoded on a worker thread)"""
                if self._reader is not None:
                    labels = await self._reader.get_labels_data_async(
                        [self._timestamp_us], decoders=decoders, fill=fill
                    )
                    return labels[0]
                data = self._group().array("data")
                if self._descriptor.label_schema.encoding == types.LabelEncoding.RAW:
                    return self._decode_raw(await data.read_async())
                elif self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return await run_in_thread(self._decode_image, await data.read_bytes_async(), decoders)
                else:
                    raise ValueError(f"Unsupported label encoding: {self._descriptor.label_schema.encoding}")

            def _decode_raw(self, arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
                # De-quantize if configured
                if (q := self._descriptor.label_schema.quantization) is not None:
                    arr = (arr.astype(q.intermediate_dtype) * q.scale + q.offset).astype(
                        self._descriptor.label_schema.dtype
                    )
                return arr

            def _encoded_image(self, data: bytes) -> EncodedImage:
                return EncodedImage(
                    data, ImageEncoding.parse(unpack_optional(self._descriptor.label_schema.encoded_format))
                )

            def _decode_image(self, raw_bytes: bytes, decoders: Optional[CameraDecoders]) -> npt.NDArray[Any]:
                schema = self._descriptor.label_schema
                array = self._encoded_image(raw_bytes).decode(decoders, form=ImageForm.NATIVE).to_numpy()
                return np.asarray(array[..., 0] if array.shape[-1] == 1 else array, dtype=schema.dtype)

            def get_valid_mask(self) -> npt.NDArray[np.bool_]:
                """Returns the valid pixels [H, W] bool of the label (labels stored as video: as stored; raw /
                image-encoded labels: all True)"""
                if self._reader is not None:
                    return self._reader.get_valid_masks([self._timestamp_us])[0]
                data = np.asarray(self.get_data())
                return np.ones(data.shape[:2], dtype=bool)

            def get_encoded_data(self) -> Optional[EncodedImage]:
                """Returns the encoded image of IMAGE_ENCODED labels (as stored), None for RAW and VIDEO_ENCODED labels
                (the encoded clips of labels stored as video: :attr:`CameraLabelsComponent.Reader.video_storage`)"""
                if self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return self._encoded_image(self._group().array("data").read_bytes())
                return None

            async def get_encoded_data_async(self) -> Optional[EncodedImage]:
                """Asynchronous :meth:`get_encoded_data`"""
                if self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return self._encoded_image(await self._group().array("data").read_bytes_async())
                return None

        def get_label(self, timestamp_us: int) -> CameraLabelHandle:
            """Return a lazy handle to the label data at the given timestamp."""
            if self._is_video:
                index = self._check_timestamp(timestamp_us)
                return self.CameraLabelHandle(
                    None, self._descriptor, timestamp_us, self._labels_generic_meta_data[index], reader=self
                )
            label_group = self._label_group(timestamp_us)
            return self.CameraLabelHandle(
                label_group, self._descriptor, timestamp_us, label_group.attr_dict("generic_meta_data")
            )
