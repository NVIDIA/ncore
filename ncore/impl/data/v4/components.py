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
import io
import json
import logging
import sys
import warnings

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Coroutine,
    Dict,
    Generator,
    List,
    Literal,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    overload,
)

import dataclasses_json
import numpy as np
import PIL.Image as PILImage

from typing_extensions import Concatenate, ParamSpec, TypedDict, deprecated
from upath import UPath

from ncore.impl.common.async_util import run_in_thread
from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.common.util import MD5Hasher, unpack_optional
from ncore.impl.data import nodes, stores, types, util
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders, _decoders_for
from ncore.impl.data.camera_codecs.image import (
    EncodedImage,
    ImageDecoder,
    ImageEncoding,
    ImageValuesDecoder,
    image_decoders,
)
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoDecoder, VideoFrameCache, _copy_image, video_decoders
from ncore.impl.data.deprecation import NCoreDeprecationWarning, deprecation_message
from ncore.impl.data.itar import DEFAULT_INDEX_TAIL_READ_SIZE, IndexTailRetention, check_index_tail_retention
from ncore.impl.data.json_types import JsonDocument, JsonDocumentLike, to_json_document
from ncore.impl.data.types import PointCloud


if TYPE_CHECKING:
    import numpy.typing as npt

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
        generic_meta_data: JsonDocumentLike,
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
        self._generic_meta_data = to_json_document(generic_meta_data)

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

            # (hierarchies are opened as soon as their stores are opened, in order, while the remaining stores
            # are still being opened)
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
            # (opening the archive reads its index, a missing archive raises FileNotFoundError: no requests
            # check its existence beforehand, which add latency to opening remote archives)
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


def _image_decoder(encoding: ImageEncoding, decoders: Optional[CameraDecoders]) -> ImageDecoder:
    """The decoder to decode images of the encoding with: the first of the image decoders of the read (else of the
    default decoders) supporting the encoding (see :meth:`DecoderRegistry.resolve`, raising LookupError if none of them
    does)"""
    return image_decoders.resolve(encoding, _decoders_for(decoders, "image"))


def _decode_images(decoder: ImageDecoder, images: List[EncodedImage]) -> List[DecodedImage]:
    """Decodes images (as one batch) to decoded images, in the order of the images"""
    return [DecodedImage(array) for array in decoder.decode_images(images)]


def _decode_image_values(image: EncodedImage, decoders: Optional[CameraDecoders]) -> DecodedImage:
    """Decodes the stored values of an image of values (a mask or a label), with the first of the image decoders of
    a read (else of the default decoders) implementing :class:`ImageValuesDecoder` and supporting the image's encoding
    (raises LookupError if none of them does)"""
    image_decoders_of_read = _decoders_for(decoders, "image")
    # (a capability of image decoders: decoders converting images to colors only would change the values)
    values_decoders = [decoder for decoder in image_decoders_of_read if isinstance(decoder, ImageValuesDecoder)]
    if image_decoders_of_read and not values_decoders:
        raise LookupError(
            f"None of the image decoders decodes the stored values of images (ImageValuesDecoder), needed for "
            f"masks and labels of {image.encoding}, tried: {', '.join(map(repr, image_decoders_of_read))}"
        )
    skipped = [decoder for decoder in image_decoders_of_read if not isinstance(decoder, ImageValuesDecoder)]
    try:
        resolved = image_decoders.resolve(image.encoding, cast(List[ImageDecoder], values_decoders))
    except LookupError as error:
        if not skipped:
            raise
        raise LookupError(
            f"{error.args[0]}; skipped (no ImageValuesDecoder, needed for masks and labels): "
            f"{', '.join(map(repr, skipped))}"
        ) from None
    decoder = cast(ImageValuesDecoder, resolved)
    (array,) = decoder.decode_image_values([image])
    return DecodedImage(array)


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
            # named camera sensor masks
            mask_images: Dict[str, PILImage.Image],
        ) -> "Self":
            """Store camera-associated masks"""

            # Store mask names
            camera_grp = self._cameras_group.create_group(
                camera_id, attributes={"mask_names": list(mask_images.keys())}
            )

            # Store mask images
            for mask_name, mask_image in mask_images.items():
                with io.BytesIO() as buffer:
                    FORMAT = "png"
                    mask_image.save(buffer, format=FORMAT, optimize=True)  # encodes as png
                    # store mask data (uncompressed, as already encoded)
                    camera_grp.create_bytes_array(mask_name, buffer.getvalue(), attributes={"format": FORMAT})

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
            """The array of the encoded image of a camera mask"""
            return self._group.array(f"cameras/{camera_id}/{mask_name}")

        def get_camera_mask(
            self, camera_id: str, mask_name: str, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Returns a constant named camera mask: its stored values, decoded (e.g., palette indices or 0 / 1 of
            bilevel masks as a uint8 array ``[H, W, 1]``; see :class:`~ncore.data.camera_codecs.ImageValuesDecoder`).

            Args:
                camera_id: The camera of the mask
                mask_name: The name of the mask
                decoders: The decoders to decode the mask with: the first image decoder implementing
                    :class:`~ncore.data.camera_codecs.ImageValuesDecoder` and supporting the mask's encoding decodes it
                    (None, or no image decoders: the default decoders, see
                    :func:`ncore.data.camera_codecs.set_default_decoders`). Raises LookupError if none of them does,
                    and ValueError for masks stored in formats unsupported by NCore.
            """
            mask_array = self._mask_array(camera_id, mask_name)
            return _decode_image_values(EncodedImage(mask_array.read_bytes(), mask_array.attr_str("format")), decoders)

        async def get_camera_mask_async(
            self, camera_id: str, mask_name: str, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Asynchronous :meth:`get_camera_mask` (decoded on a worker thread, without blocking the event loop)"""
            mask_array = self._mask_array(camera_id, mask_name)
            image = EncodedImage(await mask_array.read_bytes_async(), mask_array.attr_str("format"))
            return await run_in_thread(_decode_image_values, image, decoders)

        def get_camera_masks(
            self, camera_id: str, *, decoders: Optional[CameraDecoders] = None
        ) -> Generator[Tuple[str, DecodedImage]]:
            """Returns all constant named camera masks, decoded as :meth:`get_camera_mask`"""
            for mask_name in self.get_camera_mask_names(camera_id):
                yield mask_name, self.get_camera_mask(camera_id, mask_name, decoders=decoders)

        # Deprecated APIs (PIL images as stored: also of masks stored in formats unsupported by NCore)

        def _pil_mask_image(self, data: bytes, mask_array: nodes.Array) -> PILImage.Image:
            """A mask image as PIL image, as ncore 20.1 read it (opened as stored, decoded lazily by PIL)"""
            return PILImage.open(io.BytesIO(data), formats=[mask_array.attr_str("format")])

        @deprecated(
            deprecation_message("MasksComponent.Reader.get_camera_mask_image()", "get_camera_mask().to_pil_image()"),
            category=NCoreDeprecationWarning,
        )
        def get_camera_mask_image(self, camera_id: str, mask_name: str) -> PILImage.Image:
            """Returns constant named camera mask image (deprecated: use
            ``get_camera_mask(camera_id, mask_name).to_pil_image()``)"""
            mask_array = self._mask_array(camera_id, mask_name)
            return self._pil_mask_image(mask_array.read_bytes(), mask_array)

        @deprecated(
            deprecation_message(
                "MasksComponent.Reader.get_camera_mask_image_async()", "get_camera_mask_async() / to_pil_image()"
            ),
            category=NCoreDeprecationWarning,
        )
        def get_camera_mask_image_async(self, camera_id: str, mask_name: str) -> Coroutine[Any, Any, PILImage.Image]:
            """Asynchronous :meth:`get_camera_mask_image` (deprecated: use :meth:`get_camera_mask_async` and
            ``to_pil_image()``; warns when called, not when awaited)"""
            return self._pil_mask_image_async(camera_id, mask_name)

        async def _pil_mask_image_async(self, camera_id: str, mask_name: str) -> PILImage.Image:
            mask_array = self._mask_array(camera_id, mask_name)
            return self._pil_mask_image(await mask_array.read_bytes_async(), mask_array)

        @deprecated(
            deprecation_message("MasksComponent.Reader.get_camera_mask_images()", "get_camera_masks()"),
            category=NCoreDeprecationWarning,
        )
        def get_camera_mask_images(self, camera_id: str) -> Generator[Tuple[str, PILImage.Image]]:
            """Returns all constant named camera mask images (deprecated: use :meth:`get_camera_masks` and
            ``to_pil_image()``)"""
            return self._pil_mask_images(camera_id)

        def _pil_mask_images(self, camera_id: str) -> Generator[Tuple[str, PILImage.Image]]:
            """All mask images of a camera as PIL images, as ncore 20.1 read them"""
            for mask_name in self.get_camera_mask_names(camera_id):
                mask_array = self._mask_array(camera_id, mask_name)
                yield mask_name, self._pil_mask_image(mask_array.read_bytes(), mask_array)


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
        # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data
        generic_data: Dict[str, npt.NDArray[Any]],
        generic_meta_data: JsonDocumentLike,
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
        frame_generic_data_group = frame_group.create_group("generic_data", attributes=generic_meta_data)
        for name, value in generic_data.items():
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

    def get_frame_index(self, timestamp_us: int) -> int:
        """Returns the index of a frame (in :attr:`frames_timestamps_us`) by its end-of-frame timestamp (raises KeyError
        for timestamps which aren't end-of-frame timestamps of frames)"""
        end_timestamps_us = self._frames_timestamps_us[:, 1]
        index = int(np.searchsorted(end_timestamps_us, timestamp_us))
        if index == len(end_timestamps_us) or int(end_timestamps_us[index]) != timestamp_us:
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


#: The deprecation message of the image of frames stored as image_binary_data and image_format
_STORE_FRAME_DEPRECATION = deprecation_message(
    "CameraSensorComponent.Writer.store_frame(image_binary_data, image_format, ...)",
    "store_frame(image=EncodedImage(image_binary_data, image_format), ...)",
)

#: The replacement of the deprecated frame handles and their reads, named in their deprecation warnings
_FRAME_HANDLE_REPLACEMENT = (
    "(reader, timestamp_us) with get_encoded_image() / get_encoded_image_async() (or get_decoded_image() / "
    "get_decoded_image_async())"
)


def _encoded_image_data(image: EncodedImage) -> types.EncodedImageData:  # ty: ignore[deprecated]
    """Returns an encoded image as (deprecated) encoded image data, of the image's codec name"""
    return types.EncodedImageData._create(image.data, image.encoding.codec.value)  # ty: ignore[deprecated]


async def _encoded_image_data_async(image: Awaitable[EncodedImage]) -> types.EncodedImageData:  # ty: ignore[deprecated]
    """Returns an encoded image read asynchronously as (deprecated) encoded image data"""
    return _encoded_image_data(await image)


class CameraSensorComponent:
    """Camera sensor data component"""

    COMPONENT_NAME: str = "cameras"

    class Writer(BaseSensorComponentWriter):
        """Camera sensor data component writer"""

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current camera sensor component"""
            return CameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current camera sensor component"""
            return "v1"

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)

            # The image format of all frames (constant per component, set by the first frame)
            self._image_format: Optional[str] = None

        def finalize(self) -> None:
            super().finalize()

            if self._image_format is not None:
                self._frames_group.update_attrs({"image_format": self._image_format})

        @overload
        @deprecated(_STORE_FRAME_DEPRECATION, category=NCoreDeprecationWarning)
        def store_frame(
            self,
            image_binary_data: bytes,
            image_format: str,
            frame_timestamps_us: npt.NDArray[np.uint64],
            generic_data: Dict[str, npt.NDArray[Any]],
            generic_meta_data: JsonDocumentLike,
        ) -> "Self": ...

        @overload
        def store_frame(
            self,
            *,
            image: EncodedImage,
            frame_timestamps_us: npt.NDArray[np.uint64],
            generic_data: Dict[str, npt.NDArray[Any]],
            generic_meta_data: JsonDocumentLike,
        ) -> "Self": ...

        def store_frame(
            self,
            # image data and its image format (a codec name, see ImageEncoding.parse: e.g., "jpg" / "JPEG" are stored
            # as "jpeg"; unsupported formats raise ValueError), or the encoded image (keyword-only, instead of both)
            image_binary_data: Optional[bytes] = None,
            image_format: Optional[str] = None,
            # start-of-frame / end-of-frame timestamps
            frame_timestamps_us: Optional[npt.NDArray[np.uint64]] = None,
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
            *,
            image: Optional[EncodedImage] = None,
        ) -> "Self":
            """Stores a frame: its encoded image (``image``), its start-of-frame / end-of-frame timestamps, and its
            generic data and meta-data.

            Passing the image as ``image_binary_data`` and ``image_format`` (positionally, as ncore 20.1) is deprecated:
            pass ``image=EncodedImage(image_binary_data, image_format)`` instead.
            """
            if image is not None:
                if image_binary_data is not None or image_format is not None:
                    raise TypeError("Pass either image, or image_binary_data and image_format, not both")
            elif image_binary_data is None or image_format is None:
                raise TypeError("Missing the frame's image: pass image, or image_binary_data and image_format")
            else:
                # (the deprecated overload: its decorator marks it for type checkers, the warning at runtime is here,
                # attributed to the caller)
                warnings.warn(_STORE_FRAME_DEPRECATION, NCoreDeprecationWarning, stacklevel=2)
                image = EncodedImage(image_binary_data, image_format)
            if frame_timestamps_us is None or generic_data is None or generic_meta_data is None:
                raise TypeError("Missing frame_timestamps_us, generic_data or generic_meta_data")

            # All frames of a camera share their image format (stored as the codec name)
            stored_format = image.encoding.codec.value
            if self._image_format is None:
                self._image_format = stored_format
            elif stored_format != self._image_format:
                raise ValueError(
                    f"All frames of a camera must share their image format, got image format {stored_format!r} for a "
                    f"camera with frames of image format {self._image_format!r}"
                )

            # Initialize frame
            frame_group = self._store_base_frame(frame_timestamps_us, generic_data, generic_meta_data)

            # Store image data (uncompressed, as already encoded)
            frame_group.create_bytes_array("image", image.data, attributes={"format": stored_format})

            return self

    class Reader(BaseSensorComponentReader):
        """Camera sensor data component reader.

        Frames are referenced by their end-of-frame timestamps. Decoded images are uint8 arrays of shape ``[H, W, C]``
        in the memory of the device of their decoder (see :mod:`ncore.data.camera_codecs`).
        """

        def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
            super().__init__(component_instance_name, component_group)

            # The encoding of the images (determined on first use: cameras with images of unsupported formats still
            # open, e.g., for their timestamps)
            self._image_encoding: Optional[ImageEncoding] = None

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return CameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def _stored_image_format(self) -> Optional[str]:
            """The camera-level stored image format (None for components written by ncore <= 20.0)"""
            frames_attrs = self._group.group("frames").attrs
            return cast(str, frames_attrs["image_format"]) if "image_format" in frames_attrs else None

        @property
        def image_encoding(self) -> ImageEncoding:
            """The encoding of the images of the camera (constant per camera).

            Determined on first use, so cameras with images of unsupported formats still open (e.g., for their
            timestamps and generic data). Raises ValueError for cameras without frames (writers store no image format
            for them, neither ncore <= 20.0 nor later versions), and for images of formats unsupported by NCore.
            """
            if self._image_encoding is None:
                image_format = self._stored_image_format()
                if image_format is None:
                    # (components written by ncore <= 20.0: the format of the first frame, shared by all frames)
                    if not self.frames_count:
                        raise ValueError(f"The camera {self.instance_name!r} has no frames, and no image encoding")
                    image_format = self._first_frame_image_format()
                try:
                    self._image_encoding = ImageEncoding.parse(image_format)
                except ValueError as error:
                    raise ValueError(
                        f"The images of the camera {self.instance_name!r} can't be decoded: {error}"
                    ) from None
            return self._image_encoding

        def _first_frame_image_format(self) -> str:
            """The stored image format of the first frame (of components written by ncore <= 20.0, which store the image
            format per frame only)"""
            return self._image_array(int(self._frames_timestamps_us[0, 1])).attr_str("format")

        async def _image_encoding_async(self) -> ImageEncoding:
            """:attr:`image_encoding`, determined on a worker thread on first use (reading the first frame's image
            format of components written by ncore <= 20.0 would block the event loop)"""
            if self._image_encoding is not None:
                return self._image_encoding
            return await run_in_thread(lambda: self.image_encoding)

        def _image_array(self, timestamp_us: int) -> nodes.Array:
            """The array of the encoded image of a frame"""
            return self._group.array(self._frame_path(timestamp_us, "image"))

        def get_encoded_image(self, timestamp_us: int) -> EncodedImage:
            """Returns the frame's encoded image"""
            return EncodedImage(self._image_array(timestamp_us).read_bytes(), self.image_encoding)

        async def get_encoded_image_async(self, timestamp_us: int) -> EncodedImage:
            """Asynchronous :meth:`get_encoded_image`"""
            encoding = await self._image_encoding_async()
            return EncodedImage(await self._image_array(timestamp_us).read_bytes_async(), encoding)

        def get_decoded_image(self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None) -> DecodedImage:
            """Returns the image of the frame decoded to a uint8 array of shape ``[H, W, C]`` in the memory of the
            decoder's device.

            Args:
                timestamp_us: The end-of-frame timestamp of the frame
                decoders: The decoders to decode the image with, by camera kind: the first image decoder supporting the
                    encoding of the camera's images decodes them (None, or no image decoders: the default decoders, see
                    :func:`ncore.data.camera_codecs.set_default_decoders`). Raises LookupError if none of them supports
                    the encoding.
            """
            resolved = _image_decoder(self.image_encoding, decoders)
            (frame,) = _decode_images(resolved, [self.get_encoded_image(timestamp_us)])
            return frame

        def get_decoded_images(
            self, timestamps_us: Sequence[int], *, decoders: Optional[CameraDecoders] = None
        ) -> List[DecodedImage]:
            """Returns the images of frames decoded as :meth:`get_decoded_image`, in the order of the timestamps
            (decoded as one batch)"""
            resolved = _image_decoder(self.image_encoding, decoders)
            return _decode_images(resolved, [self.get_encoded_image(timestamp_us) for timestamp_us in timestamps_us])

        async def get_decoded_image_async(
            self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Asynchronous :meth:`get_decoded_image` (decoded on a worker thread, without blocking the event loop)"""
            resolved = _image_decoder(await self._image_encoding_async(), decoders)
            (frame,) = await run_in_thread(_decode_images, resolved, [await self.get_encoded_image_async(timestamp_us)])
            return frame

        async def get_decoded_images_async(
            self, timestamps_us: Sequence[int], *, decoders: Optional[CameraDecoders] = None
        ) -> List[DecodedImage]:
            """Asynchronous :meth:`get_decoded_images` (read concurrently, decoded on a worker thread, without blocking
            the event loop)"""
            resolved = _image_decoder(await self._image_encoding_async(), decoders)
            images = await asyncio.gather(
                *(self.get_encoded_image_async(timestamp_us) for timestamp_us in timestamps_us)
            )
            return await run_in_thread(_decode_images, resolved, list(images))

        # Deprecated APIs (wrapping the APIs above)

        @property
        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.image_format", "image_encoding"),
            category=NCoreDeprecationWarning,
        )
        def image_format(self) -> Optional[str]:
            """The image format shared by all frames of the camera (None for components written by ncore <= 20.0,
            which only store the format per frame, and for cameras without frames) (deprecated: use
            :attr:`image_encoding`)"""
            return self._stored_image_format()

        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.EncodedImageDataHandle", _FRAME_HANDLE_REPLACEMENT),
            category=NCoreDeprecationWarning,
        )
        class EncodedImageDataHandle:
            """References encoded image data without loading it (deprecated: pass the reader and the frame's
            timestamp instead, and read with :meth:`CameraSensorComponent.Reader.get_encoded_image` /
            :meth:`CameraSensorComponent.Reader.get_encoded_image_async` (or
            :meth:`CameraSensorComponent.Reader.get_decoded_image` /
            :meth:`CameraSensorComponent.Reader.get_decoded_image_async`)).

            Args:
                image_array: The array of the frame's encoded image
            """

            def __init__(self, image_array: nodes.Array) -> None:
                self._image_array = image_array

            @classmethod
            def _create(cls, image_array: nodes.Array) -> "Self":
                """Returns a handle without a deprecation warning (for the deprecated get_frame_handle, which warns
                itself: constructing the deprecated class warns, while ``object.__new__`` doesn't)"""
                handle = object.__new__(cls)
                handle.__init__(image_array)
                return handle

            @deprecated(
                deprecation_message(
                    "CameraSensorComponent.Reader.EncodedImageDataHandle.get_data()", _FRAME_HANDLE_REPLACEMENT
                ),
                category=NCoreDeprecationWarning,
            )
            def get_data(self) -> types.EncodedImageData:  # ty: ignore[deprecated]
                """Loads the referenced encoded image data to memory (deprecated)"""
                image_array = self._image_array
                return _encoded_image_data(EncodedImage(image_array.read_bytes(), image_array.attr_str("format")))

            @deprecated(
                deprecation_message(
                    "CameraSensorComponent.Reader.EncodedImageDataHandle.get_data_async()", _FRAME_HANDLE_REPLACEMENT
                ),
                category=NCoreDeprecationWarning,
            )
            def get_data_async(self) -> Coroutine[Any, Any, types.EncodedImageData]:  # ty: ignore[deprecated]
                """Asynchronous :meth:`get_data` (deprecated; warns when called, not when awaited)"""
                return _encoded_image_data_async(self._read_async())

            async def _read_async(self) -> EncodedImage:
                """The referenced encoded image, read asynchronously"""
                image_array = self._image_array
                return EncodedImage(await image_array.read_bytes_async(), image_array.attr_str("format"))

        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.get_frame_handle()", _FRAME_HANDLE_REPLACEMENT),
            category=NCoreDeprecationWarning,
        )
        def get_frame_handle(self, timestamp_us: int) -> EncodedImageDataHandle:  # ty: ignore[deprecated]
            """Returns a handle of the frame's encoded image data (deprecated: pass the reader and the frame's
            timestamp instead, and read with :meth:`get_encoded_image` / :meth:`get_encoded_image_async` (or
            :meth:`get_decoded_image` / :meth:`get_decoded_image_async`))"""
            return self.EncodedImageDataHandle._create(self._image_array(timestamp_us))

        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.get_frame_data()", "get_encoded_image()"),
            category=NCoreDeprecationWarning,
        )
        def get_frame_data(self, timestamp_us: int) -> types.EncodedImageData:  # ty: ignore[deprecated]
            """Returns the frame's encoded image data (deprecated: use :meth:`get_encoded_image`)"""
            return _encoded_image_data(self.get_encoded_image(timestamp_us))

        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.get_frame_data_async()", "get_encoded_image_async()"),
            category=NCoreDeprecationWarning,
        )
        def get_frame_data_async(
            self,
            timestamp_us: int,
        ) -> Coroutine[Any, Any, types.EncodedImageData]:  # ty: ignore[deprecated]
            """Asynchronous :meth:`get_frame_data` (deprecated: use :meth:`get_encoded_image_async`; warns when called,
            not when awaited)"""
            return _encoded_image_data_async(self.get_encoded_image_async(timestamp_us))

        @deprecated(
            deprecation_message("CameraSensorComponent.Reader.get_frame_image()", "get_decoded_image().to_pil_image()"),
            category=NCoreDeprecationWarning,
        )
        def get_frame_image(self, timestamp_us: int) -> PILImage.Image:
            """Returns the frame's decoded image, decoded by the default image decoders (deprecated: use
            ``get_decoded_image(timestamp_us).to_pil_image()``, see :class:`~ncore.data.camera_codecs.DecodedImage`)"""
            return self.get_decoded_image(timestamp_us).to_pil_image()


class VideoCameraSensorComponent:
    """Camera sensor data component storing the camera's frames as video (*video cameras*, see
    :class:`CameraSensorComponent` for image-based cameras storing each frame as an encoded image).

    The compressed video bitstream of the camera's recording is stored as is (passed through without re-encoding, in
    its container-free form: H.264 / HEVC as Annex B byte streams, AV1 as OBU streams), split into GOPs (a keyframe and
    the packets following it in decode order up to the next keyframe), together with an index of all packets. Frames
    (timestamps, generic data) are stored as for image-based cameras, in display order.

    A *packet* holds one compressed frame of the video. Packets required to decode frames, but which are not frames of
    the camera themselves (e.g., packets outside of the sequence time range preceding a cut through a GOP), are stored
    as *decode-only* packets. The images of frames are decoded from *clips* (see
    :meth:`Reader.get_encoded_video_clips`): runs of whole GOPs decodable on their own. A GOP with *leading* frames
    (displayed before its keyframe, "open GOP") may reference the previous GOP, so its clips start at the previous GOP.

    The video's index is stored with the attributes of the component's ``video`` group (part of the consolidated
    metadata of stores): opening a video camera needs no reads beyond the metadata, decoding images reads their GOPs.
    """

    COMPONENT_NAME: str = "video_cameras"

    class Writer(BaseSensorComponentWriter):
        """Video camera sensor data component writer: :meth:`set_stream`, then :meth:`store_packet` for the packets of
        the video in decode order (as demuxed from the recording, starting with a keyframe)"""

        class _Packet(NamedTuple):
            data: bytes
            display_rank: int
            #: The frame ID of the packet's frame (its end-of-frame timestamp), None for decode-only packets
            frame_id: Optional[int]

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current video camera sensor component"""
            return VideoCameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def get_component_version() -> str:
            """Returns the version of the current video camera sensor component"""
            return "v1"

        def __init__(self, component_group: nodes.Group, sequence_timestamp_interval_us: HalfClosedInterval) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)

            self._encoding: Optional[VideoEncoding] = None
            self._video_group = self._group.create_group("video")
            self._gops_group = self._video_group.create_group("gops")

            # Packets received so far (their display ranks, unique within the stream), and the display rank of the
            # stream's first keyframe (leading frames of the first GOP, displayed before it, can't be decoded)
            self._display_ranks: Set[int] = set()
            self._first_keyframe_display_rank = 0

            # GOPs are stored once it is known whether they are required: GOPs without frames are dropped, unless the
            # following GOP is an open GOP with frames (decoded starting at the previous GOP). The GOP receiving
            # packets and the previous, complete GOP are pending
            self._current_gop: List[VideoCameraSensorComponent.Writer._Packet] = []
            self._previous_gop: Optional[List[VideoCameraSensorComponent.Writer._Packet]] = None
            # (decided once the previous GOP is stored: whether its clips start at the GOP before it)
            self._previous_gop_is_open = False
            self._last_gop_was_stored = False

            # The stored GOPs: the packet index (decode order) and the first GOP of the clips decoding each GOP
            self._stored_packets: List[Tuple[int, int, int, VideoCameraSensorComponent.Writer._Packet]] = []
            self._gop_decode_start: List[int] = []

        @property
        def sequence_timestamp_interval_us(self) -> HalfClosedInterval:
            """The sequence time range (packets of frames outside of it are stored as decode-only packets)"""
            return self._sequence_timestamp_interval_us

        def set_stream(self, encoding: VideoEncoding) -> "Self":
            """Sets the encoding of the camera's video (once, before storing its packets)"""
            if self._encoding is not None:
                raise ValueError("The video stream can only be set once")
            encoding.check_supported()
            self._encoding = encoding
            return self

        def store_packet(
            self,
            data: bytes,
            *,
            # True for packets starting a GOP (random-access points: H.264 / HEVC IDR / CRA, AV1 key frames)
            is_keyframe: bool,
            # Rank of the packet's frame in display order within the stream (unique, including decode-only packets)
            display_rank: int,
            # Start-of-frame / end-of-frame timestamps of the packet's frame (None, or outside of the sequence time
            # range: a decode-only packet)
            frame_timestamps_us: Optional[npt.NDArray[np.uint64]],
            # Generic per-frame data and meta-data (of frames only)
            generic_data: Optional[Dict[str, npt.NDArray[Any]]] = None,
            generic_meta_data: Optional[JsonDocumentLike] = None,
        ) -> "Self":
            """Stores the next packet of the camera's video (in decode order, in the container-free bitstream form of
            the codec)"""
            if self._encoding is None:
                raise ValueError("The video stream needs to be set (set_stream) before storing packets")
            if not data:
                raise ValueError("Video packets must not be empty")
            first_packet = not self._display_ranks
            if first_packet and not is_keyframe:
                raise ValueError("The first packet of a video stream needs to be a keyframe")
            if display_rank in self._display_ranks:
                raise ValueError(f"Duplicate display rank {display_rank} of video packets")

            # Packets of frames within the sequence time range are frames of the camera; leading frames of the
            # stream's first GOP (displayed before its keyframe, "open GOP") reference frames preceding the stream:
            # they can't be decoded, and are decode-only
            first_keyframe_display_rank = display_rank if first_packet else self._first_keyframe_display_rank
            decodable = (
                self._previous_gop is not None
                or (is_keyframe and not first_packet)
                or display_rank >= first_keyframe_display_rank
            )
            is_frame = False
            if frame_timestamps_us is not None:
                # (validated before any state changes: packets failing validation can be stored again)
                if np.shape(frame_timestamps_us) != (2,) or np.asarray(frame_timestamps_us).dtype != np.dtype("uint64"):
                    raise ValueError(
                        "frame_timestamps_us must be a uint64 array of shape (2,), got "
                        f"{type(frame_timestamps_us).__name__} of shape {np.shape(frame_timestamps_us)}"
                    )
                is_frame = decodable and all(
                    t.item() in self._sequence_timestamp_interval_us for t in frame_timestamps_us
                )
                if is_frame and frame_timestamps_us[1].item() in self._frames_timestamps_us:
                    raise ValueError("Frame with the same end-of-frame timestamp already exists")
                if is_frame and frame_timestamps_us[1] < frame_timestamps_us[0]:
                    raise ValueError(
                        f"Frame end timestamp must not precede the frame start timestamp, got {frame_timestamps_us}"
                    )

            self._display_ranks.add(display_rank)
            if first_packet:
                self._first_keyframe_display_rank = display_rank
            elif is_keyframe:
                self._complete_gop()

            frame_id: Optional[int] = None
            if is_frame:
                assert frame_timestamps_us is not None
                self._store_base_frame(frame_timestamps_us, generic_data or {}, generic_meta_data or {})
                frame_id = self._frame_id(frame_timestamps_us)

            self._current_gop.append(self._Packet(data, display_rank, frame_id))
            return self

        @staticmethod
        def _has_frames(gop: List[VideoCameraSensorComponent.Writer._Packet]) -> bool:
            return any(packet.frame_id is not None for packet in gop)

        @staticmethod
        def _is_open(gop: List[VideoCameraSensorComponent.Writer._Packet]) -> bool:
            """Signals if a GOP has leading frames (displayed before its keyframe), which may reference the previous
            GOP"""
            return any(packet.display_rank < gop[0].display_rank for packet in gop[1:])

        def _complete_gop(self) -> None:
            """Completes the current GOP, deciding the previous GOP: it is stored if it has frames, or if the current
            GOP has frames and is open (decoded starting at the previous GOP)"""
            current = self._current_gop
            if self._previous_gop is not None:
                required = self._has_frames(self._previous_gop) or (
                    self._is_open(current) and self._has_frames(current)
                )
                if required:
                    self._store_gop(self._previous_gop, self._previous_gop_is_open)
                self._last_gop_was_stored = required
            self._previous_gop_is_open = self._previous_gop is not None and self._is_open(current)
            self._previous_gop, self._current_gop = current, []

        def _store_gop(self, gop: List[VideoCameraSensorComponent.Writer._Packet], is_open: bool) -> None:
            """Stores a GOP: its packets concatenated as a blob, and their index"""
            index = len(self._gop_decode_start)
            offset = 0
            for packet in gop:
                self._stored_packets.append((index, offset, len(packet.data), packet))
                offset += len(packet.data)
            # (clips of open GOPs start at the previous GOP, if that was stored: else their leading frames are
            # decode-only, see store_packet)
            self._gop_decode_start.append(index - 1 if is_open and self._last_gop_was_stored else index)
            self._gops_group.create_bytes_array(str(index), b"".join(packet.data for packet in gop))

        def finalize(self) -> None:
            if (encoding := self._encoding) is None:
                raise ValueError("The video stream needs to be set (set_stream) before finalizing")

            super().finalize()

            # Decide the pending GOPs (the last GOP is only required for its frames)
            if self._current_gop:
                self._complete_gop()
            if self._previous_gop is not None and self._has_frames(self._previous_gop):
                self._store_gop(self._previous_gop, self._previous_gop_is_open)
            self._previous_gop = None

            # Frame indices of the packets (frames are ordered by their end-of-frame timestamps, -1: decode-only)
            frame_indices = {
                frame_id: index
                for index, frame_id in enumerate(
                    sorted(packet.frame_id for *_, packet in self._stored_packets if packet.frame_id is not None)
                )
            }
            packets = np.array(
                [
                    (
                        gop,
                        offset,
                        size,
                        -1 if packet.frame_id is None else frame_indices[packet.frame_id],
                        packet.display_rank,
                    )
                    for gop, offset, size, packet in self._stored_packets
                ],
                dtype=np.int64,
            ).reshape(-1, 5)

            # Frames in display order need to be in timestamp order
            frame_packets = packets[:, 3] >= 0
            display_ranks = packets[:, 4]
            if np.any(np.diff(packets[frame_packets, 3][np.argsort(display_ranks[frame_packets])]) <= 0):
                raise ValueError("The display order of video frames doesn't match the order of their timestamps")

            # The video's index, stored with the video group's attributes: part of the consolidated metadata of
            # stores, so that opening the camera needs no further reads (decoding a GOP reads its blob)
            self._video_group.update_attrs(
                {
                    "encoding": encoding.to_attrs(),
                    "codec_config": base64.b64encode(encoding.codec_config).decode("ascii"),
                    "gop_count": len(self._gop_decode_start),
                    "gop_decode_start": self._gop_decode_start,
                    "packets": packets.tolist(),
                }
            )

    class Reader(BaseSensorComponentReader):
        """Video camera sensor data component reader.

        Decoded images are read by end-of-frame timestamp, as frames of image cameras (:meth:`get_decoded_image` /
        :meth:`get_decoded_images`). The video's structure (GOPs, clips) addresses frames by their frame index, the
        index into :attr:`frames_timestamps_us` (see :meth:`get_frame_index`).
        """

        @staticmethod
        def get_component_name() -> str:
            """Returns the base name of the current component"""
            return VideoCameraSensorComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            """Returns true if the component version is supported by the reader"""
            return version == "v1"

        def __init__(self, component_instance_name: str, component_group: nodes.Group) -> None:
            super().__init__(component_instance_name, component_group)

            video_group = self._group.group("video")
            self._gops_group = video_group.group("gops")
            # (the video's index is part of the attributes of the video group, see Writer.finalize)
            self._encoding = VideoEncoding.from_attrs(
                video_group.attr_dict("encoding"), base64.b64decode(video_group.attr_str("codec_config"))
            )
            self._gop_count = video_group.attr_int("gop_count")
            self._gop_decode_start = np.array(video_group.attr_list("gop_decode_start"), dtype=np.int64).reshape(-1)
            packets = np.array(video_group.attr_list("packets"), dtype=np.int64)
            if packets.size == 0:
                # (cameras without packets, e.g., of recordings outside of the sequence time range: an empty list has
                # no columns; indices of other shapes aren't reshaped, so a 4-column index isn't misread as 5 columns)
                packets = packets.reshape(0, 5)
            if packets.ndim != 2 or packets.shape[1] != 5:
                raise ValueError(
                    f"The video index of camera {component_instance_name!r} has packets of shape {packets.shape}, "
                    "expected [P, 5] (GOP, offset, size, frame index, display rank; video cameras written by earlier "
                    "development versions without display ranks need to be converted again)"
                )
            (
                self._packet_gops,
                self._packet_offsets,
                self._packet_sizes,
                self._packet_frame_indices,
                self._packet_display_ranks,
            ) = (np.ascontiguousarray(packets[:, column]) for column in range(5))
            for array in (
                self._packet_gops,
                self._packet_offsets,
                self._packet_sizes,
                self._packet_frame_indices,
                self._packet_display_ranks,
                self._gop_decode_start,
            ):
                array.setflags(write=False)

            # Packet of each frame, and the packet range of each GOP (packets are in decode order, grouped by GOP)
            frames = np.nonzero(self._packet_frame_indices >= 0)[0]
            if not np.array_equal(np.sort(self._packet_frame_indices[frames]), np.arange(self.frames_count)):
                raise ValueError(
                    f"The video index of camera {component_instance_name!r} doesn't map its packets one-to-one to its "
                    f"{self.frames_count} frames"
                )
            if len(self._packet_gops) and (
                np.any(np.diff(self._packet_gops) < 0)
                or self._packet_gops[0] < 0
                or self._packet_gops[-1] >= self._gop_count
            ):
                raise ValueError(f"The video index of camera {component_instance_name!r} has invalid GOPs of packets")
            if len(np.unique(self._packet_display_ranks)) != len(self._packet_display_ranks):
                raise ValueError(f"The video index of camera {component_instance_name!r} has duplicate display ranks")
            self._frame_packets = np.empty(len(frames), dtype=np.int64)
            self._frame_packets[self._packet_frame_indices[frames]] = frames
            self._gop_packet_starts = np.searchsorted(self._packet_gops, np.arange(self._gop_count + 1))

            #: Cache of the GOP-wise decoded images of the camera (shared by all reads of the reader; e.g.,
            #: :class:`~ncore.data.v4.SequenceLoaderV4` replaces it by a cache of its configured size)
            self.frame_cache = VideoFrameCache(self)

        @property
        def video_encoding(self) -> VideoEncoding:
            """The encoding of the camera's video"""
            return self._encoding

        @property
        def gop_count(self) -> int:
            """The number of GOPs of the video"""
            return self._gop_count

        @property
        def gop_decode_start(self) -> npt.NDArray[np.int64]:
            """The first GOP of the clips decoding each GOP (the previous GOP for GOPs with leading frames)"""
            return self._gop_decode_start

        def get_gop_data(self, gop: int) -> bytes:
            """Returns the packets of a GOP, concatenated in decode order"""
            return self._gops_group.array(str(gop)).read_bytes()

        def gop_of_frame(self, frame_index: int) -> int:
            """The GOP of a frame"""
            return int(self._packet_gops[self._frame_packets[frame_index]])

        def frames_of_gop(self, gop: int) -> List[int]:
            """The frames of a GOP (frame indices, in display order)"""
            frame_indices = self._packet_frame_indices[self._gop_packet_starts[gop] : self._gop_packet_starts[gop + 1]]
            return sorted(int(f) for f in frame_indices if f >= 0)

        async def get_gop_data_async(self, gop: int) -> bytes:
            """Asynchronous :meth:`get_gop_data`"""
            return await self._gops_group.array(str(gop)).read_bytes_async()

        def _plan_clips(self, frame_indices: Sequence[int]) -> List[Tuple[Tuple[int, int], List[int]]]:
            """Groups frames into clips: (first GOP, last GOP), frame indices; GOP ranges of overlapping clips are
            coalesced"""
            ranges: Dict[Tuple[int, int], List[int]] = {}
            for frame_index in frame_indices:
                if not 0 <= frame_index < self.frames_count:
                    raise IndexError(f"Frame index {frame_index} out of range [0, {self.frames_count})")
                gop = self.gop_of_frame(frame_index)
                ranges.setdefault((int(self._gop_decode_start[gop]), gop), []).append(int(frame_index))
            clips: List[Tuple[Tuple[int, int], List[int]]] = []
            for (first, last), frames in sorted(ranges.items()):
                if clips and first <= clips[-1][0][1]:
                    (previous_first, previous_last), previous_frames = clips[-1]
                    clips[-1] = ((previous_first, max(previous_last, last)), previous_frames + frames)
                else:
                    clips.append(((first, last), frames))
            return clips

        def _clip(self, gops: Tuple[int, int], frames: List[int], gop_data: Dict[int, bytes]) -> EncodedVideoClip:
            packets: List[Tuple[int, int, bytes]] = []
            for gop in range(gops[0], gops[1] + 1):
                data = gop_data[gop]
                for packet in range(self._gop_packet_starts[gop], self._gop_packet_starts[gop + 1]):
                    offset = int(self._packet_offsets[packet])
                    packets.append(
                        (
                            int(self._packet_frame_indices[packet]),
                            int(self._packet_display_ranks[packet]),
                            data[offset : offset + int(self._packet_sizes[packet])],
                        )
                    )
            frame_index, display_rank, data = packets[0]
            packets[0] = (frame_index, display_rank, self._encoding.codec_config + data)
            # (frames requested repeatedly are decoded once: the wanted frame indices are unique)
            return EncodedVideoClip(self._encoding, tuple(packets), tuple(sorted(set(frames))))

        def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
            """Returns the encoded video clips decoding the images of the given frames (by frame index; frames sharing
            GOPs share their clip; each clip wants its given frames once each, in ascending order)"""
            planned = self._plan_clips(frame_indices)
            gop_data = {g: self.get_gop_data(g) for (first, last), _ in planned for g in range(first, last + 1)}
            return [self._clip(gops, frames, gop_data) for gops, frames in planned]

        async def get_encoded_video_clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
            """Asynchronous :meth:`get_encoded_video_clips` (reads the GOPs concurrently)"""
            planned = self._plan_clips(frame_indices)
            gops = sorted({g for (first, last), _ in planned for g in range(first, last + 1)})
            gop_data = dict(zip(gops, await asyncio.gather(*(self.get_gop_data_async(g) for g in gops))))
            return [self._clip(gops_range, frames, gop_data) for gops_range, frames in planned]

        # Decoded images: decoded GOP-wise with the first video decoder of the read's decoders (else of the default
        # decoders) supporting the video's encoding, and cached (see :attr:`frame_cache`). Reads of the images of
        # multiple frames decode each of their GOPs once.

        def _video_decoder(self, decoders: Optional[CameraDecoders]) -> VideoDecoder:
            """The decoder to decode the video with: the first of the video decoders of the read (else of the default
            decoders) supporting the video's encoding (see :meth:`DecoderRegistry.resolve`, raising LookupError if none
            does); decoders of other camera kinds are ignored"""
            return video_decoders.resolve(self._encoding, _decoders_for(decoders, "video"))

        def _decode_images(
            self, frame_indices: Sequence[int], decoders: Optional[CameraDecoders]
        ) -> List[DecodedImage]:
            """Returns the images of frames by frame index, decoded to RGB images in the memory of the decoder's device,
            in the order of the frame indices.

            The images are owned by the caller: copies of the cached images, which callers may modify in place (numpy
            arrays for images in CPU memory, torch tensors on their device for images in the memory of other devices).
            """
            images = self.frame_cache.decode_images(frame_indices, self._video_decoder(decoders))
            return [DecodedImage(_copy_image(images[i])) for i in frame_indices]

        def get_decoded_images(
            self, timestamps_us: Sequence[int], *, decoders: Optional[CameraDecoders] = None
        ) -> List[DecodedImage]:
            """Returns the images of frames by end-of-frame timestamp, decoded as :meth:`get_decoded_image`, in the
            order of the timestamps (decoding each GOP of the frames once)"""
            return self._decode_images([self.get_frame_index(t) for t in timestamps_us], decoders)

        def get_decoded_image(self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None) -> DecodedImage:
            """Returns the image of a frame by end-of-frame timestamp, decoded to a uint8 RGB array of shape
            ``[H, W, 3]`` in the memory of the decoder's device, owned by the caller (callers may modify it in place).

            Args:
                timestamp_us: End-of-frame timestamp of the frame
                decoders: The decoders to decode the image with, by camera kind: the first video decoder supporting the
                    encoding of the camera's video decodes it (None, or no video decoders: the default decoders, see
                    :func:`ncore.data.camera_codecs.set_default_decoders`; decoders of other kinds are ignored).
                    Raises LookupError if none of them supports the encoding.
            """
            return self.get_decoded_images([timestamp_us], decoders=decoders)[0]

        async def get_decoded_images_async(
            self, timestamps_us: Sequence[int], *, decoders: Optional[CameraDecoders] = None
        ) -> List[DecodedImage]:
            """Asynchronous :meth:`get_decoded_images` (read and decoded on a worker thread: decoding blocks, and the
            reads of clips are part of decoding GOPs)"""
            return await run_in_thread(self.get_decoded_images, list(timestamps_us), decoders=decoders)

        async def get_decoded_image_async(
            self, timestamp_us: int, *, decoders: Optional[CameraDecoders] = None
        ) -> DecodedImage:
            """Asynchronous :meth:`get_decoded_image` (read and decoded on a worker thread)"""
            return (await self.get_decoded_images_async([timestamp_us], decoders=decoders))[0]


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
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data
            generic_data: Dict[str, npt.NDArray[Any]],
            generic_meta_data: JsonDocumentLike,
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
            # generic per-frame data (key-value pairs, *not* dimension / dtype validated) and meta-data
            generic_data: Dict[str, npt.NDArray[Any]],
            generic_meta_data: JsonDocumentLike,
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


class CameraLabelsComponent:
    """Data component for storing per-camera image-aligned labels (depth, segmentation, flow, etc.)."""

    COMPONENT_NAME: str = "camera_labels"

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
            return "v1"

        def __init__(
            self,
            component_group: nodes.Group,
            sequence_timestamp_interval_us: HalfClosedInterval,
            descriptor: types.CameraLabelDescriptor,
        ) -> None:
            super().__init__(component_group, sequence_timestamp_interval_us)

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
            data: "Union[npt.NDArray[Any], bytes]",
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
                 For IMAGE_ENCODED encoding: raw image bytes in the schema.encoded_format.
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
                if not isinstance(data, bytes):
                    raise ValueError("IMAGE_ENCODED encoding requires bytes")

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

    # --------------------------------------------------------------------------
    # Reader
    # --------------------------------------------------------------------------

    class Reader(ComponentReader):
        """Camera-labels component reader."""

        @staticmethod
        def get_component_name() -> str:
            return CameraLabelsComponent.COMPONENT_NAME

        @staticmethod
        def supports_component_version(version: str) -> bool:
            return version == "v1"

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

        def _label_group(self, timestamp_us: int) -> nodes.Group:
            if timestamp_us not in self._timestamp_to_index:
                raise KeyError(
                    f"Unknown timestamp: {timestamp_us}. Available: {list(self._timestamp_to_index.keys())[:5]}..."
                )
            return self._group.group(f"labels/{timestamp_us}")

        class CameraLabelHandle:
            """References label data without eagerly loading it.

            Implements the :class:`CameraLabelHandleProtocol` protocol, providing access to the label
            data, schema, timestamp, and per-label metadata.
            """

            def __init__(
                self,
                label_group: nodes.Group,
                descriptor: types.CameraLabelDescriptor,
                timestamp_us: int,
                generic_meta_data: JsonDocument,
            ) -> None:
                self._label_group = label_group
                self._descriptor = descriptor
                self._timestamp_us = timestamp_us
                self._generic_meta_data = generic_meta_data

            @property
            def descriptor(self) -> types.CameraLabelDescriptor:
                return self._descriptor

            @property
            def timestamp_us(self) -> int:
                return self._timestamp_us

            @property
            def generic_meta_data(self) -> JsonDocument:
                return self._generic_meta_data

            def get_data(self, *, decoders: Optional[CameraDecoders] = None) -> npt.NDArray[Any]:
                """Load and return the label data as a numpy array (of the dtype of the label schema).

                For RAW encoding, applies de-quantization if specified in the schema.
                For IMAGE_ENCODED encoding, decodes the stored values of the image (as ncore 20.1), with the first
                image decoder of ``decoders`` implementing :class:`~ncore.data.camera_codecs.ImageValuesDecoder` and
                supporting the label's encoding (None, or no image decoders: the default decoders, see
                :func:`ncore.data.camera_codecs.set_default_decoders`; LookupError if none of them does). Single-band
                images are returned as arrays of shape ``[H, W]``.
                """
                data = self._label_group.array("data")
                if self._descriptor.label_schema.encoding == types.LabelEncoding.RAW:
                    return self._decode_raw(data.read())
                elif self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return self._decode_image(data.read_bytes(), decoders)
                else:
                    raise ValueError(f"Unsupported label encoding: {self._descriptor.label_schema.encoding}")

            async def get_data_async(self, *, decoders: Optional[CameraDecoders] = None) -> npt.NDArray[Any]:
                """Asynchronous :meth:`get_data` (image-encoded labels decoded on a worker thread)"""
                data = self._label_group.array("data")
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

            def _decode_image(self, raw_bytes: bytes, decoders: Optional[CameraDecoders]) -> npt.NDArray[Any]:
                """Decodes an image-encoded label to an array of the schema's dtype (single-band images as [H, W],
                as ncore 20.1, which returned PIL's arrays)"""
                schema = self._descriptor.label_schema
                image = EncodedImage(raw_bytes, unpack_optional(schema.encoded_format))
                array = _decode_image_values(image, decoders).to_numpy()
                if array.ndim == 3 and array.shape[-1] == 1:
                    array = array[..., 0]
                return np.asarray(array, dtype=schema.dtype)

            def get_encoded_data(self) -> Optional[bytes]:
                """Return the raw encoded bytes for IMAGE_ENCODED labels, or None for RAW."""
                if self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return self._label_group.array("data").read_bytes()
                return None

            async def get_encoded_data_async(self) -> Optional[bytes]:
                """Asynchronous :meth:`get_encoded_data`"""
                if self._descriptor.label_schema.encoding == types.LabelEncoding.IMAGE_ENCODED:
                    return await self._label_group.array("data").read_bytes_async()
                return None

        def get_label(self, timestamp_us: int) -> CameraLabelHandle:
            """Return a lazy handle to the label data at the given timestamp."""
            label_group = self._label_group(timestamp_us)
            return self.CameraLabelHandle(
                label_group, self._descriptor, timestamp_us, label_group.attr_dict("generic_meta_data")
            )
