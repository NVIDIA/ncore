.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _storage_and_access:


Storage and Access
==================

NCore V4 components (see :ref:`data_formats`) can be persisted in two storage
formats and accessed from local or remote storage backends. Each group of
component is represented as a `zarr <https://zarr.readthedocs.io/en/stable/>`_
group, which can be stored as a directory-based zarr stores or as single-file
indexed tar archives.

.. _itar_store_format:

Indexed Tar Archive Format (``.itar``)
--------------------------------------

NCore defines a custom ``.itar`` (indexed tar) container format specifically
tailored to dataset and use-case characteristics in robotics and autonomous
vehicle applications. The ``.itar`` format packages zarr chunks as sequential
tar members in a single file and appends a compressed index at the end of a
regular tar archive, combining the streaming efficiency of tar with random-access
capability.

.. figure:: itar.svg
   :width: 100%

   Comparison of regular tar files with it's 512 byte blocks (as used by, e.g.,
   `WebDataset <https://github.com/webdataset/webdataset>`_, supporting linear
   streaming but no random access) with NCore's indexed tar format, which
   appends a compressed index enabling O(1) key lookups and direct seeks to any
   chunk.

The ``.itar`` store can be used as a drop-in replacement for directory stores in
all NCore APIs. Via
`UPath <https://github.com/fsspec/universal_pathlib>`_, ``.itar`` containers can
also be accessed transparently from cloud storage backends (e.g., S3, GCS)
without requiring a local copy.

Tradeoffs
~~~~~~~~~

* ``.itar`` (container file) -- efficient for distribution, cloud storage,
  and atomic transfers; supports both sequential streaming and random access via
  the appended index
* **directory store** -- individual chunk files on disk; simpler for debugging
  and incremental updates

Both formats are accessed through the same
:class:`~ncore.data.v4.SequenceComponentGroupsReader` and
:class:`~ncore.data.v4.SequenceComponentGroupsWriter` APIs.

.. _itar_read_performance:

Read Performance (local)
~~~~~~~~~~~~~~~~~~~~~~~~

The chart below compares ``.itar`` read throughput against four alternative
storage formats on a synthetic dataset of the same 1k JPEG images (2k and 4k
resolutions, ~4.5 GB on local SSD) with associated per-image meta-data (poses,
timestamps, etc.). Throughput is measured with init cost excluded (formats
pre-opened); init cost is reported separately as time-to-first-read.

.. figure:: read_performance_local.png
   :width: 100%

   Read throughput across five storage formats.  Full bar |eq| sequential;
   inner bar |eq| random access.

.. list-table::
   :header-rows: 1
   :widths: 18 14 14 14 16 22

   * - Format
     - Seq (MB/s)
     - Rand (MB/s)
     - Seq latency
     - Rand latency
     - Time-to-first-read
   * - ``.itar``
     - **9847**
     - **9492**
     - **0.46 ms**
     - **0.48 ms**
     - **2.1 ms** (decompress index)
   * - ``tarfile`` (pre-parsed)
     - 8470
     - 7402
     - 0.54 ms
     - 0.62 ms
     - 82.6 ms (scan all file headers)
   * - ``tarfile`` (linear scan)
     - |mdash|
     - 119
     - |mdash|
     - 38.2 ms
     - per-access (no index)
   * - `WebDataset <https://github.com/webdataset/webdataset>`_
     - 1 557
     - |mdash|
     - 2.91 ms
     - |mdash|
     - 3.2 ms (pipeline build)
   * - `Parquet <https://github.com/apache/parquet-format>`_
     - 1552
     - 1542
     - 2.92 ms
     - 2.98 ms
     - 2 929 ms (materialise table)
   * - `HDF5 <https://www.hdfgroup.org/solutions/hdf5/>`_
     - 754
     - 1027
     - 6.01 ms
     - 4.48 ms
     - 1.0 ms (B-tree open)

Even with ``tarfile``'s headers pre-parsed, ``.itar`` is 16% faster sequential and
28% faster random.  The gap comes from ``tarfile``'s ``extractfile()`` wrapping
data in three Python layers (``ExFileObject`` |rarr| ``_FileInFile`` |rarr|
``BufferedReader``), while ``.itar`` does a single ``seek`` + ``read``.

``.itar``'s time-to-first-read is 2.1 ms (decompressing a ~14 KB CBOR/LZMA
trailer index) vs ``tarfile``'s 82.6 ms (sequential scan of all tar headers).
The ``tarfile`` linear-scan scenario (119 MB/s) shows the 80 |times| penalty of
random access without any index.

.. note::

   All reads are from OS page cache (local SSD).  On cold disk or network
   I/O the differences narrow.

.. |eq| unicode:: U+003D
.. |mdash| unicode:: U+2014
.. |times| unicode:: U+00D7
.. |rarr| unicode:: U+2192

.. _zarr_versions:

zarr Versions and Formats
-------------------------

NCore works with both major versions of the `zarr-python <https://zarr.readthedocs.io/>`_
library (``2.x``, or ``3.x`` |ge| 3.1.4 on Python |ge| 3.11, selected automatically), and
can write component stores in zarr format v2 or v3:

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * -
     - zarr-python 2
     - zarr-python 3
   * - read / write zarr format v2 (default)
     - |check|
     - |check|
   * - read / write zarr format v3
     - |mdash|
     - |check|

zarr format v2 is the default, since all NCore versions and zarr-python versions can
read it. Write zarr format v3 only if all consumers of the data use zarr-python 3:

.. code-block:: python

   writer = SequenceComponentGroupsWriter(..., zarr_format=3)

or ``--zarr-format 3`` in the data converter CLIs. Readers detect the format
automatically.

With zarr-python 3, arrays of ``.itar`` archives written by NCore are read with a faster
direct path (chunks are decompressed directly into the output array, concurrently for
large arrays). Set ``NCORE_ZARR3_DIRECT_READS=0`` to read all arrays via zarr-python
instead, e.g. to rule out the direct path when debugging.


.. note::

   Custom components should access their data via ``self._group``, a
   :class:`ncore.data.stores.Group` (e.g. ``create_array``, ``array(path).read()``,
   ``create_bytes_array`` / ``read_bytes``, ``attrs``, see :ref:`stores_api`), which works
   with both zarr-python versions and zarr formats. Records of ``.itar`` archives are
   write-once: write each array once, attributes can be updated until the store is closed.

.. |check| unicode:: U+2713
.. |ge| unicode:: U+2265

Loading V4 Data
---------------

V4 sequences are loaded by specifying one or more component store paths:

.. code-block:: python

   from pathlib import Path

   from ncore.data.v4 import CameraSensorComponent, PosesComponent, SequenceComponentGroupsReader

   # Load sequence from multiple component stores
   reader = SequenceComponentGroupsReader([
       Path("ncore4.zarr.itar"),           # default components
       Path("ncore4-calibv2.zarr.itar"),   # alternative calibration
   ])

   # Access specific components
   poses_readers = reader.open_component_readers(PosesComponent.Reader)
   camera_readers = reader.open_component_readers(CameraSensorComponent.Reader)

Arrays returned by component readers are read-only views of the stored data (e.g., frame
timestamps, ray bundles, poses): copy them (``np.array(data)``) before modifying them in place.
Poses are returned with their stored dtype (float32 or float64, e.g.
:meth:`PosesComponent.Reader.get_static_pose <ncore.data.v4.PosesComponent.Reader.get_static_pose>`);
convert them if a specific dtype is required.

The sequence-level compatibility API (:class:`~ncore.data.v4.SequenceLoaderV4`, implementing
:class:`~ncore.data.SequenceLoaderProtocol`) opens the component stores and the loader in one
step:

.. code-block:: python

   from ncore.data.v4 import SequenceLoaderV4

   loader = SequenceLoaderV4.open([Path("sequence.json")])  # or SequenceLoaderV4.open_async(...)

.. _reading_camera_images:

Reading Camera Images
~~~~~~~~~~~~~~~~~~~~~

Image cameras store the image of each frame encoded (:class:`~ncore.data.camera_codecs.EncodedImage`: its data and
:class:`~ncore.data.camera_codecs.ImageEncoding`), with one encoding per camera
(:attr:`~ncore.data.CameraSensorProtocol.image_encoding`). Camera images are read encoded or decoded (see
:mod:`ncore.data.camera_codecs` for encodings, decoded images and decoders):

* :meth:`~ncore.data.CameraSensorProtocol.get_encoded_image` returns the encoded image of a frame as stored
  (:class:`~ncore.data.camera_codecs.EncodedImage`), e.g., to copy it, or to decode it elsewhere (e.g., in another
  process);
* :meth:`~ncore.data.AnyCameraSensorProtocol.get_decoded_image` /
  :meth:`~ncore.data.AnyCameraSensorProtocol.get_decoded_images` return decoded images
  (:class:`~ncore.data.camera_codecs.DecodedImage`): arrays of shape ``[H, W, C]`` (uint8, C = 1, 3 or 4 for
  grayscale, RGB and RGBA images) in the memory of the decoder's device, decoded by the decoders of the read
  (``decoders=``, see :class:`~ncore.data.camera_codecs.CameraDecoders`).

The asynchronous protocols (e.g., :class:`~ncore.data.AsyncCameraSensorProtocol`) add ``*_async`` variants of these
reads, which decode on a worker thread. The component reader of image cameras
(:class:`~ncore.data.v4.CameraSensorComponent.Reader`) has the same reads, by end-of-frame timestamp instead of frame
index. Images of the built-in image decoder are read-only (PIL's buffers, without further copies): copy them to modify
them in place (e.g., ``image.to_numpy().copy()``):

.. code-block:: python

   import torch

   camera = loader.get_camera_sensor("camera_front_wide_120fov")
   encoded = camera.get_encoded_image(0)  # EncodedImage: encoded.data, encoded.encoding.codec
   image = camera.get_decoded_image(0)  # DecodedImage: image.shape == (H, W, C), image.device
   array = image.to_numpy()  # [H, W, C] uint8 numpy array (CPU decoders)
   tensor = torch.from_dlpack(image)  # without copies, on any device
   arrays = [image.to_numpy() for image in camera.get_decoded_images([0, 1, 2])]

   # the component reader of the camera: by end-of-frame timestamp
   camera_readers = reader.open_component_readers(CameraSensorComponent.Reader)
   camera_reader = camera_readers["camera_front_wide_120fov"]
   timestamp_us = int(camera_reader.frames_timestamps_us[0, 1])
   image = camera_reader.get_decoded_image(timestamp_us)

**Read the images of frames together.** Decoders may decode multiple images more efficiently than single images (e.g.,
batched decoding on accelerators): prefer :meth:`~ncore.data.AnyCameraSensorProtocol.get_decoded_images` to reading
images one by one where the images of several frames are needed together.

:class:`~ncore.data.AnyCameraSensorProtocol` (:meth:`~ncore.data.SequenceLoaderProtocol.get_any_camera_sensor`,
:attr:`~ncore.data.SequenceLoaderProtocol.any_camera_ids`) is the API common to cameras of all kinds: their model,
masks, and decoded images. Code consuming decoded images only can use it for all cameras.

Camera masks (:meth:`~ncore.data.AnyCameraSensorProtocol.get_masks`,
:meth:`MasksComponent.Reader.get_camera_mask <ncore.data.v4.MasksComponent.Reader.get_camera_mask>`) and
image-encoded camera labels (``get_data`` of label handles) take ``decoders=`` as well; decoders decode their stored
values (e.g., palette indices), see :class:`~ncore.data.camera_codecs.ImageValuesDecoder`:

.. code-block:: python

   masks = camera.get_masks()  # {name: DecodedImage}, e.g., [H, W, 1] uint8 palette indices
   ego = masks["ego"].to_numpy()

Video cameras (:attr:`~ncore.data.SequenceLoaderProtocol.video_camera_ids`,
:meth:`~ncore.data.SequenceLoaderProtocol.get_video_camera_sensor`) store the images of their frames as compressed
video: their decoded reads are the same (``get_decoded_image`` / ``get_decoded_images``, decoded by the ``"video"``
decoders, see :mod:`ncore.data.camera_codecs`), and their encoded reads return encoded video clips
(:meth:`~ncore.data.VideoCameraSensorProtocol.get_encoded_video_clips`, runs of whole GOPs decodable on their own)
instead of encoded images. The component readers of video cameras
(:class:`~ncore.data.v4.VideoCameraSensorComponent.Reader`) read decoded images by end-of-frame timestamp, as the
readers of image cameras (``get_frame_index`` maps timestamps to frame indices). Code consuming decoded images can read
the cameras of all kinds, with one dict of decoders for all kinds (each camera decodes with the decoders of its kind):

.. code-block:: python

   from ncore.data.camera_codecs import image_decoders, video_decoders

   decoders = {
       "image": [image_decoders.create("pil")],
       "video": [video_decoders.create("pynvvideocodec", device_output=True)],
   }
   for camera_id in loader.any_camera_ids:  # image cameras, then video cameras
       images = loader.get_any_camera_sensor(camera_id).get_decoded_images([0, 1, 2], decoders=decoders)

Encoded video clips are picklable, e.g., to read clips in data loader worker processes and decode them in a process
with a GPU, with a decoder returning images in GPU memory:

.. code-block:: python

   import torch

   from ncore.data.camera_codecs import video_decoders

   camera = loader.get_video_camera_sensor("camera_front_wide_120fov")
   decoder = video_decoders.create("pynvvideocodec", device_output=True)
   images = {}  # [H, W, 3] uint8 tensors on the GPU (converted on the GPU), by camera frame index
   for clip in camera.get_encoded_video_clips(frame_indices):
       for frame_index, image in zip(clip.wanted_frame_indices, decoder.decode_clip(clip)):
           images[frame_index] = torch.from_dlpack(image)

.. _async_reads:

Asynchronous Reads
~~~~~~~~~~~~~~~~~~

All component reader methods reading array data have asynchronous variants
(``*_async``, e.g. ``get_encoded_image_async``, ``get_frame_ray_bundle_data_async``,
``get_generic_data_async``), returning the same data. Awaiting multiple reads
concurrently overlaps their I/O and decompression (e.g., range requests to remote
storage), and the running event loop isn't blocked (blocking work, such as
decompression, runs on worker threads):

.. code-block:: python

   import asyncio

   lidar = reader.open_component_readers(LidarSensorComponent.Reader)["lidar"]

   async def load_frames(timestamps_us):
       return await asyncio.gather(
           *(lidar.get_frame_ray_bundle_data_async(ts, "direction") for ts in timestamps_us)
       )

   directions = asyncio.run(load_frames(lidar.frames_timestamps_us[:, 1].tolist()))

Metadata (attributes, names, timestamps) is held in memory and only provided
synchronously. Custom components can implement asynchronous accessors via
``self._group.array(path).read_async()``.

.. note::

   Each in-flight read holds its decompressed data in memory. When reading many large
   frames, bound the number of concurrent reads (e.g., to the number of CPU cores, or
   higher for high-latency remote storage) instead of gathering all of them at once:

   .. code-block:: python

      async def load_frames(timestamps_us, max_concurrent_reads=16):
          semaphore = asyncio.Semaphore(max_concurrent_reads)

          async def load(ts):
              async with semaphore:
                  return await lidar.get_frame_ray_bundle_data_async(ts, "direction")

          return await asyncio.gather(*(load(ts) for ts in timestamps_us))

.. note::

   Concurrent reads and decodes on many threads can raise the memory of each loading
   process, e.g. of PyTorch ``DataLoader`` workers, without holding more data: glibc's
   ``malloc`` gives threads their own memory arenas (by default up to 8 per CPU core),
   each of which keeps memory freed by its threads (e.g., of decompressed or decoded
   frames) for reuse instead of returning it to the system. Limiting the number of arenas,
   e.g. with ``MALLOC_ARENA_MAX=2``, typically removes this overhead without slowing reads
   down.

   glibc reads ``MALLOC_ARENA_MAX`` when a process starts, so set it in the environment of
   the job, before Python starts (e.g., ``export MALLOC_ARENA_MAX=2`` in a job script). It
   then also applies to the processes it starts, including forked ``DataLoader`` workers.
   Setting ``os.environ`` in a running interpreter only applies to processes started
   afterwards without forking (e.g., the ``spawn`` start method). Alternatively, limit the
   arenas in each worker process (e.g., in a ``DataLoader``'s ``worker_init_fn``) with
   glibc's ``mallopt`` (``M_ARENA_MAX`` is ``-8``), which limits the arenas created
   afterwards:

   .. code-block:: python

      import ctypes

      ctypes.CDLL("libc.so.6").mallopt(-8, 2)  # M_ARENA_MAX

.. note::

   On remote storage (e.g., ``s3://`` archives), the synchronous and the asynchronous
   (``*_async``) reader APIs fetch data differently:

   * **Synchronous APIs** (e.g. ``get_encoded_image``, ``get_frame_ray_bundle_data``) read
     through a buffered file object, one request at a time: each request fetches a block
     of ``default_block_size`` bytes, cached per ``default_cache_type`` (see
     :ref:`cloud_storage_access`). Reads of nearby data are served from cached blocks.
   * **Asynchronous APIs** (``*_async``) fetch each chunk with its own byte-range request,
     independent of ``default_block_size`` / ``default_cache_type``, and the requests of
     concurrent reads are in flight at once (no per-request latency for each read).

   Remote storage is supported by both: the synchronous APIs suit sequential access (few,
   large requests), the asynchronous APIs random access and high-latency storage (exact,
   concurrent requests).

   Synchronous APIs can fetch like the asynchronous ones with
   ``SequenceComponentGroupsReader(..., itar_remote_range_reads=True)``: each read then
   fetches exact byte ranges, and reads of multiple threads (e.g., a thread pool reading
   frames) fetch concurrently, without asyncio.
   Only enable it for concurrent reads: a single thread reading records one by one pays
   the request latency for each record, and is likely slower than with the buffered file
   object (which serves nearby records from its cached blocks).
   ``itar_remote_range_reads`` only applies to the synchronous APIs: the asynchronous
   APIs always fetch exact byte ranges.

   With multi-storage-client (``msc://``), the buffered file object of the synchronous APIs
   doesn't fetch blocks: multi-storage-client's file objects download the whole object when
   opened by default (without a cache, for objects up to its ``memory_load_limit``). Read
   ``msc://`` archives via the asynchronous APIs or with ``itar_remote_range_reads=True``
   to fetch exact byte ranges only.

.. _async_compat:

Asynchronous Reads via the Compatibility Layer
""""""""""""""""""""""""""""""""""""""""""""""

The sequence-level compatibility protocols (``SequenceLoaderProtocol`` and its sensor,
point-clouds and camera-label protocols) have asynchronous counterparts in
``ncore.data``: ``AsyncSequenceLoaderProtocol``, ``AsyncCameraSensorProtocol``,
``AsyncLidarSensorProtocol``, ``AsyncRadarSensorProtocol``,
``AsyncPointCloudsSourceProtocol`` and ``AsyncCameraLabelsProtocol``. Each extends its
synchronous protocol: it provides the complete synchronous API (metadata, poses,
timestamps, synchronous reads) plus ``*_async`` variants of the methods reading data
from storage (e.g. ``get_encoded_image_async``, ``get_frame_point_cloud_async``,
``get_pc_async``). Accessors return the asynchronous protocols (e.g.
``AsyncSequenceLoaderProtocol.get_camera_sensor`` returns an
``AsyncCameraSensorProtocol``), so a single loader reference serves synchronous and
asynchronous code:

.. code-block:: python

   import asyncio

   from ncore.data import AsyncSequenceLoaderProtocol

   async def load_frames(loader: AsyncSequenceLoaderProtocol, camera_id: str, frame_indices):
       camera = loader.get_camera_sensor(camera_id)
       return await asyncio.gather(*(camera.get_encoded_image_async(i) for i in frame_indices))

``SequenceLoaderV4`` implements the asynchronous protocols: its asynchronous reads use the
component readers' asynchronous reads (see :ref:`async_reads`), e.g.
``get_frame_point_cloud_async`` reads the ray directions, distances and per-ray timestamps
concurrently, and lidar / radar point-clouds sources adapted via
``get_point_clouds_source`` read their point clouds asynchronously (``get_pc_async``).

Decoded reads (``get_decoded_image_async`` / ``get_decoded_images_async``) read the
encoded images asynchronously and decode them on a worker thread, so the event loop
isn't blocked by decoding (see :mod:`ncore.data.camera_codecs` for decoders and the
conversion of decoded images):

.. code-block:: python

   async def load_images(loader: AsyncSequenceLoaderProtocol, camera_id: str, frame_indices):
       camera = loader.get_camera_sensor(camera_id)
       images = await camera.get_decoded_images_async(frame_indices)
       return [image.to_numpy() for image in images]  # [H, W, C] uint8 (CPU decoders)

Loaders without asynchronous reads only implement the synchronous protocols; use
``isinstance(loader, AsyncSequenceLoaderProtocol)`` to check.

.. _async_opening:

Opening Sequences Asynchronously
""""""""""""""""""""""""""""""""

Opening a sequence reads the index of each ``.itar`` component store (and the store's
consolidated metadata). On remote storage, each store is opened with a single range request
of the archive's end (a second one if the index doesn't fit into
``itar_index_tail_read_size``). ``SequenceLoaderV4.open_async`` (and
``SequenceComponentGroupsReader.open_async``) open sequences without blocking the event
loop, issuing these requests asynchronously, so opening many sequences concurrently takes
roughly the time of opening one. ``max_concurrent_requests`` bounds the number of component
stores opened at once: a number per sequence, or an ``asyncio.Semaphore`` shared by
sequences opened together:

.. code-block:: python

   import asyncio

   from ncore.data.v4 import SequenceLoaderV4

   async def open_sequences(sequence_meta_paths):
       limit = asyncio.Semaphore(64)  # at most 64 component stores opened at once
       return await asyncio.gather(
           *(SequenceLoaderV4.open_async([path], max_concurrent_requests=limit) for path in sequence_meta_paths)
       )

Local stores are opened on worker threads.

``SequenceLoaderV4.open`` is the synchronous counterpart with the same parameters. It opens
the component stores on a thread pool, so its ``max_concurrent_requests`` is the number of
threads (a number, not a semaphore):

.. code-block:: python

   loader = SequenceLoaderV4.open([sequence_meta_path], max_concurrent_requests=8)

.. note::

   The filesystem may bound the requests in flight as well: ``s3fs`` uses at most
   ``max_pool_connections`` (default 10) concurrent connections. Raise it to open (or read)
   many stores concurrently, e.g.
   ``UPath("s3://bucket/sequence.json", config_kwargs={"max_pool_connections": 64})``.

.. _index_tail_retention:

Memory of Opened Sequences
""""""""""""""""""""""""""

Opening an ``.itar`` component store reads the end of the archive
(``itar_index_tail_read_size``, up to 1 MiB per store by default), which holds the index
and the records stored last: e.g., the store's consolidated metadata, node metadata
records, or all records of small archives. Once a hierarchy is opened from its
consolidated metadata, readers release its tail read by default, so opened sequences only
hold their decoded indices (records near the end of the archives are then read from
storage when accessed). ``itar_index_tail_retention`` of ``SequenceComponentGroupsReader``
and ``SequenceLoaderV4.open`` / ``open_async`` selects the policy:

- ``"release_if_consolidated"`` (default): release the tail reads of hierarchies opened
  from their consolidated metadata, keep them otherwise (``open_consolidated=False``:
  node metadata records read when accessing nodes may lie within them);
- ``"release_after_opening"``: release all tail reads after opening;
- ``"keep_complete_archives"``: keep the tail reads of archives which fit into them
  completely (small stores, e.g. poses or intrinsics, are then read without requests),
  release all others;
- ``"keep"``: keep all tail reads.

.. code-block:: python

   reader = SequenceComponentGroupsReader(paths, itar_index_tail_retention="keep")

.. _stores_api:

Storage API (``ncore.data.stores``)
-----------------------------------

Below the components, :mod:`ncore.data.stores` provides the stores, groups and arrays NCore
reads and writes, working the same with both zarr-python versions and zarr formats:

* :class:`~ncore.data.stores.IndexedTarArchive`: the records of an ``.itar`` archive (key ->
  bytes, independent of zarr-python), opened for reading or writing; ``records`` maps keys to
  their :class:`~ncore.data.stores.Record` (payload offset and size).
* Stores of zarr hierarchies (:class:`~ncore.data.stores.Store`):
  :class:`~ncore.data.stores.IndexedTarZarrStore` (a hierarchy in an ``.itar`` archive) and
  :class:`~ncore.data.stores.ZarrStoreAdapter` for other zarr-python stores (e.g.,
  ``ZarrStoreAdapter.directory(path)`` for directory stores). ``create_root_group`` /
  ``open_root_group`` create / open the root :class:`~ncore.data.stores.Group` of the
  hierarchy, ``consolidate`` stores its compressed consolidated metadata, and the wrapped
  zarr-python store is accessible via ``store.zarr``.
* :class:`~ncore.data.stores.Group` / :class:`~ncore.data.stores.Array`: typed nodes of
  hierarchies (``create_array``, ``create_bytes_array``, ``create_empty_array`` +
  ``Array.write``, ``array(path).read()`` / ``read_async()``, ``attrs`` / ``update_attrs``).
  Arrays are read as read-only arrays (or into a preallocated ``out=`` buffer). Writes through
  hierarchies opened for reading raise ``ValueError``.
* :class:`~ncore.data.stores.EncodedArray`: chunk records encoded without a store (e.g., on
  worker threads), stored by ``Group.create_encoded_array``.
* :class:`~ncore.data.stores.NodeCache`: a cache of opened nodes, used by component readers
  (``node_cache_size``).

.. code-block:: python

   import numpy as np

   from ncore.data.stores import IndexedTarZarrStore

   with IndexedTarZarrStore("data.zarr.itar", mode="w") as store:
       root = store.create_root_group({"version": 1})
       root.create_array("points", np.zeros((100, 3), dtype=np.float32))
       store.consolidate()

   with IndexedTarZarrStore("data.zarr.itar") as store:
       points = store.open_root_group().array("points").read()

.. _cloud_storage_access:

Cloud and Remote Storage Access
-------------------------------

NCore accesses all data paths through
`UPath <https://github.com/fsspec/universal_pathlib>`_ (``universal_pathlib``),
a drop-in ``pathlib.Path`` replacement built on top of
`fsspec <https://filesystem-spec.readthedocs.io/>`_. This means component
stores can be read transparently from cloud storage backends -- the same
:class:`~ncore.data.v4.SequenceComponentGroupsReader` API works for local
files and remote URLs alike.

Supported URL Schemes
~~~~~~~~~~~~~~~~~~~~~

Any protocol that fsspec supports can be used as a component store path.
Common examples:

.. list-table::
   :header-rows: 1
   :widths: 15 50

   * - Protocol
     - Example URL
   * - **S3**
     - ``s3://my-bucket/sequences/seq01/ncore4.zarr.itar``
   * - **GCS**
     - ``gs://my-bucket/sequences/seq01/ncore4.zarr.itar``
   * - **Azure Blob**
     - ``az://my-container/sequences/seq01/ncore4.zarr.itar``
   * - **HTTP(S)**
     - ``https://example.com/data/ncore4.zarr.itar``
   * - **Local**
     - ``/data/sequences/seq01/ncore4.zarr.itar``

Required Dependencies
~~~~~~~~~~~~~~~~~~~~~

``nvidia-ncore`` ships with ``universal_pathlib`` (and its transitive
dependency ``fsspec``), which is sufficient for local paths. To access
remote storage you need to install the corresponding fsspec filesystem
implementation:

.. list-table::
   :header-rows: 1
   :widths: 15 20 30

   * - Protocol
     - Extra package
     - Credentials / configuration
   * - S3
     - `s3fs <https://s3fs.readthedocs.io/>`_
     - AWS credentials (``~/.aws/credentials``, env vars, or IAM role)
   * - GCS
     - `gcsfs <https://gcsfs.readthedocs.io/>`_
     - ``GOOGLE_APPLICATION_CREDENTIALS`` or ``gcloud auth``
   * - Azure Blob
     - `adlfs <https://github.com/fsspec/adlfs>`_
     - ``AZURE_STORAGE_CONNECTION_STRING`` or ``az login``
   * - HTTP(S)
     - *(built-in)*
     - n/a

Install the extra package for the protocol you need, for example:

.. code-block:: bash

   pip install nvidia-ncore s3fs          # for S3
   pip install nvidia-ncore gcsfs         # for GCS
   pip install nvidia-ncore adlfs         # for Azure Blob

Loading Remote Component Stores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass remote URLs directly to
:class:`~ncore.data.v4.SequenceComponentGroupsReader`:

.. code-block:: python

   from ncore.data.v4 import SequenceComponentGroupsReader
   from upath import UPath

   reader = SequenceComponentGroupsReader([
       UPath("s3://my-bucket/sequences/seq01/ncore4.zarr.itar"),
       UPath("s3://my-bucket/sequences/seq01/ncore4-labels.zarr.itar"),
   ])

For **S3-compatible endpoints** or when a specific **AWS profile** is needed,
pass additional keyword arguments through ``UPath``:

.. code-block:: python

   # Use a named AWS profile
   store_path = UPath(
       "s3://my-bucket/sequences/seq01/ncore4.zarr.itar",
       profile="my-aws-profile",
   )

   # Tune download performance
   store_path = UPath(
       "s3://my-bucket/sequences/seq01/ncore4.zarr.itar",
       profile="my-aws-profile",
       default_block_size=5 * 1024 * 1024,   # 5 MB download chunks
       default_cache_type="blockcache",      # fsspec file-descriptor caching strategy
   )

   # Point to an S3-compatible endpoint (e.g. MinIO)
   store_path = UPath(
       "s3://my-bucket/sequences/seq01/ncore4.zarr.itar",
       client_kwargs={"endpoint_url": "https://minio.example.com"},
   )

   reader = SequenceComponentGroupsReader([store_path])

All keyword arguments accepted by the underlying
`S3FileSystem <https://s3fs.readthedocs.io/en/latest/api.html#s3fs.core.S3FileSystem>`_
(or the respective fsspec filesystem class for other protocols) can be
forwarded this way.

.. _s3_read_performance:

Read Performance (S3)
~~~~~~~~~~~~~~~~~~~~~

The chart below compares streaming read throughput from S3 on the same
synthetic dataset.  ``.itar`` reads individual samples via byte-range
requests using the trailer index; other formats use their native streaming
or ``fsspec``-based file-object capabilities.

.. figure:: read_performance_s3.png
   :width: 100%

   S3 streaming throughput.  Full bar |eq| sequential;
   inner bar |eq| random access.

.. list-table::
   :header-rows: 1
   :widths: 18 14 14 14 16 22

   * - Format
     - Seq (MB/s)
     - Rand (MB/s)
     - Seq latency
     - Rand latency
     - Time-to-first-read
   * - ``.itar``
     - **53**
     - **16**
     - **53 ms**
     - **281 ms**
     - **240 ms** (decompress index)
   * - ``WebDataset`` (fsspec) :sup:`1`
     - 28
     - |mdash|
     - 98 ms
     - |mdash|
     - 536 ms
   * - ``Parquet`` (row-group)
     - 17
     - 2
     - 167 ms
     - 2 614 ms
     - 8.7 s (read footer)
   * - ``HDF5`` (fsspec)
     - 2
     - 4
     - 1 303 ms
     - 1 031 ms
     - 304 ms
   * - ``tarfile`` (pre-parsed)
     - 1
     - 1
     - 2 564 ms
     - 4 906 ms
     - 119 s (scan all headers)

``.itar``'s time-to-first-read over S3 is 240 ms |mdash| fast enough for
interactive use.  In contrast, ``tarfile`` must scan all 2 000 tar headers
over the network before any random access is possible (119 s).  ``Parquet``
reads only the footer on open (8.7 s for this dataset) and then fetches
individual row groups via byte-range requests.

:sup:`1` ``WebDataset`` does not natively support ``s3://`` URLs.  Results
use a custom ``fsspec``-based handler registered in ``gopen_schemes``.

.. note::

   Measured from cluster nodes to S3-compatible storage (SwiftStack).
   ``s3fs`` with 5 MB ``blockcache``, single-threaded.

Performance Recommendations
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Use the** ``.itar`` **format** for cloud-stored data. The indexed tar archive
  enables random access with a single file, avoiding the large number of
  small HTTP requests that directory-based zarr stores would incur.

* **Enable consolidated metadata** (the default). The ``open_consolidated``
  parameter on :class:`~ncore.data.v4.SequenceComponentGroupsReader` is
  ``True`` by default, which pre-loads all zarr metadata in a single read.
  This is especially important for remote stores where each metadata
  lookup would otherwise be a separate round-trip. ``"auto"`` opens each
  store from its consolidated metadata if it has one (e.g., to read stores
  of which only some are consolidated).

* **Keep the node cache enabled** (the default). Component readers cache the
  groups / arrays they open (including their decoded metadata, but not their
  data), so repeated accesses (e.g., of frames) skip re-opening them. The
  ``node_cache_size`` parameter on
  :class:`~ncore.data.v4.SequenceComponentGroupsReader` bounds the number of
  cached nodes per component reader for very long sequences (``None`` caches
  all accessed nodes, ``0`` disables caching).

* **Tune the block size and cache type** for your workload.  The
  ``default_block_size`` and ``default_cache_type`` parameters on ``UPath``
  control how much data is fetched per HTTP request and how it is cached
  in memory.  For mixed sequential/random workloads, **5 MB** with
  ``blockcache`` provides the best balance (~50 MB/s sequential,
  ~16 MB/s random on ``.itar``).  Larger block sizes (16--64 MB) improve
  sequential throughput at the cost of random access performance.  This
  applies to the synchronous reader APIs only (unless
  ``itar_remote_range_reads=True``): the asynchronous ``*_async`` APIs fetch
  exact byte ranges concurrently (see :ref:`async_reads`).

* **Consider local caching** for repeated access to the same data. fsspec
  supports transparent caching via the ``simplecache`` or ``filecache``
  protocols:

  .. code-block:: python

     # Cache remote files locally on first access
     store_path = UPath(
         "simplecache::s3://my-bucket/sequences/seq01/ncore4.zarr.itar",
         s3={"profile": "my-aws-profile"},
         simplecache={"cache_storage": "/tmp/ncore_cache"},
     )
