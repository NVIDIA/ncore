.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _data_formats:


Data Formats
============

The current NCore data format is **V4 (Component-based Format)** -- a modular
format that separates data into independent component stores. Each component
(poses, intrinsics, sensors, labels, etc.) is stored as a separate `zarr <https://zarr.readthedocs.io/en/stable/>`_
component that can be independently managed, versioned, and combined. This
format enables:

* Flexible data composition from multiple sources
* Independent component updates without reprocessing entire sequences
* Parallel access and distributed storage optimization
* Extensibility through custom component types
* Fine-grained access control and data sharing

The format uses coordinate system conventions and transformations described
in :ref:`data_conventions`.

For details on how component stores are serialized to disk (``.zarr.itar``
indexed tar archives vs. directory-based ``.zarr`` stores) and how to access
them from local or cloud storage, see :ref:`storage_and_access`.

.. _v4-data-format:

V4: Component Store Hierarchy (Component-Based Format)
------------------------------------------------------

The component-based V4 data format represents sequences as collections of
*component groups*. V4 distributes data across modular components that can
be independently managed, versioned, and combined to form virtual sequences.

Component Architecture
~~~~~~~~~~~~~~~~~~~~~~

Each component group is a zarr store containing a specific number of data
component instances. The NCore library provides the following default component
types:

* :class:`~ncore.data.v4.PosesComponent` - Static and dynamic pose
  transformations between named coordinate frames
* :class:`~ncore.data.v4.IntrinsicsComponent` - Camera and lidar intrinsic
  calibration parameters
* :class:`~ncore.data.v4.MasksComponent` - Static masks associated with sensors
* :class:`~ncore.data.v4.CameraSensorComponent` - Camera frame data: image cameras
  (an encoded image per frame, component version v1) and video cameras (the
  recorded H.264 / HEVC / AV1 bitstream, component version v2)
* :class:`~ncore.data.v4.LidarSensorComponent` - Lidar frame data including
  point clouds
* :class:`~ncore.data.v4.RadarSensorComponent` - Radar frame data including
  detections
* :class:`~ncore.data.v4.CuboidsComponent` - 3D cuboid track observations and
  annotations
* :class:`~ncore.data.v4.PointCloudsComponent` - Pre-computed point clouds with
  optional typed per-point attributes
* :class:`~ncore.data.v4.CameraLabelsComponent` - Per-camera image-aligned
  labels (depth, flow, segmentation, masks, normals, features)

The component architecture is extensible, allowing custom component types to be
defined for application-specific data.

Component Group Structure
~~~~~~~~~~~~~~~~~~~~~~~~~~

Each component group has the following root-level structure:

.. code-block:: text

   ncore4[-{component_group_name}].zarr[.itar]/
   │
   ├── {sequence_meta_data}
   │   ├── sequence_id: str
   │   ├── version: str (currently "v4")
   │   ├── sequence_timestamp_interval_us: {start, stop}
   │   ├── generic_meta_data: {...}
   │   └── component_group_name: str
   │
   └── {component_type}/
       └── {component_instance_name}/
            ├── {component_meta_data}
            │   ├── component_name: str
            │   ├── component_instance_name: str
            │   ├── component_version: str
            │   └── generic_meta_data: {...}
            │
            └── {component_specific_data}...

Component-Level Generic Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Components may optionally include a ``generic_data/`` subgroup containing
named numpy arrays. This allows converters to attach auxiliary data to any
component without defining a custom component type. For example, a converter
might attach raw GPS/IMU measurements to the poses component:

.. code-block:: text

   {component_type}/
   └── {component_instance_name}/
       ├── {component_meta_data}
       │   └── generic_meta_data: {...}  (includes keys added via set_generic_data)
       │
       ├── {component_specific_data}...
       │
       └── generic_data/           (optional, only if generic data was set)
           ├── {array_name}        [shape] dtype  (lz4-compressed array)
           └── ...

Writers use :meth:`~ncore.data.v4.ComponentWriter.set_generic_data`
to provide generic data arrays and optional additional metadata before finalization.
Metadata keys passed via ``set_generic_data(meta_data={...})`` **replace** keys with
the same name from the initial ``register_component_writer(generic_meta_data={...})``
call.

Readers access generic data via
:meth:`~ncore.data.v4.ComponentReader.has_generic_data`,
:meth:`~ncore.data.v4.ComponentReader.get_generic_data_names`, and
:meth:`~ncore.data.v4.ComponentReader.get_generic_data`.

Poses Component
~~~~~~~~~~~~~~~

The poses component stores both static (time-invariant) and dynamic
(time-dependent) rigid transformations between named coordinate frames:

.. code-block:: text

   poses/
   └── {component_instance_name}/
       ├── static_poses/
       │   └── {attrs}
       │       └── ("source_frame", "target_frame"):
       │           ├── pose: [[4,4]] float32/64
       │           └── dtype: str
       │
       └── dynamic_poses/
           └── {attrs}
               └── ("source_frame", "target_frame"):
                   ├── poses: [[N,4,4]] float32/64
                   ├── timestamps_us: [N] uint64
                   └── dtype: str

For ego-vehicle trajectories, the rig-to-world transformation is typically
stored as a dynamic pose under the key ``("rig", "world")``. Transformations
from local world to global world frames (like ECEF) are represented by a
``("world", "world_global")`` record, if applicable.

Static poses are used for sensor extrinsic calibrations. For example, a
camera-to-rig transformation would be stored under the key
``("camera_front_wide_120fov", "rig")``.

Intrinsics Component
~~~~~~~~~~~~~~~~~~~~

Camera and lidar intrinsic model parameters:

.. code-block:: text

   intrinsics/
   └── {component_instance_name}/
        ├── cameras/
        │   └── {camera_id}/
        │       └── {attrs}
        │           ├── camera_model_type: str
        │           ├── camera_model_parameters: {...}
        │           └── external_distortion_type: str  (optional)
       │
       └── lidars/
           └── {lidar_id}/
               └── {attrs}
                   ├── lidar_model_type: str
                   └── lidar_model_parameters: {...}

Model types include ``ftheta``, ``opencv-pinhole``, and ``opencv-fisheye`` for
camera sensors, and ``row-offset-spinning`` for lidar sensors. For detailed
model parameterizations and mathematical specifications, see
:ref:`sensor_models`.

Masks Component
~~~~~~~~~~~~~~~

Static masks for sensors are stored per sensor instance (currently only cameras
are supported):

.. code-block:: text

   masks/
   └── {component_instance_name}/
       └── cameras/
           └── {camera_id}/
               ├── {attrs}
               │   └── mask_names: [str, ...]
               └── {mask_name} () |Sx  (encoded image, attrs: format: str)

Sensor Components
~~~~~~~~~~~~~~~~~

Sensor components (cameras, lidars, radars) share a common frame-based structure:

.. code-block:: text

   {sensor_type}/
   └── {sensor_id}/
       ├── {component_meta_data}
       │
       └── frames/
           ├── {attrs}
           │   └── frames_timestamps_us: [N, 2] uint64  (start, end per frame)
           │
           └── {frame_name}/  (keyed by end-of-frame timestamp)
               ├── {sensor_specific_data}
               └── generic_data/
                   ├── {attrs: generic_meta_data}
                   └── {named datasets}...

*Camera Sensor Frames*: the ``cameras`` component stores cameras of both kinds, told apart by their component
version: *image cameras* (v1) store an encoded image per frame, *video cameras* (v2) the video of their frames. A
component attribute ``storage`` states the layout of v2 cameras (``"video"``): readers reject v2 cameras of other
layouts, and skip cameras of versions they don't know (logged), e.g. written by newer versions of NCore.

Image cameras (v1):

.. code-block:: text

   cameras/{camera_id}/frames/{frame_name}/
   ├── image () |Sx  (encoded image, attrs: format: str)
   └── generic_data/...

Video cameras (v2, see :ref:`video_cameras`): frames as above without images; the video is stored GOP-wise, its index
in the attributes of the ``video`` group (part of the consolidated metadata: opening a camera reads no arrays). Index
integers are int64, as frame index -1 marks decode-only packets. Video cameras require NCore 21 (NCore 20.1 skips
them).

.. code-block:: text

   cameras/{camera_id}/
   ├── {component_meta_data: component_version: "v2", storage: "video"}
   ├── frames/...  (timestamps / generic data, as for image cameras)
   └── video/
       ├── {attrs}
       │   ├── encoding: {codec: "H264" | "HEVC" | "AV1", width, height, chroma_format: "YUV420", bit_depth,
       │   │              color: {matrix: "BT709" | "BT601" | "IDENTITY" | "UNSPECIFIED",
       │   │                      range: "LIMITED" | "FULL" | "UNSPECIFIED"}}  (enum member names)
       │   ├── video_data_digest: str  (SHA-256 hex digest, 64 characters, of the video data, see below)
       │   ├── codec_config: str  (base64: parameter sets / sequence header)
       │   ├── gop_decode_start: [G] int64  (per GOP: the first GOP of the clips decoding it)
       │   └── packets: [P, 5] int64  (per packet in decode order: GOP, byte offset in the GOP, byte size,
       │                               frame index (-1: decode-only), display rank)
       └── gops/{gop} () |Sx  (the packets of the GOP, concatenated in decode order)

``video_data_digest`` is the SHA-256 digest of the video data, hashed while writing: it covers the encoding (canonical
JSON), the codec configuration and each stored packet in decode order with its GOP structure (data, display rank,
frame timestamps or decode-only), and leaves out the per-frame generic data and meta-data (they don't change the
decoded images). Stores of the same video data (e.g., written twice) have the same digest; any change of it gives a new
digest.

*Lidar Sensor Frames*:

Lidar and radar data structures separate ray geometry (``ray_bundle/``) from
multi-return properties (``ray_bundle_returns/``) for flexible data organization.
Non-existing values are indicated via NaNs and must be consistent across all
return datasets to define a coherent ``[R,N]`` valid-return mask. This mask is
stored in bit-packed form as ``ray_bundle_returns_valid_mask_packed``.

.. code-block:: text

   lidars/{lidar_id}/frames/{frame_name}/
   ├── ray_bundle/
   │   ├── {attrs: n_rays: int}
   │   ├── direction: [N,3] float32     (per-ray normalized ray directions in sensor coordinates)
   │   ├── timestamp_us: [N] uint64     (per-ray timestamps of ray measurement time in us)
   │   └── model_element: [N,2] uint16  (optional: model-element indices of each ray)
   │
   ├── ray_bundle_returns/
   │   ├── {attrs: n_returns: int}
   │   ├── distance_m: [R,N] float32    (per-return measured metric distances along rays)
   │   ├── intensity: [R,N] float32     (per-return measured return intensity values [0,1])
   │   └── ...                          (may include additional return datasets)
   │
   └── ray_bundle_returns_valid_mask_packed () uint8  (bit-packed [R,N] valid mask, attrs: n_returns, n_rays)

*Radar Sensor Frames*:

.. code-block:: text

   radars/{radar_id}/frames/{frame_name}/
   ├── ray_bundle/
   │   ├── {attrs: n_rays: int}
   │   ├── direction: [N,3] float32  (per-ray normalized ray directions in sensor coordinates)
   │   └── timestamp_us: [N] uint64  (per-ray timestamps of ray measurement time in us)
   │
   ├── ray_bundle_returns/
   │   ├── {attrs: n_returns: int}
   │   ├── distance_m: [R,N] float32  (per-return measured metric distances along rays)
   │   └── ...                        (may include radial velocities, RCS)
   │
   └── ray_bundle_returns_valid_mask_packed () uint8  (bit-packed [R,N] valid mask, attrs: n_returns, n_rays)

Cuboids Component
~~~~~~~~~~~~~~~~~

3D cuboid track observations are stored in a structured format:

.. code-block:: text

   cuboids/
   └── {component_instance_name}/
       └── cuboids/
           └── {attrs}
               └── cuboid_track_observations: [N] (JSON-serialized list)

Each observation is a JSON-serializable object containing:

* ``track_id`` - Unique track identifier (str)
* ``class_id`` - Object class label (str)
* ``timestamp_us`` - Observation timestamp in us (int)
* ``reference_frame_id`` - Reference frame identifier (str)
* ``reference_frame_timestamp_us`` - Reference frame timestamp in us (int)
* ``bbox3`` - 3D bounding box in reference frame coordinates
* ``source`` - Label source (e.g., :attr:`~ncore.data.LabelSource.AUTOLABEL`,
  :attr:`~ncore.data.LabelSource.GT_SYNTHETIC`)
* ``source_version`` - Optional source version identifier (str)

Observations can be transformed between reference frames using the pose
graph and support motion compensation across different sensor frames.

Point Clouds Component
~~~~~~~~~~~~~~~~~~~~~~

Pre-computed point clouds (e.g., SfM reconstructions, dense MVS outputs) are
stored with optional typed per-point attributes.  Unlike sensor components, point
clouds store XYZ coordinates directly -- no ray-bundle representation is used.

.. code-block:: text

   point_clouds/
   └── {component_instance_name}/
       ├── {attrs}
       │   ├── coordinate_unit: str            ("METERS" | "UNITLESS")
       │   └── attribute_schemas: {             per-attribute metadata (extensible)
       │         "{name}": {
       │           "transform_type": str,      ("INVARIANT" | "DIRECTION" | "POINT")
       │           "dtype": str,               (e.g. "float32", "uint8")
       │           "shape_suffix": [int, ...]  (per-point shape, e.g. [3] for (N,3))
       │         }, ...
       │       }
       │
       ├── pc_timestamps_us  [M] uint64        derived from per-pc reference frame timestamps
       │
       └── pcs/
           └── {pc_index}/
               ├── {attrs}
               │   ├── reference_frame_id: str
               │   └── generic_meta_data: {...}
               │
               ├── xyz            [N,3] float32
               ├── {attr_name}    [N,...] dtype   (per attribute_schemas)
               └── generic_data/
                   └── {name}     arbitrary per-pc arrays

Each point cloud snapshot ("pc") carries its own reference frame and timestamp.
The ``reference_frame_id`` is stored per-pc in ``.zattrs``, while the
``reference_frame_timestamp_us`` is materialized in the source-level
``pc_timestamps_us`` array for efficient temporal lookups.  Coordinate transforms
are supported via :meth:`~ncore.data.PointCloud.transform` (analogous to
:meth:`~ncore.data.CuboidTrackObservation.transform`).

The ``attribute_schemas`` declare typed per-point attributes with explicit
transformation semantics:

* ``INVARIANT`` -- unchanged by rigid transforms (e.g., RGB, intensity)
* ``DIRECTION`` -- rotation only (e.g., surface normals)
* ``POINT`` -- full rigid transform (e.g., secondary xyz positions)

The ``coordinate_unit`` field indicates whether coordinates are metric
(``"METERS"``) or at arbitrary scale (``"UNITLESS"``, e.g., SfM reconstructions).
All enum values are serialized as their uppercase name strings.

Lidar and radar point clouds can also be accessed through the unified
:class:`~ncore.data.PointCloudsSourceProtocol` via the
:class:`~ncore.data.RayBundleSensorPointCloudsSourceAdapter`.

Camera Labels Component
~~~~~~~~~~~~~~~~~~~~~~~

Per-camera image-aligned labels (depth maps, optical flow, segmentation, masks,
surface normals, material properties, feature embeddings) are stored as
independently-timestamped label instances.  Each instance stores labels of
**one type** for **one camera**, enabling sparse coverage and multiple label
sources per camera.

.. code-block:: text

   camera_labels/
   └── {instance_name}/                         (e.g., "depth.z@front_50fov")
       │
       ├── timestamps_us  [N] uint64            (sorted label timestamps)
       │
       └── labels/
            ├── {descriptor}                  
            │     ├── camera_id: str                   (associated camera identifier)
            │     ├── label_type: {                    (tagged-union type descriptor)
            │     │     "category": str,               ("DEPTH", "FLOW", ...)
            │     │     "qualifier": str,              ("z", "optical_forward", ...)
            │     │     "unit": str | null             ("METERS", "PIXELS", ...)
            │     │   }
            │     ├── label_source: str                ("GT_ANNOTATION", "EXTERNAL", ...)
            │     ├── label_schema: {                  (storage format descriptor)
            │     │     "dtype": str,                  (e.g., "float32", "uint8")
            │     │     "shape_suffix": [int, ...],    (trailing dims after [H, W])
            │     │     "encoding": str,               ("RAW" | "IMAGE_ENCODED" | "VIDEO_ENCODED")
            │     │     "encoded_format": str | null,  ("png", "jpeg", null)
            │     │     "quantization": {...} | null   (optional dequant params)
            │     │   }
            │     └── generic_meta_data: {...}         (metadata common for all labels)
            │
            └── {timestamp_us}/                  (keyed by camera end-of-frame timestamp)
                ├── data  [H, W, ...] or |Sx     (label array or encoded bytes)
                └── {attrs}
                    ├── generic_meta_data: {...} (per-label metadata)
                    └── format: str              (IMAGE_ENCODED only)

Label Type System
^^^^^^^^^^^^^^^^^

Labels use a *tagged-union* type consisting of a high-level
:class:`~ncore.data.LabelCategory` enum and a free-form qualifier string.
Well-known types are provided as constants (e.g., ``LabelType.DEPTH_Z_M``,
``LabelType.SEGMENTATION_SEMANTIC``), while project-specific labels use custom
qualifiers without any code changes.

Supported categories:

* ``DEPTH`` -- Per-pixel distance measures (``"z"``, ``"ray"``, ``"relative"``, ...)
* ``FLOW`` -- Motion displacement fields (``"optical_forward"``, ``"scene_backward"``, ...)
* ``SEGMENTATION`` -- Per-pixel classification (``"semantic"``, ``"instance"``, ``"logits"``)
* ``MASK`` -- Binary or multi-level masks (``"background"``, ``"dynamic"``, ``"ego"``, ...)
* ``GEOMETRY`` -- Per-pixel geometric vectors (``"normal_camera"``, ``"ray_direction"``, ...)
* ``MATERIAL`` -- Surface material properties (``"albedo"``, ``"roughness"``, ...)
* ``FEATURE`` -- Per-pixel feature embeddings (``"dinov2"``, ``"clip"``, ...)
* ``OTHER`` -- Catch-all for uncategorised labels

Encoding
^^^^^^^^

* ``RAW`` -- Numpy array stored as an array with regular compression. Shape
  is ``[H, W] + shape_suffix`` (e.g., ``[H, W, 2]`` for optical flow).
  Transparent quantization of raw labels is supported optionally
  (e.g., float32 depth quantized to uint16 with scale/offset).
* ``IMAGE_ENCODED`` -- Pre-encoded image bytes (PNG, JPEG) stored as a 1-D
  uint8 array with no compression. Consumers can call ``get_encoded_data()`` for the encoded
  image (an ``EncodedImage``, e.g. for GPU-based decoding) or ``get_data()`` for the decoded label (numpy arrays of CPU
  decoders).
* ``VIDEO_ENCODED``: the label values mapped to the samples of a video (component version v2, see below and
  :ref:`camera_labels_video`).

Labels stored as video (component version v2)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Labels of the ``VIDEO_ENCODED`` encoding are stored as a video stream (the layout of video cameras, see
:ref:`video_cameras`) with an exact validity mask per label. Their component has version ``v2`` and the attribute
``storage: "video"``; raw and image-encoded labels keep version ``v1`` (readers without support for v2, e.g.
NCore 21.0 and older, skip v2 instances with a warning). Per-label data are columns, not groups:

.. code-block:: text

   camera_labels/
   └── {instance_name}/
       ├── {attrs}
       │     ├── component_version: "v2"
       │     ├── storage: "video"
       │     ├── label_data_digest: str              (SHA-256 of the video's digest, the value mapping and the
       │     │                                        SHA-256 of each label's packed mask, see below)
       │     └── labels_generic_meta_data: [{...}]   (per-label metadata in label order; only if any label has some)
       ├── labels/
       │     └── {descriptor}                        (as v1; label_schema.video: the value mapping, see below)
       ├── video/                                    (the video stream, as video cameras: encoding, codec_config,
       │     └── gops/{i}                             packet index, video_data_digest; frame i is label i)
       ├── masks          [N, H, ceil(W / 8)] uint8  (valid pixels of label i: numpy.packbits(valid [H, W], axis=-1),
       │                                              bits packed along W, row-major; one chunk per label, zstd;
       │                                              fill value 0xFF = all valid: labels without invalid pixels
       │                                              store no chunk)
       └── timestamps_us  [N] uint64                 (sorted label timestamps)

Reads open the masks array once and read the chunk of each label they need. ``label_data_digest`` is the SHA-256 of
the video's ``video_data_digest`` and the JSON of the schema's ``video``, dtype and shape suffix (each prefixed by its
8-byte little-endian length), then per label in timestamp order a byte ``0`` (all valid) or ``1`` followed by the
SHA-256 of its packed mask (the bytes of its row of ``masks``).

The schema's ``video`` (a :class:`~ncore.data.VideoLabelEncoding`) states the mapping of values to the video's
samples:

.. code-block:: text

   "video": {
     "mapping": {"kind": "LOG", "bits": 12, "lo": 0.25, "hi": 256.0},   (LINEAR | LOG | INVERSE | IDENTITY)
     "chroma_format": "YUV420",                                         (MONO | YUV420 | YUV444, enum member names)
     "lossless": false,
     "has_mask": true,
     "fill_value": 0.0                                                  (null: NaN of float labels, 0 of integer)
   }

The code (sample) of a value is ``round(t * (2^bits - 1))``, ``t`` its position in ``[lo, hi]``: linear
``(v - lo) / (hi - lo)``, log ``ln(v / lo) / ln(hi / lo)``, inverse ``(1/lo - 1/v) / (1/lo - 1/hi)``; identity
mappings store integer values (ids) as they are. Single-channel labels are the luma of monochrome (``MONO``) or 4:2:0
video (``YUV420``, chroma constant ``2^(bits - 1)``); labels of 2 or 3 channels are the Y, U, V planes of 4:4:4 video
in channel order (an unused plane constant ``2^(bits - 1)``).

Instance naming convention
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instance names are opaque identifiers.  The recommended convention is
``category.qualifier@camera_id`` (e.g., ``depth.z@front_50fov``).  The
component does *not* parse or validate instance names.

Compat layer access
^^^^^^^^^^^^^^^^^^^^

Labels are accessed through :class:`~ncore.data.CameraLabelsProtocol` via
:meth:`~ncore.data.SequenceLoaderProtocol.get_camera_labels` (by ID) or
:meth:`~ncore.data.SequenceLoaderProtocol.query_camera_labels` (by camera
and optional type/category filter).

Component Groups
~~~~~~~~~~~~~~~~

Multiple component instances can coexist using different *component instance names*.
This enables scenarios such as:

* Multiple calibrations (e.g., "factory", "online_refined")
* Multiple label sources (e.g., "auto_labels", "human_verified")
* Different processing versions (e.g., "v1", "v2")

The default component group name is ``default``. Component stores with different
group names are stored in separate zarr archives following the naming pattern:
``ncore4-{component_group_name}.zarr[.itar]``.


Custom Components
~~~~~~~~~~~~~~~~~

The component architecture is extensible: define a
:class:`~ncore.data.v4.ComponentWriter` / :class:`~ncore.data.v4.ComponentReader`
pair with a unique ``COMPONENT_NAME`` and version string, then register
instances through :class:`~ncore.data.v4.SequenceComponentGroupsWriter`.

To avoid name clashes with built-in or third-party components, use a
reverse-domain naming convention for custom component names, e.g.
``com.myorg.velocity``.

A minimal custom component looks like:

.. code-block:: python

   from ncore.data.v4 import ComponentWriter, ComponentReader

   class VelocityComponent:
       COMPONENT_NAME = "com.myorg.velocity"

       class Writer(ComponentWriter):
           @staticmethod
           def get_component_name() -> str:
               return VelocityComponent.COMPONENT_NAME

           @staticmethod
           def get_component_version() -> str:
               return "v1"

           def store_velocity(self, velocity, timestamp_us):
               ...  # collect data

           def finalize(self):
               ...  # write arrays to self._group, e.g. self._group.create_array("velocities", ...)

       class Reader(ComponentReader):
           @staticmethod
           def get_component_name() -> str:
               return VelocityComponent.COMPONENT_NAME

           @staticmethod
           def supports_component_version(version: str) -> bool:
               return version == "v1"

           def get_velocities(self):
               return (
                   self._group.array("velocities").read(),
                   self._group.array("timestamps_us").read(),
               )

The groups of component writers / readers (``self._group``) are
:class:`ncore.data.stores.Group` instances with a typed API to create and read groups, arrays
(``create_array`` / ``array(path).read()``), binary blobs (``create_bytes_array`` /
``read_bytes``), and attributes (see :ref:`stores_api`). The wrapped zarr-python group is
accessible via ``self._group.zarr``. Arrays read by component readers are read-only (copy them
before modifying them in place).

Writers must ensure that all stored timestamps fall within the sequence's
``sequence_timestamp_interval_us`` time range. Existing datasets can be extended
with new components by creating a writer via
:meth:`SequenceComponentGroupsWriter.from_reader() <ncore.data.v4.SequenceComponentGroupsWriter.from_reader>`
and finalizing the additional stores. For a complete working example (including
component versioning and backward-compatible readers), see
`TestDataNewComponent <https://github.com/NVIDIA/ncore/blob/main/ncore/impl/data/v4/components_test.py>`_.
