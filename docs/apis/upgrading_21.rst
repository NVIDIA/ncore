.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _upgrading_21:

Upgrading from NCore 20.x
=========================

This page lists the changes of NCore 21 relative to NCore 20.1, the latest NCore 20.x release.

NCore 21 keeps the data format of NCore 20.1: data written by NCore 20.1 is read by NCore 21, and the data NCore 20.1
knows (image cameras and all other components) written by NCore 21 is read by NCore 20.1. NCore 21 adds video cameras
and camera labels stored as video (both skipped by NCore 20.1, silently), new camera image reads with pluggable
decoders, and optional dependencies; it changes the camera APIs of the loaders, sensors and components, and removes
the image reads of NCore 20.1.

Camera Images
-------------

Camera images are read via :mod:`ncore.data.camera_codecs` (see :ref:`camera_codecs` and
:ref:`reading_camera_images`): decoded reads return :class:`~ncore.data.camera_codecs.DecodedImage` s, decoded with
pluggable decoders (:class:`~ncore.data.camera_codecs.CameraDecoders`: per read, per sensor, else the built-in ones),
and encoded reads return :class:`~ncore.data.camera_codecs.EncodedImage` s. Decoded reads return a *form*
(:class:`~ncore.data.camera_codecs.ImageForm`, ``form=``): RGB ``[H, W, 3]`` uint8 (``RGB8``, the default of camera
reads) or the decoded values without colour conversion (``NATIVE``, e.g. grayscale as ``[H, W, 1]``; the form of masks
and labels). The image reads of NCore 20.1 are removed:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - NCore 20.1
     - NCore 21
   * - ``camera.get_frame_image(i)``
     - ``camera.get_image(i).to_pil_image()`` (an RGB image); the image as Pillow decoded it (e.g., grayscale):
       ``camera.get_image(i, form=ImageForm.NATIVE).to_pil_image()``
   * - ``camera.get_frame_image_array(i)``
     - ``camera.get_image(i).to_numpy()`` (RGB ``[H, W, 3]`` uint8); the values as 20.1 returned them (e.g.,
       grayscale as ``[H, W]``): ``camera.get_image(i, form=ImageForm.NATIVE).to_numpy()`` (``[H, W, 1]``)
   * - ``camera.get_frame_data(i)`` (``_async``)
     - ``camera.image_storage.get_encoded_image(i)`` (``_async``): an ``EncodedImage`` (``data``, ``encoding``)
   * - ``camera.get_frame_handle(i)``, ``EncodedImageHandle``
     - ``camera.image_storage.get_encoded_image(i)``
   * - ``EncodedImageData``
     - :class:`~ncore.data.camera_codecs.EncodedImage`
   * - ``camera.get_mask_images()`` (``_async``)
     - ``camera.get_masks()`` (``_async``), each ``.to_pil_image()``; as stored: ``camera.get_encoded_masks()``
   * - ``MasksComponent.Reader.get_camera_mask_image(...)`` (``_async``) / ``get_camera_mask_images(...)``
     - ``get_camera_mask(...)`` (``_async``) / ``get_camera_masks(...)``, each ``.to_pil_image()``; as stored:
       ``get_camera_encoded_mask(s)``

Masks are read as their stored values (NATIVE, e.g. palette masks as indices), so ``to_pil_image()`` of masks is not
NCore 20.1's mask image: bilevel masks (stored as 1-bit PNGs) read as 0 / 1 (NCore 20.1: mode ``"1"``, 0 / 255 when
converted to ``"L"``), palette masks as their indices without the palette (NCore 20.1: mode ``"P"``). Code resizing
or thresholding the 20.1 images opens the stored image instead, the exact 20.1 image:
``PIL.Image.open(io.BytesIO(camera.get_encoded_masks()[name].data))``. Implementations of ``get_masks`` decode in
NATIVE (``encoded_mask.decode(decoders, form=ImageForm.NATIVE)``: ``decode()`` defaults to RGB8, the form of camera
images). RGB8 reads of images without an RGB
conversion (e.g., 16-bit or palette images) raise ValueError: read them as NATIVE. Images stored in formats outside
:class:`~ncore.data.camera_codecs.ImageEncoding.Codec` don't decode; camera writers reject them and store aliases
normalized (e.g., ``"jpg"`` as ``"jpeg"``).

Video Cameras
-------------

Video cameras (new) store the video bitstream of their recording (H.264 / HEVC / AV1, without re-encoding, see
:ref:`video_cameras`), next to image cameras storing an encoded image per frame. Both are instances of the ``cameras``
component (see `One Camera Component`_). Reading video cameras needs a video decoder: the ``nvdec`` (GPU) and / or ``pyav``
(CPU) extra (see :ref:`installation`). The PAI converter stores cameras as video cameras with ``--camera-format
video``, see :ref:`pai_data_conversions`.

Camera Labels Stored as Video
-----------------------------

Camera labels can be stored as video (new, :attr:`~ncore.data.LabelEncoding.VIDEO_ENCODED`, see :ref:`camera_labels_video`):
``CameraLabelsComponent.VideoWriter`` writes them as component version ``v2`` (skipped by readers without support: NCore
20.1 silently, NCore 21 readers of other versions with a warning); raw and image-encoded labels are written as version
``v1`` as before (``CameraLabelsComponent.Writer`` rejects ``VIDEO_ENCODED`` labels). Additions:

- ``LabelSchema.video`` (:class:`~ncore.data.VideoLabelEncoding`, with :class:`~ncore.data.VideoLabelValueMapping`,
  :class:`~ncore.data.VideoLabelValueMappingKind`, and the chroma format of the video, a
  :class:`~ncore.data.camera_codecs.VideoEncoding.ChromaFormat`), serialized only if set;
- ``get_labels_data`` / ``get_labels_data_async`` (batch reads) of :class:`~ncore.data.CameraLabelsProtocol` /
  :class:`~ncore.data.AsyncCameraLabelsProtocol`, with default implementations reading label by label;
- ``fill`` of ``get_data`` / ``get_data_async`` and ``get_valid_mask()`` of label handles (implementers of the protocols
  add both; raw and image-encoded labels: ``fill`` doesn't apply, all pixels valid). ``get_data`` / ``get_data_async``
  return arrays of the decoder (``DLPackArray``), as ``get_labels_data``: numpy arrays of raw labels and CPU decoders,
  as before, GPU tensors of decoders returning them;
- ``label_data_digest`` and ``video_storage`` of ``CameraLabelsComponent.Reader`` and of the loader's labels
  (``SequenceLoaderV4.get_camera_labels`` / ``query_camera_labels`` return ``SequenceLoaderV4.CameraLabels``, which
  implements the labels protocol): the frame cache of labels stored as video (``video_storage.set_video_frame_cache``),
  shared by loaders opened anew for each read as for video cameras;
- :class:`~ncore.data.camera_codecs.LabelVideoEncoder` (of the labels' ``LabelSchema``), encoding labels with an
  encoder of your choice to an :class:`~ncore.data.camera_codecs.EncodedVideo` that
  ``CameraLabelsComponent.VideoWriter.store_labels`` stores (``LabelVideoEncoder.attach``: label videos of other
  pipelines, with ``EncodedVideo.with_label_timestamps``).

One Camera API
--------------

Loaders return cameras of both kinds through the camera API of NCore 20.1:

.. code-block:: python

   from ncore.data import CameraKind

   for camera_id in loader.camera_ids:  # all cameras
       camera = loader.get_camera_sensor(camera_id)  # a CameraSensorProtocol
       images = camera.get_images([0, 1, 2])  # decoded reads, masks, poses: cameras of all kinds

       if camera.kind is CameraKind.IMAGE:  # narrows camera to ImageCameraSensorProtocol
           encoded = camera.image_storage.get_encoded_image(0)
       else:  # VideoCameraSensorProtocol
           clips = camera.video_storage.get_encoded_video_clips([0, 1, 2])

* ``loader.camera_ids`` lists the cameras of all kinds (image cameras only in NCore 20.1), in the order of their
  component stores, as the ids of other sensors. ``loader.get_camera_kind(camera_id)`` returns a camera's
  :class:`~ncore.data.CameraKind` without opening it (KeyError for unknown ids).
* ``loader.get_camera_sensor(camera_id, *, decoders=None)`` returns a :data:`~ncore.data.CameraSensorProtocol`: an
  :class:`~ncore.data.ImageCameraSensorProtocol` or a :class:`~ncore.data.VideoCameraSensorProtocol` (asynchronous
  loaders: :data:`~ncore.data.AsyncCameraSensorProtocol`).
* :data:`~ncore.data.CameraSensorProtocol` is the union of both camera kinds' protocols: annotate camera sensors with
  it, as checks of their ``kind`` narrow it. It is a type alias, so it can't be used with ``isinstance`` or as a base
  class: use :class:`~ncore.data.BaseCameraSensorProtocol` (or the kind protocols) there.
* :class:`~ncore.data.BaseCameraSensorProtocol` is the base of both camera kinds: the APIs common to all cameras
  (``kind``, ``model_parameters``, ``set_decoders``, ``get_images`` / ``get_image``, ``get_masks``,
  ``get_encoded_masks``, the frame timestamps and poses) plus the camera's storages. Implementations subclass it or the
  kind protocols.
* The encoded data, specific to the kind, is read via the camera's storage: ``camera.image_storage``
  (:class:`~ncore.data.ImageCameraStorageProtocol`: ``encoding``, ``get_encoded_image``) of image cameras, and
  ``camera.video_storage`` (:class:`~ncore.data.VideoCameraStorageProtocol`: ``encoding``, ``get_encoded_video_clips``,
  ``video_data_digest``) of video cameras. The storage of the other kind is None. The asynchronous protocols add
  ``get_encoded_image_async`` / ``get_encoded_video_clips_async``
  (:class:`~ncore.data.AsyncImageCameraStorageProtocol` / :class:`~ncore.data.AsyncVideoCameraStorageProtocol`).

.. note::

   ``CameraSensorProtocol`` and ``AsyncCameraSensorProtocol`` were the protocols of (image) cameras in NCore 20.1. In
   NCore 21 they name the union of the protocols of both camera kinds (a type alias: not usable with ``isinstance`` or
   as a base class). Code annotated with them keeps the common API, but has to narrow by ``kind`` to reach
   image-specific reads (``camera.image_storage.get_encoded_image``). Code subclassing them or checking
   ``isinstance`` against them uses ``ImageCameraSensorProtocol`` (or ``BaseCameraSensorProtocol``).

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - NCore 20.1
     - NCore 21
   * - ``CameraSensorProtocol`` / ``AsyncCameraSensorProtocol`` as base classes, in ``isinstance`` checks
     - ``ImageCameraSensorProtocol`` / ``AsyncImageCameraSensorProtocol`` (or ``BaseCameraSensorProtocol``)
   * - ``SequenceLoaderV4.CameraSensor``
     - ``SequenceLoaderV4.ImageCameraSensor`` (``SequenceLoaderV4.VideoCameraSensor``: video cameras)
   * - ``SequenceLoaderV4.CameraSensor.camera_reader``
     - ``camera.image_storage.camera_reader`` (``SequenceLoaderV4.ImageCameraStorage``; video cameras:
       ``camera.video_storage.camera_reader``)
   * - ``CameraSensorComponent.Reader`` as reader of image cameras
     - the same class reads cameras of both kinds, see `One Camera Component`_

Narrowing the Camera Type
~~~~~~~~~~~~~~~~~~~~~~~~~

These patterns narrow types for type checkers (ty, mypy, pyright), without casts:

* ``camera.kind is CameraKind.IMAGE`` (or ``==``) narrows a :data:`~ncore.data.CameraSensorProtocol` to
  ``ImageCameraSensorProtocol`` (its ``image_storage`` is not Optional), the else branch to
  ``VideoCameraSensorProtocol``. Branches over both kinds can end with ``typing_extensions.assert_never(camera)``.
* ``if (storage := camera.image_storage) is not None:`` narrows the storage, on a ``CameraSensorProtocol`` and on a
  value annotated with the base ``BaseCameraSensorProtocol``.

These don't narrow:

* checks of ``kind`` on a value annotated with the base ``BaseCameraSensorProtocol`` (its ``kind`` is a plain
  ``CameraKind``): annotate it as ``CameraSensorProtocol``, or narrow the storage instead;
* ``loader.get_camera_kind(camera_id)`` followed by ``loader.get_camera_sensor(camera_id)``: check the sensor's
  ``kind``;
* ``camera.kind in (CameraKind.IMAGE, ...)``, comparisons with strings (``camera.kind == "image"``; True at runtime, but
  not a narrowing check for all type checkers), and checks of a ``kind`` stored in a variable before;
* ``camera.video_storage is not None`` narrows the camera itself for some type checkers only: narrow the storage (the
  walrus pattern above).

Protocol ``isinstance`` checks don't tell the kinds apart reliably (e.g., a spec'd mock of one kind passes the
``isinstance`` check of the other): check ``kind``.

Implementing the Protocols
~~~~~~~~~~~~~~~~~~~~~~~~~~

* Loaders implement ``camera_ids``, ``get_camera_kind`` and ``get_camera_sensor(camera_id, *, decoders=None)``,
  returning cameras of all kinds. A loader of image cameras only may return ``ImageCameraSensorProtocol``.
* Camera sensors implement ``kind``, ``image_storage`` (image cameras) or ``video_storage`` (video cameras),
  ``set_decoders``, ``get_images`` / ``get_image``, ``get_masks`` and ``get_encoded_masks`` (and their ``*_async``
  variants), instead of the NCore 20.1 image reads (``get_frame_image``, ``get_frame_data``, ``get_frame_handle``,
  ``get_mask_images``, ...). Subclasses of ``ImageCameraSensorProtocol`` / ``VideoCameraSensorProtocol`` inherit
  ``kind`` and the None storage of the other kind; structural implementations declare them, as properties: ``kind``
  returning ``Literal[CameraKind.IMAGE]`` (or ``VIDEO``) and the other storage returning None.
* Video camera storages (``VideoCameraStorageProtocol``) implement ``encoding``, ``video_data_digest``,
  ``get_encoded_video_clips``, ``group_by_clip`` (frame indices) and the frame cache (``video_frame_cache``,
  ``set_video_frame_cache``), so code typed by the protocols shares caches without casts to the V4 classes.
* ``kind`` and the storages must be properties, not attributes (type checkers reject attributes narrowed by the kind
  protocols).
* mypy before 2.0 rejects classes deriving from a shared camera base class and a kind protocol (e.g.,
  ``class ImageCamera(MyCameraBase, AsyncImageCameraSensorProtocol)``) as incompatible in their storages: restate the
  None storage in the class (``def video_storage(self) -> None: return None``), as ``SequenceLoaderV4``'s sensors do.
* Members of the protocols without an implementation raise ``NotImplementedError``: explicit subclasses that miss a
  member fail when it is used instead of returning None.

Mocks
~~~~~

Unconfigured mocks of cameras take the wrong branches silently: a mock's ``kind`` is a mock (``kind is
CameraKind.IMAGE`` is False) and its ``image_storage`` / ``video_storage`` are truthy mocks (not None). Spec the mock
by the protocol of its kind, set ``kind``, and set the storage of the other kind to None:

.. code-block:: python

   from unittest import mock

   from ncore.data import CameraKind, ImageCameraSensorProtocol, ImageCameraStorageProtocol

   camera = mock.create_autospec(ImageCameraSensorProtocol, instance=True)
   camera.kind = CameraKind.IMAGE
   camera.video_storage = None
   camera.image_storage = mock.create_autospec(ImageCameraStorageProtocol, instance=True)
   camera.image_storage.get_encoded_image.return_value = encoded_image

.. _upgrading_21_cameras:

One Camera Component
--------------------

Image cameras and video cameras are one component, ``cameras``: image cameras are its version v1 (the layout of
NCore 20.1, unchanged), video cameras its version v2 (see :ref:`data_formats`). NCore 20.1 reads the image cameras of
NCore 21 data and skips its video cameras (silently: NCore 20.1 doesn't log skipped component versions).

:class:`~ncore.data.v4.CameraSensorComponent` writes and reads both kinds:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - NCore 20.1
     - NCore 21
   * - ``CameraSensorComponent.Writer.store_frame(data, format, frame_timestamps_us, generic_data,
       generic_meta_data)``
     - ``CameraSensorComponent.ImageWriter.store_image(EncodedImage(data, format), frame_timestamps_us)``
       (``generic_data`` / ``generic_meta_data`` optional)
   * - (new)
     - ``CameraSensorComponent.VideoWriter.store_video(video)`` (``video``: an
       :class:`~ncore.data.camera_codecs.EncodedVideo` of a container file or of an encoder's packets, with
       ``with_frame_timestamps(frame_timestamps_us)``, storing the frames of the sequence; per-frame ``generic_data`` / ``generic_meta_data``
       optional), see :ref:`video_cameras`
   * - ``CameraSensorComponent.Reader.image_format``
     - ``reader.image_storage.encoding`` (an ``ImageEncoding``)
   * - ``CameraSensorComponent.Reader.get_frame_data(timestamp_us)`` (``_async``) / ``get_frame_handle``
     - ``reader.image_storage.get_encoded_image(timestamp_us)`` (``_async``)
   * - ``CameraSensorComponent.Reader.get_frame_image(timestamp_us)``
     - ``reader.get_image(timestamp_us).to_pil_image()`` (decoded reads of both kinds: ``get_image(s)``,
       ``_async``)

* ``CameraSensorComponent.Reader`` opens cameras of both kinds: ``reader.kind`` (``CameraKind.IMAGE`` /
  ``CameraKind.VIDEO``) tells them apart, ``reader.image_storage`` / ``reader.video_storage`` (None for the other
  kind) hold the kind-specific reads. Video storages read clips (``get_encoded_video_clips``, ``_async``), the
  ``encoding`` and ``video_data_digest``, and hold the video frame cache (``set_video_frame_cache``,
  ``video_frame_cache``). Component readers address frames by their end-of-frame timestamps, as before; the loaders'
  sensors by frame index. Clips number their frames by frame index at both levels (``clip.wanted_frame_indices``,
  ``packet.frame_index``: the frame's row of ``frames_timestamps_us``), the numbering decoders return images in.
  ``video_storage.group_by_clip(timestamps_us)`` groups the positions of frames by the clips their reads decode
  (without reading video data), for reads decoding each GOP once (e.g., one ``get_images_async`` call per group or
  batch of groups); the GOPs themselves are internal. The loader's ``camera.video_storage.group_by_clip(frame_indices)``
  does the same by frame index.
* The reader skips cameras of component versions it doesn't know (e.g., written by newer versions of NCore) with a
  warning.

Decoders
--------

Decoded reads (camera images, masks, image-encoded labels, video frames) decode with the decoder of the camera's kind
of a :class:`~ncore.data.camera_codecs.CameraDecoders` dict: per read (``decoders=`` of the reads), per sensor
(``get_camera_sensor(..., decoders=...)``, ``set_decoders``), else the built-in ones
(:class:`~ncore.data.camera_codecs.PILImageDecoder` for images; for videos
:class:`~ncore.data.camera_codecs.PyNvVideoCodecDecoder` where it decodes the video in the process, else
:class:`~ncore.data.camera_codecs.PyAVDecoder` on the CPU). See :ref:`camera_codecs`.

* Custom decoders implement :class:`~ncore.data.camera_codecs.ImageDecoder` /
  :class:`~ncore.data.camera_codecs.VideoDecoder`: ``supports(encoding, *, form)`` returns a
  :class:`~ncore.data.camera_codecs.DecoderSupport`, true if the decoder decodes the encoding to the form, else false
  with the reason (``DecoderSupport.yes()`` / ``DecoderSupport.no(reason)``, the reason is required; also for forms the
  decoder doesn't know, e.g. added in later versions). ``decode_images(images, *, form)`` / ``decode_clip(clip, *,
  form)`` return exactly the requested form: reads don't convert. Image decoders implement RGB8 from their NATIVE
  images with :class:`~ncore.data.camera_codecs.NativeToRgb` (``NativeToRgb.convert(native)``), video decoders with
  :class:`~ncore.data.camera_codecs.YuvToRgb` (``YuvToRgb().convert(samples, clip.encoding)``: NV12 / P016 samples by the
  encoding's bit depth, with its colour description).
* Reads without a decoder of the camera's kind, or with one not supporting the encoding, raise
  :class:`~ncore.data.camera_codecs.UndecodableError`, a ``LookupError`` naming why. Catch ``UndecodableError`` to tell
  undecodable cameras apart from unknown frames or ids (``KeyError`` / ``IndexError``, also ``LookupError`` s).

Writers
-------

* ``generic_data`` / ``generic_meta_data`` are optional (default None: empty, stored exactly as empty ones) for
  ``CameraSensorComponent.ImageWriter.store_image``, ``LidarSensorComponent.Writer.store_frame``,
  ``RadarSensorComponent.Writer.store_frame`` and the ``SequenceComponentGroupsWriter`` constructor, as for
  ``PointCloudsComponent.Writer.store_pc`` and ``CameraLabelsComponent.Writer.store_label`` already.
* ``MasksComponent.Writer.store_camera_masks`` takes arrays or :class:`~ncore.data.camera_codecs.EncodedImage` values
  (was PIL images): pass PIL images as arrays (``np.asarray(image)``), encoded as PNG, or encoded as
  ``EncodedImage`` s, stored as they are (e.g., palette images, whose palette arrays don't keep).
* Camera writers reject image codecs outside :class:`~ncore.data.camera_codecs.ImageEncoding.Codec` and store the
  normalized codec name (e.g., ``"jpg"`` as ``"jpeg"``).
* ``CameraLabelsComponent.Writer.store_label`` takes the :class:`~ncore.data.camera_codecs.EncodedImage` of
  image-encoded labels (as the image and mask writers do, and ``get_encoded_data()`` returns it), of the schema's
  ``encoded_format`` (others raise ValueError), or its bytes as before.

Other Changes
-------------

* Label schemas of label encodings unknown to the reader (e.g., written by newer versions of NCore) decode to
  ``LabelEncoding.UNKNOWN`` (NCore 20.1 raised ``KeyError``): sequences with such labels open, and reading their data
  raises ``ValueError`` naming the encoding.
* ``CameraLabelHandle.get_encoded_data()`` (``_async``) returns the :class:`~ncore.data.camera_codecs.EncodedImage` of
  image-encoded labels (was their bytes: ``.data``), as the encoded reads of images and masks; decode it with
  ``.decode(decoders)``. ``get_data()`` (``_async``) takes ``decoders=``.
* ``CameraLabelHandleProtocol.get_data()`` (``_async``) is typed to return a ``DLPackArray`` (was ``npt.NDArray``): the
  decoder's array, as ``get_labels_data``. At run time raw and image-encoded labels, and labels stored as video read
  with CPU decoders or the built-in one, are numpy arrays as before; type-checked code converts explicitly:
  ``np.asarray(label.get_data())`` of CPU arrays, ``torch.from_dlpack(label.get_data())`` of GPU tensors
  (``PyNvVideoCodecDecoder(device_output=True)``; ``torch.from_dlpack(...).cpu().numpy()`` for numpy).
* Pillow is no longer imported by ``import ncore.data`` (it is an optional dependency, see below).
* The wheel requires ``typing_extensions>=4.7``.

Optional Dependencies
---------------------

* Pillow is optional: install ``nvidia-ncore[pillow]`` to decode images (camera images, masks, image-encoded labels)
  with the built-in decoder, :class:`~ncore.data.camera_codecs.PILImageDecoder`, or to use ``to_pil_image()``. Without
  it, NCore imports, reads and writes all data and decodes with image decoders passed to the reads; reads with the
  built-in image decoder raise :class:`~ncore.data.camera_codecs.UndecodableError`, ``to_pil_image()`` raises
  :class:`~ncore.data.OptionalDependencyError`, both naming the extra.
* torch is optional: install ``nvidia-ncore[torch]`` to use the sensor models (:mod:`ncore.sensors`, which raises
  :class:`~ncore.data.OptionalDependencyError` naming the extra on import without it). The ``nvdec`` and ``pyav``
  extras of the video decoders install it as well (for their YUV to RGB conversion). The data APIs don't need it.
* Uses of an optional dependency that isn't installed (Pillow, torch, PyAV, PyNvVideoCodec) raise
  :class:`~ncore.data.OptionalDependencyError`, an ``ImportError`` naming the extra installing it (e.g., ``The PyAV
  video decoder requires av: pip install nvidia-ncore[pyav]``).
* Without Pillow, ``PILImageDecoder().supports(encoding)`` returns ``DecoderSupport.no(...)`` naming the extra.
* The wheel requires ``cbor2>=5.9.0`` (Python 3.9 and above), a version with fixes of known vulnerabilities, and the
  ``pillow`` extra ``pillow>=12.2.0`` likewise.

Removed APIs
------------

The image reads of NCore 20.1 are removed (see `Camera Images`_ for their replacements): ``get_frame_image``,
``get_frame_image_array``, ``get_frame_data`` (``_async``) and ``get_frame_handle`` of camera sensors and of
``CameraSensorComponent.Reader``, ``CameraSensorComponent.Reader.image_format``,
``CameraSensorComponent.Writer.store_frame``, ``get_mask_images`` (``_async``) of camera sensors,
``get_camera_mask_image`` (``_async``) / ``get_camera_mask_images`` of ``MasksComponent.Reader``,
``EncodedImageData`` / ``EncodedImageHandle``, and ``SequenceLoaderV4.CameraSensor``.

:class:`~ncore.data.NCoreDeprecationWarning` (new) is the category of the deprecation warnings of future NCore
versions: filter it, e.g., ``-W error::ncore.data.NCoreDeprecationWarning`` (pytest).
