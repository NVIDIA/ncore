.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _upgrading_21:

Upgrading from NCore 20.x
=========================

NCore 21 keeps the data format: data written by NCore 20.x is read by NCore 21 and vice versa (the stored component
names, e.g. ``"cameras"`` / ``"video_cameras"``, are unchanged). NCore 21 changes the camera APIs of the loaders and
sensors, and removes the APIs deprecated in NCore 20.x.

One Camera API
--------------

NCore 20.2 read image cameras and video cameras through separate APIs (``image_camera_ids`` /
``get_image_camera_sensor``, ``video_camera_ids`` / ``get_video_camera_sensor``) plus a third one for both
(``any_camera_ids`` / ``get_any_camera_sensor``). NCore 21 has one:

.. code-block:: python

   from ncore.data import CameraKind

   for camera_id in loader.camera_ids:  # all cameras: image cameras, then video cameras
       camera = loader.get_camera_sensor(camera_id)  # a CameraSensorProtocol
       images = camera.get_images([0, 1, 2])  # decoded reads, masks, poses: cameras of all kinds

       if camera.kind is CameraKind.IMAGE:  # narrows camera to ImageCameraSensorProtocol
           encoded = camera.image_storage.get_encoded_image(0)
       else:  # VideoCameraSensorProtocol
           clips = camera.video_storage.get_encoded_video_clips([0, 1, 2])

* ``loader.camera_ids`` lists the cameras of all kinds. ``loader.get_camera_kind(camera_id)`` returns a camera's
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

   ``CameraSensorProtocol`` and ``AsyncCameraSensorProtocol`` were deprecated aliases of the *image* camera protocols
   in NCore 20.x. In NCore 21 they name the union of the protocols of both camera kinds (a type alias: not usable with
   ``isinstance`` or as a base class). Code annotated with them keeps the common API, but has to narrow by ``kind`` to
   reach image-specific reads (``camera.image_storage.get_encoded_image``). Code subclassing them or checking
   ``isinstance`` against them uses ``ImageCameraSensorProtocol`` (or ``BaseCameraSensorProtocol``). Likewise
   ``camera_ids`` / ``get_camera_sensor`` (image cameras only in NCore 20.1) list and return cameras of all kinds.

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

* Loaders implement ``camera_ids``, ``get_camera_kind`` and ``get_camera_sensor`` (instead of the ``image_`` /
  ``video_`` / ``any_`` members). A loader of image cameras only may return ``ImageCameraSensorProtocol``.
* Camera sensors implement ``image_storage`` (image cameras) or ``video_storage`` (video cameras), returning a storage
  object, instead of ``image_encoding`` / ``get_encoded_image`` / ``video_encoding`` / ``get_encoded_video_clips`` on
  the sensor. Subclasses of ``ImageCameraSensorProtocol`` / ``VideoCameraSensorProtocol`` inherit ``kind`` and the None
  storage of the other kind; structural implementations declare them, as properties: ``kind`` returning
  ``Literal[CameraKind.IMAGE]`` (or ``VIDEO``) and the other storage returning None.
* ``kind`` and the storages must be properties, not attributes (type checkers reject attributes narrowed by the kind
  protocols).
* mypy before 2.0 rejects classes deriving from a shared camera base class and a kind protocol (e.g.,
  ``class ImageCamera(MyCameraBase, AsyncImageCameraSensorProtocol)``) as incompatible in their storages: restate the
  None storage in the class (``def video_storage(self) -> None: return None``), as ``SequenceLoaderV4``'s sensors do.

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

Renamed APIs
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - NCore 20.2
     - NCore 21
   * - ``any_camera_ids``
     - ``camera_ids``
   * - ``image_camera_ids`` / ``video_camera_ids``
     - ``camera_ids``, filtered by ``get_camera_kind(camera_id)``
   * - ``get_any_camera_sensor(...)``
     - ``get_camera_sensor(...)``
   * - ``get_image_camera_sensor(...)`` / ``get_video_camera_sensor(...)``
     - ``get_camera_sensor(...)``, then a check of ``kind`` (``get_image_camera_sensor`` raised KeyError for video
       cameras, ``get_camera_sensor`` returns them)
   * - ``AnyCameraSensorProtocol`` / ``AsyncAnyCameraSensorProtocol``
     - annotations: the unions ``CameraSensorProtocol`` / ``AsyncCameraSensorProtocol``; ``isinstance`` and base
       classes: ``BaseCameraSensorProtocol`` / ``AsyncBaseCameraSensorProtocol``
   * - ``CameraSensorProtocol`` / ``AsyncCameraSensorProtocol`` (20.x: deprecated aliases of the image camera
       protocols)
     - ``ImageCameraSensorProtocol`` / ``AsyncImageCameraSensorProtocol``; the names are now the unions of both kinds
   * - ``camera.image_encoding``
     - ``camera.image_storage.encoding``
   * - ``camera.get_encoded_image(i)`` (``_async``)
     - ``camera.image_storage.get_encoded_image(i)`` (``_async``)
   * - ``camera.video_encoding``
     - ``camera.video_storage.encoding``
   * - ``camera.get_encoded_video_clips(...)`` (``_async``)
     - ``camera.video_storage.get_encoded_video_clips(...)`` (``_async``)
   * - ``SequenceLoaderV4.ImageCameraSensor.image_camera_reader``
     - ``camera.image_storage.image_camera_reader`` (``SequenceLoaderV4.ImageCameraStorage``)
   * - ``SequenceLoaderV4.VideoCameraSensor.video_camera_reader``
     - ``camera.video_storage.video_camera_reader`` (``SequenceLoaderV4.VideoCameraStorage``)

``undecodable_reason`` of video cameras is removed: reads raise
:class:`~ncore.data.camera_codecs.UndecodableError` naming why (see below), and ``decoder.supports(encoding)`` checks a
decoder up front. The component readers (``ImageCameraSensorComponent.Reader``, ``VideoCameraSensorComponent.Reader``)
and writers are unchanged.

Decoders
--------

* Reads without a decoder of the camera's kind, or with one not supporting the encoding, raise
  :class:`~ncore.data.camera_codecs.UndecodableError`, a ``LookupError`` (as before), so ``except LookupError`` keeps
  working. Catch ``UndecodableError`` to tell undecodable cameras apart from unknown frames or ids (``KeyError`` /
  ``IndexError``, also ``LookupError`` s).
* ``supports(encoding)`` of :class:`~ncore.data.camera_codecs.ImageDecoder` and
  :class:`~ncore.data.camera_codecs.VideoDecoder` returns a :class:`~ncore.data.camera_codecs.DecoderSupport` (was
  ``bool``): true if the decoder decodes the encoding, else false with the reason, which reads name in their
  ``UndecodableError``. ``DecoderSupport.yes()`` / ``DecoderSupport.no(reason)`` create them; the reason of
  unsupported encodings is required. Checks of its truth (``if decoder.supports(encoding):``) keep working; decoders
  return ``DecoderSupport.yes()`` instead of True and ``DecoderSupport.no("why")`` instead of False. The optional,
  duck-typed ``unsupported_reason`` of video decoders is no longer called: fold it into ``supports``.

Writers
-------

* ``generic_data`` / ``generic_meta_data`` are optional (default None: empty, stored exactly as empty ones) for
  ``ImageCameraSensorComponent.Writer.store_image``, ``LidarSensorComponent.Writer.store_frame``,
  ``RadarSensorComponent.Writer.store_frame`` and the ``SequenceComponentGroupsWriter`` constructor, as for
  ``VideoCameraSensorComponent.Writer.Frame``, ``PointCloudsComponent.Writer.store_pc`` and
  ``CameraLabelsComponent.Writer.store_label`` already.
* ``MasksComponent.Writer.store_camera_masks`` takes :class:`~ncore.data.camera_codecs.EncodedImage` values only
  (encode PIL images first, e.g. ``image.save(buffer, format="png")``, then ``EncodedImage(buffer.getvalue(),
  "png")``).
* ``store_image`` no longer checks its ``image`` argument's type at runtime (a migration aid of NCore 20.2): pass an
  ``EncodedImage``, as its annotation states.

Other Changes
-------------

* ``CameraLabelHandle.get_encoded_data()`` (``_async``) returns the :class:`~ncore.data.camera_codecs.EncodedImage` of
  image-encoded labels (was its bytes: ``.data``), as the encoded reads of images and masks; decode it with
  ``.decode(decoders)``.
* ``SequenceLoaderV4.CameraKind`` is removed: use :class:`ncore.data.CameraKind` (the same class).
* ``VideoCameraSensorComponent.Reader.set_video_cache_parameters(parameters)`` is removed: use
  ``set_video_frame_cache(VideoFrameCache(parameters))``.
* The parameters of :class:`~ncore.data.camera_codecs.PyNvVideoCodecDecoder` and
  :class:`~ncore.data.camera_codecs.PyAVDecoder` are keyword-only (e.g., ``PyAVDecoder(conversion=...)``).
* Internals of the stored format and of the frame cache are private: ``VideoEncoding.to_attrs`` / ``from_attrs`` /
  ``in_band_encodings`` / ``check_supported`` and ``VideoFrameCache.decode_images`` (``_async``), which only the
  component readers / writers use. Writers check the encodings they store, as before.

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

Removed Deprecated APIs
-----------------------

The APIs deprecated in NCore 20.x are removed; see :ref:`upgrading_20` for their replacements:

* the image reads ``get_frame_image``, ``get_frame_image_array``, ``get_frame_data`` (``_async``),
  ``get_frame_handle`` of sensors and of ``ImageCameraSensorComponent.Reader``, and ``EncodedImageData`` /
  ``EncodedImageHandle``;
* ``get_mask_images`` (``_async``) of sensors, ``get_camera_mask_image`` (``_async``) / ``get_camera_mask_images`` of
  ``MasksComponent.Reader``;
* ``ImageCameraSensorComponent.Reader.image_format`` and ``ImageCameraSensorComponent.Writer.store_frame``;
* the old names of renamed APIs: ``ncore.data.v4.CameraSensorComponent``, ``SequenceLoaderV4.CameraSensor``,
  ``SequenceLoaderV4.ImageCameraSensor.camera_reader``, and the 20.1 loader members ``camera_ids`` /
  ``get_camera_sensor`` as image camera APIs (the names now return cameras of all kinds, see above). Loaders
  implementing the protocol by its 20.1 names no longer satisfy it.

:class:`~ncore.data.NCoreDeprecationWarning` stays, for future deprecations (pytest configurations filtering it keep
working).
