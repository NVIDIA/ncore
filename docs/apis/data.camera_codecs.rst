.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _camera_codecs:

``ncore.data.camera_codecs`` Package
====================================

.. currentmodule:: ncore.data.camera_codecs

Overview
--------

Cameras store the image of each frame *encoded* (e.g., JPEG or PNG), as recorded or converted. Reads return them
encoded (:class:`EncodedImage`) or *decoded* (:class:`DecodedImage`), decoded by a pluggable decoder. Camera images,
camera masks and image-encoded camera labels all decode with the ``"image"`` decoder.

Decoders return the *stored values* of images as arrays ``[H, W, C]``, C the number of stored bands, without
converting between colour models:

==========================================  ===========================================
Stored image                                Decoded array
==========================================  ===========================================
JPEG, RGB PNG (the usual camera images)     ``[H, W, 3]`` uint8
grayscale                                   ``[H, W, 1]`` uint8
RGBA                                        ``[H, W, 4]`` uint8
palette (e.g., masks)                       ``[H, W, 1]`` uint8 palette indices
16-bit grayscale (e.g., depth labels)       ``[H, W, 1]`` uint16
==========================================  ===========================================

.. code-block:: python

   camera = loader.get_image_camera_sensor("camera_front")
   encoded = camera.get_encoded_image(0)  # EncodedImage: data and encoding
   image = camera.get_image(0)  # DecodedImage [H, W, C]
   rgb = image.as_rgb().to_numpy()  # [H, W, 3] uint8, read-only

Encodings and Encoded Images
----------------------------

:class:`ImageEncoding` holds the codec of a camera's images (:class:`ImageEncoding.Codec`: JPEG, PNG, WebP, TIFF,
BMP), one per camera. :meth:`ImageEncoding.parse` parses codec names ignoring case and resolves the aliases ``jpg``,
``jpe`` and ``tif``. :class:`EncodedImage` holds the encoded data and its encoding, given as :class:`ImageEncoding`,
codec or codec name:

.. code-block:: python

   from ncore.data.camera_codecs import EncodedImage, ImageEncoding

   image = EncodedImage(jpeg_bytes, "jpg")  # encoding: ImageEncoding(Codec.JPEG)
   camera.image_encoding  # the camera's ImageEncoding
   camera.get_encoded_image(0)  # also get_encoded_image_async

Camera component writers store frames from an :class:`EncodedImage` (storing the normalized codec name):

.. code-block:: python

   writer.store_image(EncodedImage(data, "jpeg"), frame_timestamps_us, generic_data={}, generic_meta_data={})

Decoders
--------

An :class:`ImageDecoder` decodes encoded images: ``supports(encoding)`` states the encodings it decodes, and
``decode_images(images)`` returns one array per image, in their order: the stored values ``[H, W, C]`` as DLPack
arrays (e.g., numpy arrays, torch tensors) in the memory of any device.

The built-in :class:`PILImageDecoder` decodes with Pillow on the CPU. It returns ``np.asarray`` of the image as Pillow
opens it: read-only numpy arrays without copies (copy them before modifying them in place), with the values of NCore
20.1. Pillow modes beyond the table above map as follows: bilevel images to 0 / 1, LA and CMYK images to their bands;
other modes (e.g., LAB) raise ValueError.

Custom decoders decode e.g. on the GPU (see `Writing a Custom Decoder`_).

Choosing Decoders
-----------------

:class:`CameraDecoders` is a dict holding at most one decoder per camera kind (``"image"``). Decoded reads take it as
``decoders=``; sensors take it as default for their reads:

.. code-block:: python

   decoders = {"image": MyJpegDecoder()}
   image = camera.get_image(0, decoders=decoders)  # per read
   camera.set_decoders(decoders)  # per sensor object (also its masks)
   camera = loader.get_image_camera_sensor("camera_front", decoders=decoders)  # per sensor object, when getting it

Encoded images held in memory (e.g., read with ``get_encoded_image``) decode the same way:
``image.decode(decoders)`` (``EncodedImage.decode_all(images, decoders)`` for several images of one encoding).

Per kind, the read's decoder takes precedence over the sensor's, which takes precedence over the built-in
:class:`PILImageDecoder`. ``set_decoders`` changes the sensor object it is called on (and the reads of all code
holding that object); for the choices of one consumer, get a sensor of its own with ``decoders=``. A decoder not
supporting the camera's encoding makes reads raise LookupError: reads never fall back to other decoders.

Decoded Images
--------------

:class:`DecodedImage` wraps a decoder's array ``[H, W, C]`` (:attr:`DecodedImage.shape`), in the memory of the
decoder's device:

- DLPack: ``torch.from_dlpack(image)`` (or any DLPack consumer) uses the array without copies, on its device.
- ``to_numpy()`` / ``to_pil_image()``: images in CPU memory as numpy array (read-only for the PIL decoder) / PIL image
  (other devices: TypeError).
- ``as_rgb()``: camera images as RGB ``[H, W, 3]`` uint8 (RGB images as they are, grayscale repeated, RGBA without
  alpha), an array of the image's library on its device. Not for masks or labels.

numpy exports read-only arrays via DLPack from numpy 2 on, to consumers of DLPack 1.0 or newer: for other numpy
versions and consumers, :class:`DecodedImage` exports a writable copy (made once per image). numpy < 1.22 (Python 3.8) has no DLPack: use ``torch.from_numpy(image.to_numpy().copy())`` there.

Masks and Labels
----------------

Camera masks and image-encoded camera labels hold values (e.g., palette indices, class ids), not colours: they decode
with the ``"image"`` decoder to their stored values, and never need ``as_rgb()``.

.. code-block:: python

   masks = camera.get_masks()  # {name: DecodedImage}, e.g., [H, W, 1] palette indices
   ego = masks["ego"].to_numpy()
   mask = masks_reader.get_camera_mask("camera_front", "ego")  # MasksComponent.Reader (get_camera_masks: all)
   labels = loader.get_camera_labels("camera_front_segmentation")
   label = labels.get_label(timestamp_us).get_data()  # [H, W] / [H, W, C] numpy array of the label schema's dtype

Masks are stored encoded, as frames: ``get_encoded_masks()`` (sensors) / ``get_camera_encoded_mask(s)(...)``
(``MasksComponent.Reader``) return them as stored, and ``MasksComponent.Writer.store_camera_masks`` stores
:class:`EncodedImage` values as they are (PIL images: encoded as PNG), so copies are byte-identical (palettes
included):

.. code-block:: python

   writer.store_camera_masks("camera_front", masks_reader.get_camera_encoded_masks("camera_front"))

Label reads (``get_data(decoders=...)``) return numpy arrays as NCore 20.1: single-band images as ``[H, W]``, values
of the dtype of the label schema.

Writing a Custom Decoder
------------------------

A decoder returns the stored values; it must not convert between colour models (e.g., palette images to colours, or
dropping transparency, as OpenCV's ``imdecode`` does). Since reads raise LookupError for encodings a decoder doesn't
support, a decoder for the camera images of a sequence handles masks and labels as well: delegate the images it
doesn't decode to :class:`PILImageDecoder`, the reference of the stored values. E.g., JPEG camera images decoded on
the GPU, everything else with Pillow:

.. code-block:: python

   from typing import List, Sequence

   import torch
   import torchvision.io

   from ncore.data import DLPackArray
   from ncore.data.camera_codecs import EncodedImage, ImageEncoding, PILImageDecoder

   class GpuJpegDecoder:
       def __init__(self) -> None:
           self._pil = PILImageDecoder()

       def supports(self, encoding: ImageEncoding) -> bool:
           return encoding.codec == ImageEncoding.Codec.JPEG or self._pil.supports(encoding)

       def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
           return [self._decode(image) for image in images]

       def _decode(self, image: EncodedImage) -> DLPackArray:
           if image.encoding.codec != ImageEncoding.Codec.JPEG:
               return self._pil.decode_images([image])[0]
           data = torch.frombuffer(bytearray(image.data), dtype=torch.uint8)
           # [C, H, W] uint8 on the GPU -> [H, W, C]
           return torchvision.io.decode_jpeg(data, device="cuda").permute(1, 2, 0)

   camera = loader.get_image_camera_sensor("camera_front", decoders={"image": GpuJpegDecoder()})

API Reference
-------------

.. automodule:: ncore.data.camera_codecs
   :members:
