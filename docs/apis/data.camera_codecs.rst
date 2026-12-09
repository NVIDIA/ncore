.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

``ncore.data.camera_codecs`` Package
====================================

.. automodule:: ncore.data.camera_codecs
   :members:

Images and Decoded Images
-------------------------

This page documents the codecs of camera images: their encodings, the encoded images and the decoded images, and the
decoders. How camera images are read (encoded or decoded, synchronously or asynchronously, also masks and labels) is
documented in :ref:`reading_camera_images`.

Image cameras store the image of each frame encoded (:class:`EncodedImage`: its data and :class:`ImageEncoding`, one
encoding per camera). Decoded images (:class:`DecodedImage`) are arrays of shape ``[H, W, C]`` (uint8, C = 1, 3 or 4
for grayscale, RGB and RGBA images) in the memory of the device of their decoder (:attr:`DecodedImage.device`). They
implement the DLPack protocol, so any array library consumes them without copies, also in GPU memory (e.g.,
``torch.from_dlpack(image)``). Decoded images in CPU memory convert to numpy arrays (:meth:`DecodedImage.to_numpy`) and
PIL images (:meth:`DecodedImage.to_pil_image`); both raise ``TypeError`` for images in the memory of other devices.
:meth:`DecodedImage.to_rgb` converts images to RGB on their device (grayscale broadcast to 3 channels, alpha dropped;
RGB images are returned as they are, sharing their array). Decoders may return read-only arrays (the built-in PIL
decoder returns PIL's buffers without further copies): ``to_numpy()`` then returns a read-only array (copy it to modify
it in place, e.g., for augmentations). Read-only numpy arrays export via DLPack only with numpy >= 2 (DLPack 1.0, which
flags them read-only): with numpy < 2, all DLPack consumers get a writable copy instead, made once per image. Consumers
that ignore the read-only flag import the image without copies as writable arrays (e.g., torch): in-place operations on
them write into the image's buffer (private to the image, not shared with other reads):

.. code-block:: python

   import torch

   image = camera.get_decoded_image(0)  # DecodedImage: image.shape == (H, W, C), image.device
   array = image.to_numpy()  # [H, W, C] uint8 numpy array (images in CPU memory; read-only for the PIL decoder)
   pil_image = image.to_pil_image()
   rgb = image.to_rgb().to_numpy()  # [H, W, 3] for grayscale, RGB and RGBA cameras alike
   tensor = torch.from_dlpack(image)  # without copies, on any device

Decoders
--------

Images are decoded by decoders (:class:`ImageDecoder` for images), configured per camera kind with
:class:`CameraDecoders`: a dict of a list of decoders per kind (``"image"``), passed to decoded reads as
``decoders=``. Each list is an ordered fallback chain: the first decoder supporting the encoding of the camera's images
decodes them. A camera uses the decoders of its kind, so one dict configures the reads of cameras of all kinds:

.. code-block:: python

   from ncore.data.camera_codecs import image_decoders

   fast = image_decoders.create("my-jpeg", threads=4)  # e.g., a JPEG-only decoder (see below)
   pil = image_decoders.create("pil")

   # JPEG images decode with fast, images of other encodings with PIL
   images = camera.get_decoded_images([0, 1, 2], decoders={"image": [fast, pil]})
   # JPEG images only (other encodings raise LookupError)
   image = camera.get_decoded_image(0, decoders={"image": [fast]})

The decoders of a read are:

1. the decoders of the camera's kind passed to the read (``decoders=``),
2. else the decoders of the kind of the process-wide default decoders (:func:`set_default_decoders`, e.g., set in each
   data loader worker process),
3. else the built-in decoders of the kind (for images, ``"pil"``: decodes with PIL on the CPU, to numpy arrays).

A list without a decoder supporting the encoding of the camera's images (also an empty list) raises ``LookupError``
naming the encoding and the decoders tried: a read never falls back to other decoders than the given ones. Keys other
than the camera kinds raise ``ValueError``, single decoders instead of lists of decoders ``TypeError``.

Decoder types are registered by name in the registry of their camera kind (:data:`image_decoders`), and are created
with their options. Decoders carry their options, so differently configured decoders of the same type can coexist.

The process-wide default decoders are one :class:`CameraDecoders` value; kinds missing from it decode with their
built-in decoders:

.. code-block:: python

   from ncore.data.camera_codecs import get_default_decoders, set_default_decoders

   set_default_decoders({"image": [fast, pil]})  # decoders of reads without decoders=: JPEG via fast, others via PIL
   get_default_decoders()  # {"image": [fast, pil]}
   set_default_decoders(None)  # back to the built-in decoders

Masks and Labels
----------------

Camera masks and image-encoded camera labels hold values, e.g., palette indices, class ids or bilevel 0 / 1, not colors:
decoders decode their stored values, without conversions. Their reads take ``decoders=`` as the decoded reads of camera
images, but consider only the image decoders implementing :class:`ImageValuesDecoder` (``decode_image_values``), and
raise ``LookupError`` if none of them supports the encoding. This is a check of a capability of image decoders (a
decoder converting images to colors only can't decode values), not an inference of their camera kind: the ``"image"``
key states their kind. The built-in PIL decoder decodes their stored values as ``np.asarray(PIL.Image.open(...))`` of
ncore 20.1, with C the number of stored bands:

.. list-table::
   :header-rows: 1
   :widths: 50 20 30

   * - PIL mode of the image
     - dtype
     - C
   * - ``"P"``, ``"L"`` (palette indices, values)
     - uint8
     - 1
   * - ``"1"`` (bilevel)
     - uint8 (0 / 1)
     - 1
   * - ``"I;16"`` (Pillow < 11: ``"I"``), ``"I"``, ``"F"``
     - uint16, int32, float32
     - 1
   * - multi-band (e.g., ``"LA"``, ``"RGB"``, ``"RGBA"``, ``"CMYK"``)
     - uint8
     - the number of bands

Decoder Plugins
---------------

Decoders are plain classes implementing :class:`ImageDecoder`: the device they decode on (holding the decoded images
in its memory), the encodings they support, and the decoding of lists of images (returned in the order of the images;
single images are decoded as one-element lists). Registering a decoder type makes it available by name, e.g., when its
module is imported:

.. code-block:: python

   from typing import List, Sequence

   import numpy as np

   from ncore.data import Device, DLPackArray
   from ncore.data.camera_codecs import EncodedImage, ImageEncoding, image_decoders


   class MyJpegDecoder:
       """Decodes JPEG images on the CPU"""

       def __init__(self, *, threads: int = 1) -> None:
           self._threads = threads

       @property
       def device(self) -> Device:
           return Device.CPU

       def supports(self, encoding: ImageEncoding) -> bool:
           return encoding.codec == ImageEncoding.Codec.JPEG

       def decode_images(self, images: Sequence[EncodedImage]) -> List[DLPackArray]:
           arrays: List[np.ndarray] = ...  # [H, W, C] uint8 each (may be read-only)
           return arrays


   image_decoders.register("my-jpeg", MyJpegDecoder)
   decoder = image_decoders.create("my-jpeg", threads=4)
