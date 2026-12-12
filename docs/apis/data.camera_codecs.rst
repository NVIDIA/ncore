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

   camera = loader.get_camera_sensor("camera_front")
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
   camera.get_encoded_image(0)  # (and get_encoded_image_async)

Camera component writers store frames from an :class:`EncodedImage` or, as with NCore 20.1, from the data and codec
name (both store the normalized codec name and reject codecs outside :class:`ImageEncoding.Codec`):

.. code-block:: python

   writer.store_frame(image=EncodedImage(data, "jpeg"), frame_timestamps_us=ts, generic_data={}, generic_meta_data={})
   writer.store_frame(data, "jpeg", ts, {}, {})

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

:class:`CameraDecoders` is a dict holding at most one decoder per camera kind (``"image"``, and ``"video"`` for
`Video Cameras`_; a camera uses the decoder of its kind, so one dict serves cameras of both kinds). Decoded reads take
it as ``decoders=``; sensors take it as default for their reads:

.. code-block:: python

   decoders = {"image": MyJpegDecoder()}
   image = camera.get_image(0, decoders=decoders)  # per read
   camera.set_decoders(decoders)  # per sensor object (also its masks)
   camera = loader.get_camera_sensor("camera_front", decoders=decoders)  # per sensor object, when getting it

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

numpy < 2 can't export read-only arrays via DLPack: :class:`DecodedImage` then exports a writable copy (made once per
image). numpy < 1.22 (Python 3.8) has no DLPack: use ``torch.from_numpy(image.to_numpy().copy())`` there.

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

   camera = loader.get_camera_sensor("camera_front", decoders={"image": GpuJpegDecoder()})

.. _video_cameras:

Video Cameras
-------------

Video cameras store the video bitstream of their recording as is (H.264 / HEVC as Annex B, AV1 as OBUs; written with
``VideoCameraSensorComponent.Writer.store_video`` from :class:`VideoPacket` s, layout in :ref:`data_formats`). Loaders
list them as ``video_camera_ids`` and return them with ``get_video_camera_sensor`` (``any_camera_ids`` /
``get_any_camera_sensor``: cameras of both kinds). Their decoded reads are the ones of image cameras, returning RGB
images ``[H, W, 3]`` uint8; their encoded reads return :class:`EncodedVideoClip` s (``get_encoded_video_clips``).

.. code-block:: python

   camera = loader.get_video_camera_sensor("camera_front")
   images = camera.get_images([0, 1, 2], decoders={"video": PyNvVideoCodecDecoder(device_output=True)})

**GOPs and clips.** A *packet* holds one compressed frame; a *GOP* starts at a keyframe and holds the packets following
it in decode order up to the next keyframe. Decode order differs from display order with B-frames, and GOPs with
*leading* frames (displayed before their keyframe, "open GOPs") also depend on the previous GOP. An
:class:`EncodedVideoClip` is a run of whole GOPs decodable on its own: the GOPs of the requested frames, preceded by
the previous GOP of open GOPs. Each packet carries its camera frame index, or -1 for *decode-only* packets (needed to
decode other frames, e.g., outside of the sequence time range), and its *display rank* (its unique position in display
order, also of decode-only packets).

**Video decoders.** A :class:`VideoDecoder` states the encodings it decodes (``supports``) and decodes the wanted
frames of a clip (``decode_clip``) to new RGB arrays ``[H, W, 3]`` uint8, in the order of
``clip.wanted_frame_indices``. Decoders identify the image decoded from each packet by its display rank, never by its
frame index: decoders reordering to display order (e.g., NVDEC) assign the timestamps they were given in increasing
order, which frame indices (-1) aren't. Images of decode-only packets are decoded, but not returned.

**The built-in decoder.** :class:`PyNvVideoCodecDecoder` decodes with NVDEC (``pip install nvidia-ncore[video]``,
CUDA required) on the current CUDA device (``gpu=`` for a fixed one) to RGB images in CPU memory
(``device_output=True``: GPU memory). It pickles (e.g., to spawned data loader workers). Processes forked after their
parent used CUDA (e.g., data loader workers) can't decode on the GPU: use the ``spawn`` / ``forkserver`` start
methods, or a CPU decoder (see below). Without the extra (or CUDA) and without a configured video decoder, reads of
video cameras raise LookupError naming why.

**Colour.** Video cameras store the colour description their stream states (:class:`VideoEncoding.Color`: matrix and
range). :class:`YuvToRgb` (the ``conversion`` of :class:`PyNvVideoCodecDecoder`) converts with it, unstated fields with
BT.709 / limited range, or with the matrix / range / rounding given, in fixed point (identical on CPUs and GPUs).

**Frame cache.** Reads decode GOP-wise, caching the images of the last ``video_cache_gops`` GOPs per camera and decoder
(an option of :class:`~ncore.data.v4.SequenceLoaderV4`, default 2, 0 disables caching; about ``video_cache_gops *
gop_length * W * H * 3`` bytes per camera and decoder), so that sequential reads decode each GOP once and batch reads
each of their GOPs once; random single reads cost up to a GOP of decoding each. Reuse decoder instances across reads.
Reads share the cached images: their ``to_numpy()`` arrays are read-only, and DLPack consumers (e.g.,
``torch.from_dlpack(image)``) get a private copy, made once per :class:`DecodedImage`.

**A CPU decoder** with PyAV (FFmpeg), passing display ranks as presentation timestamps:

.. code-block:: python

   import av  # PyAV
   import numpy as np
   import torch

   class PyAVDecoder:
       def supports(self, encoding: VideoEncoding) -> bool:
           return True

       def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
           name = "libdav1d" if clip.encoding.codec == VideoEncoding.Codec.AV1 else clip.encoding.codec.value
           codec = av.CodecContext.create(name, "r")
           frame_of_rank = {rank: frame for frame, rank, _ in clip.packets}
           images = {}

           def take(frames):
               for frame in frames:
                   if frame.pts is not None and frame_of_rank.get(frame.pts, -1) >= 0:
                       y, u, v = (np.asarray(plane).reshape(plane.height, plane.line_size)[:, : plane.width]
                                  for plane in frame.planes)
                       nv12 = torch.from_numpy(np.concatenate([y, np.stack([u, v], -1).reshape(len(u), -1)]))
                       images[frame_of_rank[frame.pts]] = YuvToRgb().nv12(nv12, clip.encoding.color)

           for index, (_, rank, data) in enumerate(clip.packets):
               packet = av.Packet(clip.codec_config + data if index == 0 else data)
               packet.pts = rank  # (display ranks, never frame indices)
               take(codec.decode(packet))
           take(codec.decode(None))  # (flush)
           return [images[frame] for frame in clip.wanted_frame_indices]

   camera = loader.get_video_camera_sensor("camera_front", decoders={"video": PyAVDecoder()})

API Reference
-------------

.. automodule:: ncore.data.camera_codecs
   :members:
