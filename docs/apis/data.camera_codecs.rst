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

Cameras store the images of their frames either as individual encoded images (*image cameras*, e.g., JPEG / PNG
images, see :class:`~ncore.data.CameraSensorProtocol`) or as the compressed video of the camera's recording (*video
cameras*, H.264 / HEVC / AV1, see :class:`~ncore.data.VideoCameraSensorProtocol`, `Video Cameras`_ and
:ref:`data_formats`). The two kinds are separate camera sensors, each with its own decoders (:class:`ImageDecoder` /
:class:`VideoDecoder`) and its own encoded data (an :class:`EncodedImage` per frame / an :class:`EncodedVideoClip` per
run of GOPs).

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

Images are decoded by decoders (:class:`ImageDecoder` for image cameras, :class:`VideoDecoder` for video cameras),
configured per camera kind with :class:`CameraDecoders`: a dict of a list of decoders per kind (``"image"``,
``"video"``), passed to decoded reads as ``decoders=``. The key states the kind of its decoders. Each list is an ordered
fallback chain: the first decoder supporting the encoding of the camera's images decodes them. A camera uses the
decoders of its kind, so one dict configures the reads of cameras of all kinds:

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
3. else the built-in decoders of the kind (for images, ``"pil"``: decodes with PIL on the CPU, to numpy arrays; for
   videos, ``"pynvvideocodec"`` if installed, see `Video Cameras`_, else none: reads of video cameras raise
   ``LookupError`` naming how to install it).

A list without a decoder supporting the encoding of the camera's images (also an empty list) raises ``LookupError``
naming the encoding and the decoders tried: a read never falls back to other decoders than the given ones. Keys other
than the camera kinds raise ``ValueError``, single decoders instead of lists of decoders ``TypeError``.

Decoder types are registered by name in the registry of their camera kind (:data:`image_decoders` /
:data:`video_decoders`), and are created with their options. Decoders carry their options, so differently configured
decoders of the same type can coexist.

The process-wide default decoders are one :class:`CameraDecoders` value; kinds missing from it decode with their
built-in decoders:

.. code-block:: python

   from ncore.data.camera_codecs import get_default_decoders, set_default_decoders

   set_default_decoders({"image": [fast, pil]})  # decoders of reads without decoders=: JPEG via fast, others via PIL
   get_default_decoders()  # {"image": [fast, pil], "video": [...]} (the built-in video decoders)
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

Video Cameras
-------------

Video is compressed in *GOPs* (groups of pictures). A *packet* holds one compressed frame; a GOP starts at a keyframe
and holds the packets following it in decode order up to the next keyframe. Decode order differs from display order
for streams with B-frames (frames referencing later frames are stored after them). The frames of a GOP are decodable
from the GOP's keyframe on, except the *leading* frames of "open" GOPs (displayed before their keyframe), which also
depend on the previous GOP.

An encoded video *clip* (:class:`EncodedVideoClip`) is a run of whole GOPs decodable on its own, together with the
frames whose images to decode from it: the GOPs of the requested frames, preceded by the previous GOP of open GOPs, with
neighbouring GOPs of frames requested together merged into one clip. Clips are the unit video decoders decode. Each
packet of a clip carries the camera frame index of its frame (its index into the camera's frame timestamps), or -1 for
*decode-only* packets (only required to decode other frames, e.g., of frames outside of the stored time range), and the
display rank of its frame (its unique position in display order within the video, also of decode-only packets); the
clip's ``wanted_frame_indices`` are the camera frame indices of the frames whose images to decode, in ascending order
(all frames of the clip, or a subset).

Decoded reads of video cameras (:meth:`~ncore.data.AnyCameraSensorProtocol.get_decoded_images`) decode each GOP of
their frames once. Single-image reads decode the GOP of the frame up to the frame; to avoid decoding the images of a
GOP repeatedly, the decoded images of recently decoded GOPs are cached per camera (:class:`VideoFrameCache`, sized by
``video_cache_gops`` of :class:`~ncore.data.v4.SequenceLoaderV4`): *sequential* single-image reads decode each GOP
once, while random single-image reads cost up to a GOP of decoding each. Prefer batch reads of the images of
contiguous frames. The cache keeps the images of each decoder apart, so create decoders once and reuse them across
reads (a new decoder per read never finds cached images). Decoded images are copies of the cached images, owned by the
caller (:class:`DecodedImage` s of numpy arrays in CPU memory, of torch tensors in GPU memory).

The built-in video decoder (``"pynvvideocodec"``, installed with the ``video`` extra, see :ref:`installation`) decodes
on the GPU (NVDEC), by default on the current CUDA device at the time of decoding (e.g., of each rank of multi-GPU
training; pass ``gpu=`` to decode on a fixed GPU), to RGB images in CPU memory (``device_output=True``: in GPU
memory, e.g., ``torch.from_dlpack(image)`` consumes them without copies, while ``image.to_numpy()`` raises
``TypeError``). CUDA can't be used in processes forked after their parent used CUDA (e.g., data loader worker
processes of a parent training on the GPU): use the ``spawn`` / ``forkserver`` start methods for such processes, or a
CPU video decoder in them (see `Decoder Plugins`_). Forked processes don't use the decoded images cached by their
parent.

How video cameras are read (decoded images, encoded video clips, component readers) is documented in
:ref:`reading_camera_images`.

Colour Conversion
~~~~~~~~~~~~~~~~~

Converting the YUV samples of a decoded video image to RGB takes three choices (see :class:`YuvToRgb`):

- the *matrix* mixing luma (Y) and chroma (U, V) into R, G and B (:class:`YuvToRgb.Matrix`: BT.709 for HD video,
  BT.601 for SD video, BT.2020 for UHD / HDR video),
- the value *range of the input samples* (:class:`YuvToRgb.Range`): "limited" range samples (luma in [16, 235], chroma
  in [16, 240], the usual range of camera video) are stretched to [0, 255], "full" range samples ([0, 255]) are not,
- the *rounding* of the results to 8-bit values (:class:`YuvToRgb.Rounding`).

Converting limited-range video as full range is a common pitfall: its black level stays at 16 (and its white level at
235), so the images look washed out. Storing videos rather than converted images defers this choice to decoding time,
so that it isn't baked into datasets.

Video cameras store the colour description *as stated by the stream* (:class:`VideoEncoding.Color`). Decoders resolve
the conversion per field with their conversion options (:class:`YuvToRgb.Options`): an override, else what the stream
states, else their fallback (by default BT.709 / limited range). For example, video streams which state their range
but not their matrix (common for camera recordings) convert with BT.709 by default:

.. code-block:: python

   from ncore.data.camera_codecs import YuvToRgb, video_decoders

   # the defaults: stream's description, BT.709 / limited range fallbacks, nearest rounding, fixed-point arithmetic
   decoder = video_decoders.create("pynvvideocodec")
   # force a conversion (e.g., of mislabelled streams, or to reproduce a pipeline: "<matrix>-<range>[-<rounding>]")
   decoder = video_decoders.create("pynvvideocodec", color=YuvToRgb.Options.forcing("bt709-full-truncate"))

Decoders producing the same YUV samples convert to identical RGB images with the reference conversions
(:meth:`YuvToRgb.yuv420` / :meth:`YuvToRgb.nv12`, with torch on the device of their inputs), on CPUs and GPUs alike.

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

Video decoders implement :class:`VideoDecoder` the same way: ``device``, ``supports`` (of a :class:`VideoEncoding`) and
``decode_clip``, decoding the wanted frames of an :class:`EncodedVideoClip` to ``[H, W, 3]`` uint8 RGB arrays, in the
order of the clip's ``wanted_frame_indices``. They are registered in :data:`video_decoders`. Codecs output images in
display order, which differs from the decode order of the packets: identify the image decoded from each packet by the
packet's display rank (e.g., passed to the codec as presentation timestamp), never by its frame index. Decode-only
packets all carry the frame index -1, which is neither unique nor in display order, and codecs reordering to display
order (e.g., NVDEC) assign the timestamps they were given in increasing order: a -1 would shift the images of the
frames following it by one frame. Images of decode-only packets are decoded, but not returned. The two protocols are
disjoint, and NCore never infers the kind of a decoder: the :class:`CameraDecoders` key a decoder is passed under
(``"image"`` / ``"video"``) states its kind.

An example CPU video decoder based on PyAV (e.g., for data loader worker processes without GPUs; not part of NCore, note
the licensing of the FFmpeg build PyAV links against in its docstring):

.. literalinclude:: ../examples/video_decoders/pyav_decoder.py
   :language: python
   :start-at: """Example CPU video decoder
