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

Decoded images come in a *form* (:class:`ImageForm`), chosen per read and decoded to by the decoder:

- :attr:`ImageForm.RGB8` (the default of camera reads): RGB ``[H, W, 3]`` uint8.
- :attr:`ImageForm.NATIVE`: the decoded values without colour conversion (the form of masks and labels, which hold
  values, not colours):

  ==========================================  ===========================================
  Source                                      NATIVE array
  ==========================================  ===========================================
  JPEG, RGB PNG (the usual camera images)     ``[H, W, 3]`` uint8
  grayscale                                   ``[H, W, 1]`` uint8
  RGBA                                        ``[H, W, 4]`` uint8
  palette (e.g., masks)                       ``[H, W, 1]`` uint8 palette indices
  16-bit grayscale (e.g., depth labels)       ``[H, W, 1]`` uint16
  monochrome / 4:2:0 video                    ``[H, W, 1]`` luma (uint8; uint16 of 10 / 12-bit video)
  4:4:4 video                                 ``[H, W, 3]`` Y, U, V (uint8; uint16 of 10 / 12-bit video)
  ==========================================  ===========================================

A :class:`DecodedImage` states its :attr:`~DecodedImage.form` and the :attr:`~DecodedImage.encoding` of its source (an
:class:`ImageEncoding`, or the :class:`VideoEncoding` of a video camera: bit depth and chroma format of NATIVE video
samples), so NATIVE images describe themselves.

.. code-block:: python

   camera = loader.get_camera_sensor("camera_front")
   rgb = camera.get_image(0).to_numpy()  # [H, W, 3] uint8, read-only (cameras of all kinds)
   native = camera.get_image(0, form=ImageForm.NATIVE)  # the decoded values, e.g. [H, W, 1] of grayscale cameras
   if camera.kind is CameraKind.IMAGE:  # image cameras store encoded images
       encoded = camera.image_storage.get_encoded_image(0)  # EncodedImage: data and encoding

Encodings and Encoded Images
----------------------------

:class:`ImageEncoding` holds the codec of a camera's images (:class:`ImageEncoding.Codec`: JPEG, PNG, WebP, TIFF,
BMP), one per camera. :meth:`ImageEncoding.parse` parses codec names ignoring case and resolves the aliases ``jpg``,
``jpe`` and ``tif``. :class:`EncodedImage` holds the encoded data and its encoding, given as :class:`ImageEncoding`,
codec or codec name:

.. code-block:: python

   from ncore.data.camera_codecs import EncodedImage, ImageEncoding

   image = EncodedImage(jpeg_bytes, "jpg")  # encoding: ImageEncoding(Codec.JPEG)
   camera.image_storage.encoding  # an image camera's ImageEncoding
   camera.image_storage.get_encoded_image(0)  # also get_encoded_image_async

Camera component writers store frames from an :class:`EncodedImage` (storing the normalized codec name):

.. code-block:: python

   writer.store_image(EncodedImage(data, "jpeg"), frame_timestamps_us)  # optional: generic_data, generic_meta_data

Decoders
--------

An :class:`ImageDecoder` decodes encoded images to a form: ``supports(encoding, form=...)`` states whether it decodes
an encoding to the form, as a :class:`DecoderSupport` (true if it does, else ``DecoderSupport.no(reason)`` naming why
not, for the errors of reads), and ``decode_images(images, form=...)`` returns one array per image, in their order, in
exactly that form, as DLPack arrays (e.g., numpy arrays, torch tensors) in the memory of any device. Reads don't
convert: they return what the decoder returns. Decoders answer forms they don't decode to (also forms added in later
versions) with ``DecoderSupport.no(reason)``.

Reads without a decoder of the camera's kind, or with one not decoding the encoding to the form, raise
:class:`UndecodableError`, a ``LookupError`` naming why (catch it rather than ``LookupError``, which also covers
unknown frames and ids).

The built-in :class:`PILImageDecoder` decodes with Pillow on the CPU. Pillow is optional (the ``pillow`` extra: ``pip
install nvidia-ncore[pillow]``): without it, the decoder supports no encodings (its ``supports`` names the extra)
and reads with it raise :class:`UndecodableError` naming the extra. Its NATIVE images are ``np.asarray`` of the image
as Pillow opens it: read-only numpy arrays without copies (copy them before modifying them in place), with the values
of NCore 20.1. Pillow modes beyond the table above map as follows: bilevel images to 0 / 1, LA and CMYK images to their
bands; other modes (e.g., LAB) raise ValueError. Its RGB8 images are the NATIVE ones converted by
:class:`NativeToRgb`.

:class:`NativeToRgb` converts NATIVE image channels to RGB8, as :class:`YuvToRgb` converts video samples: RGB as it is,
grayscale repeated, gray with alpha / RGBA / RGBX without their last channel (views where it can), on numpy arrays and
torch tensors (on their device). Other images (16-bit, float, CMYK) raise ValueError: their RGB needs scaling or a
colour model. Palette indices (``[H, W, 1]``) look like gray values to it: :class:`PILImageDecoder` raises ValueError
for RGB8 reads of palette images itself (their RGB needs the palette), and custom decoders of palette images do the
same. RGB8 reads of all these images raise ValueError; read them as NATIVE.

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

Encoded images held in memory (e.g., read with ``get_encoded_image``) decode the same way:
``image.decode(decoders, form=...)`` (``EncodedImage.decode_all(images, decoders, form=...)`` for several images, in one
call of the decoder; RGB8 by default). Camera images read as RGB8; masks and labels are values, decode them in
``ImageForm.NATIVE``.

Per kind, the read's decoder takes precedence over the sensor's, which takes precedence over the built-in
:class:`PILImageDecoder`. ``set_decoders`` changes the sensor object it is called on (and the reads of all code
holding that object); for the choices of one consumer, get a sensor of its own with ``decoders=``. A decoder not
supporting the camera's encoding (or the read's form) makes reads raise UndecodableError: reads never fall back to other
decoders.

Decoded Images
--------------

:class:`DecodedImage` wraps a decoder's array ``[H, W, C]`` (:attr:`DecodedImage.shape`), in the memory of the
decoder's device:

- DLPack: ``torch.from_dlpack(image)`` (or any DLPack consumer) uses the array without copies, on its device.
- ``to_numpy()`` / ``to_pil_image()``: images in CPU memory as numpy array (read-only for the PIL decoder) / PIL image
  (requires the ``pillow`` extra, else raises :class:`~ncore.data.OptionalDependencyError`)
  (other devices: TypeError).
- ``form`` / ``encoding``: the image's :class:`ImageForm` and the encoding of its source.

numpy exports read-only arrays via DLPack from numpy 2 on, to consumers of DLPack 1.0 or newer: for other numpy
versions and consumers, :class:`DecodedImage` exports a writable copy (made once per image). numpy < 1.22 (Python 3.8) has no DLPack: use ``torch.from_numpy(image.to_numpy().copy())`` there.

Masks and Labels
----------------

Camera masks and image-encoded camera labels hold values (e.g., palette indices, class ids), not colours: they decode
with the ``"image"`` decoder to their stored values, as :attr:`ImageForm.NATIVE`.

.. code-block:: python

   masks = camera.get_masks()  # {name: DecodedImage}, e.g., [H, W, 1] palette indices
   ego = masks["ego"].to_numpy()
   mask = masks_reader.get_camera_mask("camera_front", "ego")  # MasksComponent.Reader (get_camera_masks: all)
   labels = loader.get_camera_labels("camera_front_segmentation")
   label = labels.get_label(timestamp_us).get_data()  # [H, W] / [H, W, C] of the label schema's dtype

Masks are stored encoded, as frames: ``get_encoded_masks()`` (sensors) / ``get_camera_encoded_mask(s)(...)``
(``MasksComponent.Reader``) return them as stored. ``MasksComponent.Writer.store_camera_masks`` stores arrays
encoded losslessly as PNG (bool, uint8 or uint16 masks; Pillow required, the ``pillow`` extra), and
:class:`EncodedImage` values as they are, so copies are byte-identical (palettes included):

.. code-block:: python

   writer.store_camera_masks("camera_front", {"ego": ego_mask})  # e.g., a bool [H, W] array
   writer.store_camera_masks("camera_front", masks_reader.get_camera_encoded_masks("camera_front"))  # a copy

Label reads (``get_data(decoders=...)``, ``get_labels_data``) return arrays of the decoder that decoded them, as camera
reads: numpy arrays of raw labels and CPU decoders (``PILImageDecoder``, ``PyAVDecoder``; as NCore 20.1), GPU tensors of
decoders returning them (e.g., ``PyNvVideoCodecDecoder(device_output=True)`` of labels stored as video); single-band
images as ``[H, W]``, values of the dtype of the label schema. ``np.asarray(label)`` gives numpy arrays of CPU arrays.

Writing a Custom Decoder
------------------------

A decoder returns the requested form: NATIVE the decoded values, without converting between colour models (e.g.,
palette images to colours, or dropping transparency, as OpenCV's ``imdecode`` does), and RGB8 its NATIVE image
converted by :class:`NativeToRgb` (one line). Since reads raise UndecodableError for encodings a decoder doesn't
support, a decoder for the camera images of a sequence handles masks and labels as well: delegate the images it doesn't
decode to :class:`PILImageDecoder`, the reference of the decoded values. Decoders return any sequence of their array
type (e.g., ``List[np.ndarray]``: the protocols return ``Sequence[DLPackArray]``), and :class:`NativeToRgb` returns the
array type it is given. E.g., JPEG camera images decoded on the GPU, everything else with Pillow:

.. code-block:: python

   from typing import List, Sequence

   import torch
   import torchvision.io

   from ncore.data import DLPackArray
   from ncore.data.camera_codecs import (
       DecoderSupport,
       EncodedImage,
       ImageDecoder,
       ImageEncoding,
       ImageForm,
       NativeToRgb,
       PILImageDecoder,
   )

   class GpuJpegDecoder(ImageDecoder):
       def __init__(self) -> None:
           self._pil = PILImageDecoder()

       def supports(self, encoding: ImageEncoding, *, form: ImageForm) -> DecoderSupport:
           if encoding.codec == ImageEncoding.Codec.JPEG and form in (ImageForm.NATIVE, ImageForm.RGB8):
               return DecoderSupport.yes()
           return self._pil.supports(encoding, form=form)

       def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[DLPackArray]:
           return [self._decode(image, form) for image in images]

       def _decode(self, image: EncodedImage, form: ImageForm) -> DLPackArray:
           if image.encoding.codec != ImageEncoding.Codec.JPEG:
               return self._pil.decode_images([image], form=form)[0]
           data = torch.frombuffer(bytearray(image.data), dtype=torch.uint8)
           # [C, H, W] uint8 on the GPU -> [H, W, C]
           native = torchvision.io.decode_jpeg(data, device="cuda").permute(1, 2, 0)
           return NativeToRgb.convert(native) if form is ImageForm.RGB8 else native

   camera = loader.get_camera_sensor("camera_front", decoders={"image": GpuJpegDecoder()})

.. _video_cameras:

Video Cameras
-------------

Video cameras store the video bitstream of their recording as is: H.264 / HEVC as Annex B, AV1 as OBUs, without
re-encoding (layout in :ref:`data_formats`). Their decoded reads are the ones of image cameras: RGB images ``[H, W, 3]``
uint8 by default, or their decoded YUV samples (:attr:`ImageForm.NATIVE`); their encoded reads return
:class:`EncodedVideoClip` s.

Reading
~~~~~~~

Loaders list cameras of all kinds as ``camera_ids`` and return them with
``get_camera_sensor``. ``camera.kind`` (a :class:`~ncore.data.CameraKind`, ``"image"`` or ``"video"``) tells them
apart and narrows the camera's type; ``loader.get_camera_kind(camera_id)`` returns it without opening the camera. The
encoded data of a camera is read via the storage of its kind: ``camera.video_storage``
(:class:`~ncore.data.VideoCameraStorageProtocol`) for video cameras, ``camera.image_storage`` for image cameras, None
for the other kind (see :ref:`upgrading_21`).

.. code-block:: python

   camera = loader.get_camera_sensor("camera_front")
   images = camera.get_images([0, 1, 2], decoders={"video": PyNvVideoCodecDecoder(device_output=True)})
   if camera.kind is CameraKind.VIDEO:
       camera.video_storage.encoding  # the camera's VideoEncoding
       camera.video_storage.get_encoded_video_clips([0, 1, 2])  # the clips decoding the frames

Writing
~~~~~~~

An :class:`EncodedVideo` is an encoded video stream: its encoding, codec configuration and packets in decode order,
with display ranks. :meth:`EncodedVideo.create` demuxes container files (e.g., MP4; with PyNvVideoCodec of the ``nvdec`` extra, no GPU
needed, or else PyAV of the ``pyav`` extra, also on Python 3.8: the same packets byte for byte),
:meth:`EncodedVideo.of_packets` takes the packets of an encoder or of a demuxer of your own (the codec configuration
split off the first packet, which carries it as encoders output it). The frames of the video are its packets in
display order: :meth:`EncodedVideo.with_frame_timestamps` attaches their timestamps and states which frames to store,
and ``CameraSensorComponent.VideoWriter.store_video`` stores it:

.. code-block:: python

   video = EncodedVideo.create("camera_front.mp4")
   # frame_timestamps_us: [N, 2] start / end timestamps of all N frames of the recording in display order (integers,
   # negative for frames before 0). The frames within the writer's sequence time range are stored, the others as
   # decode-only packets where needed to decode them
   video = video.with_frame_timestamps(frame_timestamps_us)
   writer.store_video(video, generic_meta_data=frame_meta_data)

   # the packets of an encoder (e.g., PyAV's): data, keyframe flag, display rank (0 to N - 1: the frame's position in
   # display order; presentation timestamps of any time base, e.g. 1/90000, rank by sorting)
   pts = [int(p.pts) for p in encoded_packets]
   rank = {timestamp: index for index, timestamp in enumerate(sorted(pts))}
   video = EncodedVideo.of_packets([VideoPacket(bytes(p), p.is_keyframe, rank[int(p.pts)]) for p in encoded_packets])

Videos read their packets when stored, one packet in memory at a time: container files and packet sources given as a
sequence or a callable per pass; one-shot iterators (e.g., generators of an encoder) only once, for one store. Container
files must stay unchanged until stored (reads raise if they changed since :meth:`EncodedVideo.create`): encoders write
each video to a path of its own. Only the
first packet is read up front (``of_packets``); the display ranks (each frame's index in display order, 0 to N - 1)
and the number of frames are checked as the packets are stored.

Frames are kept only if their start and end lie in ``keep``, a :class:`~ncore.geometry.HalfClosedInterval` (the default,
None: the sequence time range of the writer storing the video); frames straddling its bounds are decode-only.
``store_video`` raises for kept frames outside of the sequence time range (an explicit ``keep``), naming the frame.
Videos of which no frame is kept (e.g., of sequences shorter than a frame, or recordings starting after the sequence
ends) are stored as video cameras without frames, as image cameras without frames are, with a warning naming the ranges
(e.g., of timestamps in nanoseconds). Stored timestamps are uint64, as readers return them (``frames_timestamps_us``).
``generic_data`` / ``generic_meta_data`` are iterables of one entry per frame of the video in display order (aligned with
the frame timestamps; entries of decode-only frames are ignored), consumed lazily as the GOPs are stored, as the
packets: recordings don't need to fit into memory. Streams stating another colour
description than the recording's (e.g., limited range of full range samples) are stored with the right one by
overriding it with :meth:`EncodedVideo.with_color`:

.. code-block:: python

   video = EncodedVideo.create("camera_front.mp4").with_color(sample_range=VideoEncoding.Color.Range.FULL)

Video cameras store 4:2:0 video of 8, 10 or 12 bits, of one format: the :class:`VideoEncoding` must be the one its
codec configuration states (:meth:`VideoEncoding.parse`: resolution, chroma format, bit depth and colour of the SPS /
sequence header), and ``store_video`` rejects streams whose in-band parameter sets / sequence headers change the
format mid-stream (repeated identical ones are fine).

.. list-table::
   :header-rows: 1
   :widths: 28 22 25 25

   * - Stream property
     - Stored
     - NVDEC (``PyNvVideoCodecDecoder``)
     - PyAV (``PyAVDecoder``)
   * - Codecs H.264, HEVC, AV1
     - yes
     - if the GPU's NVDEC decodes the codec at the bit depth and resolution (e.g., Ampere GPUs: H.264 8-bit only;
       HEVC 8 / 10 / 12-bit; AV1 8 / 10-bit)
     - yes (FFmpeg's decoders, AV1: libdav1d)
   * - 4:2:0, 8 / 10 / 12 bits
     - yes
     - yes (above 8 bits as P016, converted to 8-bit RGB)
     - yes
   * - Monochrome, 4:2:2, 4:4:4, other bit depths
     - no (``ValueError``)
     - no (RGB8; NATIVE of monochrome / 4:4:4, see `Video Decoders`_)
     - no (RGB8; NATIVE of monochrome / 4:4:4, see `Video Decoders`_)
   * - Odd width or height (AV1 can state them)
     - no (``ValueError``: 4:2:0 chroma covers 2x2 luma samples)
     - no
     - no
   * - Open / closed GOPs, B-frames (also B-pyramids)
     - yes
     - yes
     - yes
   * - Decode-only packets (e.g., outside of the sequence time range)
     - yes, where needed to decode frames
     - yes (decoded, not returned)
     - yes
   * - AV1 film grain
     - yes
     - yes, applied as signalled (bit-exact to libdav1d's default)
     - yes
   * - AV1 hidden (forward) key frames
     - yes (one GOP: containers mark only the first packet as a key frame)
     - no: they may crash NVDEC (tested up to PyNvVideoCodec 3.0.0)
     - yes
   * - Scalable AV1 (spatial layers)
     - yes
     - no: NVDEC returns the base layer, reads raise ``RuntimeError``
     - not tested
   * - Format changes mid-stream (resolution, chroma format, bit depth)
     - no (``ValueError``: split the recording)
     - no
     - no

GOPs and Clips
~~~~~~~~~~~~~~

A *packet* holds one compressed frame; a *GOP* starts at a keyframe and holds the packets following it in decode
order up to the next keyframe. Decode order differs from display order with B-frames, and GOPs with *leading* frames
(displayed before their keyframe, "open GOPs") also depend on the previous GOP.

An :class:`EncodedVideoClip` is a run of whole GOPs decodable on its own: the GOPs of the requested frames, preceded
by the previous GOP of open GOPs. Each packet (:class:`EncodedVideoClip.Packet`, the counterpart of the writers'
:class:`VideoPacket`) carries its ``data`` and:

- its camera frame index (``frame_index``), or -1 for *decode-only* packets (needed to decode other frames, e.g., outside of the
  sequence time range);
- its *display rank* (``display_rank``): its unique position in display order, also of decode-only packets.

Video Decoders
~~~~~~~~~~~~~~

A :class:`VideoDecoder` states the encodings and forms it decodes (``supports(encoding, form=...)``) and decodes the
wanted frames of a clip (``decode_clip(clip, form=...)``) to new arrays of exactly the form, in the order of
``clip.wanted_frame_indices``: RGB8 ``[H, W, 3]`` uint8 (e.g., converted by :class:`YuvToRgb`), or NATIVE, the decoded
YUV samples (see :class:`ImageForm`). As image decoders, their ``supports`` returns a :class:`DecoderSupport` naming
why they don't decode an encoding (or a form), used in the :class:`UndecodableError` of reads.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Form
     - NVDEC (``PyNvVideoCodecDecoder``)
     - PyAV (``PyAVDecoder``)
   * - ``RGB8``
     - 4:2:0, 8 / 10 / 12 bits, of a YUV matrix
     - 4:2:0, 8 / 10 / 12 bits, of a YUV matrix
   * - ``NATIVE``
     - 4:2:0, 4:4:4 of 8 / 10 / 12 bits, and monochrome as far as the GPU's NVDEC decodes it (no GPU decodes
       monochrome HEVC; ``supports`` names why, see below)
     - monochrome, 4:2:0, 4:4:4 of 8 / 10 / 12 bits

Videos of the identity matrix (``VideoEncoding.Color.Matrix.IDENTITY``: RGB coded as YUV 4:4:4, e.g. sRGB AV1 streams)
don't decode to RGB8 (``supports`` names why): read them as NATIVE, whose 3 channels are the coded G, B, R planes.

Decoders identify the image decoded from each packet by its display rank, never by its frame index: decoders
reordering to display order assign the timestamps they were given in increasing order, which frame indices (-1) aren't.
Images of decode-only packets are decoded, but not returned. Decoders may stop once the wanted images are out (the
built-in ones do).

Without a configured video decoder, reads use the built-in video decoder: :class:`PyNvVideoCodecDecoder` where it
decodes the camera's video in the process, else :class:`PyAVDecoder` (see below). Without a decoder (or with one not
decoding the camera's video), reads raise :class:`UndecodableError` naming why (the reasons of the built-in decoders,
or the decoder's reason).

The Built-in Decoders
~~~~~~~~~~~~~~~~~~~~~

NCore has two video decoders:

- :class:`PyNvVideoCodecDecoder` decodes on the GPU with NVDEC (``pip install nvidia-ncore[nvdec]``, CUDA required):
  the fast choice on GPU machines;
- :class:`PyAVDecoder` decodes on the CPU with PyAV, i.e., FFmpeg (``pip install nvidia-ncore[pyav]``): for machines
  without NVDEC, videos NVDEC doesn't decode (see the table above), and processes forked after the parent used CUDA
  (e.g., data loader workers with the ``fork`` start method; other fork-based pools: see below).

Reads without a configured video decoder decode each video with NVDEC where it decodes it in the process (the
``nvdec`` extra installed, CUDA available, not a process forked after its parent used CUDA, the GPU decoding the
video's codec, format and size), else with PyAV (the ``pyav`` extra installed). The decoders are created on first use
in each process (also in forked data loader workers, which then decode with PyAV); both return images in CPU memory.
Install both extras to decode on GPUs where possible and on the CPU elsewhere. Configure a decoder explicitly to
always decode with it (e.g., ``PyNvVideoCodecDecoder(device_output=True)`` for images in GPU memory, or PyAV to keep
GPUs free for training):

.. code-block:: python

   camera = loader.get_camera_sensor("camera_front", decoders={"video": PyAVDecoder()})

:class:`PyNvVideoCodecDecoder` decodes on the current CUDA device (``gpu=`` for a fixed one) to RGB images in CPU
memory (``device_output=True``: GPU memory). Threads sharing it decode concurrently, in up to ``max_sessions`` NVDEC
sessions (default 8) per GPU and stream format. Processes forked after their parent used CUDA can't decode on the GPU
(the built-in decoder decodes with PyAV there): use the ``spawn`` / ``forkserver`` start methods, or
:class:`PyAVDecoder`. The forkserver imports the main module in its server process by default: if importing it
initializes CUDA (e.g., a training script using CUDA at import), the server and its workers are forked after CUDA use
again; ``multiprocessing.set_forkserver_preload([])`` before starting workers avoids it.

:class:`PyAVDecoder` decodes the clip's packets directly (no demuxer) to RGB images in CPU memory, a decoder context
per clip (threads decode concurrently). It converts RGB8 with torch on the CPU (:class:`YuvToRgb`), whose thread pool
isn't fork-safe: once the parent ran torch operations (e.g., read RGB8 images), they hang or crash in forked children
that use the thread pool. Data loader workers of torch's ``DataLoader`` work (they run one torch thread each); other
fork-based worker pools (e.g., ``multiprocessing.Pool`` with the ``fork`` start method) call
``torch.set_num_threads(1)`` in their workers (e.g., as the pool's ``initializer``), or use the ``spawn`` /
``forkserver`` start methods.

Both stop decoding once the wanted images are out, convert the wanted images only (with their ``conversion``, see
`Colour`_) and pickle (e.g., to spawned data loader workers).

PyAV and FFmpeg licences
^^^^^^^^^^^^^^^^^^^^^^^^

NCore doesn't ship PyAV or FFmpeg: the ``pyav`` extra installs PyAV from PyPI. The PyAV wheels on PyPI bundle FFmpeg
built with GPL components (x264, x265): treat them as GPL-2.0-or-later. Deployments that can't use GPL software build
PyAV against an LGPL FFmpeg (configured with ``--disable-gpl --disable-nonfree``, e.g., conda-forge's ``lgpl``
variant), as a local build (e.g., version ``19.1.0+lgpl1``). The extra requires ``av>=12`` only, so such builds satisfy
it; decoding needs FFmpeg's H.264 / HEVC decoders and libdav1d (AV1), none of which are GPL.

Colour
~~~~~~

Video cameras store the colour description their stream states (:class:`VideoEncoding.Color`: matrix and sample
range). :class:`YuvToRgb` (the ``conversion`` of the built-in decoders) converts:

- with the stated matrix / range, unstated ones as BT.709 / limited range, or with the matrix / range / rounding given;
- in fixed point (identical on CPUs and GPUs);
- from NV12 (8-bit) or P016 (10 / 12-bit, samples in the high bits) to 8-bit RGB, by the bit depth of the encoding;
- of YUV matrices only (BT.709, BT.601): the identity matrix (RGB coded as YUV) raises ValueError.

Custom video decoders convert the decoded samples of a frame of a clip with the clip's encoding:

.. code-block:: python

   rgb = YuvToRgb().convert(samples, clip.encoding)  # samples: NV12 / P016 [H * 3/2, W] torch tensor

Frame Cache
~~~~~~~~~~~

Reads decode each GOP of their frames once, and cache decoded images per camera, decoder and form in a
:class:`VideoFrameCache`, configured by :class:`VideoFrameCache.Parameters`:

- ``gops``: the capacity in GOPs (default 2, 0: no caching; about ``gops * gop_length * W * H * 3`` bytes per camera
  and decoder);
- ``mode``: which reads cache. :attr:`~VideoFrameCache.Parameters.Mode.AUTO` (the default): reads continuing the
  previous read of their thread (the next frame, or a later frame of the same GOP) are *sequential*: they also decode
  the rest of their GOP and cache, so that sequential readers decode each frame once. Other reads (backwards, jumps,
  the first read of a thread) are *random*: they decode the requested frames only, without caching.
  :attr:`~VideoFrameCache.Parameters.Mode.ALWAYS` also caches the images random reads decode. Sequential reads are
  detected per thread: thread pools reading consecutive windows of a camera on different threads read randomly
  (decoding GOPs again); read each camera's sequence on one thread (e.g., a thread per camera), or use
  ``Mode.ALWAYS`` with a cache of the GOPs the threads read at a time.

``SequenceLoaderV4(..., video_cache_parameters=...)`` applies parameters to all its video cameras, and
``set_video_frame_cache(VideoFrameCache(parameters))`` of a video camera's ``video_storage`` (of the loader's sensor,
or of the camera's component reader) changes them on a camera (dropping the images cached so far).

Consumers opening readers anew for each read keep the cache across reads by assigning one cache to the readers of a
video (``VideoFrameCache(parameters)``, ``set_video_frame_cache``): the readers then share its cached images and
decodes in flight. A cache is bound to the first video it is assigned to by its ``video_data_digest`` (also
``camera.video_storage.video_data_digest``, see
:ref:`data_formats`): readers of stores of the same video data (also other stores of it) share it, and assigning it to
a reader of another video raises ValueError:

.. code-block:: python

   caches = {}  # by the consumer's sequence and camera ids

   loader = SequenceLoaderV4(SequenceComponentGroupsReader(paths))  # opened anew for each read
   camera = loader.get_camera_sensor(camera_id)
   if camera.kind is CameraKind.VIDEO:
       camera.video_storage.set_video_frame_cache(caches.setdefault((sequence_id, camera_id), VideoFrameCache()))

Reads decode concurrently (also of the same GOP); reads of frames being decoded for the cache wait for that decode.
Custom decoders get the same clips as the built-in ones. Reuse decoder instances across reads. Reads share the cached
images: their ``to_numpy()`` arrays are read-only, and DLPack consumers (e.g., ``torch.from_dlpack(image)``) get a
private copy, made once per :class:`DecodedImage`.

Performance
~~~~~~~~~~~

Video is efficient for sequential and windowed reads: several times faster than JPEG images of a similar size, with
far fewer bytes read. A random single-frame read decodes from the start of the frame's GOP (open GOPs: from the
previous GOP) up to the frame, so its cost grows with the GOP length and with open GOPs.

Reads of several frames decode each GOP of their frames once. Readers bounding their concurrent reads (e.g., data
loaders reading batches with ``get_images_async``) split their reads by ``group_by_clip`` (of the loader's
``camera.video_storage`` by frame index, of a component reader's ``video_storage`` by timestamp): the positions of
the frames grouped by the clips that decode them, without reading video data. Reads of whole groups still decode each
GOP once, also the GOPs open GOPs decode from:

.. code-block:: python

   for group in camera.video_storage.group_by_clip(frame_indices):
       images = await camera.get_images_async([frame_indices[position] for position in group])

When re-encoding for random-access training:

- closed GOPs of about 0.5 s (e.g., 15 frames at 30 fps) keep random reads close to JPEG images of about the same
  size (e.g., encoded with x265 at the source's quality, see `Re-encoding for Random Access`_);
- hardware encoders (NVENC) encode faster, at a lower quality for the same size;
- shorter GOPs cost size for small gains.

Re-encoding for Random Access
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A GOP (group of pictures) is a keyframe and the frames following it in decode order up to the next keyframe. In a
*closed* GOP no frame references another GOP, so any frame decodes from the start of its own GOP; an *open* GOP's
leading frames (displayed before its keyframe) also reference the previous GOP. Encoders choose the GOPs: the keyframe
interval (``keyint``, ``-g``), whether GOPs may be open, and whether scene cuts insert extra keyframes. For random
access, re-encode with closed GOPs of a fixed length, e.g., 15 frames, with ffmpeg and x265:

.. code-block:: bash

   ffmpeg -i source.mp4 -map 0:v:0 -fps_mode passthrough \
       -c:v libx265 -preset medium -crf 23 -pix_fmt yuv420p \
       -x265-params keyint=15:min-keyint=15:scenecut=0:open-gop=0 \
       front_wide.mp4

- ``keyint=15:min-keyint=15:scenecut=0`` keyframes every 15 frames, no others; ``open-gop=0`` closed GOPs.
- ``-crf`` sets the quality (lower: better, larger): choose it to match the source's quality (``crf 23`` re-encoding
  typical camera recordings is about the size of the source at about 1.5 dB lower PSNR).
- ``-fps_mode passthrough`` keeps every frame with its timestamp (no frames dropped or duplicated: one packet per
  frame timestamp); ``-map 0:v:0`` takes the video stream only.
- ffmpeg keeps the source's colour description (matrix, sample range). Full-range sources (``yuvj420p``) stay full
  range only without ``-pix_fmt``, or with ``-vf scale=in_range=full:out_range=full,format=yuv420p -color_range pc``:
  check the stored :attr:`VideoEncoding.color` (sources not stating it: set ``-color_range`` and ``-colorspace``, or
  override it with :meth:`EncodedVideo.with_color`).

With NVENC (faster, larger or of lower quality at the same size), H.264 (libx264, for compatibility):

.. code-block:: bash

   ffmpeg -i source.mp4 -map 0:v:0 -fps_mode passthrough \
       -c:v hevc_nvenc -preset p5 -tune hq -rc vbr -cq 23 -b:v 0 -g 15 -bf 2 -no-scenecut 1 -pix_fmt yuv420p \
       front_wide.mp4

   ffmpeg -i source.mp4 -map 0:v:0 -fps_mode passthrough \
       -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p \
       -x264-params keyint=15:min-keyint=15:scenecut=0:open-gop=0 \
       front_wide.mp4

(NVENC's GOPs are closed by default.) Keep the result in a container storing presentation timestamps (MP4, MKV): raw
Annex B streams (``.hevc``) have none, and :meth:`EncodedVideo.create` needs them for the display order of B-frames.
Store it with the frame timestamps of the source (the packets of the re-encoded video are its frames in display order):

.. code-block:: python

   video = EncodedVideo.create("front_wide.mp4").with_frame_timestamps(frame_timestamps_us)
   writer.store_video(video)

The same ffmpeg / encoder settings apply to camera labels stored as video (bit depth, lossless coding and quantizers
aside).

On remote storage, a random frame of an image camera is one request of about the image's size; of a video camera, its
GOP from the start (open GOPs: also the previous GOP). Random-access loaders on remote storage therefore:

- read concurrently (threads, or the asynchronous API); the built-in decoders decode concurrently;
- fetch exact byte ranges: ``itar_remote_range_reads=True`` of :meth:`~ncore.data.v4.SequenceLoaderV4.open`
  (synchronous reads; the asynchronous API always does, also for video cameras: their GOPs are fetched asynchronously
  and decoded on worker threads, see :ref:`async_reads`).

.. _camera_labels_video:

Camera Labels Stored as Video
-----------------------------

Camera labels (depth, disparity, flow, normals, confidences, class / instance ids) can be stored as the samples of a
video (:attr:`~ncore.data.LabelEncoding.VIDEO_ENCODED`, layout in :ref:`data_formats`): label values map to integer *codes* of
the video's bit depth, the codes are the frames' planes, and invalid pixels are an exact validity mask beside the
video. Video coding exploits the spatial and temporal smoothness of such labels: e.g., 12-bit depth of 1280x720
cameras takes about 20 KB per frame plus its mask, a tenth or less of float16 arrays compressed losslessly, at a median
relative error of 0.2 %.

The schema's :class:`~ncore.data.VideoLabelEncoding` states the storage:

- ``mapping`` (:class:`~ncore.data.VideoLabelValueMapping`): the kind (:class:`~ncore.data.VideoLabelValueMappingKind`), bit depth
  (8, 10 or 12) and the range ``[lo, hi]`` of values (per label instance, required; identity mappings: the range of
  ids, all codes by default). Encoding raises for valid values (ids) outside of the range, unless ``clip=True`` asks
  to store them as the nearest end of the range (ids: ``lo`` / ``hi``);
- ``chroma_format`` (:class:`VideoEncoding.ChromaFormat`): the chroma format of the video, how the channels are its
  planes: single-channel labels as the luma of 4:2:0 video with constant chroma (``YUV420``, the default: decoded on the
  GPU) or of monochrome video (``MONO``: no NVDEC decodes monochrome HEVC, see below), labels of 2 or 3 channels as the
  planes of 4:4:4 video (``YUV444``);
- ``lossless``: required for class / instance ids (identity mapping; segmentation and mask labels): lossy coding changes
  ids;
- ``has_mask`` and ``fill_value``: whether labels have invalid pixels, and their value on reads (None: NaN of float
  labels, 0 of integer labels; depth converters keeping 0 for invalid depth state 0.0).

Writing
~~~~~~~

NCore doesn't encode video (encoders are GPL-licensed or patent-encumbered, as for video cameras). :class:`LabelVideoEncoder`
does everything else: it maps the label values to codes, fills invalid pixels, packs the planes, runs an encoder of your
choice on the raw frames, checks and verifies the result, and returns it as an :class:`EncodedVideo` carrying the
labels' exact valid pixels, label timestamps and schema. ``CameraLabelsComponent.VideoWriter.store_labels`` stores it.
Labels have one timestamp each (the end-of-frame timestamp of the camera frame they belong to, for association only);
the labels within the sequence time range of the writer are stored. The encoder is a function of a
:class:`LabelVideoEncoder.EncoderInput` (the raw frames, streamed, with their size, ffmpeg pixel format and bit depth,
and whether to encode losslessly) returning the encoded video, e.g., ffmpeg with x265:

.. code-block:: python

   import subprocess
   import tempfile

   import numpy as np

   from ncore.data import (
       CameraLabelDescriptor,
       LabelEncoding,
       LabelSchema,
       LabelSource,
       LabelType,
       VideoLabelValueMapping,
       VideoLabelValueMappingKind,
       VideoLabelEncoding,
   )
   from ncore.data.camera_codecs import LabelVideoEncoder
   from ncore.data.v4 import CameraLabelsComponent


   def x265(source: LabelVideoEncoder.EncoderInput) -> str:
       # a file of its own per video: the file is read again when stored and must stay unchanged until then
       path = tempfile.mkstemp(suffix=".mp4")[1]
       quality = "lossless=1" if source.lossless else "qp=4"
       ffmpeg = subprocess.Popen(
           ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", source.pixel_format,
            "-s", f"{source.width}x{source.height}", "-r", "30", "-i", "-", "-c:v", "libx265",
            "-x265-params", f"{quality}:keyint=30:min-keyint=30:scenecut=0:open-gop=0:log-level=error", path],
           stdin=subprocess.PIPE,
       )
       for frame in source.frames:  # one raw frame per label, in timestamp order
           ffmpeg.stdin.write(frame)
       ffmpeg.stdin.close()
       if ffmpeg.wait():
           raise RuntimeError("ffmpeg failed")
       return path


   # depth labels of the camera "front": 12-bit log depth of 0.25 to 256 m, invalid pixels (0 m) read as 0.0
   depth_schema = LabelSchema(
       np.dtype("float32"),
       (),
       LabelEncoding.VIDEO_ENCODED,
       video=VideoLabelEncoding(
           VideoLabelValueMapping(VideoLabelValueMappingKind.LOG, 12, lo=0.25, hi=256.0), has_mask=True, fill_value=0.0
       ),
   )
   depth_writer = store_writer.register_component_writer(  # store_writer: a SequenceComponentGroupsWriter
       CameraLabelsComponent.VideoWriter,
       "depth",
       descriptor=CameraLabelDescriptor("front", LabelType.DEPTH_RAY_M, depth_schema, LabelSource.AUTOLABEL),
   )
   # depths: [H, W] float32 arrays (or torch tensors) of the labels at timestamps_us (one per label), 0 where invalid
   video = LabelVideoEncoder(depth_schema).encode(depths, timestamps_us, x265, valid_masks=[d > 0 for d in depths])
   depth_writer.store_labels(video)

   # class ids: [H, W] integer arrays of a lossless identity schema (verified when encoded)
   class_schema = LabelSchema(
       np.dtype("uint8"),
       (),
       LabelEncoding.VIDEO_ENCODED,
       video=VideoLabelEncoding(VideoLabelValueMapping(VideoLabelValueMappingKind.IDENTITY, 8), lossless=True),
   )
   class_writer = store_writer.register_component_writer(
       CameraLabelsComponent.VideoWriter,
       "classes",
       descriptor=CameraLabelDescriptor("front", LabelType.SEGMENTATION_SEMANTIC, class_schema, LabelSource.AUTOLABEL),
   )
   class_writer.store_labels(LabelVideoEncoder(class_schema).encode(class_ids, timestamps_us, x265))

Encoders return the path of a container file (demuxed with :meth:`EncodedVideo.create`: requires the ``nvdec`` or
``pyav`` extra, no GPU; read again when stored, so each video has a file of its own), or an :class:`EncodedVideo`
(e.g., the packets of an encoder library such as PyAV's, with :meth:`EncodedVideo.of_packets`). The video must be of the schema's chroma
format (4:2:0 for ``YUV420``, monochrome for ``MONO``, 4:4:4 for ``YUV444``) and bit depth, of the labels' size, with
one packet per label; GOPs and B-frames are up to the encoder (the packets are the labels in display order).
:class:`LabelVideoEncoder` checks the values against the schema before encoding (channels, kind of dtype, values
outside of the range unless ``clip=True``) and the encoded video against the schema and the labels.
``store_labels`` raises for videos of another schema than the writer's (e.g., of another range of values: their values
would read back wrong; other channels or dtype) and for kept labels outside of the sequence time range (an explicit
``keep``). Videos of which it keeps no label are stored without labels, with a warning.

Lossless labels are verified when encoded (``verify=True``, the default): ``encode`` decodes the encoded video once
(with ``decoders``, by default the built-in decoder) and compares its codes with the codes of its input at valid
pixels, and raises on any difference (e.g., of an encoder ignoring ``lossless``). Lossy labels aren't verified. NVDEC
decodes no HEVC below 144x144 and no monochrome HEVC: the built-in decoder verifies such labels with PyAV (the ``pyav``
extra). The
verification reads the video's packets and storing reads them again: encoders of lossless labels return a container
file or an :class:`EncodedVideo` of a re-iterable packet source (a sequence, or a callable returning the packets);
videos of one-shot iterators raise (nothing is buffered), unless ``verify=False``.

Labels are streamed: ``encode`` consumes ``values`` and ``valid_masks`` lazily (e.g., generators reading labels one by
one), maps one label at a time as the encoder reads its frame, and keeps per label only its mask, compressed, and the
digest of its codes (for the verification). Neither encoding, verifying nor storing holds the labels of all
frames in memory. Encoding runs on the CPU (numpy): torch tensors given as values or masks are copied to the CPU, one
label at a time. Reads map the decoded codes to values on the decoder's device (see below).

Invalid pixels (``valid_masks``, by default the non-finite values) are filled before encoding (their codes are
arbitrary, and edges to them cost bits); the video carries the exact masks, and ``store_labels`` stores them: NCore
never changes label data. Sources with speckled
invalid pixels (e.g., thousands of small holes per frame) have large masks, up to about half of the stored bytes:
producers whose data allows it may fill small holes before writing.

:meth:`LabelVideoEncoder.encode` is the normal path. Label videos of other pipelines (e.g., pre-encoded with an encoder of
their own) get their label timestamps with :meth:`EncodedVideo.with_label_timestamps` (one per frame of the video; the
labels within the writer's sequence time range are stored, the others decode-only; ``keep`` narrows it) and their
schema and masks with :meth:`LabelVideoEncoder.attach`, which verifies lossless videos against their ``values``
(required for lossless schemas with ``verify=True``, the default; such videos need a re-iterable packet source, as for
``encode``):

.. code-block:: python

   video = EncodedVideo.create("ids.mkv").with_label_timestamps(timestamps_us)  # timestamps_us: one per frame
   video = LabelVideoEncoder(class_schema).attach(video, values=class_ids)  # values of all frames of the video
   class_writer.store_labels(video)

Encoder settings
^^^^^^^^^^^^^^^^

Tested settings of encoders (closed GOPs of 30 frames; the pixel format is the encoder input's ``pixel_format``):

.. code-block:: bash

   # x265, 12-bit 4:2:0 (recommended for depth): constant QP 4 (QP 0 for higher precision)
   ffmpeg -f rawvideo -pix_fmt yuv420p12le -s 1280x720 -r 30 -i labels.raw \
     -c:v libx265 -x265-params qp=4:keyint=30:min-keyint=30:scenecut=0:open-gop=0 labels.hevc
   # x265, lossless (class / instance ids, 8 or 12-bit)
   ffmpeg -f rawvideo -pix_fmt yuv420p -s 1280x720 -r 30 -i ids.raw \
     -c:v libx265 -x265-params lossless=1:keyint=30:min-keyint=30:scenecut=0:open-gop=0 ids.hevc
   # NVENC, 10-bit 4:2:0 (GPU: faster, less precise; NVENC encodes no 12-bit or monochrome HEVC)
   ffmpeg -f rawvideo -pix_fmt yuv420p10le -s 1280x720 -r 30 -i labels.raw \
     -c:v hevc_nvenc -profile:v main10 -rc constqp -qp 8 -g 30 -bf 0 labels.hevc

.. list-table:: Settings by label kind (quality of 1280x720 labels: synthetic data, real depth for depth)
   :header-rows: 1
   :widths: 18 30 20 32

   * - Label
     - Mapping, planes
     - Encoder
     - Quality
   * - Depth
     - log, 12-bit, YUV420, ``[0.25, 256]`` m (or the data's range)
     - x265 QP 4 (QP 0)
     - median relative error 0.2 % (0.16 %), 96 to 98 % (98 to 99 %) of pixels within 1 %
   * - Depth (fast)
     - log, 10-bit, YUV420
     - NVENC QP 8
     - 88 to 92 % of pixels within 1 %
   * - Disparity
     - linear, 12-bit, YUV420, ``[0, max]``
     - x265 QP 0
     - error p99 below 2 px (QP 4: about 3 px at object edges)
   * - Optical flow
     - linear, 12-bit, YUV444, ``[-max, max]``
     - x265 QP 4
     - endpoint error median 0.14 px, p99 1.1 px
   * - Normals
     - linear, 12-bit, YUV444, ``[-1, 1]``
     - x265 QP 4
     - angular error median 0.05 degrees, p99 0.5 degrees
   * - Confidences, probabilities
     - linear, 10-bit, YUV420, ``[0, 1]``
     - x265 QP 4
     - absolute error median 0.0004
   * - Class / instance ids
     - identity, 8 / 12-bit, YUV420
     - x265 lossless
     - exact (verified when encoded)

Reading
~~~~~~~

Label reads decode the video GOP-wise with the video decoder (frames sharing a GOP are decoded together and cached,
as for video cameras, see `Frame Cache`_) to the decoded codes (:attr:`ImageForm.NATIVE`) and map them to the label
values on the decoder's device: numpy arrays of CPU decoders and of the built-in decoder (NVDEC or PyAV, both returning
CPU memory), torch tensors only of decoders returning GPU tensors
(``PyNvVideoCodecDecoder(device_output=True)``), for ``get_data`` and ``get_labels_data`` alike (typed as
``DLPackArray``: ``np.asarray(...)`` of CPU arrays, ``torch.from_dlpack(...)`` of either). Invalid pixels are
``fill`` (default: the schema's ``fill_value``); ``fill`` applies to labels stored as video only (raw and image-encoded
labels have no invalid pixels):

.. code-block:: python

   labels = loader.get_camera_labels("depth")  # the labels' component instance name (camera_labels_ids)
   timestamps = labels.label_timestamps_us.tolist()
   depths = labels.get_labels_data(timestamps, decoders={"video": PyAVDecoder()})  # [H, W] float32 numpy arrays
   depth = np.asarray(labels.get_label(timestamps[0]).get_data(fill=0.0))  # built-in decoder: numpy
   on_gpu = labels.get_labels_data(timestamps, decoders={"video": PyNvVideoCodecDecoder(device_output=True)})  # tensors
   valid = labels.get_label(timestamps[0]).get_valid_mask()  # [H, W] bool

NVDEC decodes HEVC 4:2:0 and 4:4:4 of 8 to 12 bits on all current NVIDIA GPUs, but monochrome HEVC on none of them;
monochrome AV1 (8 / 10 bits) decodes only on Ampere GA10x, Ada and Blackwell GPUs, not on A100 or H100, and no NVDEC
decodes 12-bit or 4:4:4 AV1. Single-channel labels decoded on the GPU therefore use 4:2:0 video with constant chroma
(``YUV420``, the default); ``MONO`` labels decode on the CPU (``PyAVDecoder``).
Lossless labels (class / instance ids) use the same layout: lossless HEVC 4:2:0 (e.g., x265 ``lossless=1``) decodes on
the GPU exactly, like lossy streams, with up to 256 ids at 8 bits and 4096 ids at 12 bits. Losslessness is a property
of the encoder, which is why lossless labels are verified when they are encoded (``verify=True``); NVENC encodes lossless
HEVC of 8 or 10 bits only, so ids beyond 1024 need a 12-bit encoder such as x265.

API Reference
-------------

.. automodule:: ncore.data.camera_codecs
   :members:
