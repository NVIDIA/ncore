.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

``ncore.data.frame_codecs`` Package
===================================

.. automodule:: ncore.data.frame_codecs
   :members:

Camera Sensor Types
-------------------

Cameras store their frames either as individual encoded images (*image-based* cameras, e.g., JPEG / PNG frames, see
:class:`~ncore.data.CameraSensorProtocol`) or as the compressed video of the camera's recording (*video* cameras, H.264
/ HEVC / AV1, see :class:`~ncore.data.VideoCameraSensorProtocol` and :ref:`data_formats`). The two types are separate
camera sensors (:attr:`~ncore.data.SequenceLoaderProtocol.camera_ids` /
:attr:`~ncore.data.SequenceLoaderProtocol.video_camera_ids`), each with its own decoders (:class:`ImageDecoder` /
:class:`VideoDecoder`) and its own encoded data (:class:`EncodedImageData` per frame / :class:`EncodedVideoClip` per
run of GOPs).

They meet in :class:`~ncore.data.CameraSensorFramesProtocol`, the common API of camera sensors of all types
(:meth:`~ncore.data.SequenceLoaderProtocol.get_camera_sensor_frames`): their model, masks, and their frames decoded to
RGB images in CPU memory, with the default decoder of the camera's type (``image_decoders.set_default(...)`` /
``video_decoders.set_default(...)``, e.g., set per data loader worker process):

* :meth:`~ncore.data.CameraSensorFramesProtocol.get_frame_image` / ``get_frame_image_array`` decode a single frame,
* :meth:`~ncore.data.CameraSensorFramesProtocol.get_frame_images` / ``get_frame_image_arrays`` decode multiple frames as
  one batch.

**Read contiguous frames together.** Batch reads are the most efficient access for runs of contiguous frames, for both
camera types: image decoders can decode the images of a batch together (e.g., batched decoding on accelerators), and
video decoders decode each GOP of the batch's frames once. Per-frame reads of video cameras decode the GOP of the frame
up to the frame, i.e., frames of a GOP read one by one would be decoded repeatedly; to compensate, the frames of
recently decoded GOPs are cached per camera, so that *sequential* per-frame reads decode each GOP once, while random
per-frame reads cost up to a GOP of decoding each.

The built-in video decoder (``pynvvideocodec``, installed with the ``video`` extra, see :ref:`installation`) decodes on
the GPU (NVDEC), by default on the current CUDA device at the time of decoding (e.g., of each rank of multi-GPU
training; pass ``gpu=`` to decode on a fixed GPU). CUDA can't be used in processes forked after their parent used CUDA
(e.g., data loader worker processes of a parent training on the GPU): use the ``spawn`` / ``forkserver`` start methods
for such processes, or a CPU video decoder in them (see `Decoder Plugins`_). Forked processes don't use the decoded
frames cached by their parent.

Reads return new arrays, which callers may modify in place (e.g., augmentations), for both camera types.

Reading video cameras without the compat layer, their component readers
(:class:`~ncore.data.v4.VideoCameraSensorComponent.Reader`) read decoded frames by end-of-frame timestamp, as the
readers of image-based cameras (``get_frame_image`` / ``get_frame_image_array`` / ``get_frame_image_arrays``;
``get_frame_index`` maps timestamps to frame indices), decoding GOP-wise and caching (:class:`VideoFrameCache`).

Video Clips
-----------

Video is compressed in *GOPs* (groups of pictures): a GOP starts at a keyframe and holds the *packets* (one compressed
frame each) following it in decode order up to the next keyframe. Frames of a GOP are decodable from the GOP's
keyframe on, except the *leading* frames of "open" GOPs (displayed before their keyframe, e.g., B-frames), which also
depend on the previous GOP.

An encoded video *clip* (:class:`EncodedVideoClip`) is the unit video decoders decode: the run of consecutive GOPs
decoding a set of frames on its own (the frames' GOPs, preceded by the previous GOP of open GOPs, with neighbouring
GOPs of the frames requested together merged into one clip), and the frames to decode from it. Each packet carries the
frame index of its camera frame, which decoders pass through to the frame they decode from it; packets with a
negative frame index are only required to decode other frames.

Encoded access is through clips (:meth:`~ncore.data.VideoCameraSensorProtocol.get_frame_clips`, picklable), e.g., to
read clips in data loader worker processes and decode them in a process with a GPU, with a decoder returning frames in
GPU memory:

.. code-block:: python

   decoder = ncore.data.frame_codecs.video_decoders.create("pynvvideocodec", device_output=True)
   for clip in camera.get_frame_clips(frame_indices):
       for frame_index, image in decoder.decode(clip).items():
           ...  # [H, W, 3] uint8 torch tensor on the GPU (converted on the GPU)

Colour Conversion
~~~~~~~~~~~~~~~~~

Converting the YUV samples of a video frame to RGB takes three choices (see :class:`YuvToRgb`):

- the *matrix* mixing luma (Y) and chroma (U, V) into R, G and B (:class:`YuvToRgb.Matrix`: BT.709 for HD video,
  BT.601 for SD video, BT.2020 for UHD / HDR video),
- the value *range of the input samples* (:class:`YuvToRgb.Range`): "limited" range samples (luma in [16, 235], chroma
  in [16, 240], the usual range of camera video) are stretched to [0, 255], "full" range samples ([0, 255]) are not,
- the *rounding* of the results to 8-bit values (:class:`YuvToRgb.Rounding`).

Converting limited-range video as full range is a common pitfall: its black level stays at 16 (and its white level at
235), i.e., the images look washed out. Storing videos rather than converted images defers this choice to decoding
time, so that it isn't baked into datasets.

Video cameras store the colour description *as stated by the stream* (:class:`VideoEncoding.Color`). Decoders resolve
the conversion per field with their conversion options (:class:`YuvToRgb.Options`): an override, else what the stream states, else
their fallback (by default BT.709 / limited range). For example, video streams which state their range but not their
matrix (common for camera recordings) convert with BT.709 by default:

.. code-block:: python

   from ncore.data.frame_codecs import YuvToRgb, video_decoders

   # the defaults: stream's description, BT.709 / limited range fallbacks, nearest rounding, fixed-point arithmetic
   decoder = video_decoders.create("pynvvideocodec")
   # force a conversion (e.g., of mislabelled streams, or to reproduce a pipeline: "<matrix>-<range>[-<rounding>]")
   decoder = video_decoders.create("pynvvideocodec", color=YuvToRgb.Options.forcing("bt709-full-truncate"))

Decoders producing the same YUV samples convert to identical RGB images with the reference conversions
(:meth:`YuvToRgb.yuv420` / :meth:`YuvToRgb.nv12`, with torch on the device of their inputs), on CPUs and GPUs alike.

Decoder Plugins
---------------

Decoders are plain classes implementing :class:`ImageDecoder` or :class:`VideoDecoder`, configured by their
constructor options, and optionally registered by name. An example CPU video decoder based on PyAV (e.g., for data
loader worker processes without GPUs; not part of NCore, see its notes on FFmpeg licensing):

.. literalinclude:: ../examples/video_decoders/pyav_decoder.py
   :language: python
   :start-at: from __future__ import annotations
