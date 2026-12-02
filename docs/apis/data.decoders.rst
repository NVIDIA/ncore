.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

``ncore.data.decoders`` Package
===============================

.. automodule:: ncore.impl.data.decoders
   :no-members:

.. automodule:: ncore.data.decoders
   :members:
   :exclude-members: DLPackArray, PacketTag, DECODE_ONLY_TAG

Video Cameras
-------------

Video cameras (:class:`~ncore.data.v4.CameraVideoSensorComponent`) are read through the camera APIs as other cameras
(``frame_encoding == "video"``): :meth:`~ncore.data.CameraSensorProtocol.get_frame_image` and its variants decode
frames with the given, the default (:func:`set_default_video_decoder`), or the built-in video decoder
(``pynvvideocodec``, installed with the ``video`` extra, see :ref:`installation`). Frames are decoded GOP-wise, and the
frames of recently decoded GOPs are cached per camera, so that sequential reads decode each GOP once and batch reads
(:meth:`~ncore.data.CameraSensorProtocol.get_frame_image_arrays`) decode each GOP of their frames once.

Encoded access is through clips (:meth:`~ncore.data.CameraSensorProtocol.get_frame_clips`, picklable), e.g., to read
clips in data loader worker processes and decode them in a process with a GPU, with a decoder returning frames in GPU
memory:

.. code-block:: python

   decoder = ncore.data.decoders.create_video_decoder("pynvvideocodec", device_output=True)
   for clip in camera.get_frame_clips(frame_indices):
       for frame_index, image in decoder.decode(clip).items():
           ...  # [H, W, 3] uint8 torch tensor on the GPU (converted on the GPU)

Colour Conversion
~~~~~~~~~~~~~~~~~

.. automodule:: ncore.impl.data.yuv
   :no-members:

Video cameras store the colour description *as stated by the stream* (:class:`ColorInfo`), nothing is assumed when
storing videos. Decoders resolve the conversion per field with their :class:`ColorConversion` options: an override,
else what the stream states, else their fallback (by default BT.709 / limited range). For example, video streams which
state their range but not their matrix (common for camera recordings) convert with BT.709 by default:

.. code-block:: python

   # the defaults: stream's description, BT.709 / limited range fallbacks, nearest rounding, fixed-point arithmetic
   decoder = ncore.data.decoders.create_video_decoder("pynvvideocodec")
   # force a conversion (e.g., of mislabelled streams, or to reproduce a pipeline: "<matrix>-<range>[-<rounding>]")
   decoder = ncore.data.decoders.create_video_decoder(
       "pynvvideocodec", color=ncore.data.decoders.ColorConversion.of("bt709-full-truncate")
   )

Decoders producing the same YUV samples convert to identical RGB images with the reference conversions
(:func:`yuv420_to_rgb` / :func:`nv12_to_rgb`), on CPUs and GPUs alike.

Decoder Plugins
---------------

Decoders are plain classes implementing :class:`ImageDecoder` or :class:`VideoDecoder`, configured by their
constructor options, and optionally registered by name. An example CPU video decoder based on PyAV (e.g., for data
loader worker processes without GPUs; not part of NCore, see its notes on FFmpeg licensing):

.. literalinclude:: ../examples/video_decoders/pyav_decoder.py
   :language: python
   :start-at: from __future__ import annotations

Types
-----

.. autodata:: ncore.data.decoders.DLPackArray
   :no-value:

   A decoded image of shape ``[H, W, C]``: any array implementing the DLPack protocol (``__dlpack__`` /
   ``__dlpack_device__``), e.g., a numpy array, or a GPU array of the decoding device.

.. autodata:: ncore.data.decoders.PacketTag
   :no-value:

   Tag of a packet of an encoded video clip, which video decoders pass through to the frame they decode from it: the
   frame index of the camera frame, or :data:`DECODE_ONLY_TAG` for packets only required to decode other frames.

.. autodata:: ncore.data.decoders.DECODE_ONLY_TAG
   :no-value:

   Tag of packets only required to decode other frames (not frames of the camera).
