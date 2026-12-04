# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Codecs of camera frame data: encodings, encoded data, and pluggable decoders.

Decoders are *instances* carrying their own options (e.g., an output resolution, a decoding device). Camera frame
reads (:meth:`~ncore.data.CameraSensorProtocol.get_frame_image` and its variants) decode with

1. the decoder passed to the call (``decoder=``), else
2. the process-wide default decoder of the frame type (``image_decoders.set_default(...)``), else
3. the built-in decoder of the frame type (``"pil"`` for images, ``"pynvvideocodec"`` for videos if installed).

Decoders return decoded images as arrays of shape ``[H, W, C]`` in the memory of their device
(:class:`~ncore.data.Device`), referenced as :class:`~ncore.data.DLPackArray`: e.g., numpy arrays of decoders on the
CPU, or GPU arrays of GPU decoders, consumable without copies, e.g., via ``torch.from_dlpack()``. Camera frame reads
return PIL images / numpy arrays, so they require decoders on the CPU; decoders of other devices decode the encoded
frame data directly.

Decoders signal the encodings they decode (:meth:`ImageDecoder.supports`): images are described by their
:class:`ImageEncoding`, of an :class:`ImageEncoding.Codec` (e.g., ``ImageEncoding.Codec.JPEG``; image format names
parse with :meth:`ImageEncoding.parse`, ignoring case and aliases such as "jpg"). Supporting further image codecs is
an update of NCore. Videos are described by their :class:`VideoEncoding` (codec, resolution, chroma format, bit depth
and the colour description the stream states), and decoded from :class:`EncodedVideoClip` s; video decoders convert
their YUV frames to RGB with the reference conversions of :class:`YuvToRgb`.

Decoder types are registered by name in the :class:`DecoderRegistry` of their frame type (:data:`image_decoders`, :data:`video_decoders`, e.g.,
by out-of-tree decoders on import of their module), and created with their options:

.. code-block:: python

   from ncore.data.frame_codecs import image_decoders

   image_decoders.register("my-decoder", MyImageDecoder)
   image_decoders.set_default(image_decoders.create("my-decoder", device_index=0))
"""

from ncore.impl.data.frame_codecs.image import EncodedImageData, ImageDecoder, ImageEncoding, image_decoders
from ncore.impl.data.frame_codecs.registry import DecoderRegistry
from ncore.impl.data.frame_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.frame_codecs.video_frames import VideoDecoder, VideoFrameCache, video_decoders
from ncore.impl.data.frame_codecs.yuv import YuvToRgb


__all__ = [
    "DecoderRegistry",
    # image encodings / data / decoders
    "ImageEncoding",
    "EncodedImageData",
    "ImageDecoder",
    "image_decoders",
    # video encodings / clips / decoders
    "VideoEncoding",
    "EncodedVideoClip",
    "VideoDecoder",
    "video_decoders",
    "VideoFrameCache",
    # YUV to RGB conversions of video frames
    "YuvToRgb",
]
