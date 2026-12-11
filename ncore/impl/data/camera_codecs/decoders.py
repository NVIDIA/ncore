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

"""The decoders of camera reads (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import functools

from typing import NamedTuple, Optional, cast

from typing_extensions import TypedDict

from ncore.impl.data.camera_codecs.image import ImageDecoder
from ncore.impl.data.camera_codecs.nvdec import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.video import VideoDecoder, VideoEncoding


class CameraDecoders(TypedDict, total=False):
    """The decoders of camera reads, by camera kind (missing kinds: the built-in decoders)"""

    #: The decoder of images (built-in: :class:`PILImageDecoder`)
    image: ImageDecoder
    #: The decoder of videos (built-in: :class:`PyNvVideoCodecDecoder`, installed with the ``nvdec`` extra)
    video: VideoDecoder


class _BuiltinVideoDecoder(NamedTuple):
    """The built-in video decoder, or why it is unavailable (without the ``nvdec`` extra or CUDA)"""

    decoder: Optional[VideoDecoder]
    unavailable_reason: str = ""


@functools.lru_cache(maxsize=None)
def _builtin_video_decoder() -> _BuiltinVideoDecoder:
    """Returns the built-in video decoder, created once (also failing once: the failed import isn't retried per read)"""
    try:
        return _BuiltinVideoDecoder(PyNvVideoCodecDecoder())
    except (ImportError, RuntimeError) as error:
        return _BuiltinVideoDecoder(None, str(error))


def video_decoder(encoding: VideoEncoding, decoders: Optional[CameraDecoders]) -> VideoDecoder:
    """Returns the video decoder of ``decoders``, else the built-in one. Raises LookupError if it doesn't support the
    encoding (or if there is none, see :func:`undecodable_reason`)."""
    if (reason := undecodable_reason(encoding, decoders)) is not None:
        raise LookupError(reason)
    return cast(VideoDecoder, (decoders or {}).get("video") or _builtin_video_decoder().decoder)


def undecodable_reason(encoding: VideoEncoding, decoders: Optional[CameraDecoders]) -> Optional[str]:
    """Returns why videos of an encoding can't be decoded with the video decoder of ``decoders`` (else the built-in
    one), None if they can"""
    decoder = (decoders or {}).get("video")
    if decoder is None:
        builtin = _builtin_video_decoder()
        if builtin.decoder is None:
            return f"No video decoder ({builtin.unavailable_reason}): pass one as decoders={{'video': ...}}"
        decoder = builtin.decoder
    if decoder.supports(encoding):
        return None
    # unsupported_reason() is an optional refinement of the error (see VideoDecoder): the protocol requires supports()
    # and decode_clip() only, so decoders without it get a generic error
    unsupported_reason = getattr(decoder, "unsupported_reason", None)
    reason = unsupported_reason(encoding) if unsupported_reason is not None else None
    return f"The video decoder {decoder!r} doesn't support {encoding} video" + (f": {reason}" if reason else "")


def merge_decoders(read: Optional[CameraDecoders], sensor: Optional[CameraDecoders]) -> Optional[CameraDecoders]:
    """Returns the decoders of a read of a sensor: per kind, the read's decoder takes precedence over the sensor's"""
    if not sensor:
        return read
    return {**sensor, **(read or {})}
