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

from typing import NamedTuple, Optional

from typing_extensions import TypedDict

from ncore.impl.common.support import Support
from ncore.impl.data.camera_codecs.image import ImageDecoder
from ncore.impl.data.camera_codecs.nvdec import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm, UndecodableError
from ncore.impl.data.camera_codecs.video import VideoDecoder, VideoEncoding


__all__ = ["CameraDecoders", "DecoderSupport", "ImageForm", "UndecodableError", "merge_decoders", "video_decoder"]


class CameraDecoders(TypedDict, total=False):
    """The decoders of camera reads, by camera kind (missing kinds: the built-in decoders)"""

    #: The decoder of images (built-in: :class:`PILImageDecoder`)
    image: ImageDecoder
    #: The decoder of videos (built-in: :class:`PyNvVideoCodecDecoder`, installed with the ``nvdec`` extra)
    video: VideoDecoder


class _BuiltinVideoDecoder(NamedTuple):
    """The built-in video decoder (None if unavailable), and its availability: why it is unavailable (without the
    ``nvdec`` extra or CUDA)"""

    decoder: Optional[VideoDecoder]
    availability: Support


@functools.lru_cache(maxsize=None)
def _builtin_video_decoder() -> _BuiltinVideoDecoder:
    """Returns the built-in video decoder, created once (also failing once: the failed import isn't retried per read)"""
    try:
        return _BuiltinVideoDecoder(PyNvVideoCodecDecoder(), Support.yes())
    except (ImportError, RuntimeError) as error:
        return _BuiltinVideoDecoder(None, Support.no(str(error)))


def video_decoder(encoding: VideoEncoding, decoders: Optional[CameraDecoders], form: ImageForm) -> VideoDecoder:
    """Returns the video decoder of ``decoders``, else the built-in one. Raises :class:`UndecodableError` without a
    decoder (the built-in one unavailable: naming why) or if the decoder doesn't decode the encoding to the form
    (naming its reason)."""
    decoder = (decoders or {}).get("video")
    if decoder is None:
        builtin = _builtin_video_decoder()
        if builtin.decoder is None:
            raise UndecodableError(
                f"No video decoder (the built-in one is unavailable: {builtin.availability.reason}): pass one as "
                "decoders={'video': ...}"
            )
        decoder = builtin.decoder
    if not (support := decoder.supports(encoding, form=form)):
        raise UndecodableError(
            f"The video decoder {decoder!r} doesn't decode {encoding} video to {form.value}: {support.reason}"
        )
    return decoder


def merge_decoders(read: Optional[CameraDecoders], sensor: Optional[CameraDecoders]) -> Optional[CameraDecoders]:
    """Returns the decoders of a read of a sensor: per kind, the read's decoder takes precedence over the sensor's"""
    if not sensor:
        return read
    return {**sensor, **(read or {})}
