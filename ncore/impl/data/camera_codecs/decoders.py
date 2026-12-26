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

import os
import threading

from typing import List, Optional, Sequence, Tuple, Type

from typing_extensions import TypedDict

from ncore.impl.common.optional_deps import TORCH
from ncore.impl.common.support import Support
from ncore.impl.data.camera_codecs.cuda import FORK_GUARD
from ncore.impl.data.camera_codecs.image import ImageDecoder
from ncore.impl.data.camera_codecs.nvdec import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm, UndecodableError
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding
from ncore.impl.data.types import DLPackArray


__all__ = ["CameraDecoders", "DecoderSupport", "ImageForm", "UndecodableError", "merge_decoders", "video_decoder"]


class CameraDecoders(TypedDict, total=False):
    """The decoders of camera reads, by camera kind (missing kinds: the built-in decoders)"""

    #: The decoder of images (built-in: :class:`PILImageDecoder`)
    image: ImageDecoder
    #: The decoder of videos (built-in: :class:`PyNvVideoCodecDecoder` where it decodes the video in the process, else
    #: :class:`PyAVDecoder`; installed with the ``nvdec`` / ``pyav`` extras)
    video: VideoDecoder


class _BuiltinVideoDecoder(VideoDecoder):
    """The built-in video decoder: decodes each video with :class:`PyNvVideoCodecDecoder` (NVDEC) where it decodes it
    in this process (the ``nvdec`` extra, CUDA, not a process forked after its parent used CUDA, a GPU decoding the
    video's codec, format and size), else with :class:`PyAVDecoder` (the ``pyav`` extra). The decoders are created
    on first use in each process (also in forked processes), and the choice is made per encoding and form: a camera's
    video decodes with one decoder per process. Both return images in CPU memory (numpy arrays)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid: Optional[int] = None
        self._inherited: List[Tuple[Optional[VideoDecoder], Optional[VideoDecoder]]] = []
        self._nvdec: Optional[VideoDecoder] = None
        self._nvdec_availability = Support.no("not created")
        self._pyav: Optional[VideoDecoder] = None
        self._pyav_availability = Support.no("not created")

    def __repr__(self) -> str:
        return "<the built-in video decoder>"

    def reset(self) -> None:
        """Forgets the decoders of the process (e.g., in tests mocking the optional dependencies): the next read creates
        them anew"""
        with self._lock:
            self._pid = None

    def __reduce__(self) -> str:
        # (pickles as the process's built-in decoder)
        return "BUILTIN_VIDEO_DECODER"

    def _decoders(self) -> Tuple[Tuple[Optional[VideoDecoder], Support], Tuple[Optional[VideoDecoder], Support]]:
        """The NVDEC and PyAV decoders of this process (None if unavailable) with their availability, created once per
        process (also failing once: failed imports aren't retried per read)"""
        with self._lock:
            if self._pid != os.getpid():
                if self._pid is not None:
                    # Decoders of the parent process (forked): never released here (releasing NVDEC sessions of
                    # the parent in a forked process crashes), nor used
                    self._inherited.append((self._nvdec, self._pyav))
                self._nvdec, self._nvdec_availability = _BuiltinVideoDecoder._create_nvdec()
                self._pyav, self._pyav_availability = _BuiltinVideoDecoder._create(PyAVDecoder)
                self._pid = os.getpid()
            return (self._nvdec, self._nvdec_availability), (self._pyav, self._pyav_availability)

    @staticmethod
    def _create_nvdec() -> Tuple[Optional[VideoDecoder], Support]:
        """The NVDEC decoder of this process, unavailable in processes forked after their parent used CUDA (without
        touching CUDA there)"""
        if TORCH.available() and FORK_GUARD.is_forked():
            return None, Support.no(FORK_GUARD.FORKED_REASON)
        return _BuiltinVideoDecoder._create(PyNvVideoCodecDecoder)

    @staticmethod
    def _create(decoder_type: Type[VideoDecoder]) -> Tuple[Optional[VideoDecoder], Support]:
        try:
            return decoder_type(), Support.yes()
        except (ImportError, RuntimeError) as error:
            return None, Support.no(str(error))

    def availability(self) -> Support:
        """Whether a video decoder is available in this process, else why not (the reasons of both)"""
        (nvdec, nvdec_availability), (pyav, pyav_availability) = self._decoders()
        if nvdec is not None or pyav is not None:
            return Support.yes()
        return Support.no(f"{nvdec_availability.reason}; {pyav_availability.reason}")

    def _decoder(self, encoding: VideoEncoding, form: ImageForm) -> Tuple[Optional[VideoDecoder], DecoderSupport]:
        """The decoder of videos of the encoding in the form (None if neither decodes them), and why not"""
        reasons = []
        for name, (decoder, availability) in zip(("NVDEC", "PyAV"), self._decoders()):
            if decoder is None:
                reasons.append(f"{name}: {availability.reason}")
            elif support := decoder.supports(encoding, form=form):
                return decoder, support
            else:
                reasons.append(f"{name}: {support.reason}")
        return None, DecoderSupport.no("; ".join(reasons))

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether NVDEC or PyAV decode videos of the encoding to the form in this process, else why not"""
        return self._decoder(encoding, form)[1]

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> Sequence[DLPackArray]:
        """Decodes the wanted frames of a clip with the decoder of its encoding (see :meth:`VideoDecoder.decode_clip`)"""
        decoder, support = self._decoder(clip.encoding, form)
        if decoder is None:
            raise ValueError(
                f"The built-in video decoder doesn't decode {clip.encoding} video to {form.value}: {support.reason}"
            )
        return decoder.decode_clip(clip, form=form)


#: The built-in video decoder of the process (see :class:`_BuiltinVideoDecoder`)
BUILTIN_VIDEO_DECODER = _BuiltinVideoDecoder()


def video_decoder(encoding: VideoEncoding, decoders: Optional[CameraDecoders], form: ImageForm) -> VideoDecoder:
    """Returns the video decoder of ``decoders``, else the built-in one. Raises :class:`UndecodableError` without a
    decoder (the built-in one unavailable: naming why) or if the decoder doesn't decode the encoding to the form
    (naming its reason)."""
    decoder = (decoders or {}).get("video")
    if decoder is None:
        if not (availability := BUILTIN_VIDEO_DECODER.availability()):
            raise UndecodableError(
                f"No video decoder (the built-in one is unavailable: {availability.reason}): install "
                "nvidia-ncore[pyav] (CPU) or nvidia-ncore[nvdec] (NVIDIA GPUs), or pass one as decoders={'video': ...}"
            )
        decoder = BUILTIN_VIDEO_DECODER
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
