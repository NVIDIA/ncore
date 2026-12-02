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

"""Pluggable decoders of camera frame data.

Decoders are *instances* carrying their own options (e.g., an output resolution, a decoding device). Camera frame
reads (:meth:`~ncore.data.CameraSensorProtocol.get_frame_image` and its variants) decode with

1. the decoder passed to the call (``decoder=``), else
2. the process-wide default decoder (:func:`set_default_image_decoder`), else
3. the built-in default decoder (:class:`PILImageDecoder` for images).

Decoders return decoded images as arrays of shape ``[H, W, C]`` implementing the DLPack protocol (``__dlpack__`` /
``__dlpack_device__``, e.g., numpy arrays for decoders on the CPU, or GPU arrays), so that no array library beyond
numpy is required, and GPU-decoded images can be consumed without copies, e.g., via ``torch.from_dlpack()``. Camera
frame reads returning PIL images / numpy arrays require decoders on the CPU.

Decoder types are registered by name with :func:`register_image_decoder` (out-of-tree decoders register on import of
their module) and created with their options with :func:`create_image_decoder`.
"""

from __future__ import annotations

import collections
import importlib
import threading

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, Union

import numpy as np
import PIL.Image as PILImage

from typing_extensions import runtime_checkable

from ncore.impl.data.types import EncodedImageData
from ncore.impl.data.video import ColorInfo, EncodedVideoClip, PacketTag, VideoEncoding
from ncore.impl.data.yuv import Rounding, YuvMatrix, YuvRange, YuvToRgb
from ncore.impl.data.yuv import resolve as resolve_yuv_to_rgb


#: A decoded image of shape ``[H, W, C]``: any array implementing the DLPack protocol (``__dlpack__`` /
#: ``__dlpack_device__``), e.g., a numpy array, or a GPU array of the decoding device
DLPackArray = Any


@dataclass(frozen=True)
class DecodeDevice:
    """The device a decoder runs on and returns its decoded images on"""

    kind: Literal["cpu", "cuda"]
    index: int = 0

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"

    def __str__(self) -> str:
        return "cpu" if self.is_cpu else f"{self.kind}:{self.index}"


#: The CPU decoding device
CPU_DEVICE = DecodeDevice("cpu")


@dataclass(frozen=True)
class ImageEncoding:
    """The encoding of the images of a camera (constant per camera)"""

    #: Image format (as stored with the frames, e.g., "jpeg", "png")
    format: str


@runtime_checkable
class ImageDecoder(Protocol):
    """A decoder of encoded images"""

    @property
    def device(self) -> DecodeDevice:
        """The device the decoder runs on and returns its decoded images on"""
        ...

    def supports(self, encoding: ImageEncoding) -> bool:
        """Signals if the decoder decodes images of the given encoding"""
        ...

    def decode(self, data: EncodedImageData) -> DLPackArray:
        """Decodes an image to an array of shape ``[H, W, C]``"""
        ...

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[DLPackArray]:
        """Decodes multiple images (decoders may decode batches more efficiently than single images)"""
        ...


class PILImageDecoder:
    """Decodes images with PIL on the CPU (the default image decoder)"""

    @property
    def device(self) -> DecodeDevice:
        return CPU_DEVICE

    def supports(self, encoding: ImageEncoding) -> bool:
        PILImage.init()
        return encoding.format.upper() in PILImage.OPEN

    def decode_image(self, data: EncodedImageData) -> PILImage.Image:
        """Decodes an image to a PIL image (avoids converting the decoded array back to a PIL image)"""
        return data.get_decoded_image()

    def decode(self, data: EncodedImageData) -> np.ndarray:
        return np.asarray(self.decode_image(data))

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[np.ndarray]:
        return [self.decode(d) for d in data]


_IMAGE_DECODER_FACTORIES: Dict[str, Callable[..., ImageDecoder]] = {}
_default_image_decoder: Optional[ImageDecoder] = None
_lock = threading.Lock()


def register_image_decoder(name: str, factory: Callable[..., ImageDecoder]) -> None:
    """Registers an image decoder type by name (raises ValueError for names registered to another factory).

    The factory creates decoder instances from the decoder's options (see :func:`create_image_decoder`), e.g., the
    decoder class itself.
    """
    with _lock:
        existing = _IMAGE_DECODER_FACTORIES.get(name)
        if existing is not None and existing is not factory:
            raise ValueError(f"Image decoder {name!r} is already registered to {existing!r}")
        _IMAGE_DECODER_FACTORIES[name] = factory


def create_image_decoder(name: str, **options: Any) -> ImageDecoder:
    """Creates an image decoder of a registered type with the given options (raises KeyError for unknown types)"""
    with _lock:
        factory = _IMAGE_DECODER_FACTORIES.get(name)
        if factory is None:
            raise KeyError(f"Unknown image decoder {name!r}, registered: {sorted(_IMAGE_DECODER_FACTORIES)}")
    return factory(**options)


def set_default_image_decoder(decoder: Optional[ImageDecoder]) -> None:
    """Sets the process-wide default image decoder (None: restores the built-in :class:`PILImageDecoder`)"""
    global _default_image_decoder
    _default_image_decoder = decoder


_BUILTIN_IMAGE_DECODER = PILImageDecoder()


def resolve_image_decoder(encoding: ImageEncoding, decoder: Optional[ImageDecoder] = None) -> ImageDecoder:
    """The decoder to decode images of the given encoding with: the given decoder, else the default decoder (raises
    LookupError if it doesn't support the encoding)"""
    resolved = decoder if decoder is not None else _default_image_decoder
    if resolved is None:
        resolved = _BUILTIN_IMAGE_DECODER
    if not resolved.supports(encoding):
        raise LookupError(f"Image decoder {resolved!r} doesn't support image format {encoding.format!r}")
    return resolved


def to_pil_image(decoder: ImageDecoder, data: EncodedImageData) -> PILImage.Image:
    """Decodes an image to a PIL image with a CPU decoder"""
    if isinstance(decoder, PILImageDecoder):
        return decoder.decode_image(data)
    return PILImage.fromarray(to_numpy(decoder.decode(data)))


def to_numpy(array: DLPackArray) -> np.ndarray:
    """A decoded CPU image as numpy array (without copies if possible)"""
    if isinstance(array, np.ndarray):
        return array
    return np.from_dlpack(array) if _has_dlpack() else np.asarray(array)


def _has_dlpack() -> bool:
    # numpy < 1.22 (python 3.8) has no np.from_dlpack()
    return hasattr(np, "from_dlpack")


register_image_decoder("pil", PILImageDecoder)


# --------------------------------------------------------------------------------------------------------------------
# Video decoders
# --------------------------------------------------------------------------------------------------------------------


@runtime_checkable
class VideoDecoder(Protocol):
    """A decoder of video clips (see :class:`~ncore.impl.data.video.EncodedVideoClip`)"""

    @property
    def device(self) -> DecodeDevice:
        """The device the decoder runs on and returns its decoded images on"""
        ...

    def supports(self, encoding: VideoEncoding) -> bool:
        """Signals if the decoder decodes videos of the given encoding"""
        ...

    def decode(self, clip: EncodedVideoClip) -> Dict[PacketTag, DLPackArray]:
        """Decodes the wanted frames of a clip to RGB images of shape ``[H, W, 3]``, keyed by the tags of their packets
        (exactly the clip's wanted tags)"""
        ...


_VIDEO_DECODER_FACTORIES: Dict[str, Callable[..., VideoDecoder]] = {}
_default_video_decoder: Optional[VideoDecoder] = None


def register_video_decoder(name: str, factory: Callable[..., VideoDecoder]) -> None:
    """Registers a video decoder type by name (raises ValueError for names registered to another factory)"""
    with _lock:
        existing = _VIDEO_DECODER_FACTORIES.get(name)
        if existing is not None and existing is not factory:
            raise ValueError(f"Video decoder {name!r} is already registered to {existing!r}")
        _VIDEO_DECODER_FACTORIES[name] = factory


#: Built-in video decoders of optional dependencies: name -> module registering the decoder (imported on first use)
_BUILTIN_VIDEO_DECODER_MODULES: Dict[str, str] = {"pynvvideocodec": "ncore.impl.data.decoders_nvc"}


def create_video_decoder(name: str, **options: Any) -> VideoDecoder:
    """Creates a video decoder of a registered type with the given options (raises KeyError for unknown types, and
    for built-in decoders of optional dependencies which are not installed)"""
    if name not in _VIDEO_DECODER_FACTORIES and (module := _BUILTIN_VIDEO_DECODER_MODULES.get(name)) is not None:
        try:
            # (an optional dependency: imported dynamically, the core library doesn't depend on it)
            importlib.import_module(module)
        except ImportError as error:
            raise KeyError(
                f"The built-in video decoder {name!r} is not installed: pip install nvidia-ncore[video] ({error})"
            ) from error
    with _lock:
        factory = _VIDEO_DECODER_FACTORIES.get(name)
        if factory is None:
            raise KeyError(f"Unknown video decoder {name!r}, registered: {sorted(_VIDEO_DECODER_FACTORIES)}")
    return factory(**options)


def set_default_video_decoder(decoder: Optional[VideoDecoder]) -> None:
    """Sets the process-wide default video decoder (None: restores the built-in default, see
    :func:`resolve_video_decoder`)"""
    global _default_video_decoder
    _default_video_decoder = decoder


_builtin_video_decoder_instance: Optional[VideoDecoder] = None


def _builtin_video_decoder() -> Optional[VideoDecoder]:
    """The built-in default video decoder (PyNvVideoCodec on the first GPU, decoding to the CPU), if installed (the
    optional ``video`` extra of the package)"""
    global _builtin_video_decoder_instance
    if _builtin_video_decoder_instance is None:
        try:
            _builtin_video_decoder_instance = create_video_decoder("pynvvideocodec")
        except KeyError:
            return None
    return _builtin_video_decoder_instance


def resolve_video_decoder(encoding: VideoEncoding, decoder: Optional[VideoDecoder] = None) -> VideoDecoder:
    """The decoder to decode videos of the given encoding with: the given decoder, else the default decoder, else the
    built-in PyNvVideoCodec decoder if installed (raises LookupError if none is available / supports the encoding)"""
    resolved = decoder if decoder is not None else _default_video_decoder
    if resolved is None:
        resolved = _builtin_video_decoder()
    if resolved is None:
        raise LookupError(
            "No video decoder available: install the built-in GPU video decoder (pip install nvidia-ncore[video]), or "
            "configure a video decoder (decoder=..., ncore.data.decoders.set_default_video_decoder())"
        )
    if not resolved.supports(encoding):
        raise LookupError(f"Video decoder {resolved!r} doesn't support {encoding.codec.value} video")
    return resolved


class ClipSource(Protocol):
    """Source of the clips decoding frames of a video (e.g., a video camera component reader)"""

    def get_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

    def gop_of_frame(self, frame_index: int) -> int: ...

    def frames_of_gop(self, gop: int) -> Sequence[int]: ...


class VideoFrameDecoder:
    """Decodes frames of a video GOP-wise: frames sharing GOPs are decoded together, and decoded frames of recently
    decoded GOPs are cached (per decoder), so that sequential reads decode each GOP once.

    Reads continuing sequentially (frames of the GOP of the previous read, or of the next GOP) decode all remaining
    frames of their GOP at once (decoders decode them anyway, to reach the frame); random reads decode the requested
    frames only. The cache holds the decoded frames of up to ``max_cached_gops`` GOPs (0: no caching), e.g., about
    ``max_cached_gops * gop_length * width * height * 3`` bytes of RGB frames.
    """

    def __init__(self, source: ClipSource, max_cached_gops: int = 2) -> None:
        self._source = source
        self._max_cached_gops = max_cached_gops
        # (decoder id, GOP) -> (decoder, decoded frames of the GOP), least recently used first (the entries reference
        # their decoder, so that its id can't be reused by another decoder while the entry is cached)
        self._cache: "collections.OrderedDict[Tuple[int, int], Tuple[VideoDecoder, Dict[int, DLPackArray]]]" = (
            collections.OrderedDict()
        )
        # GOP of the previous read, per decoder id (detects sequential reads)
        self._previous_gop: Dict[int, int] = {}
        self._lock = threading.Lock()

    def _cached(self, decoder: VideoDecoder, gop: int) -> Optional[Dict[int, DLPackArray]]:
        entry = self._cache.get((id(decoder), gop))
        if entry is None or entry[0] is not decoder:
            return None
        self._cache.move_to_end((id(decoder), gop))
        return entry[1]

    def decode(self, frame_indices: Sequence[int], decoder: VideoDecoder) -> Dict[int, DLPackArray]:
        """Decodes frames (by frame index), returning them in the order requested"""
        decoded: Dict[int, DLPackArray] = {}
        missing: List[int] = []
        with self._lock:
            for frame_index in frame_indices:
                gop_frames = self._cached(decoder, self._source.gop_of_frame(frame_index))
                if gop_frames is not None and frame_index in gop_frames:
                    decoded[frame_index] = gop_frames[frame_index]
                else:
                    missing.append(frame_index)
            previous_gop = self._previous_gop.get(id(decoder))
            if frame_indices:
                self._previous_gop[id(decoder)] = self._source.gop_of_frame(frame_indices[-1])

        if missing:
            requested = set(missing)
            if self._max_cached_gops > 0 and previous_gop is not None:
                for gop in {self._source.gop_of_frame(f) for f in missing}:
                    if gop in (previous_gop, previous_gop + 1):
                        with self._lock:
                            cached = self._cached(decoder, gop) or {}
                        requested.update(f for f in self._source.frames_of_gop(gop) if f not in cached)

            for clip in self._source.get_clips(sorted(requested)):
                frames = decoder.decode(clip)
                _check_decoded(decoder, clip, frames)
                with self._lock:
                    for tag, image in frames.items():
                        decoded.setdefault(int(tag), image)
                        if self._max_cached_gops > 0:
                            key = (id(decoder), self._source.gop_of_frame(int(tag)))
                            entry = self._cache.get(key)
                            if entry is None or entry[0] is not decoder:
                                entry = self._cache[key] = (decoder, {})
                            entry[1][int(tag)] = image
                            self._cache.move_to_end(key)
                    while len(self._cache) > self._max_cached_gops:
                        self._cache.popitem(last=False)

        return {frame_index: decoded[frame_index] for frame_index in frame_indices}


def _check_decoded(decoder: VideoDecoder, clip: EncodedVideoClip, frames: Dict[PacketTag, DLPackArray]) -> None:
    """Raises RuntimeError if a decoder didn't return exactly the wanted frames of a clip"""
    if missing := clip.wanted - frames.keys():
        raise RuntimeError(
            f"Video decoder {type(decoder).__name__} is missing the wanted frames {sorted(missing)} of a clip"
        )
    if unexpected := frames.keys() - clip.wanted:
        raise RuntimeError(
            f"Video decoder {type(decoder).__name__} returned unexpected frames {sorted(unexpected)} of a clip"
        )


#: A decoder of camera frames: an image decoder (cameras with image frames) or a video decoder (video cameras)
FrameDecoder = Union[ImageDecoder, VideoDecoder]


def is_video_decoder(decoder: FrameDecoder) -> bool:
    """Signals if a decoder of camera frames is a video decoder (image decoders decode batches of images, see
    :meth:`ImageDecoder.decode_batch`)"""
    return not callable(getattr(decoder, "decode_batch", None))


def require_cpu_device(decoder: FrameDecoder) -> None:
    """Raises TypeError for decoders not decoding to the CPU (for reads returning PIL images / numpy arrays)"""
    if not decoder.device.is_cpu:
        raise TypeError(
            f"Decoder {decoder!r} decodes on {decoder.device}, but PIL images / numpy arrays require a CPU decoder "
            "(decode the encoded frame data / clips with the decoder directly instead)"
        )


# --------------------------------------------------------------------------------------------------------------------
# Colour conversion options of video decoders
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColorConversion:
    """YUV to RGB conversion options of video decoders (see :mod:`ncore.impl.data.yuv`).

    Per field, the conversion uses the override, else what the stream states, else the fallback (None: streams not
    stating the field fail to decode). The defaults (limited range, BT.709) are the H.264 / HEVC default range and
    the usual matrix of HD video.
    """

    fallback_matrix: Optional[YuvMatrix] = YuvMatrix.BT709
    fallback_range: Optional[YuvRange] = YuvRange.LIMITED
    #: Forces the matrix / range (e.g., for streams known to mislabel themselves)
    override_matrix: Optional[YuvMatrix] = None
    override_range: Optional[YuvRange] = None
    rounding: Rounding = Rounding.NEAREST
    #: Fixed-point (default: identical on CPUs and GPUs) or floating-point (reference) arithmetic
    arithmetic: Literal["fixed", "float"] = "fixed"

    @staticmethod
    def of(conversion: Union[str, YuvToRgb]) -> ColorConversion:
        """Options forcing a conversion (e.g., ``"bt709-limited"``), whatever the stream states"""
        if isinstance(conversion, str):
            conversion = YuvToRgb.parse(conversion)
        return ColorConversion(
            override_matrix=conversion.matrix, override_range=conversion.input_range, rounding=conversion.rounding
        )

    def resolve(self, color: ColorInfo) -> YuvToRgb:
        """The conversion of a stream's colour description"""
        return resolve_yuv_to_rgb(
            color,
            fallback_matrix=self.fallback_matrix,
            fallback_range=self.fallback_range,
            override_matrix=self.override_matrix,
            override_range=self.override_range,
            rounding=self.rounding,
        )
