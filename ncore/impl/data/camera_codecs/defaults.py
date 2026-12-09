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

"""The decoders of camera images by camera kind (:class:`CameraDecoders`), and the process-wide default decoders (see
:mod:`ncore.data.camera_codecs` for their documentation)"""

from __future__ import annotations

import threading

from typing import Dict, List, Literal, Mapping, Optional, Sequence, Union, cast, overload

from typing_extensions import TypedDict

from ncore.impl.data.camera_codecs.image import ImageDecoder, ImageEncoding, image_decoders
from ncore.impl.data.camera_codecs.registry import DecoderRegistry
from ncore.impl.data.camera_codecs.video import VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoDecoder, video_decoders


class CameraDecoders(TypedDict, total=False):
    """The decoders of the images of cameras, by camera kind: for each kind, a list of decoders tried in order (the
    first decoder supporting the encoding of a camera's images decodes them).

    One value configures the decoders of cameras of all kinds: a camera uses the decoders of its kind and ignores the
    others. A kind missing from the decoders of a read decodes with the default decoders of the kind (see
    :func:`set_default_decoders`).
    """

    #: The decoders of the images of image cameras
    image: Sequence[ImageDecoder]
    #: The decoders of the videos of video cameras
    video: Sequence[VideoDecoder]


#: The camera kinds of the decoders (the keys of CameraDecoders)
_Kind = Literal["image", "video"]

#: The registries of the decoder types of the camera kinds, providing their built-in decoders
_REGISTRIES: Dict[
    str, Union[DecoderRegistry[ImageDecoder, ImageEncoding], DecoderRegistry[VideoDecoder, VideoEncoding]]
] = {"image": image_decoders, "video": video_decoders}

#: The configured default decoders (None: the built-in default decoders), see set_default_decoders()
_default_decoders: Optional[CameraDecoders] = None
_default_lock = threading.Lock()


def _validated(decoders: Mapping[str, object]) -> Dict[str, List[object]]:
    """Returns the decoders by camera kind (copied lists); raises ValueError for unknown kinds and TypeError for values
    that aren't lists of decoders (e.g., a single decoder)"""
    validated: Dict[str, List[object]] = {}
    for kind, kind_decoders in decoders.items():
        if kind not in _REGISTRIES:
            raise ValueError(
                f"Unknown camera kind {kind!r} of decoders (camera kinds: {', '.join(map(repr, _REGISTRIES))})"
            )
        if isinstance(kind_decoders, (str, bytes)) or not isinstance(kind_decoders, Sequence):
            raise TypeError(f"The {kind!r} decoders are a list of decoders (tried in order), got {kind_decoders!r}")
        validated[kind] = list(kind_decoders)
    return validated


def set_default_decoders(decoders: Optional[CameraDecoders]) -> None:
    """Sets the process-wide default decoders of reads (None: the built-in default decoders).

    Reads without decoders decode with the default decoders, reads with decoders missing a camera kind with the
    default decoders of the kind. A kind missing from the default decoders decodes with its built-in decoders (images:
    the PIL decoder; videos: the PyNvVideoCodec decoder, if installed), e.g., ``set_default_decoders({"image": [...]})``
    keeps the built-in video decoders.

    Raises ValueError for unknown camera kinds, and TypeError for decoders of a kind that aren't a list.
    """
    global _default_decoders
    configured = cast(CameraDecoders, _validated(decoders)) if decoders is not None else None
    with _default_lock:
        _default_decoders = configured


def get_default_decoders() -> CameraDecoders:
    """Returns the process-wide default decoders of reads (see :func:`set_default_decoders`): the decoders of each
    camera kind (the built-in decoders of kinds not configured), as a new dict of new lists.

    Without the optional built-in video decoder (PyNvVideoCodec, the ``video`` extra) installed, the video list is
    empty: reads of video cameras with the default decoders raise LookupError naming how to install it, while passing
    the returned empty list back (e.g., ``decoders=get_default_decoders()``) raises the plain LookupError of an empty
    list of decoders.
    """
    return cast(CameraDecoders, {kind: list(_decoders_for(None, cast(_Kind, kind))) for kind in _REGISTRIES})


@overload
def _decoders_for(decoders: Optional[CameraDecoders], kind: Literal["image"]) -> Sequence[ImageDecoder]: ...


@overload
def _decoders_for(decoders: Optional[CameraDecoders], kind: Literal["video"]) -> Sequence[VideoDecoder]: ...


def _decoders_for(
    decoders: Optional[CameraDecoders], kind: _Kind
) -> Union[Sequence[ImageDecoder], Sequence[VideoDecoder]]:
    """Returns the decoders of a camera kind to decode the images of a read with (passed to
    :meth:`DecoderRegistry.resolve`): the read's decoders of the kind, else the default decoders of the kind, else the
    built-in decoders of the kind. Decoders of other kinds are ignored.

    Raises ValueError for unknown camera kinds, and TypeError for decoders of a kind that aren't a list.
    """
    if decoders is not None:
        given = _validated(decoders)
        if kind in given:
            # (validated as a list; its decoders are of the kind of their key, as typed by CameraDecoders)
            return cast(Union[List[ImageDecoder], List[VideoDecoder]], given[kind])
    with _default_lock:
        default = _default_decoders
    if default is not None and kind in default:
        # (the decoders of the kind of their key, as typed by CameraDecoders)
        return cast(Union[List[ImageDecoder], List[VideoDecoder]], list(default[kind]))
    return _REGISTRIES[kind]._builtin_decoders()
