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

"""Codecs of camera images: encodings, encoded images, decoders and decoded images (guide: :ref:`camera_codecs`).

Cameras store encoded images (:class:`EncodedImage` of an :class:`ImageEncoding`). Decoded reads (images, masks,
image-encoded labels) decode them with the decoder of a :class:`CameraDecoders` dict (per read, per sensor, else the
built-in :class:`PILImageDecoder`) to their stored values [H, W, C], returned as :class:`DecodedImage` (DLPack,
``to_numpy()``, ``to_pil_image()``, ``as_rgb()``).
"""

from typing import TYPE_CHECKING, Any

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import CameraDecoders
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding


if TYPE_CHECKING:
    from ncore.impl.data.camera_codecs.pil import PILImageDecoder


def __getattr__(name: str) -> Any:
    # Imported on use: the decoder imports Pillow
    if name == "PILImageDecoder":
        from ncore.impl.data.camera_codecs.pil import PILImageDecoder

        return PILImageDecoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ImageEncoding",
    "EncodedImage",
    "ImageDecoder",
    "PILImageDecoder",
    "CameraDecoders",
    "DecodedImage",
]
