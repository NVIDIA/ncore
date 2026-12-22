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

"""Whether decoders decode an encoding, the forms of decoded images, and the error of reads they don't decode
(documented in :mod:`ncore.data.camera_codecs`; exported by :mod:`ncore.impl.data.camera_codecs.decoders`). A leaf
module: the decoder protocols' modules import it, and the decoder resolution imports them."""

from __future__ import annotations

import enum

from ncore.impl.common.support import Support


class ImageForm(str, enum.Enum):
    """The form of decoded images (values as stored): what reads return and decoders decode to"""

    #: RGB [H, W, 3] uint8 (the default of camera reads): converted by the decoder from the decoded values (images:
    #: :class:`NativeToRgb`; videos: :class:`YuvToRgb`)
    RGB8 = "rgb8"
    #: The decoded values without colour conversion (the form of masks and labels: their stored values). Images: the
    #: channels of the image format as the decoder returns them, [H, W, C] (e.g., gray, RGB, RGBA, 16-bit, palette
    #: indices). Videos: the YUV samples at the stream's bit depth (uint8 of 8-bit video, uint16 of 10 / 12-bit video),
    #: monochrome and 4:2:0 video as their luma [H, W, 1] (full resolution, the subsampled chroma of 4:2:0 video
    #: dropped), 4:4:4 video as [H, W, 3] (Y, U, V)
    NATIVE = "native"


class UndecodableError(LookupError):
    """Raised by decoded reads without a decoder of the camera's kind, or with one not supporting the encoding of the
    read images / video (its message names why). A LookupError, as the errors of reads of unknown frames or ids."""


class DecoderSupport(Support):
    """Whether a decoder decodes an encoding (the result of ``supports(encoding)`` of
    :class:`~ncore.data.camera_codecs.ImageDecoder` / :class:`~ncore.data.camera_codecs.VideoDecoder`), and why not:
    true if it does, so ``if decoder.supports(encoding):`` checks it. Reads with decoders not supporting the encoding
    raise :class:`UndecodableError` naming the reason.

    ``DecoderSupport.yes()`` / ``DecoderSupport.no(reason)`` create them (the reason is required); ``supported`` and
    ``reason`` are their fields.
    """
