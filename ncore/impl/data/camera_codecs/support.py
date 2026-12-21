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

"""Whether decoders decode an encoding, and the error of reads they don't decode (documented in
:mod:`ncore.data.camera_codecs`; exported by :mod:`ncore.impl.data.camera_codecs.decoders`). A leaf module: the
decoder protocols' modules import it, and the decoder resolution imports them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


class UndecodableError(LookupError):
    """Raised by decoded reads without a decoder of the camera's kind, or with one not supporting the encoding of the
    read images / video (its message names why). A LookupError, as raised by reads of NCore 20.x in these cases."""


@dataclass(frozen=True)
class DecoderSupport:
    """Whether a decoder decodes an encoding (the result of ``supports(encoding)`` of
    :class:`~ncore.data.camera_codecs.ImageDecoder` / :class:`~ncore.data.camera_codecs.VideoDecoder`), and why not:
    true if it does, so ``if decoder.supports(encoding):`` checks it. Reads with decoders not supporting the encoding
    raise :class:`UndecodableError` naming the reason."""

    #: Whether the decoder decodes the encoding
    supported: bool
    #: Why it doesn't (required if not supported, None if supported)
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.supported and not self.reason:
            raise ValueError("Decoders not supporting an encoding state the reason")
        if self.supported and self.reason is not None:
            raise ValueError(f"Decoders supporting an encoding state no reason, got {self.reason!r}")

    @staticmethod
    def yes() -> DecoderSupport:
        """The decoder decodes the encoding"""
        return DecoderSupport(True)

    @staticmethod
    def no(reason: str) -> DecoderSupport:
        """The decoder doesn't decode the encoding, for a reason (named by the errors of reads)"""
        return DecoderSupport(False, reason)

    def __bool__(self) -> bool:
        return self.supported
