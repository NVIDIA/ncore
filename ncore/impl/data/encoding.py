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

"""Compressed binary encodings of JSON documents (record indices of indexed tar archives, compressed consolidated zarr
metadata)"""

from __future__ import annotations

import io
import lzma
import zlib

from typing import NamedTuple, Optional, cast

import cbor2

from ncore.impl.data.json_types import JsonDocument


class EncodedDocument(NamedTuple):
    """An encoded document"""

    data: bytes  #: The encoding
    decoded_size: int  #: Size of the decompressed (CBOR) encoding in bytes


def encode_cbor_xz(document: JsonDocument) -> EncodedDocument:
    """Encodes a document as CBOR + LZMA (xz container format)"""
    with io.BytesIO() as buffer:
        with lzma.open(buffer, "wb", format=lzma.FORMAT_XZ) as lzma_file:
            cbor2.dump(document, lzma_file)
            decoded_size = lzma_file.tell()
        return EncodedDocument(buffer.getvalue(), decoded_size)


class DecompressedSizeError(ValueError):
    """Decoding exceeds the maximum decompressed size"""


def decode_cbor_xz(data: bytes, max_size: Optional[int] = None) -> JsonDocument:
    """Decodes a CBOR + LZMA (xz container format) encoded document. Raises ValueError for invalid encodings: data that
    isn't a single complete xz stream of a CBOR document, or that decompresses to more than `max_size` bytes (if not
    None, checked while decompressing: decompression bombs don't allocate more)."""
    decompressor = lzma.LZMADecompressor()
    try:
        decompressed = decompressor.decompress(data, -1 if max_size is None else max_size + 1)
    except lzma.LZMAError as error:
        raise ValueError(f"Not an xz stream: {error}") from error
    if max_size is not None and len(decompressed) > max_size:
        raise DecompressedSizeError(f"Decompressed size exceeds the maximum of {max_size} bytes")
    if not decompressor.eof:
        raise ValueError("Truncated xz stream")
    if decompressor.unused_data:
        raise ValueError(f"{len(decompressor.unused_data)} bytes of trailing data after the xz stream")
    try:
        return _document(cbor2.loads(decompressed))
    except cbor2.CBORDecodeError as error:
        raise ValueError(f"Not a CBOR document: {error}") from error


def encode_cbor_zlib(document: JsonDocument) -> bytes:
    """Encodes a document as CBOR + zlib (decodes several times faster than CBOR + LZMA)"""
    return zlib.compress(cbor2.dumps(document), 9)


def decode_cbor_zlib(data: bytes) -> JsonDocument:
    """Decodes a CBOR + zlib encoded document"""
    return _document(cbor2.loads(zlib.decompress(data)))


def _document(value: object) -> JsonDocument:
    if not isinstance(value, dict):
        raise ValueError(f"Not an encoded JSON document: {type(value).__name__}")
    return cast(JsonDocument, value)
