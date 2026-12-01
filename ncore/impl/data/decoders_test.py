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

from __future__ import annotations

import asyncio
import inspect
import io
import unittest

from typing import Any, List, Sequence

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data import decoders
from ncore.impl.data.compat import AsyncCameraSensorProtocol, CameraSensorProtocol
from ncore.impl.data.decoders import CPU_DEVICE, DecodeDevice, ImageDecoder, ImageEncoding, PILImageDecoder
from ncore.impl.data.types import EncodedImageData


def _png(value: int, size=(6, 4)) -> bytes:
    with io.BytesIO() as buffer:
        PILImage.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(buffer, format="png")
        return buffer.getvalue()


class _MarkerDecoder:
    """Decodes every image to a constant marker image, recording its calls"""

    def __init__(self, marker: int = 7, device: DecodeDevice = CPU_DEVICE) -> None:
        self.marker = marker
        self._device = device
        self.calls: List[str] = []

    @property
    def device(self) -> DecodeDevice:
        return self._device

    def supports(self, encoding: ImageEncoding) -> bool:
        return encoding.format == "png"

    def decode(self, data: EncodedImageData) -> Any:
        self.calls.append("decode")
        return np.full((2, 3, 3), self.marker, dtype=np.uint8)

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[Any]:
        self.calls.append(f"decode_batch:{len(data)}")
        return [np.full((2, 3, 3), self.marker, dtype=np.uint8) for _ in data]


class _Camera(AsyncCameraSensorProtocol):
    """Minimal camera implementing only the encoded frame access (all decoded access from the protocol defaults)"""

    def __init__(self, frames: List[bytes]) -> None:
        self._frames = frames

    class _Handle:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def get_data(self) -> EncodedImageData:
            return EncodedImageData(self._data, "png")

        async def get_data_async(self) -> EncodedImageData:
            return self.get_data()

    def get_frame_handle(self, frame_index: int) -> Any:
        return self._Handle(self._frames[frame_index])


class TestImageDecoderRegistry(unittest.TestCase):
    def tearDown(self) -> None:
        decoders.set_default_image_decoder(None)

    def test_register_rejects_duplicate_names(self) -> None:
        decoders.register_image_decoder("test-marker-duplicate", _MarkerDecoder)
        # (re-registering the same factory is fine, e.g., on module reloads)
        decoders.register_image_decoder("test-marker-duplicate", _MarkerDecoder)
        with self.assertRaisesRegex(ValueError, "test-marker-duplicate"):
            decoders.register_image_decoder("test-marker-duplicate", PILImageDecoder)

    def test_create_registered_decoder_with_options(self) -> None:
        decoders.register_image_decoder("test-marker-create", _MarkerDecoder)
        decoder = decoders.create_image_decoder("test-marker-create", marker=3)
        assert isinstance(decoder, _MarkerDecoder)
        self.assertEqual(decoder.marker, 3)
        with self.assertRaisesRegex(KeyError, "unknown-decoder"):
            decoders.create_image_decoder("unknown-decoder")

    def test_pil_is_registered_and_the_default(self) -> None:
        self.assertIsInstance(decoders.create_image_decoder("pil"), PILImageDecoder)
        self.assertIsInstance(decoders.resolve_image_decoder(ImageEncoding("png")), PILImageDecoder)
        self.assertIsInstance(PILImageDecoder(), ImageDecoder)

    def test_resolution_order(self) -> None:
        default, explicit = _MarkerDecoder(1), _MarkerDecoder(2)
        decoders.set_default_image_decoder(default)
        self.assertIs(decoders.resolve_image_decoder(ImageEncoding("png")), default)
        self.assertIs(decoders.resolve_image_decoder(ImageEncoding("png"), explicit), explicit)
        decoders.set_default_image_decoder(None)
        self.assertIsInstance(decoders.resolve_image_decoder(ImageEncoding("png")), PILImageDecoder)

    def test_unsupported_encoding_raises_lookup_error(self) -> None:
        with self.assertRaisesRegex(LookupError, "'webp-not-really'"):
            decoders.resolve_image_decoder(ImageEncoding("webp-not-really"))
        with self.assertRaisesRegex(LookupError, "'jpeg'"):
            decoders.resolve_image_decoder(ImageEncoding("jpeg"), _MarkerDecoder())

    def test_pil_decoder_decodes_to_hwc_uint8(self) -> None:
        array = PILImageDecoder().decode(EncodedImageData(_png(9), "png"))
        np.testing.assert_array_equal(np.asarray(array), np.full((4, 6, 3), 9, dtype=np.uint8))


class TestCameraDecodedFrameAccess(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = _Camera([_png(10), _png(20), _png(30)])

    def tearDown(self) -> None:
        decoders.set_default_image_decoder(None)

    def test_frame_encoding_defaults_to_image(self) -> None:
        self.assertEqual(self.camera.frame_encoding, "image")

    def test_default_decoding_is_unchanged(self) -> None:
        image = self.camera.get_frame_image(1)
        self.assertIsInstance(image, PILImage.Image)
        np.testing.assert_array_equal(np.asarray(image), np.full((4, 6, 3), 20, dtype=np.uint8))
        np.testing.assert_array_equal(self.camera.get_frame_image_array(2), np.full((4, 6, 3), 30, dtype=np.uint8))

    def test_configured_default_decoder_is_used(self) -> None:
        decoders.set_default_image_decoder(marker := _MarkerDecoder(7))
        np.testing.assert_array_equal(self.camera.get_frame_image_array(0), np.full((2, 3, 3), 7, dtype=np.uint8))
        np.testing.assert_array_equal(np.asarray(self.camera.get_frame_image(0)), np.full((2, 3, 3), 7, dtype=np.uint8))
        self.assertEqual(marker.calls, ["decode", "decode"])

    def test_explicit_decoder_overrides_default(self) -> None:
        decoders.set_default_image_decoder(_MarkerDecoder(7))
        np.testing.assert_array_equal(
            self.camera.get_frame_image_array(0, decoder=_MarkerDecoder(5)), np.full((2, 3, 3), 5, dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            self.camera.get_frame_image_array(0, decoder=PILImageDecoder()), np.full((4, 6, 3), 10, dtype=np.uint8)
        )

    def test_batch_access_decodes_one_batch(self) -> None:
        images = self.camera.get_frame_images([2, 0])
        self.assertEqual([np.asarray(i)[0, 0, 0] for i in images], [30, 10])
        arrays = self.camera.get_frame_image_arrays([1, 2], decoder=(marker := _MarkerDecoder(4)))
        self.assertEqual(len(arrays), 2)
        np.testing.assert_array_equal(arrays[1], np.full((2, 3, 3), 4, dtype=np.uint8))
        self.assertEqual(marker.calls, ["decode_batch:2"])

    def test_async_access_matches_sync(self) -> None:
        async def run() -> Any:
            return (
                await self.camera.get_frame_image_async(1),
                await self.camera.get_frame_image_array_async(1),
                await self.camera.get_frame_images_async([0, 2]),
                await self.camera.get_frame_image_arrays_async([0, 2], decoder=_MarkerDecoder(6)),
            )

        image, array, images, arrays = asyncio.run(run())
        np.testing.assert_array_equal(np.asarray(image), np.asarray(self.camera.get_frame_image(1)))
        np.testing.assert_array_equal(array, self.camera.get_frame_image_array(1))
        self.assertEqual([np.asarray(i)[0, 0, 0] for i in images], [10, 30])
        np.testing.assert_array_equal(arrays[0], np.full((2, 3, 3), 6, dtype=np.uint8))

    def test_gpu_decoder_rejected_for_cpu_outputs(self) -> None:
        gpu_decoder = _MarkerDecoder(device=DecodeDevice("cuda", 0))
        for call in (
            lambda: self.camera.get_frame_image(0, decoder=gpu_decoder),
            lambda: self.camera.get_frame_image_array(0, decoder=gpu_decoder),
            lambda: self.camera.get_frame_image_arrays([0], decoder=gpu_decoder),
        ):
            with self.assertRaisesRegex(TypeError, "CPU"):
                call()
        self.assertEqual(gpu_decoder.calls, [])

    def test_decoded_access_takes_a_keyword_only_decoder(self) -> None:
        for name in ("get_frame_image", "get_frame_image_array", "get_frame_images", "get_frame_image_arrays"):
            parameter = inspect.signature(getattr(CameraSensorProtocol, name)).parameters["decoder"]
            self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY, name)
            self.assertIsNone(parameter.default, name)


if __name__ == "__main__":
    unittest.main()
