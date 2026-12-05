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

from typing import List, Sequence, Tuple

import numpy as np
import PIL.Image as PILImage

from ncore.impl.data.compat import AsyncCameraSensorProtocol, CameraSensorFramesProtocol, CameraSensorProtocol
from ncore.impl.data.frame_codecs.image import (
    EncodedImageData,
    ImageDecoder,
    ImageEncoding,
    PILImageDecoder,
    image_decoders,
)
from ncore.impl.data.frame_codecs.registry import DecoderRegistry
from ncore.impl.data.types import CPU_DEVICE, Device, DLPackArray


ImageCodec = ImageEncoding.Codec


def _png(value: int, size=(6, 4)) -> bytes:
    with io.BytesIO() as buffer:
        PILImage.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(buffer, format="png")
        return buffer.getvalue()


class _MarkerDecoder:
    """Decodes every image to a constant marker image, recording its calls"""

    def __init__(self, marker: int = 7, device: Device = CPU_DEVICE) -> None:
        self.marker = marker
        self._device = device
        self.calls: List[str] = []

    @property
    def device(self) -> Device:
        return self._device

    def supports(self, encoding: ImageEncoding) -> bool:
        return encoding.codec is ImageCodec.PNG

    def decode(self, data: EncodedImageData) -> DLPackArray:
        self.calls.append("decode")
        return np.full((2, 3, 3), self.marker, dtype=np.uint8)

    def decode_batch(self, data: Sequence[EncodedImageData]) -> List[DLPackArray]:
        self.calls.append(f"decode_batch:{len(data)}")
        return [np.full((2, 3, 3), self.marker, dtype=np.uint8) for _ in data]


class _Camera(AsyncCameraSensorProtocol):
    """Minimal camera implementing only the encoded frame access (all decoded access from the protocol defaults)"""

    def __init__(self, frames: List[bytes], image_format: str = "png") -> None:
        self._frames = frames
        self._image_format = image_format

    class _Handle:
        def __init__(self, data: bytes, image_format: str) -> None:
            self._data = data
            self._image_format = image_format

        def get_data(self) -> EncodedImageData:
            return EncodedImageData(self._data, self._image_format)

        async def get_data_async(self) -> EncodedImageData:
            return self.get_data()

    def get_frame_handle(self, frame_index: int) -> "_Camera._Handle":
        return self._Handle(self._frames[frame_index], self._image_format)


class TestImageDecoderRegistry(unittest.TestCase):
    def tearDown(self) -> None:
        image_decoders.set_default(None)

    def test_register_rejects_duplicate_names(self) -> None:
        image_decoders.register("test-marker-duplicate", _MarkerDecoder)
        # (re-registering the same factory is fine, e.g., on module reloads)
        image_decoders.register("test-marker-duplicate", _MarkerDecoder)
        with self.assertRaisesRegex(ValueError, "test-marker-duplicate"):
            image_decoders.register("test-marker-duplicate", PILImageDecoder)

    def test_create_registered_decoder_with_options(self) -> None:
        image_decoders.register("test-marker-create", _MarkerDecoder)
        decoder = image_decoders.create("test-marker-create", marker=3)
        assert isinstance(decoder, _MarkerDecoder)
        self.assertEqual(decoder.marker, 3)
        with self.assertRaisesRegex(KeyError, "unknown-decoder"):
            image_decoders.create("unknown-decoder")

    def test_pil_is_registered_and_the_default(self) -> None:
        self.assertIsInstance(image_decoders.create("pil"), PILImageDecoder)
        self.assertIsInstance(image_decoders.resolve(ImageEncoding(ImageCodec.PNG)), PILImageDecoder)
        self.assertIsInstance(PILImageDecoder(), ImageDecoder)
        self.assertIn("pil", image_decoders.names)

    def test_resolution_order(self) -> None:
        default, explicit = _MarkerDecoder(1), _MarkerDecoder(2)
        image_decoders.set_default(default)
        self.assertIs(image_decoders.resolve(ImageEncoding(ImageCodec.PNG)), default)
        self.assertIs(image_decoders.resolve(ImageEncoding(ImageCodec.PNG), explicit), explicit)
        image_decoders.set_default(None)
        self.assertIsInstance(image_decoders.resolve(ImageEncoding(ImageCodec.PNG)), PILImageDecoder)

    def test_unsupported_encoding_raises_lookup_error(self) -> None:
        with self.assertRaisesRegex(LookupError, "jpeg images"):
            image_decoders.resolve(ImageEncoding(ImageCodec.JPEG), _MarkerDecoder())

    def test_cpu_decoders_can_be_required(self) -> None:
        gpu_decoder = _MarkerDecoder(device=Device("cuda", 0))
        self.assertIs(image_decoders.resolve(ImageEncoding(ImageCodec.PNG), gpu_decoder), gpu_decoder)
        with self.assertRaisesRegex(TypeError, "CPU"):
            image_decoders.resolve(ImageEncoding(ImageCodec.PNG), gpu_decoder, require_cpu=True)

    def test_registries_without_builtin_decoders(self) -> None:
        """Registries of optional built-in decoders report decoders which aren't installed, and fail to resolve
        without a configured decoder"""
        registry: DecoderRegistry[ImageDecoder, ImageEncoding] = DecoderRegistry(
            "test", builtin="missing", builtin_modules={"missing": "ncore_test_missing_module"}, builtin_hint="hint"
        )
        with self.assertRaisesRegex(KeyError, "not installed \\(hint\\)"):
            registry.create("missing")
        with self.assertRaisesRegex(LookupError, "No test decoder available"):
            registry.resolve(ImageEncoding(ImageCodec.PNG))
        registry.set_default(default := _MarkerDecoder())
        self.assertIs(registry.resolve(ImageEncoding(ImageCodec.PNG)), default)

    def test_image_codecs(self) -> None:
        """Image format names parse to codecs (ignoring case and aliases), unsupported formats raise ValueError"""
        for name, codec in (("JPG", "jpeg"), ("jpeg", "jpeg"), ("Jpe", "jpeg"), ("tif", "tiff"), ("PNG", "png")):
            self.assertIs(ImageEncoding.parse(name).codec, ImageCodec(codec), name)
        self.assertEqual(ImageEncoding.parse(ImageCodec.WEBP), ImageEncoding(ImageCodec.WEBP))
        self.assertEqual(ImageEncoding.parse(ImageEncoding(ImageCodec.BMP)), ImageEncoding(ImageCodec.BMP))
        self.assertEqual([c.value for c in ImageCodec], ["jpeg", "png", "webp", "tiff", "bmp"])
        with self.assertRaisesRegex(ValueError, "Unsupported image format 'custom-format'"):
            ImageEncoding.parse("custom-format")

    def test_pil_supports_all_codecs(self) -> None:
        for codec in ImageCodec:
            self.assertTrue(PILImageDecoder().supports(ImageEncoding(codec)), codec)

    def test_unsupported_formats_of_existing_data(self) -> None:
        """Image formats NCore doesn't support (stored by earlier versions) have no encoding and decode with PIL, as by
        earlier versions (other decoders don't support them)"""
        with io.BytesIO() as buffer:
            PILImage.fromarray(np.full((4, 6, 3), 9, dtype=np.uint8)).save(buffer, format="ppm")
            ppm = buffer.getvalue()
        camera = _Camera([ppm], "PPM")  # ty: ignore[abstract-class-instantiation]
        self.assertIsNone(camera.get_frame_data(0).encoding)
        np.testing.assert_array_equal(camera.get_frame_image_array(0), np.full((4, 6, 3), 9, dtype=np.uint8))
        self.assertEqual(camera.get_frame_images([0])[0].size, (6, 4))
        with self.assertRaisesRegex(LookupError, "PPM"):
            camera.get_frame_image_array(0, decoder=_MarkerDecoder())

    @unittest.skipUnless(hasattr(np, "from_dlpack"), "numpy < 1.22 doesn't implement DLPack")
    def test_dlpack_arrays(self) -> None:
        """numpy arrays (and other DLPack exporters) are DLPack arrays, plain sequences are not"""
        self.assertIsInstance(np.zeros((2, 3, 3), dtype=np.uint8), DLPackArray)
        self.assertIsInstance(np.zeros(5, dtype=np.float32), DLPackArray)
        self.assertNotIsInstance([[1, 2]], DLPackArray)

    def test_pil_decoder_is_an_image_decoder(self) -> None:
        self.assertIsInstance(PILImageDecoder(), ImageDecoder)

    def test_pil_decoder_decodes_format_aliases(self) -> None:
        """Images of legacy data stored with aliases of their format (e.g., "jpg") decode"""
        with io.BytesIO() as buffer:
            PILImage.fromarray(np.full((4, 6, 3), 9, dtype=np.uint8)).save(buffer, format="jpeg")
            data = EncodedImageData(buffer.getvalue(), "jpg")
        self.assertEqual(data.encoding, ImageEncoding(ImageCodec.JPEG))
        self.assertEqual(np.asarray(PILImageDecoder().decode(data)).shape, (4, 6, 3))

    def test_pil_decoder_decodes_to_hwc_uint8(self) -> None:
        array = PILImageDecoder().decode(EncodedImageData(_png(9), "png"))
        np.testing.assert_array_equal(np.asarray(array), np.full((4, 6, 3), 9, dtype=np.uint8))


class TestCameraDecodedFrameAccess(unittest.TestCase):
    def setUp(self) -> None:
        # (a minimal camera: only the encoded frame access the decoded access defaults need is implemented)
        self.camera = _Camera([_png(10), _png(20), _png(30)])  # ty: ignore[abstract-class-instantiation]

    def tearDown(self) -> None:
        image_decoders.set_default(None)

    def test_image_cameras_are_camera_frames(self) -> None:
        self.assertIsInstance(self.camera, CameraSensorFramesProtocol)

    def test_default_decoding_is_unchanged(self) -> None:
        image = self.camera.get_frame_image(1)
        self.assertIsInstance(image, PILImage.Image)
        np.testing.assert_array_equal(np.asarray(image), np.full((4, 6, 3), 20, dtype=np.uint8))
        np.testing.assert_array_equal(self.camera.get_frame_image_array(2), np.full((4, 6, 3), 30, dtype=np.uint8))

    def test_configured_default_decoder_is_used(self) -> None:
        image_decoders.set_default(marker := _MarkerDecoder(7))
        np.testing.assert_array_equal(self.camera.get_frame_image_array(0), np.full((2, 3, 3), 7, dtype=np.uint8))
        np.testing.assert_array_equal(np.asarray(self.camera.get_frame_image(0)), np.full((2, 3, 3), 7, dtype=np.uint8))
        self.assertEqual(marker.calls, ["decode", "decode"])

    def test_explicit_decoder_overrides_default(self) -> None:
        image_decoders.set_default(_MarkerDecoder(7))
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
        async def run() -> Tuple[PILImage.Image, np.ndarray, List[PILImage.Image], List[np.ndarray]]:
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
        gpu_decoder = _MarkerDecoder(device=Device("cuda", 0))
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
