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

import inspect
import io
import os
import subprocess
import sys

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, cast

import numpy as np
import PIL.Image as PILImage
import pytest
import torch

from typing_extensions import assert_type

from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.decoders import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.native import NativeToRgb
from ncore.impl.data.camera_codecs.pil import PILImageDecoder
from ncore.impl.data.camera_codecs.testing import FakeImageDecoder
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray


def _encode(image: PILImage.Image, codec: str) -> EncodedImage:
    buffer = io.BytesIO()
    image.save(buffer, format=codec)
    return EncodedImage(buffer.getvalue(), ImageEncoding.parse(codec))


def _decode(image: EncodedImage, form: ImageForm = ImageForm.NATIVE) -> np.ndarray:
    return np.asarray(PILImageDecoder().decode_images([image], form=form)[0])


_PNG = ImageEncoding(ImageEncoding.Codec.PNG)


def _image(array: Any, form: ImageForm = ImageForm.NATIVE) -> DecodedImage:
    """A decoded image of an array (of a png source)"""
    return DecodedImage(cast(DLPackArray, array), form=form, encoding=_PNG)


@pytest.mark.parametrize(
    "name, codec",
    [("jpeg", "jpeg"), ("JPG", "jpeg"), ("jpe", "jpeg"), ("Png", "png"), ("tif", "tiff"), ("webp", "webp")],
)
def test_parse(name: str, codec: str) -> None:
    assert ImageEncoding.parse(name) == ImageEncoding(ImageEncoding.Codec(codec))


def test_parse_unsupported() -> None:
    with pytest.raises(ValueError, match="Unsupported image codec 'gif'"):
        ImageEncoding.parse("gif")


_RNG = np.random.default_rng(0)


def _pil_image(mode: str) -> PILImage.Image:
    if mode in ("RGB", "RGBA", "LA", "CMYK"):
        return PILImage.fromarray(_RNG.integers(0, 256, (4, 5, len(mode)), dtype=np.uint8), mode=mode)
    if mode == "I;16":
        return PILImage.fromarray(_RNG.integers(0, 65536, (4, 5), dtype=np.uint16))
    if mode == "F":
        return PILImage.fromarray(_RNG.random((4, 5), dtype=np.float32))
    image = PILImage.fromarray(_RNG.integers(0, 4, (4, 5), dtype=np.uint8), mode="L")
    if mode == "P":
        image = image.convert("P")
        image.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255])
    elif mode == "1":
        image = image.point(lambda value: 255 * (value % 2)).convert("1")
    return image


@pytest.mark.parametrize(
    "mode, codec, channels",
    [
        ("L", "png", 1),
        ("RGB", "png", 3),
        ("RGBA", "png", 4),
        ("P", "png", 1),
        ("1", "png", 1),
        ("I;16", "png", 1),
        ("F", "tiff", 1),
        ("LA", "png", 2),
        ("CMYK", "tiff", 4),
    ],
)
def test_pil_decoder_stored_values(mode: str, codec: str, channels: int) -> None:
    """The PIL decoder returns the stored values (no color conversions), read-only, as [H, W, C]"""
    image = _pil_image(mode)
    array = _decode(_encode(image, codec))
    expected = np.asarray(image).reshape(4, 5, channels)
    if mode == "1":
        expected = expected.astype(np.uint8)
        assert set(np.unique(array)) == {0, 1}
    assert array.shape == (4, 5, channels)
    assert array.dtype.isnative
    np.testing.assert_array_equal(array, expected)
    assert not array.flags.writeable


def test_pil_decoder_unsupported_mode() -> None:
    lab = PILImage.fromarray(np.zeros((4, 5, 3), dtype=np.uint8), mode="RGB").convert("LAB")
    with pytest.raises(ValueError, match="Unsupported image mode 'LAB'"):
        _decode(_encode(lab, "tiff"))


_Decoder = FakeImageDecoder


def test_decoder_resolution() -> None:
    """The image decoder of the read, else the built-in one; unsupported encodings raise"""
    image = _encode(_pil_image("L"), "png")
    assert image.decode({"image": _Decoder(ImageEncoding.Codec.PNG, 7)}).to_numpy()[0, 0, 0] == 7
    np.testing.assert_array_equal(image.decode().to_numpy(), _decode(image, ImageForm.RGB8))
    native = EncodedImage.decode_all([image, image], {}, form=ImageForm.NATIVE)[1]
    np.testing.assert_array_equal(native.to_numpy(), _decode(image))
    with pytest.raises(LookupError, match="doesn't decode png images"):
        image.decode({"image": _Decoder(ImageEncoding.Codec.JPEG, 1)})


def test_decoding_images_of_several_encodings() -> None:
    """Each encoding of the images is checked (not only the first one's), the decoded images carry their own image's
    encoding, and decoders returning another number of images raise"""
    png, jpeg = _encode(_pil_image("L"), "png"), _encode(_pil_image("L"), "jpeg")
    with pytest.raises(LookupError, match="doesn't decode jpeg images"):
        EncodedImage.decode_all([png, jpeg], {"image": _Decoder(ImageEncoding.Codec.PNG, 7)})
    decoded = EncodedImage.decode_all([png, jpeg, png], {}, form=ImageForm.NATIVE)
    assert [image.encoding.codec for image in decoded] == [
        ImageEncoding.Codec.PNG,
        ImageEncoding.Codec.JPEG,
        ImageEncoding.Codec.PNG,
    ]

    class DroppingDecoder(_Decoder):
        def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[DLPackArray]:
            return super().decode_images(images[1:], form=form)

    with pytest.raises(RuntimeError, match="returned 1 images of 2"):
        EncodedImage.decode_all([png, png], {"image": DroppingDecoder(ImageEncoding.Codec.PNG, 7)})


@pytest.mark.parametrize("form", list(ImageForm))
def test_reads_decode_to_the_requested_form(form: ImageForm) -> None:
    """Reads pass their form to the decoder (supports and decode_images) and return its images as they are, of their
    form and encoding; the default form is RGB8"""
    image = _encode(_pil_image("L"), "png")
    decoder = _Decoder(ImageEncoding.Codec.PNG, 7)
    decoded = image.decode({"image": decoder}, form=form)
    assert decoder.forms == [form, form]
    assert (decoded.form, decoded.encoding) == (form, image.encoding)
    expected = (7 + FakeImageDecoder.NATIVE_OFFSET, (2, 3, 1)) if form is ImageForm.NATIVE else (7, (2, 3, 3))
    assert (int(decoded.to_numpy()[0, 0, 0]), decoded.shape) == expected
    assert image.decode({"image": _Decoder(ImageEncoding.Codec.PNG, 7)}).form is ImageForm.RGB8
    (async_decoded,) = EncodedImage.decode_all([image], {"image": decoder}, form=form)
    assert async_decoded.form is form


def test_unsupported_forms_raise_undecodable_error() -> None:
    """Decoders not decoding to the requested form make reads raise UndecodableError naming the form and reason"""
    from ncore.data.camera_codecs import UndecodableError

    image = _encode(_pil_image("L"), "png")
    decoder = _Decoder(ImageEncoding.Codec.PNG, 7, forms=[ImageForm.NATIVE])
    with pytest.raises(UndecodableError, match="doesn't decode png images to rgb8: no rgb8 form"):
        image.decode({"image": decoder})
    assert image.decode({"image": decoder}, form=ImageForm.NATIVE).form is ImageForm.NATIVE


_needs_dlpack = pytest.mark.skipif(not hasattr(np, "from_dlpack"), reason="numpy < 1.22 implements no DLPack")


class _RecordingExports(np.ndarray):
    """A numpy array recording the arrays exported via DLPack"""

    exported: List[np.ndarray] = []

    def __dlpack__(self, **kwargs: Any) -> Any:
        _RecordingExports.exported.append(self)
        return "capsule"


_NUMPY_2 = np.lib.NumpyVersion(np.__version__) >= "2.0.0"


@pytest.mark.parametrize(
    "consumer_keywords, exports_the_array",
    [({}, False), ({"max_version": (0, 8)}, False), ({"max_version": (1, 0)}, _NUMPY_2)],
)
def test_dlpack_of_read_only_arrays(consumer_keywords: Dict[str, Any], exports_the_array: bool) -> None:
    """Read-only numpy arrays are exported as they are where numpy exports them (numpy 2, to DLPack 1.0 consumers),
    else as a writable copy, made once"""
    array = np.arange(6, dtype=np.uint8).reshape(2, 3, 1).view(_RecordingExports)
    array.flags.writeable = False
    image = _image(array)
    _RecordingExports.exported.clear()
    for _ in range(2):
        assert image.__dlpack__(**consumer_keywords) == "capsule"
    first, second = _RecordingExports.exported
    assert first is second
    assert (first is array) == exports_the_array
    np.testing.assert_array_equal(first, array)
    assert first.flags.writeable != exports_the_array


@_needs_dlpack
def test_dlpack_round_trip() -> None:
    array = _decode(_encode(_pil_image("RGB"), "png"))
    image = _image(array)
    assert image.__dlpack_device__() == (1, 0)
    np.testing.assert_array_equal(torch.from_dlpack(image).numpy(), array)
    assert image.to_numpy() is array


@_needs_dlpack
def test_to_numpy_of_other_cpu_arrays() -> None:
    tensor = torch.arange(6, dtype=torch.uint8).reshape(1, 2, 3)
    array = _image(tensor).to_numpy()
    assert isinstance(array, np.ndarray)
    np.testing.assert_array_equal(array, tensor.numpy())
    assert np.shares_memory(array, tensor.numpy())


class _GpuArray:
    shape = (2, 3, 1)

    def __dlpack__(self, **kwargs: object):
        raise AssertionError("not exported")

    def __dlpack_device__(self) -> Tuple[int, int]:
        return (2, 0)


def test_cpu_only_conversions() -> None:
    image = _image(_GpuArray())
    assert image.shape == (2, 3, 1) and image.__dlpack_device__() == (2, 0)
    with pytest.raises(TypeError, match="CPU"):
        image.to_numpy()
    with pytest.raises(TypeError, match="CPU"):
        image.to_pil_image()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "I;16", "F"])
def test_to_pil_image(mode: str) -> None:
    pil_image = _pil_image(mode)
    array = np.asarray(pil_image)
    converted = _image(array.reshape(4, 5, -1)).to_pil_image()
    np.testing.assert_array_equal(np.asarray(converted), array)


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_native_to_rgb(channels: int) -> None:
    """Native images to RGB: gray repeated, gray + alpha / RGBA / RGBX without their last channel, RGB as is; views of
    read-only arrays stay read-only; as Pillow converts them (L, LA, RGB, RGBA)"""
    array = np.arange(2 * 3 * channels, dtype=np.uint8).reshape(2, 3, channels)
    array.flags.writeable = False
    rgb = np.asarray(NativeToRgb.convert(cast(DLPackArray, array)))
    expected = np.repeat(array[..., :1], 3, axis=-1) if channels <= 2 else array[..., :3]
    np.testing.assert_array_equal(rgb, expected)
    if channels >= 3:  # views of the read-only image; gray: a new array
        assert not rgb.flags.writeable
    mode = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}[channels]
    pil = PILImage.fromarray(array[..., 0] if channels == 1 else array, mode=mode)
    assert np.asarray(pil.convert("RGB")).tolist() == rgb.tolist()


def _has_cuda() -> bool:
    return os.environ.get("NCORE_NO_GPU_TESTS", "0") not in ("1", "true", "True", "TRUE") and torch.cuda.is_available()


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="GPU"))]
)
def test_native_to_rgb_of_torch_tensors(device: str) -> None:
    """Torch tensors stay torch tensors on their device, bit-exact as the numpy conversion"""
    rgba = torch.arange(24, dtype=torch.uint8, device=device).reshape(2, 3, 4)
    for tensor in (rgba[..., :1], rgba[..., :2], rgba[..., :3], rgba):
        rgb = NativeToRgb.convert(tensor)
        assert isinstance(rgb, torch.Tensor) and rgb.device == tensor.device
        assert rgb.tolist() == np.asarray(NativeToRgb.convert(cast(DLPackArray, tensor.cpu().numpy()))).tolist()


@pytest.mark.parametrize(
    "shape, dtype", [((2, 3, 5), np.uint8), ((2, 3, 3), np.uint16), ((2, 3, 1), np.float32), ((2, 3), np.uint8)]
)
def test_native_to_rgb_of_other_images(shape: Tuple[int, ...], dtype: type) -> None:
    with pytest.raises(ValueError, match="convert to RGB"):
        NativeToRgb.convert(cast(DLPackArray, np.zeros(shape, dtype=dtype)))


def test_encoded_image_encodings() -> None:
    png = ImageEncoding(ImageEncoding.Codec.PNG)
    for encoding in (png, ImageEncoding.Codec.PNG, "PNG", "png"):
        assert EncodedImage(b"x", encoding).encoding == png
    assert EncodedImage(b"x", "jpg").encoding == ImageEncoding(ImageEncoding.Codec.JPEG)
    with pytest.raises(ValueError, match="Unsupported image codec 'gif'"):
        EncodedImage(b"x", "gif")
    with pytest.raises(TypeError, match="ImageEncoding"):
        EncodedImage(b"x", cast(str, 3))


def test_pillow_is_imported_on_use() -> None:
    """Importing NCore doesn't import Pillow (only reads with the built-in image decoder and Pillow APIs do)"""
    code = "import ncore.data, ncore.data.v4, ncore.data.camera_codecs, sys; print('PIL' in sys.modules)"
    # The import path of the test, without directories of modules, e.g., ncore/impl/data with its types.py
    path = [entry for entry in sys.path if not os.path.isfile(os.path.join(entry, "types.py"))]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    result = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True)
    assert (result.returncode, result.stdout) == (0, "False\n"), result.stderr


def test_unsupported_image_encodings_raise_undecodable_error() -> None:
    """Reads with an image decoder not supporting the encoding raise UndecodableError (a LookupError) naming why"""
    from ncore.data.camera_codecs import UndecodableError

    image = _encode(_pil_image("L"), "png")
    with pytest.raises(UndecodableError, match="doesn't decode png images") as raised:
        image.decode({"image": _Decoder(ImageEncoding.Codec.JPEG, 1)})
    assert isinstance(raised.value, LookupError)


def test_decoder_support() -> None:
    """DecoderSupport: true if supported, else false with the reason (required)"""
    from ncore.data.camera_codecs import DecoderSupport

    assert DecoderSupport.yes() and DecoderSupport.yes() == DecoderSupport(True)
    # yes() / no() create DecoderSupports (statically and at runtime), not the private base class
    assert type(assert_type(DecoderSupport.yes(), DecoderSupport)) is DecoderSupport
    assert type(assert_type(DecoderSupport.no("why"), DecoderSupport)) is DecoderSupport
    no = DecoderSupport.no("only jpeg")
    assert not no and (no.supported, no.reason) == (False, "only jpeg")
    for reason in (None, ""):
        with pytest.raises(ValueError, match="reason"):
            DecoderSupport(False, reason)
    with pytest.raises(ValueError, match="reason"):
        DecoderSupport.no("")
    with pytest.raises(ValueError, match="reason"):
        DecoderSupport(True, "supported, yet a reason")


def test_unsupported_image_encodings_name_the_decoders_reason() -> None:
    """Reads raise UndecodableError naming the decoder and its reason"""
    image = _encode(_pil_image("L"), "png")
    decoder = _Decoder(ImageEncoding.Codec.JPEG, 1)
    with pytest.raises(LookupError) as raised:
        image.decode({"image": decoder})
    assert str(raised.value) == f"The image decoder {decoder!r} doesn't decode png images to rgb8: only jpeg"


def test_decoder_parameters_are_keyword_only() -> None:
    """The parameters of the built-in video decoders are keyword-only"""
    import inspect

    from ncore.data.camera_codecs import PyAVDecoder, PyNvVideoCodecDecoder

    for decoder in (PyNvVideoCodecDecoder, PyAVDecoder):
        parameters = list(inspect.signature(decoder.__init__).parameters.values())[1:]
        assert parameters and all(p.kind is p.KEYWORD_ONLY for p in parameters), decoder


_WITHOUT_PILLOW = r"""
import asyncio, io, json, sys

sys.modules["PIL"] = None  # Pillow not installed: importing it raises ImportError

import numpy as np

import ncore.data, ncore.data.v4, ncore.data.camera_codecs, ncore.geometry, ncore.sensors  # noqa
from ncore.data import OptionalDependencyError
from ncore.data.camera_codecs import DecodedImage, EncodedImage, UndecodableError, VideoEncoding
from ncore.impl.data.camera_codecs import decoders
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder

results = {}
jpeg = EncodedImage(bytes.fromhex(sys.argv[1]), "jpeg")
try:
    jpeg.decode()
except UndecodableError as error:
    results["decode"] = str(error)
try:
    DecodedImage(np.zeros((2, 3, 1), dtype=np.uint8), form="native", encoding=jpeg.encoding).to_pil_image()
except OptionalDependencyError as error:
    results["to_pil_image"] = [str(error), isinstance(error, ImportError)]


class Decoder(ncore.data.camera_codecs.ImageDecoder):
    def supports(self, encoding, *, form):
        return ncore.data.camera_codecs.DecoderSupport.yes()

    def decode_images(self, images, *, form):
        return [np.full((2, 3, 3), 5, dtype=np.uint8) for _ in images]


# Custom image decoders and video decoders don't need Pillow
results["custom"] = int(jpeg.decode({"image": Decoder()}).to_numpy()[0, 0, 0])
encoding = VideoEncoding(VideoEncoding.Codec.H264, 8, 4)
video_decoder = decoders.video_decoder(encoding, {"video": FakeVideoDecoder()}, ncore.data.camera_codecs.ImageForm.RGB8)
results["video"] = video_decoder.supports(encoding, form=ncore.data.camera_codecs.ImageForm.RGB8).reason
# The built-in image decoder states why it doesn't decode (Pillow missing)
support = ncore.data.camera_codecs.PILImageDecoder().supports(jpeg.encoding, form=ncore.data.camera_codecs.ImageForm.NATIVE)
results["pil_support"] = [bool(support), support.reason]
# Sequences open; image cameras state up front why they don't decode, video cameras decode
from upath import UPath
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

loader = SequenceLoaderV4(
    SequenceComponentGroupsReader([UPath(path) for path in json.loads(sys.argv[2])]),
    masks_component_group_name=None,
    cuboids_component_group_name=None,
)
image_camera = loader.get_camera_sensor("image_camera")
results["image_camera"] = [image_camera.image_storage.encoding.codec.value]
try:
    image_camera.get_image(0)
except UndecodableError as error:
    results["image_camera"].append(str(error))
video_camera = loader.get_camera_sensor("video_camera", decoders={"video": FakeVideoDecoder()})
results["video_camera"] = int(video_camera.get_image(0).to_numpy()[0, 0, 0])
# Storing mask arrays encodes them with Pillow; encoded masks store without it
import tempfile
from ncore.data.v4 import MasksComponent, SequenceComponentGroupsWriter
from ncore.impl.common.transformations import HalfClosedInterval

writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10), {})
masks_writer = writer.register_component_writer(MasksComponent.Writer, "default", "masks")
try:
    masks_writer.store_camera_masks("camera", {"ego": np.zeros((2, 3), dtype=bool)})
except OptionalDependencyError as error:
    results["mask_array"] = str(error)
masks_writer.store_camera_masks("camera", {"ego": jpeg})
print(json.dumps(results))
"""


def test_without_pillow(tmp_path: Path) -> None:
    """Without Pillow (the pillow extra), NCore imports, the built-in image decoder supports no encodings (naming the
    extra), image reads with it raise UndecodableError and to_pil_image() OptionalDependencyError, both naming the
    extra; custom image decoders and video decoders work"""
    import json

    from ncore.impl.data.camera_codecs.testing import write_image_and_video_camera_sequence

    jpeg = io.BytesIO()
    PILImage.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(jpeg, format="jpeg")
    groups = [str(group) for group in write_image_and_video_camera_sequence(str(tmp_path))]
    path = [entry for entry in sys.path if not os.path.isfile(os.path.join(entry, "types.py"))]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_PILLOW, jpeg.getvalue().hex(), json.dumps(groups)],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    results = json.loads(result.stdout.splitlines()[-1])
    hint = "requires PIL: pip install nvidia-ncore[pillow]"
    assert "decode" in results and hint in results["decode"], results
    assert results["to_pil_image"] == [f"Converting images to PIL images {hint}", True], results
    assert results["video"] is None and results["custom"] == 5
    assert results["video_camera"] == 0
    assert results["mask_array"] == f"Storing mask arrays {hint}", results
    reason = f"The built-in image decoder {hint}"
    assert results["pil_support"] == [False, reason], results
    codec, error = results["image_camera"]
    assert codec == "png" and error.endswith(f"doesn't decode png images to rgb8: {reason}"), results


_WITHOUT_TORCH = r"""
import json, sys

import importlib.abc


# torch not installed: importing it raises ModuleNotFoundError (a finder, not None in sys.modules, which other
# libraries probing sys.modules for torch, e.g. scipy's array API helpers, don't expect)
class _NoTorch(importlib.abc.MetaPathFinder):

    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, _NoTorch())

import ncore.data, ncore.data.v4, ncore.data.camera_codecs, ncore.geometry, ncore.data_converter  # noqa
from upath import UPath
from ncore.data import OptionalDependencyError
from ncore.data.camera_codecs import PyAVDecoder, UndecodableError, VideoEncoding, YuvToRgb
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder

results = {}
try:
    import ncore.sensors  # noqa
except OptionalDependencyError as error:
    results["sensors"] = [str(error), isinstance(error, ImportError)]
loader = SequenceLoaderV4(
    SequenceComponentGroupsReader([UPath(path) for path in json.loads(sys.argv[1])]),
    masks_component_group_name=None,
    cuboids_component_group_name=None,
)
image_camera = loader.get_camera_sensor("image_camera")
results["image_camera"] = int(image_camera.get_image(0).to_numpy()[0, 0, 0])
video_camera = loader.get_camera_sensor("video_camera", decoders={"video": FakeVideoDecoder()})
results["video_camera"] = int(video_camera.get_image(1).to_numpy()[0, 0, 0])
pyav = PyAVDecoder()
support = pyav.supports(VideoEncoding(VideoEncoding.Codec.H264, 8, 4), form=ncore.data.camera_codecs.ImageForm.RGB8)
results["pyav"] = [bool(support), support.reason]
try:
    loader.get_camera_sensor("video_camera", decoders={"video": pyav}).get_image(0)
except UndecodableError as error:
    results["pyav"].append(str(error))
try:  # the built-in video decoder: NVDEC needs torch, PyAV's RGB8 too
    loader.get_camera_sensor("video_camera").get_image(0)
except UndecodableError as error:
    results["builtin"] = str(error)
try:
    YuvToRgb().convert(None, VideoEncoding(VideoEncoding.Codec.H264, 8, 4))
except OptionalDependencyError as error:
    results["yuv"] = str(error)
print("torch" in sys.modules)
print(json.dumps(results))
"""


def test_without_torch(tmp_path: Path) -> None:
    """Without torch (the torch extra), the data APIs import and read image cameras (Pillow) and video cameras (with
    decoders not needing torch); ncore.sensors and the YUV conversion raise OptionalDependencyError, the PyAV decoder
    reports it, each naming the extra"""
    import json

    from ncore.impl.data.camera_codecs.testing import write_image_and_video_camera_sequence

    groups = [str(group) for group in write_image_and_video_camera_sequence(str(tmp_path))]
    path = [entry for entry in sys.path if not os.path.isfile(os.path.join(entry, "types.py"))]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_TORCH, json.dumps(groups)], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    torch_imported, line = result.stdout.splitlines()[-2:]
    results = json.loads(line)
    hint = "requires torch: pip install nvidia-ncore[torch]"
    assert torch_imported == "False"
    assert results["sensors"] == [f"ncore.sensors {hint}", True], results
    assert results["image_camera"] == 77, results
    assert results["video_camera"] == 10, results
    supported, reason, error = results["pyav"]
    assert not supported and reason == f"YUV to RGB conversion {hint}" and error.endswith(reason), results
    assert results["yuv"] == f"YUV to RGB conversion {hint}", results
    assert "the built-in video decoder" in results["builtin"], results
    assert f"PyAV: YUV to RGB conversion {hint}" in results["builtin"], results


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "P", "I;16", "CMYK"])
def test_pil_decoder_forms(mode: str) -> None:
    """PILImageDecoder: NATIVE the decoded values, RGB8 the NATIVE image converted by NativeToRgb (equal to it, also
    raising ValueError where it raises, e.g., 16-bit images, whose RGB needs scaling); RGB8 reads of palette images
    raise ValueError (their indices would convert as gray values: RGB needs the palette)"""
    image = _pil_image(mode)
    encoded = _encode(image, "tiff" if mode == "CMYK" else "png")
    decoder = PILImageDecoder()
    assert decoder.supports(encoded.encoding, form=ImageForm.RGB8)
    assert decoder.supports(encoded.encoding, form=ImageForm.NATIVE)
    native = _decode(encoded)
    if mode == "P":
        # Palette indices look like gray values to NativeToRgb: the decoder raises (RGB needs the palette)
        for read in (lambda: decoder.decode_images([encoded], form=ImageForm.RGB8), encoded.decode):
            with pytest.raises(ValueError, match=r"Palette images \(P\) don't convert to RGB"):
                read()
        assert native.shape == (4, 5, 1)
        return
    try:
        expected = np.asarray(NativeToRgb.convert(cast(DLPackArray, native)))
    except ValueError:
        with pytest.raises(ValueError, match="convert to RGB"):
            decoder.decode_images([encoded], form=ImageForm.RGB8)
        return
    (rgb,) = decoder.decode_images([encoded], form=ImageForm.RGB8)
    assert isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.shape == native.shape[:2] + (3,)
    np.testing.assert_array_equal(rgb, expected)
    assert not rgb.flags.writeable
    # Reads: RGB8 by default, NATIVE the decoded values
    np.testing.assert_array_equal(encoded.decode().to_numpy(), expected)
    np.testing.assert_array_equal(encoded.decode(form=ImageForm.NATIVE).to_numpy(), native)


def test_unknown_image_forms() -> None:
    """Image decoders answer forms they don't know with DecoderSupport.no"""
    decoder = PILImageDecoder()
    support = decoder.supports(_PNG, form=cast(ImageForm, "future"))
    assert not support and support.reason == "no 'future' form"
    with pytest.raises(ValueError, match="no 'future' form"):
        decoder.decode_images([_encode(_pil_image("L"), "png")], form=cast(ImageForm, "future"))


def test_conversions_are_methods() -> None:
    """The RGB conversions are named methods: NativeToRgb.convert (static, no configuration) and YuvToRgb.convert (of
    a configured instance); the instances aren't callable (also rejected by the type checker)"""
    gray = cast(DLPackArray, np.zeros((2, 3, 1), dtype=np.uint8))
    assert np.asarray(NativeToRgb.convert(gray)).shape == (2, 3, 3)
    assert isinstance(inspect.getattr_static(NativeToRgb, "convert"), staticmethod)
    assert all("__call__" not in vars(conversion) for conversion in (NativeToRgb, YuvToRgb))


class _NumpyImageDecoder:
    """A decoder annotated with its own array type (numpy), as decoders implementing the protocol structurally are"""

    def supports(self, encoding: ImageEncoding, *, form: ImageForm) -> DecoderSupport:
        return DecoderSupport.yes()

    def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[np.ndarray]:
        native = [np.zeros((2, 3, 1), dtype=np.uint8) for _ in images]
        return native if form is ImageForm.NATIVE else [NativeToRgb.convert(image) for image in native]


def test_decoders_of_numpy_arrays_type_check() -> None:
    """Decoders returning lists of numpy arrays are image decoders (type-checked by the build: the protocol returns a
    covariant Sequence), and NativeToRgb.convert keeps the array type (numpy in, numpy out; tensors likewise)"""
    from ncore.impl.data.camera_codecs.decoders import CameraDecoders
    from ncore.impl.data.camera_codecs.image import ImageDecoder

    decoder: ImageDecoder = _NumpyImageDecoder()
    decoders: CameraDecoders = {"image": _NumpyImageDecoder()}
    image = _encode(_pil_image("L"), "png")
    assert image.decode(decoders).shape == (2, 3, 3) and decoder.supports(image.encoding, form=ImageForm.RGB8)
    gray: np.ndarray = np.zeros((2, 3, 1), dtype=np.uint8)
    tensor: torch.Tensor = torch.from_numpy(gray)
    assert assert_type(NativeToRgb.convert(gray), np.ndarray).shape == (2, 3, 3)
    assert assert_type(NativeToRgb.convert(tensor), torch.Tensor).shape == (2, 3, 3)
