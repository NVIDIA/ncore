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

"""The PyAV CPU video decoder on the test videos (no GPU required)"""

import concurrent.futures
import dataclasses
import importlib
import pickle
import unittest.mock

from typing import Dict, Iterator, List, cast

import numpy as np
import pytest
import torch

from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.support import ImageForm
from ncore.impl.data.camera_codecs.testing import lossless_hevc_clip
from ncore.impl.data.camera_codecs.testing_fixtures import (
    FIXTURES,
    FIXTURES_BEYOND_NVDEC,
    NV12,
    VideoByFrameIndex,
    md5,
    reference_p016,
    write_fixture,
)
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.v4.components import CameraSensorComponent


def _video(reader: CameraSensorComponent.Reader) -> VideoByFrameIndex:
    """The video storage of a video camera's reader, by frame index"""
    return VideoByFrameIndex(reader)


def _reset_optional_dependencies() -> None:
    """Forgets the cached imports of all optional dependencies"""
    for dependency in vars(optional_deps).values():
        if isinstance(dependency, optional_deps.OptionalDependency):
            dependency.reset()


@pytest.fixture(autouse=True)
def _forget_missing_optional_dependencies() -> Iterator[None]:
    """Tests mock the imports of optional dependencies: forget the ones found missing before and after each test"""
    _reset_optional_dependencies()
    yield
    _reset_optional_dependencies()


def _decode(decoder: PyAVDecoder, clips: List[EncodedVideoClip]) -> Dict[int, str]:
    return {
        frame: md5(image)
        for clip in clips
        for frame, image in zip(clip.wanted_frame_indices, decoder.decode_clip(clip, form=ImageForm.RGB8))
    }


@pytest.mark.parametrize("name", FIXTURES + FIXTURES_BEYOND_NVDEC)
def test_bit_exact_yuv(name: str) -> None:
    """All frames decode to the reference YUV (as NVDEC's NV12 / P016 samples), as a whole, as sparse subsets and one
    by one"""
    reader, reference = write_fixture(name)
    decoder = PyAVDecoder(conversion=NV12())
    count = reader.frames_count
    assert count == len(reference) and decoder.supports(_video(reader).encoding, form=ImageForm.RGB8)
    for wanted in (list(range(count)), list(range(1, count, 3)), [count - 1, 2, 1, 5]):
        assert _decode(decoder, _video(reader).get_encoded_video_clips(wanted)) == {
            frame: reference[frame] for frame in wanted
        }
    for frame in range(count):
        assert _decode(decoder, _video(reader).get_encoded_video_clips([frame])) == {frame: reference[frame]}


@pytest.mark.parametrize("name", ["h264_bframes", "hevc_open_gop", "av1", "hevc_10bit"])
def test_decode_only_packets(name: str) -> None:
    """Decode-only packets are decoded but not returned"""
    count = len(write_fixture(name)[1])
    reader, reference = write_fixture(name, [0, count // 2, count - 1])
    decoder = PyAVDecoder(conversion=NV12())
    wanted = list(range(reader.frames_count))
    assert _decode(decoder, _video(reader).get_encoded_video_clips(wanted)) == dict(enumerate(reference))


@pytest.mark.parametrize("name", ["h264_bframes", "hevc_open_gop", "av1_10bit"])
def test_decoding_stops_at_the_wanted_frames(name: str) -> None:
    """Decoding stops once the packets of all frames displayed up to the last wanted one are fed: the first frame of a
    GOP decodes a few packets of its clip, the last all (counted as the packets PyAV is given)"""
    reader, reference = write_fixture(name)
    decoder = PyAVDecoder(conversion=NV12())
    av = importlib.import_module("av")
    for frame, stops_early in ((0, True), (reader.frames_count - 1, False)):
        (clip,) = _video(reader).get_encoded_video_clips([frame])
        with unittest.mock.patch.object(av, "Packet", side_effect=av.Packet) as packets:
            assert _decode(decoder, [clip]) == {frame: reference[frame]}
        assert (packets.call_count < len(clip.packets)) is stops_early, (frame, packets.call_count)


def test_rgb_images() -> None:
    """Images are converted with the conversion (the reference conversion of the reference samples), as numpy arrays"""
    reader, _ = write_fixture("hevc_10bit")
    reference = reference_p016("hevc_10bit")
    last_y, last_uv = reference["last_y"].astype(np.int32), reference["last_uv"].astype(np.int32)
    p016 = torch.from_numpy(np.concatenate([last_y, last_uv.reshape(last_y.shape[0] // 2, -1)]))
    full = YuvToRgb(sample_range=VideoEncoding.Color.Range.FULL)
    for conversion in (None, full):
        expected = (conversion or YuvToRgb()).convert(p016, _video(reader).encoding).numpy()
        last = int(reader.frames_timestamps_us[-1, 1])
        image = reader.get_image(last, decoders={"video": PyAVDecoder(conversion=conversion)})
        assert isinstance(image.to_numpy(), np.ndarray) and np.array_equal(image.to_numpy(), expected)


def test_concurrent_decodes_and_pickles() -> None:
    """Threads sharing a decoder decode concurrently with the right images; pickled decoders decode as well"""
    reader, reference = write_fixture("hevc_open_gop")
    decoder = pickle.loads(pickle.dumps(PyAVDecoder(conversion=NV12())))
    clips = [clip for frame in range(reader.frames_count) for clip in _video(reader).get_encoded_video_clips([frame])]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        decoded = list(pool.map(lambda clip: _decode(decoder, [clip]), clips * 2))
    assert decoded == [{frame: reference[frame]} for frame in range(reader.frames_count)] * 2


@pytest.mark.parametrize(
    "encoding, reason",
    [
        (VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32), None),
        (VideoEncoding(VideoEncoding.Codec.AV1, 64, 32, bit_depth=12), None),
        (
            VideoEncoding(VideoEncoding.Codec.H264, 64, 32, VideoEncoding.ChromaFormat.YUV422),
            "only yuv420 video of 8, 10 or 12 bits decodes to rgb8",
        ),
        (
            VideoEncoding(VideoEncoding.Codec.H264, 64, 32, bit_depth=14),
            "only yuv420 video of 8, 10 or 12 bits decodes to rgb8",
        ),
    ],
)
def test_supported_encodings(encoding: VideoEncoding, reason: str) -> None:
    decoder = PyAVDecoder()
    support = decoder.supports(encoding, form=ImageForm.RGB8)
    assert (support.reason, bool(support)) == (reason, reason is None)


def test_codecs_without_ffmpeg_decoders() -> None:
    av = importlib.import_module("av")
    with unittest.mock.patch.object(av, "codecs_available", av.codecs_available - {"libdav1d"}):
        reason = PyAVDecoder().supports(VideoEncoding(VideoEncoding.Codec.AV1, 64, 32), form=ImageForm.RGB8).reason
    assert reason == "the installed FFmpeg has no libdav1d decoder"


def test_pyav_is_an_extra() -> None:
    """Without PyAV (the pyav extra), creating the decoder raises OptionalDependencyError (an ImportError) naming the
    extra"""
    with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError):
        with pytest.raises(
            optional_deps.OptionalDependencyError,
            match=r"^The PyAV video decoder requires av: pip install nvidia-ncore\[pyav\]$",
        ):
            PyAVDecoder()


_NATIVE_FORMATS = [
    (chroma_format, bit_depth)
    for chroma_format in (
        VideoEncoding.ChromaFormat.MONO,
        VideoEncoding.ChromaFormat.YUV420,
        VideoEncoding.ChromaFormat.YUV444,
    )
    for bit_depth in (8, 10, 12)
]


def _expected_planes(planes: List[np.ndarray], chroma_format: VideoEncoding.ChromaFormat) -> np.ndarray:
    """The NATIVE image of encoded sample planes: 4:2:0 its luma plane only"""
    return np.stack(planes[:1] if chroma_format is VideoEncoding.ChromaFormat.YUV420 else planes, axis=-1)


@pytest.mark.parametrize("chroma_format, bit_depth", _NATIVE_FORMATS)
def test_native_form_is_bit_exact(chroma_format: VideoEncoding.ChromaFormat, bit_depth: int) -> None:
    """NATIVE: the decoded samples of lossless video are the encoded ones, at their bit depth (mono [H, W, 1], 4:2:0
    its luma [H, W, 1], 4:4:4 [H, W, 3]); also of wanted frames of a later GOP"""
    clip, stored = lossless_hevc_clip(chroma_format, bit_depth)
    decoder = PyAVDecoder()
    assert decoder.supports(clip.encoding, form=ImageForm.NATIVE)
    for wanted in (clip.wanted_frame_indices, (4,)):
        images = decoder.decode_clip(dataclasses.replace(clip, wanted_frame_indices=wanted), form=ImageForm.NATIVE)
        for frame, image in zip(wanted, images):
            expected = _expected_planes(stored[frame], chroma_format)
            assert isinstance(image, np.ndarray)
            assert image.dtype == expected.dtype, (image.dtype, expected.dtype)
            np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("codec", [VideoEncoding.Codec.H264, VideoEncoding.Codec.HEVC])
@pytest.mark.parametrize("chroma_format", [VideoEncoding.ChromaFormat.YUV420, VideoEncoding.ChromaFormat.YUV444])
def test_full_range_8_bit_video(codec: VideoEncoding.Codec, chroma_format: VideoEncoding.ChromaFormat) -> None:
    """8-bit H.264 / HEVC stating full range (FFmpeg decodes them as yuvj420p / yuvj444p, the same samples): NATIVE are
    the encoded samples, RGB8 (4:2:0) converts with the encoding's range: the stated full range, or one overridden"""
    clip, stored = lossless_hevc_clip(chroma_format, 8, full_range=True, codec=codec)
    assert clip.encoding.color.sample_range is VideoEncoding.Color.Range.FULL
    images = PyAVDecoder().decode_clip(clip, form=ImageForm.NATIVE)
    for frame, image in zip(clip.wanted_frame_indices, images):
        np.testing.assert_array_equal(np.asarray(image), _expected_planes(stored[frame], chroma_format))
    if chroma_format is not VideoEncoding.ChromaFormat.YUV420:
        return
    limited = dataclasses.replace(clip.encoding.color, sample_range=VideoEncoding.Color.Range.LIMITED)
    for color in (clip.encoding.color, limited):  # (stated, overridden)
        encoding = dataclasses.replace(clip.encoding, color=color)
        rgb = PyAVDecoder().decode_clip(dataclasses.replace(clip, encoding=encoding), form=ImageForm.RGB8)
        for frame, image in zip(clip.wanted_frame_indices, rgb):
            y, u, v = stored[frame]
            nv12 = np.concatenate([y, np.stack([u, v], axis=-1).reshape(y.shape[0] // 2, -1)])
            np.testing.assert_array_equal(
                np.asarray(image), YuvToRgb().convert(torch.from_numpy(nv12), encoding).numpy()
            )


def test_supports_matrix() -> None:
    """RGB8 of 4:2:0 video of a YUV matrix, NATIVE of mono, 4:2:0 and 4:4:4 video (8 to 12 bits); unknown forms named"""
    decoder = PyAVDecoder()
    for chroma_format in VideoEncoding.ChromaFormat:
        for bit_depth in (8, 10, 12, 14):
            encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32, chroma_format, bit_depth)
            known = bit_depth != 14 and chroma_format is not VideoEncoding.ChromaFormat.YUV422
            rgb8 = known and chroma_format is VideoEncoding.ChromaFormat.YUV420
            assert bool(decoder.supports(encoding, form=ImageForm.RGB8)) is rgb8, encoding
            assert bool(decoder.supports(encoding, form=ImageForm.NATIVE)) is known, encoding
    encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 64, 32)
    support = decoder.supports(encoding, form=cast(ImageForm, "future"))
    assert not support and support.reason == "no 'future' form"
    clip, _ = lossless_hevc_clip(VideoEncoding.ChromaFormat.YUV444, 8)
    with pytest.raises(ValueError, match="doesn't decode .* video to rgb8"):
        decoder.decode_clip(clip, form=ImageForm.RGB8)


def test_identity_matrix_video() -> None:
    """RGB coded as YUV 4:4:4 (the identity matrix, e.g. of sRGB AV1 streams): not converted to RGB8 (named why), its
    NATIVE samples are the coded G, B, R planes"""
    color = VideoEncoding.Color(VideoEncoding.Color.Matrix.IDENTITY, VideoEncoding.Color.Range.FULL)
    for chroma_format in (VideoEncoding.ChromaFormat.YUV444, VideoEncoding.ChromaFormat.YUV420):
        encoding = VideoEncoding(VideoEncoding.Codec.AV1, 64, 32, chroma_format, color=color)
        support = PyAVDecoder().supports(encoding, form=ImageForm.RGB8)
        assert not support and "rgb8" in str(support.reason), (chroma_format, support)
    # A lossless HEVC stream of the identity matrix: NATIVE returns its coded planes (FFmpeg decodes it as gbrp)
    clip, stored = lossless_hevc_clip(VideoEncoding.ChromaFormat.YUV444, 8, identity_matrix=True)
    assert clip.encoding.color == color
    assert not PyAVDecoder().supports(clip.encoding, form=ImageForm.RGB8)
    images = PyAVDecoder().decode_clip(clip, form=ImageForm.NATIVE)
    for frame, image in zip(clip.wanted_frame_indices, images):
        np.testing.assert_array_equal(np.asarray(image), np.stack(stored[frame], axis=-1))
