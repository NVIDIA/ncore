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
import importlib
import pickle
import unittest.mock

from typing import Dict, Iterator, List

import numpy as np
import pytest
import torch

from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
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
        for frame, image in zip(clip.wanted_frame_indices, decoder.decode_clip(clip))
    }


@pytest.mark.parametrize("name", FIXTURES + FIXTURES_BEYOND_NVDEC)
def test_bit_exact_yuv(name: str) -> None:
    """All frames decode to the reference YUV (as NVDEC's NV12 / P016 samples), as a whole, as sparse subsets and one
    by one"""
    reader, reference = write_fixture(name)
    decoder = PyAVDecoder(conversion=NV12())
    count = reader.frames_count
    assert count == len(reference) and decoder.supports(_video(reader).encoding)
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
        expected = (conversion or YuvToRgb()).p016(p016, 10, _video(reader).encoding.color).numpy()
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
            "only yuv420 video of 8, 10 or 12 bits",
        ),
        (VideoEncoding(VideoEncoding.Codec.H264, 64, 32, bit_depth=14), "only yuv420 video of 8, 10 or 12 bits"),
    ],
)
def test_supported_encodings(encoding: VideoEncoding, reason: str) -> None:
    decoder = PyAVDecoder()
    support = decoder.supports(encoding)
    assert (support.reason, bool(support)) == (reason, reason is None)


def test_codecs_without_ffmpeg_decoders() -> None:
    av = importlib.import_module("av")
    with unittest.mock.patch.object(av, "codecs_available", av.codecs_available - {"libdav1d"}):
        reason = PyAVDecoder().supports(VideoEncoding(VideoEncoding.Codec.AV1, 64, 32)).reason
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
