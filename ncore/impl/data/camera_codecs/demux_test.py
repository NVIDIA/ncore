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

"""Demuxing of container files for video cameras (PyNvVideoCodec's demuxer, no GPU) and the splitting of codec
configurations off first packets"""

import unittest.mock

from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List, Optional

import numpy as np
import pytest

from python.runfiles import Runfiles
from upath import UPath

from ncore.data.camera_codecs import DemuxedVideo, VideoEncoding
from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs import bitstream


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


def _testdata(name: str) -> str:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    return runfiles.Rlocation(f"test-data-video/{name}") or ""


class _FakeDemuxer:
    """Demuxes the h264_bframes fixture (config + first packet as one packet, as containers do), with the given
    presentation timestamps, counting the packets read"""

    def __init__(self, pts: List[Optional[int]]) -> None:
        fixture = np.load(_testdata("h264_bframes.npz"))
        data = fixture["packet_data"].tobytes()
        offsets = np.cumsum([0, *fixture["packet_sizes"]])
        self.buffers = [data[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        self.buffers[0] = fixture["codec_config"].tobytes() + self.buffers[0]
        self.keys, self.pts, self.read = fixture["packet_keyframes"], pts, 0

    def __call__(self, path: str) -> "_FakeDemuxer":
        return self

    def __iter__(self) -> Iterator[SimpleNamespace]:
        for index, buffer in enumerate(self.buffers):
            self.read += 1
            array = np.frombuffer(buffer, dtype=np.uint8)
            yield SimpleNamespace(
                bsl_data=array.ctypes.data, bsl=len(buffer), key=self.keys[index], pts=self.pts[index]
            )

    def GetNvCodecId(self) -> str:
        return "cudaVideoCodec.H264"


def _fake_demuxing(demuxer: _FakeDemuxer) -> "unittest.mock._patch":
    module = SimpleNamespace(CreateDemuxer=demuxer)
    return unittest.mock.patch.object(optional_deps.importlib, "import_module", return_value=module)


def _ranks() -> np.ndarray:
    return np.load(_testdata("h264_bframes.npz"))["packet_display_ranks"]


@pytest.mark.parametrize("path_type", [str, Path, UPath])
def test_demux_is_lossless(path_type: type) -> None:
    """The packets are the container's bitstream unchanged (the reference: ffmpeg -c copy -bsf:v hevc_mp4toannexb,
    which prepends the parameter sets to the first packet); paths of any kind"""
    video = DemuxedVideo.create(path_type(_testdata("hevc_open_gop.mp4")))
    packets = list(video.packets())
    assert video.encoding == VideoEncoding(
        VideoEncoding.Codec.HEVC,
        192,
        144,
        color=VideoEncoding.Color(VideoEncoding.Color.Matrix.BT709, VideoEncoding.Color.Range.LIMITED),
    )
    with open(_testdata("hevc_open_gop.annexb"), "rb") as f:
        assert video.codec_config + b"".join(p.data for p in packets) == f.read()
    fixture = np.load(_testdata("hevc_open_gop.npz"))
    assert video.packet_count == len(packets) == 24
    assert [p.display_rank for p in packets] == list(fixture["packet_display_ranks"])
    assert [p.is_keyframe for p in packets] == list(fixture["packet_keyframes"])


def test_display_ranks_from_timestamps() -> None:
    """B-frames: decode order differs from display order, which the presentation timestamps give"""
    ranks = _ranks()
    assert list(ranks) != sorted(ranks)
    with _fake_demuxing(_FakeDemuxer([int(r) * 512 for r in ranks])):
        video = DemuxedVideo.create("fake.mp4")
        assert [packet.display_rank for packet in video.packets()] == list(ranks)


def test_missing_timestamps_are_rejected() -> None:
    for missing in (None, DemuxedVideo._AV_NOPTS_VALUE):
        pts: List[Optional[int]] = [int(r) for r in _ranks()]
        pts[3] = missing
        with _fake_demuxing(_FakeDemuxer(pts)):
            with pytest.raises(ValueError, match="packet 3 of fake.mp4 has no presentation timestamp"):
                DemuxedVideo.create("fake.mp4")


def test_packets_are_read_lazily() -> None:
    demuxer = _FakeDemuxer([int(r) for r in _ranks()])
    with _fake_demuxing(demuxer):
        video = DemuxedVideo.create("fake.mp4")
        demuxer.read = 0
        next(video.packets())
    assert demuxer.read == 1


def test_remote_paths_are_rejected() -> None:
    with pytest.raises(ValueError, match="is not a local file"):
        DemuxedVideo.create(UPath("s3://bucket/camera.mp4"))


def test_demuxing_without_the_extra() -> None:
    """Without PyNvVideoCodec (the nvdec extra), demuxing raises ImportError naming the extra"""
    with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError):
        with pytest.raises(
            optional_deps.OptionalDependencyError,
            match=r"Demuxing videos requires PyNvVideoCodec: pip install nvidia-ncore\[nvdec\]",
        ):
            DemuxedVideo.create("fake.mp4")


def test_parameter_sets_after_other_nal_units() -> None:
    """Parameter sets split off wherever they are (access unit delimiters / SEI units commonly come first)"""
    demuxer = _FakeDemuxer([0] * len(_ranks()))
    sps, pps, sei, idr = bitstream.nal_units(demuxer.buffers[0])
    aud = b"\x00\x00\x00\x01\x09\xf0"
    for order in ([sps, pps, sei, idr], [aud, sei, sps, pps, idr], [aud, sps, sei, pps, idr]):
        config, packet = VideoEncoding.split_codec_config(VideoEncoding.Codec.H264, b"".join(order))
        assert (config, packet) == (sps + pps, b"".join(nal for nal in order if nal not in (sps, pps)))
    # 3-byte start codes
    assert VideoEncoding.split_codec_config(VideoEncoding.Codec.H264, sei[1:] + sps[1:] + pps + idr) == (
        sps[1:] + pps,
        sei[1:] + idr,
    )
    with pytest.raises(ValueError, match="no parameter sets"):
        VideoEncoding.split_codec_config(VideoEncoding.Codec.H264, sei + idr)
    with pytest.raises(ValueError, match="not an Annex B byte stream"):
        VideoEncoding.split_codec_config(VideoEncoding.Codec.HEVC, b"\x01\x02")


def test_av1_sequence_header() -> None:
    fixture = np.load(_testdata("av1.npz"))
    first = fixture["packet_data"].tobytes()[: fixture["packet_sizes"][0]]
    temporal_delimiter = b"\x12\x00"
    config, packet = VideoEncoding.split_codec_config(VideoEncoding.Codec.AV1, temporal_delimiter + first)
    assert packet == temporal_delimiter + first
    assert first.startswith(config) and len(config) == 2 + config[1]
    assert VideoEncoding.parse(VideoEncoding.Codec.AV1, config).color.sample_range is VideoEncoding.Color.Range.LIMITED
    with pytest.raises(ValueError, match="without size fields"):
        VideoEncoding.split_codec_config(VideoEncoding.Codec.AV1, b"\x10")
