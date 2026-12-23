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

"""Demuxing of container files with PyAV only (the pyav extra, all Python versions; without PyNvVideoCodec): the
packets of the test data's annexb reference stream, as ``ffmpeg -c copy -bsf:v hevc_mp4toannexb`` writes it"""

import os

import numpy as np
import pytest

from python.runfiles import Runfiles

from ncore.data.camera_codecs import EncodedVideo, VideoEncoding
from ncore.impl.common import optional_deps


def _testdata(name: str) -> str:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    return os.path.abspath(runfiles.Rlocation(f"test-data-video/{name}") or "")


def test_pyav_demux_is_lossless() -> None:
    assert not optional_deps.NVDEC.available()  # (PyNvVideoCodec isn't a dependency of the target)
    video = EncodedVideo.create(_testdata("hevc_open_gop.mp4"))
    packets = list(video.packets())
    assert video.encoding.codec is VideoEncoding.Codec.HEVC and (video.encoding.width, video.encoding.height) == (
        192,
        144,
    )
    with open(_testdata("hevc_open_gop.annexb"), "rb") as f:
        assert video.codec_config + b"".join(p.data for p in packets) == f.read()
    fixture = np.load(_testdata("hevc_open_gop.npz"))
    assert [p.display_rank for p in packets] == list(fixture["packet_display_ranks"])
    assert [p.is_keyframe for p in packets] == list(fixture["packet_keyframes"])


@pytest.mark.parametrize("container", ["h264_bframes.mp4", "av1.mp4", "av1.ivf", "av1_10bit.mkv", "hevc_10bit.mkv"])
def test_pyav_demux_of_the_fixtures(container: str) -> None:
    """The containers demux to their fixture's stream: encoding, keyframes and display order (the packets themselves:
    byte-identical with PyNvVideoCodec's demuxer, demux_test.py)"""
    fixture = np.load(_testdata(container.rsplit(".", 1)[0] + ".npz"))
    video = EncodedVideo.create(_testdata(container))
    packets = list(video.packets())
    assert video.encoding == VideoEncoding.parse(video.encoding.codec, fixture["codec_config"].tobytes())
    assert [p.display_rank for p in packets] == list(fixture["packet_display_ranks"])
    assert [p.is_keyframe for p in packets] == list(fixture["packet_keyframes"])
