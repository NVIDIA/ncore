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

import os
import shutil
import subprocess
import tempfile

from types import SimpleNamespace
from typing import Iterator, List, Optional
from unittest import mock

import numpy as np
import pytest

from python.runfiles import Runfiles

from ncore.data.camera_codecs import VideoEncoding
from tools.data_converter import video_passthrough
from tools.data_converter.video_passthrough import PassthroughVideo, _split_codec_config, decode_rgb_images


NO_GPU = os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE")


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

    def Width(self) -> int:
        return 192

    def Height(self) -> int:
        return 144

    def ChromaFormat(self) -> str:
        return "cudaVideoChromaFormat.420"

    def BitDepth(self) -> int:
        return 8


def _ranks() -> np.ndarray:
    return np.load(_testdata("h264_bframes.npz"))["packet_display_ranks"]


def test_demux_is_lossless() -> None:
    """The packets are the container's bitstream unchanged (the reference: ffmpeg -c copy -bsf:v hevc_mp4toannexb,
    which prepends the parameter sets to the first packet)"""
    video = PassthroughVideo(_testdata("hevc_open_gop.mp4"))
    packets = list(video.packets(lambda rank: None))
    assert video.encoding == VideoEncoding(
        VideoEncoding.Codec.HEVC,
        192,
        144,
        color=VideoEncoding.Color(VideoEncoding.Color.Matrix.BT709, VideoEncoding.Color.Range.LIMITED),
    )
    with open(_testdata("hevc_open_gop.annexb"), "rb") as f:
        assert video.codec_config + b"".join(p.data for p in packets) == f.read()
    fixture = np.load(_testdata("hevc_open_gop.npz"))
    assert [p.display_rank for p in packets] == list(fixture["packet_display_ranks"])
    assert [p.is_keyframe for p in packets] == list(fixture["packet_keyframes"])


def test_display_ranks_from_timestamps() -> None:
    """B-frames: decode order differs from display order, which the presentation timestamps give"""
    ranks = _ranks()
    assert list(ranks) != sorted(ranks)
    with mock.patch.object(video_passthrough._nvc, "CreateDemuxer", _FakeDemuxer([int(r) * 512 for r in ranks])):
        video = PassthroughVideo("fake.mp4")
        timestamps = {}
        packets = list(video.packets(lambda rank: timestamps.setdefault(rank, np.array([rank, rank + 1], np.uint64))))
    assert [p.display_rank for p in packets] == list(ranks)
    assert all(p.frame_timestamps_us is timestamps[p.display_rank] for p in packets)


def test_missing_timestamps_are_rejected() -> None:
    for missing in (None, video_passthrough._AV_NOPTS_VALUE):
        pts: List[Optional[int]] = [int(r) for r in _ranks()]
        pts[3] = missing
        with mock.patch.object(video_passthrough._nvc, "CreateDemuxer", _FakeDemuxer(pts)):
            with pytest.raises(ValueError, match="packet 3 of fake.mp4 has no presentation timestamp"):
                PassthroughVideo("fake.mp4")


def test_packets_are_read_lazily() -> None:
    demuxer = _FakeDemuxer([int(r) for r in _ranks()])
    with mock.patch.object(video_passthrough._nvc, "CreateDemuxer", demuxer):
        video = PassthroughVideo("fake.mp4")
        demuxer.read = 0
        next(video.packets(lambda rank: None))
    assert demuxer.read == 1


def test_parameter_sets_after_other_nal_units() -> None:
    """Parameter sets split off wherever they are (access unit delimiters / SEI units commonly come first)"""
    demuxer = _FakeDemuxer([0] * len(_ranks()))
    sps, pps, sei, idr = video_passthrough._nal_units(demuxer.buffers[0])
    aud = b"\x00\x00\x00\x01\x09\xf0"
    for order in ([sps, pps, sei, idr], [aud, sei, sps, pps, idr], [aud, sps, sei, pps, idr]):
        config, packet = _split_codec_config(VideoEncoding.Codec.H264, b"".join(order))
        assert (config, packet) == (sps + pps, b"".join(nal for nal in order if nal not in (sps, pps)))
    # (3-byte start codes)
    assert _split_codec_config(VideoEncoding.Codec.H264, sei[1:] + sps[1:] + pps + idr) == (
        sps[1:] + pps,
        sei[1:] + idr,
    )
    with pytest.raises(ValueError, match="no parameter sets"):
        _split_codec_config(VideoEncoding.Codec.H264, sei + idr)


def test_av1_sequence_header() -> None:
    fixture = np.load(_testdata("av1.npz"))
    first = fixture["packet_data"].tobytes()[: fixture["packet_sizes"][0]]
    temporal_delimiter = b"\x12\x00"
    config, packet = _split_codec_config(VideoEncoding.Codec.AV1, temporal_delimiter + first)
    assert packet == temporal_delimiter + first
    assert first.startswith(config) and len(config) == 2 + config[1]
    assert VideoEncoding.Color.parse(VideoEncoding.Codec.AV1, config).range is VideoEncoding.Color.Range.LIMITED


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
def test_decode_rgb_images_in_display_order() -> None:
    """The images come in display order: their timestamps (here the frame indices) are increasing"""
    images = list(decode_rgb_images(_testdata("hevc_open_gop.mp4")))
    assert len(images) == 24 and images[0].shape == (144, 192, 3)
    # (the fixture's frames are a moving pattern: each image is closest to its display neighbours)
    distances = [[int(np.abs(a.astype(int) - b).sum()) for b in images] for a in images]
    for index in range(1, 23):
        others = sorted(range(24), key=lambda other: distances[index][other])[1:3]
        assert sorted(others) == [index - 1, index + 1], index


def _h264_bframes_mp4(directory: str) -> str:
    """An MP4 of H.264 with B-frames (the fixtures have no such container; made with ffmpeg)"""
    path = os.path.join(directory, "h264_bframes.mp4")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=192x144:rate=30", "-frames:v", "24"]
        + ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-bf", "3", "-g", "12", path],
        check=True,
    )
    return path


@pytest.mark.skipif(NO_GPU, reason="requires a GPU (NVDEC)")
@pytest.mark.parametrize(
    "video",
    [
        "hevc_open_gop.mp4",
        pytest.param(
            "h264_bframes.mp4", marks=pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="requires ffmpeg")
        ),
    ],
)
def test_decode_rgb_images_equal_simple_decoder(video: str) -> None:
    """The images are bit-equal to the images the converter decoded before (SimpleDecoder indexing, correct with the
    locked PyNvVideoCodec)"""
    with tempfile.TemporaryDirectory() as directory:
        path = _testdata(video) if video.startswith("hevc") else _h264_bframes_mp4(directory)
        ranks = PassthroughVideo(path).display_ranks
        assert list(ranks) != sorted(ranks)
        simple = video_passthrough._nvc.SimpleDecoder(
            path, use_device_memory=False, output_color_type=video_passthrough._nvc.OutputColorType.RGB
        )
        # (copied: the decoder may reuse its output surfaces)
        expected = [np.array(np.from_dlpack(simple[index])) for index in range(len(ranks))]
        images = list(decode_rgb_images(path))
    assert len(images) == len(expected) == 24
    for index, (image, reference) in enumerate(zip(images, expected)):
        np.testing.assert_array_equal(image, reference, err_msg=f"frame {index}")
