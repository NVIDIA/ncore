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

"""Demuxing of container files for video cameras (PyNvVideoCodec's demuxer, no GPU, or PyAV's) and the splitting of
codec configurations off first packets"""

import dataclasses
import os
import shutil
import tempfile
import unittest.mock

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np
import pytest

from python.runfiles import Runfiles
from upath import UPath

from ncore.data.camera_codecs import EncodedVideo, VideoEncoding, VideoPacket
from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs import bitstream, demux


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
    return os.path.abspath(runfiles.Rlocation(f"test-data-video/{name}") or "")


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


@pytest.fixture(autouse=True)
def _in_a_directory_with_a_fake_container() -> Iterator[None]:
    """Tests run in a temporary directory with a file fake.mp4, the container of _FakeDemuxer"""
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        open("fake.mp4", "wb").close()
        try:
            yield
        finally:
            os.chdir(cwd)


def _fake_demuxing(demuxer: _FakeDemuxer) -> "unittest.mock._patch":
    module = SimpleNamespace(CreateDemuxer=demuxer)
    return unittest.mock.patch.object(optional_deps.importlib, "import_module", return_value=module)


def _only(module_name: str) -> "unittest.mock._patch":
    """Imports of optional dependencies other than ``module_name`` fail (e.g., only PyAV installed)"""
    import_module = optional_deps.importlib.import_module

    def imported(name: str, *args: Any) -> Any:
        if name in ("PyNvVideoCodec", "av") and name != module_name:
            raise ImportError(name)
        return import_module(name, *args)

    return unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=imported)


#: The test data's containers: H.264 with B-frames, HEVC open GOPs (8 bits) and 10 bits, H.264 10 bits, AV1 (8 / 10
#: bits) in MP4 and Matroska
CONTAINERS = [
    "h264_bframes.mp4",
    "h264_10bit.mkv",
    "hevc_open_gop.mp4",
    "hevc_10bit.mkv",
    "av1.mp4",
    "av1.mkv",
    "av1.ivf",
    "av1_10bit.mkv",
]


@pytest.mark.parametrize("container", CONTAINERS)
def test_pyav_and_pynvvideocodec_demux_identically(container: str) -> None:
    """Without PyNvVideoCodec, PyAV demuxes: the same encoding, codec configuration and packets, byte for byte (H.264 /
    HEVC: Annex B of the MP4 / Matroska stream, AV1: OBUs)"""
    path = _testdata(container)
    with _only("PyNvVideoCodec"):
        nv = EncodedVideo.create(path)
        nv_packets = list(nv.packets())
    _reset_optional_dependencies()
    with _only("av"):
        pyav = EncodedVideo.create(path)
        pyav_packets = list(pyav.packets())
    assert (pyav.encoding, pyav.codec_config, pyav._packet_count) == (nv.encoding, nv.codec_config, nv._packet_count)
    assert len(nv_packets) > 8 and pyav_packets == nv_packets


@pytest.mark.parametrize("module_name", ["PyNvVideoCodec", "av"])
def test_changed_files_raise(module_name: str) -> None:
    """The file is read again when the packets are: a file changed since create (e.g., overwritten by the next encode
    to the same path) raises instead of mixing two videos"""
    with tempfile.TemporaryDirectory() as directory, _only(module_name):
        path = os.path.join(directory, "video.mp4")
        shutil.copy(_testdata("h264_bframes.mp4"), path)
        video = EncodedVideo.create(path)
        assert len(list(video.packets())) == len(list(video.packets()))  # (unchanged: re-read)
        shutil.copy(_testdata("hevc_open_gop.mp4"), path)
        with pytest.raises(ValueError, match="video.mp4 changed since EncodedVideo.create"):
            list(video.packets())
        # (same size and modification time, another number of packets)
        shutil.copy(_testdata("h264_bframes.mp4"), path)
        demuxer = demux._NvDemuxer() if module_name == "PyNvVideoCodec" else demux._PyAvDemuxer()
        video = demux._DemuxedFile(path, demuxer).video()
        packets = [((lambda data=data(): data), key, pts) for data, key, pts in demuxer.packets(path)]
        for changed in (packets[:-1], packets + packets[-1:]):
            with unittest.mock.patch.object(demuxer, "packets", return_value=iter(changed)):
                with pytest.raises(ValueError, match=r"changed since EncodedVideo.create \(its number of packets\)"):
                    list(video.packets())


def _ranks() -> np.ndarray:
    return np.load(_testdata("h264_bframes.npz"))["packet_display_ranks"]


@pytest.mark.parametrize("path_type", [str, Path, UPath])
def test_demux_is_lossless(path_type: type) -> None:
    """The packets are the container's bitstream unchanged (the reference: ffmpeg -c copy -bsf:v hevc_mp4toannexb,
    which prepends the parameter sets to the first packet); paths of any kind"""
    video = EncodedVideo.create(path_type(_testdata("hevc_open_gop.mp4")))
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
    assert len(packets) == 24
    assert [p.display_rank for p in packets] == list(fixture["packet_display_ranks"])
    assert [p.is_keyframe for p in packets] == list(fixture["packet_keyframes"])


def test_display_ranks_from_timestamps() -> None:
    """B-frames: decode order differs from display order, which the presentation timestamps give"""
    ranks = _ranks()
    assert list(ranks) != sorted(ranks)
    with _fake_demuxing(_FakeDemuxer([int(r) * 512 for r in ranks])):
        video = EncodedVideo.create("fake.mp4")
        assert [packet.display_rank for packet in video.packets()] == list(ranks)


def test_missing_timestamps_are_rejected() -> None:
    for missing in (None, demux._NvDemuxer._AV_NOPTS_VALUE):
        pts: List[Optional[int]] = [int(r) for r in _ranks()]
        pts[3] = missing
        with _fake_demuxing(_FakeDemuxer(pts)):
            with pytest.raises(ValueError, match="packet 3 of fake.mp4 has no presentation timestamp"):
                EncodedVideo.create("fake.mp4")


def test_packets_are_read_lazily() -> None:
    demuxer = _FakeDemuxer([int(r) for r in _ranks()])
    with _fake_demuxing(demuxer):
        video = EncodedVideo.create("fake.mp4")
        demuxer.read = 0
        next(video.packets())
    assert demuxer.read == 1


def test_remote_paths_are_rejected() -> None:
    with pytest.raises(ValueError, match="is not a local file"):
        EncodedVideo.create(UPath("s3://bucket/camera.mp4"))


def test_demuxing_without_the_extras() -> None:
    """Without PyNvVideoCodec (the nvdec extra) and PyAV (the pyav extra), demuxing raises ImportError naming both"""
    with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError):
        with pytest.raises(
            optional_deps.OptionalDependencyError,
            match=r"Demuxing videos requires PyNvVideoCodec or PyAV: pip install nvidia-ncore\[nvdec\] or "
            r"nvidia-ncore\[pyav\]",
        ):
            EncodedVideo.create("fake.mp4")


def test_parameter_sets_after_other_nal_units() -> None:
    """Parameter sets split off wherever they are (access unit delimiters / SEI units commonly come first)"""
    demuxer = _FakeDemuxer([0] * len(_ranks()))
    sps, pps, sei, idr = bitstream.nal_units(demuxer.buffers[0])
    aud = b"\x00\x00\x00\x01\x09\xf0"
    for order in ([sps, pps, sei, idr], [aud, sei, sps, pps, idr], [aud, sps, sei, pps, idr]):
        config, packet = VideoEncoding._split_codec_config(VideoEncoding.Codec.H264, b"".join(order))
        assert (config, packet) == (sps + pps, b"".join(nal for nal in order if nal not in (sps, pps)))
    # 3-byte start codes
    assert VideoEncoding._split_codec_config(VideoEncoding.Codec.H264, sei[1:] + sps[1:] + pps + idr) == (
        sps[1:] + pps,
        sei[1:] + idr,
    )
    with pytest.raises(ValueError, match="no parameter sets"):
        VideoEncoding._split_codec_config(VideoEncoding.Codec.H264, sei + idr)
    with pytest.raises(ValueError, match="not an Annex B byte stream"):
        VideoEncoding._split_codec_config(VideoEncoding.Codec.HEVC, b"\x01\x02")


def test_av1_sequence_header() -> None:
    fixture = np.load(_testdata("av1.npz"))
    first = fixture["packet_data"].tobytes()[: fixture["packet_sizes"][0]]
    temporal_delimiter = b"\x12\x00"
    config, packet = VideoEncoding._split_codec_config(VideoEncoding.Codec.AV1, temporal_delimiter + first)
    assert packet == temporal_delimiter + first
    assert first.startswith(config) and len(config) == 2 + config[1]
    assert VideoEncoding.parse(VideoEncoding.Codec.AV1, config).color.sample_range is VideoEncoding.Color.Range.LIMITED
    with pytest.raises(ValueError, match="without size fields"):
        VideoEncoding._split_codec_config(VideoEncoding.Codec.AV1, b"\x10")


def _fixture_packets(name: str = "h264_bframes") -> Tuple[bytes, List[VideoPacket]]:
    """The codec configuration and packets (decode order, display ranks) of a fixture"""
    fixture = np.load(_testdata(f"{name}.npz"))
    data = fixture["packet_data"].tobytes()
    offsets = np.cumsum([0, *fixture["packet_sizes"]])
    packets = [
        VideoPacket(data[a:b], bool(key), int(rank))
        for a, b, key, rank in zip(
            offsets[:-1], offsets[1:], fixture["packet_keyframes"], fixture["packet_display_ranks"]
        )
    ]
    return fixture["codec_config"].tobytes(), packets


def _in_band(config: bytes, packets: List[VideoPacket], name: str) -> List[VideoPacket]:
    """The packets as encoders output them: the codec configuration in the first packet (AV1 fixtures keep it there)"""
    if name.startswith("av1"):
        # (AV1 key frames carry their sequence header)
        return packets
    return [dataclasses.replace(packets[0], data=config + packets[0].data), *packets[1:]]


def test_of_packets_equals_create() -> None:
    """The video of an encoder's packets (configuration in-band or given) is the demuxed video of the same stream"""
    demuxer = _FakeDemuxer([int(r) for r in _ranks()])
    with _fake_demuxing(demuxer):
        demuxed = EncodedVideo.create("fake.mp4")
        demuxed_packets = list(demuxed.packets())
    config, packets = _fixture_packets()
    for video in (
        EncodedVideo.of_packets(_in_band(config, packets, "h264"), codec_config=None),
        EncodedVideo.of_packets(packets, codec_config=config),
    ):
        assert (video.encoding, video.codec_config) == (demuxed.encoding, demuxed.codec_config)
        assert list(video.packets()) == demuxed_packets == list(video.packets())  # (re-iterable)


@pytest.mark.parametrize("name", ["h264_bframes", "hevc_open_gop", "av1"])
def test_of_packets_splits_the_codec_config_off(name: str) -> None:
    """The codec configuration in the first packet (as encoders output it) is split off, the codec detected"""
    config, packets = _fixture_packets(name)
    in_band = _in_band(config, packets, name)
    video = EncodedVideo.of_packets(in_band)
    codec = VideoEncoding.Codec(name.split("_")[0])
    assert video.encoding == VideoEncoding.parse(codec, config)
    stored = list(video.packets())
    assert stored[1:] == in_band[1:]
    if codec is VideoEncoding.Codec.AV1:
        # the sequence header OBU of the first packet, which stays complete
        assert stored[0] == in_band[0] and in_band[0].data.startswith(video.codec_config)
    else:
        # the parameter sets split off the first packet (other units, e.g. SEI, stay in it), nothing lost
        units = sorted(bitstream.nal_units(in_band[0].data))
        assert sorted(bitstream.nal_units(video.codec_config + stored[0].data)) == units
        assert VideoEncoding._split_codec_config(codec, in_band[0].data) == (video.codec_config, stored[0].data)


def test_of_packets_checks_the_stream() -> None:
    config, packets = _fixture_packets()
    with pytest.raises(ValueError, match="of no H.264, HEVC or AV1 stream"):
        EncodedVideo.of_packets(packets, codec_config=b"\x00\x00\x00\x01\x09\xf0")
    with pytest.raises(ValueError, match="carries no H.264 / HEVC parameter sets or AV1 sequence header"):
        EncodedVideo.of_packets(packets)
    with pytest.raises(ValueError, match="no packets"):
        EncodedVideo.of_packets([], codec_config=config)
    with pytest.raises(ValueError, match="must be a keyframe"):
        EncodedVideo.of_packets(packets[1:], codec_config=config)


def test_of_packets_reads_lazily() -> None:
    """Only the first packet is read up front; sequences and callables are read per pass, one-shot iterators once
    (a second pass raises)"""
    config, packets = _fixture_packets()
    read: List[int] = []

    def source() -> Iterator[VideoPacket]:
        for index, packet in enumerate(_in_band(config, packets, "h264")):
            read.append(index)
            yield packet

    video = EncodedVideo.of_packets(source())
    assert read == [0] and video.codec_config == config
    iterator = video.packets()
    next(iterator)
    assert read == [0]  # (the first packet, read up front)
    next(iterator)
    assert read == [0, 1]
    assert len(list(iterator)) == len(packets) - 2
    with pytest.raises(ValueError, match="one-shot iterator.* were read already"):
        video.packets()
    # callables: per pass, from the start
    read.clear()
    again = EncodedVideo.of_packets(source)
    assert list(again.packets()) == packets == list(again.packets())
    # (the first pass continues the iterator of the first packet, read up front)
    assert read == [*range(len(packets)), *range(len(packets))]


def test_frames_display_ranks_are_checked_while_read() -> None:
    """Display ranks must be 0 to N - 1, one per frame: repeated / out of range ranks and missing frames raise while
    the packets are read (stores)"""
    config, packets = _fixture_packets()
    timestamps = list(range(len(packets)))
    duplicate = EncodedVideo.of_packets(
        [*packets[:-1], dataclasses.replace(packets[-1], display_rank=0)], codec_config=config
    )
    with pytest.raises(ValueError, match="The display rank 0 is the rank of more than one packet"):
        list(duplicate._frames(timestamps))
    sparse = EncodedVideo.of_packets(
        [dataclasses.replace(packet, display_rank=2 * packet.display_rank) for packet in packets], codec_config=config
    )
    with pytest.raises(ValueError, match=r"display rank \d+ of a packet is outside of \[0, 24\)"):
        list(sparse._frames(timestamps))
    with pytest.raises(ValueError, match="has 23 packets, but 24 frame timestamps"):
        missing = [packet for packet in packets if packet.display_rank != 23]
        list(EncodedVideo.of_packets(missing, codec_config=config)._frames(timestamps))


def test_with_color() -> None:
    """with_color overrides the colour description, keeping the rest of the encoding and the packets"""
    config, packets = _fixture_packets()
    video = EncodedVideo.of_packets(packets, codec_config=config)
    full = video.with_color(sample_range=VideoEncoding.Color.Range.FULL)
    assert full.encoding == dataclasses.replace(
        video.encoding, color=dataclasses.replace(video.encoding.color, sample_range=VideoEncoding.Color.Range.FULL)
    )
    assert list(full.packets()) == packets and full.codec_config == config
    full_range: Any = "full"  # (values as stored work too)
    both = video.with_color(matrix=VideoEncoding.Color.Matrix.BT601, sample_range=full_range)
    assert both.encoding.color == VideoEncoding.Color(VideoEncoding.Color.Matrix.BT601, VideoEncoding.Color.Range.FULL)
    assert video.with_color().encoding == video.encoding
    with pytest.raises(ValueError):
        other: Any = "other"
        video.with_color(matrix=other)


def test_frames_by_display_order() -> None:
    """Frames are the packets in display order (B-frames: decode order isn't display order)"""
    config, packets = _fixture_packets()
    ranks = [packet.display_rank for packet in packets]
    assert ranks != sorted(ranks)
    timestamps = [1000 * (rank + 1) for rank in range(len(packets))]
    video = EncodedVideo.of_packets(packets, codec_config=config)
    assert [(packet.display_rank, timestamp) for packet, timestamp in video._frames(timestamps)] == [
        (rank, 1000 * (rank + 1)) for rank in ranks
    ]
    with pytest.raises(ValueError, match="outside of \\[0, 23\\)|has 24 packets, but 25"):
        list(video._frames(timestamps[:-1]))
    with pytest.raises(ValueError, match="has 24 packets, but 25 frame timestamps"):
        list(video._frames([*timestamps, 0]))
