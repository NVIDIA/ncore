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

"""The NVDEC video decoder on the test videos (requires an NVIDIA GPU)"""

import dataclasses
import hashlib
import json
import multiprocessing
import os
import pickle
import tempfile

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest
import torch

from python.runfiles import Runfiles
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs import nvc
from ncore.impl.data.camera_codecs.decoders import _video_decoder
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.v4.components import (
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("NCORE_NO_GPU_TESTS") == "1" or not torch.cuda.is_available(), reason="requires a GPU (NVDEC)"
)

FIXTURES = ["h264_bframes", "h264_open_gop_bpyramid", "hevc_closed_gop", "hevc_open_gop", "av1"]


class _NV12(YuvToRgb):
    """Returns the decoded NV12 samples instead of converting them (for bit-exact comparisons of the decoded YUV)"""

    def nv12(self, nv12: torch.Tensor, color: VideoEncoding.Color = VideoEncoding.Color()) -> torch.Tensor:
        return nv12.clone()


def _decoder() -> nvc.PyNvVideoCodecDecoder:
    return nvc.PyNvVideoCodecDecoder(conversion=_NV12())


def _fixture(name: str) -> Tuple[VideoEncoding, bytes, np.lib.npyio.NpzFile]:
    runfiles = Runfiles.Create()
    assert runfiles is not None
    with open(runfiles.Rlocation(f"test-data-video/{name}.json") or "") as f:
        meta = json.load(f)
    fixture = np.load(runfiles.Rlocation(f"test-data-video/{name}.npz") or "")
    config = fixture["codec_config"].tobytes()
    codec = VideoEncoding.Codec(meta["codec"])
    encoding = VideoEncoding(codec, meta["width"], meta["height"], color=VideoEncoding.Color.parse(codec, config))
    return encoding, config, fixture


def _write(name: str, decode_only: Sequence[int] = ()) -> Tuple[VideoCameraSensorComponent.Reader, List[str]]:
    """Stores a fixture (the given display ranks as decode-only packets), returning the reader and reference YUV md5s
    by frame index"""
    encoding, config, fixture = _fixture(name)
    data, offsets = fixture["packet_data"].tobytes(), np.cumsum([0, *fixture["packet_sizes"]])
    packets = [
        VideoPacket(
            data[offsets[i] : offsets[i + 1]],
            bool(keyframe),
            int(rank),
            None if rank in decode_only else np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        for i, (keyframe, rank) in enumerate(zip(fixture["packet_keyframes"], fixture["packet_display_ranks"]))
    ]
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), name, name, HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera").store_video(encoding, config, packets)
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(VideoCameraSensorComponent.Reader)
    md5 = [str(m) for rank, m in enumerate(fixture["yuv_md5"]) if rank not in decode_only]
    return reader["camera"], md5


def _md5(image: DLPackArray) -> str:
    return hashlib.md5(np.ascontiguousarray(np.from_dlpack(image)).tobytes()).hexdigest()


def _decode(decoder: nvc.PyNvVideoCodecDecoder, clips: List[EncodedVideoClip]) -> Dict[int, str]:
    return {f: _md5(image) for clip in clips for f, image in zip(clip.wanted_frame_indices, decoder.decode_clip(clip))}


@pytest.mark.parametrize("name", FIXTURES)
def test_bit_exact_yuv(name: str) -> None:
    """All frames decode to the reference YUV, as a whole, as sparse subsets (in wanted order) and one by one"""
    reader, reference = _write(name)
    decoder = _decoder()
    count = reader.frames_count
    assert count == len(reference)
    for wanted in (list(range(count)), list(range(1, count, 3)), [count - 1, 2, 1, 5]):
        assert _decode(decoder, reader.get_encoded_video_clips(wanted)) == {f: reference[f] for f in wanted}
    if name in ("h264_open_gop_bpyramid", "hevc_open_gop"):
        assert any(start != gop for gop, start in enumerate(reader._gop_decode_start))


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("case", ["last", "last_three", "leading_and_last", "middle"])
def test_decode_only_packets(name: str, case: str) -> None:
    """Decode-only packets are decoded but not returned, wherever they are in display order (with a shared decoder
    and fresh ones: decoders keep state across clips)"""
    count = len(_fixture(name)[2]["yuv_md5"])
    decode_only = {
        "last": [count - 1],
        "last_three": [count - 3, count - 2, count - 1],
        "leading_and_last": [0, 1, count - 2, count - 1],
        "middle": [count - 6],
    }[case]
    reader, reference = _write(name, decode_only)
    shared = _decoder()
    for wanted in (list(range(reader.frames_count)), [reader.frames_count - 1], list(range(1, reader.frames_count, 2))):
        clips = reader.get_encoded_video_clips(wanted)
        expected = {f: reference[f] for f in wanted}
        assert _decode(shared, clips) == expected
        assert {f: m for clip in clips for f, m in _decode(_decoder(), [clip]).items()} == expected


@pytest.mark.parametrize("device_output", [False, True])
def test_rgb_reads(device_output: bool) -> None:
    """Reads return the reference conversion of the decoded YUV (CPU or GPU memory), with sequential reads cached"""
    reader, _ = _write("hevc_open_gop")
    _, _, fixture = _fixture("hevc_open_gop")
    decoder = nvc.PyNvVideoCodecDecoder(device_output=device_output)
    last = reader.frames_count - 1
    image = reader.get_image(int(reader.frames_timestamps_us[last, 1]), decoders={"video": decoder})
    assert image.shape == (144, 192, 3)
    assert image.__dlpack_device__()[0] == (2 if device_output else 1)
    nv12 = torch.from_numpy(np.concatenate([fixture["last_y"], fixture["last_uv"].reshape(72, 192)]))
    assert torch.equal(torch.from_dlpack(image).cpu(), YuvToRgb().nv12(nv12))
    # (writes through DLPack don't change the cached image, also in GPU memory)
    torch.from_dlpack(image).zero_()
    again = reader.get_image(int(reader.frames_timestamps_us[last, 1]), decoders={"video": decoder})
    assert torch.equal(torch.from_dlpack(again).cpu(), YuvToRgb().nv12(nv12))
    full = nvc.PyNvVideoCodecDecoder(conversion=YuvToRgb(range=YuvToRgb.Range.FULL))
    (clip,) = reader.get_encoded_video_clips([last])
    expected = YuvToRgb(range=YuvToRgb.Range.FULL).nv12(nv12)
    assert torch.equal(torch.from_dlpack(full.decode_clip(clip)[0]), expected)


def test_pickled_decoders_decode() -> None:
    """Decoders pickle (e.g., to spawned data loader workers) without their sessions"""
    reader, reference = _write("h264_bframes")
    decoder = _decoder()
    (clip,) = reader.get_encoded_video_clips([3])
    _decode(decoder, [clip])
    copy = pickle.loads(pickle.dumps(decoder))
    assert copy._sessions == {} and _decode(copy, [clip]) == {3: reference[3]}


def test_builtin_decoder() -> None:
    reader, _ = _write("h264_bframes")
    assert isinstance(_video_decoder(reader.video_encoding, None), nvc.PyNvVideoCodecDecoder)
    assert not _decoder().supports(dataclasses.replace(reader.video_encoding, bit_depth=10))


def test_failed_decodes_drop_their_session() -> None:
    reader, reference = _write("h264_bframes")
    decoder = _decoder()
    (clip,) = reader.get_encoded_video_clips([3])
    decoder._conversion = None  # ty: ignore[invalid-assignment]  (fails while decoding)
    with pytest.raises(AttributeError):
        decoder.decode_clip(clip)
    assert decoder._sessions == {}
    decoder._conversion = _NV12()
    assert _decode(decoder, [clip]) == {3: reference[3]}


_FORKED: Dict[str, Tuple[nvc.PyNvVideoCodecDecoder, EncodedVideoClip]] = {}


def _decode_in_fork() -> str:
    decoder, clip = _FORKED["decoding"]
    try:
        decoder.decode_clip(clip)
    except RuntimeError as error:
        return str(error)
    return "decoded"


def test_forked_processes_fail_clearly() -> None:
    """Processes forked after the parent used CUDA can't decode: a clear error instead of CUDA errors / crashes"""
    reader, _ = _write("h264_bframes")
    (clip,) = reader.get_encoded_video_clips([0])
    _FORKED["decoding"] = (_decoder(), clip)
    _decode_in_fork()  # (uses CUDA in this process)
    with multiprocessing.get_context("fork").Pool(1) as pool:
        assert "forked after the parent used the GPU" in pool.apply(_decode_in_fork)
