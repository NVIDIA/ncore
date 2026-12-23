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

"""The test videos of the video decoder tests (test-only): stored as video cameras, with their reference decodes"""

import atexit
import hashlib
import json
import shutil
import tempfile

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import torch

from python.runfiles import Runfiles
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding, VideoPacket
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


#: The fixtures the video decoders decode bit-exactly as the reference (av1_film_grain: with film grain synthesis; of
#: more than 8 bits: the decoded P016 samples, compared to the fixture's P016 reference)
FIXTURES = [
    "h264_bframes",
    "h264_open_gop_bpyramid",
    "hevc_closed_gop",
    "hevc_open_gop",
    "av1",
    "av1_film_grain",
    "hevc_10bit",
    "hevc_12bit",
    "av1_10bit",
]


#: Fixtures NVDEC doesn't decode (10-bit H.264 on most GPUs; forward key frames may crash it)
FIXTURES_BEYOND_NVDEC = ["h264_10bit", "av1_fwd_kf"]


class NV12(YuvToRgb):
    """Returns the decoded NV12 samples instead of converting them (for bit-exact comparisons of the decoded YUV)"""

    def nv12(self, nv12: torch.Tensor, color: Optional[VideoEncoding.Color] = None) -> torch.Tensor:
        return nv12.clone()

    def p016(self, p016: torch.Tensor, bit_depth: int, color: Optional[VideoEncoding.Color] = None) -> torch.Tensor:
        # The samples as little-endian 16-bit bytes (the reference's layout), of samples of any integer type (16-bit
        # samples as int16 views, or int32)
        samples = p016.to(torch.int32) & 0xFFFF
        low, high = (samples & 0xFF).to(torch.uint8), (samples >> 8).to(torch.uint8)
        return torch.stack([low, high], dim=-1).reshape(p016.shape[0], -1)


def load_fixture(name: str) -> Tuple[VideoEncoding, bytes, np.lib.npyio.NpzFile]:
    """Returns the encoding, codec configuration and packets / reference of a fixture"""
    runfiles = Runfiles.Create()
    assert runfiles is not None
    with open(runfiles.Rlocation(f"test-data-video/{name}.json") or "") as f:
        meta = json.load(f)
    fixture = np.load(runfiles.Rlocation(f"test-data-video/{name}.npz") or "")
    config = fixture["codec_config"].tobytes()
    encoding = VideoEncoding.parse(VideoEncoding.Codec(meta["codec"]), config)
    assert (encoding.width, encoding.height) == (meta["width"], meta["height"])
    return encoding, config, fixture


def write_fixture(name: str, decode_only: Sequence[int] = ()) -> Tuple[CameraSensorComponent.Reader, List[str]]:
    """Stores a fixture (the given display ranks as decode-only packets), returning the reader and reference YUV md5s
    by frame index"""
    encoding, config, fixture = load_fixture(name)
    data, offsets = fixture["packet_data"].tobytes(), np.cumsum([0, *fixture["packet_sizes"]])
    frames = [
        CameraSensorComponent.VideoWriter._Frame(
            VideoPacket(data[offsets[i] : offsets[i + 1]], bool(keyframe), int(rank)),
            None if rank in decode_only else np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        for i, (keyframe, rank) in enumerate(zip(fixture["packet_keyframes"], fixture["packet_display_ranks"]))
    ]
    directory = tempfile.mkdtemp()
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    writer = SequenceComponentGroupsWriter(UPath(directory), name, name, HalfClosedInterval(0, 10**6), {})
    writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera")._store_packets(
        encoding, config, frames
    )
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(CameraSensorComponent.Reader)
    reference = fixture if encoding.bit_depth == 8 else reference_p016(name)
    md5 = [str(m) for rank, m in enumerate(reference["yuv_md5"]) if rank not in decode_only]
    return reader["camera"], md5


def reference_p016(name: str) -> np.lib.npyio.NpzFile:
    """The P016 reference decode of a fixture of more than 8 bits"""
    runfiles = Runfiles.Create()
    assert runfiles is not None
    return np.load(runfiles.Rlocation(f"test-data-video/{name}.p016.npz") or "")


def md5(image: DLPackArray) -> str:
    """Returns the MD5 digest of an image's samples (CPU memory: numpy arrays, or DLPack arrays with numpy >= 1.22)"""
    array = image if isinstance(image, np.ndarray) else np.from_dlpack(image)
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()


class VideoByFrameIndex:
    """The video storage of a video camera's reader, addressed by frame index (the frame numbering of clips) instead of
    end-of-frame timestamps: test helper of the decoder tests"""

    def __init__(self, reader: CameraSensorComponent.Reader) -> None:
        assert reader.video_storage is not None
        self.storage = reader.video_storage
        self._end_us = [int(timestamp_us) for timestamp_us in reader.frames_timestamps_us[:, 1]]
        self._index = {timestamp_us: index for index, timestamp_us in enumerate(self._end_us)}

    def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        return self.storage.get_encoded_video_clips([self._end_us[index] for index in frame_indices])

    def gop_of_frame(self, frame_index: int) -> int:
        return self.storage.gop_of_frame(self._end_us[frame_index])

    def frames_of_gop(self, gop: int) -> List[int]:
        return [self._index[timestamp_us] for timestamp_us in self.storage.frames_of_gop(gop)]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.storage, name)
