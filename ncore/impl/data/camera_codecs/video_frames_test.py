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
import pickle
import subprocess
import sys
import threading
import time
import unittest.mock

from typing import Dict, List, Sequence

import numpy as np
import pytest

from ncore.impl.data.camera_codecs import decoders, nvc
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.types import DLPackArray


ENCODING = VideoEncoding(VideoEncoding.Codec.H264, 4, 2)


class FakeDecoder:
    """Decodes each wanted frame to an image filled with its frame index, recording the clips"""

    def __init__(self) -> None:
        self.clips: List[EncodedVideoClip] = []

    def supports(self, encoding: VideoEncoding) -> bool:
        return encoding.codec is VideoEncoding.Codec.H264

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        return [np.full((2, 4, 3), frame, dtype=np.uint8) for frame in clip.wanted_frame_indices]

    def wanted(self) -> List[List[int]]:
        return [list(clip.wanted_frame_indices) for clip in self.clips]


class FakeSource:
    """A video of 3 GOPs of 4 frames each"""

    def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        by_gop: Dict[int, List[int]] = {}
        for frame in frame_indices:
            by_gop.setdefault(frame // 4, []).append(frame)
        return [
            EncodedVideoClip(ENCODING, b"", tuple((f, f, b"x") for f in range(4 * gop, 4 * gop + 4)), tuple(frames))
            for gop, frames in sorted(by_gop.items())
        ]

    def _gop_of_frame(self, frame_index: int) -> int:
        return frame_index // 4

    def _frames_of_gop(self, gop: int) -> Sequence[int]:
        return range(4 * gop, 4 * gop + 4)


def _values(images: Dict[int, DLPackArray]) -> Dict[int, int]:
    return {frame: int(np.asarray(image)[0, 0, 0]) for frame, image in images.items()}


def test_batch_decodes_each_gop_once() -> None:
    decoder = FakeDecoder()
    images = VideoFrameCache(FakeSource()).decode_images([9, 1, 2, 10, 5], decoder)
    assert list(images) == [9, 1, 2, 10, 5]
    assert _values(images) == {f: f for f in images}
    assert decoder.wanted() == [[1, 2], [5], [9, 10]]


def test_sequential_reads_decode_each_gop_once() -> None:
    decoder = FakeDecoder()
    cache = VideoFrameCache(FakeSource())
    for frame in range(12):
        assert _values(cache.decode_images([frame], decoder)) == {frame: frame}
    assert decoder.wanted() == [[0], [1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    cache.decode_images([6, 9], decoder)  # (the 2 most recent GOPs are cached)
    assert len(decoder.clips) == 4
    cache.decode_images([0], decoder)  # (evicted)
    assert len(decoder.clips) == 5
    # (random reads decode the requested frames only; each decoder has its own images)
    other = FakeDecoder()
    cache.decode_images([2], other)
    assert other.wanted() == [[2]]


def test_cache_never_serves_images_of_another_decoder_with_the_same_id() -> None:
    first, second = FakeDecoder(), FakeDecoder()
    with unittest.mock.patch(f"{VideoFrameCache.__module__}.id", create=True, side_effect=lambda o: 42):
        cache = VideoFrameCache(FakeSource())
        cache.decode_images([0], first)
        cache.decode_images([0], second)
    assert len(second.clips) == 1


def test_concurrent_reads_of_a_gop_wait_for_its_decode() -> None:
    decoding, release = threading.Event(), threading.Event()

    class BlockingDecoder(FakeDecoder):
        def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
            decoding.set()
            assert release.wait(timeout=10)
            return super().decode_clip(clip)

    decoder = BlockingDecoder()
    cache = VideoFrameCache(FakeSource())
    results: Dict[int, int] = {}

    def read(frame: int) -> None:
        results.update(_values(cache.decode_images([frame], decoder)))

    threads = [threading.Thread(target=read, args=(1,))]
    threads[0].start()
    assert decoding.wait(timeout=10)
    threads += [threading.Thread(target=read, args=(frame,)) for frame in (2, 3)]
    for thread in threads[1:]:
        thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and cache._reads[(id(decoder), 0)].count < 3:
        time.sleep(0.001)
    release.set()
    for thread in threads:
        thread.join(timeout=10)
    assert results == {1: 1, 2: 2, 3: 3}
    # (the first read decodes its frame, the next waiting one the rest of the GOP, the last finds its image cached)
    assert decoder.wanted() == [[1], [0, 2, 3]]
    assert cache._reads == {}


def test_forked_processes_reset_the_cache() -> None:
    decoder = FakeDecoder()
    cache = VideoFrameCache(FakeSource())
    cache.decode_images([0], decoder)
    with unittest.mock.patch.object(os, "getpid", return_value=os.getpid() + 1):
        cache.decode_images([0], decoder)
    assert len(decoder.clips) == 2


def test_decoders_return_one_image_per_wanted_frame() -> None:
    class DroppingDecoder(FakeDecoder):
        def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
            return super().decode_clip(clip)[:-1]

    with pytest.raises(RuntimeError, match="returned 1 images for 2 wanted frames"):
        VideoFrameCache(FakeSource()).decode_images([1, 2], DroppingDecoder())


def test_video_decoder_resolution() -> None:
    decoder = FakeDecoder()
    assert decoders._video_decoder(ENCODING, {"video": decoder}) is decoder
    with pytest.raises(LookupError, match="doesn't support av1"):
        decoders._video_decoder(VideoEncoding(VideoEncoding.Codec.AV1, 4, 2), {"video": decoder})
    decoders._builtin_video_decoder.cache_clear()
    try:
        with unittest.mock.patch.object(nvc.importlib, "import_module", side_effect=ImportError) as imported:
            for _ in range(2):
                with pytest.raises(LookupError, match=r"nvidia-ncore\[video\]"):
                    decoders._video_decoder(ENCODING, {"image": unittest.mock.Mock()})
        imported.assert_called_once()  # (the failed import is not retried on every read)
    finally:
        decoders._builtin_video_decoder.cache_clear()


def test_builtin_video_decoder_is_imported_lazily() -> None:
    """The package imports without the "video" extra (nor torch); constructing the decoder without it raises"""
    code = (
        "import sys, ncore.data.camera_codecs as codecs\n"
        "assert codecs.PyNvVideoCodecDecoder\n"
        "print(sorted(m for m in ('PyNvVideoCodec', 'torch') if m in sys.modules))\n"
    )
    # (the import path of the test, without directories of modules, e.g., ncore/impl/data with its types.py)
    path = [entry for entry in sys.path if not os.path.isfile(os.path.join(entry, "types.py"))]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr
    with unittest.mock.patch.object(nvc.importlib, "import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"pip install nvidia-ncore\[video\]"):
            nvc.PyNvVideoCodecDecoder()


def test_builtin_video_decoder_needs_cuda_and_pickles() -> None:
    """Without CUDA (e.g., CPU-only torch) the decoder can't be created; decoders pickle without their sessions"""
    torch = pytest.importorskip("torch")
    module = unittest.mock.Mock()
    with unittest.mock.patch.object(nvc.importlib, "import_module", return_value=module):
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(RuntimeError, match="requires CUDA"):
                nvc.PyNvVideoCodecDecoder()
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            decoder = nvc.PyNvVideoCodecDecoder(gpu=1, device_output=True)
        decoder._sessions[(1, VideoEncoding.Codec.H264, 4, 2)] = object()
        state = decoder.__getstate__()
        assert set(state) == {"_gpu", "_device_output", "_conversion"}
        restored = pickle.loads(pickle.dumps(state))
        copy = nvc.PyNvVideoCodecDecoder.__new__(nvc.PyNvVideoCodecDecoder)
        copy.__setstate__(restored)
    assert (copy._gpu, copy._device_output, copy._conversion, copy._sessions) == (1, True, decoder._conversion, {})
    assert copy._nvc is module and copy._lock is not decoder._lock
