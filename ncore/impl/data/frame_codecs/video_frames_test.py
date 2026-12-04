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

"""Video decoder registry, reference YUV to RGB conversions, and the GOP-wise decoding of video frames"""

from __future__ import annotations

import dataclasses
import threading
import time
import unittest
import unittest.mock

from typing import Dict, List, Sequence

import numpy as np

from ncore.impl.data.frame_codecs import registry
from ncore.impl.data.frame_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.frame_codecs.video_frames import VideoDecoder, VideoFrameCache, video_decoders
from ncore.impl.data.types import CPU_DEVICE, Device, DLPackArray


ENCODING = VideoEncoding(
    codec=VideoEncoding.Codec.H264,
    codec_config=b"config",
    width=4,
    height=2,
    chroma_format=VideoEncoding.ChromaFormat.YUV420,
    bit_depth=8,
    color=VideoEncoding.Color(),
)


class FakeVideoDecoder:
    """Decodes every wanted frame to an image filled with its tag, recording the clips it decoded"""

    def __init__(
        self, device: Device = CPU_DEVICE, extra_tags: Sequence[int] = (), drop: bool = False, offset: int = 0
    ) -> None:
        self._device = device
        self._offset = offset
        self.clips: List[EncodedVideoClip] = []
        self._extra_tags = extra_tags
        self._drop = drop

    @property
    def device(self) -> Device:
        return self._device

    def supports(self, encoding: VideoEncoding) -> bool:
        return encoding.codec is VideoEncoding.Codec.H264

    def decode(self, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
        self.clips.append(clip)
        tags = sorted(clip.wanted)[: -1 if self._drop else None]
        return {t: np.full((2, 4, 3), (t + self._offset) % 256, dtype=np.uint8) for t in [*tags, *self._extra_tags]}


class FakeClipSource:
    """Clips of a video of 3 GOPs of 4 frames each (frame index // 4 = GOP)"""

    def __init__(self) -> None:
        self.requests: List[List[int]] = []

    def get_frame_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        self.requests.append(list(frame_indices))
        by_gop: Dict[int, List[int]] = {}
        for f in frame_indices:
            by_gop.setdefault(f // 4, []).append(f)
        return [
            EncodedVideoClip(
                ENCODING,
                tuple((t, b"x") for t in range(4 * gop, 4 * gop + 4)),
                frozenset(f for f in frames),
            )
            for gop, frames in sorted(by_gop.items())
        ]

    def gop_of_frame(self, frame_index: int) -> int:
        return frame_index // 4

    def frames_of_gop(self, gop: int) -> Sequence[int]:
        return range(4 * gop, 4 * gop + 4)


class TestVideoDecoderRegistry(unittest.TestCase):
    def tearDown(self) -> None:
        video_decoders.set_default(None)

    def test_registry(self) -> None:
        video_decoders.register("test-fake-video", FakeVideoDecoder)
        with self.assertRaisesRegex(ValueError, "test-fake-video"):
            video_decoders.register("test-fake-video", lambda: FakeVideoDecoder())
        self.assertIsInstance(video_decoders.create("test-fake-video"), FakeVideoDecoder)
        self.assertIsInstance(FakeVideoDecoder(), VideoDecoder)
        self.assertIn("test-fake-video", video_decoders.names)

    def test_resolution(self) -> None:
        explicit, default = FakeVideoDecoder(), FakeVideoDecoder()
        video_decoders.set_default(default)
        self.assertIs(video_decoders.resolve(ENCODING), default)
        self.assertIs(video_decoders.resolve(ENCODING, explicit), explicit)
        with self.assertRaisesRegex(LookupError, "av1"):
            video_decoders.resolve(dataclasses.replace(ENCODING, codec=VideoEncoding.Codec.AV1))

    def test_no_video_decoder_available(self) -> None:
        """Without a configured decoder, the built-in decoder is only used if installed (never a silent fallback)"""
        with unittest.mock.patch.object(video_decoders, "_builtin_decoder", return_value=None):
            with self.assertRaisesRegex(LookupError, "nvidia-ncore\\[video\\]"):
                video_decoders.resolve(ENCODING)

    def test_builtin_decoder_is_created_by_name_without_importing_it(self) -> None:
        """The built-in decoder registers lazily: creating it by name imports its (optional) module"""
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(registry.importlib, "import_module") as import_module:
                import_module.side_effect = lambda name: video_decoders.register("pynvvideocodec", FakeVideoDecoder)
                self.assertIsInstance(video_decoders.create("pynvvideocodec"), FakeVideoDecoder)
                import_module.assert_called_once_with("ncore.impl.data.frame_codecs.nvc")
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(registry.importlib, "import_module", side_effect=ImportError("missing")):
                with self.assertRaisesRegex(KeyError, "nvidia-ncore\\[video\\]"):
                    video_decoders.create("pynvvideocodec")


class TestVideoFrameCache(unittest.TestCase):
    def test_batch_decodes_each_gop_once(self) -> None:
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frames = VideoFrameCache(source, max_cached_gops=0).decode([9, 1, 2, 10, 5], decoder)

        self.assertEqual(list(frames), [9, 1, 2, 10, 5])
        for index, image in frames.items():
            self.assertEqual(int(np.asarray(image)[0, 0, 0]), index)
        self.assertEqual([sorted(c.wanted) for c in decoder.clips], [[1, 2], [5], [9, 10]])

    def test_sequential_access_hits_the_cache(self) -> None:
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)

        for index in range(12):
            self.assertEqual(int(np.asarray(frame_cache.decode([index], decoder)[index])[0, 0, 0]), index)
        # sequential reads (within the GOP of the previous read, or the next GOP) decode the rest of their GOP at once
        self.assertEqual([sorted(c.wanted) for c in decoder.clips], [[0], [1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        # cached GOPs (the two most recent) are not decoded again, evicted ones are
        frame_cache.decode([6, 9], decoder)
        self.assertEqual(len(decoder.clips), 4)
        frame_cache.decode([0], decoder)
        self.assertEqual(len(decoder.clips), 5)

    def test_random_access_decodes_only_the_wanted_frames(self) -> None:
        """Random reads decode (and cache) the wanted frames only, not their whole GOPs"""
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        for index in (9, 1, 10, 6):
            frame_cache.decode([index], decoder)
        self.assertEqual([sorted(c.wanted) for c in decoder.clips], [[9], [1], [10], [6]])
        frame_cache.decode([10], decoder)  # (cached)
        self.assertEqual(len(decoder.clips), 4)

    def test_cache_never_serves_frames_of_other_decoders(self) -> None:
        """Frames cached for a decoder are never served to another decoder with the same object id (ids of
        garbage-collected decoders are reused)"""
        source = FakeClipSource()
        frame_cache = VideoFrameCache(source, max_cached_gops=8)
        first, second = FakeVideoDecoder(offset=1), FakeVideoDecoder(offset=2)
        frame_cache.decode([0], first)
        # (simulate the reuse of the first decoder's id by the second decoder)
        with unittest.mock.patch(f"{VideoFrameCache.__module__}.id", create=True, side_effect=lambda o: 42):
            frame_cache = VideoFrameCache(source, max_cached_gops=8)
            frame_cache.decode([0], first)
            self.assertEqual(int(np.asarray(frame_cache.decode([0], second)[0])[0, 0, 0]), 2)

    def test_cache_is_per_decoder(self) -> None:
        source = FakeClipSource()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        first, second = FakeVideoDecoder(), FakeVideoDecoder()
        frame_cache.decode([0], first)
        frame_cache.decode([0], second)
        self.assertEqual((len(first.clips), len(second.clips)), (1, 1))

    def test_concurrent_reads_of_a_gop_decode_it_once_at_a_time(self) -> None:
        """Reads of frames of a GOP being decoded wait for that decode instead of decoding the GOP concurrently, then
        decode the rest of the GOP at once (e.g., the frames of a batch fanned out on a thread pool)"""
        source, decoding, release = FakeClipSource(), threading.Event(), threading.Event()

        class BlockingDecoder(FakeVideoDecoder):
            def decode(self, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
                decoding.set()
                self.released = release.wait(timeout=10)
                return super().decode(clip)

        decoder = BlockingDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        results: Dict[int, int] = {}

        def read(frame_index: int) -> None:
            results[frame_index] = int(np.asarray(frame_cache.decode([frame_index], decoder)[frame_index])[0, 0, 0])

        first = threading.Thread(target=read, args=(1,))
        first.start()
        self.assertTrue(decoding.wait(timeout=10))  # (the first read is decoding)
        others = [threading.Thread(target=read, args=(f,)) for f in (2, 3)]
        for thread in others:
            thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (
            (reads := frame_cache._reads.get((id(decoder), 0))) is None or reads.count < 3
        ):
            time.sleep(0.001)
        self.assertEqual(frame_cache._reads[(id(decoder), 0)].count, 3)
        release.set()
        for thread in [first, *others]:
            thread.join(timeout=10)
        self.assertTrue(decoder.released)

        self.assertEqual(results, {1: 1, 2: 2, 3: 3})
        # (the first read decodes its frame, the next waiting read the rest of the GOP, the last finds its frame cached)
        self.assertEqual([sorted(c.wanted) for c in decoder.clips], [[1], [0, 2, 3]])
        self.assertEqual(frame_cache._reads, {})

    def test_decoders_must_return_exactly_the_wanted_frames(self) -> None:
        source = FakeClipSource()
        for decoder, message in (
            (FakeVideoDecoder(drop=True), "missing"),
            (FakeVideoDecoder(extra_tags=[-1]), "unexpected"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                VideoFrameCache(source, max_cached_gops=0).decode([1, 2], decoder)


if __name__ == "__main__":
    unittest.main()
