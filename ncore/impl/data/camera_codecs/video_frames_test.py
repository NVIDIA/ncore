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

"""Video decoder registry, reference YUV to RGB conversions, and the GOP-wise decoding of the images of video frames"""

from __future__ import annotations

import dataclasses
import threading
import time
import unittest
import unittest.mock

from typing import Dict, List, Sequence

import numpy as np

from ncore.impl.data.camera_codecs import registry
from ncore.impl.data.camera_codecs.defaults import _decoders_for, get_default_decoders
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoDecoder, VideoFrameCache, video_decoders
from ncore.impl.data.types import Device, DLPackArray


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
    """Decodes every wanted frame to an image filled with its frame index (+ offset), recording the clips it
    decoded (drop: omits the image of the last wanted frame, extra_tags: appends images)"""

    def __init__(
        self,
        device: Device = Device.CPU,
        extra_tags: Sequence[int] = (),
        drop: bool = False,
        offset: int = 0,
        codec: VideoEncoding.Codec = VideoEncoding.Codec.H264,
    ) -> None:
        self._device = device
        self._codec = codec
        self._offset = offset
        self.clips: List[EncodedVideoClip] = []
        self._extra_tags = extra_tags
        self._drop = drop

    @property
    def device(self) -> Device:
        return self._device

    def supports(self, encoding: VideoEncoding) -> bool:
        return encoding.codec is self._codec

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        tags = list(clip.wanted_frame_indices)[: -1 if self._drop else None]
        return [np.full((2, 4, 3), (t + self._offset) % 256, dtype=np.uint8) for t in [*tags, *self._extra_tags]]


class FakeClipSource:
    """Clips of a video of 3 GOPs of 4 frames each (frame index // 4 = GOP)"""

    def __init__(self) -> None:
        self.requests: List[List[int]] = []

    def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        self.requests.append(list(frame_indices))
        by_gop: Dict[int, List[int]] = {}
        for f in frame_indices:
            by_gop.setdefault(f // 4, []).append(f)
        return [
            EncodedVideoClip(
                ENCODING,
                tuple((t, t, b"x") for t in range(4 * gop, 4 * gop + 4)),
                tuple(sorted(frames)),
            )
            for gop, frames in sorted(by_gop.items())
        ]

    def gop_of_frame(self, frame_index: int) -> int:
        return frame_index // 4

    def frames_of_gop(self, gop: int) -> Sequence[int]:
        return range(4 * gop, 4 * gop + 4)


class TestVideoDecoderRegistry(unittest.TestCase):
    def test_registry(self) -> None:
        video_decoders.register("test-fake-video", FakeVideoDecoder)
        with self.assertRaisesRegex(ValueError, "test-fake-video"):
            video_decoders.register("test-fake-video", lambda: FakeVideoDecoder())
        self.assertIsInstance(video_decoders.create("test-fake-video"), FakeVideoDecoder)
        self.assertIn("test-fake-video", video_decoders.names)

    def test_resolution(self) -> None:
        """The first decoder supporting the encoding (decoders not supporting it are skipped)"""
        unsupported, first, second = (
            FakeVideoDecoder(codec=VideoEncoding.Codec.AV1),
            FakeVideoDecoder(),
            FakeVideoDecoder(),
        )
        self.assertIs(video_decoders.resolve(ENCODING, [unsupported, first, second]), first)
        with self.assertRaisesRegex(LookupError, "av1"):
            video_decoders.resolve(dataclasses.replace(ENCODING, codec=VideoEncoding.Codec.AV1), [first])

    def test_video_decoder_protocol(self) -> None:
        """Video decoders decode clips (decode_clip); the protocol's members raise NotImplementedError"""
        self.assertEqual(
            {name for name in vars(VideoDecoder) if not name.startswith("_")}, {"device", "supports", "decode_clip"}
        )

        class _Incomplete(VideoDecoder):
            pass

        decoder = _Incomplete()  # ty: ignore[abstract-class-instantiation]
        with self.assertRaises(NotImplementedError):
            decoder.device
        with self.assertRaises(NotImplementedError):
            decoder.supports(ENCODING)
        with self.assertRaises(NotImplementedError):
            decoder.decode_clip(EncodedVideoClip(ENCODING, ((0, 0, b"x"),), (0,)))

    def test_no_video_decoder_available(self) -> None:
        """Without configured video decoders, the built-in decoder is only used if installed (never a silent
        fallback): reads name how to install it"""
        # (nested: python 3.8 doesn't parse parenthesized context managers)
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(video_decoders, "_builtin_instance", None):
                with unittest.mock.patch.object(video_decoders, "_missing_builtin", None):
                    with unittest.mock.patch.object(
                        registry.importlib, "import_module", side_effect=ImportError("missing")
                    ):
                        self.assertEqual(list(_decoders_for(None, "video")), [])
                        self.assertEqual(get_default_decoders()["video"], [])
                        with self.assertRaisesRegex(LookupError, "nvidia-ncore\\[video\\]"):
                            video_decoders.resolve(ENCODING, _decoders_for(None, "video"))

    def test_builtin_default_decoders(self) -> None:
        """The built-in default video decoders are the built-in decoder ("pynvvideocodec") if installed"""
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(video_decoders, "_builtin_instance", None):
                with unittest.mock.patch.object(video_decoders, "_missing_builtin", None):
                    with unittest.mock.patch.object(registry.importlib, "import_module") as import_module:
                        import_module.side_effect = lambda name: video_decoders.register(
                            "pynvvideocodec", FakeVideoDecoder
                        )
                        (builtin,) = get_default_decoders()["video"]
                        self.assertIsInstance(builtin, FakeVideoDecoder)
                        self.assertEqual(list(_decoders_for({"image": []}, "video")), [builtin])
                        import_module.assert_called_once_with("ncore.impl.data.camera_codecs.nvc")

    def test_builtin_decoder_is_created_by_name_without_importing_it(self) -> None:
        """The built-in decoder registers lazily: creating it by name imports its (optional) module"""
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(registry.importlib, "import_module") as import_module:
                import_module.side_effect = lambda name: video_decoders.register("pynvvideocodec", FakeVideoDecoder)
                self.assertIsInstance(video_decoders.create("pynvvideocodec"), FakeVideoDecoder)
                import_module.assert_called_once_with("ncore.impl.data.camera_codecs.nvc")
        with unittest.mock.patch.dict(video_decoders._factories, clear=True):
            with unittest.mock.patch.object(registry.importlib, "import_module", side_effect=ImportError("missing")):
                with self.assertRaisesRegex(KeyError, "nvidia-ncore\\[video\\]"):
                    video_decoders.create("pynvvideocodec")


class TestVideoFrameCache(unittest.TestCase):
    def test_batch_decodes_each_gop_once(self) -> None:
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frames = VideoFrameCache(source, max_cached_gops=0).decode_images([9, 1, 2, 10, 5], decoder)

        self.assertEqual(list(frames), [9, 1, 2, 10, 5])
        for index, image in frames.items():
            self.assertEqual(int(np.asarray(image)[0, 0, 0]), index)
        self.assertEqual([list(c.wanted_frame_indices) for c in decoder.clips], [[1, 2], [5], [9, 10]])

    def test_sequential_access_hits_the_cache(self) -> None:
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)

        for index in range(12):
            self.assertEqual(int(np.asarray(frame_cache.decode_images([index], decoder)[index])[0, 0, 0]), index)
        # sequential reads (within the GOP of the previous read, or the next GOP) decode the rest of their GOP at once
        self.assertEqual(
            [list(c.wanted_frame_indices) for c in decoder.clips], [[0], [1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
        )
        # cached GOPs (the two most recent) are not decoded again, evicted ones are
        frame_cache.decode_images([6, 9], decoder)
        self.assertEqual(len(decoder.clips), 4)
        frame_cache.decode_images([0], decoder)
        self.assertEqual(len(decoder.clips), 5)

    def test_random_access_decodes_only_the_wanted_frames(self) -> None:
        """Random reads decode (and cache) the wanted frames only, not their whole GOPs"""
        source, decoder = FakeClipSource(), FakeVideoDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        for index in (9, 1, 10, 6):
            frame_cache.decode_images([index], decoder)
        self.assertEqual([list(c.wanted_frame_indices) for c in decoder.clips], [[9], [1], [10], [6]])
        frame_cache.decode_images([10], decoder)  # (cached)
        self.assertEqual(len(decoder.clips), 4)

    def test_cache_never_serves_frames_of_other_decoders(self) -> None:
        """Frames cached for a decoder are never served to another decoder with the same object id (ids of
        garbage-collected decoders are reused)"""
        source = FakeClipSource()
        frame_cache = VideoFrameCache(source, max_cached_gops=8)
        first, second = FakeVideoDecoder(offset=1), FakeVideoDecoder(offset=2)
        frame_cache.decode_images([0], first)
        # (simulate the reuse of the first decoder's id by the second decoder)
        with unittest.mock.patch(f"{VideoFrameCache.__module__}.id", create=True, side_effect=lambda o: 42):
            frame_cache = VideoFrameCache(source, max_cached_gops=8)
            frame_cache.decode_images([0], first)
            self.assertEqual(int(np.asarray(frame_cache.decode_images([0], second)[0])[0, 0, 0]), 2)

    def test_cache_is_per_decoder(self) -> None:
        source = FakeClipSource()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        first, second = FakeVideoDecoder(), FakeVideoDecoder()
        frame_cache.decode_images([0], first)
        frame_cache.decode_images([0], second)
        self.assertEqual((len(first.clips), len(second.clips)), (1, 1))

    def test_concurrent_reads_of_a_gop_decode_it_once_at_a_time(self) -> None:
        """Reads of frames of a GOP being decoded wait for that decode instead of decoding the GOP concurrently, then
        decode the rest of the GOP at once (e.g., the frames of a batch fanned out on a thread pool)"""
        source, decoding, release = FakeClipSource(), threading.Event(), threading.Event()

        class BlockingDecoder(FakeVideoDecoder):
            def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
                decoding.set()
                self.released = release.wait(timeout=10)
                return super().decode_clip(clip)

        decoder = BlockingDecoder()
        frame_cache = VideoFrameCache(source, max_cached_gops=2)
        results: Dict[int, int] = {}

        def read(frame_index: int) -> None:
            results[frame_index] = int(
                np.asarray(frame_cache.decode_images([frame_index], decoder)[frame_index])[0, 0, 0]
            )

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
        # (the first read decodes its image, the next waiting read the rest of the GOP, the last finds its image cached)
        self.assertEqual([list(c.wanted_frame_indices) for c in decoder.clips], [[1], [0, 2, 3]])
        self.assertEqual(frame_cache._reads, {})

    def test_decoders_return_wanted_order(self) -> None:
        """Decoders return one frame per wanted frame, in the order of the wanted frame indices: the cache maps them to
        their frame indices by position, and returns them in the order requested"""
        source = FakeClipSource()

        class ReversingDecoder(FakeVideoDecoder):
            """Returns the images of the wanted frames in descending order (e.g., a decoder returning images in decode
            order)"""

            def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
                return list(reversed(super().decode_clip(clip)))

        frames = VideoFrameCache(source, max_cached_gops=0).decode_images([2, 1, 3], FakeVideoDecoder())
        self.assertEqual({i: int(np.asarray(f)[0, 0, 0]) for i, f in frames.items()}, {2: 2, 1: 1, 3: 3})
        self.assertEqual(list(frames), [2, 1, 3])
        # (a decoder ignoring the order is detected by the images' contents only: the cache trusts the order)
        frames = VideoFrameCache(source, max_cached_gops=0).decode_images([1, 3], ReversingDecoder())
        self.assertEqual({i: int(np.asarray(f)[0, 0, 0]) for i, f in frames.items()}, {1: 3, 3: 1})

        for decoder, message in (
            (FakeVideoDecoder(drop=True), r"returned 1 images for the 2 wanted frames \[1, 2\]"),
            (FakeVideoDecoder(extra_tags=[0]), r"returned 3 images for the 2 wanted frames \[1, 2\]"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                VideoFrameCache(source, max_cached_gops=0).decode_images([1, 2], decoder)


if __name__ == "__main__":
    unittest.main()
