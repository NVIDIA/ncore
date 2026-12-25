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

import concurrent.futures
import contextlib
import os
import pickle
import subprocess
import sys
import threading
import types
import unittest.mock

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch

from ncore.impl.common import optional_deps
from ncore.impl.data.camera_codecs import decoders, nvdec
from ncore.impl.data.camera_codecs.decoders import DecoderSupport, UndecodableError
from ncore.impl.data.camera_codecs.support import ImageForm
from ncore.impl.data.camera_codecs.testing import FakeVideoDecoder
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.types import DLPackArray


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


ENCODING = VideoEncoding(VideoEncoding.Codec.H264, 4, 2)
Packet = EncodedVideoClip.Packet


class FakeDecoder(FakeVideoDecoder):
    """Decodes each wanted frame to an image filled with its frame index (H.264 only), recording the clips"""

    def __init__(self) -> None:
        super().__init__(scale=1, shape=(2, 4), codecs=[VideoEncoding.Codec.H264])


class FakeSource:
    """A video of 3 GOPs of 4 frames each"""

    def _clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        by_gop: Dict[int, List[int]] = {}
        for frame in frame_indices:
            by_gop.setdefault(frame // 4, []).append(frame)
        return [
            EncodedVideoClip(
                ENCODING, b"", tuple(Packet(b"x", f, f) for f in range(4 * gop, 4 * gop + 4)), tuple(frames)
            )
            for gop, frames in sorted(by_gop.items())
        ]

    async def _clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
        return self._clips(frame_indices)

    def _gop_of_frame_index(self, frame_index: int) -> int:
        return frame_index // 4

    def _frame_indices_of_gop(self, gop: int) -> Sequence[int]:
        return range(4 * gop, 4 * gop + 4)


def _values(images: Dict[int, DLPackArray]) -> Dict[int, int]:
    return {frame: int(np.asarray(image)[0, 0, 0]) for frame, image in images.items()}


class _SourceCache:
    """A cache of the video of a source, read as its reader reads it"""

    def __init__(self, source: FakeSource, parameters: Optional[VideoFrameCache.Parameters] = None) -> None:
        self._source, self.cache = source, VideoFrameCache(parameters)

    def _decode_images(
        self, frame_indices: Sequence[int], decoder: VideoDecoder, form: ImageForm = ImageForm.RGB8
    ) -> Dict[int, DLPackArray]:
        return self.cache._decode_images(self._source, frame_indices, decoder, form)


AUTO, ALWAYS = VideoFrameCache.Parameters(), VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS)


def test_forms_are_cached_apart() -> None:
    """The cache keeps the images of each form apart: a read of one form never returns cached images of another; each
    form's images are cached (read once per form)"""
    decoder = FakeDecoder()
    cache = _SourceCache(FakeSource(), ALWAYS)
    for _ in range(2):
        rgb = cache._decode_images([1, 2], decoder, ImageForm.RGB8)
        native = cache._decode_images([1, 2], decoder, ImageForm.NATIVE)
        assert {frame: np.asarray(image).shape for frame, image in rgb.items()} == {1: (2, 4, 3), 2: (2, 4, 3)}
        assert _values(native) == {frame: frame + FakeDecoder.NATIVE_OFFSET for frame in (1, 2)}
        assert _values(rgb) == {1: 1, 2: 2}
    assert decoder.wanted() == [[1, 2], [1, 2]]
    assert [form for form in decoder.forms] == [ImageForm.RGB8, ImageForm.NATIVE]


def test_batch_decodes_each_gop_once() -> None:
    decoder = FakeDecoder()
    images = _SourceCache(FakeSource())._decode_images([9, 1, 2, 10, 5], decoder)
    assert list(images) == [9, 1, 2, 10, 5]
    assert _values(images) == {f: f for f in images}
    assert decoder.wanted() == [[1, 2], [5], [9, 10]]


@pytest.mark.parametrize(
    "cache, reads, decoded, cached",
    [
        # Sequential: the next frame, also across GOP boundaries, or a later frame of the same GOP; the first read:
        # random
        (AUTO, [[3], [4], [5], [6], [7], [8]], [[3], [4, 5, 6, 7], [8, 9, 10, 11]], [1, 2]),
        (AUTO, [[0], [1], [2], [3], [4]], [[0], [1, 2, 3], [4, 5, 6, 7]], [0, 1]),
        (AUTO, [[4], [6], [7]], [[4], [6, 7]], [1]),
        # Random: backwards (also within a GOP), jumps, to the sequence's first / last frame
        (AUTO, [[5], [4], [9], [2], [11], [0], [7], [6]], [[5], [4], [9], [2], [11], [0], [7], [6]], []),
        # Sequential run, jump, sequential run; the cache holds the last 2 GOPs
        (AUTO, [[0], [1], [2], [9], [10], [11]], [[0], [1, 2, 3], [9], [10, 11]], [0, 2]),
        (
            VideoFrameCache.Parameters(gops=1),
            [[0], [1], [4], [5], [8], [9]],
            [[0], [1, 2, 3], [4], [5, 6, 7], [8], [9, 10, 11]],
            [2],
        ),
        # Batches: each GOP of their frames once; sequential like single reads
        (AUTO, [[1, 6], [7, 8]], [[1], [6], [7], [8, 9, 10, 11]], [1, 2]),
        # Always: random reads cache what they decode, sequential reads also the rest of their GOP
        (ALWAYS, [[5], [2], [3], [2], [9]], [[5], [2], [3], [9]], [0, 2]),
        (ALWAYS, [[0], [1], [2]], [[0], [1, 2, 3]], [0]),
        # No caching
        (VideoFrameCache.Parameters(gops=0), [[0], [1], [2], [2]], [[0], [1], [2], [2]], []),
        (
            VideoFrameCache.Parameters(gops=0, mode=VideoFrameCache.Parameters.Mode.ALWAYS),
            [[0], [1], [1]],
            [[0], [1], [1]],
            [],
        ),
    ],
)
def test_caching(
    cache: VideoFrameCache.Parameters, reads: List[List[int]], decoded: List[List[int]], cached: List[int]
) -> None:
    def replay() -> Tuple[_SourceCache, FakeDecoder]:
        decoder = FakeDecoder()
        frame_cache = _SourceCache(FakeSource(), cache)
        for frames in reads:
            assert _values(frame_cache._decode_images(frames, decoder)) == {frame: frame for frame in frames}
        return frame_cache, decoder

    assert replay()[1].wanted() == decoded
    # The cached GOPs: re-reading the last decoded frame of a GOP decodes nothing (probed after replays of the reads,
    # one GOP each: probes are reads too)
    probed_cached = []
    for gop in range(3):
        frame_cache, decoder = replay()
        last_decoded = max((frame for frames in decoded for frame in frames if frame // 4 == gop), default=None)
        decodes_before = len(decoder.clips)
        if last_decoded is not None:
            frame_cache._decode_images([last_decoded], decoder)
            if len(decoder.clips) == decodes_before:
                probed_cached.append(gop)
    assert probed_cached == cached


def test_cache_configuration() -> None:
    with pytest.raises(ValueError, match="negative"):
        VideoFrameCache.Parameters(gops=-1)
    assert (VideoFrameCache.Parameters().gops, VideoFrameCache.Parameters().mode) == (
        2,
        VideoFrameCache.Parameters.Mode.AUTO,
    )


def test_read_history_per_thread() -> None:
    """Sequential readers in threads of their own, sharing a decoder, each look sequential (a history shared by the
    threads would see their reads interleaved, i.e., random)"""
    decoder, frame_cache = FakeDecoder(), _SourceCache(FakeSource(), VideoFrameCache.Parameters(gops=4))
    steps = [threading.Barrier(2, timeout=10) for _ in range(4)]

    def read(start: int) -> None:
        for frame, step in zip(range(start, start + 4), steps):
            step.wait()  # the threads read alternately
            frame_cache._decode_images([frame], decoder)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(read, (0, 8)))
    # Each thread: its first read alone, then the rest of its GOP
    assert sorted(decoder.wanted()) == [[0], [1, 2, 3], [8], [9, 10, 11]]


def test_concurrent_random_and_sequential_reads() -> None:
    """Threads reading random frames and a thread reading sequentially get their images; the sequential reader decodes
    each GOP once"""
    shared, sequential = FakeDecoder(), FakeDecoder()
    frame_cache = _SourceCache(FakeSource())
    frames = [frame for _ in range(20) for frame in (7, 2, 11, 0, 5)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        randoms = pool.map(lambda frame: _values(frame_cache._decode_images([frame], shared)), frames)
        sequence = pool.submit(lambda: [_values(frame_cache._decode_images([f], sequential)) for f in range(12)])
        assert list(randoms) == [{frame: frame} for frame in frames]
        assert sequence.result() == [{frame: frame} for frame in range(12)]
    assert sequential.wanted() == [[0], [1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]


def test_cache_never_serves_images_of_another_decoder_with_the_same_id() -> None:
    first, second = FakeDecoder(), FakeDecoder()
    with unittest.mock.patch(f"{VideoFrameCache.__module__}.id", create=True, side_effect=lambda o: 42):
        cache = _SourceCache(FakeSource(), ALWAYS)
        cache._decode_images([0], first)
        cache._decode_images([0], second)
    assert len(second.clips) == 1


def test_reads_of_frames_being_decoded_wait_for_the_decode() -> None:
    """A read of a frame a concurrent (caching) read decodes waits for that decode instead of decoding it again"""
    decoding, release = threading.Event(), threading.Event()

    class BlockingDecoder(FakeDecoder):
        def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
            decoding.set()
            # A second decode (of a read not waiting) would block here as well: the reads then can't finish
            assert release.wait(timeout=10)
            return super().decode_clip(clip, form=form)

    decoder = BlockingDecoder()
    frame_cache = _SourceCache(FakeSource(), ALWAYS)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(frame_cache._decode_images, [1], decoder)
        assert decoding.wait(timeout=10)
        second = pool.submit(frame_cache._decode_images, [1], decoder)
        release.set()
        assert _values(first.result(timeout=10)) == _values(second.result(timeout=10)) == {1: 1}
    # One decode; the frame stays cached once the decode is done
    assert decoder.wanted() == [[1]]
    assert _values(frame_cache._decode_images([1], decoder)) == {1: 1} and decoder.wanted() == [[1]]


@pytest.mark.parametrize("cache", [AUTO, ALWAYS, VideoFrameCache.Parameters(gops=0)])
@pytest.mark.parametrize("frames", [(1, 5), (1, 2)])
def test_reads_decode_concurrently(cache: VideoFrameCache.Parameters, frames: Tuple[int, int]) -> None:
    """Reads of different frames decode concurrently, also of the same GOP (no lock held while decoding, e.g., while
    reading the clips from high-latency storage)"""
    both = threading.Barrier(2, timeout=10)

    class MeetingDecoder(FakeDecoder):
        def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
            both.wait()  # both reads decode at the same time, or the barrier times out
            return super().decode_clip(clip, form=form)

    frame_cache, decoder = _SourceCache(FakeSource(), cache), MeetingDecoder()
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda frame: _values(frame_cache._decode_images([frame], decoder)), frames))
    assert results == [{frame: frame} for frame in frames]


def test_shared_decoder_reads_clips_concurrently() -> None:
    """Threads sharing a decoder read clips concurrently (e.g., from remote storage): no lock serializes the reads,
    also of frames of the same GOP"""
    reads = [1, 5, 9, 2]  # frames of 3 GOPs, two of the same GOP
    all_reading = threading.Barrier(len(reads), timeout=10)

    class MeetingSource(FakeSource):
        def _clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]:
            all_reading.wait()  # all reads read their clips at the same time, or the barrier times out
            return super()._clips(frame_indices)

    frame_cache, decoder = _SourceCache(MeetingSource(), VideoFrameCache.Parameters(gops=0)), FakeDecoder()
    with concurrent.futures.ThreadPoolExecutor(len(reads)) as pool:
        results = list(pool.map(lambda frame: _values(frame_cache._decode_images([frame], decoder)), reads))
    assert results == [{frame: frame} for frame in reads]


def test_forked_processes_reset_the_cache() -> None:
    decoder = FakeDecoder()
    cache = _SourceCache(FakeSource(), ALWAYS)
    cache._decode_images([0], decoder)
    with unittest.mock.patch.object(os, "getpid", return_value=os.getpid() + 1):
        cache._decode_images([0], decoder)
    assert len(decoder.clips) == 2


def test_decoders_return_one_image_per_wanted_frame() -> None:
    class DroppingDecoder(FakeDecoder):
        def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
            return super().decode_clip(clip, form=form)[:-1]

    with pytest.raises(RuntimeError, match="returned 1 images for 2 wanted frames"):
        _SourceCache(FakeSource())._decode_images([1, 2], DroppingDecoder())


class _StructuralDecoder:
    """A video decoder implementing the protocol structurally, without subclassing it (H.264)"""

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        return DecoderSupport.yes() if encoding.codec is VideoEncoding.Codec.H264 else DecoderSupport.no("h264 only")

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        return [np.full((2, 4, 3), frame, dtype=np.uint8) for frame in clip.wanted_frame_indices]


def test_structural_video_decoders() -> None:
    """Decoders implementing the protocol structurally decode, and reads name their reason for unsupported
    encodings"""
    decoder = _StructuralDecoder()
    assert _values(_SourceCache(FakeSource())._decode_images([1, 5], decoder)) == {1: 1, 5: 5}
    assert decoders.video_decoder(ENCODING, {"video": decoder}, ImageForm.RGB8) is decoder
    av1 = VideoEncoding(VideoEncoding.Codec.AV1, 4, 2)
    with pytest.raises(LookupError) as raised:
        decoders.video_decoder(av1, {"video": decoder}, ImageForm.RGB8)
    assert str(raised.value) == f"The video decoder {decoder!r} doesn't decode {av1} video to rgb8: h264 only"


def test_video_decoder_resolution() -> None:
    decoder = FakeDecoder()
    assert decoders.video_decoder(ENCODING, {"video": decoder}, ImageForm.RGB8) is decoder
    with pytest.raises(LookupError, match="doesn't decode av1"):
        decoders.video_decoder(VideoEncoding(VideoEncoding.Codec.AV1, 4, 2), {"video": decoder}, ImageForm.RGB8)
    decoders.BUILTIN_VIDEO_DECODER.reset()
    try:
        with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError) as imported:
            for _ in range(2):
                with pytest.raises(LookupError, match=r"nvidia-ncore\[nvdec\]"):
                    decoders.video_decoder(ENCODING, {"image": unittest.mock.Mock()}, ImageForm.RGB8)
        # the failed imports (of PyNvVideoCodec and av, and torch, by NVDEC's fork check) are not retried per read
        imports = [call.args[0] for call in imported.call_args_list]
        assert sorted(imports) == sorted(set(imports)) and {"PyNvVideoCodec", "av"} <= set(imports)
    finally:
        decoders.BUILTIN_VIDEO_DECODER.reset()


def test_builtin_video_decoder_is_imported_lazily() -> None:
    """The package imports without the "nvdec" extra (nor torch); constructing the decoder without it raises"""
    code = (
        "import sys, ncore.data.camera_codecs as codecs\n"
        "assert codecs.PyNvVideoCodecDecoder and codecs.EncodedVideo.create\n"
        "print(sorted(m for m in ('PyNvVideoCodec', 'torch') if m in sys.modules))\n"
    )
    # The import path of the test, without directories of modules, e.g., ncore/impl/data with its types.py
    path = [entry for entry in sys.path if not os.path.isfile(os.path.join(entry, "types.py"))]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert (result.returncode, result.stdout.strip()) == (0, "[]"), result.stderr
    with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError):
        with pytest.raises(ImportError, match=r"pip install nvidia-ncore\[nvdec\]"):
            nvdec.PyNvVideoCodecDecoder()


def _pynvvideocodec(module: Any) -> Any:
    """Mocks the PyNvVideoCodec module (other optional dependencies, e.g. torch, import as installed)"""
    import_module = optional_deps.importlib.import_module
    return unittest.mock.patch.object(
        optional_deps.importlib,
        "import_module",
        side_effect=lambda name: module if name == "PyNvVideoCodec" else import_module(name),
    )


def test_builtin_video_decoder_needs_cuda_and_pickles() -> None:
    """Without CUDA (e.g., CPU-only torch) the decoder can't be created; pickled decoders keep their parameters and
    start sessions of their own"""
    sessions_created: List[Dict[str, object]] = []

    def create_session(**kwargs: object) -> _NoImages:
        sessions_created.append(kwargs)
        return _NoImages()

    module = unittest.mock.Mock(CreateDecoder=unittest.mock.Mock(side_effect=create_session))
    module.PacketData = lambda: types.SimpleNamespace(decode_flag=0)
    module.VideoPacketFlag.ENDOFSTREAM = 1
    with _pynvvideocodec(module):
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(RuntimeError, match="requires CUDA"):
                nvdec.PyNvVideoCodecDecoder()
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            decoder = nvdec.PyNvVideoCodecDecoder(gpu=1, device_output=True)
            copy = pickle.loads(pickle.dumps(decoder))
        assert repr(copy) == repr(decoder) == "PyNvVideoCodecDecoder(gpu=1, device_output=True)"
        clip = EncodedVideoClip(ENCODING, b"", (Packet(b"x", 0, 0),), (0,))
        with unittest.mock.patch.object(nvdec.FORK_GUARD, "check_not_forked"):
            for each in (decoder, copy):
                with pytest.raises(RuntimeError, match="didn't return the wanted frames"):
                    each.decode_clip(clip, form=ImageForm.RGB8)
    assert [kwargs["gpuid"] for kwargs in sessions_created] == [1, 1]  # a session each


class _NoImages:
    """An NVDEC session returning no images"""

    def Decode(self, packet: object) -> list:
        return []


def test_builtin_video_decoder_decodes_concurrently() -> None:
    """Concurrent decodes run in sessions of their own (no global lock), up to max_sessions at a time: 6 decodes, 3
    sessions at a time, meet in threes (more sessions at a time would create more than 3 sessions)"""
    three_decoding = threading.Barrier(3, timeout=10)

    class Session:
        def Decode(self, packet: object) -> list:
            if getattr(packet, "decode_flag", 0) == 0:
                three_decoding.wait()  # 3 decodes at the same time, or the barrier times out
            return []

    module = unittest.mock.Mock(CreateDecoder=unittest.mock.Mock(side_effect=lambda **kwargs: Session()))
    module.PacketData = lambda: types.SimpleNamespace(decode_flag=0)
    module.VideoPacketFlag.ENDOFSTREAM = 1
    with _pynvvideocodec(module):
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            decoder = nvdec.PyNvVideoCodecDecoder(gpu=0, max_sessions=3)
        clip = EncodedVideoClip(ENCODING, b"", (Packet(b"x", 0, 0),), (0,))
        with unittest.mock.patch.object(nvdec.FORK_GUARD, "check_not_forked"):
            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                futures = [pool.submit(decoder.decode_clip, clip, form=ImageForm.RGB8) for _ in range(6)]
                for future in futures:
                    with pytest.raises(RuntimeError, match="didn't return the wanted frames"):
                        future.result(timeout=20)  # the fake sessions return no images
    assert module.CreateDecoder.call_count == 3


def test_builtin_video_decoder_rejects_other_image_sizes() -> None:
    """Images of another size than the video's (e.g., NVDEC's base layer of scalable AV1) raise a clear error"""

    class Frame:
        def __init__(self, pts: int) -> None:
            self.pts = pts

        def getPTS(self) -> int:
            return self.pts

        def __dlpack__(self, **kwargs: Any) -> object:
            return torch.zeros((3, 2), dtype=torch.uint8).__dlpack__(**kwargs)

        def __dlpack_device__(self) -> tuple:
            return (1, 0)

    session = types.SimpleNamespace(Decode=lambda packet: [Frame(0)] if packet.decode_flag == 0 else [])
    module = unittest.mock.Mock(CreateDecoder=unittest.mock.Mock(return_value=session))
    module.PacketData = lambda: types.SimpleNamespace(decode_flag=0)
    module.VideoPacketFlag.ENDOFSTREAM = 1
    with _pynvvideocodec(module):
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            decoder = nvdec.PyNvVideoCodecDecoder(gpu=0)
        with unittest.mock.patch.object(nvdec.FORK_GUARD, "check_not_forked"):
            with pytest.raises(RuntimeError, match="images of 2 x 2 samples for the 4x2 video .scalable"):
                decoder.decode_clip(EncodedVideoClip(ENCODING, b"", (Packet(b"x", 0, 0),), (0,)), form=ImageForm.RGB8)


def test_unsupported_video_encodings_name_the_decoders_reason() -> None:
    """Reads with a video decoder not supporting the encoding raise UndecodableError naming its reason"""

    class Decoder(VideoDecoder):
        def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
            if encoding.codec is VideoEncoding.Codec.H264:
                return DecoderSupport.yes()
            return DecoderSupport.no("decodes h264 video only")

        def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
            raise AssertionError("not decoded")

    av1 = VideoEncoding(VideoEncoding.Codec.AV1, 4, 2)
    assert Decoder().supports(ENCODING, form=ImageForm.RGB8) and not Decoder().supports(av1, form=ImageForm.RGB8)
    with pytest.raises(UndecodableError) as raised:
        decoders.video_decoder(av1, {"video": Decoder()}, ImageForm.RGB8)
    assert str(raised.value).endswith(f"doesn't decode {av1} video to rgb8: decodes h264 video only")


def test_missing_video_decoder_raises_undecodable_error() -> None:
    """Without a video decoder (no built-in one), reads raise UndecodableError (a LookupError)"""
    decoders.BUILTIN_VIDEO_DECODER.reset()
    try:
        with unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=ImportError):
            with pytest.raises(
                UndecodableError, match="No video decoder .the built-in one is unavailable: .*nvdec"
            ) as raised:
                decoders.video_decoder(ENCODING, None, ImageForm.RGB8)
        assert isinstance(raised.value, LookupError)
    finally:
        decoders.BUILTIN_VIDEO_DECODER.reset()


class _NamedDecoder(FakeDecoder):
    """A fake decoder standing in for NVDEC / PyAV in the built-in decoder (decoding the encodings it is given)"""

    def __init__(self, name: str, encodings: Sequence[VideoEncoding] = (ENCODING,)) -> None:
        super().__init__()
        self.name, self._encodings = name, list(encodings)

    def __repr__(self) -> str:
        return self.name

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        if encoding in self._encodings:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"{self.name} doesn't decode {encoding.codec.value}")


def _builtin_with(nvdec_decoder: Any, pyav_decoder: Any) -> Any:
    """Patches the decoders the built-in decoder creates (a decoder, or an exception its construction raises)"""

    def create(decoder_type: Any) -> Tuple[Optional[VideoDecoder], Any]:
        created = nvdec_decoder if decoder_type is nvdec.PyNvVideoCodecDecoder else pyav_decoder
        if isinstance(created, Exception):
            return None, decoders.Support.no(str(created))
        return created, decoders.Support.yes()

    decoders.BUILTIN_VIDEO_DECODER.reset()
    patched = unittest.mock.patch.object(decoders._BuiltinVideoDecoder, "_create", staticmethod(create))
    not_forked = unittest.mock.patch.object(decoders.FORK_GUARD, "is_forked", return_value=False)
    stack = contextlib.ExitStack()
    stack.enter_context(patched)
    stack.enter_context(not_forked)
    return stack


def test_builtin_video_decoder_prefers_nvdec_and_falls_back_to_pyav() -> None:
    """The built-in video decoder decodes with NVDEC where it decodes the video, else with PyAV: without NVDEC (no
    nvdec extra, no CUDA), and for encodings NVDEC doesn't decode (e.g., monochrome HEVC); with neither, reads name
    both reasons"""
    av1 = VideoEncoding(VideoEncoding.Codec.AV1, 4, 2)
    try:
        nv, av = _NamedDecoder("nvdec"), _NamedDecoder("pyav", [ENCODING, av1])
        with _builtin_with(nv, av):
            decoder = decoders.video_decoder(ENCODING, None, ImageForm.RGB8)
            assert decoder is decoders.BUILTIN_VIDEO_DECODER
            assert _values(_SourceCache(FakeSource())._decode_images([1], decoder)) == {1: 1}
            assert (len(nv.clips), len(av.clips)) == (1, 0)
            decoder.decode_clip(EncodedVideoClip(av1, b"", (Packet(b"1", 0, 0),), (0,)), form=ImageForm.RGB8)
            assert (len(nv.clips), len(av.clips)) == (1, 1)  # NVDEC doesn't decode it: PyAV
        av = _NamedDecoder("pyav")
        with _builtin_with(RuntimeError("The NVDEC video decoder requires CUDA"), av):
            decoder = decoders.video_decoder(ENCODING, None, ImageForm.RGB8)
            _SourceCache(FakeSource())._decode_images([1], decoder)
            assert len(av.clips) == 1
            with pytest.raises(UndecodableError) as raised:
                decoders.video_decoder(av1, None, ImageForm.RGB8)
            assert "NVDEC: The NVDEC video decoder requires CUDA; PyAV: pyav doesn't decode av1" in str(raised.value)
        with _builtin_with(ImportError("requires PyNvVideoCodec"), ImportError("requires av")):
            with pytest.raises(UndecodableError, match="unavailable: requires PyNvVideoCodec; requires av"):
                decoders.video_decoder(ENCODING, None, ImageForm.RGB8)
    finally:
        decoders.BUILTIN_VIDEO_DECODER.reset()


def test_builtin_video_decoder_creates_its_decoders_per_process() -> None:
    """The built-in decoder's decoders are created once per process (also in forked processes: NVDEC sessions don't
    survive forks) and it pickles as the built-in decoder of the unpickling process"""
    created: List[str] = []

    def create(decoder_type: Any) -> Tuple[Optional[VideoDecoder], Any]:
        created.append(decoder_type.__name__)
        return _NamedDecoder(decoder_type.__name__), decoders.Support.yes()

    decoders.BUILTIN_VIDEO_DECODER.reset()
    try:
        with unittest.mock.patch.object(decoders._BuiltinVideoDecoder, "_create", staticmethod(create)):
            with unittest.mock.patch.object(decoders.FORK_GUARD, "is_forked", return_value=False):
                for _ in range(2):
                    decoders.BUILTIN_VIDEO_DECODER.supports(ENCODING, form=ImageForm.RGB8)
                assert created == ["PyNvVideoCodecDecoder", "PyAVDecoder"]
                with unittest.mock.patch.object(os, "getpid", return_value=os.getpid() + 1):
                    decoders.BUILTIN_VIDEO_DECODER.supports(ENCODING, form=ImageForm.RGB8)
                assert len(created) == 4
        assert pickle.loads(pickle.dumps(decoders.BUILTIN_VIDEO_DECODER)) is decoders.BUILTIN_VIDEO_DECODER
    finally:
        decoders.BUILTIN_VIDEO_DECODER.reset()
