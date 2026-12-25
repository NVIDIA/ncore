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

import concurrent.futures
import dataclasses
import importlib
import multiprocessing
import pickle
import re
import tempfile
import types
import unittest.mock

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

import numpy as np
import pytest
import torch

from python.runfiles import Runfiles
from upath import UPath

from ncore.impl.common import optional_deps
from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs import nvdec
from ncore.impl.data.camera_codecs.decoders import ImageForm, video_decoder
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.testing import gpu_tests_enabled, lossless_hevc_clip
from ncore.impl.data.camera_codecs.testing_fixtures import (
    FIXTURES,
    NV12,
    VideoByFrameIndex,
    load_fixture,
    md5,
    reference_p016,
    write_fixture,
)
from ncore.impl.data.camera_codecs.video import EncodedVideo, EncodedVideoClip, VideoDecoder, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.camera_codecs.yuv import YuvToRgb
from ncore.impl.data.types import DLPackArray
from ncore.impl.data.v4.components import (
    CameraSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


def _reset_optional_dependencies() -> None:
    """Forgets the cached imports of all optional dependencies"""
    for dependency in vars(optional_deps).values():
        if isinstance(dependency, optional_deps.OptionalDependency):
            dependency.reset()


def _video(reader: CameraSensorComponent.Reader) -> VideoByFrameIndex:
    """The video storage of a video camera's reader, by frame index"""
    return VideoByFrameIndex(reader)


@pytest.fixture(autouse=True)
def _forget_missing_optional_dependencies() -> Iterator[None]:
    """Tests mock the imports of optional dependencies: forget the ones found missing before and after each test"""
    _reset_optional_dependencies()
    yield
    _reset_optional_dependencies()


pytestmark = pytest.mark.skipif(not gpu_tests_enabled(), reason="requires a GPU (NVDEC)")


def _decoder(conversion: Optional[YuvToRgb] = None, **parameters: Any) -> nvdec.PyNvVideoCodecDecoder:
    return nvdec.PyNvVideoCodecDecoder(conversion=conversion or NV12(), **parameters)


class _ObservedSessions:
    """Observes the NVDEC sessions decoders create (decoders created within the context): the sessions, and the
    timestamps of the packets each session decodes"""

    #: The import of PyNvVideoCodec (not the patched one)
    _import_module = staticmethod(importlib.import_module)

    def __init__(self) -> None:
        self.fed: List[List[int]] = []
        self._patch = unittest.mock.patch.object(optional_deps.importlib, "import_module", side_effect=self._module)

    def __enter__(self) -> "_ObservedSessions":
        self._patch.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._patch.stop()

    def _module(self, name: str) -> Any:
        module = _ObservedSessions._import_module(name)
        observed = self

        class Session:
            def __init__(self, session: Any) -> None:
                self._session, self._fed = session, []
                observed.fed.append(self._fed)

            def Decode(self, packet: Any) -> Any:
                if packet.bsl:
                    self._fed.append(packet.pts)
                return self._session.Decode(packet)

        observed_module = types.SimpleNamespace(**{key: getattr(module, key) for key in dir(module)})
        observed_module.CreateDecoder = lambda **kwargs: Session(module.CreateDecoder(**kwargs))
        return observed_module


def _decode(decoder: VideoDecoder, clips: List[EncodedVideoClip]) -> Dict[int, str]:
    return {
        f: md5(image)
        for clip in clips
        for f, image in zip(clip.wanted_frame_indices, decoder.decode_clip(clip, form=ImageForm.RGB8))
    }


@pytest.mark.parametrize("name", FIXTURES)
def test_bit_exact_yuv(name: str) -> None:
    """All frames decode to the reference YUV, as a whole, as sparse subsets (in wanted order) and one by one"""
    reader, reference = write_fixture(name)
    decoder = _decoder()
    count = reader.frames_count
    assert count == len(reference)
    for wanted in (list(range(count)), list(range(1, count, 3)), [count - 1, 2, 1, 5]):
        assert _decode(decoder, _video(reader).get_encoded_video_clips(wanted)) == {f: reference[f] for f in wanted}
    # Single frames, as random reads: decoding stops at the frame, by a shared and by fresh decoders
    for frame in range(count):
        (clip,) = _video(reader).get_encoded_video_clips([frame])
        assert _decode(decoder, [clip]) == _decode(_decoder(), [clip]) == {frame: reference[frame]}
    if name in ("h264_open_gop_bpyramid", "hevc_open_gop"):
        # Open GOPs: the clips of some GOPs decode from the GOP before (hold packets of its frames)
        gops = range(1, _video(reader).gop_of_frame(count - 1) + 1)
        clips = [_video(reader).get_encoded_video_clips(_video(reader).frames_of_gop(gop))[0] for gop in gops]
        previous_frames = [set(_video(reader).frames_of_gop(gop - 1)) for gop in gops]
        assert any(previous & {p.frame_index for p in clip.packets} for clip, previous in zip(clips, previous_frames))


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("case", ["last", "last_three", "leading_and_last", "middle"])
def test_decode_only_packets(name: str, case: str) -> None:
    """Decode-only packets are decoded but not returned, wherever they are in display order (with a shared decoder
    and fresh ones: decoders keep state across clips)"""
    count = len(load_fixture(name)[2]["yuv_md5"])
    decode_only = {
        "last": [count - 1],
        "last_three": [count - 3, count - 2, count - 1],
        "leading_and_last": [0, 1, count - 2, count - 1],
        "middle": [count - 6],
    }[case]
    reader, reference = write_fixture(name, decode_only)
    shared = _decoder()
    for wanted in (list(range(reader.frames_count)), [reader.frames_count - 1], list(range(1, reader.frames_count, 2))):
        clips = _video(reader).get_encoded_video_clips(wanted)
        expected = {f: reference[f] for f in wanted}
        assert _decode(shared, clips) == expected
        assert {f: m for clip in clips for f, m in _decode(_decoder(), [clip]).items()} == expected


@pytest.mark.parametrize("device_output", [False, True])
def test_rgb_reads(device_output: bool) -> None:
    """Reads return the reference conversion of the decoded YUV (CPU or GPU memory), with sequential reads cached"""
    reader, _ = write_fixture("hevc_open_gop")
    _, _, fixture = load_fixture("hevc_open_gop")
    decoder = nvdec.PyNvVideoCodecDecoder(device_output=device_output)
    last = reader.frames_count - 1
    image = reader.get_image(int(reader.frames_timestamps_us[last, 1]), decoders={"video": decoder})
    assert image.shape == (144, 192, 3)
    assert image.__dlpack_device__()[0] == (2 if device_output else 1)
    nv12 = torch.from_numpy(np.concatenate([fixture["last_y"], fixture["last_uv"].reshape(72, 192)]))
    assert torch.equal(torch.from_dlpack(image).cpu(), YuvToRgb().convert(nv12, _video(reader).encoding))
    # Writes through DLPack don't change the cached image, also in GPU memory
    torch.from_dlpack(image).zero_()
    again = reader.get_image(int(reader.frames_timestamps_us[last, 1]), decoders={"video": decoder})
    assert torch.equal(torch.from_dlpack(again).cpu(), YuvToRgb().convert(nv12, _video(reader).encoding))
    full = nvdec.PyNvVideoCodecDecoder(conversion=YuvToRgb(sample_range=VideoEncoding.Color.Range.FULL))
    (clip,) = _video(reader).get_encoded_video_clips([last])
    expected = YuvToRgb(sample_range=VideoEncoding.Color.Range.FULL).convert(nv12, clip.encoding)
    assert torch.equal(torch.from_dlpack(full.decode_clip(clip, form=ImageForm.RGB8)[0]), expected)


@pytest.mark.parametrize("name", FIXTURES)
def test_decoding_stops_at_the_wanted_frames(name: str) -> None:
    """Decoding stops once the packets of all frames displayed up to the last wanted one are fed (or the wanted images
    are out): the rest of the clip isn't decoded"""
    reader, _ = write_fixture(name)
    stopped: List[bool] = []
    for frame in (0, reader.frames_count // 2):
        (clip,) = _video(reader).get_encoded_video_clips([frame])
        with _ObservedSessions() as sessions:
            _decoder().decode_clip(clip, form=ImageForm.RGB8)
        ((*fed,),) = sessions.fed
        ranks = [packet.display_rank for packet in clip.packets]
        wanted_rank = next(packet.display_rank for packet in clip.packets if packet.frame_index == frame)
        # At most the packets up to the last one displayed no later than the wanted frame
        last = max(position for position, rank in enumerate(ranks) if rank <= wanted_rank)
        assert fed == ranks[: len(fed)] and len(fed) <= last + 1
        stopped.append(len(fed) < len(ranks))
    # The first frame of a GOP never needs the rest of its clip
    assert stopped[0]


class _RecordingDecoder(nvdec.PyNvVideoCodecDecoder):
    """The NVDEC decoder (NV12 output), recording the wanted frames of the clips it decodes"""

    def __init__(self) -> None:
        super().__init__(conversion=NV12())
        self.wanted: List[Tuple[int, ...]] = []

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        self.wanted.append(clip.wanted_frame_indices)
        return super().decode_clip(clip, form=form)


@pytest.mark.parametrize("name", ["h264_bframes", "h264_open_gop_bpyramid", "hevc_open_gop", "av1"])
def test_automatic_caching_reads(name: str) -> None:
    """Single-frame reads with automatic caching, at GOP / sequence boundaries (B-frames, open GOPs): bit-exact images;
    sequential passes decode each frame once, random reads the read frame only"""
    reader, reference = write_fixture(name)
    count, frames_of = reader.frames_count, _video(reader).frames_of_gop
    gops = range(_video(reader).gop_of_frame(count - 1) + 1)
    starts, ends = [frames_of(gop)[0] for gop in gops], [frames_of(gop)[-1] for gop in gops]

    def read(
        frames: Sequence[int], cache: VideoFrameCache.Parameters = VideoFrameCache.Parameters()
    ) -> List[Tuple[int, ...]]:
        _video(reader).set_video_frame_cache(VideoFrameCache(cache))
        decoder = _RecordingDecoder()
        for frame in frames:
            (image,) = reader.get_images([int(reader.frames_timestamps_us[frame, 1])], decoders={"video": decoder})
            assert md5(image) == reference[frame], (name, frame)
        return decoder.wanted

    # Sequential forward pass, crossing every GOP boundary: the first frame alone, then the rest of its GOP, then
    # each GOP once
    wanted = read(range(count))
    assert wanted[:2] == [(0,), tuple(frames_of(0)[1:])]
    assert [set(w) for w in wanted[2:]] == [set(frames_of(gop)) for gop in gops[1:]]
    # Random: jumps to GOP starts / ends, the sequence's first / last frame, the leading frames of open GOPs,
    # backwards (also within a GOP)
    jumps = [ends[-1], starts[1], ends[0], 0, starts[-1], ends[1], starts[1] + 1, starts[2] + 1, starts[2]]
    assert read(jumps) == [(frame,) for frame in jumps]
    for gop in (1, 2):
        assert read([starts[gop], ends[gop - 1]]) == [(starts[gop],), (ends[gop - 1],)]
    # Mixed: a run, a jump, a run: each run its first frame alone, then the rest of its GOP
    run = [*range(starts[1], starts[1] + 3), *range(starts[-1], count)]
    assert read(run) == [(starts[1],), tuple(frames_of(1)[1:]), (starts[-1],), tuple(frames_of(gops[-1])[1:])]
    # No caching: every read decodes; always: random reads cache too
    assert read(range(4), VideoFrameCache.Parameters(gops=0)) == [(frame,) for frame in range(4)]
    assert read([5, 5, 5], VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS)) == [(5,)]


def test_pickled_decoders_decode() -> None:
    """Decoders pickle (e.g., to spawned data loader workers) without their sessions: copies create their own"""
    reader, reference = write_fixture("h264_bframes")
    (clip,) = _video(reader).get_encoded_video_clips([3])
    with _ObservedSessions() as sessions:
        decoder = _decoder()
        _decode(decoder, [clip])
        copy = pickle.loads(pickle.dumps(decoder))
        assert _decode(copy, [clip]) == {3: reference[3]}
    assert len(sessions.fed) == 2


def test_streams_of_other_bit_depths_share_a_decoder() -> None:
    """A decoder decodes streams of the same codec and resolution but other bit depths alternately (in sessions of
    their own: NVDEC sessions don't switch bit depths)"""
    decoder = _decoder()
    readers = {name: write_fixture(name) for name in ("hevc_closed_gop", "hevc_10bit", "hevc_12bit")}
    for _ in range(2):
        for name, (reader, reference) in readers.items():
            frame = reader.frames_count - 1
            assert _decode(decoder, _video(reader).get_encoded_video_clips([frame])) == {frame: reference[frame]}, name


def test_concurrent_decodes() -> None:
    """Threads sharing a decoder decode concurrently, in sessions of their own, with the right images"""
    reader, reference = write_fixture("hevc_open_gop")
    clips = [clip for frame in range(reader.frames_count) for clip in _video(reader).get_encoded_video_clips([frame])]
    with _ObservedSessions() as sessions:
        decoder = _decoder(max_sessions=4)
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            decoded = list(pool.map(lambda clip: _decode(decoder, [clip]), clips * 4))
    assert decoded == [{frame: reference[frame]} for frame in range(reader.frames_count)] * 4
    assert 1 <= len(sessions.fed) <= 4


def test_builtin_decoder() -> None:
    """The built-in video decoder decodes with NVDEC where it decodes the video (on GPUs, in processes not forked after
    CUDA use), to the images NVDEC decodes"""
    reader, _ = write_fixture("h264_bframes")
    decoder = video_decoder(_video(reader).encoding, None, ImageForm.RGB8)
    clips = _video(reader).get_encoded_video_clips(list(range(reader.frames_count)))
    decode_clip = nvdec.PyNvVideoCodecDecoder.decode_clip
    with unittest.mock.patch.object(nvdec.PyNvVideoCodecDecoder, "decode_clip", autospec=True) as nvdec_decode:
        nvdec_decode.side_effect = decode_clip
        decoded = _decode(decoder, clips)
    assert nvdec_decode.call_count == len(clips)
    assert decoded == _decode(nvdec.PyNvVideoCodecDecoder(), clips)


def test_10bit_h264() -> None:
    """10-bit H.264 is stored; NVDEC of e.g. Ampere GPUs doesn't decode it: reads then raise LookupError naming why"""
    reader, reference = write_fixture("h264_10bit")
    assert (_video(reader).encoding.bit_depth, reader.frames_count) == (10, 24)
    decoder = _decoder()
    if decoder.supports(_video(reader).encoding, form=ImageForm.RGB8):
        assert _decode(decoder, _video(reader).get_encoded_video_clips(list(range(24)))) == dict(enumerate(reference))
    else:
        with pytest.raises(LookupError, match="doesn't decode 10-bit h264 video"):
            reader.get_images([int(reader.frames_timestamps_us[0, 1])], decoders={"video": decoder})


@pytest.mark.parametrize("name, bit_depth", [("hevc_10bit", 10), ("hevc_12bit", 12), ("av1_10bit", 10)])
def test_high_bit_depth_rgb(name: str, bit_depth: int) -> None:
    """Videos of more than 8 bits convert their P016 samples to RGB (the reference conversion of the reference
    samples)"""
    reader, _ = write_fixture(name)
    reference = reference_p016(name)
    last_y, last_uv = reference["last_y"].astype(np.int32), reference["last_uv"].astype(np.int32)
    p016 = torch.from_numpy(np.concatenate([last_y, last_uv.reshape(last_y.shape[0] // 2, -1)]))
    expected = YuvToRgb().convert(p016, _video(reader).encoding)
    assert _video(reader).encoding.bit_depth == bit_depth
    last = int(reader.frames_timestamps_us[-1, 1])
    for device_output in (False, True):
        image = reader.get_image(last, decoders={"video": nvdec.PyNvVideoCodecDecoder(device_output=device_output)})
        assert torch.equal(torch.from_dlpack(image).cpu(), expected)
    # The test pattern at 8 bits (the high bits of the reference samples) converts to about the same colours
    shift = 16 - 8
    nv12 = torch.from_numpy(np.concatenate([last_y >> shift, (last_uv >> shift).reshape(last_y.shape[0] // 2, -1)]))
    rgb8 = YuvToRgb().convert(nv12.to(torch.uint8), dataclasses.replace(_video(reader).encoding, bit_depth=8))
    assert (expected.to(torch.int32) - rgb8.to(torch.int32)).abs().max() <= 6  # the dropped low bits


def test_forward_key_frames_are_stored() -> None:
    """AV1 forward key frames (hidden key frames, shown later): one GOP (containers mark the first packet only), all
    frames stored and indexed (not decoded here: they may crash NVDEC)"""
    reader, reference = write_fixture("av1_fwd_kf")
    assert (reader.frames_count, len(_video(reader)._gop_decode_start), len(reference)) == (24, 1, 24)
    (clip,) = _video(reader).get_encoded_video_clips([12])
    assert len(clip.packets) == 24


#: GetDecoderCaps of a GPU decoding 8-bit H.264 of 48x16 to 4096x4096, not AV1
_CAPS = {
    "H264": {
        "supported": 1,
        "width_min": 48,
        "height_min": 16,
        "width_max": 4096,
        "height_max": 4096,
        "mb_num_max": 65536,
    },
    "AV1": {"supported": 0, "width_min": 0, "height_min": 0, "width_max": 0, "height_max": 0, "mb_num_max": 0},
}


@pytest.mark.parametrize(
    "codec, width, height, reason",
    [
        (VideoEncoding.Codec.H264, 192, 144, None),
        (VideoEncoding.Codec.AV1, 192, 144, "NVDEC of GPU 0 doesn't decode 8-bit av1 video"),
        (VideoEncoding.Codec.H264, 32, 144, "NVDEC of GPU 0 decodes h264 video of 48x16 to 4096x4096, not 32x144"),
        (VideoEncoding.Codec.H264, 192, 4098, "NVDEC of GPU 0 decodes h264 video of 48x16 to 4096x4096, not 192x4098"),
    ],
)
def test_gpu_capabilities(codec: VideoEncoding.Codec, width: int, height: int, reason: str) -> None:
    """The decoder supports the codecs and resolutions the GPU's NVDEC decodes (queried once per GPU, codec, chroma
    format and bit depth); reads of others raise LookupError naming why"""
    caps = unittest.mock.Mock(side_effect=lambda gpuid, codec, chromaformat, bitdepth: _CAPS[str(codec).split(".")[-1]])
    with unittest.mock.patch.object(importlib.import_module("PyNvVideoCodec"), "GetDecoderCaps", caps):
        decoder = nvdec.PyNvVideoCodecDecoder(gpu=0)
        encoding = VideoEncoding(codec, width, height)
        support = decoder.supports(encoding, form=ImageForm.RGB8)
        assert (support.reason, bool(support)) == (reason, reason is None)
        if reason:
            with pytest.raises(LookupError, match=re.escape(reason)):
                video_decoder(encoding, {"video": decoder}, ImageForm.RGB8)
        decoder.supports(encoding, form=ImageForm.RGB8)
    caps.assert_called_once()


def test_failed_decodes_drop_their_session() -> None:
    """A session failing to decode a clip isn't reused (it may hold state of the clip, e.g., buffered frames)"""
    reader, reference = write_fixture("h264_bframes")
    (clip,) = _video(reader).get_encoded_video_clips([3])
    fails = [True]

    class FailingOnce(NV12):
        def convert(self, samples: torch.Tensor, encoding: VideoEncoding) -> torch.Tensor:
            if fails.pop() if fails else False:
                raise ValueError("conversion failed")
            return super().convert(samples, encoding)

    with _ObservedSessions() as sessions:
        decoder = _decoder(FailingOnce())
        with pytest.raises(ValueError, match="conversion failed"):
            decoder.decode_clip(clip, form=ImageForm.RGB8)
        assert _decode(decoder, [clip]) == {3: reference[3]}
    assert len(sessions.fed) == 2


_FORKED: Dict[str, Tuple[nvdec.PyNvVideoCodecDecoder, EncodedVideoClip]] = {}


def _decode_in_fork() -> str:
    decoder, clip = _FORKED["decoding"]
    try:
        decoder.decode_clip(clip, form=ImageForm.RGB8)
    except RuntimeError as error:
        return str(error)
    return "decoded"


def _supports_in_fork() -> Tuple[bool, str]:
    decoder, clip = _FORKED["decoding"]
    support = decoder.supports(clip.encoding, form=ImageForm.RGB8)
    return bool(support), support.reason or ""


def _read_in_fork() -> str:
    decoder, clip = _FORKED["decoding"]
    try:
        video_decoder(clip.encoding, {"video": decoder}, ImageForm.RGB8)
    except LookupError as error:  # (UndecodableError)
        return str(error)
    return "decodable"


_FORKED_READ: Dict[str, Any] = {}


def _read_with_builtin_in_fork() -> Tuple[List[str], List[np.ndarray]]:
    """Reads frames with the built-in video decoder, returning the types of the decoders decoding them and the images"""
    reader, wanted = _FORKED_READ["reader"]
    used: List[str] = []
    for decoder_type in (PyAVDecoder, nvdec.PyNvVideoCodecDecoder):
        decode_clip = decoder_type.decode_clip

        def recording(self: Any, clip: EncodedVideoClip, *, form: ImageForm, decode: Any = decode_clip) -> Any:
            used.append(type(self).__name__)
            return decode(self, clip, form=form)

        setattr(decoder_type, "decode_clip", recording)  # (the forked process only)
    images = [image.to_numpy() for image in reader.get_images(wanted)]  # the built-in video decoder
    return used, images


def test_builtin_decoder_decodes_in_processes_forked_after_cuda_use() -> None:
    """Reads with the built-in video decoder in processes forked after the parent used CUDA (e.g., data loader workers)
    decode with PyAV: the parent's images, within the decoders' conversions"""
    pytest.importorskip("av")
    reader, _ = write_fixture("h264_bframes")
    wanted = [int(timestamp) for timestamp in reader.frames_timestamps_us[:4, 1]]
    _FORKED_READ["reader"] = (reader, wanted)
    parent = [image.to_numpy() for image in reader.get_images(wanted)]  # NVDEC, uses CUDA in this process
    with multiprocessing.get_context("fork").Pool(1) as pool:
        used, forked = pool.apply(_read_with_builtin_in_fork)
    assert used and set(used) == {"PyAVDecoder"}
    for nvdec_image, pyav_image in zip(parent, forked):
        assert nvdec_image.shape == pyav_image.shape
        assert np.abs(nvdec_image.astype(int) - pyav_image.astype(int)).max() <= 2


def test_forked_processes_fail_clearly() -> None:
    """Processes forked after the parent used CUDA can't decode: a clear error instead of CUDA errors / crashes. Reads
    ask ``supports`` first: it answers without touching CUDA, so reads raise UndecodableError naming the fork."""
    reader, _ = write_fixture("h264_bframes")
    (clip,) = _video(reader).get_encoded_video_clips([0])
    _FORKED["decoding"] = (_decoder(), clip)
    _decode_in_fork()  # uses CUDA in this process
    with multiprocessing.get_context("fork").Pool(1) as pool:
        assert "forked after the parent used the GPU" in pool.apply(_decode_in_fork)
        supported, reason = pool.apply(_supports_in_fork)
        assert not supported and "forked after the parent used the GPU" in reason
        assert "forked after the parent used the GPU" in pool.apply(_read_in_fork)


def _store_demuxed(container: str) -> CameraSensorComponent.Reader:
    """Stores the video of a container file of the test data, demuxed by EncodedVideo (frame timestamps by display
    rank)"""
    runfiles = Runfiles.Create()
    assert runfiles is not None
    video = EncodedVideo.create(runfiles.Rlocation(f"test-data-video/{container}") or "")
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**8), {})
    ranks = np.arange(sum(1 for _ in video.packets()))
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera")
    camera.store_video(video.with_frame_timestamps(np.stack([ranks * 1_000, ranks * 1_000 + 1], axis=1)))
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(CameraSensorComponent.Reader)
    return reader["camera"]


@pytest.mark.parametrize("container", ["av1.mp4", "av1.mkv", "av1.ivf", "hevc_open_gop.mp4", "h264_bframes.mp4"])
def test_containers_to_images(container: str) -> None:
    """Containers -> EncodedVideo -> video camera -> images: bit-exact to the reference decode, read in one batch and
    frame by frame backwards (random reads)"""
    _, _, fixture = load_fixture(container.split(".")[0])
    reader = _store_demuxed(container)
    assert reader.frames_count == len(fixture["yuv_md5"]) == 24
    decoder = _decoder()
    timestamps = [int(t) for t in reader.frames_timestamps_us[:, 1]]
    batch = [md5(image) for image in reader.get_images(timestamps, decoders={"video": decoder})]
    _video(reader).set_video_frame_cache(VideoFrameCache(VideoFrameCache.Parameters(gops=0)))
    backwards = [md5(reader.get_image(t, decoders={"video": decoder})) for t in reversed(timestamps)]
    assert batch == backwards[::-1] == list(fixture["yuv_md5"])


@pytest.mark.parametrize(
    "container, bit_depth, rejected",
    [
        # The demuxer reports 8 bits also of 10-bit streams: the encoding is the one the codec configuration states
        ("h264_10bit.mkv", 10, None),
        ("hevc_10bit.mkv", 10, None),
        ("av1_10bit.mkv", 10, None),
        # New SPS / sequence header at another resolution mid-stream
        ("h264_resolution_change.mkv", 8, "h264 128x96"),
        ("hevc_resolution_change.mkv", 8, "hevc 128x96"),
        ("av1_resolution_change.mkv", 8, "av1 128x96"),
    ],
)
def test_demuxed_formats(container: str, bit_depth: int, rejected: Optional[str]) -> None:
    """Demuxed videos store as their codec configuration states; format changes mid-stream are rejected"""
    if rejected:
        with pytest.raises(ValueError, match=f"changes its format mid-stream .{rejected} yuv420 8-bit after"):
            _store_demuxed(container)
    else:
        reader = _store_demuxed(container)
        assert (_video(reader).encoding.bit_depth, reader.frames_count) == (bit_depth, 24)


_NATIVE_FORMATS = [
    (chroma_format, bit_depth)
    for chroma_format in (
        VideoEncoding.ChromaFormat.MONO,
        VideoEncoding.ChromaFormat.YUV420,
        VideoEncoding.ChromaFormat.YUV444,
    )
    for bit_depth in (8, 10, 12)
]


@pytest.mark.parametrize("device_output", [False, True])
@pytest.mark.parametrize("chroma_format, bit_depth", _NATIVE_FORMATS)
def test_native_form_is_bit_exact(
    chroma_format: VideoEncoding.ChromaFormat, bit_depth: int, device_output: bool
) -> None:
    """NATIVE: the samples NVDEC decodes from lossless video are the encoded ones, at their bit depth (shifted from
    the MSB-aligned surfaces; mono [H, W, 1], 4:2:0 its luma [H, W, 1], 4:4:4 [H, W, 3]); formats the GPU's NVDEC
    doesn't decode are skipped with the decoder's reason"""
    clip, stored = lossless_hevc_clip(chroma_format, bit_depth)
    decoder = _decoder(device_output=device_output)
    if not (support := decoder.supports(clip.encoding, form=ImageForm.NATIVE)):
        # (the exception of pytest.skip: ty mistypes calls of pytest.skip)
        raise pytest.skip.Exception(f"NVDEC: {support.reason}")
    for wanted in (clip.wanted_frame_indices, (4,)):
        images = decoder.decode_clip(dataclasses.replace(clip, wanted_frame_indices=wanted), form=ImageForm.NATIVE)
        for frame, image in zip(wanted, images):
            planes = stored[frame][:1] if chroma_format is VideoEncoding.ChromaFormat.YUV420 else stored[frame]
            expected = np.stack(planes, axis=-1)
            if device_output:
                assert isinstance(image, torch.Tensor) and image.is_cuda
                array = image.cpu().numpy().view(expected.dtype)
            else:
                assert isinstance(image, np.ndarray)
                array = image
            assert array.dtype == expected.dtype and array.shape == expected.shape, (array.dtype, array.shape)
            np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("codec", [VideoEncoding.Codec.H264, VideoEncoding.Codec.HEVC])
def test_full_range_8_bit_video_decodes_as_pyav(codec: VideoEncoding.Codec) -> None:
    """8-bit 4:2:0 H.264 / HEVC stating full range (FFmpeg: yuvj420p): NVDEC and PyAV decode the same images, NATIVE and
    RGB8, with the stated full range and with the range overridden (as with_color stores it)"""
    from ncore.impl.data.camera_codecs.pyav import PyAVDecoder

    clip, _ = lossless_hevc_clip(VideoEncoding.ChromaFormat.YUV420, 8, full_range=True, codec=codec)
    limited = dataclasses.replace(clip.encoding.color, sample_range=VideoEncoding.Color.Range.LIMITED)
    for encoding in (clip.encoding, dataclasses.replace(clip.encoding, color=limited)):
        for form in (ImageForm.NATIVE, ImageForm.RGB8):
            clip_of = dataclasses.replace(clip, encoding=encoding)
            nvdec_images = _decoder(YuvToRgb()).decode_clip(clip_of, form=form)
            pyav_images = PyAVDecoder().decode_clip(clip_of, form=form)
            for nvdec_image, pyav_image in zip(nvdec_images, pyav_images):
                np.testing.assert_array_equal(np.asarray(nvdec_image), np.asarray(pyav_image))


def test_supports_matrix() -> None:
    """RGB8 of 4:2:0 video only, NATIVE of mono, 4:2:0 and 4:4:4 video (as far as the GPU's NVDEC decodes them);
    unknown forms named. The GPU's capabilities are queried per chroma format."""
    decoder = _decoder()
    module = optional_deps.NVDEC.module()
    for chroma_format in VideoEncoding.ChromaFormat:
        encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 256, 144, chroma_format)
        rgb8 = decoder.supports(encoding, form=ImageForm.RGB8)
        planes = decoder.supports(encoding, form=ImageForm.NATIVE)
        if chroma_format is not VideoEncoding.ChromaFormat.YUV420:
            assert not rgb8 and rgb8.reason == "only yuv420 video of 8, 10 or 12 bits decodes to rgb8", rgb8
        if chroma_format is VideoEncoding.ChromaFormat.YUV422:
            assert not planes and "only mono or yuv420 or yuv444" in str(planes.reason), planes
            continue
        caps = module.GetDecoderCaps(
            gpuid=torch.cuda.current_device(),
            codec=module.cudaVideoCodec.HEVC,
            chromaformat=module.cudaVideoChromaFormat.__members__[
                nvdec.PyNvVideoCodecDecoder._CHROMA_FORMATS[chroma_format]
            ],
            bitdepth=8,
        )
        assert bool(planes) is bool(caps["supported"]), (chroma_format, planes, caps)
        if not caps["supported"]:
            assert planes.reason == f"NVDEC of GPU 0 doesn't decode 8-bit {chroma_format.value} hevc video", planes
    unknown = decoder.supports(VideoEncoding(VideoEncoding.Codec.HEVC, 256, 144), form=cast(ImageForm, "future"))
    assert not unknown and unknown.reason == "no 'future' form"
    # The identity matrix (RGB coded as YUV): not converted to RGB8
    identity = VideoEncoding.Color(VideoEncoding.Color.Matrix.IDENTITY, VideoEncoding.Color.Range.FULL)
    for chroma_format in (VideoEncoding.ChromaFormat.YUV420, VideoEncoding.ChromaFormat.YUV444):
        encoding = VideoEncoding(VideoEncoding.Codec.HEVC, 256, 144, chroma_format, color=identity)
        assert not decoder.supports(encoding, form=ImageForm.RGB8)
