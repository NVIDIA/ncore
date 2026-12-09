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

"""Decoding of video camera components with the PyNvVideoCodec decoder (requires an NVIDIA GPU)"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np
import torch

from parameterized import parameterized
from python.runfiles import Runfiles
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs import nvc as nvc_module
from ncore.impl.data.camera_codecs import yuv
from ncore.impl.data.camera_codecs.decoded_images import DecodedImage
from ncore.impl.data.camera_codecs.defaults import CameraDecoders, get_default_decoders
from ncore.impl.data.camera_codecs.nvc import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache, video_decoders
from ncore.impl.data.types import Device, DLPackArray
from ncore.impl.data.v4.components import (
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
    VideoCameraSensorComponent,
)


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None
#: The decodable fixtures (8-bit 4:2:0): closed / open GOPs, B-frames (incl. B-pyramids), all codecs
FIXTURES = ["h264_bframes", "h264_open_gop_bpyramid", "hevc_closed_gop", "hevc_open_gop", "av1"]
#: Fixtures with open GOPs (GOPs with leading frames referencing the previous GOP)
OPEN_GOP_FIXTURES = ["h264_open_gop_bpyramid", "hevc_open_gop"]


def _fixture_path(name: str) -> str:
    assert _RUNFILES is not None
    return _RUNFILES.Rlocation(f"test-data-video/{name}") or ""


#: The outputs of the decoder
_OUTPUTS: Tuple[Literal["rgb", "native-rgb", "nv12"], ...] = ("rgb", "native-rgb", "nv12")


def _decode(decoder: PyNvVideoCodecDecoder, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
    """Decodes a clip, returning its decoded images by their frame indices (decoders return them in the order of the
    clip's wanted frame indices)"""
    images = decoder.decode_clip(clip)
    assert len(images) == len(clip.wanted_frame_indices)
    return dict(zip(clip.wanted_frame_indices, images))


def _image(frames: Dict[int, DLPackArray], frame_index: int) -> np.ndarray:
    """A decoded image in CPU memory"""
    return np.from_dlpack(frames[frame_index])


def _tensor(frames: Dict[int, DLPackArray], frame_index: int) -> torch.Tensor:
    """A decoded image (in CPU / GPU memory) as tensor"""
    return torch.from_dlpack(frames[frame_index])


def _load(name: str) -> Tuple[VideoEncoding, np.lib.npyio.NpzFile]:
    with open(_fixture_path(f"{name}.json")) as f:
        meta = json.load(f)
    fixture = np.load(_fixture_path(f"{name}.npz"))
    encoding = VideoEncoding(
        codec=VideoEncoding.Codec(meta["codec"]),
        codec_config=fixture["codec_config"].tobytes(),
        width=meta["width"],
        height=meta["height"],
        chroma_format=VideoEncoding.ChromaFormat(meta["chroma_format"]),
        bit_depth=8,
        color=VideoEncoding.Color(
            primaries=1, transfer=1, matrix=meta["color_matrix"], range=VideoEncoding.Color.Range(meta["range"])
        ),
    )
    return encoding, fixture


def _write(
    name: str, directory: str, decode_only: Sequence[int] = ()
) -> Tuple[VideoCameraSensorComponent.Reader, np.ndarray]:
    """Stores a fixture as video camera, returning its reader and the reference YUV digests of its frames (by frame
    index; the packets of the given display ranks are stored as decode-only packets, without timestamps)"""
    encoding, fixture = _load(name)
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name=name,
        sequence_id=name,
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
        store_type="itar",
    )
    camera_writer = writer.register_component_writer(VideoCameraSensorComponent.Writer, "camera")
    camera_writer.set_stream(encoding)
    data = fixture["packet_data"].tobytes()
    offset = 0
    for size, keyframe, rank in zip(
        fixture["packet_sizes"], fixture["packet_keyframes"], fixture["packet_display_ranks"]
    ):
        camera_writer.store_packet(
            data[offset : offset + size],
            is_keyframe=bool(keyframe),
            display_rank=int(rank),
            frame_timestamps_us=(
                None if rank in decode_only else np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64)
            ),
        )
        offset += size
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(VideoCameraSensorComponent.Reader)[
        "camera"
    ]
    frame_ranks = [rank for rank in range(len(fixture["yuv_md5"])) if rank not in decode_only]
    return reader, fixture["yuv_md5"][frame_ranks]


def _md5(nv12: DLPackArray) -> str:
    """Digest of the YUV planes of an NV12 frame (the luma plane, then the interleaved chroma plane)"""
    return hashlib.md5(np.ascontiguousarray(np.from_dlpack(nv12)).tobytes()).hexdigest()


# Decoder used before forking, inherited by forked processes
_FORKED_DECODER: Dict[str, PyNvVideoCodecDecoder] = {}


def _decode_error(clip: EncodedVideoClip) -> str:
    """Decodes a clip with the inherited decoder (in a forked process), returning the error"""
    try:
        _FORKED_DECODER["decoder"].decode_clip(clip)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return ""


#: GPU tests can be skipped (e.g., on CPU-only runners: bazel test --config=no-gpu)
NO_GPU = os.environ.get("NCORE_NO_GPU_TESTS", "0") in ("1", "true", "True", "TRUE") or not torch.cuda.is_available()


@unittest.skipIf(NO_GPU, "requires a GPU (NVDEC)")
class TestPyNvVideoCodecDecoder(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_decodes_bit_exact_yuv(self, name: str) -> None:
        """Every frame decodes to the reference YUV planes, GOP-wise and as isolated random accesses"""
        reader, reference = _write(name, self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        self.assertTrue(decoder.supports(reader.video_encoding))

        frames_count = reader.frames_count
        self.assertEqual(frames_count, len(reference))
        decoded: Dict[int, str] = {}
        for clip in reader.get_encoded_video_clips(range(frames_count)):
            decoded.update({int(t): _md5(yuv) for t, yuv in _decode(decoder, clip).items()})
        self.assertEqual([decoded[i] for i in range(frames_count)], list(reference))

        for index in (0, frames_count // 2, frames_count - 1, 5):
            (clip,) = reader.get_encoded_video_clips([index])
            (yuv,) = decoder.decode_clip(clip)
            self.assertEqual(_md5(yuv), reference[index], index)

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_decodes_in_wanted_order(self, name: str) -> None:
        """Decoded images are returned in the order of the wanted frame indices (also for sparse subsets of the frames
        of clips, and frames whose decode order differs from their display order)"""
        reader, reference = _write(name, self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        frames_count = reader.frames_count
        for wanted in (
            list(range(frames_count)),
            list(range(1, frames_count, 3)),
            [frames_count - 1, 2, 1],
        ):
            for clip in reader.get_encoded_video_clips(wanted):
                indices = list(clip.wanted_frame_indices)
                self.assertEqual(indices, sorted(set(indices) & set(wanted)))
                self.assertEqual(
                    {i: _md5(yuv) for i, yuv in zip(indices, decoder.decode_clip(clip))},
                    {i: reference[i] for i in indices},
                )

    @parameterized.expand(
        [
            (name, case)
            for name in FIXTURES
            for case in ("last", "last_two", "last_three", "leading", "leading_and_last", "middle")
        ]
    )
    def test_decodes_clips_with_decode_only_packets(self, name: str, case: str) -> None:
        """Decode-only packets (frame index -1: frames outside of the stored time range, or without timestamps) are
        decoded but not returned, wherever they are in display order: every returned image is the image of its frame.

        Passing frame indices as presentation timestamps returned the images of other frames for trailing decode-only
        packets (decoded before frames displayed before them: "last", "last_two", "last_three", "leading_and_last") of
        the H.264 / HEVC fixtures; the other placements ("leading", "middle", and all placements of the AV1 fixture)
        happened to decode right with them, and are guards."""
        frames_count = len(_load(name)[1]["yuv_md5"])
        decode_only = {
            "last": [frames_count - 1],
            "last_two": [frames_count - 2, frames_count - 1],
            "last_three": [frames_count - 3, frames_count - 2, frames_count - 1],
            "leading": [0, 1],
            "leading_and_last": [0, 1, frames_count - 2, frames_count - 1],
            # (a frame without timestamps between frames, e.g., a B-frame)
            "middle": [frames_count - 6],
        }[case]
        reader, reference = _write(name, self._tmp.name, decode_only)
        self.assertEqual(reader.frames_count, frames_count - len(decode_only))
        # (the camera's clips hold the decode-only packets, except leading ones of an open first GOP: dropped)
        packets = [t for clip in reader.get_encoded_video_clips(range(reader.frames_count)) for t, _, _ in clip.packets]
        self.assertIn(-1, packets)
        # (decoded by one decoder in sequence, and each clip by a fresh decoder: decoders keep state across clips)
        shared = PyNvVideoCodecDecoder(output="nv12")
        for wanted in (
            list(range(reader.frames_count)),
            [reader.frames_count - 1],
            list(range(1, reader.frames_count, 2)),
            list(range(reader.frames_count))[::-1],
        ):
            for decoder in (shared, None):
                decoded = {
                    i: _md5(yuv)
                    for clip in reader.get_encoded_video_clips(wanted)
                    for i, yuv in _decode(decoder or PyNvVideoCodecDecoder(output="nv12"), clip).items()
                }
                self.assertEqual(sorted(decoded), sorted(set(wanted)))
                mislabeled = [i for i in sorted(decoded) if decoded[i] != reference[i]]
                self.assertEqual(
                    mislabeled,
                    [],
                    f"images of other frames (wanted {wanted}, {'shared' if decoder else 'fresh'} decoder)",
                )

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_open_gops_are_detected(self, name: str) -> None:
        """GOPs with leading frames (and only those) are decoded starting at the previous GOP"""
        reader, _ = _write(name, self._tmp.name)
        open_gops = [g for g in range(reader.gop_count) if reader.gop_decode_start[g] != g]
        self.assertEqual(bool(open_gops), name in OPEN_GOP_FIXTURES)

    @parameterized.expand([(name,) for name in OPEN_GOP_FIXTURES])
    def test_open_gop_leading_frames_decode_from_the_previous_gop(self, name: str) -> None:
        """The leading frames of an open GOP decode bit-exactly from their clip, which starts one GOP earlier"""
        reader, reference = _write(name, self._tmp.name)
        open_gops = [g for g in range(reader.gop_count) if reader.gop_decode_start[g] != g]
        self.assertTrue(open_gops)

        leading = [f for f in reader.frames_of_gop(open_gops[0]) if f < min(reader.frames_of_gop(open_gops[0])) + 2]
        (clip,) = reader.get_encoded_video_clips(leading)
        self.assertEqual(clip.packets[0][0], reader.frames_of_gop(open_gops[0] - 1)[0])
        decoder = PyNvVideoCodecDecoder(output="nv12")
        self.assertEqual([_md5(yuv) for yuv in decoder.decode_clip(clip)], list(reference[leading]))

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_rgb_output_uses_the_reference_conversion(self, name: str) -> None:
        """RGB images (on the CPU and the GPU) are the reference conversion of the decoded YUV samples"""
        reader, _ = _write(name, self._tmp.name)
        _, fixture = _load(name)
        last = reader.frames_count - 1
        (clip,) = reader.get_encoded_video_clips([last])
        y, uv = torch.from_numpy(fixture["last_y"]), torch.from_numpy(fixture["last_uv"])

        for device_output in (False, True):
            with self.subTest(device_output=device_output):
                rgb = _tensor(_decode(PyNvVideoCodecDecoder(device_output=device_output), clip), last)
                self.assertEqual(tuple(rgb.shape), (reader.video_encoding.height, reader.video_encoding.width, 3))
                self.assertEqual(rgb.device.type, "cuda" if device_output else "cpu")
                expected = yuv.YuvToRgb.parse("bt709-limited").yuv420(y, uv)
                self.assertTrue(bool((rgb.cpu() == expected).all()))
                forced = _tensor(
                    _decode(
                        PyNvVideoCodecDecoder(
                            color=yuv.YuvToRgb.Options.forcing("bt601-full"), device_output=device_output
                        ),
                        clip,
                    ),
                    last,
                )
                expected = yuv.YuvToRgb.parse("bt601-full").yuv420(y, uv)
                self.assertTrue(bool((forced.cpu() == expected).all()))

    def test_unsupported_streams_are_rejected(self) -> None:
        """Streams which aren't 8-bit 4:2:0 can't be stored, and the decoder doesn't support them"""
        encoding, _ = _load("h264_yuv422")
        self.assertIs(encoding.chroma_format, VideoEncoding.ChromaFormat.YUV422)
        self.assertFalse(PyNvVideoCodecDecoder().supports(encoding))
        with self.assertRaisesRegex(ValueError, "chroma format yuv422"):
            _write("h264_yuv422", self._tmp.name)

    def test_unspecified_color_uses_the_fallbacks(self) -> None:
        """Streams not stating their colour description decode with the decoder's fallbacks (default: BT.709, limited
        range); without fallbacks they fail"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        (clip,) = reader.get_encoded_video_clips([0])
        unspecified = dataclasses.replace(
            clip, encoding=dataclasses.replace(reader.video_encoding, color=VideoEncoding.Color())
        )
        np.testing.assert_array_equal(
            _image(_decode(PyNvVideoCodecDecoder(), unspecified), 0), _image(_decode(PyNvVideoCodecDecoder(), clip), 0)
        )
        with self.assertRaisesRegex(ValueError, "matrix"):
            PyNvVideoCodecDecoder(color=yuv.YuvToRgb.Options(fallback_matrix=None)).decode_clip(unspecified)

    def test_native_rgb_is_within_one_of_the_reference(self) -> None:
        """NVDEC's own conversion (BT.709, limited range) for reference"""
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        (clip,) = reader.get_encoded_video_clips([5])
        native = _image(_decode(PyNvVideoCodecDecoder(output="native-rgb"), clip), 5).astype(int)
        reference = _image(_decode(PyNvVideoCodecDecoder(), clip), 5).astype(int)
        self.assertLessEqual(np.abs(native - reference).max(), 1)

    def test_device_output_stays_on_the_gpu(self) -> None:
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        for output in _OUTPUTS:
            decoder = PyNvVideoCodecDecoder(output=output, device_output=True)
            self.assertEqual(str(decoder.device), "cuda:0")
            (clip,) = reader.get_encoded_video_clips([3])
            (image,) = decoder.decode_clip(clip)
            self.assertEqual(image.__dlpack_device__()[0], 2)  # kDLCUDA

    def test_device_output_reads_return_gpu_images(self) -> None:
        """Reads decoding with device_output=True return decoded images in GPU memory: consumed without copies via
        DLPack (torch.from_dlpack), not convertible to CPU types, converted to RGB on the GPU; each read returns images
        owned by the caller (copies of the cached images, on the GPU)"""
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        decoders: CameraDecoders = {"video": [PyNvVideoCodecDecoder(device_output=True)]}
        timestamp_us = int(reader.frames_timestamps_us[3, 1])
        image = reader.get_decoded_image(timestamp_us, decoders=decoders)
        self.assertIsInstance(image, DecodedImage)
        self.assertEqual(image.device, Device("cuda", torch.cuda.current_device()))
        self.assertEqual(image.__dlpack_device__()[0], 2)  # kDLCUDA
        encoding = reader.video_encoding
        self.assertEqual(image.shape, (encoding.height, encoding.width, 3))
        tensor = torch.from_dlpack(image)
        self.assertTrue(tensor.is_cuda)
        self.assertEqual(torch.from_dlpack(image).data_ptr(), tensor.data_ptr())  # (without copies)
        with self.assertRaisesRegex(TypeError, "CPU memory"):
            image.to_numpy()
        with self.assertRaisesRegex(TypeError, "CPU memory"):
            image.to_pil_image()
        rgb = image.to_rgb()
        self.assertIs(rgb, image)
        self.assertTrue(torch.from_dlpack(rgb).is_cuda)

        (batch,) = reader.get_decoded_images([timestamp_us], decoders=decoders)
        self.assertEqual(batch.device, image.device)
        self.assertNotEqual(torch.from_dlpack(batch).data_ptr(), tensor.data_ptr())
        torch.testing.assert_close(torch.from_dlpack(batch), tensor)

        # (other outputs stay on the GPU as well, e.g., NV12 images of shape [H * 3/2, W])
        nv12 = reader.get_decoded_image(
            timestamp_us, decoders={"video": [PyNvVideoCodecDecoder(output="nv12", device_output=True)]}
        )
        self.assertEqual(nv12.shape, (encoding.height * 3 // 2, encoding.width))
        self.assertTrue(torch.from_dlpack(nv12).is_cuda)

    def test_default_gpu_is_the_current_cuda_device(self) -> None:
        """Without a given GPU, decoders decode on the current CUDA device (e.g., the device of a training rank), not on
        the first GPU"""
        with unittest.mock.patch.object(torch.cuda, "current_device", return_value=3):
            self.assertEqual(str(PyNvVideoCodecDecoder(device_output=True).device), "cuda:3")
            self.assertEqual(str(PyNvVideoCodecDecoder(gpu=1, device_output=True).device), "cuda:1")
        # (resolved at each use: e.g., decoders created before the process selected its device)
        decoder = PyNvVideoCodecDecoder(device_output=True)
        for current in (2, 5):
            with unittest.mock.patch.object(torch.cuda, "current_device", return_value=current):
                self.assertEqual(str(decoder.device), f"cuda:{current}")
            self.assertEqual(str(PyNvVideoCodecDecoder().device), "cpu")

    @parameterized.expand([(output,) for output in _OUTPUTS])
    def test_device_output_images_of_a_clip_are_independent(self, output: Literal["rgb", "native-rgb", "nv12"]) -> None:
        """All images of a clip decoded to GPU memory stay valid (are not overwritten by later images of the clip, or
        invalidated by the decoder going away)"""
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        frames = list(range(reader.frames_count))  # (frame indices)
        device: Dict[int, DLPackArray] = {}
        for clip in reader.get_encoded_video_clips(frames):
            device.update(_decode(PyNvVideoCodecDecoder(output=output, device_output=True), clip))
        host: Dict[int, DLPackArray] = {}
        for clip in reader.get_encoded_video_clips(frames):
            host.update(_decode(PyNvVideoCodecDecoder(output=output), clip))
        for index in frames:
            np.testing.assert_array_equal(_tensor(device, index).cpu().numpy(), _image(host, index), err_msg=str(index))

    def test_frame_cache_over_the_reader(self) -> None:
        reader, reference = _write("hevc_open_gop", self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        images = VideoFrameCache(reader).decode_images(list(range(reader.frames_count))[::-1], decoder)
        self.assertEqual([_md5(images[i]) for i in range(reader.frames_count)], list(reference))

    def test_registered_as_builtin(self) -> None:
        self.assertIsInstance(video_decoders.create("pynvvideocodec"), PyNvVideoCodecDecoder)
        (builtin,) = video_decoders._builtin_decoders()
        self.assertIsInstance(builtin, PyNvVideoCodecDecoder)
        (default,) = get_default_decoders()["video"]
        self.assertIs(default, builtin)

    def test_forked_processes_fail_clearly(self) -> None:
        """CUDA can't be used in processes forked after it was initialized (e.g., data loader worker processes forked
        after decoding in the parent): decoding fails with an explanation instead of CUDA errors / crashes"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        _FORKED_DECODER["decoder"] = decoder = PyNvVideoCodecDecoder(output="nv12")
        self.addCleanup(_FORKED_DECODER.clear)
        (clip,) = reader.get_encoded_video_clips([0])
        decoder.decode_clip(clip)  # (creates a session in this process)

        context = multiprocessing.get_context("fork")
        with context.Pool(1) as pool:
            error = pool.apply_async(_decode_error, (clip,)).get(timeout=60)
        self.assertRegex(error, "^RuntimeError: .*fork.*spawn")

    @parameterized.expand([("current_device", "None"), ("explicit_gpu", "0")])
    def test_processes_forked_after_torch_used_cuda_fail_clearly(self, name: str, gpu: str) -> None:
        """Processes forked after the parent used CUDA through torch only (e.g., data loader worker processes of a
        training process) fail with the explanation as well, instead of torch errors / CUDA driver crashes"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        (clip,) = reader.get_encoded_video_clips([0])
        clip_path = os.path.join(self._tmp.name, "clip.pkl")
        with open(clip_path, "wb") as f:
            pickle.dump(clip, f)
        # (a fresh process: the parent must not have used NCore's decoder)
        code = (
            "import multiprocessing, pickle, torch\n"
            "from ncore.impl.data.camera_codecs.nvc import PyNvVideoCodecDecoder\n"
            f"clip = pickle.load(open({clip_path!r}, 'rb'))\n"
            f"decoder = PyNvVideoCodecDecoder(gpu={gpu}, output='nv12')\n"
            "torch.zeros(1, device='cuda')  # (the parent uses CUDA through torch)\n"
            "def decode(clip):\n"
            "    try:\n"
            "        decoder.decode_clip(clip)\n"
            "    except Exception as error:\n"
            "        return f'{type(error).__name__}: {error}'\n"
            "    return 'decoded'\n"
            "with multiprocessing.get_context('fork').Pool(1) as pool:\n"
            "    print(pool.apply_async(decode, (clip,)).get(timeout=60))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout.strip(), "^RuntimeError: GPU video decoding is not possible .*fork.*spawn")

    def test_streams_of_different_resolutions(self) -> None:
        """Streams of different resolutions (e.g., of cameras of different resolutions) decode in sessions of their
        own: NVDEC sessions are limited to the resolution of their first stream"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        (clip,) = reader.get_encoded_video_clips([0])
        large = dataclasses.replace(clip, encoding=dataclasses.replace(clip.encoding, width=1920, height=1080))
        decoder = PyNvVideoCodecDecoder(output="nv12")
        sessions: List[unittest.mock.Mock] = []

        def create_decoder(**kwargs: object) -> unittest.mock.Mock:
            sessions.append(session := unittest.mock.Mock(Decode=unittest.mock.Mock(return_value=[])))
            return session

        with unittest.mock.patch.object(nvc_module.nvc, "CreateDecoder", side_effect=create_decoder):
            for decoded in (clip, large, clip, large):
                # (the mocked sessions return no frames)
                with self.assertRaisesRegex(RuntimeError, r"didn't return the wanted frames \[0\]"):
                    decoder.decode_clip(decoded)
        self.assertEqual(len(sessions), 2)
        # (each session decoded the clips of its resolution: packets and end of stream, twice)
        self.assertEqual([s.Decode.call_count for s in sessions], [2 * (len(clip.packets) + 1)] * 2)

    def test_failed_decodes_dont_affect_later_decodes(self) -> None:
        """A decode failing mid-clip drops its session (with state of the clip, e.g., buffered frames, which later
        clips would return), later decodes decode in a new session"""
        reader, reference = _write("h264_bframes", self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        clips = reader.get_encoded_video_clips(range(reader.frames_count))
        with unittest.mock.patch.object(decoder, "_image", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                decoder.decode_clip(clips[0])
        self.assertEqual(decoder._sessions, {})
        (clip,) = reader.get_encoded_video_clips([1])
        self.assertEqual({t: _md5(yuv) for t, yuv in _decode(decoder, clip).items()}, {1: reference[1]})

    def test_supports_respects_the_hardware_limits(self) -> None:
        """NVDEC decodes HEVC from 144x144 pixels only (H.264 from 48x16)"""
        encoding, _ = _load("hevc_open_gop")
        decoder = PyNvVideoCodecDecoder()
        self.assertTrue(decoder.supports(encoding))
        self.assertFalse(decoder.supports(dataclasses.replace(encoding, width=128, height=96)))
        self.assertTrue(
            decoder.supports(dataclasses.replace(encoding, codec=VideoEncoding.Codec.H264, width=128, height=96))
        )
        self.assertFalse(decoder.supports(dataclasses.replace(encoding, bit_depth=10)))


if __name__ == "__main__":
    unittest.main()
