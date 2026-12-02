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
import tempfile
import unittest

from typing import Any, Dict, Tuple, cast

import numpy as np
import torch

from parameterized import parameterized
from python.runfiles import Runfiles
from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import decoders, yuv
from ncore.impl.data.decoders import ColorConversion, VideoFrameDecoder
from ncore.impl.data.decoders_nvc import PyNvVideoCodecDecoder
from ncore.impl.data.v4.components import (
    CameraVideoSensorComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)
from ncore.impl.data.video import ChromaFormat, ColorInfo, ColorRange, PacketTag, VideoCodec, VideoEncoding


_RUNFILES = Runfiles.Create()
assert _RUNFILES is not None
FIXTURES = ["h264_bframes", "hevc_open_gop", "av1"]


def _fixture_path(name: str) -> str:
    assert _RUNFILES is not None
    return _RUNFILES.Rlocation(f"_main/ncore/impl/data/testdata/video/{name}") or ""


def _frame(frames: Dict[PacketTag, Any], frame_index: int) -> Any:
    return frames[PacketTag(frame_index)]


def _load(name: str) -> Tuple[VideoEncoding, np.lib.npyio.NpzFile]:
    with open(_fixture_path(f"{name}.json")) as f:
        meta = json.load(f)
    fixture = np.load(_fixture_path(f"{name}.npz"))
    encoding = VideoEncoding(
        codec=VideoCodec(meta["codec"]),
        codec_config=fixture["codec_config"].tobytes(),
        width=meta["width"],
        height=meta["height"],
        chroma_format=ChromaFormat.YUV420,
        bit_depth=8,
        color=ColorInfo(primaries=1, transfer=1, matrix=meta["color_matrix"], range=ColorRange(meta["range"])),
    )
    return encoding, fixture


def _write(name: str, directory: str) -> Tuple[CameraVideoSensorComponent.Reader, np.ndarray]:
    """Stores a fixture as video camera, returning its reader and the reference YUV digests of its frames"""
    encoding, fixture = _load(name)
    writer = SequenceComponentGroupsWriter(
        output_dir_path=UPath(directory),
        store_base_name=name,
        sequence_id=name,
        sequence_timestamp_interval_us=HalfClosedInterval(0, 1_000_000),
        generic_meta_data={},
        store_type="itar",
    )
    camera_writer = writer.register_component_writer(CameraVideoSensorComponent.Writer, "camera")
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
            frame_timestamps_us=np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        offset += size
    reader = SequenceComponentGroupsReader(writer.finalize()).open_component_readers(CameraVideoSensorComponent.Reader)[
        "camera"
    ]
    return reader, fixture["yuv_md5"]


def _md5(nv12: Any) -> str:
    """Digest of the YUV planes of an NV12 frame (the luma plane, then the interleaved chroma plane)"""
    return hashlib.md5(np.ascontiguousarray(np.asarray(nv12)).tobytes()).hexdigest()


# Decoder used before forking, inherited by forked processes
_FORKED_DECODER: Dict[str, Any] = {}


def _decode_error(clip: Any) -> str:
    """Decodes a clip with the inherited decoder (in a forked process), returning the error"""
    try:
        _FORKED_DECODER["decoder"].decode(clip)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return ""


class TestPyNvVideoCodecDecoder(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_decodes_bit_exact_yuv(self, name: str) -> None:
        """Every frame decodes to the reference YUV planes, GOP-wise and as isolated random accesses"""
        reader, reference = _write(name, self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        self.assertTrue(decoder.supports(reader.encoding))

        frames_count = reader.frames_count
        self.assertEqual(frames_count, len(reference))
        decoded: Dict[int, str] = {}
        for clip in reader.get_clips(range(frames_count)):
            decoded.update({int(t): _md5(yuv) for t, yuv in decoder.decode(clip).items()})
        self.assertEqual([decoded[i] for i in range(frames_count)], list(reference))

        for index in (0, frames_count // 2, frames_count - 1, 5):
            (clip,) = reader.get_clips([index])
            (yuv,) = decoder.decode(clip).values()
            self.assertEqual(_md5(yuv), reference[index], index)

    def test_open_gop_leading_frames_need_the_previous_gop(self) -> None:
        """Decoding the leading frames of an open GOP from the GOP alone fails: the clip has to start one GOP earlier"""
        reader, reference = _write("hevc_open_gop", self._tmp.name)
        open_gops = [g for g in range(reader.gop_count) if reader.gop_decode_start[g] != g]
        self.assertTrue(open_gops)

        leading = [f for f in reader.frames_of_gop(open_gops[0]) if f < min(reader.frames_of_gop(open_gops[0])) + 2]
        (clip,) = reader.get_clips(leading)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        self.assertEqual([_md5(decoder.decode(clip)[t]) for t in sorted(clip.wanted)], list(reference[leading]))

    @parameterized.expand([(name,) for name in FIXTURES])
    def test_rgb_output_uses_the_reference_conversion(self, name: str) -> None:
        """RGB frames (on the CPU and the GPU) are the reference conversion of the decoded YUV samples"""
        reader, _ = _write(name, self._tmp.name)
        _, fixture = _load(name)
        last = reader.frames_count - 1
        (clip,) = reader.get_clips([last])
        y, uv = torch.from_numpy(fixture["last_y"]), torch.from_numpy(fixture["last_uv"])

        for device_output in (False, True):
            with self.subTest(device_output=device_output):
                rgb = torch.as_tensor(_frame(PyNvVideoCodecDecoder(device_output=device_output).decode(clip), last))
                self.assertEqual(tuple(rgb.shape), (reader.encoding.height, reader.encoding.width, 3))
                self.assertEqual(rgb.device.type, "cuda" if device_output else "cpu")
                expected = yuv.yuv420_to_rgb(y, uv, yuv.YuvToRgb.parse("bt709-limited"))
                self.assertTrue(bool((rgb.cpu() == expected).all()))
                forced = _frame(
                    PyNvVideoCodecDecoder(color=ColorConversion.of("bt601-full"), device_output=device_output).decode(
                        clip
                    ),
                    last,
                )
                expected = yuv.yuv420_to_rgb(y, uv, yuv.YuvToRgb.parse("bt601-full"))
                self.assertTrue(bool((torch.as_tensor(forced).cpu() == expected).all()))

    def test_unspecified_color_uses_the_fallbacks(self) -> None:
        """Streams not stating their colour description decode with the decoder's fallbacks (default: BT.709, limited
        range); without fallbacks they fail"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        (clip,) = reader.get_clips([0])
        unspecified = dataclasses.replace(clip, encoding=dataclasses.replace(reader.encoding, color=ColorInfo()))
        np.testing.assert_array_equal(
            _frame(PyNvVideoCodecDecoder().decode(unspecified), 0), _frame(PyNvVideoCodecDecoder().decode(clip), 0)
        )
        with self.assertRaisesRegex(ValueError, "matrix"):
            PyNvVideoCodecDecoder(color=ColorConversion(fallback_matrix=None)).decode(unspecified)

    def test_native_rgb_is_within_one_of_the_reference(self) -> None:
        """NVDEC's own conversion (BT.709, limited range) for reference"""
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        (clip,) = reader.get_clips([5])
        native = _frame(PyNvVideoCodecDecoder(output="native-rgb").decode(clip), 5).astype(int)
        reference = _frame(PyNvVideoCodecDecoder().decode(clip), 5).astype(int)
        self.assertLessEqual(np.abs(native - reference).max(), 1)

    def test_device_output_stays_on_the_gpu(self) -> None:
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        for output in ("rgb", "native-rgb", "nv12"):
            decoder = PyNvVideoCodecDecoder(output=cast(Any, output), device_output=True)
            self.assertEqual(str(decoder.device), "cuda:0")
            (clip,) = reader.get_clips([3])
            frame = _frame(decoder.decode(clip), 3)
            self.assertEqual(frame.__dlpack_device__()[0], 2)  # kDLCUDA

    @parameterized.expand([("rgb",), ("native-rgb",), ("nv12",)])
    def test_device_output_frames_of_a_clip_are_independent(self, output: str) -> None:
        """All frames of a clip decoded to GPU memory stay valid (are not overwritten by later frames of the clip, or
        invalidated by the decoder going away)"""
        reader, _ = _write("hevc_open_gop", self._tmp.name)
        frames = list(range(reader.frames_count))
        device: Dict[PacketTag, Any] = {}
        for clip in reader.get_clips(frames):
            device.update(PyNvVideoCodecDecoder(output=cast(Any, output), device_output=True).decode(clip))
        host: Dict[PacketTag, Any] = {}
        for clip in reader.get_clips(frames):
            host.update(PyNvVideoCodecDecoder(output=cast(Any, output)).decode(clip))
        for index in frames:
            np.testing.assert_array_equal(_frame(device, index).cpu().numpy(), _frame(host, index), err_msg=str(index))

    def test_frame_decoder_over_the_reader(self) -> None:
        reader, reference = _write("hevc_open_gop", self._tmp.name)
        decoder = PyNvVideoCodecDecoder(output="nv12")
        frames = VideoFrameDecoder(reader).decode(list(range(reader.frames_count))[::-1], decoder)
        self.assertEqual([_md5(frames[i]) for i in range(reader.frames_count)], list(reference))

    def test_registered_as_builtin(self) -> None:
        self.assertIsInstance(decoders.create_video_decoder("pynvvideocodec"), PyNvVideoCodecDecoder)
        self.assertIsInstance(decoders._builtin_video_decoder(), PyNvVideoCodecDecoder)

    def test_forked_processes_fail_clearly(self) -> None:
        """CUDA can't be used in processes forked after it was initialized (e.g., data loader worker processes forked
        after decoding in the parent): decoding fails with an explanation instead of CUDA errors / crashes"""
        reader, _ = _write("h264_bframes", self._tmp.name)
        _FORKED_DECODER["decoder"] = decoder = PyNvVideoCodecDecoder(output="nv12")
        self.addCleanup(_FORKED_DECODER.clear)
        (clip,) = reader.get_clips([0])
        decoder.decode(clip)  # (creates a session in this process)

        context = multiprocessing.get_context("fork")
        with context.Pool(1) as pool:
            error = pool.apply_async(_decode_error, (clip,)).get(timeout=60)
        self.assertRegex(error, "^RuntimeError: .*fork.*spawn")

    def test_supports_respects_the_hardware_limits(self) -> None:
        """NVDEC decodes HEVC from 144x144 pixels only (H.264 from 48x16)"""
        encoding, _ = _load("hevc_open_gop")
        decoder = PyNvVideoCodecDecoder()
        self.assertTrue(decoder.supports(encoding))
        self.assertFalse(decoder.supports(dataclasses.replace(encoding, width=128, height=96)))
        self.assertTrue(decoder.supports(dataclasses.replace(encoding, codec=VideoCodec.H264, width=128, height=96)))
        self.assertFalse(decoder.supports(dataclasses.replace(encoding, bit_depth=10)))


if __name__ == "__main__":
    unittest.main()
