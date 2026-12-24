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

"""Camera labels stored as video, read with NVDEC to GPU tensors: identical to reads with the CPU decoder"""

import os
import tempfile

from typing import List, Tuple

import numpy as np
import pytest
import torch

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs.decoders import CameraDecoders
from ncore.impl.data.camera_codecs.label_video import LabelVideoEncoder
from ncore.impl.data.camera_codecs.label_video_testing import x265_file_encoder, x265_stream_encoder
from ncore.impl.data.camera_codecs.nvdec import PyNvVideoCodecDecoder
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.testing import gpu_tests_enabled
from ncore.impl.data.camera_codecs.video import EncodedVideo, VideoEncoding
from ncore.impl.data.types import (
    CameraLabelDescriptor,
    LabelEncoding,
    LabelSchema,
    LabelSource,
    LabelType,
    VideoLabelEncoding,
    VideoLabelValueMapping,
    VideoLabelValueMappingKind,
)
from ncore.impl.data.v4.components import (
    CameraLabelsComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


Kind = VideoLabelValueMappingKind
# (NVDEC decodes frames of 144x144 and larger)
H, W = 160, 192
TIMESTAMPS = [1_000 + 33_333 * index for index in range(6)]


def _depth(frames: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:H, 0:W]
    depth = np.stack([5.0 + 150.0 * (1 - y / H) ** 3 + 3.0 * np.sin(x / 7 + t) for t in range(frames)])
    valid = np.ones(depth.shape, bool)
    valid[:, :24] = False
    valid &= rng.random(depth.shape) > 0.02
    return np.where(valid, depth, 0).astype(np.float32), valid


def _store(directory: str, descriptor: CameraLabelDescriptor, video: EncodedVideo) -> CameraLabelsComponent.Reader:
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    labels = writer.register_component_writer(CameraLabelsComponent.VideoWriter, "labels", descriptor=descriptor)
    labels.store_labels(video)
    paths: List[UPath] = writer.finalize()
    return SequenceComponentGroupsReader(paths).open_component_readers(CameraLabelsComponent.Reader)["labels"]


@pytest.mark.skipif(not gpu_tests_enabled(), reason="requires a GPU")
@pytest.mark.parametrize(
    "mapping, planes, shape_suffix, lossless",
    [
        (VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), VideoEncoding.ChromaFormat.YUV420, (), False),
        (VideoLabelValueMapping(Kind.LINEAR, 12, -1.0, 1.0), VideoEncoding.ChromaFormat.YUV444, (3,), False),
        (VideoLabelValueMapping(Kind.IDENTITY, 12, 0, 4095), VideoEncoding.ChromaFormat.YUV420, (), True),
    ],
)
def test_nvdec_device_reads_match_cpu_reads(
    mapping: VideoLabelValueMapping, planes: VideoEncoding.ChromaFormat, shape_suffix: Tuple[int, ...], lossless: bool
) -> None:
    """NVDEC reads to GPU tensors: label values (torch, on the GPU) identical to the CPU decoder's (numpy)"""
    rng = np.random.default_rng(4)
    if mapping.kind is Kind.IDENTITY:
        values: np.ndarray = rng.integers(0, 4096, (6, H, W)).astype(np.uint16)
        dtype, valid = "uint16", None
    elif shape_suffix:
        normal = rng.normal(size=(6, H, W, 3))
        values = (normal / np.linalg.norm(normal, axis=-1, keepdims=True)).astype(np.float32)
        dtype, valid = "float32", None
    else:
        values, valid = _depth(6)
        dtype = "float32"
    video = VideoLabelEncoding(mapping, planes, lossless, valid is not None)
    schema = LabelSchema(np.dtype(dtype), shape_suffix, LabelEncoding.VIDEO_ENCODED, video=video)
    label_type = LabelType.SEGMENTATION_INSTANCE if lossless else LabelType.DEPTH_RAY_M
    gpu: CameraDecoders = {"video": PyNvVideoCodecDecoder(device_output=True)}
    cpu: CameraDecoders = {"video": PyAVDecoder()}
    descriptor = CameraLabelDescriptor("front", label_type, schema, LabelSource.AUTOLABEL)
    with tempfile.TemporaryDirectory() as directory:
        # (lossy labels: encoded to a container file, demuxed with PyNvVideoCodec; lossless ones as a stream)
        encoder = x265_stream_encoder() if lossless else x265_file_encoder(os.path.join(directory, "labels.mkv"))
        masks = None if valid is None else list(valid)
        encoded = LabelVideoEncoder(schema).encode(list(values), TIMESTAMPS, encoder, valid_masks=masks, decoders=cpu)
        reader = _store(directory, descriptor, encoded)
        cpu_labels = np.stack([np.asarray(label) for label in reader.get_labels_data(TIMESTAMPS, decoders=cpu)])
        gpu_labels = reader.get_labels_data(TIMESTAMPS, decoders=gpu)
    assert all(isinstance(label, torch.Tensor) and label.is_cuda for label in gpu_labels)
    gpu_numpy = np.stack([torch.as_tensor(label).cpu().numpy() for label in gpu_labels])
    if lossless:
        # (uint16 labels: int32 tensors of the same values)
        assert torch.as_tensor(gpu_labels[0]).dtype == torch.int32
        np.testing.assert_array_equal(gpu_numpy, values)
    np.testing.assert_array_equal(gpu_numpy.astype(cpu_labels.dtype), cpu_labels)


def test_encoder_returning_a_container_file() -> None:
    """Encoders returning the path of a container file: demuxed with PyNvVideoCodec's demuxer (no GPU), the packets
    mapped to the labels by display order (B-frames), masks exact"""
    depth, valid = _depth(6)
    depth = np.where(valid, depth * (1 + 0.1 * np.arange(6))[:, None, None], 0).astype(np.float32)
    video = VideoLabelEncoding(
        VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), VideoEncoding.ChromaFormat.YUV420, False, True
    )
    schema = LabelSchema(np.dtype("float32"), (), LabelEncoding.VIDEO_ENCODED, video=video)
    descriptor = CameraLabelDescriptor("front", LabelType.DEPTH_RAY_M, schema, LabelSource.AUTOLABEL)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "labels.mkv")
        encoded = LabelVideoEncoder(schema).encode(
            list(depth), TIMESTAMPS, x265_file_encoder(path), valid_masks=list(valid)
        )
        ranks = [packet.display_rank for packet in encoded.packets()]
        assert ranks != sorted(ranks)
        reader = _store(directory, descriptor, encoded)
        labels = np.stack(
            [np.asarray(label) for label in reader.get_labels_data(TIMESTAMPS, decoders={"video": PyAVDecoder()})]
        )
        np.testing.assert_array_equal(np.stack(reader.get_valid_masks(TIMESTAMPS)), valid)
    relative = np.abs(labels[valid] - depth[valid]) / depth[valid]
    assert np.median(relative) < 0.005, np.median(relative)
