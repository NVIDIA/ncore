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

"""Camera labels stored as video (camera labels component version v2): round trips of labels encoded with PyAV's x265
(lossless and lossy), masks, meta-data, verification, digests, schema rules and readers of other versions"""

import asyncio
import dataclasses
import json
import logging
import tempfile

from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import pytest

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data import nodes
from ncore.impl.data.camera_codecs.decoders import CameraDecoders, DecoderSupport, ImageForm, UndecodableError
from ncore.impl.data.camera_codecs.label_video import LabelVideoEncoder
from ncore.impl.data.camera_codecs.label_video_mapping import CompressedMask, ValueMapping
from ncore.impl.data.camera_codecs.label_video_testing import x265_stream_encoder
from ncore.impl.data.camera_codecs.pyav import PyAVDecoder
from ncore.impl.data.camera_codecs.video import EncodedVideo, VideoEncoding
from ncore.impl.data.camera_codecs.video_frames import VideoFrameCache
from ncore.impl.data.types import (
    CameraLabelDescriptor,
    LabelEncoding,
    LabelSchema,
    LabelSchemaDict,
    LabelSource,
    LabelType,
    VideoLabelEncoding,
    VideoLabelValueMapping,
    VideoLabelValueMappingKind,
)
from ncore.impl.data.v4.compat import SequenceLoaderV4
from ncore.impl.data.v4.components import (
    CameraLabelsComponent,
    CameraSensorComponent,
    IntrinsicsComponent,
    PosesComponent,
    SequenceComponentGroupsReader,
    SequenceComponentGroupsWriter,
)


Kind = VideoLabelValueMappingKind
ChromaFormat = VideoEncoding.ChromaFormat
#: The CPU decoder of the tests (the built-in decoder needs a GPU)
DECODERS: CameraDecoders = {"video": PyAVDecoder()}
H, W = 48, 64
#: Label timestamps (not the frame rate of the video: labels are addressed by their timestamps)
TIMESTAMPS = [1_000 + 33_333 * index for index in range(8)]


def _schema(
    mapping: VideoLabelValueMapping,
    *,
    dtype: str = "float32",
    shape_suffix: Tuple[int, ...] = (),
    planes: ChromaFormat = ChromaFormat.YUV420,
    lossless: bool = False,
    has_mask: bool = False,
    fill_value: Optional[float] = None,
) -> LabelSchema:
    return LabelSchema(
        np.dtype(dtype),
        shape_suffix,
        LabelEncoding.VIDEO_ENCODED,
        video=VideoLabelEncoding(mapping, planes, lossless, has_mask, fill_value),
    )


def encode_labels(
    values: np.ndarray, schema: LabelSchema, *, valid: Optional[np.ndarray] = None, qp: Optional[int] = None
) -> EncodedVideo:
    """Labels [T, H, W(, C)] encoded with x265 by :class:`LabelVideoEncoder` at ``TIMESTAMPS``, unverified (lossless
    labels: losslessly, unless ``qp`` is given; lossy labels: QP 4 by default)"""
    masks = None if valid is None else list(valid)
    return LabelVideoEncoder(schema).encode(
        list(values), TIMESTAMPS[: len(values)], x265_stream_encoder(qp), valid_masks=masks, verify=False
    )


def store_packets(
    labels: CameraLabelsComponent.VideoWriter,
    encoded: EncodedVideo,
    timestamps_us: Sequence[int],
    valid: Optional[np.ndarray] = None,
    generic_meta_data: Optional[Sequence[Any]] = None,
) -> None:
    """Stores the packets of an encoded label video (``_store_packets``), label ``i`` (display order) at
    ``timestamps_us[i]`` with the given valid masks / meta-data"""
    frames = [
        CameraLabelsComponent.VideoWriter._Frame(
            packet,
            int(timestamps_us[label]),
            None if valid is None else CompressedMask.of(valid[label]),
            None if generic_meta_data is None else generic_meta_data[label],
        )
        for packet, label in encoded._frames(range(len(timestamps_us)))
    ]
    labels._store_packets(encoded.encoding, encoded.codec_config, frames, sorted(int(ts) for ts in timestamps_us))


def _video_of(schema: LabelSchema) -> VideoLabelEncoding:
    assert schema.video is not None
    return schema.video


def _arrays(labels: Sequence[Any]) -> np.ndarray:
    """The labels of reads (numpy arrays of the CPU decoder), stacked"""
    return np.stack([np.asarray(label) for label in labels])


def _descriptor(schema: LabelSchema, label_type: LabelType = LabelType.DEPTH_RAY_M) -> CameraLabelDescriptor:
    return CameraLabelDescriptor("front", label_type, schema, LabelSource.AUTOLABEL)


def _depth(frames: int = 8, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth depth 2 to 160 m with an invalid top band and speckles, and its valid pixels"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    depth = np.stack([5.0 + 150.0 * (1 - y / H) ** 3 + 3.0 * np.sin(x / 7 + t) for t in range(frames)])
    valid = np.ones(depth.shape, bool)
    valid[:, :8] = False
    valid &= rng.random(depth.shape) > 0.02
    valid[min(3, frames - 1)] = True  # a frame without invalid pixels
    return np.where(valid, depth, 0).astype(np.float32), valid


def _store(
    directory: str,
    descriptor: CameraLabelDescriptor,
    encoded: EncodedVideo,
    *,
    valid: Optional[np.ndarray] = None,
    generic_meta_data: Optional[List[Any]] = None,
    store_type: Literal["itar", "directory"] = "itar",
    zarr_format: nodes.ZarrFormat = 2,
    timestamps: List[int] = TIMESTAMPS,
) -> List[UPath]:
    """Stores the labels of an encoded video at ``timestamps`` with the valid masks ``valid`` (packet level: the
    writer's private path, to store other masks / timestamps than the video's)"""
    writer = SequenceComponentGroupsWriter(
        UPath(directory),
        "seq",
        "seq",
        HalfClosedInterval(0, 10**6),
        {},
        store_type=store_type,
        zarr_format=zarr_format,
    )
    labels = writer.register_component_writer(CameraLabelsComponent.VideoWriter, "labels", descriptor=descriptor)
    store_packets(labels, encoded, timestamps, valid, generic_meta_data)
    return writer.finalize()


def _reader(paths: List[UPath]) -> CameraLabelsComponent.Reader:
    return SequenceComponentGroupsReader(list(paths)).open_component_readers(CameraLabelsComponent.Reader)["labels"]


# ---------------------------------------------------------------------------------------------------- round trips


#: The stores of the round trips (zarr format v3 requires zarr-python 3)
_STORES = [
    pytest.param(
        store_type,
        zarr_format,
        marks=pytest.mark.skipif(
            zarr_format not in nodes.SUPPORTED_ZARR_FORMATS, reason="zarr format v3 requires zarr-python 3"
        ),
    )
    for store_type, zarr_format in (("itar", 2), ("directory", 2), ("itar", 3))
]


@pytest.mark.parametrize("store_type, zarr_format", _STORES)
def test_lossless_depth_round_trip(store_type: Literal["itar", "directory"], zarr_format: nodes.ZarrFormat) -> None:
    """Lossless 12-bit log depth: reads are the values of the stored codes exactly, invalid pixels the fill value"""
    depth, valid = _depth()
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), lossless=True, has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid)
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(
            _store(
                directory,
                _descriptor(schema),
                encoded,
                valid=valid,
                store_type=store_type,
                zarr_format=zarr_format,
            )
        )
        assert reader.component_version == "v2"
        assert reader.labels_count == len(TIMESTAMPS)
        np.testing.assert_array_equal(reader.timestamps_us, TIMESTAMPS)
        assert reader.label_descriptor.label_schema == schema
        mapping = ValueMapping.of(_video_of(schema).mapping)
        expected = np.where(valid, mapping.quantize(depth), np.nan).astype(np.float32)
        # batch reads (shuffled, repeated), single reads, async reads
        order = [5, 0, 7, 3, 3, 1]
        labels = reader.get_labels_data([TIMESTAMPS[i] for i in order], decoders=DECODERS)
        for index, label in zip(order, labels):
            assert isinstance(label, np.ndarray) and label.dtype == np.float32 and label.shape == (H, W)
            assert isinstance(label, np.ndarray)
            np.testing.assert_array_equal(label, expected[index])
        handle = reader.get_label(TIMESTAMPS[2])
        np.testing.assert_array_equal(np.asarray(handle.get_data(decoders=DECODERS)), expected[2])
        np.testing.assert_array_equal(handle.get_valid_mask(), valid[2])
        np.testing.assert_array_equal(np.asarray(asyncio.run(handle.get_data_async(decoders=DECODERS))), expected[2])
        async_labels = asyncio.run(reader.get_labels_data_async(TIMESTAMPS, decoders=DECODERS))
        np.testing.assert_array_equal(_arrays(async_labels), expected)
        masks = reader.get_valid_masks(TIMESTAMPS)
        np.testing.assert_array_equal(np.stack(masks), valid)
        np.testing.assert_array_equal(np.stack(asyncio.run(reader.get_valid_masks_async(TIMESTAMPS))), valid)
        # relative error: within half the quantization step (0.085 %)
        relative = np.abs(_arrays(labels)[valid[order]] - depth[order][valid[order]]) / depth[order][valid[order]]
        assert relative.max() < 0.00086


def test_fill_values() -> None:
    """Invalid pixels: fill= of the read, else the schema's fill_value, else NaN (float)"""
    depth, valid = _depth(4)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True, fill_value=0.0)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, _descriptor(schema), encoded, valid=valid, timestamps=TIMESTAMPS[:4]))
        label = _arrays(reader.get_labels_data([TIMESTAMPS[0]], decoders=DECODERS))[0]
        assert np.all(label[~valid[0]] == 0.0) and np.all(label[valid[0]] > 0)
        label = _arrays(reader.get_labels_data([TIMESTAMPS[0]], decoders=DECODERS, fill=-1.0))[0]
        assert np.all(label[~valid[0]] == -1.0)
        assert np.all(
            np.asarray(reader.get_label(TIMESTAMPS[0]).get_data(decoders=DECODERS, fill=7.0))[~valid[0]] == 7.0
        )
    schema = dataclasses.replace(schema, video=dataclasses.replace(_video_of(schema), fill_value=None))
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, _descriptor(schema), encoded, valid=valid, timestamps=TIMESTAMPS[:4]))
        label = _arrays(reader.get_labels_data([TIMESTAMPS[0]], decoders=DECODERS))[0]
        assert np.all(np.isnan(label[~valid[0]])) and not np.any(np.isnan(label[valid[0]]))


@pytest.mark.parametrize(
    "mapping, planes, channels, qp, bound",
    [
        # lossy depth: median relative error below 0.5 %, as the quality runs
        (VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), ChromaFormat.YUV420, 1, 4, 0.005),
        (VideoLabelValueMapping(Kind.LOG, 10, 0.25, 256.0), ChromaFormat.MONO, 1, 4, 0.006),
        # 2-channel flow (px), 3-channel normals: median absolute error
        (VideoLabelValueMapping(Kind.LINEAR, 12, -256.0, 256.0), ChromaFormat.YUV444, 2, 4, 0.25),
        (VideoLabelValueMapping(Kind.LINEAR, 12, -1.0, 1.0), ChromaFormat.YUV444, 3, 4, 0.002),
        # (inverse: a constant step of 1 / v, coarse far away: values of 2 to 100 m)
        (VideoLabelValueMapping(Kind.INVERSE, 12, 0.5, 1000.0), ChromaFormat.YUV420, 1, 4, 0.01),
    ],
)
def test_lossy_round_trips(
    mapping: VideoLabelValueMapping, planes: ChromaFormat, channels: int, qp: int, bound: float
) -> None:
    """Lossy labels of the mapping kinds and plane layouts read back within the error of their coding"""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:H, 0:W]
    if channels == 1:
        values = np.stack([4.0 + 100.0 * (y / H) ** 2 + 2.0 * np.sin(x / 9 + t) for t in range(6)]).astype(np.float32)
        shape_suffix: Tuple[int, ...] = ()
    elif channels == 2:
        values = np.stack([np.stack([40.0 * np.sin(x / 13 + t), -25.0 + 0.5 * y], -1) for t in range(6)]).astype(
            np.float32
        )
        shape_suffix = (2,)
    else:
        a, b = x / W - 0.5 + rng.normal(0, 0.001, x.shape), y / H - 0.5
        normal = np.stack([a, b, -np.ones_like(a)], -1)
        values = np.stack([normal / np.linalg.norm(normal, axis=-1, keepdims=True)] * 6).astype(np.float32)
        shape_suffix = (3,)
    schema = _schema(mapping, shape_suffix=shape_suffix, planes=planes)
    encoded = encode_labels(values, schema, qp=qp)
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, _descriptor(schema), encoded, timestamps=TIMESTAMPS[:6]))
        labels = _arrays(reader.get_labels_data(TIMESTAMPS[:6], decoders=DECODERS))
    assert labels.shape == values.shape and labels.dtype == np.float32
    error = np.abs(labels - values)
    if mapping.kind in (Kind.LOG, Kind.INVERSE):
        error = error / values
    assert np.median(error) < bound, np.median(error)
    assert np.isfinite(labels).all()


def test_class_ids_lossless_exact() -> None:
    """Class ids (IDENTITY, lossless) read back exactly, as integers; no mask: no fill"""
    rng = np.random.default_rng(2)
    ids = np.repeat(np.repeat(rng.integers(0, 20, (6, H // 8, W // 8)), 8, axis=1), 8, axis=2).astype(np.uint8)
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), dtype="uint8", lossless=True)
    descriptor = _descriptor(schema, LabelType.SEGMENTATION_SEMANTIC)
    encoded = encode_labels(ids, schema)
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, descriptor, encoded, timestamps=TIMESTAMPS[:6]))
        labels = reader.get_labels_data(TIMESTAMPS[:6], decoders=DECODERS)
        np.testing.assert_array_equal(_arrays(labels), ids)
        assert np.asarray(labels[0]).dtype == np.uint8
        np.testing.assert_array_equal(reader.get_label(TIMESTAMPS[0]).get_valid_mask(), np.ones((H, W), bool))


# ---------------------------------------------------------------------------------------------------- verification


def test_lossless_labels_are_verified_when_encoded() -> None:
    """verify=True (default) of lossless labels: encode decodes the encoder's video and compares it with the codes of its
    input; an encoder ignoring ``lossless`` raises, verify=False encodes without checking"""
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 4096, (6, H, W)).astype(np.uint16)
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 12, 0, 4095), dtype="uint16", lossless=True)
    labels = LabelVideoEncoder(schema)
    timestamps = TIMESTAMPS[:6]
    with pytest.raises(ValueError, match="doesn't decode to the labels' codes"):
        labels.encode(list(ids), timestamps, x265_stream_encoder(qp=8), decoders=DECODERS)
    lossy = labels.encode(list(ids), timestamps, x265_stream_encoder(qp=8), verify=False)
    with tempfile.TemporaryDirectory() as directory:
        reader = _store_video(_descriptor(schema, LabelType.SEGMENTATION_INSTANCE), lossy, directory)
        assert not np.array_equal(_arrays(reader.get_labels_data(timestamps, decoders=DECODERS)), ids)
    lossless = labels.encode(list(ids), timestamps, x265_stream_encoder(), decoders=DECODERS)
    with tempfile.TemporaryDirectory() as directory:
        reader = _store_video(_descriptor(schema, LabelType.SEGMENTATION_INSTANCE), lossless, directory)
        np.testing.assert_array_equal(_arrays(reader.get_labels_data(timestamps, decoders=DECODERS)), ids)


def _store_video(
    descriptor: CameraLabelDescriptor, video: EncodedVideo, directory: str, **kwargs: Any
) -> CameraLabelsComponent.Reader:
    """The labels of a label video stored with store_labels"""
    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    labels = writer.register_component_writer(CameraLabelsComponent.VideoWriter, "labels", descriptor=descriptor)
    labels.store_labels(video, **kwargs)
    return _reader(writer.finalize())


# ---------------------------------------------------------------------------------------------------- layout


def test_layout_and_meta_data() -> None:
    """Per-label columns (no per-label groups), masks of frames with invalid pixels only, per-label meta-data as one
    list (only if any label has some), the storage discriminator and the digest"""
    depth, valid = _depth()
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)
    meta: List[Any] = [{} for _ in TIMESTAMPS]
    meta[2] = {"source": "stereo", "score": 0.5}
    with tempfile.TemporaryDirectory() as directory:
        paths = _store(
            directory, _descriptor(schema), encoded, valid=valid, generic_meta_data=meta, store_type="directory"
        )
        reader = _reader(paths)
        attrs = reader._group.attrs
        assert attrs["component_version"] == "v2" and attrs["storage"] == "video"
        assert attrs["labels_generic_meta_data"] == meta
        assert reader.get_label(TIMESTAMPS[2]).generic_meta_data == meta[2]
        assert reader.get_label(TIMESTAMPS[1]).generic_meta_data == {}
        # the masks: one array [N, H, ceil(W / 8)] of the bits packed along W, a chunk per label (all-valid: 0xFF)
        masks = reader._group.array("masks")
        assert masks.shape == (len(TIMESTAMPS), H, (W + 7) // 8) and masks.chunks == (1, H, (W + 7) // 8)
        np.testing.assert_array_equal(masks.read(), np.packbits(valid, axis=-1))
        assert [name for name, _ in reader._group.groups()] == sorted(["labels", "video"])
        assert not list(reader._group.group("labels").groups())
        assert reader.label_data_digest == attrs["label_data_digest"] and len(str(reader.label_data_digest)) == 64
        assert reader.video_storage is not None
        assert reader.video_storage.encoding == encoded.encoding
        clips = reader.video_storage.get_encoded_video_clips([TIMESTAMPS[5]])
        assert clips and 5 in clips[0].wanted_frame_indices
    # no meta-data: no list
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, _descriptor(schema), encoded, valid=valid))
        assert "labels_generic_meta_data" not in reader._group.attrs
        assert reader.get_label(TIMESTAMPS[2]).generic_meta_data == {}


def test_label_data_digest() -> None:
    """The digest covers the video, the masks and the mapping: equal data, equal digests"""
    depth, valid = _depth(4)
    mapping = VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)
    schema = _schema(mapping, has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)

    def digest(schema: LabelSchema, valid: np.ndarray, encoded: EncodedVideo = encoded) -> str:
        with tempfile.TemporaryDirectory() as directory:
            reader = _reader(_store(directory, _descriptor(schema), encoded, valid=valid, timestamps=TIMESTAMPS[:4]))
            return str(reader.label_data_digest)

    reference = digest(schema, valid)
    assert digest(schema, valid) == reference
    other_valid = valid.copy()
    other_valid[1, 20, 20] = not other_valid[1, 20, 20]
    assert digest(schema, other_valid) != reference
    other_mapping = _schema(dataclasses.replace(mapping, hi=512.0), has_mask=True)
    assert digest(other_mapping, valid) != reference
    other_fill = _schema(mapping, has_mask=True, fill_value=0.0)
    assert digest(other_fill, valid) != reference
    other_video = encode_labels(depth, schema, valid=valid, qp=8)
    assert digest(schema, valid, other_video) != reference


def test_frame_cache() -> None:
    """Reads decode GOP-wise through the cache of decoded frames: cached frames aren't decoded again"""
    depth, valid = _depth()
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)

    class CountingDecoder(PyAVDecoder):
        def __init__(self) -> None:
            super().__init__()
            self.clips: List[Any] = []

        def decode_clip(self, clip: Any, *, form: ImageForm) -> Any:
            assert form is ImageForm.NATIVE
            self.clips.append(clip)
            return super().decode_clip(clip, form=form)

    decoder = CountingDecoder()
    with tempfile.TemporaryDirectory() as directory:
        reader = _reader(_store(directory, _descriptor(schema), encoded, valid=valid))
        reader._set_video_frame_cache_parameters(
            VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS)
        )
        first = reader.get_labels_data(TIMESTAMPS[:2], decoders={"video": decoder})
        assert len(decoder.clips) == 1
        again = reader.get_labels_data(TIMESTAMPS[:2], decoders={"video": decoder})
        assert len(decoder.clips) == 1  # (a frame of the GOP cached: no decode)
        np.testing.assert_array_equal(_arrays(first), _arrays(again))
        # caches are set per reader, e.g., without caching
        reader._set_video_frame_cache_parameters(VideoFrameCache.Parameters(gops=0))
        reader.get_labels_data(TIMESTAMPS[:1], decoders={"video": decoder})
        assert len(decoder.clips) == 2


def test_loader_labels_share_a_frame_cache() -> None:
    """The loader returns its own label type: labels stored as video expose their video storage (None for other
    labels), whose frame cache loaders opened anew for each read share (as for video cameras), and group_by_clip"""
    depth, valid = _depth(4)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)
    with tempfile.TemporaryDirectory() as directory:
        writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
        writer.register_component_writer(PosesComponent.Writer, "default").store_dynamic_pose(
            "rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64)
        )
        writer.register_component_writer(IntrinsicsComponent.Writer, "default")
        labels_writer = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "labels", descriptor=_descriptor(schema)
        )
        store_packets(labels_writer, encoded, TIMESTAMPS[:4], valid)
        raw = CameraLabelDescriptor(
            "front",
            LabelType.DEPTH_Z_M,
            LabelSchema(dtype=np.dtype("float32"), encoding=LabelEncoding.RAW),
            LabelSource.AUTOLABEL,
        )
        writer.register_component_writer(CameraLabelsComponent.Writer, "raw", descriptor=raw).store_label(
            np.zeros((2, 3), dtype=np.float32), 7
        )
        paths = writer.finalize()

        def open_labels(name: str) -> SequenceLoaderV4.CameraLabels:
            loader = SequenceLoaderV4(
                SequenceComponentGroupsReader(paths), masks_component_group_name=None, cuboids_component_group_name=None
            )
            return loader.get_camera_labels(name)

        assert open_labels("raw").video_storage is None
        assert len(str(open_labels("labels").label_data_digest)) == 64
        cache = VideoFrameCache(VideoFrameCache.Parameters(mode=VideoFrameCache.Parameters.Mode.ALWAYS))
        decoded: List[Any] = []

        class CountingDecoder(PyAVDecoder):
            def decode_clip(self, clip: Any, *, form: ImageForm) -> Any:
                decoded.append(clip)
                return super().decode_clip(clip, form=form)

        decoder = CountingDecoder()  # (caches hold the images of each decoder)
        values = []
        for _ in range(2):  # loaders opened anew, sharing the cache
            labels = open_labels("labels")
            assert (storage := labels.video_storage) is not None
            storage.set_video_frame_cache(cache)
            assert labels.labels_reader.video_storage is storage
            values.append(_arrays(labels.get_labels_data(TIMESTAMPS[:2], decoders={"video": decoder})))
            assert storage.group_by_clip([TIMESTAMPS[1], TIMESTAMPS[0]]) == [[0, 1]]
        assert len(decoded) == 1  # (the second loader's read from the shared cache)
        np.testing.assert_array_equal(values[0], values[1])


# ---------------------------------------------------------------------------------------------------- the writer's checks


def test_writer_checks() -> None:
    depth, valid = _depth(4)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)
    with tempfile.TemporaryDirectory() as directory:
        writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
        # VIDEO_ENCODED labels have their own writer (and v1 labels theirs)
        with pytest.raises(ValueError, match="VideoWriter"):
            writer.register_component_writer(CameraLabelsComponent.Writer, "a", descriptor=_descriptor(schema))
        raw = LabelSchema(np.dtype("float32"), (), LabelEncoding.RAW)
        with pytest.raises(ValueError, match="CameraLabelsComponent.Writer"):
            writer.register_component_writer(CameraLabelsComponent.VideoWriter, "b", descriptor=_descriptor(raw))
        # the video's format: the mapping's bit depth, the planes' chroma format
        other_bits = _schema(VideoLabelValueMapping(Kind.LOG, 10, 0.25, 256.0), has_mask=True)
        labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "c", descriptor=_descriptor(other_bits)
        )
        with pytest.raises(ValueError, match="10-bit video"):
            store_packets(labels, encoded, TIMESTAMPS[:4], valid)
        mono = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), planes=ChromaFormat.MONO, has_mask=True)
        labels = writer.register_component_writer(CameraLabelsComponent.VideoWriter, "d", descriptor=_descriptor(mono))
        with pytest.raises(ValueError, match="mono 12-bit video"):
            store_packets(labels, encoded, TIMESTAMPS[:4], valid)
        # invalid pixels need has_mask; masks of the video's size
        no_mask = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0))
        labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "e", descriptor=_descriptor(no_mask)
        )
        with pytest.raises(ValueError, match="has_mask=False"):
            store_packets(labels, encoded, TIMESTAMPS[:4], valid)
        labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "f", descriptor=_descriptor(schema)
        )
        with pytest.raises(ValueError, match="video's size"):
            store_packets(labels, encoded, TIMESTAMPS[:4], valid[:, 1:])
        # all-valid masks need no has_mask (nothing stored)
        labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "g", descriptor=_descriptor(no_mask)
        )
        store_packets(labels, encoded, TIMESTAMPS[:4], np.ones_like(valid))


# ---------------------------------------------------------------------------------------------------- schemas


def _video(mapping: VideoLabelValueMapping, planes: ChromaFormat = ChromaFormat.YUV420, lossless: bool = False) -> Any:
    return VideoLabelEncoding(mapping, planes, lossless)


@pytest.mark.parametrize(
    "dtype, shape_suffix, video, message",
    [
        # single channel: mono / yuv420, not yuv444; multi-channel: yuv444 only; at most 3 channels
        ("float32", (), _video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), ChromaFormat.YUV444), "not yuv444"),
        (
            "float32",
            (2,),
            _video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), ChromaFormat.YUV420),
            "planes of yuv444",
        ),
        (
            "float32",
            (3,),
            _video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), ChromaFormat.MONO),
            "planes of yuv444",
        ),
        (
            "float32",
            (4,),
            _video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), ChromaFormat.YUV444),
            "1 to 3 channels",
        ),
        (
            "float32",
            (2, 2),
            _video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), ChromaFormat.YUV444),
            "1 to 3 channels",
        ),
        # identity: integer labels, lossless; other mappings: float labels
        ("uint8", (), _video(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255)), "losslessly"),
        ("float32", (), _video(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), lossless=True), "integer labels"),
        ("uint8", (), _video(VideoLabelValueMapping(Kind.LINEAR, 8, 0.0, 1.0)), "float labels"),
    ],
)
def test_schema_rules(dtype: str, shape_suffix: Tuple[int, ...], video: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LabelSchema(np.dtype(dtype), shape_suffix, LabelEncoding.VIDEO_ENCODED, video=video)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(kind=Kind.LINEAR, bits=16), "8, 10 or 12 bits"),
        (dict(kind=Kind.LINEAR, bits=12, lo=1.0, hi=1.0), "lo < hi"),
        (dict(kind=Kind.LOG, bits=12, lo=0.0, hi=10.0), "positive range"),
        (dict(kind=Kind.INVERSE, bits=12, lo=-1.0, hi=10.0), "positive range"),
        (dict(kind=Kind.IDENTITY, bits=8, lo=0, hi=256), "IDENTITY"),
        (dict(kind=Kind.LINEAR, bits=12, lo=0.0, hi=float("inf")), "finite"),
        # the range is required (a default range would store, e.g., all depth as 1.0)
        (dict(kind=Kind.LINEAR, bits=12), "LINEAR mappings need the range of the values: lo and hi"),
        (dict(kind=Kind.LOG, bits=12, lo=0.25), "LOG mappings need the range"),
    ],
)
def test_mapping_rules(kwargs: Dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        VideoLabelValueMapping(**kwargs)


def test_identity_mappings_default_to_all_codes() -> None:
    assert VideoLabelValueMapping(Kind.IDENTITY, 10) == VideoLabelValueMapping(Kind.IDENTITY, 10, 0.0, 1023.0)
    assert VideoLabelValueMapping(Kind.IDENTITY, 8, hi=20).lo == 0.0
    assert VideoLabelValueMapping.from_dict(VideoLabelValueMapping(Kind.IDENTITY, 8).to_dict()).hi == 255.0


def test_schema_video_field() -> None:
    """video: VIDEO_ENCODED only, required there; serialized only if set (v1 schemas unchanged)"""
    with pytest.raises(ValueError, match="video .* must be provided"):
        LabelSchema(np.dtype("float32"), (), LabelEncoding.VIDEO_ENCODED)
    with pytest.raises(ValueError, match="only be provided when encoding is VIDEO_ENCODED"):
        LabelSchema(
            np.dtype("float32"), (), LabelEncoding.RAW, video=_video(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0))
        )
    raw = LabelSchema(np.dtype("float32"), (2,), LabelEncoding.RAW)
    assert "video" not in raw.to_dict()
    assert raw.to_dict() == {
        "dtype": "float32",
        "shape_suffix": [2],
        "encoding": "RAW",
        "encoded_format": None,
        "quantization": None,
    }
    video = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True, fill_value=0.0)
    assert video.to_dict()["video"] == {
        "mapping": {"kind": "LOG", "bits": 12, "lo": 0.25, "hi": 256.0},
        "chroma_format": "YUV420",
        "lossless": False,
        "has_mask": True,
        "fill_value": 0.0,
    }
    assert LabelSchema.from_dict(json.loads(json.dumps(video.to_dict()))) == video


def test_categorical_labels_are_lossless() -> None:
    """Segmentation / mask labels stored as video: lossless with the IDENTITY mapping"""
    lossy_ids = LabelSchema(
        np.dtype("float32"),
        (),
        LabelEncoding.VIDEO_ENCODED,
        video=_video(VideoLabelValueMapping(Kind.LINEAR, 8, 0, 255)),
    )
    for label_type in (LabelType.SEGMENTATION_SEMANTIC, LabelType.MASK_DYNAMIC):
        with pytest.raises(ValueError, match="Categorical labels"):
            _descriptor(lossy_ids, label_type)
    _descriptor(lossy_ids, LabelType.DEPTH_RAY_M)  # (other categories: any mapping)


def test_unknown_mappings_and_planes_of_newer_versions() -> None:
    """Mapping kinds / chroma formats of newer versions of NCore parse (UNKNOWN / None), reads raise naming why"""
    schema: Any = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)).to_dict()
    assert schema["video"]["chroma_format"] == "YUV420"  # (stored by name)
    schema["video"]["mapping"]["kind"] = "SPLINE"
    schema["video"]["chroma_format"] = "YUV411"
    parsed = LabelSchema.from_dict(schema)
    assert parsed.video is not None
    assert parsed.video.mapping.kind is Kind.UNKNOWN and parsed.video.chroma_format is None
    assert not parsed.video.is_known
    depth, valid = _depth(2)
    known = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, known, valid=valid, qp=4)
    with tempfile.TemporaryDirectory() as directory:
        paths = _store(
            directory, _descriptor(known), encoded, valid=valid, timestamps=TIMESTAMPS[:2], store_type="directory"
        )
        # (the stored descriptor as a newer NCore would write it)
        reader = _reader(paths)
        descriptor: Any = reader._group.group("labels").attr_dict("descriptor")
        descriptor["label_schema"]["video"]["mapping"]["kind"] = "SPLINE"
        reader._descriptor = CameraLabelDescriptor.from_dict(descriptor)  # type: ignore[misc]
        with pytest.raises(ValueError, match="unknown to this version of NCore"):
            reader.get_labels_data(TIMESTAMPS[:1], decoders=DECODERS)


# ---------------------------------------------------------------------------------------------------- other readers


def test_v1_only_readers_skip_v2_labels(caplog: pytest.LogCaptureFixture) -> None:
    """Readers of NCore versions without labels stored as video (v1 only) skip them, logging why; v1 labels are still
    written as v1"""
    depth, valid = _depth(2)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)

    class V1Reader(CameraLabelsComponent.Reader):
        @staticmethod
        def supports_component_version(version: str) -> bool:
            return version == "v1"

    with tempfile.TemporaryDirectory() as directory:
        writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
        video_labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "video_labels", descriptor=_descriptor(schema)
        )
        store_packets(video_labels, encoded, TIMESTAMPS[:2], valid)
        raw = _descriptor(LabelSchema(np.dtype("float32"), (), LabelEncoding.RAW))
        writer.register_component_writer(CameraLabelsComponent.Writer, "raw_labels", descriptor=raw).store_label(
            depth[0], TIMESTAMPS[0]
        )
        paths = writer.finalize()
        with caplog.at_level(logging.WARNING):
            readers = SequenceComponentGroupsReader(list(paths)).open_component_readers(V1Reader)
        assert list(readers) == ["raw_labels"]
        assert "'video_labels': version 'v2' is not supported" in caplog.text
        readers = SequenceComponentGroupsReader(list(paths)).open_component_readers(CameraLabelsComponent.Reader)
        assert readers["raw_labels"].component_version == "v1" and readers["video_labels"].component_version == "v2"
        assert readers["raw_labels"].video_storage is None and readers["raw_labels"].label_data_digest is None
        # (raw labels: all valid, batch reads)
        np.testing.assert_array_equal(readers["raw_labels"].get_valid_masks([TIMESTAMPS[0]])[0], np.ones((H, W), bool))
        np.testing.assert_array_equal(_arrays(readers["raw_labels"].get_labels_data([TIMESTAMPS[0]]))[0], depth[0])
        # v1 descriptors as NCore 20.1 wrote them: the schema without a "video" key (not null), as LabelSchemaDict
        # states it (NotRequired), also of image-encoded labels; v2 schemas with it
        raw_descriptor = readers["raw_labels"]._group.group("labels").attr_dict("descriptor")
        raw_stored = cast(LabelSchemaDict, raw_descriptor["label_schema"])
        assert "video" not in raw_stored and sorted(raw_stored) == sorted(
            ["dtype", "shape_suffix", "encoding", "encoded_format", "quantization"]
        )
        video_descriptor = readers["video_labels"]._group.group("labels").attr_dict("descriptor")
        video_stored = cast(LabelSchemaDict, video_descriptor["label_schema"])
        assert video_stored["video"]["mapping"]["kind"] == "LOG"
    image = LabelSchema(np.dtype("uint8"), (), LabelEncoding.IMAGE_ENCODED, encoded_format="png")
    image_descriptor = CameraLabelDescriptor("front", LabelType.MASK_DYNAMIC, image, LabelSource.AUTOLABEL).to_dict()
    assert "video" not in image.to_dict() and "video" not in cast(Dict[str, Any], image_descriptor["label_schema"])


def test_v2_labels_of_another_storage_raise() -> None:
    """v2 components of another storage layout (written by a newer NCore) raise naming it"""
    depth, valid = _depth(2)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    encoded = encode_labels(depth, schema, valid=valid, qp=4)
    with tempfile.TemporaryDirectory() as directory:
        writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
        labels = writer.register_component_writer(
            CameraLabelsComponent.VideoWriter, "labels", descriptor=_descriptor(schema)
        )
        store_packets(labels, encoded, TIMESTAMPS[:2], valid)
        finalize = labels.finalize

        def finalize_other_storage() -> None:
            finalize()
            labels._component_meta_data["storage"] = "tiles"

        labels.finalize = finalize_other_storage  # type: ignore[method-assign]
        paths = writer.finalize()
        with pytest.raises(ValueError, match="'tiles', not as 'video'"):
            SequenceComponentGroupsReader(list(paths)).open_component_readers(CameraLabelsComponent.Reader)


# ---------------------------------------------------------------------------------------------------- LabelVideoEncoder


def _ts(values: Sequence[Any]) -> List[int]:
    """The timestamps of labels: TIMESTAMPS (more labels: further ones)"""
    return [1_000 + 33_333 * index for index in range(len(values))]


def _stored_labels(
    schema: LabelSchema,
    video: EncodedVideo,
    label_type: LabelType = LabelType.DEPTH_RAY_M,
    generic_meta_data: Optional[List[Any]] = None,
    interval: HalfClosedInterval = HalfClosedInterval(0, 10**6),
) -> Tuple[CameraLabelsComponent.Reader, tempfile.TemporaryDirectory]:
    """The labels of a label video stored with store_labels, and the store's directory"""
    directory = tempfile.TemporaryDirectory()
    writer = SequenceComponentGroupsWriter(UPath(directory.name), "seq", "seq", interval, {})
    labels = writer.register_component_writer(
        CameraLabelsComponent.VideoWriter, "labels", descriptor=_descriptor(schema, label_type)
    )
    labels.store_labels(video, generic_meta_data=generic_meta_data)
    return _reader(writer.finalize()), directory


def test_label_video_encoder_lossy_depth() -> None:
    """LabelVideoEncoder of lossy depth (B-frames: decode order != display order; container files of encoders: see
    components_label_video_nvdec_test.py) stored with store_labels: labels read back at their timestamps, masks
    exact, meta-data at their labels"""
    depth, valid = _depth()
    # (each label distinct: a label read at another label's timestamp is detected)
    depth = np.where(valid, depth * (1 + 0.1 * np.arange(len(depth)))[:, None, None], 0).astype(np.float32)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    meta: List[Any] = [{"label": index} for index in range(len(depth))]
    video = LabelVideoEncoder(schema).encode(
        list(depth), _ts(list(depth)), x265_stream_encoder(4), valid_masks=list(valid)
    )
    assert video.encoding.chroma_format.value == "yuv420" and video.encoding.bit_depth == 12
    decode_order = [packet.display_rank for packet in video.packets()]
    assert decode_order != sorted(decode_order)  # (B-frames)
    assert video._valid_masks is not None
    for label, mask in enumerate(video._valid_masks):
        if valid[label].all():
            assert mask is None
        else:
            assert mask is not None
            np.testing.assert_array_equal(mask.unpacked(), valid[label])
    reader, directory = _stored_labels(schema, video, generic_meta_data=meta)
    with directory:
        labels = _arrays(reader.get_labels_data(TIMESTAMPS, decoders=DECODERS))
        np.testing.assert_array_equal(np.stack(reader.get_valid_masks(TIMESTAMPS)), valid)
        assert [reader.get_label(ts).generic_meta_data for ts in TIMESTAMPS] == meta
    relative = np.abs(labels[valid] - depth[valid]) / depth[valid]
    assert np.median(relative) < 0.005, np.median(relative)
    assert np.isnan(labels[~valid]).all()


def test_label_video_encoder_without_invalid_pixels() -> None:
    """Labels without invalid pixels (finite values, no masks given) carry no masks"""
    depth, _ = _depth(3)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0))
    video = LabelVideoEncoder(schema).encode(
        list(np.maximum(depth, 1.0)), _ts(list(np.maximum(depth, 1.0))), x265_stream_encoder(4)
    )
    assert video._valid_masks is None
    # non-finite values are invalid by default
    depth[1, 0, 0] = np.nan
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    video = LabelVideoEncoder(schema).encode(
        list(np.maximum(depth, 1.0)), _ts(list(np.maximum(depth, 1.0))), x265_stream_encoder(4)
    )
    assert video._valid_masks is not None and video._valid_masks[0] is None and video._valid_masks[2] is None
    mask = video._valid_masks[1]
    assert mask is not None and np.count_nonzero(~mask.unpacked()) == 1
    # labels of channels: pixels are invalid if any channel isn't finite
    flow = np.zeros((2, H, W, 2), np.float32)
    flow[0, 3, 4, 1] = np.nan
    flow_schema = _schema(
        VideoLabelValueMapping(Kind.LINEAR, 12, -1.0, 1.0), planes=ChromaFormat.YUV444, shape_suffix=(2,), has_mask=True
    )
    video = LabelVideoEncoder(flow_schema).encode(list(flow), _ts(list(flow)), x265_stream_encoder(4))
    assert video._valid_masks is not None and video._valid_masks[0] is not None and video._valid_masks[1] is None
    expected = np.ones((H, W), bool)
    expected[3, 4] = False
    np.testing.assert_array_equal(video._valid_masks[0].unpacked(), expected)


def test_label_video_encoder_lossless_ids_and_torch_inputs() -> None:
    """LabelVideoEncoder of lossless 12-bit instance ids from torch tensors: verified when encoded, read exactly"""
    import torch

    rng = np.random.default_rng(5)
    ids = np.repeat(np.repeat(rng.integers(0, 4096, (6, H // 4, W // 4)), 4, axis=1), 4, axis=2).astype(np.int32)
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 12, 0, 4095), dtype="int32", lossless=True)
    video = LabelVideoEncoder(schema).encode(
        [torch.from_numpy(label) for label in ids], TIMESTAMPS[:6], x265_stream_encoder(), decoders=DECODERS
    )
    assert video._valid_masks is None
    reader, directory = _stored_labels(schema, video, label_type=LabelType.SEGMENTATION_INSTANCE)
    with directory:
        np.testing.assert_array_equal(_arrays(reader.get_labels_data(TIMESTAMPS[:6], decoders=DECODERS)), ids)


@pytest.mark.parametrize("planes", [ChromaFormat.YUV420, ChromaFormat.YUV444])
def test_label_video_encoder_verifies_lossless_labels(planes: ChromaFormat) -> None:
    """Lossless labels encoded lossy raise when encoded (verify=True, the default); verify=False skips it; invalid
    pixels aren't compared; lossy schemas aren't verified"""
    rng = np.random.default_rng(6)
    shape_suffix = () if planes is ChromaFormat.YUV420 else (3,)
    ids = rng.integers(0, 256, (5, H, W, *shape_suffix)).astype(np.uint8)
    schema = _schema(
        VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255),
        dtype="uint8",
        lossless=True,
        planes=planes,
        shape_suffix=shape_suffix,
        has_mask=True,
    )
    labels = LabelVideoEncoder(schema)
    with pytest.raises(ValueError, match="doesn't decode to the labels' codes: label 0 differs"):
        labels.encode(list(ids), _ts(list(ids)), x265_stream_encoder(qp=20), decoders=DECODERS)
    labels.encode(list(ids), _ts(list(ids)), x265_stream_encoder(qp=20), verify=False)
    # A label differing at an invalid pixel only: verified (invalid pixels aren't compared)
    encoded = labels.encode(list(ids), _ts(list(ids)), x265_stream_encoder(), decoders=DECODERS)
    assert encoded._valid_masks is None
    valid = np.ones((5, H, W), bool)
    valid[2, 5, 5] = False
    labels.encode(list(ids), _ts(list(ids)), x265_stream_encoder(), valid_masks=list(valid), decoders=DECODERS)
    lossless = x265_stream_encoder()

    def changing_invalid_pixel(source: LabelVideoEncoder.EncoderInput) -> Any:
        """Lossless, but with another code at the invalid pixel (5, 5) of label 2 (8-bit samples: plane-major bytes)"""

        def frames() -> Iterator[bytes]:
            for index, raw in enumerate(source.frames):
                if index == 2:
                    changed = bytearray(raw)
                    changed[5 * W + 5] ^= 0xFF
                    raw = bytes(changed)
                yield raw

        return lossless(dataclasses.replace(source, frames=frames()))

    labels.encode(list(ids), _ts(list(ids)), changing_invalid_pixel, valid_masks=list(valid), decoders=DECODERS)
    with pytest.raises(ValueError, match="label 2 differs"):
        labels.encode(list(ids), _ts(list(ids)), changing_invalid_pixel, decoders=DECODERS)
    lossy = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)))
    depth, _ = _depth(2)
    no_decoder: Any = {"video": None}
    lossy.encode(
        list(np.maximum(depth, 1.0)), _ts(list(np.maximum(depth, 1.0))), x265_stream_encoder(30), decoders=no_decoder
    )


def test_label_video_encoder_fills_invalid_pixels() -> None:
    """The encoder gets the codes of invalid pixels filled from their valid neighbours (not code 0): smooth frames"""
    depth, valid = _depth(2)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    received: List[np.ndarray] = []

    def capture(source: LabelVideoEncoder.EncoderInput) -> Any:
        for raw in source.frames:
            received.append(
                np.frombuffer(raw, "<u2")[: source.width * source.height].reshape(source.height, source.width)
            )
        raise RuntimeError("captured")

    with pytest.raises(RuntimeError, match="captured"):
        LabelVideoEncoder(schema).encode(list(depth), _ts(list(depth)), capture, valid_masks=list(valid))
    mapping = ValueMapping.of(_video_of(schema).mapping)
    assert len(received) == 2 and not valid[0].all()
    for codes, label, label_valid in zip(received, depth, valid):
        np.testing.assert_array_equal(codes[label_valid], mapping.encode(label).codes[label_valid])
        if not label_valid.all():
            # the invalid top band takes the codes of the valid rows below it, not 0
            assert codes[~label_valid].min() > 0.5 * codes[label_valid].min()


def test_label_video_encoder_checks_values_before_encoding() -> None:
    """Values of the wrong channels / dtype / size raise before the encoder runs (first label) or as produced"""
    depth, _ = _depth(2)
    depth = np.maximum(depth, 1.0)  # (all valid, within the range)
    calls: List[int] = []

    def encoder(source: LabelVideoEncoder.EncoderInput) -> Any:
        calls.append(1)
        list(source.frames)
        raise AssertionError("not reached")

    scalar = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)))
    flow = LabelVideoEncoder(
        _schema(VideoLabelValueMapping(Kind.LINEAR, 12, -1.0, 1.0), shape_suffix=(2,), planes=ChromaFormat.YUV444)
    )
    ids = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), dtype="uint8", lossless=True))
    normals = LabelVideoEncoder(
        _schema(VideoLabelValueMapping(Kind.LINEAR, 12, -1.0, 1.0), shape_suffix=(3,), planes=ChromaFormat.YUV444)
    )
    for encoder_, values, message in [
        (scalar, [depth[0][..., None]], r"\[H, W\] arrays"),
        (flow, [depth[0]], r"\[H, W, 2\]"),
        (flow, [np.zeros((H, W, 4), np.float32)], r"\[H, W, 2\]"),
        # the schema's channels: 3 channels into a 2-channel schema (a channel dropped) and 2 into 3 (one made up)
        (
            flow,
            [np.zeros((H, W, 3), np.float32)],
            r"\[H, W, 2\] arrays \(shape_suffix \(2,\)\), got shape \(48, 64, 3\)",
        ),
        (normals, [np.zeros((H, W, 2), np.float32)], r"\[H, W, 3\] arrays"),
        (scalar, [depth[0].astype(np.int32)], "float arrays"),
        (ids, [depth[0]], "integer arrays"),
        (scalar, [depth[0][:, 1:]], "even size"),
        (scalar, [], "No labels"),
    ]:
        with pytest.raises(ValueError, match=message):
            encoder_.encode(values, _ts(values), encoder)
    assert not calls
    with pytest.raises(ValueError, match="same size"):
        scalar.encode([depth[0], depth[1][2:]], _ts([depth[0], depth[1][2:]]), encoder)
    with pytest.raises(ValueError, match="has_mask=False"):
        scalar.encode([depth[0]], _ts([depth[0]]), encoder, valid_masks=[depth[0] > 5.0])
    # the encoder takes the schema (VIDEO_ENCODED, of a known video)
    with pytest.raises(TypeError, match="takes the LabelSchema"):
        LabelVideoEncoder(VideoLabelEncoding(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="encodes labels of VIDEO_ENCODED schemas"):
        LabelVideoEncoder(LabelSchema(np.dtype("float32"), (), LabelEncoding.RAW))


class _NoDecoder:
    """A video decoder decoding nothing (as NVDEC of HEVC below 144x144)"""

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        return DecoderSupport.no("too small for this decoder")

    def decode_clip(self, clip: Any, *, form: ImageForm) -> Any:
        raise AssertionError("not reached")


def test_values_outside_of_the_range_raise_unless_clipped() -> None:
    """Valid values outside of the mapping's range raise naming the label and count (e.g., a range in another unit);
    clip=True stores them as the nearest end of the range; invalid values aren't counted"""
    depth, valid = _depth(3)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), lossless=True, has_mask=True)
    far = np.where(valid, depth, 0).astype(np.float32)
    far[1, -2:, -3:] = 300.0  # 6 valid values beyond hi (row -1 / -2 are valid but for speckles)
    far[1, -1, -1], valid[1, -1, -1] = 1000.0, False  # (invalid: not counted)
    expected = int(np.count_nonzero((far[1] > 256.0) & valid[1]))
    labels = LabelVideoEncoder(schema)
    with pytest.raises(
        ValueError, match=rf"Label 1: {expected} valid values outside of the mapping's range \[0.25, 256.0\]"
    ):
        labels.encode(list(far), _ts(list(far)), x265_stream_encoder(4), valid_masks=list(valid))
    video = labels.encode(
        list(far), _ts(list(far)), x265_stream_encoder(), valid_masks=list(valid), clip=True, decoders=DECODERS
    )
    reader, directory = _stored_labels(schema, video)
    with directory:
        stored = np.asarray(reader.get_labels_data([TIMESTAMPS[1]], decoders=DECODERS)[0])
    np.testing.assert_array_equal(stored[(far[1] > 256.0) & valid[1]], 256.0)
    # attach checks the values it verifies against as encode does
    with pytest.raises(ValueError, match=rf"Label 1: {expected} valid values outside"):
        labels.attach(video, valid_masks=list(valid), values=list(far), decoders=DECODERS)
    labels.attach(video, valid_masks=list(valid), values=list(far), clip=True, decoders=DECODERS)
    # verifying with a decoder not decoding the video (e.g., NVDEC of HEVC below 144x144) names decoders=
    with pytest.raises(UndecodableError, match=r"Verifying lossless labels decodes their video: .*decoders=\{'video'"):
        labels.attach(video, valid_masks=list(valid), values=list(far), clip=True, decoders={"video": _NoDecoder()})
    # the default range of earlier revisions (0 to 1): depth would read back as 1.0, now it raises
    unit = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.LINEAR, 12, 0.0, 1.0), has_mask=True))
    with pytest.raises(ValueError, match="Label 0: .* valid values outside of the mapping's range"):
        unit.encode(list(far), _ts(list(far)), x265_stream_encoder(4), valid_masks=list(valid))


def test_ids_outside_of_the_identity_range_raise_unless_clipped() -> None:
    """Identity mappings enforce their range [lo, hi] (not only the bit depth): ids above hi raise before encoding;
    clip=True stores them as hi"""
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 8, lo=0, hi=200), dtype="uint8", lossless=True)
    ids = np.full((2, H, W), 7, np.uint8)
    ids[1, :2, :3] = 220
    calls: List[int] = []

    def encoder(source: LabelVideoEncoder.EncoderInput) -> Any:
        calls.append(1)
        return x265_stream_encoder()(source)

    with pytest.raises(ValueError, match=r"Label 1: 6 valid values outside of the mapping's range \[0, 200\]"):
        LabelVideoEncoder(schema).encode(list(ids), _ts(list(ids)), encoder, decoders=DECODERS)
    video = LabelVideoEncoder(schema).encode(list(ids), _ts(list(ids)), encoder, clip=True, decoders=DECODERS)
    reader, directory = _stored_labels(schema, video, label_type=LabelType.SEGMENTATION_INSTANCE)
    with directory:
        stored = _arrays(reader.get_labels_data(_ts(list(ids)), decoders=DECODERS))
    np.testing.assert_array_equal(stored, np.minimum(ids, 200))


def test_label_video_encoder_checks_the_encoded_video() -> None:
    """Encoded videos of another bit depth / chroma format / size / number of packets than the labels raise"""
    depth, _ = _depth(4)
    depth = np.maximum(depth, 1.0)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0))
    labels = LabelVideoEncoder(schema)

    def reencoded(pixel_format: str, drop: int = 0) -> Any:
        stream_encoder = x265_stream_encoder(4)

        def encode(source: LabelVideoEncoder.EncoderInput) -> Any:
            frames = list(source.frames)
            samples = 1 if pixel_format.startswith("gray") else 1.5
            eight = pixel_format in ("gray", "yuv420p")
            frame_bytes = int(source.width * source.height * samples) * (1 if eight else 2)
            other = dataclasses.replace(
                source,
                frames=iter([bytes(frame_bytes) for _ in frames]),
                pixel_format=pixel_format,
                bit_depth=8 if eight else 10,
            )
            video = stream_encoder(other)
            assert isinstance(video, EncodedVideo)
            packets = list(video.packets())
            return EncodedVideo.of_packets(packets[: len(packets) - drop], codec_config=video.codec_config)

        return encode

    with pytest.raises(ValueError, match="12-bit video, the encoder returned hevc 64x48 yuv420 10-bit"):
        labels.encode(list(depth), _ts(list(depth)), reencoded("yuv420p10le"))
    with pytest.raises(ValueError, match="yuv420 12-bit video, the encoder returned hevc 64x48 mono 8-bit"):
        labels.encode(list(depth), _ts(list(depth)), reencoded("gray"))
    with pytest.raises(ValueError, match="are 64x48, the encoder returned"):
        stream_encoder = x265_stream_encoder(4)

        def other_size(source: LabelVideoEncoder.EncoderInput) -> Any:
            frames = [frame[: 32 * 48 * 2] + frame[64 * 48 * 2 : 64 * 48 * 2 + 16 * 24 * 4] for frame in source.frames]
            return stream_encoder(dataclasses.replace(source, frames=iter(frames), width=32))

        labels.encode(list(depth), _ts(list(depth)), other_size)
    with pytest.raises(
        ValueError, match="doesn't have one packet per label: The video has 3 frames, got the timestamps of 4"
    ):
        labels.encode(list(depth), _ts(list(depth)), reencoded("yuv420p12le", drop=1))
    with pytest.raises(TypeError, match="container file or an EncodedVideo"):
        not_an_output: Any = lambda source: (list(source.frames), 42)[1]  # noqa: E731
        labels.encode(list(depth), _ts(list(depth)), not_an_output)
    with pytest.raises(ValueError, match="consuming the frames of 1 labels, not all"):
        labels.encode(list(depth), _ts(list(depth)), lambda source: (next(source.frames), "unused.mkv")[1])


def test_label_video_encoder_checks_timestamps() -> None:
    depth, _ = _depth(2)
    labels = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)))
    with pytest.raises(ValueError, match="strictly ascending"):
        labels.encode(list(np.maximum(depth, 1.0)), [2, 1], x265_stream_encoder(4))
    with pytest.raises(ValueError, match="values of 2 labels, but 3 timestamps"):
        labels.encode(list(np.maximum(depth, 1.0)), TIMESTAMPS[:3], x265_stream_encoder(4))


def test_store_labels_checks_its_arguments() -> None:
    """store_labels raises for videos of other label encodings / without one / without label timestamps, kept labels
    outside of the sequence time range, and meta-data of another count; invalid pixels need has_mask"""
    depth, valid = _depth(4)
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    labels = LabelVideoEncoder(schema)
    video = labels.encode(list(depth), TIMESTAMPS[:4], x265_stream_encoder(4), valid_masks=list(valid))
    with pytest.raises(ValueError, match="generic_meta_data has 1 entries, but the video 4 frames"):
        _stored_labels(schema, video, generic_meta_data=[{}])
    explicit = video.with_label_timestamps(TIMESTAMPS[:4], keep=HalfClosedInterval(0, 10**6))
    with pytest.raises(ValueError, match=r"Label 3 \(display order\) at 100999 is kept but outside of the sequence"):
        _stored_labels(schema, explicit, interval=HalfClosedInterval(0, 100_000))
    # the writer's schema: another mapping range (values would read back wrong), another has_mask, other channels /
    # dtype of the same video
    other_range = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.5, 128.0), has_mask=True)
    with pytest.raises(ValueError, match="label schema .* isn't the writer's"):
        _stored_labels(other_range, video)
    with pytest.raises(ValueError, match="isn't the writer's"):
        _stored_labels(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)), video)
    with pytest.raises(ValueError, match="isn't the writer's"):
        _stored_labels(
            _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True, dtype="float16"), video
        )
    # videos of no LabelVideoEncoder, cameras' timestamps
    plain = EncodedVideo.of_packets(list(video.packets()), codec_config=video.codec_config)
    with pytest.raises(ValueError, match="isn't a label video"):
        _stored_labels(schema, plain.with_label_timestamps(TIMESTAMPS[:4]))
    with pytest.raises(ValueError, match="has frame timestamps, but label timestamps are stored"):
        _stored_labels(schema, video.with_frame_timestamps(np.stack([TIMESTAMPS[:4]] * 2, 1)))
    # cameras don't store label videos
    writer = SequenceComponentGroupsWriter(UPath(tempfile.mkdtemp()), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    camera = writer.register_component_writer(CameraSensorComponent.VideoWriter, "camera")
    with pytest.raises(ValueError, match="is a label video"):
        camera.store_video(video.with_frame_timestamps(np.stack([TIMESTAMPS[:4]] * 2, 1)))


def test_label_timestamps_keep() -> None:
    """with_label_timestamps: one timestamp per label; by default the labels of the writer's sequence time range are
    kept (others decode-only, also negative ones), keep cuts further; a store keeping no label raises"""
    depth, valid = _depth()
    schema = _schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0), has_mask=True)
    video = LabelVideoEncoder(schema).encode(list(depth), TIMESTAMPS, x265_stream_encoder(4), valid_masks=list(valid))
    shifted = np.array(TIMESTAMPS, dtype=np.int64) - 100_000  # labels 0 to 2 before 0
    keep = HalfClosedInterval(0, int(shifted[6]))
    reader, directory = _stored_labels(schema, video.with_label_timestamps(shifted, keep=keep))
    with directory:
        np.testing.assert_array_equal(reader.timestamps_us, shifted[3:6].astype(np.uint64))
        np.testing.assert_array_equal(np.stack(reader.get_valid_masks(reader.timestamps_us.tolist())), valid[3:6])
    # keep=None: the sequence time range (labels before 0 and after the end decode-only)
    reader, directory = _stored_labels(
        schema, video.with_label_timestamps(shifted), interval=HalfClosedInterval(0, int(shifted[6]))
    )
    with directory:
        np.testing.assert_array_equal(reader.timestamps_us, shifted[3:6].astype(np.uint64))
    with pytest.raises(ValueError, match=r"must have shape \(N,\)"):
        video.with_label_timestamps(np.stack([TIMESTAMPS] * 2, 1))
    with pytest.raises(TypeError, match="keep must be a HalfClosedInterval"):
        video.with_label_timestamps(shifted, keep=(0, 10**6))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Label 0 \\(display order\\) has a negative timestamp -99000"):
        _stored_labels(schema, video.with_label_timestamps(shifted, keep=HalfClosedInterval(-(10**6), 10**6)))
    # A store keeping no label stores empty labels (with a warning naming the ranges)
    reader, directory = _stored_labels(schema, video.with_label_timestamps(np.array(TIMESTAMPS) * 1000))
    with directory:
        assert len(reader.timestamps_us) == 0 and reader.get_labels_data([]) == []


def test_attach() -> None:
    """attach: label videos of other pipelines (e.g., cut to a sequence) with the label encoding and masks; lossless
    ones verified against their values (required with verify=True)"""
    rng = np.random.default_rng(7)
    ids = np.repeat(np.repeat(rng.integers(0, 255, (6, H // 4, W // 4)), 4, axis=1), 4, axis=2).astype(np.uint8)
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), dtype="uint8", lossless=True, has_mask=True)
    labels = LabelVideoEncoder(schema)
    encoded = labels.encode(list(ids), TIMESTAMPS[:6], x265_stream_encoder(), decoders=DECODERS)
    packets = list(encoded.packets())
    cut = EncodedVideo.of_packets(packets, codec_config=encoded.codec_config).with_label_timestamps(
        TIMESTAMPS[:6], keep=HalfClosedInterval(TIMESTAMPS[1], TIMESTAMPS[5])
    )
    valid = np.ones((6, H, W), bool)
    valid[2, :4] = False
    video = labels.attach(cut, valid_masks=list(valid), values=list(ids), decoders=DECODERS)
    reader, directory = _stored_labels(schema, video, label_type=LabelType.SEGMENTATION_SEMANTIC)
    with directory:
        np.testing.assert_array_equal(reader.timestamps_us, TIMESTAMPS[1:5])
        read = _arrays(reader.get_labels_data(TIMESTAMPS[1:5], decoders=DECODERS))
        np.testing.assert_array_equal(read[valid[1:5]], ids[1:5][valid[1:5]])
        np.testing.assert_array_equal(np.stack(reader.get_valid_masks(TIMESTAMPS[1:5])), valid[1:5])
    with pytest.raises(ValueError, match="pass their values"):
        labels.attach(cut)
    other = ids.copy()
    other[4, 10, 20] ^= 1
    with pytest.raises(ValueError, match="label 4 differs"):
        labels.attach(cut, values=list(other), decoders=DECODERS)
    labels.attach(cut, values=list(other), verify=False)
    with pytest.raises(ValueError, match=r"no label timestamps: .*EncodedVideo.with_label_timestamps\(timestamps_us\)"):
        labels.attach(EncodedVideo.of_packets(packets, codec_config=encoded.codec_config), values=list(ids))
    with pytest.raises(ValueError, match="masks of all 6 frames of the video, got 5"):
        labels.attach(cut, valid_masks=list(valid[1:]), values=list(ids))
    no_mask = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), dtype="uint8", lossless=True))
    with pytest.raises(ValueError, match="has_mask=False"):
        no_mask.attach(cut, valid_masks=list(valid), values=list(ids))
    # one-shot packet iterators: no verification (it would read the packets twice), nothing buffered
    one_shot = EncodedVideo.of_packets(iter(packets), codec_config=encoded.codec_config).with_label_timestamps(
        TIMESTAMPS[:6]
    )
    with pytest.raises(ValueError, match="one-shot iterator.*verify=False"):
        labels.attach(one_shot, values=list(ids), decoders=DECODERS)
    unverified = labels.attach(
        EncodedVideo.of_packets(iter(packets), codec_config=encoded.codec_config).with_label_timestamps(TIMESTAMPS[:6]),
        verify=False,
    )
    reader, directory = _stored_labels(schema, unverified, label_type=LabelType.SEGMENTATION_SEMANTIC)
    with directory:
        np.testing.assert_array_equal(_arrays(reader.get_labels_data(TIMESTAMPS[:6], decoders=DECODERS)), ids)
    # (re-iterable: callables returning the packets)
    callable_video = EncodedVideo.of_packets(lambda: iter(packets), codec_config=encoded.codec_config)
    labels.attach(callable_video.with_label_timestamps(TIMESTAMPS[:6]), values=list(ids), decoders=DECODERS)


def test_encode_of_one_shot_encoder_outputs() -> None:
    """Encoders returning videos of one-shot packet iterators: lossless labels to verify raise (verification and
    storing read the packets twice); lossy labels and verify=False are fine (nothing read before storing)"""
    stream_encoder = x265_stream_encoder()

    def one_shot(source: LabelVideoEncoder.EncoderInput) -> Any:
        video = stream_encoder(source)
        assert isinstance(video, EncodedVideo)
        return EncodedVideo.of_packets(iter(list(video.packets())), codec_config=video.codec_config)

    rng = np.random.default_rng(8)
    ids = rng.integers(0, 255, (4, H, W)).astype(np.uint8)
    schema = _schema(VideoLabelValueMapping(Kind.IDENTITY, 8, 0, 255), dtype="uint8", lossless=True)
    labels = LabelVideoEncoder(schema)
    with pytest.raises(ValueError, match="one-shot iterator"):
        labels.encode(list(ids), TIMESTAMPS[:4], one_shot, decoders=DECODERS)
    video = labels.encode(list(ids), TIMESTAMPS[:4], one_shot, verify=False)
    reader, directory = _stored_labels(schema, video, label_type=LabelType.SEGMENTATION_SEMANTIC)
    with directory:
        np.testing.assert_array_equal(_arrays(reader.get_labels_data(TIMESTAMPS[:4], decoders=DECODERS)), ids)
    depth, _ = _depth(4)
    lossy = LabelVideoEncoder(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)))
    video = lossy.encode(list(np.maximum(depth, 1.0)), TIMESTAMPS[:4], one_shot)
    reader, directory = _stored_labels(_schema(VideoLabelValueMapping(Kind.LOG, 12, 0.25, 256.0)), video)
    with directory:
        assert reader.labels_count == 4
