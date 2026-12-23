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

"""Test helpers of camera codecs (test-only): a fake video decoder, a small H.264 stream's parameters, and a sequence
of an image camera and a video camera"""

from __future__ import annotations

import os

from typing import List, Optional, Sequence, Tuple

import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageDecoder, ImageEncoding
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder, VideoEncoding, VideoPacket
from ncore.impl.data.types import DLPackArray, IdealPinholeCameraModelParameters, ShutterType


#: The encoding of the 8x4 H.264 stream of :data:`H264_8X4_CONFIG`
H264_8X4_ENCODING = VideoEncoding(VideoEncoding.Codec.H264, 8, 4)
#: The parameter sets (SPS, PPS) of an 8x4 8-bit 4:2:0 H.264 stream (x264)
H264_8X4_CONFIG = bytes.fromhex("000000016764000aacd95f967c0440000003004000000f03c48965800000000168ebe3cb22c0")


def gpu_tests_enabled() -> bool:
    """Returns false if GPU tests are disabled (NCORE_NO_GPU_TESTS, as the repository's tests accept it) or without a
    CUDA device"""
    import torch

    return os.environ.get("NCORE_NO_GPU_TESTS", "0") not in ("1", "true", "True", "TRUE") and torch.cuda.is_available()


class FakeImageDecoder(ImageDecoder):
    """Decodes images of one codec to arrays filled with ``value``: RGB8 as [2, 3, 3] uint8, NATIVE as [2, 3, 1] uint16
    of ``value`` + :attr:`NATIVE_OFFSET` (distinct per form), recording the forms requested (``forms``: also of
    ``supports``)"""

    #: The offset of the values of NATIVE images (telling them apart from RGB8 images)
    NATIVE_OFFSET = 1000

    def __init__(
        self,
        codec: ImageEncoding.Codec,
        value: int,
        forms: Sequence[ImageForm] = (ImageForm.RGB8, ImageForm.NATIVE),
    ) -> None:
        self.codec, self.value = codec, value
        self.forms: List[ImageForm] = []
        self._supported_forms = tuple(forms)

    def supports(self, encoding: ImageEncoding, *, form: ImageForm) -> DecoderSupport:
        self.forms.append(form)
        if form not in self._supported_forms:
            return DecoderSupport.no(f"no {form.value} form")
        if encoding.codec == self.codec:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"only {self.codec.value}")

    def decode_images(self, images: Sequence[EncodedImage], *, form: ImageForm) -> List[DLPackArray]:
        if form not in self._supported_forms:
            raise ValueError(f"no {form.value} form")
        self.forms.append(form)
        if form is ImageForm.NATIVE:
            return [np.full((2, 3, 1), self.value + FakeImageDecoder.NATIVE_OFFSET, dtype=np.uint16) for _ in images]
        return [np.full((2, 3, 3), self.value, dtype=np.uint8) for _ in images]


class FakeVideoDecoder(VideoDecoder):
    """Decodes each wanted frame to an image filled with ``scale`` * its frame index + ``offset``: RGB8 as [height,
    width, 3] uint8, NATIVE as [height, width, 1] uint16 of the value + :attr:`NATIVE_OFFSET` (distinct per form),
    recording the clips it decodes and the forms requested (``forms``: also of ``supports``)"""

    #: The offset of the values of NATIVE images (telling them apart from RGB8 images)
    NATIVE_OFFSET = 1000

    def __init__(
        self,
        offset: int = 0,
        scale: int = 10,
        shape: Sequence[int] = (4, 8),
        codecs: Optional[Sequence[VideoEncoding.Codec]] = None,
        forms: Sequence[ImageForm] = (ImageForm.RGB8, ImageForm.NATIVE),
    ) -> None:
        self.clips: List[EncodedVideoClip] = []
        self.forms: List[ImageForm] = []
        self._offset, self._scale, self._shape, self._codecs = offset, scale, tuple(shape), codecs
        self._supported_forms = tuple(forms)

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        self.forms.append(form)
        if form not in self._supported_forms:
            return DecoderSupport.no(f"no {form.value} form")
        if self._codecs is None or encoding.codec in self._codecs:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"only {', '.join(codec.value for codec in self._codecs)} video")

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        if form not in self._supported_forms:
            raise ValueError(f"no {form.value} form")
        self.forms.append(form)
        self.clips.append(clip)
        value = self._scale * np.array(clip.wanted_frame_indices) + self._offset
        if form is ImageForm.NATIVE:
            native = value + FakeVideoDecoder.NATIVE_OFFSET
            return [np.full((*self._shape, 1), frame_value, dtype=np.uint16) for frame_value in native]
        return [np.full((*self._shape, 3), frame_value, dtype=np.uint8) for frame_value in value]

    def wanted(self) -> List[List[int]]:
        """Returns the wanted frames of the clips decoded so far"""
        return [list(clip.wanted_frame_indices) for clip in self.clips]


def write_image_and_video_camera_sequence(
    directory: str,
    image_frames: Sequence[np.ndarray] = (np.full((4, 8, 3), 77, dtype=np.uint8),),
    video_display_ranks: Sequence[int] = (0, 1, 2),
    keyframe_ranks: Sequence[int] = (0,),
) -> List[UPath]:
    """Writes a sequence of an 8x4 image camera "image_camera" (PNG images of the given RGB frames) and an 8x4 H.264
    video camera "video_camera" (fake packets of the given display ranks in decode order, keyframes at the given ranks),
    frame i at timestamps [i * 1000, i * 1000 + 1], returning the component groups.

    The video's packets decode only with fake decoders (e.g., :class:`FakeVideoDecoder`).
    """
    import io

    import PIL.Image as PILImage

    from ncore.impl.data.v4.components import (
        CameraSensorComponent,
        IntrinsicsComponent,
        PosesComponent,
        SequenceComponentGroupsWriter,
    )

    writer = SequenceComponentGroupsWriter(UPath(directory), "seq", "seq", HalfClosedInterval(0, 10**6), {})
    poses = writer.register_component_writer(PosesComponent.Writer, "default")
    poses.store_dynamic_pose("rig", "world", np.stack([np.eye(4)] * 2), np.array([0, 999_999], dtype=np.uint64))
    intrinsics = writer.register_component_writer(IntrinsicsComponent.Writer, "default")
    for camera_id in ("image_camera", "video_camera"):
        poses.store_static_pose(camera_id, "rig", np.eye(4, dtype=np.float32))
        intrinsics.store_camera_intrinsics(
            camera_id,
            IdealPinholeCameraModelParameters(
                resolution=np.array([8, 4], dtype=np.uint64),
                shutter_type=ShutterType.GLOBAL,
                principal_point=np.array([4.0, 2.0], dtype=np.float32),
                focal_length=np.array([4.0, 4.0], dtype=np.float32),
            ),
        )
    image_camera = writer.register_component_writer(CameraSensorComponent.ImageWriter, "image_camera")
    for frame, rgb in enumerate(image_frames):
        png = io.BytesIO()
        PILImage.fromarray(rgb).save(png, format="png")
        image_camera.store_image(
            image=EncodedImage(png.getvalue(), ImageEncoding(ImageEncoding.Codec.PNG)),
            frame_timestamps_us=np.array([frame * 1_000, frame * 1_000 + 1], dtype=np.uint64),
            generic_data={},
            generic_meta_data={},
        )
    frames = [
        CameraSensorComponent.VideoWriter._Frame(
            VideoPacket(b"p%d" % rank, rank in keyframe_ranks, rank),
            np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        for rank in video_display_ranks
    ]
    writer.register_component_writer(CameraSensorComponent.VideoWriter, "video_camera")._store_packets(
        H264_8X4_ENCODING, H264_8X4_CONFIG, frames
    )
    return writer.finalize()


def lossless_hevc_clip(
    chroma_format: VideoEncoding.ChromaFormat,
    bit_depth: int,
    width: int = 160,
    height: int = 144,
    frames: int = 6,
    identity_matrix: bool = False,
    full_range: bool = False,
    codec: VideoEncoding.Codec = VideoEncoding.Codec.HEVC,
) -> Tuple[EncodedVideoClip, List[List[np.ndarray]]]:
    """Encodes random samples of the format losslessly with x265 (``codec`` H264: x264; PyAV's FFmpeg, B-frames and two
    GOPs), returning the clip of all frames (all wanted) and the encoded sample planes of each frame by frame index
    (uint8 / uint16 of the bit depth, as stored). The NATIVE form of decoders is the decoded samples: lossless video
    decodes to them.

    ``identity_matrix``: 4:4:4 video stating the identity matrix (RGB coded as YUV, full range; its planes as coded).
    ``full_range``: video stating full range (BT.709)."""
    import fractions

    import av
    import av.video.codeccontext

    names = {
        VideoEncoding.ChromaFormat.MONO: "gray",
        VideoEncoding.ChromaFormat.YUV420: "yuv420p",
        VideoEncoding.ChromaFormat.YUV444: "yuv444p",
    }
    pixel_format = names[chroma_format] + ("" if bit_depth == 8 else f"{bit_depth}le")
    if identity_matrix:
        assert chroma_format is VideoEncoding.ChromaFormat.YUV444
        pixel_format = pixel_format.replace("yuv444p", "gbrp")
    h264 = codec is VideoEncoding.Codec.H264
    context = av.CodecContext.create("libx264" if h264 else "libx265", "w")
    assert isinstance(context, av.video.codeccontext.VideoCodecContext)
    context.width, context.height, context.pix_fmt = width, height, pixel_format
    context.time_base = fractions.Fraction(1, 30)
    if h264:
        parameters = "log-level=error:keyint=3:min-keyint=3:bframes=2:open-gop=0:scenecut=0"
        if full_range:
            parameters += ":fullrange=on:colormatrix=bt709"
        context.options = {"qp": "0", "x264-params": parameters}
    else:
        parameters = "lossless=1:log-level=error:keyint=3:min-keyint=3:bframes=2:open-gop=0"
        if identity_matrix:
            parameters += ":colormatrix=gbr:range=full"
        elif full_range:
            parameters += ":colormatrix=bt709:range=full"
        context.options = {"x265-params": parameters}
    rng = np.random.default_rng(bit_depth * 10 + len(pixel_format))
    sample_type = np.uint8 if bit_depth == 8 else np.uint16
    stored, packets = [], []
    for index in range(frames):
        frame = av.VideoFrame(width, height, pixel_format)
        planes = []
        for plane in frame.planes:
            samples = rng.integers(0, 1 << bit_depth, (plane.height, plane.width)).astype(sample_type)
            buffer = np.zeros((plane.height, plane.line_size // samples.itemsize), sample_type)
            buffer[:, : plane.width] = samples
            plane.update(buffer.tobytes())
            planes.append(samples)
        frame.pts = index
        stored.append(planes)
        packets += context.encode(frame)
    packets += context.encode(None)
    first = bytes(packets[0])
    codec_config, first = VideoEncoding._split_codec_config(codec, first)
    encoding = VideoEncoding.parse(codec, codec_config)
    assert (encoding.chroma_format, encoding.bit_depth) == (chroma_format, bit_depth), encoding
    if identity_matrix:
        assert encoding.color.matrix is VideoEncoding.Color.Matrix.IDENTITY, encoding
    if full_range:
        assert encoding.color.sample_range is VideoEncoding.Color.Range.FULL, encoding
    clip_packets = tuple(
        EncodedVideoClip.Packet(first if index == 0 else bytes(packet), int(packet.pts), int(packet.pts))
        for index, packet in enumerate(packets)
    )
    return EncodedVideoClip(encoding, codec_config, clip_packets, tuple(range(frames))), stored
