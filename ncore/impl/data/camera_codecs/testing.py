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

from typing import List, Optional, Sequence

import numpy as np

from upath import UPath

from ncore.impl.common.transformations import HalfClosedInterval
from ncore.impl.data.camera_codecs.image import EncodedImage, ImageEncoding
from ncore.impl.data.camera_codecs.support import DecoderSupport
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


class FakeVideoDecoder(VideoDecoder):
    """Decodes each wanted frame to an image [height, width, 3] filled with ``scale`` * its frame index + ``offset``,
    recording the clips it decodes"""

    def __init__(
        self,
        offset: int = 0,
        scale: int = 10,
        shape: Sequence[int] = (4, 8),
        codecs: Optional[Sequence[VideoEncoding.Codec]] = None,
    ) -> None:
        self.clips: List[EncodedVideoClip] = []
        self._offset, self._scale, self._shape, self._codecs = offset, scale, tuple(shape), codecs

    def supports(self, encoding: VideoEncoding) -> DecoderSupport:
        if self._codecs is None or encoding.codec in self._codecs:
            return DecoderSupport.yes()
        return DecoderSupport.no(f"only {', '.join(codec.value for codec in self._codecs)} video")

    def decode_clip(self, clip: EncodedVideoClip) -> List[DLPackArray]:
        self.clips.append(clip)
        value = self._scale * np.array(clip.wanted_frame_indices) + self._offset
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
        ImageCameraSensorComponent,
        IntrinsicsComponent,
        PosesComponent,
        SequenceComponentGroupsWriter,
        VideoCameraSensorComponent,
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
    image_camera = writer.register_component_writer(ImageCameraSensorComponent.Writer, "image_camera")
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
        VideoCameraSensorComponent.Writer.Frame(
            VideoPacket(b"p%d" % rank, rank in keyframe_ranks, rank),
            np.array([rank * 1_000, rank * 1_000 + 1], dtype=np.uint64),
        )
        for rank in video_display_ranks
    ]
    writer.register_component_writer(VideoCameraSensorComponent.Writer, "video_camera").store_video(
        H264_8X4_ENCODING, H264_8X4_CONFIG, frames
    )
    return writer.finalize()
