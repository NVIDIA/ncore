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

import json
import logging

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Tuple, Union, cast

import click
import cv2
import numpy as np
import tqdm

from ncore.data import (
    AnyCameraSensorProtocol,
    CameraKind,
    CameraModelParameters,
    IdealPinholeCameraModelParameters,
    ImageCameraSensorProtocol,
    SequenceLoaderProtocol,
)
from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4
from ncore.impl.data.types import encode_camera_model_parameters
from ncore.impl.data.util import padded_index_string
from ncore.sensors import Rectificator, camera_model_from_parameters


try:
    from .cli import OptionalStrParamType, ResolutionParamType
except ImportError:
    from tools.cli import OptionalStrParamType, ResolutionParamType


@dataclass(kw_only=True, slots=True, frozen=True)
class CLIBaseParams:
    """Parameters passed to non-command-based CLI part.

    Attributes:
        camera_id: ID of the camera sensor to visualize (e.g., 'camera_front_wide_120fov')
        output_dir: Path to the output folder
        start_frame: Optional starting frame index for export range
        stop_frame: Optional ending frame index (exclusive) for export range
        step_frame: Optional step size for downsampling frames
        encode_images: Whether to encode image files for frames
        timestamp_image_names: Whether to use timestamps for image filenames
        encode_video: Whether to encode a video of the frames
        encode_video_fps: Frame-rate for video encoding
        rectify: Whether to rectify frames to an ideal pinhole camera before exporting
        rectify_target_fov_deg: Optional target full field of view [deg] of the rectified pinhole
        rectify_fov_factor: Multiplicative factor applied to the target (or natural) field of view
        rectify_resolution: Optional output resolution (width, height) of the rectified pinhole
    """

    camera_id: str
    output_dir: str
    start_frame: Optional[int]
    stop_frame: Optional[int]
    step_frame: Optional[int]
    encode_images: bool
    image_format: Literal["jpeg", "png"]
    jpeg_quality: int
    timestamp_image_names: bool
    encode_video: bool
    encode_video_fps: int
    rectify: bool
    rectify_target_fov_deg: Optional[float]
    rectify_fov_factor: float
    rectify_resolution: Optional[Tuple[int, int]]


@click.group()
@click.option("--output-dir", type=str, help="Path to the output folder", required=True)
@click.option(
    "--camera-id", type=str, help="Camera sensor (image or video camera) to export", default="camera_front_wide_120fov"
)
@click.option(
    "--start-frame", type=click.IntRange(min=0, max_open=True), help="Initial frame to be exported", default=None
)
@click.option(
    "--stop-frame", type=click.IntRange(min=0, max_open=True), help="Past-the-end frame to be exported", default=None
)
@click.option(
    "--step-frame",
    type=click.IntRange(min=1, max_open=True),
    help="Step used to downsample the number of frames",
    default=None,
)
@click.option(
    "--encode-images/--no-encode-images",
    is_flag=True,
    default=True,
    help="Write image files of the frames: the stored images of image cameras as they are (not re-encoded), unless "
    "rectified; frames of video cameras and rectified frames re-encoded as --image-format",
)
@click.option(
    "--image-format",
    type=click.Choice(["jpeg", "png"]),
    default="jpeg",
    help="Format of re-encoded images (frames of video cameras, rectified frames)",
)
@click.option(
    "--jpeg-quality",
    type=click.IntRange(min=1, max=100),
    # The quality of the PAI converter's JPEG images (tools/data_converter/pai/converter.py)
    default=93,
    help="JPEG quality (1-100) of re-encoded JPEG images",
)
@click.option(
    "--timestamp-image-names/--no-timestamp-image-names",
    is_flag=True,
    default=False,
    help="Store image with timestamp filenames or frame-index filenames",
)
@click.option("--encode-video", is_flag=True, default=False, help="Encode video of frames")
@click.option("--encode-video-fps", type=int, default=30, help="Frame-rate for video encoding")
@click.option(
    "--rectify/--no-rectify",
    is_flag=True,
    default=False,
    help="Rectify frames to an ideal (distortion-free) pinhole camera before exporting",
)
@click.option(
    "--rectify-target-fov-deg",
    type=click.FloatRange(min=0.0, max=180.0, min_open=True, max_open=True),
    default=None,
    help="Target full field of view [deg] of the rectified pinhole, wider or narrower than the "
    "inferred natural FOV (only used with --rectify). If omitted, the source's natural FOV is used.",
)
@click.option(
    "--rectify-fov-factor",
    type=click.FloatRange(min=0.0, min_open=True),
    default=1.0,
    help="Multiplicative factor applied to the (target or natural) field of view before rectifying; "
    ">1 widens, <1 narrows (only used with --rectify)",
)
@click.option(
    "--rectify-resolution",
    type=ResolutionParamType(),
    default=None,
    help="Output resolution 'WxH' of the rectified pinhole, allowing a different resolution / aspect "
    "ratio than the source (only used with --rectify). If omitted, the source resolution is kept.",
)
@click.pass_context
def cli(ctx, **kwargs):
    """Exports camera frames to image files, and optionally encodes frames to a video file"""

    ctx.obj = CLIBaseParams(**kwargs)


@cli.command()
@click.option(
    "component_groups",
    "--component-group",
    multiple=True,
    type=str,
    help="Data component group / sequence meta paths",
    required=True,
)
@click.option("--poses-component-group", type=str, help="Component group for 'poses'", default="default")
@click.option("--intrinsics-component-group", type=str, help="Component group for 'intrinsics'", default="default")
@click.option(
    "--masks-component-group",
    type=OptionalStrParamType(),
    help="Component group for 'masks' (use 'none' to disable)",
    default="default",
)
@click.option(
    "--cuboids-component-group",
    type=OptionalStrParamType(),
    help="Component group for 'cuboids' (use 'none' to disable)",
    default="default",
)
@click.pass_context
def v4(
    ctx,
    component_groups: Tuple[str, ...],
    poses_component_group: str,
    intrinsics_component_group: str,
    masks_component_group: Optional[str],
    cuboids_component_group: Optional[str],
) -> None:
    params: CLIBaseParams = ctx.obj

    loader = SequenceComponentGroupsReader(
        [Path(group_path) for group_path in component_groups],
    )

    run(
        params,
        SequenceLoaderV4(
            loader,
            poses_component_group_name=poses_component_group,
            intrinsics_component_group_name=intrinsics_component_group,
            masks_component_group_name=masks_component_group,
            cuboids_component_group_name=cuboids_component_group,
        ),
    )


def _build_rectificator(
    params: CLIBaseParams, source_parameters: CameraModelParameters
) -> Tuple[Rectificator, IdealPinholeCameraModelParameters]:
    """Builds a Rectificator mapping the source camera to an ideal pinhole target

    Returns the Rectificator and the resulting ideal-pinhole target parameters.
    """

    # Target full field of view:
    # - an explicit --rectify-target-fov-deg is a single (isotropic, aspect-preserving)
    #   scalar FOV;
    # - otherwise the source's per-axis natural FOV is used;
    # - --rectify-fov-factor scales whichever of the two applies.
    target_fov: Union[float, np.ndarray]
    if params.rectify_target_fov_deg is not None:
        target_fov = float(np.deg2rad(params.rectify_target_fov_deg))
    else:
        target_fov = IdealPinholeCameraModelParameters.natural_fov(source_parameters)

    target_fov = target_fov * params.rectify_fov_factor

    target_parameters = IdealPinholeCameraModelParameters.from_source(source_parameters, target_fov=target_fov)

    # Optionally re-canvas onto a different output resolution / aspect ratio. A per-axis
    # image-domain scale (new_res / current_res) scales the focal length and principal
    # point together with the resolution, so the field of view is preserved on each axis
    # (a pinhole's per-axis FOV = 2*atan(half_extent / focal) is invariant to this scale).
    if params.rectify_resolution is not None:
        current_resolution = target_parameters.resolution
        scale = (
            float(params.rectify_resolution[0]) / float(current_resolution[0]),
            float(params.rectify_resolution[1]) / float(current_resolution[1]),
        )
        target_parameters = target_parameters.transform(
            image_domain_scale=scale, new_resolution=params.rectify_resolution
        )

    source_model = camera_model_from_parameters(source_parameters, device="cpu")
    target_model = camera_model_from_parameters(target_parameters, device="cpu")
    return Rectificator(source_model, target_model), target_parameters


class _FrameImage:
    """The image of a frame to export: the stored image of image cameras (when not rectified: written as is), else the
    decoded (and rectified) image, decoded once"""

    def __init__(self, sensor: AnyCameraSensorProtocol, rectificator: Optional[Rectificator], frame_index: int) -> None:
        self._sensor, self._rectificator, self._frame_index = sensor, rectificator, frame_index
        self._rgb: Optional[np.ndarray] = None

    def rgb(self) -> np.ndarray:
        """Returns the decoded (and rectified) image [H, W, 3] uint8"""
        if self._rgb is None:
            rgb = self._sensor.get_image(self._frame_index).as_rgb().to_numpy()
            if self._rectificator is not None:
                rgb = self._rectificator.apply(rgb).cpu().numpy().astype(np.uint8)
            self._rgb = rgb
        return self._rgb

    def write(self, path: Path, params: CLIBaseParams) -> None:
        """Writes the image (``path`` without suffix): stored images of image cameras as they are (unless rectified),
        others re-encoded as ``--image-format``"""
        if self._sensor.kind is CameraKind.IMAGE and self._rectificator is None:
            stored = cast(ImageCameraSensorProtocol, self._sensor).get_encoded_image(self._frame_index)
            path.with_suffix(f".{stored.encoding.codec.value}").write_bytes(stored.data)
            return
        bgr = self.rgb()[..., ::-1]  # cv2 takes BGR
        if params.image_format == "jpeg":
            cv2.imwrite(str(path.with_suffix(".jpeg")), bgr, [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
        else:
            cv2.imwrite(str(path.with_suffix(".png")), bgr)


def run(params: CLIBaseParams, loader: SequenceLoaderProtocol) -> None:
    # Initialize the logger
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    any_sensor = loader.get_any_camera_sensor(params.camera_id)

    # Create output path
    output_path = Path(params.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Optionally set up rectification to an ideal pinhole target
    rectificator: Optional[Rectificator] = None
    rectified_resolution: Optional[Tuple[int, int]] = None
    if params.rectify:
        rectificator, target_parameters = _build_rectificator(params, any_sensor.model_parameters)
        rectified_resolution = (int(target_parameters.resolution[0]), int(target_parameters.resolution[1]))

        # Persist the rectified (ideal pinhole) intrinsics alongside the images
        intrinsics_path = output_path / f"{params.camera_id}.rectified_intrinsics.json"
        with open(intrinsics_path, "w") as f:
            json.dump(encode_camera_model_parameters(target_parameters), f, indent=2)
        logger.info(
            f"Rectifying '{params.camera_id}' to an ideal pinhole "
            f"(target_fov_deg={params.rectify_target_fov_deg}, fov_factor={params.rectify_fov_factor}, "
            f"resolution={params.rectify_resolution}). "
            f"Rectified intrinsics written to '{intrinsics_path}'"
        )

    indices = any_sensor.get_frame_index_range(params.start_frame, params.stop_frame, params.step_frame)
    logger.info(
        f"Starting frame export for '{params.camera_id}' into '{output_path}'. {len(indices)} frames will be exported"
    )
    # Instantiate video encoder if requested
    video_writer: Optional[cv2.VideoWriter] = None
    video_path = None
    if params.encode_video:
        if rectified_resolution is not None:
            w, h = rectified_resolution
        else:
            w, h = any_sensor.model_parameters.resolution[:]
        video_writer = cv2.VideoWriter(
            str(video_path := (output_path / params.camera_id).with_suffix(".mp4")),
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore
            params.encode_video_fps,
            (int(w), int(h)),
        )

    for frame_index in tqdm.tqdm(indices):
        frame = _FrameImage(any_sensor, rectificator, frame_index)
        if params.encode_images:
            name = (
                padded_index_string(frame_index)
                if not params.timestamp_image_names
                else str(any_sensor.get_frame_timestamp_us(frame_index))
            )
            frame.write(output_path / name, params)
        if video_writer:
            video_writer.write(frame.rgb()[..., ::-1])  # cv2 takes BGR

    logger.info(f"Exported {len(indices)} images to {output_path}")

    if video_writer:
        video_writer.release()
        logger.info(f"Exported video to {video_path}")


if __name__ == "__main__":
    cli(show_default=True)
