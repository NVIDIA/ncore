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

"""Video encodings, packets and encoded video clips of video cameras (documented in :mod:`ncore.data.camera_codecs`)"""

from __future__ import annotations

import enum

from dataclasses import dataclass, field
from typing import Iterator, List, NamedTuple, Protocol, Tuple, cast

from ncore.impl.data.camera_codecs import bitstream
from ncore.impl.data.camera_codecs.support import DecoderSupport, ImageForm
from ncore.impl.data.json_types import JsonDocument
from ncore.impl.data.types import DLPackArray


@dataclass(frozen=True)
class VideoEncoding:
    """The encoding of the video of a video camera"""

    class Codec(str, enum.Enum):
        """Video codecs (values as stored)"""

        H264 = "h264"
        HEVC = "hevc"
        AV1 = "av1"

    class ChromaFormat(str, enum.Enum):
        """Chroma subsampling of video frames (values as stored; video cameras store 4:2:0 video)"""

        MONO = "mono"
        YUV420 = "yuv420"
        YUV422 = "yuv422"
        YUV444 = "yuv444"

    @dataclass(frozen=True)
    class Color:
        """The colour description of a video as stated by its stream (see :meth:`parse`)"""

        class Matrix(str, enum.Enum):
            """The YUV to RGB matrix (values as stored)"""

            BT709 = "bt709"
            BT601 = "bt601"
            #: The identity matrix: RGB coded as YUV 4:4:4 (Y = G, U = B, V = R, e.g. of sRGB AV1 streams); the YUV to RGB
            #: conversion doesn't convert it
            IDENTITY = "identity"
            #: Not stated by the stream, or another matrix
            UNSPECIFIED = "unspecified"

        class Range(str, enum.Enum):
            """The value range of the YUV samples (values as stored)"""

            #: Luma in [16, 235], chroma in [16, 240] (8-bit), the usual range of camera video
            LIMITED = "limited"
            #: Samples in [0, 255] (8-bit)
            FULL = "full"
            UNSPECIFIED = "unspecified"

        matrix: VideoEncoding.Color.Matrix = Matrix.UNSPECIFIED
        sample_range: VideoEncoding.Color.Range = Range.UNSPECIFIED

    codec: VideoEncoding.Codec
    width: int
    height: int
    chroma_format: VideoEncoding.ChromaFormat = ChromaFormat.YUV420
    bit_depth: int = 8
    color: VideoEncoding.Color = field(default_factory=lambda: VideoEncoding.Color())

    def __str__(self) -> str:
        return f"{self.codec.value} {self.width}x{self.height} {self.chroma_format.value} {self.bit_depth}-bit"

    @staticmethod
    def split_codec_config(codec: VideoEncoding.Codec, first_packet: bytes) -> Tuple[bytes, bytes]:
        """Splits the first packet of a video, as demuxed from containers (e.g., MP4), into (codec configuration,
        packet), as :meth:`~ncore.data.v4.CameraSensorComponent.VideoWriter.store_video` takes them.

        H.264 / HEVC (Annex B): the parameter sets, wherever they are in the packet (encoders commonly place access
        unit delimiters or SEI units first, which stay in the packet, in order). AV1: the sequence header OBU (the
        packet stays complete). Raises ValueError for packets without parameter sets / sequence header, and AV1 OBUs
        without size fields.
        """
        if codec is VideoEncoding.Codec.AV1:
            for obu in bitstream.av1_obus(first_packet):
                if not obu.has_size_field:
                    raise ValueError("AV1 OBUs without size fields are not supported")
                if obu.type == bitstream.OBU_SEQUENCE_HEADER:
                    return obu.data, first_packet
            raise ValueError("The first packet of the av1 stream has no sequence header")
        h264 = codec is VideoEncoding.Codec.H264
        parameter_set_types = (
            {bitstream.H264_SPS, bitstream.H264_PPS}
            if h264
            else {bitstream.HEVC_VPS, bitstream.HEVC_SPS, bitstream.HEVC_PPS}
        )
        config, packet = [], []
        for unit in bitstream.nal_units(first_packet):
            is_parameter_set = bitstream.nal_unit_type(bitstream.nal_unit_payload(unit), h264) in parameter_set_types
            (config if is_parameter_set else packet).append(unit)
        if not config:
            raise ValueError(f"The first packet of the {codec.value} stream has no parameter sets")
        return b"".join(config), b"".join(packet)

    @staticmethod
    def parse(codec: VideoEncoding.Codec, codec_config: bytes) -> VideoEncoding:
        """Returns the encoding a codec configuration states (H.264 / HEVC: the SPS, AV1: the sequence header): the
        resolution (cropped), chroma format, bit depth and colour description. Raises ValueError for configurations
        without SPS / sequence header."""
        from ncore.impl.data.camera_codecs import codec_configs

        encoding = next(VideoEncoding._in_band_encodings(codec, codec_config), None)
        if encoding is None:
            raise ValueError(f"The {codec.value} codec configuration has no {codec_configs.FORMAT_UNITS[codec]}")
        return encoding

    @staticmethod
    def _in_band_encodings(codec: VideoEncoding.Codec, data: bytes) -> Iterator[VideoEncoding]:
        """Returns the encodings stated by the SPS NAL units (H.264 / HEVC, Annex B) / sequence header OBUs (AV1) of a
        codec configuration or packet (before its picture data), parsed lazily"""
        # The parsers' module imports this one
        from ncore.impl.data.camera_codecs import codec_configs

        return codec_configs.encodings(codec, data)

    #: The chroma formats of stored videos (4:2:2 isn't stored: no decoder output form takes it)
    _STORED_CHROMA_FORMATS = (ChromaFormat.MONO, ChromaFormat.YUV420, ChromaFormat.YUV444)

    def _check_supported(self) -> None:
        """Raises ValueError for encodings videos can't be stored in: monochrome, 4:2:0 or 4:4:4 video of 8, 10 or 12
        bits, of positive (4:2:0: even) resolution. Video cameras store 4:2:0 video only (see
        :meth:`_check_camera_supported`)."""
        if self.chroma_format not in VideoEncoding._STORED_CHROMA_FORMATS or self.bit_depth not in (8, 10, 12):
            raise ValueError(
                f"Unsupported {self.chroma_format.value} {self.bit_depth}-bit video, only mono, yuv420 or yuv444 video "
                "of 8, 10 or 12 bits"
            )
        # Even sizes of 4:2:0 video: its chroma covers 2x2 luma blocks, and the NV12 images of decoders (one chroma
        # sample pair per 2x2 block) need them. H.264 / HEVC 4:2:0 streams always have even sizes (cropping is in units
        # of 2), AV1 streams can state odd sizes (chroma rounded up): those aren't supported.
        even = self.chroma_format is VideoEncoding.ChromaFormat.YUV420
        if self.width <= 0 or self.height <= 0 or (even and (self.width % 2 or self.height % 2)):
            raise ValueError(f"Invalid resolution {self.width}x{self.height} of {self.chroma_format.value} video")

    def _check_camera_supported(self) -> None:
        """Raises ValueError for encodings video cameras can't store: as :meth:`_check_supported`, 4:2:0 only (their
        decoded reads convert it to RGB)"""
        self._check_supported()
        if self.chroma_format is not VideoEncoding.ChromaFormat.YUV420:
            raise ValueError(
                f"Unsupported {self.chroma_format.value} {self.bit_depth}-bit video of a video camera, only yuv420 video "
                "of 8, 10 or 12 bits"
            )

    def _to_attrs(self) -> JsonDocument:
        """Returns the encoding as stored (attributes of video cameras, see :ref:`data_formats`)"""
        return {
            "codec": self.codec.value,
            "width": self.width,
            "height": self.height,
            "chroma_format": self.chroma_format.value,
            "bit_depth": self.bit_depth,
            "color": {"matrix": self.color.matrix.value, "range": self.color.sample_range.value},
        }

    @staticmethod
    def _from_attrs(attrs: JsonDocument) -> VideoEncoding:
        """Returns the encoding of stored attributes (see :meth:`_to_attrs`)"""
        color = cast(JsonDocument, attrs["color"])
        return VideoEncoding(
            VideoEncoding.Codec(attrs["codec"]),
            cast(int, attrs["width"]),
            cast(int, attrs["height"]),
            VideoEncoding.ChromaFormat(attrs["chroma_format"]),
            cast(int, attrs["bit_depth"]),
            VideoEncoding.Color(VideoEncoding.Color.Matrix(color["matrix"]), VideoEncoding.Color.Range(color["range"])),
        )


@dataclass(frozen=True)
class VideoPacket:
    """A packet of a video: one compressed frame, in decode order"""

    #: The packet's data, in the container-free form of the codec (H.264 / HEVC: Annex B, AV1: OBUs)
    data: bytes = field(repr=False)
    #: True for packets starting a GOP (H.264 / HEVC: IDR / CRA, AV1: key frames)
    is_keyframe: bool
    #: The rank of the packet's frame in display order (unique within the video)
    display_rank: int


@dataclass(frozen=True)
class EncodedVideoClip:
    """An encoded video clip: a run of whole GOPs decodable on its own, and the frames to decode from it"""

    class Packet(NamedTuple):
        """A packet of a clip"""

        #: The camera frame index of the packet's frame (-1: decode-only)
        frame_index: int
        #: The rank of the packet's frame in display order: identifies decoded images (see :ref:`video_cameras`)
        display_rank: int
        data: bytes

    encoding: VideoEncoding
    #: Parameter sets (H.264 / HEVC, Annex B) / sequence header (AV1) to feed before the first packet
    codec_config: bytes = field(repr=False)
    #: The packets in decode order
    packets: Tuple[EncodedVideoClip.Packet, ...] = field(repr=False)
    #: The frame indices of the frames to decode, ascending
    wanted_frame_indices: Tuple[int, ...]

    def __post_init__(self) -> None:
        wanted = self.wanted_frame_indices
        frames = {packet.frame_index for packet in self.packets if packet.frame_index >= 0}
        if list(wanted) != sorted(set(wanted)) or not frames.issuperset(wanted):
            raise ValueError(f"Wanted frames {wanted} are not ascending frames of the clip's packets")


class VideoDecoder(Protocol):
    """A decoder of encoded video clips (see :mod:`ncore.data.camera_codecs`): decodes to the forms of
    :class:`~ncore.data.camera_codecs.ImageForm`"""

    def supports(self, encoding: VideoEncoding, *, form: ImageForm) -> DecoderSupport:
        """Returns whether the decoder decodes videos of the encoding to the form (true if it does), else why not
        (``DecoderSupport.no(reason)``, also for forms the decoder doesn't know), the reason of the
        :class:`~ncore.data.camera_codecs.UndecodableError` of reads"""
        raise NotImplementedError

    def decode_clip(self, clip: EncodedVideoClip, *, form: ImageForm) -> List[DLPackArray]:
        """Decodes the images of the wanted frames of a clip in exactly the requested form (RGB8: RGB [H, W, 3] uint8,
        e.g. via :class:`~ncore.data.camera_codecs.YuvToRgb`; NATIVE: the YUV samples, see
        :attr:`~ncore.data.camera_codecs.ImageForm.NATIVE`) in the decoder's device memory, in the order of the wanted
        frames. The arrays must be new ones, not reused by the decoder: reads cache them."""
        raise NotImplementedError
