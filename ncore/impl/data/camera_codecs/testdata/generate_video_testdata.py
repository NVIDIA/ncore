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

"""Generates the video test fixtures of the test-data-video package (development script, not part of the package).

Encodes short synthetic clips with ffmpeg (H.264 with B-frames, HEVC with B-frames and open GOPs, AV1, edge cases),
demuxes them with PyAV, and stores per clip: the stream encoding, the container-free packets in decode order (with
keyframe flags and display ranks), MD5 digests of the reference decode of the images of all frames (YUV 4:2:0 planes,
decoded sequentially by ffmpeg's software decoders: native H.264 / HEVC, libdav1d for AV1, with film grain) and the
reference planes of the last frame. Also writes containers for the demuxer and PAI converter tests and codec configurations of
the parser (``color_configs.json``: copied from the previous package version where present, see
``COLOR_CONFIGS``).

Run with an environment providing ffmpeg 6.1 (with libx264 / libx265 / libsvtav1 / libaom / libdav1d), numpy and av
18.1, and ``aomenc`` 3.8 on the PATH (ffmpeg's libaom wrapper can't encode forward key frames):

    python ncore/impl/data/camera_codecs/testdata/generate_video_testdata.py <output directory> [<previous package>]

and publish the output directory as a new version of the test-data-video package (see MODULE.bazel).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile

from pathlib import Path
from typing import Dict, List, Optional

import av
import numpy as np


#: Encoder arguments of the fixtures (8-bit 4:2:0 unless stated, GOPs of 8 frames). Together they cover I / P / B frames
#: of all codecs, closed and open GOPs (leading frames referencing the previous GOP), B-frames referencing other
#: B-frames (B-pyramids) and an unsupported (4:2:2) stream
FIXTURES: Dict[str, List[str]] = {
    # H.264: closed GOPs, I / P / B frames (B-frames not used as references)
    "h264_bframes": [
        "-c:v",
        "libx264",
        "-g",
        "8",
        "-bf",
        "2",
        "-x264-params",
        "open-gop=0:b-pyramid=none:log-level=error",
    ],
    # H.264: B-pyramid (B-frames referencing B-frames), open GOPs (recovery points, keyframes after the first are no
    # IDR frames)
    "h264_open_gop_bpyramid": [
        "-c:v",
        "libx264",
        "-g",
        "8",
        "-bf",
        "3",
        "-x264-params",
        "open-gop=1:b-pyramid=normal:log-level=error",
    ],
    # HEVC: closed GOPs (IDR keyframes, the usual camera recording)
    "hevc_closed_gop": [
        "-c:v",
        "libx265",
        "-x265-params",
        "keyint=8:min-keyint=8:bframes=3:open-gop=0:log-level=error",
    ],
    # HEVC: open GOPs (CRA keyframes with leading frames), B-frames
    "hevc_open_gop": [
        "-c:v",
        "libx265",
        "-x265-params",
        "keyint=8:min-keyint=8:bframes=3:open-gop=1:log-level=error",
    ],
    # AV1: key frames, inter frames (with hidden / alt-ref frames)
    "av1": ["-c:v", "libsvtav1", "-g", "8", "-svtav1-params", "keyint=8"],
    # H.264 4:2:2 (not supported for storage)
    "h264_yuv422": ["-c:v", "libx264", "-g", "8", "-pix_fmt", "yuv422p", "-x264-params", "log-level=error"],
    # AV1 with film grain synthesis (applied by decoders: the reference decode has it)
    "av1_film_grain": ["-c:v", "libsvtav1", "-g", "8", "-svtav1-params", "keyint=8:film-grain=8"],
    # 10-bit streams (stored; the built-in decoder doesn't decode them)
    "h264_10bit": ["-c:v", "libx264", "-g", "8", "-pix_fmt", "yuv420p10le", "-x264-params", "log-level=error"],
    "hevc_10bit": ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "keyint=8:log-level=error"],
    "av1_10bit": ["-c:v", "libsvtav1", "-g", "8", "-pix_fmt", "yuv420p10le", "-svtav1-params", "keyint=8"],
    # 12-bit HEVC (decoded by NVDEC of e.g. Ampere GPUs)
    "hevc_12bit": ["-c:v", "libx265", "-pix_fmt", "yuv420p12le", "-x265-params", "keyint=8:log-level=error"],
}

#: Fixtures of more than 8 bits with a P016 reference decode (``<name>.p016.npz``: the reference of the 16-bit samples,
#: MSB-aligned as NVDEC outputs them; the fixture's own ``yuv_md5`` stays empty, as in previous package versions)
HIGH_BIT_DEPTH_REFERENCES = ["h264_10bit", "hevc_10bit", "av1_10bit", "hevc_12bit"]

#: AV1 with forward key frames (hidden key frames shown later by show_existing_frame; containers mark only the first
#: packet as key frame), encoded with aomenc
AOMENC_FIXTURES: Dict[str, List[str]] = {
    "av1_fwd_kf": ["--kf-max-dist=100", "--enable-fwd-kf=1", "--fwd-kf-dist=8", "--min-gf-interval=8"]
    + ["--max-gf-interval=8", "--cpu-used=6", "--lag-in-frames=35"],
}

#: Streams changing their resolution mid-stream (new SPS / sequence header after 8 frames): 192x144, then 128x96
RESOLUTION_CHANGES: Dict[str, List[str]] = {
    "h264_resolution_change": ["-c:v", "libx264", "-g", "8", "-x264-params", "log-level=error"],
    "hevc_resolution_change": ["-c:v", "libx265", "-x265-params", "keyint=8:repeat-headers=1:log-level=error"],
    "av1_resolution_change": ["-c:v", "libsvtav1", "-g", "8"],
}

#: Containers for the demuxer and PAI converter tests: the AV1 fixture as MP4, Matroska and IVF, the 10-bit fixtures as Matroska,
#: H.264 with B-frames as MP4 (display order differs from decode order)
CONTAINERS = {
    "av1": ["mp4", "mkv", "ivf"],
    "h264_10bit": ["mkv"],
    "hevc_10bit": ["mkv"],
    "av1_10bit": ["mkv"],
    "h264_bframes": ["mp4"],
}

#: Codec configurations of the parser (encoder arguments of a 100x60 frame; cropped by H.264 / HEVC), in
#: color_configs.json next to the rows of the previous package version
COLOR_CONFIGS: Dict[str, List[str]] = {
    "h264_high10_crop": ["-pix_fmt", "yuv420p10le", "-c:v", "libx264", "-x264-params", "log-level=error"],
    "h264_mono": ["-pix_fmt", "gray", "-c:v", "libx264", "-x264-params", "log-level=error"],
    "h264_yuv444": ["-pix_fmt", "yuv444p", "-c:v", "libx264", "-x264-params", "log-level=error"],
    "h264_interlaced": ["-pix_fmt", "yuv420p", "-flags", "+ildct+ilme", "-c:v", "libx264"]
    + ["-x264-params", "log-level=error:tff=1"],
    "h264_full_range": [
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "pc",
        "-c:v",
        "libx264",
        "-x264-params",
        "log-level=error",
    ],
    "hevc_main10_crop": ["-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-x265-params", "log-level=error"],
    "hevc_yuv422": ["-pix_fmt", "yuv422p", "-c:v", "libx265", "-x265-params", "log-level=error"],
    "hevc_bt601_full": ["-pix_fmt", "yuv420p", "-color_range", "pc", "-colorspace", "smpte170m"]
    + [
        "-color_primaries",
        "smpte170m",
        "-color_trc",
        "smpte170m",
        "-c:v",
        "libx265",
        "-x265-params",
        "log-level=error",
    ],
    "av1_10bit": ["-pix_fmt", "yuv420p10le", "-c:v", "libaom-av1", "-cpu-used", "8"],
    "av1_12bit_yuv422": ["-pix_fmt", "yuv422p12le", "-c:v", "libaom-av1", "-cpu-used", "8"],
    "av1_mono": ["-pix_fmt", "gray", "-c:v", "libaom-av1", "-cpu-used", "8"],
    "av1_yuv444": ["-pix_fmt", "yuv444p", "-c:v", "libaom-av1", "-cpu-used", "8"],
    "av1_srgb": ["-pix_fmt", "gbrp", "-c:v", "libaom-av1", "-cpu-used", "8"],
}

#: AV1 codec configurations of aomenc (timing / decoder model info) and its scalable encoder example (2 operating
#: points), of 100x60 frames
AOMENC_COLOR_CONFIGS: Dict[str, List[str]] = {
    "av1_timing_decoder_model": ["aomenc", "--timing-info=model"],
    "av1_timing_equal_interval": ["aomenc", "--timing-info=constant"],
    "av1_two_operating_points": ["svc_encoder_rtc", "-lm", "1", "-tl", "2", "-sl", "1", "-b", "200", "-bl", "100,200"],
}

#: The source of the clips (192x144 test pattern, 30 fps)
SOURCE = ["-f", "lavfi", "-i", "testsrc2=size=192x144:rate=30"]
COLOR = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]

START_CODE = b"\x00\x00\x00\x01"


def _annexb(data: bytes, nal_length_size: int) -> bytes:
    out, offset = bytearray(), 0
    while offset < len(data):
        size = int.from_bytes(data[offset : offset + nal_length_size], "big")
        out += START_CODE + data[offset + nal_length_size : offset + nal_length_size + size]
        offset += nal_length_size + size
    return bytes(out)


def _parameter_sets(codec: str, extradata: bytes) -> tuple:
    if codec == "h264":
        nal_length_size, offset, nals = (extradata[4] & 3) + 1, 6, []
        for count_offset_mask in ((5, 0x1F),):
            for _ in range(extradata[count_offset_mask[0]] & count_offset_mask[1]):
                size = int.from_bytes(extradata[offset : offset + 2], "big")
                nals.append(extradata[offset + 2 : offset + 2 + size])
                offset += 2 + size
        count = extradata[offset]
        offset += 1
        for _ in range(count):
            size = int.from_bytes(extradata[offset : offset + 2], "big")
            nals.append(extradata[offset + 2 : offset + 2 + size])
            offset += 2 + size
        return nal_length_size, b"".join(START_CODE + n for n in nals)
    if codec == "hevc":
        nal_length_size, offset, nals = (extradata[21] & 3) + 1, 23, []
        for _ in range(extradata[22]):
            count = int.from_bytes(extradata[offset + 1 : offset + 3], "big")
            offset += 3
            for _ in range(count):
                size = int.from_bytes(extradata[offset : offset + 2], "big")
                nals.append(extradata[offset + 2 : offset + 2 + size])
                offset += 2 + size
        return nal_length_size, b"".join(START_CODE + n for n in nals)
    return 0, extradata[4:]  # av1C: 4-byte header, then the sequence header OBU


def _yuv_planes(frame: av.VideoFrame) -> tuple:
    a = frame.to_ndarray(format="yuv420p")
    h, w = frame.height, frame.width
    u = a[h : h + h // 4].reshape(h // 2, w // 2)
    v = a[h + h // 4 :].reshape(h // 2, w // 2)
    return a[:h].copy(), np.stack([u, v], axis=-1)


def _ffmpeg(*args: str) -> None:
    # Bitexact: without random IDs, e.g., Matroska segment UIDs, reproducible
    bitexact = ["-fflags", "+bitexact"] if args[-1].endswith(".mkv") else []
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args[:-1], *bitexact, args[-1]], check=True)


def _codec_config(codec: str, container: av.container.InputContainer) -> tuple:
    """(NAL length size (0: AV1), codec configuration) of a stream (IVF: the sequence header of the first packet)"""
    stream = container.streams.video[0]
    extradata = stream.codec_context.extradata
    if extradata and not (codec == "av1" and extradata[0] != 0x81):  # av1C, or a bare sequence header OBU
        return _parameter_sets(codec, bytes(extradata))
    if extradata:
        return 0, bytes(extradata)
    first = bytes(next(p for p in container.demux(stream) if p.size))
    offset = 0
    while True:
        header, end, size, shift = first[offset], offset + 1 + (first[offset] >> 2 & 1), 0, 0
        while True:
            size, end, shift = size | (first[end] & 0x7F) << shift, end + 1, shift + 7
            if not first[end - 1] & 0x80:
                break
        if (header >> 3) & 0xF == 1:
            return 0, first[offset : end + size]
        offset = end + size


def _p016_planes(frame: av.VideoFrame) -> tuple:
    """The P016 planes of a decoded frame of more than 8 bits: luma, interleaved chroma (16-bit samples, MSB-aligned)"""
    bit_depth = int(frame.format.name[-4:-2])
    y, u, v = (np.frombuffer(plane, np.uint16).reshape(plane.height, -1)[:, : plane.width] for plane in frame.planes)
    shift = 16 - bit_depth
    return (y << shift).astype("<u2"), (np.stack([u, v], axis=-1) << shift).astype("<u2")


def _decoded_frames(path: Path) -> list:
    """The frames of a stream in display order, decoded by ffmpeg's software decoders (libdav1d for AV1, with film
    grain synthesis)"""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        name = stream.codec_context.name
        codec = av.CodecContext.create("libdav1d" if name in ("av1", "libdav1d", "libaom-av1") else name, "r")
        codec.extradata = stream.codec_context.extradata
        frames = []
        for packet in container.demux(stream):
            if packet.size:
                frames += codec.decode(packet)
        frames += codec.decode(None)
    return sorted(frames, key=lambda f: f.pts)


def _reference_planes(path: Path) -> list:
    """The YUV 4:2:0 planes of the frames of an 8-bit 4:2:0 stream in display order (empty for streams of another
    format)"""
    with av.open(str(path)) as container:
        if container.streams.video[0].codec_context.pix_fmt != "yuv420p":
            return []
    return [_yuv_planes(frame) for frame in _decoded_frames(path)]


def store_p016_reference(name: str, path: Path, output_dir: Path) -> None:
    """Stores the P016 reference decode of a fixture of more than 8 bits"""
    planes = [_p016_planes(frame) for frame in _decoded_frames(path)]
    np.savez_compressed(
        output_dir / f"{name}.p016.npz",
        # MD5 digests of the reference P016 planes (luma, then interleaved chroma; little-endian 16-bit samples) of
        # all frames in display order
        yuv_md5=np.array([hashlib.md5(y.tobytes() + uv.tobytes()).hexdigest() for y, uv in planes], dtype=str),
        last_y=planes[-1][0],
        last_uv=planes[-1][1],
    )


def store(name: str, path: Path, output_dir: Path) -> None:
    """Stores the fixture of a container file"""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = {"libdav1d": "av1", "libaom-av1": "av1"}.get(stream.codec_context.name, stream.codec_context.name)
        nal_length_size, codec_config = _codec_config(codec, container)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        packets = [(bytes(p), p.pts, bool(p.is_keyframe)) for p in container.demux(stream) if p.size]
        width, height = stream.codec_context.width, stream.codec_context.height
        pix_fmt = stream.codec_context.pix_fmt
    planes = _reference_planes(path)

    data = [_annexb(d, nal_length_size) if nal_length_size else d for d, _, _ in packets]
    pts = np.array([p for _, p, _ in packets])
    display_ranks = np.empty(len(pts), dtype=np.int64)
    display_ranks[np.argsort(pts, kind="stable")] = np.arange(len(pts))
    assert not planes or len(planes) == len(packets)

    np.savez_compressed(
        output_dir / f"{name}.npz",
        packet_data=np.frombuffer(b"".join(data), dtype=np.uint8),
        packet_sizes=np.array([len(d) for d in data], dtype=np.int64),
        packet_keyframes=np.array([k for _, _, k in packets], dtype=bool),
        packet_display_ranks=display_ranks,
        codec_config=np.frombuffer(codec_config, dtype=np.uint8),
        # MD5 digests of the reference YUV planes (NV12: Y, then interleaved UV) of all frames in display order, for
        # bit-exact comparisons of decoders
        yuv_md5=np.array([hashlib.md5(y.tobytes() + uv.tobytes()).hexdigest() for y, uv in planes], dtype=str),
        # reference YUV planes of the last frame (for comparisons of RGB conversions; empty for other formats)
        last_y=planes[-1][0] if planes else np.zeros((0, 0), dtype=np.uint8),
        last_uv=planes[-1][1] if planes else np.zeros((0, 0, 2), dtype=np.uint8),
    )
    (output_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "codec": codec,
                "width": width,
                "height": height,
                "chroma_format": pix_fmt[:6],
                "color_matrix": 1,
                "range": "limited",
                # 8-bit streams: as the previous package versions
                **({"bit_depth": int(pix_fmt[-4:-2])} if pix_fmt.endswith("le") else {}),
            }
        )
        + "\n"
    )


def generate(name: str, args: List[str], output_dir: Path, tmp: Path) -> None:
    mp4 = tmp / f"{name}.mp4"
    _ffmpeg(*SOURCE, "-frames:v", "24", "-pix_fmt", "yuv420p", *COLOR, *args, str(mp4))
    store(name, mp4, output_dir)
    if name in HIGH_BIT_DEPTH_REFERENCES:
        store_p016_reference(name, mp4, output_dir)


def generate_aomenc(name: str, args: List[str], output_dir: Path, tmp: Path) -> None:
    y4m, ivf, mp4 = tmp / f"{name}.y4m", tmp / f"{name}.ivf", tmp / f"{name}.mp4"
    _ffmpeg(*SOURCE, "-frames:v", "24", "-pix_fmt", "yuv420p", *COLOR, "-f", "yuv4mpegpipe", str(y4m))
    subprocess.run(
        ["aomenc", str(y4m), "-o", str(ivf), "--ivf", "--limit=24", "-q", *args]
        + ["--color-primaries=bt709", "--transfer-characteristics=bt709", "--matrix-coefficients=bt709"],
        check=True,
    )
    _ffmpeg("-i", str(ivf), "-c", "copy", str(mp4))
    store(name, mp4, output_dir)


def generate_resolution_change(name: str, args: List[str], output_dir: Path, tmp: Path) -> None:
    parts = []
    for size in ("192x144", "128x96"):
        parts.append(tmp / f"{name}_{size}.mkv")
        source = ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30"]
        _ffmpeg(*source, "-frames:v", "8", "-pix_fmt", "yuv420p", *COLOR, *args, str(parts[-1]))
    listing = tmp / f"{name}.txt"
    listing.write_text("".join(f"file '{part}'\n" for part in parts))
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(output_dir / f"{name}.mkv"))


def generate_containers(name: str, extensions: List[str], output_dir: Path, tmp: Path) -> None:
    """The fixture's stream in other containers (remuxed from its MP4, the encode of :func:`generate`)"""
    mp4 = tmp / f"{name}.mp4"
    _ffmpeg(*SOURCE, "-frames:v", "24", "-pix_fmt", "yuv420p", *COLOR, *FIXTURES[name], str(mp4))
    for extension in extensions:
        _ffmpeg("-i", str(mp4), "-c", "copy", str(output_dir / f"{name}.{extension}"))


def generate_color_configs(output_dir: Path, tmp: Path, previous: Optional[Path]) -> None:
    rows = json.loads((previous / "color_configs.json").read_text()) if previous else {}
    source = ["-f", "lavfi", "-i", "testsrc2=size=100x60:rate=30"]
    for name, args in COLOR_CONFIGS.items():
        mkv = tmp / f"{name}.mkv"
        _ffmpeg(*source, "-frames:v", "1", *args, str(mkv))
        with av.open(str(mkv)) as container:
            codec = {"libdav1d": "av1", "libaom-av1": "av1"}.get(
                container.streams.video[0].codec_context.name, container.streams.video[0].codec_context.name
            )
            rows[name] = {"codec": codec, "codec_config": _codec_config(codec, container)[1].hex()}
    yuv, y4m = tmp / "color.yuv", tmp / "color.y4m"
    _ffmpeg(*source, "-frames:v", "4", "-pix_fmt", "yuv420p", "-f", "rawvideo", str(yuv))
    _ffmpeg(*source, "-frames:v", "4", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", str(y4m))
    for name, (tool, *args) in AOMENC_COLOR_CONFIGS.items():
        ivf = tmp / f"{name}.ivf"
        if tool == "aomenc":
            subprocess.run(
                ["aomenc", str(y4m), "-o", str(ivf), "--ivf", "--cpu-used=8", "--limit=2", "-q", *args], check=True
            )
        else:
            subprocess.run(
                [tool, "-w", "100", "-h", "60", *args, "-o", str(ivf), str(yuv)], check=True, capture_output=True
            )
        with av.open(str(ivf)) as container:
            rows[name] = {"codec": "av1", "codec_config": _codec_config("av1", container)[1].hex()}
    (output_dir / "color_configs.json").write_text(json.dumps(dict(sorted(rows.items())), indent=1) + "\n")


#: The BUILD file of the package
BUILD = """package(default_visibility = ["//visibility:public"])

# Video test data: synthetic H.264 / HEVC / AV1 streams (see
# ncore/impl/data/camera_codecs/testdata/generate_video_testdata.py), containers for the demuxer and PAI converter tests

filegroup(
    name = "fixtures",
    srcs = glob(["*.json", "*.npz"]),
)

filegroup(
    name = "containers",
    srcs = glob(["*.mp4", "*.mkv", "*.ivf", "*.annexb"]),
)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("previous", type=Path, nargs="?", help="the previous package version (its color_configs.json)")
    arguments = parser.parse_args()
    output_dir: Path = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for name, args in FIXTURES.items():
            generate(name, args, output_dir, tmp)
        for name, args in AOMENC_FIXTURES.items():
            generate_aomenc(name, args, output_dir, tmp)
        for name, args in RESOLUTION_CHANGES.items():
            generate_resolution_change(name, args, output_dir, tmp)
        for name, extensions in CONTAINERS.items():
            generate_containers(name, extensions, output_dir, tmp)
        # The container / Annex B pair of the converter's lossless demux test, the fixture's encode
        _ffmpeg(
            *SOURCE,
            "-frames:v",
            "24",
            "-pix_fmt",
            "yuv420p",
            *COLOR,
            *FIXTURES["hevc_open_gop"],
            "-tag:v",
            "hvc1",
            str(output_dir / "hevc_open_gop.mp4"),
        )
        mp4 = str(output_dir / "hevc_open_gop.mp4")
        _ffmpeg(
            "-i",
            mp4,
            "-c",
            "copy",
            "-bsf:v",
            "hevc_mp4toannexb",
            "-f",
            "hevc",
            str(output_dir / "hevc_open_gop.annexb"),
        )
        generate_color_configs(output_dir, tmp, arguments.previous)
    (output_dir / "BUILD.bazel").write_text(BUILD)
    (output_dir / "REPO.bazel").write_text("")


if __name__ == "__main__":
    main()
