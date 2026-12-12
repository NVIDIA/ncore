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

Encodes short synthetic clips with ffmpeg (H.264 with B-frames, HEVC with B-frames and open GOPs, AV1), demuxes them
with PyAV, and stores per clip: the stream encoding, the container-free packets in decode order (with keyframe flags and
display ranks), MD5 digests of the reference decode of the images of all frames (YUV 4:2:0 planes, decoded sequentially
from the MP4) and the reference planes of the last frame.

Run with an environment providing ffmpeg (with libx264 / libx265 / libsvtav1), numpy and av:

    python ncore/impl/data/camera_codecs/testdata/generate_video_testdata.py <output directory>

and publish the output directory as a new version of the test-data-video package (see MODULE.bazel).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile

from pathlib import Path
from typing import Dict, List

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
}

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


def generate(name: str, args: List[str], output_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / f"{name}.mp4"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi"]
            + ["-i", "testsrc2=size=192x144:rate=30", "-frames:v", "24", "-pix_fmt", "yuv420p"]
            + ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", *args, str(mp4)],
            check=True,
        )
        with av.open(str(mp4)) as container:
            stream = container.streams.video[0]
            codec = {"libdav1d": "av1", "libaom-av1": "av1"}.get(stream.codec_context.name, stream.codec_context.name)
            extradata = stream.codec_context.extradata
            assert extradata is not None, f"{name}: the stream has no codec configuration"
            nal_length_size, codec_config = _parameter_sets(codec, bytes(extradata))
            packets = [(bytes(p), p.pts, bool(p.is_keyframe)) for p in container.demux(stream) if p.size]
            width, height = stream.codec_context.width, stream.codec_context.height
            chroma_format = stream.codec_context.pix_fmt
        with av.open(str(mp4)) as container:
            planes = [_yuv_planes(f) for f in container.decode(video=0)] if chroma_format == "yuv420p" else []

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
        # reference YUV planes of the last frame (for comparisons of RGB conversions; empty for unsupported streams)
        last_y=planes[-1][0] if planes else np.zeros((0, 0), dtype=np.uint8),
        last_uv=planes[-1][1] if planes else np.zeros((0, 0, 2), dtype=np.uint8),
    )
    (output_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "codec": codec,
                "width": width,
                "height": height,
                "chroma_format": "yuv420" if planes else "yuv422",
                "color_matrix": 1,
                "range": "limited",
            }
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, args in FIXTURES.items():
        generate(name, args, output_dir)


if __name__ == "__main__":
    main()
