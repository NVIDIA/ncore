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

"""Video decoders (the protocol and the registry of video decoder types), and the GOP-wise decoding and caching of
the frames of videos (see :mod:`ncore.data.frame_codecs` for their documentation)"""

from __future__ import annotations

import collections
import os
import threading

from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple

from typing_extensions import runtime_checkable

from ncore.impl.data.frame_codecs.registry import DecoderRegistry
from ncore.impl.data.frame_codecs.video import EncodedVideoClip, VideoEncoding
from ncore.impl.data.types import Device, DLPackArray


#: Default number of GOPs whose decoded frames are cached per video (sequential reads decode each GOP once)
DEFAULT_CACHED_GOPS = 2


@runtime_checkable
class VideoDecoder(Protocol):
    """A decoder of video clips (see :class:`EncodedVideoClip`)"""

    @property
    def device(self) -> Device:
        """Returns the device the decoder runs on and returns its decoded images on"""
        ...

    def supports(self, encoding: VideoEncoding) -> bool:
        """Returns true if the decoder decodes videos of the given encoding"""
        ...

    def decode(self, clip: EncodedVideoClip) -> Dict[int, DLPackArray]:
        """Decodes the wanted frames of a clip to RGB images of shape ``[H, W, 3]``, keyed by their frame indices
        (exactly the clip's wanted frames, see :class:`EncodedVideoClip`)"""
        ...


#: The registry of the video decoder types (built-in: "pynvvideocodec", the GPU decoder of the optional ``video`` extra
#: of the package, decoding on the current CUDA device to the CPU)
video_decoders: DecoderRegistry[VideoDecoder, VideoEncoding] = DecoderRegistry(
    "video",
    builtin="pynvvideocodec",
    builtin_modules={"pynvvideocodec": "ncore.impl.data.frame_codecs.nvc"},
    builtin_hint="pip install nvidia-ncore[video]",
)


class ClipSource(Protocol):
    """Source of the clips decoding frames of a video (e.g., a video camera component reader, see
    :class:`~ncore.data.v4.VideoCameraSensorComponent.Reader`)"""

    def get_frame_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

    def gop_of_frame(self, frame_index: int) -> int: ...

    def frames_of_gop(self, gop: int) -> Sequence[int]: ...


class VideoFrameCache:
    """Decodes frames of a video GOP-wise: frames sharing GOPs are decoded together, and decoded frames of recently
    decoded GOPs are cached (per decoder), so that sequential reads decode each GOP once.

    Video camera component readers decode their frames with a cache (``reader.frame_cache``, used by their decoded
    frame reads); caches over other clip sources decode e.g. clips of video read otherwise.

    Reads continuing sequentially (frames of the GOP of the previous read, or of the next GOP) decode all remaining
    frames of their GOP at once (decoders decode them anyway, to reach the frame); random reads decode the requested
    frames only. The cache holds the decoded frames of up to ``max_cached_gops`` GOPs (0: no caching), e.g., about
    ``max_cached_gops * gop_length * width * height * 3`` bytes of RGB frames.

    Concurrent reads (e.g., of the frames of a batch fanned out on a thread pool) decode each GOP once at a time: reads
    of frames of a GOP being decoded wait for that decode, which also decodes the frames they requested so far, and
    find their frames cached afterwards; reads of further frames of a GOP decoded concurrently decode all its remaining
    frames at once.
    """

    def __init__(self, source: ClipSource, max_cached_gops: int = DEFAULT_CACHED_GOPS) -> None:
        self._source = source
        self._max_cached_gops = max_cached_gops
        self._reset()

    def _reset(self) -> None:
        """Resets the cache, and the state of its reads (in new processes)"""
        # (the process of the state: forked processes start with a copy of the state of the parent, including locks
        # possibly held by the parent's threads at the time of the fork, and frames decoded in the parent)
        self._pid = os.getpid()
        # (decoder id, GOP) -> (decoder, decoded frames of the GOP), least recently used first (the entries reference
        # their decoder, so that its id can't be reused by another decoder while the entry is cached)
        self._cache: "collections.OrderedDict[Tuple[int, int], Tuple[VideoDecoder, Dict[int, DLPackArray]]]" = (
            collections.OrderedDict()
        )
        # GOP of the previous read, per decoder id (detects sequential reads)
        self._previous_gop: Dict[int, int] = {}
        # GOPs being read, per (decoder id, GOP): the lock serializing their decoding, the frames requested by the
        # reads of the GOP, and the number of these reads (entries are removed with their last read)
        self._reads: Dict[Tuple[int, int], _GopReads] = {}
        self._lock = threading.Lock()

    def _cached(self, decoder: VideoDecoder, gop: int) -> Optional[Dict[int, DLPackArray]]:
        entry = self._cache.get((id(decoder), gop))
        if entry is None or entry[0] is not decoder:
            return None
        self._cache.move_to_end((id(decoder), gop))
        return entry[1]

    def _lookup(
        self, decoder: VideoDecoder, frame_indices: Sequence[int], decoded: Dict[int, DLPackArray]
    ) -> List[int]:
        """Collects cached frames into `decoded`, returning the frames which are not cached (call holding the lock)"""
        missing: List[int] = []
        for frame_index in frame_indices:
            gop_frames = self._cached(decoder, self._source.gop_of_frame(frame_index))
            if gop_frames is not None and frame_index in gop_frames:
                decoded[frame_index] = gop_frames[frame_index]
            else:
                missing.append(frame_index)
        return missing

    def decode(self, frame_indices: Sequence[int], decoder: VideoDecoder) -> Dict[int, DLPackArray]:
        """Decodes frames (by frame index), returning them in the order requested.

        The returned frames are shared with the cache (and with concurrent reads of the frames): callers must not
        modify them in place.
        """
        if self._pid != os.getpid():
            self._reset()
        decoded: Dict[int, DLPackArray] = {}
        with self._lock:
            missing = self._lookup(decoder, frame_indices, decoded)
            previous_gop = self._previous_gop.get(id(decoder))
            if frame_indices:
                self._previous_gop[id(decoder)] = self._source.gop_of_frame(frame_indices[-1])
            if not missing:
                return {frame_index: decoded[frame_index] for frame_index in frame_indices}

            # Register the read of the GOPs of the missing frames
            gops = sorted({self._source.gop_of_frame(f) for f in missing})
            reads = []
            for gop in gops:
                gop_reads = self._reads.setdefault((id(decoder), gop), _GopReads())
                gop_reads.count += 1
                gop_reads.frames.update(f for f in missing if self._source.gop_of_frame(f) == gop)
                reads.append(gop_reads)

        # Decode the GOPs one read at a time (locks acquired in GOP order: no deadlocks between reads of several GOPs)
        contended: Set[int] = set()
        acquired: List[threading.Lock] = []
        try:
            for gop, gop_reads in zip(gops, reads):
                if not gop_reads.lock.acquire(blocking=False):
                    contended.add(gop)
                    gop_reads.lock.acquire()
                acquired.append(gop_reads.lock)

            with self._lock:
                # (frames decoded by concurrent reads of the GOPs meanwhile)
                missing = self._lookup(decoder, missing, decoded)
                requested = set(missing)
                for gop, gop_reads in zip(gops, reads):
                    if not any(self._source.gop_of_frame(f) == gop for f in missing):
                        continue
                    cached = self._cached(decoder, gop) or {}
                    # (frames of the GOP requested by concurrent reads, decoded for them as well)
                    requested.update(f for f in gop_reads.frames if f not in cached)
                    # (sequential reads, and reads of a GOP decoded concurrently, decode the rest of the GOP at once)
                    sequential = previous_gop is not None and gop in (previous_gop, previous_gop + 1)
                    if self._max_cached_gops > 0 and (sequential or gop in contended):
                        requested.update(f for f in self._source.frames_of_gop(gop) if f not in cached)

            if missing:
                for clip in self._source.get_frame_clips(sorted(requested)):
                    frames = decoder.decode(clip)
                    _check_decoded(decoder, clip, frames)
                    with self._lock:
                        for frame_index, image in frames.items():
                            decoded.setdefault(frame_index, image)
                            if self._max_cached_gops > 0:
                                key = (id(decoder), self._source.gop_of_frame(frame_index))
                                entry = self._cache.get(key)
                                if entry is None or entry[0] is not decoder:
                                    entry = self._cache[key] = (decoder, {})
                                entry[1][frame_index] = image
                                self._cache.move_to_end(key)
                        while len(self._cache) > self._max_cached_gops:
                            self._cache.popitem(last=False)
        finally:
            for lock in reversed(acquired):
                lock.release()
            with self._lock:
                for gop, gop_reads in zip(gops, reads):
                    gop_reads.count -= 1
                    if gop_reads.count == 0:
                        del self._reads[(id(decoder), gop)]

        return {frame_index: decoded[frame_index] for frame_index in frame_indices}


class _GopReads:
    """The concurrent reads of a GOP (see :class:`VideoFrameCache`)"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: Set[int] = set()
        self.count = 0


def _check_decoded(decoder: VideoDecoder, clip: EncodedVideoClip, frames: Dict[int, DLPackArray]) -> None:
    """Raises RuntimeError if a decoder didn't return exactly the wanted frames of a clip"""
    if missing := clip.wanted - frames.keys():
        raise RuntimeError(
            f"Video decoder {type(decoder).__name__} is missing the wanted frames {sorted(missing)} of a clip"
        )
    if unexpected := frames.keys() - clip.wanted:
        raise RuntimeError(
            f"Video decoder {type(decoder).__name__} returned unexpected frames {sorted(unexpected)} of a clip"
        )
