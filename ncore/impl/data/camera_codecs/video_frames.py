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

"""The GOP-wise decoding and caching of the images of video frames"""

from __future__ import annotations

import collections
import os
import threading

from typing import Dict, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder
from ncore.impl.data.types import DLPackArray


#: The default number of GOPs whose decoded images are cached per video and decoder
_CACHED_GOPS = 2


class _ClipSource(Protocol):
    """The clips and GOP structure of a video (a video camera component reader)"""

    def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

    def _gop_of_frame(self, frame_index: int) -> int: ...

    def _frames_of_gop(self, gop: int) -> Sequence[int]: ...


class _GopReads:
    """The concurrent reads of a GOP: the lock serializing its decoding, and the frames they requested"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: Set[int] = set()
        self.count = 0


class VideoFrameCache:
    """Decodes the images of video frames GOP-wise, caching the images of the last ``cached_gops`` GOPs per decoder (0:
    no caching).

    Sequential reads (the GOP of the previous read, or the next one) decode the rest of their GOP at once, so that each
    GOP is decoded once; random reads decode the requested frames only. Concurrent reads of a GOP wait for its decode
    instead of decoding it again. Forked processes start with an empty cache.
    """

    def __init__(self, source: _ClipSource, cached_gops: int = _CACHED_GOPS) -> None:
        self._source = source
        self._cached_gops = cached_gops
        self._reset()

    def _reset(self) -> None:
        # (forked processes inherit the state of the parent, including locks held by its threads)
        self._pid = os.getpid()
        # (decoder id, GOP) -> (decoder, images by frame index), least recently used first (the entries reference
        # their decoder, so that its id isn't reused by another decoder while cached)
        self._cache: "collections.OrderedDict[Tuple[int, int], Tuple[VideoDecoder, Dict[int, DLPackArray]]]" = (
            collections.OrderedDict()
        )
        self._previous_gop: Dict[int, int] = {}
        self._reads: Dict[Tuple[int, int], _GopReads] = {}
        self._lock = threading.Lock()

    def _cached(self, decoder: VideoDecoder, gop: int) -> Optional[Dict[int, DLPackArray]]:
        entry = self._cache.get((id(decoder), gop))
        if entry is None or entry[0] is not decoder:
            return None
        self._cache.move_to_end((id(decoder), gop))
        return entry[1]

    def _lookup(self, decoder: VideoDecoder, frames: Sequence[int], decoded: Dict[int, DLPackArray]) -> List[int]:
        """Collects cached images into ``decoded``, returning the frames not cached (call holding the lock)"""
        missing = []
        for frame in frames:
            images = self._cached(decoder, self._source._gop_of_frame(frame))
            if images is not None and frame in images:
                decoded[frame] = images[frame]
            else:
                missing.append(frame)
        return missing

    def decode_images(self, frame_indices: Sequence[int], decoder: VideoDecoder) -> Dict[int, DLPackArray]:
        """Returns the images of frames by frame index (shared with the cache: not to be modified in place)"""
        if self._pid != os.getpid():
            self._reset()
        gop_of = self._source._gop_of_frame
        decoded: Dict[int, DLPackArray] = {}
        with self._lock:
            missing = self._lookup(decoder, frame_indices, decoded)
            previous_gop = self._previous_gop.get(id(decoder))
            if frame_indices:
                self._previous_gop[id(decoder)] = gop_of(frame_indices[-1])
            if not missing:
                return {frame: decoded[frame] for frame in frame_indices}
            gops = sorted({gop_of(frame) for frame in missing})
            reads = []
            for gop in gops:
                gop_reads = self._reads.setdefault((id(decoder), gop), _GopReads())
                gop_reads.count += 1
                gop_reads.frames.update(frame for frame in missing if gop_of(frame) == gop)
                reads.append(gop_reads)

        # (GOPs are decoded one read at a time; locks acquired in GOP order can't deadlock)
        contended: Set[int] = set()
        acquired: List[threading.Lock] = []
        try:
            for gop, gop_reads in zip(gops, reads):
                if not gop_reads.lock.acquire(blocking=False):
                    contended.add(gop)
                    gop_reads.lock.acquire()
                acquired.append(gop_reads.lock)
            with self._lock:
                # (images decoded meanwhile by concurrent reads)
                missing = self._lookup(decoder, missing, decoded)
                requested = set(missing)
                for gop, gop_reads in zip(gops, reads):
                    if not any(gop_of(frame) == gop for frame in missing):
                        continue
                    cached = self._cached(decoder, gop) or {}
                    # (the frames concurrent reads requested; sequential / contended reads decode the whole GOP)
                    requested.update(frame for frame in gop_reads.frames if frame not in cached)
                    sequential = previous_gop is not None and gop in (previous_gop, previous_gop + 1)
                    if self._cached_gops and (sequential or gop in contended):
                        requested.update(frame for frame in self._source._frames_of_gop(gop) if frame not in cached)
            if missing:
                for clip in self._source.get_encoded_video_clips(sorted(requested)):
                    images = decoder.decode_clip(clip)
                    if len(images) != len(clip.wanted_frame_indices):
                        raise RuntimeError(
                            f"The video decoder {decoder!r} returned {len(images)} images for "
                            f"{len(clip.wanted_frame_indices)} wanted frames"
                        )
                    with self._lock:
                        for frame, image in zip(clip.wanted_frame_indices, images):
                            if isinstance(image, np.ndarray):
                                image.flags.writeable = False  # (shared by reads)
                            decoded.setdefault(frame, image)
                            key = (id(decoder), gop_of(frame))
                            entry = self._cache.get(key)
                            if entry is None or entry[0] is not decoder:
                                entry = self._cache[key] = (decoder, {})
                            entry[1][frame] = image
                            self._cache.move_to_end(key)
                        while len(self._cache) > self._cached_gops:
                            self._cache.popitem(last=False)
        finally:
            for lock in reversed(acquired):
                lock.release()
            with self._lock:
                for gop, gop_reads in zip(gops, reads):
                    gop_reads.count -= 1
                    if not gop_reads.count:
                        del self._reads[(id(decoder), gop)]
        return {frame: decoded[frame] for frame in frame_indices}
