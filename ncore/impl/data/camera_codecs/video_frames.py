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
import contextlib
import enum
import os
import threading

from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Protocol, Sequence, Set, Tuple

import numpy as np

from ncore.impl.common.async_util import run_in_thread
from ncore.impl.data.camera_codecs.video import EncodedVideoClip, VideoDecoder
from ncore.impl.data.types import DLPackArray


class VideoFrameCache:
    """The cache of decoded images of a video camera reader (see :ref:`video_cameras`), configured by its
    :class:`Parameters`.

    Reads continuing the previous read of their thread and decoder (the next frame, or a later frame of the same GOP)
    are sequential: they also decode the rest of the GOP of their last frame, and cache. Other reads are random: they
    decode the requested frames only, and cache them in :attr:`Parameters.Mode.ALWAYS` mode.

    Reads wait for decodes in flight of their frames whose images will be cached; other decodes run concurrently,
    also of frames of the same GOP. No lock is held while decoding or reading clips. Forked processes start with an
    empty cache.

    Readers of video cameras create their cache; a cache can be assigned to other readers of the same video (e.g.,
    readers reopened per read, see :meth:`~ncore.data.v4.VideoCameraSensorComponent.Reader.set_video_frame_cache`),
    which then share it. A cache is bound to the video of the first reader it is assigned to (by the digest of its video
    data), and can't be assigned to readers of other videos.

    Args:
        parameters: The parameters of the cache (None: the default parameters)
    """

    @dataclass(frozen=True)
    class Parameters:
        """Parameters of the cache of decoded images of a video camera, per decoder"""

        class Mode(str, enum.Enum):
            """Which reads cache the images they decode"""

            #: Sequential reads only (detected per read and thread), which also decode the rest of their GOP
            AUTO = "auto"
            #: All reads (sequential reads also decode the rest of their GOP)
            ALWAYS = "always"

        #: The capacity of the cache in GOPs (0: no caching)
        gops: int = 2
        #: Which reads cache the images they decode
        mode: VideoFrameCache.Parameters.Mode = Mode.AUTO

        def __post_init__(self) -> None:
            if self.gops < 0:
                raise ValueError(f"The capacity of video caches can't be negative, got {self.gops} GOPs")

    #: The number of threads whose previous read is remembered per decoder (reads of older threads look random)
    _HISTORY_SIZE = 1024

    class _ClipSource(Protocol):
        """The clips and GOP structure of a video (a video camera component reader)"""

        def get_encoded_video_clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

        async def get_encoded_video_clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

        def gop_of_frame(self, frame_index: int) -> int: ...

        def frames_of_gop(self, gop: int) -> Sequence[int]: ...

    class _GopImageCache:
        """The decoded images of the most recently used GOPs, per decoder.

        Entries keep a reference to their decoder: keyed by ``id(decoder)``, an entry must not match another decoder
        created later at the same address.
        """

        def __init__(self, capacity: int) -> None:
            self._capacity = capacity
            self._entries: collections.OrderedDict[Tuple[int, int], Tuple[VideoDecoder, Dict[int, DLPackArray]]] = (
                collections.OrderedDict()
            )

        def images(self, decoder: VideoDecoder, gop: int) -> Dict[int, DLPackArray]:
            """Returns the cached images of a GOP by frame index (marking the GOP as recently used)"""
            key = (id(decoder), gop)
            entry = self._entries.get(key)
            if entry is None or entry[0] is not decoder:
                return {}
            self._entries.move_to_end(key)
            return entry[1]

        def insert(self, decoder: VideoDecoder, gop: int, frame_index: int, image: DLPackArray) -> None:
            """Caches an image, evicting the least recently used GOPs beyond the capacity"""
            key = (id(decoder), gop)
            entry = self._entries.get(key)
            if entry is None or entry[0] is not decoder:
                entry = self._entries[key] = (decoder, {})
            entry[1][frame_index] = image
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    class _ReadHistory:
        """The last frame of the previous read of each thread and decoder.

        A read is sequential if its first frame is the frame following the last frame of the previous read of its thread
        and decoder, or a later frame of the same GOP. Other reads (backwards, jumps to other GOPs, the first read of a
        thread) are random.
        """

        def __init__(self) -> None:
            self._last_frames: collections.OrderedDict[Tuple[int, int], int] = collections.OrderedDict()

        def record(
            self, source: VideoFrameCache._ClipSource, decoder: VideoDecoder, frame_indices: Sequence[int]
        ) -> bool:
            """Records a read of the current thread, returning whether it is sequential"""
            key = (id(decoder), threading.get_ident())
            previous = self._last_frames.pop(key, None)
            self._last_frames[key] = frame_indices[-1]
            if len(self._last_frames) > VideoFrameCache._HISTORY_SIZE:
                self._last_frames.popitem(last=False)
            if previous is None:
                return False
            first = frame_indices[0]
            gop_of = source.gop_of_frame
            return first == previous + 1 or (first > previous and gop_of(first) == gop_of(previous))

    class _Decode:
        """A decode in flight whose images will be cached: reads of its frames wait for it instead of decoding them too"""

        def __init__(self, decoder: VideoDecoder, frame_indices: Set[int], gops: Set[int]) -> None:
            self.keys = {(id(decoder), gop) for gop in gops}
            self.frame_indices = frame_indices
            self.done = threading.Event()

    class _PendingDecodes:
        """The decodes in flight whose images will be cached, by decoder and GOP (guarded by the cache's lock)"""

        def __init__(self, lock: threading.Lock) -> None:
            self._lock = lock
            self._decodes: Dict[Tuple[int, int], List[VideoFrameCache._Decode]] = {}

        def of_gop(self, decoder: VideoDecoder, gop: int) -> List[VideoFrameCache._Decode]:
            return self._decodes.get((id(decoder), gop), [])

        def register(self, decoder: VideoDecoder, frame_indices: Set[int], gops: Set[int]) -> VideoFrameCache._Decode:
            """Registers a decode (holding the lock: together with the plan that made it)"""
            decode = VideoFrameCache._Decode(decoder, frame_indices, gops)
            for key in decode.keys:
                self._decodes.setdefault(key, []).append(decode)
            return decode

        @contextlib.contextmanager
        def in_flight(self, decode: Optional[VideoFrameCache._Decode]) -> Generator[None, None, None]:
            """Keeps a registered decode in flight for the ``with`` block, then unregisters it (also if it failed) and
            wakes up the reads waiting for it"""
            try:
                yield
            finally:
                if decode is not None:
                    with self._lock:
                        for key in decode.keys:
                            self._decodes[key].remove(decode)
                            if not self._decodes[key]:
                                del self._decodes[key]
                    decode.done.set()

        @staticmethod
        def wait_for(decodes: List[VideoFrameCache._Decode]) -> None:
            for decode in decodes:
                decode.done.wait()

    @dataclass
    class _DecodePlan:
        """What a read decodes: its own frames (and whether it caches them), and the decodes of other reads it waits for"""

        #: The frames this read decodes (also the rest of the GOP of sequential reads that cache)
        frame_indices: Set[int] = field(default_factory=set)
        #: Whether this read caches the images it decodes
        caches: bool = False
        #: Decodes of other reads (in flight) of frames of this read
        awaited: List[VideoFrameCache._Decode] = field(default_factory=list)

    def __init__(self, parameters: Optional[VideoFrameCache.Parameters] = None) -> None:
        self._parameters = parameters or VideoFrameCache.Parameters()
        # The digest of the video data of the cache's video (None: not bound yet)
        self._video_identity: Optional[str] = None
        self._reset()

    @property
    def parameters(self) -> VideoFrameCache.Parameters:
        """Returns the parameters of the cache"""
        return self._parameters

    def _bind(self, video_identity: str) -> None:
        """Binds the cache to a video by the digest of its video data (once); raises ValueError for other videos"""
        if self._pid != os.getpid():
            self._reset()
        with self._lock:
            if self._video_identity is None:
                self._video_identity = video_identity
            elif self._video_identity != video_identity:
                raise ValueError(
                    "The video frame cache holds images of another video: assign it to readers of its video"
                )

    def _reset(self) -> None:
        # Forked processes inherit the state of their parent, including locks held by its other threads
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._images = VideoFrameCache._GopImageCache(self._parameters.gops)
        self._history = VideoFrameCache._ReadHistory()
        self._pending = VideoFrameCache._PendingDecodes(self._lock)

    def _decode_images(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoDecoder
    ) -> Dict[int, DLPackArray]:
        """Returns the images of frames of the video of ``source`` (a reader of the cache's video) by frame index
        (shared with the cache: not to be modified in place)"""
        images, missing, plan, decode = self._start_read(source, frame_indices, decoder)
        with self._pending.in_flight(decode):
            for clip in source.get_encoded_video_clips(sorted(plan.frame_indices)):
                self._take(source, decoder, clip, decoder.decode_clip(clip), images, plan.caches)
        if plan.awaited:
            self._pending.wait_for(plan.awaited)
            for clip in source.get_encoded_video_clips(self._lookup_awaited(source, decoder, missing, images)):
                self._take(source, decoder, clip, decoder.decode_clip(clip), images, caches=False)
        return {frame_index: images[frame_index] for frame_index in frame_indices}

    async def _decode_images_async(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoDecoder
    ) -> Dict[int, DLPackArray]:
        """Asynchronous :meth:`_decode_images`: reads the clips asynchronously (their GOPs concurrently, exact byte
        ranges), decodes on worker threads"""
        images, missing, plan, decode = self._start_read(source, frame_indices, decoder)
        with self._pending.in_flight(decode):
            for clip in await source.get_encoded_video_clips_async(sorted(plan.frame_indices)):
                self._take(source, decoder, clip, await run_in_thread(decoder.decode_clip, clip), images, plan.caches)
        if plan.awaited:
            # Waits on a thread: the decodes in flight may be of other threads, or of this loop's other reads
            await run_in_thread(self._pending.wait_for, plan.awaited)
            for clip in await source.get_encoded_video_clips_async(
                self._lookup_awaited(source, decoder, missing, images)
            ):
                self._take(source, decoder, clip, await run_in_thread(decoder.decode_clip, clip), images, caches=False)
        return {frame_index: images[frame_index] for frame_index in frame_indices}

    def _start_read(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoDecoder
    ) -> Tuple[Dict[int, DLPackArray], List[int], VideoFrameCache._DecodePlan, Optional[VideoFrameCache._Decode]]:
        """Starts a read: its cached images, the frames not cached, the plan of its decode, and its registration as
        decode in flight (if it caches)"""
        if self._pid != os.getpid():
            self._reset()
        images: Dict[int, DLPackArray] = {}
        if not frame_indices:
            return images, [], VideoFrameCache._DecodePlan(), None
        with self._lock:
            missing = self._lookup(source, decoder, frame_indices, images)
            sequential = self._history.record(source, decoder, frame_indices)
            plan = self._plan(source, decoder, frame_indices, missing, sequential)
            # Registered with the plan, under the same lock: reads planning next wait for these frames
            decode = None
            if plan.caches and plan.frame_indices:
                gops = {source.gop_of_frame(frame_index) for frame_index in plan.frame_indices}
                decode = self._pending.register(decoder, plan.frame_indices, gops)
        return images, missing, plan, decode

    def _lookup_awaited(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoDecoder,
        missing: List[int],
        images: Dict[int, DLPackArray],
    ) -> List[int]:
        """Collects the images other reads decoded for this read (cached once they are done), returning the frames to
        decode here (failed decodes, or evicted meanwhile)"""
        with self._lock:
            still_missing = self._lookup(source, decoder, [frame for frame in missing if frame not in images], images)
        return sorted(set(still_missing))

    def _take(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoDecoder,
        clip: EncodedVideoClip,
        decoded: List[DLPackArray],
        images: Dict[int, DLPackArray],
        caches: bool,
    ) -> None:
        """Collects the decoded images of a clip into ``images`` (read-only: reads share them), and caches them"""
        if len(decoded) != len(clip.wanted_frame_indices):
            raise RuntimeError(
                f"The video decoder {decoder!r} returned {len(decoded)} images for "
                f"{len(clip.wanted_frame_indices)} wanted frames"
            )
        for frame_index, image in zip(clip.wanted_frame_indices, decoded):
            if isinstance(image, np.ndarray):
                image.flags.writeable = False
            images[frame_index] = image
            if caches:
                with self._lock:
                    self._images.insert(decoder, source.gop_of_frame(frame_index), frame_index, image)

    def _lookup(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoDecoder,
        frame_indices: Sequence[int],
        images: Dict[int, DLPackArray],
    ) -> List[int]:
        """Collects the cached images of frames into ``images``, returning the frames not cached (holding the lock)"""
        missing = []
        for frame_index in frame_indices:
            cached = self._images.images(decoder, source.gop_of_frame(frame_index))
            if frame_index in cached:
                images[frame_index] = cached[frame_index]
            else:
                missing.append(frame_index)
        return missing

    def _plan(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoDecoder,
        frame_indices: Sequence[int],
        missing: List[int],
        sequential: bool,
    ) -> VideoFrameCache._DecodePlan:
        """Plans the decode of the missing frames of a read (holding the lock)"""
        gop_of = source.gop_of_frame
        always = self._parameters.mode is VideoFrameCache.Parameters.Mode.ALWAYS
        plan = VideoFrameCache._DecodePlan(caches=self._parameters.gops > 0 and (sequential or always))
        for frame_index in set(missing):
            in_flight = next(
                (
                    decode
                    for decode in self._pending.of_gop(decoder, gop_of(frame_index))
                    if frame_index in decode.frame_indices
                ),
                None,
            )
            if in_flight is None:
                plan.frame_indices.add(frame_index)
            elif in_flight not in plan.awaited:
                plan.awaited.append(in_flight)
        if plan.caches and sequential:
            # Sequential reads decode the rest of their GOP now: the next reads of the thread are likely its frames,
            # and decoding them later would decode the GOP from its start again
            gop = gop_of(frame_indices[-1])
            cached = self._images.images(decoder, gop)
            in_flight = {frame for decode in self._pending.of_gop(decoder, gop) for frame in decode.frame_indices}
            plan.frame_indices.update(
                frame_index
                for frame_index in source.frames_of_gop(gop)
                if frame_index > frame_indices[-1] and frame_index not in cached and frame_index not in in_flight
            )
        return plan
