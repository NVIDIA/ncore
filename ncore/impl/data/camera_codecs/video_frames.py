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
from ncore.impl.data.camera_codecs.support import ImageForm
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
    readers reopened per read, see :meth:`~ncore.data.v4.CameraSensorComponent.VideoStorageReader.set_video_frame_cache`),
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
        """The clips and GOP structure of a video by frame index (the video storage of a video camera component reader)"""

        def _clips(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

        async def _clips_async(self, frame_indices: Sequence[int]) -> List[EncodedVideoClip]: ...

        def _gop_of_frame_index(self, frame_index: int) -> int: ...

        def _frame_indices_of_gop(self, gop: int) -> Sequence[int]: ...

    class _FormDecoder:
        """A decoder decoding to one form: the cache's unit of decoders (its images, read history and decodes in flight
        are kept per decoder and form, so images of different forms of a frame never mix). One per decoder and form,
        held by the cache (see :meth:`VideoFrameCache._form_decoder`), so ``id()`` identifies them."""

        def __init__(self, decoder: VideoDecoder, form: ImageForm) -> None:
            self.decoder, self.form = decoder, form

        def __repr__(self) -> str:
            return repr(self.decoder)

        def decode_clip(self, clip: EncodedVideoClip) -> Sequence[DLPackArray]:
            return self.decoder.decode_clip(clip, form=self.form)

    class _GopImageCache:
        """The decoded images of the most recently used GOPs, per decoder.

        Entries keep a reference to their decoder: keyed by ``id(decoder)``, an entry must not match another decoder
        created later at the same address.
        """

        def __init__(self, capacity: int) -> None:
            self._capacity = capacity
            self._entries: collections.OrderedDict[
                Tuple[int, int], Tuple[VideoFrameCache._FormDecoder, Dict[int, DLPackArray]]
            ] = collections.OrderedDict()

        def images(self, decoder: VideoFrameCache._FormDecoder, gop: int) -> Dict[int, DLPackArray]:
            """Returns the cached images of a GOP by frame index (marking the GOP as recently used)"""
            key = (id(decoder), gop)
            entry = self._entries.get(key)
            if entry is None or entry[0] is not decoder:
                return {}
            self._entries.move_to_end(key)
            return entry[1]

        def insert(self, decoder: VideoFrameCache._FormDecoder, gop: int, frame_index: int, image: DLPackArray) -> None:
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
            self,
            source: VideoFrameCache._ClipSource,
            decoder: VideoFrameCache._FormDecoder,
            frame_indices: Sequence[int],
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
            gop_of = source._gop_of_frame_index
            return first == previous + 1 or (first > previous and gop_of(first) == gop_of(previous))

    class _Decode:
        """A decode in flight whose images will be cached: reads of its frames wait for it instead of decoding them too"""

        def __init__(self, decoder: VideoFrameCache._FormDecoder, frame_indices: Set[int], gops: Set[int]) -> None:
            self.keys = {(id(decoder), gop) for gop in gops}
            self.frame_indices = frame_indices
            self.done = threading.Event()

    class _PendingDecodes:
        """The decodes in flight whose images will be cached, by decoder and GOP (guarded by the cache's lock)"""

        def __init__(self, lock: threading.Lock) -> None:
            self._lock = lock
            self._decodes: Dict[Tuple[int, int], List[VideoFrameCache._Decode]] = {}

        def of_gop(self, decoder: VideoFrameCache._FormDecoder, gop: int) -> List[VideoFrameCache._Decode]:
            return self._decodes.get((id(decoder), gop), [])

        def register(
            self, decoder: VideoFrameCache._FormDecoder, frame_indices: Set[int], gops: Set[int]
        ) -> VideoFrameCache._Decode:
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
        # The decoders of the decoders and forms read with (see _form_decoder; as the read history, one per decoder and
        # form read with: decoders are long-lived, reused across reads)
        self._form_decoders: collections.OrderedDict[Tuple[int, ImageForm], VideoFrameCache._FormDecoder] = (
            collections.OrderedDict()
        )

    def _decode_images(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoDecoder, form: ImageForm
    ) -> Dict[int, DLPackArray]:
        """Returns the images of frames of the video of ``source`` (a reader of the cache's video) by frame index, in a
        form (shared with the cache: not to be modified in place)"""
        form_decoder = self._form_decoder(decoder, form)
        images, missing, plan, decode = self._start_read(source, frame_indices, form_decoder)
        with self._pending.in_flight(decode):
            for clip in source._clips(sorted(plan.frame_indices)):
                self._take(source, form_decoder, clip, form_decoder.decode_clip(clip), images, plan.caches)
        if plan.awaited:
            self._pending.wait_for(plan.awaited)
            for clip in source._clips(self._lookup_awaited(source, form_decoder, missing, images)):
                self._take(source, form_decoder, clip, form_decoder.decode_clip(clip), images, caches=False)
        return {frame_index: images[frame_index] for frame_index in frame_indices}

    async def _decode_images_async(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoDecoder, form: ImageForm
    ) -> Dict[int, DLPackArray]:
        """Asynchronous :meth:`_decode_images`: reads the clips asynchronously (their GOPs concurrently, exact byte
        ranges), decodes on worker threads"""
        form_decoder = self._form_decoder(decoder, form)
        images, missing, plan, decode = self._start_read(source, frame_indices, form_decoder)
        with self._pending.in_flight(decode):
            for clip in await source._clips_async(sorted(plan.frame_indices)):
                self._take(
                    source,
                    form_decoder,
                    clip,
                    await run_in_thread(form_decoder.decode_clip, clip),
                    images,
                    plan.caches,
                )
        if plan.awaited:
            # Waits on a thread: the decodes in flight may be of other threads, or of this loop's other reads
            await run_in_thread(self._pending.wait_for, plan.awaited)
            for clip in await source._clips_async(self._lookup_awaited(source, form_decoder, missing, images)):
                self._take(
                    source,
                    form_decoder,
                    clip,
                    await run_in_thread(form_decoder.decode_clip, clip),
                    images,
                    caches=False,
                )
        return {frame_index: images[frame_index] for frame_index in frame_indices}

    def _form_decoder(self, decoder: VideoDecoder, form: ImageForm) -> VideoFrameCache._FormDecoder:
        """The cache's decoder of a decoder and form (one per pair, kept with the cache: its ``id()`` keys the cache)"""
        if self._pid != os.getpid():
            self._reset()
        with self._lock:
            key = (id(decoder), ImageForm(form))
            form_decoder = self._form_decoders.pop(key, None)
            if form_decoder is None or form_decoder.decoder is not decoder:
                form_decoder = VideoFrameCache._FormDecoder(decoder, ImageForm(form))
            # The most recently used last; the least recently used beyond the history size forgotten (their cached
            # images age out of the GOP cache)
            self._form_decoders[key] = form_decoder
            if len(self._form_decoders) > VideoFrameCache._HISTORY_SIZE:
                self._form_decoders.popitem(last=False)
            return form_decoder

    def _start_read(
        self, source: VideoFrameCache._ClipSource, frame_indices: Sequence[int], decoder: VideoFrameCache._FormDecoder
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
                gops = {source._gop_of_frame_index(frame_index) for frame_index in plan.frame_indices}
                decode = self._pending.register(decoder, plan.frame_indices, gops)
        return images, missing, plan, decode

    def _lookup_awaited(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoFrameCache._FormDecoder,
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
        decoder: VideoFrameCache._FormDecoder,
        clip: EncodedVideoClip,
        decoded: Sequence[DLPackArray],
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
                    self._images.insert(decoder, source._gop_of_frame_index(frame_index), frame_index, image)

    def _lookup(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoFrameCache._FormDecoder,
        frame_indices: Sequence[int],
        images: Dict[int, DLPackArray],
    ) -> List[int]:
        """Collects the cached images of frames into ``images``, returning the frames not cached (holding the lock)"""
        missing = []
        for frame_index in frame_indices:
            cached = self._images.images(decoder, source._gop_of_frame_index(frame_index))
            if frame_index in cached:
                images[frame_index] = cached[frame_index]
            else:
                missing.append(frame_index)
        return missing

    def _plan(
        self,
        source: VideoFrameCache._ClipSource,
        decoder: VideoFrameCache._FormDecoder,
        frame_indices: Sequence[int],
        missing: List[int],
        sequential: bool,
    ) -> VideoFrameCache._DecodePlan:
        """Plans the decode of the missing frames of a read (holding the lock)"""
        gop_of = source._gop_of_frame_index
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
                for frame_index in source._frame_indices_of_gop(gop)
                if frame_index > frame_indices[-1] and frame_index not in cached and frame_index not in in_flight
            )
        return plan
