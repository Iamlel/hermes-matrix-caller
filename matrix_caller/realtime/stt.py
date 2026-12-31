"""Non-blocking, bounded, grant-gated feed for a post-auth *cloud* recognizer.

Today the controller's single audio router awaits ``stt.feed``. With a WebSocket recognizer that await is a
network send: a slow uplink stalls the router, delays barge-in detection (VAD runs after ``feed``) and can
fill the 16-frame ``audio_in`` queue, which fails the call. ``DecoupledRecognizer.feed`` only appends to a
queue bounded in milliseconds and returns; one sender task drains it. On overflow it drops the frame, sets
``error = "queue_overflow"``, and the existing ``CloudFallbackSTT`` (which checks ``primary.error`` before
every feed) moves the rest of the call to the local recognizer. Finals are bounded too (oldest dropped).

Frames are forwarded only while the scope's input gate is open (authorized and past the post-auth guard).
The controller already gates, so ``frames_dropped_unauthorized`` should read 0; it is defence in depth.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
from collections.abc import Callable

from ..speech.base import StreamingRecognizer
from .scope import RealtimeScope

logger = logging.getLogger(__name__)

__all__ = ["DecoupledRecognizer"]


class DecoupledRecognizer:
    def __init__(self, inner: StreamingRecognizer, *, scope: RealtimeScope, max_backlog_ms: int = 1000,
                 max_finals: int = 8) -> None:
        self._inner = inner
        self._scope = scope
        self.sample_rate = int(inner.sample_rate)
        self._max_backlog_bytes = self.sample_rate * 2 * max_backlog_ms // 1000
        self._backlog: collections.deque[bytes] = collections.deque()
        self._backlog_bytes = 0
        self._wake = asyncio.Event()
        self._finals: collections.deque[str | None] = collections.deque()
        self._max_finals = max_finals
        self._final_ready = asyncio.Event()
        self._sender: asyncio.Task[None] | None = None
        self._pump: asyncio.Task[None] | None = None
        self._generation = -1
        self._closed = False
        self._error: str | None = None
        self._on_partial: Callable[[str], None] | None = None

    def set_partial_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_partial = callback
        inner_cb = getattr(self._inner, "set_partial_callback", None)
        if callable(inner_cb):
            inner_cb(self._emit_partial if callback is not None else None)

    def _emit_partial(self, text: str) -> None:
        if not self._closed and self._on_partial is not None and self._scope.authorized(self._generation):
            with contextlib.suppress(Exception):
                self._on_partial(text)

    def __repr__(self) -> str:
        return f"DecoupledRecognizer(error={self.error!r})"

    @property
    def error(self) -> str | None:
        """Own fault, else the wrapped recognizer's (``CloudFallbackSTT`` reads this before every feed)."""
        inner = getattr(self._inner, "error", None)
        return self._error or (inner if isinstance(inner, str) and inner else None)

    async def start(self) -> None:
        if not self._scope.authorized():
            raise RuntimeError("realtime scope is not bound to an authenticated call")
        self._generation = self._scope.generation
        await self._inner.start()
        self._sender = asyncio.create_task(self._send())
        self._pump = asyncio.create_task(self._read())
        self._scope.track(self._sender)  # type: ignore[arg-type]
        self._scope.track(self._pump)  # type: ignore[arg-type]

    async def feed(self, pcm: bytes) -> None:
        """Never awaits the network."""
        m = self._scope.metrics
        if self._closed or self.error:
            return
        if not self._scope.input_open(self._generation):
            m.frames_dropped_unauthorized += 1
            return
        if self._backlog_bytes + len(pcm) > self._max_backlog_bytes:
            m.frames_dropped_overflow += 1
            m.stt_faults += 1
            self._error = "queue_overflow"
            self._backlog.clear()
            self._backlog_bytes = 0
            logger.info("rtc_realtime stage=stt outcome=fault reason=queue_overflow")
            return
        self._backlog.append(pcm)
        self._backlog_bytes += len(pcm)
        m.max_send_backlog_ms = max(m.max_send_backlog_ms, self._backlog_bytes / (self.sample_rate * 2) * 1000)
        self._wake.set()

    async def _send(self) -> None:
        m = self._scope.metrics
        while not self._closed:
            if not self._backlog:
                self._wake.clear()
                await self._wake.wait()
                continue
            pcm = self._backlog.popleft()
            self._backlog_bytes -= len(pcm)
            if not self._scope.authorized(self._generation):
                m.frames_dropped_unauthorized += 1
                continue
            try:
                await self._inner.feed(pcm)
            except asyncio.CancelledError:
                raise
            except Exception:
                m.stt_faults += 1
                self._error = self._error or "cloud_error"
                return
            m.frames_forwarded += 1

    async def _read(self) -> None:
        m = self._scope.metrics
        try:
            while True:
                text = await self._inner.next_final()
                if len(self._finals) >= self._max_finals:
                    self._finals.popleft()
                    m.finals_dropped_overflow += 1
                self._finals.append(text)
                self._final_ready.set()
                if text is None:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            self._error = self._error or "cloud_error"
            self._finals.append(None)
            self._final_ready.set()

    async def next_final(self) -> str | None:
        while not self._finals:
            if self._closed:
                return None
            self._final_ready.clear()
            await self._final_ready.wait()
        return self._finals.popleft()

    async def close(self) -> None:
        self._closed = True
        self._wake.set()
        self._final_ready.set()
        for task in (self._sender, self._pump):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._sender, self._pump):
            if task is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        with contextlib.suppress(Exception):
            await self._inner.close()
