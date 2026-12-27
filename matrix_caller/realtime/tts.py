"""Streaming, interruptible post-auth synthesis behind the existing ``Synthesizer`` protocol.

``GuardedSynthesizer`` still guards the *whole* Hermes reply first and hands this class only the verdict text
(the reply, or the redirect line). This class then:

* splits that already-guarded text into sentence-sized segments (a short first one), so the first audio
  depends on one short request instead of the whole reply;
* runs one producer task that requests segments in order, one at a time, and streams provider chunks into
  a queue bounded in milliseconds of audio (back-pressure: the producer stops requesting while playback is
  ``max_ahead_ms`` behind, so a provider faster than real time cannot flood memory);
* yields chunks to the controller's existing per-frame playback loop as they arrive (no whole-reply buffer);
* on a fault or timeout *before any audio of the reply*, re-speaks it through the local fallback and stays
  on the fallback for the rest of the call; on a fault *after* audio played, stops and raises
  ``SpeechTruncated`` (no replay; the controller records the heard prefix as interrupted);
* on ``aclose()`` (barge-in, hangup, revoke) or scope release, cancels the producer, which closes the
  provider stream, and records the cancel-to-silence time.

No text is logged, and no provider request starts unless the scope is authorized for this call.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from ..audio import resample
from ..policy import REDIRECT_TEXT, InfoPolicy
from ..speech.base import SpeechTruncated, Synthesizer
from .scope import RealtimeScope

logger = logging.getLogger(__name__)

__all__ = ["StreamBounds", "StreamingSynthesizer", "split_segments"]


@dataclass(frozen=True)
class StreamBounds:
    first_segment_chars: int = 120
    segment_chars: int = 240
    min_segment_chars: int = 24
    max_text_chars: int = 4000          # same cap as the local eSpeak path
    piece_ms: int = 100                 # queue granularity
    max_ahead_ms: int = 2000            # synthesized audio allowed to wait for playback
    first_audio_timeout_s: float = 3.0  # per segment: request -> first chunk
    chunk_gap_timeout_s: float = 2.0    # per segment: stall between chunks
    max_chunk_bytes: int = 4_000_000    # whole-buffer engines (eSpeak) return a whole segment as one chunk
    max_reply_ms: int = 120_000
    release_timeout_s: float = 1.0


_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\s*\n+\s*")


def _cut(seg: str, cap: int) -> int:
    for sep in (", ", " "):
        at = seg.rfind(sep, 0, cap + 1)
        if at > cap // 3:
            return at + len(sep)
    return cap


def split_segments(text: str, bounds: StreamBounds = StreamBounds()) -> list[str]:
    """Sentence-sized segments of ``text``. Joining them with single spaces yields ``text`` with its
    whitespace runs collapsed: nothing is added, dropped or reordered."""
    parts = [p.strip() for p in _BOUNDARY.split(text) if p and p.strip()]
    merged: list[str] = []
    buf = ""
    for part in parts:
        buf = f"{buf} {part}" if buf else part
        if len(buf) >= bounds.min_segment_chars:
            merged.append(buf)
            buf = ""
    if buf:
        if merged and len(merged[-1]) + 1 + len(buf) <= bounds.segment_chars:
            merged[-1] = f"{merged[-1]} {buf}"
        else:
            merged.append(buf)
    out: list[str] = []
    for seg in merged:
        seg = " ".join(seg.split())
        cap = bounds.first_segment_chars if not out else bounds.segment_chars
        while len(seg) > cap:
            at = _cut(seg, cap)
            head, seg = seg[:at].strip(), seg[at:].strip()
            if head:
                out.append(head)
            cap = bounds.segment_chars
        if seg:
            out.append(seg)
    return out


def _prefix_len(text: str, nonspace: int) -> int:
    """Length of the shortest prefix of ``text`` holding ``nonspace`` non-whitespace characters."""
    if nonspace <= 0:
        return 0
    seen = 0
    for i, ch in enumerate(text):
        if not ch.isspace():
            seen += 1
            if seen >= nonspace:
                return i + 1
    return len(text)


@dataclass(frozen=True)
class _SegDone:
    nonspace: int


class _End:
    pass


class _Trunc:
    pass


class _Stopped:
    pass


_END, _TRUNC, _STOPPED = _End(), _Trunc(), _Stopped()


class _Fault(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _reason(exc: BaseException) -> str:
    if isinstance(exc, _Fault):
        return exc.reason
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "provider_error"


class StreamingSynthesizer:
    def __init__(self, primary: Synthesizer, *, scope: RealtimeScope, fallback: Synthesizer | None = None,
                 info: InfoPolicy | None = None, bounds: StreamBounds = StreamBounds()) -> None:
        self._primary = primary
        self._fallback = fallback
        self._scope = scope
        self._info = info
        self.bounds = bounds
        self.sample_rate = int(primary.sample_rate)
        self._degraded_generation = -1

    def __repr__(self) -> str:
        return "StreamingSynthesizer()"

    def degraded(self) -> bool:
        return self._degraded_generation == self._scope.generation

    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        return self._stream(text)

    def _guard_ok(self, text: str) -> bool:
        """Defence in depth: only the verdict text of ``GuardedSynthesizer`` may be spoken."""
        if self._info is None or text == REDIRECT_TEXT:
            return True
        verdict = self._info.speakable(text)
        return verdict.speak and verdict.text == text

    async def _stream(self, text: str) -> AsyncIterator[bytes]:
        scope, b = self._scope, self.bounds
        gen = scope.generation
        m = scope.metrics
        if not isinstance(text, str) or not text.strip():
            return
        if not scope.authorized(gen):
            m.refused_unauthorized += 1
            return
        if not self._guard_ok(text):
            m.guard_mismatches += 1
            logger.warning("rtc_realtime stage=tts outcome=guard_mismatch")
            return
        text = text[:b.max_text_chars]
        segments = split_segments(text, b)
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=max(1, b.max_ahead_ms // b.piece_ms))
        began = time.monotonic()
        producer = asyncio.create_task(self._produce(segments, queue, gen))
        scope.track(producer)
        yielded = False
        nonspace = 0
        try:
            while True:
                item = await self._next(queue, producer)
                if item is _END:
                    return
                if item is _STOPPED:  # producer cancelled (release/revoke) without finishing the reply
                    if yielded:
                        m.truncations += 1
                        raise SpeechTruncated(_prefix_len(text, nonspace))
                    return
                if item is _TRUNC:
                    m.truncations += 1
                    raise SpeechTruncated(_prefix_len(text, nonspace))
                if isinstance(item, _SegDone):
                    nonspace += item.nonspace
                    continue
                assert isinstance(item, bytes)
                if not scope.authorized(gen):
                    if yielded:
                        m.truncations += 1
                        raise SpeechTruncated(_prefix_len(text, nonspace))
                    return
                if not yielded:
                    yielded = True
                    m.tts_first_audio_ms.append((time.monotonic() - began) * 1000)
                yield item
        finally:
            if not producer.done():
                closing = time.monotonic()
                producer.cancel()
                await asyncio.wait({producer}, timeout=b.release_timeout_s)
                m.cancel_to_silence_ms.append((time.monotonic() - closing) * 1000)

    @staticmethod
    async def _next(queue: asyncio.Queue[object], producer: asyncio.Task[None]) -> object:
        if not queue.empty():
            return queue.get_nowait()
        if producer.done():
            return _STOPPED
        getter = asyncio.ensure_future(queue.get())
        try:
            await asyncio.wait({getter, producer}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not getter.done():
                getter.cancel()
        if getter.done() and not getter.cancelled():
            return getter.result()
        return queue.get_nowait() if not queue.empty() else _STOPPED

    async def _produce(self, segments: list[str], queue: asyncio.Queue[object], gen: int) -> None:
        scope, b = self._scope, self.bounds
        m = scope.metrics
        piece = max(2, (self.sample_rate * 2 * b.piece_ms // 1000) // 2 * 2)
        max_bytes = self.sample_rate * 2 * b.max_reply_ms // 1000
        state = {"produced": False, "bytes": 0}
        i = 0
        while True:
            fallback_now = self._fallback is not None and self.degraded()
            engine = self._fallback if fallback_now else self._primary
            assert engine is not None
            try:
                while i < len(segments):
                    await self._segment(engine, segments[i], queue, gen, piece, max_bytes, state)
                    await queue.put(_SegDone(sum(not c.isspace() for c in segments[i])))
                    i += 1
                await queue.put(_END)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reason = _reason(exc)
                if (not state["produced"] and not fallback_now and self._fallback is not None
                        and scope.authorized(gen)):
                    self._degraded_generation = gen
                    m.fallbacks += 1
                    logger.info("rtc_realtime stage=tts outcome=local_fallback reason=%s", reason)
                    continue  # nothing was heard: speak the remaining text on the fallback
                logger.info("rtc_realtime stage=tts outcome=truncated reason=%s", reason)
                if self._fallback is not None:
                    self._degraded_generation = gen  # sticky: the rest of this call uses the fallback
                await queue.put(_TRUNC)
                return

    async def _segment(self, engine: Synthesizer, seg: str, queue: asyncio.Queue[object], gen: int, piece: int,
                       max_bytes: int, state: dict[str, int | bool]) -> None:
        scope, b = self._scope, self.bounds
        m = scope.metrics
        if not scope.authorized(gen):
            raise asyncio.CancelledError
        rate_in = int(engine.sample_rate)
        m.tts_requests += 1
        stream = engine.synthesize(seg)
        got = False
        try:
            while True:
                try:
                    async with asyncio.timeout(b.chunk_gap_timeout_s if got else b.first_audio_timeout_s):
                        chunk = await anext(stream)  # type: ignore[call-overload]
                except StopAsyncIteration:
                    break
                if not isinstance(chunk, (bytes, bytearray)) or len(chunk) % 2 or len(chunk) > b.max_chunk_bytes:
                    raise _Fault("protocol")
                if not chunk:
                    continue
                pcm = bytes(chunk) if rate_in == self.sample_rate else resample(bytes(chunk), rate_in,
                                                                                  self.sample_rate)
                got = True
                state["bytes"] = int(state["bytes"]) + len(pcm)
                if int(state["bytes"]) > max_bytes:
                    raise _Fault("overflow")
                for k in range(0, len(pcm), piece):
                    if not scope.authorized(gen):
                        raise asyncio.CancelledError
                    await queue.put(pcm[k:k + piece])
                    state["produced"] = True
                    m.max_ahead_ms = max(m.max_ahead_ms, float(queue.qsize() * b.piece_ms))
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await asyncio.wait_for(aclose(), b.release_timeout_s)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
        if not got:
            raise _Fault("no_audio")
