"""Fakes for the realtime speech prototype: a scriptable streaming TTS provider, a slow cloud recognizer and
a timestamping loopback transport. Synthetic PCM and text markers only; nothing touches a network."""

from __future__ import annotations

import asyncio
import math
import struct
import time
from dataclasses import dataclass, field

from matrix_caller.transport.loopback import LoopbackTransport, _LoopbackHandle

FRAME48 = 1920  # 20 ms at 48 kHz, PCM16 mono


def marker3(prefix: str, text: str) -> bytes:
    """A 48 kHz frame whose text survives the controller's 48k->16k box-filter decimation (each character is
    three identical samples), for recognizers behind the 16 kHz ``CloudFallbackSTT``."""
    samples = [ord(c) for c in (prefix + text)[:FRAME48 // 6] for _ in range(3)]
    samples += [0] * (FRAME48 // 2 - len(samples))
    return struct.pack(f"<{len(samples)}h", *samples)


def decode16(pcm: bytes) -> str:
    """Inverse of ``marker3`` after decimation to 16 kHz."""
    out = []
    for (value,) in struct.iter_unpack("<h", pcm[:len(pcm) // 2 * 2]):
        if value <= 0 or value > 0x7E:
            break
        out.append(chr(value))
    return "".join(out)


def seg_marker(text: str, size: int) -> bytes:
    raw = ("SEG:" + text).encode()[:size]
    raw = raw + b"\x00" * (size - len(raw))
    return raw if len(raw) % 2 == 0 else raw[:-1]


@dataclass
class Req:
    text: str
    started: float
    status: list[str] = field(default_factory=list)
    chunks: int = 0
    bytes: int = 0
    finished: bool = False
    closed_at: float | None = None
    first_chunk_at: float | None = None


class FakeStreamTTS:
    """Streams ``ms_per_char * len(text)`` ms of audio in ``chunk_ms`` chunks: the first after ``first_s``,
    then one every ``gap_s``. The first chunk of every request starts with a ``SEG:<text>`` marker so a
    phone can tell which segment it hears. Faults: ``fail_before`` (raise before any chunk), ``stall_at``
    (hang before chunk n of request ``stall_request``), ``odd_chunk`` (malformed first chunk),
    ``flood`` (never ends)."""

    def __init__(self, *, rate: int = 48_000, first_s: float = 0.0, gap_s: float = 0.0, chunk_ms: int = 100,
                 ms_per_char: float = 50.0, fail_before: bool = False, stall_request: int | None = None,
                 stall_at: int = 1, odd_chunk: bool = False, flood: bool = False, status=None,
                 fill: bytes = b"\x10\x00", first_s_per_char: float = 0.0) -> None:
        self.sample_rate = rate
        self.first_s, self.gap_s, self.chunk_ms, self.ms_per_char = first_s, gap_s, chunk_ms, ms_per_char
        self.fail_before, self.stall_request, self.stall_at = fail_before, stall_request, stall_at
        self.odd_chunk, self.flood = odd_chunk, flood
        self.status = status or (lambda: [])
        self.fill = fill
        self.first_s_per_char = first_s_per_char  # whole-buffer engines (eSpeak): time grows with the text
        self.requests: list[Req] = []
        self.open = 0
        self.max_open = 0

    @property
    def texts(self) -> list[str]:
        return [r.text for r in self.requests]

    def chunk_bytes(self) -> int:
        return self.sample_rate * 2 * self.chunk_ms // 1000

    async def synthesize(self, text: str):
        req = Req(text, time.monotonic(), list(self.status()))
        self.requests.append(req)
        self.open += 1
        self.max_open = max(self.max_open, self.open)
        try:
            if self.first_s or self.first_s_per_char:
                await asyncio.sleep(self.first_s + self.first_s_per_char * len(text))
            if self.fail_before:
                raise RuntimeError("synthetic provider failure")
            if self.odd_chunk:
                yield b"\x01"
                return
            size = self.chunk_bytes()
            total = math.inf if self.flood else max(2, int(len(text) * self.ms_per_char * self.sample_rate / 1000) * 2)
            i = 0
            while req.bytes < total:
                if i and self.gap_s:
                    await asyncio.sleep(self.gap_s)
                if self.stall_request == len(self.requests) - 1 and i == self.stall_at:
                    await asyncio.sleep(3600)
                n = int(min(size, total - req.bytes))
                body = seg_marker(text, n) if i == 0 else self.fill * (n // 2)
                if req.first_chunk_at is None:
                    req.first_chunk_at = time.monotonic()
                req.chunks += 1
                req.bytes += len(body)
                yield body
                i += 1
            req.finished = True
        finally:
            self.open -= 1
            req.closed_at = time.monotonic()


class SlowCloudSTT:
    """A cloud-like recognizer whose ``feed`` is a slow network send. Text marker frames become finals."""

    def __init__(self, *, rate: int = 48_000, feed_s: float = 0.0, block: bool = False, decode=None,
                 stall_first_s: float = 0.0) -> None:
        self.sample_rate = rate
        self.feed_s, self.block = feed_s, block
        self.stall_first_s = stall_first_s
        self.decode = decode or (lambda pcm: pcm.rstrip(b"\x00").decode(errors="replace"))
        self.fed: list[str] = []
        self.finals: asyncio.Queue[str | None] = asyncio.Queue()
        self.error: str | None = None
        self.closed = False
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def feed(self, pcm: bytes) -> None:
        if self.block:
            await asyncio.Event().wait()
        if self.stall_first_s:
            stall, self.stall_first_s = self.stall_first_s, 0.0
            await asyncio.sleep(stall)  # one uplink stall (e.g. a TCP retransmit)
        if self.feed_s:
            await asyncio.sleep(self.feed_s)
        text = self.decode(pcm)
        self.fed.append(text)
        if text.startswith("TXT:"):
            await self.finals.put(text[4:])

    async def next_final(self) -> str | None:
        return await self.finals.get()

    async def close(self) -> None:
        self.closed = True
        await self.finals.put(None)


class TimedHandle(_LoopbackHandle):
    """Loopback handle that timestamps every frame the phone hears and counts sends attempted after end.
    ``wedge_after``: once a frame starting with these bytes is sent, later sends block until ``unwedge`` is
    set (a stalled media uplink, e.g. a full SFU source queue)."""

    def __init__(self, wedge_after: bytes | None = None) -> None:
        super().__init__()
        self.wedge_after = wedge_after
        self.unwedge = asyncio.Event()
        self.wedged = False
        self.sent_at: list[float] = []
        self.attempted_after_end = 0
        self.ended_at: float | None = None
        self.end_detail = ""

    def emit(self, kind: str, detail: str = "") -> None:
        if not self.ended and kind in ("ended", "declined", "missed", "failed"):
            self.ended_at = time.monotonic()
            self.end_detail = f"{kind}:{detail}"
        super().emit(kind, detail)

    async def send_audio(self, frame: bytes) -> None:
        if self.ended:
            self.attempted_after_end += 1
            return
        if self.wedged:
            await self.unwedge.wait()
            if self.ended:
                return
        self.sent_at.append(time.monotonic())
        await super().send_audio(frame)
        if self.wedge_after is not None and frame.startswith(self.wedge_after):
            self.wedged = True


class TimedTransport(LoopbackTransport):
    def __init__(self, script, *, wedge_after: bytes | None = None) -> None:
        super().__init__(script)
        self.handles: list[TimedHandle] = []
        self.wedge_after = wedge_after

    async def place_call(self, user_id: str):
        handle = TimedHandle(self.wedge_after)
        self.placed.append(user_id)
        self.phones.append(handle.phone)
        self.handles.append(handle)
        handle.emit("ringing")
        handle.task = asyncio.create_task(self._script(handle.phone))
        return handle
