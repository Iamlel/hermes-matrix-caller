"""Call transport contract: private calls with 48 kHz mono PCM16 20 ms frames in both directions."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Protocol

__all__ = ["TRANSPORT_RATE", "CallEvent", "CallHandle", "CallTransport"]

TRANSPORT_RATE = 48000


@dataclass(frozen=True)
class CallEvent:
    kind: str  # ringing | answered | declined | missed | ended | failed
    detail: str = ""


@dataclass(frozen=True)
class InputFrame:
    pcm: bytes
    received_at: float


class CallHandle:
    """One placed call. ``connection_id`` is unique per call attempt and binds the auth grant."""

    def __init__(self, connection_id: str) -> None:
        self.connection_id = connection_id
        self.events: asyncio.Queue[CallEvent] = asyncio.Queue()
        self.audio_in: asyncio.Queue[InputFrame] = asyncio.Queue(maxsize=16)
        # A transport that rings first may extend the controller's answer window to its own bound: wall-clock
        # seconds (``time.time``, the controller's production clock), ring lifetime plus media setup.
        # ``None`` keeps the controller's window.
        self.answer_deadline: float | None = None
        self._ended = False
        self.end_kind: str = ""
        self.end_reason: str = ""
        self.room_changed: bool = False
        self.membership_end_reason: str = ""

    def emit(self, kind: str, detail: str = "") -> None:
        if self._ended:
            return
        if kind in ("ended", "declined", "missed", "failed"):
            self._ended = True
            self.end_kind = kind
            self.end_reason = detail
        self.events.put_nowait(CallEvent(kind, detail))

    @property
    def ended(self) -> bool:
        return self._ended

    def ingest(self, pcm: bytes) -> None:
        if self._ended:
            return
        if self.audio_in.full():
            self.emit("failed", "audio receiver overloaded")
            return
        self.audio_in.put_nowait(InputFrame(pcm, time.monotonic()))

    async def send_audio(self, frame: bytes) -> None:
        raise NotImplementedError

    async def hangup(self) -> None:
        raise NotImplementedError


class CallTransport(Protocol):
    is_loopback: bool

    async def place_call(self, user_id: str) -> CallHandle: ...
    async def close(self) -> None: ...
