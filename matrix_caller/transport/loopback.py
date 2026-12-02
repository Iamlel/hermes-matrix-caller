"""In-process simulated phone for tests and local development. Never touches Telegram."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections.abc import Callable, Coroutine
from typing import Any

from .base import CallHandle

__all__ = ["LoopbackPhone", "LoopbackTransport"]


class LoopbackPhone:
    def __init__(self, handle: _LoopbackHandle) -> None:
        self._handle = handle
        self.heard: list[bytes] = []

    async def answer(self) -> None:
        self._handle.emit("answered")

    async def decline(self) -> None:
        self._handle.emit("declined")

    async def send(self, frame: bytes) -> None:
        self._handle.ingest(frame)

    async def hang_up(self) -> None:
        self._handle.emit("ended", "remote hangup")


class _LoopbackHandle(CallHandle):
    def __init__(self) -> None:
        super().__init__("loop_" + secrets.token_hex(8))
        self.phone = LoopbackPhone(self)
        self.task: asyncio.Task[None] | None = None

    async def send_audio(self, frame: bytes) -> None:
        if not self.ended:
            self.phone.heard.append(frame)

    async def hangup(self) -> None:
        self.emit("ended", "local hangup")
        if self.task is not None and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.task


class LoopbackTransport:
    is_loopback = True

    def __init__(self, script: Callable[[LoopbackPhone], Coroutine[Any, Any, None]]) -> None:
        self._script = script
        self.phones: list[LoopbackPhone] = []
        self.placed: list[str] = []

    async def place_call(self, user_id: str) -> CallHandle:
        handle = _LoopbackHandle()
        self.placed.append(user_id)
        self.phones.append(handle.phone)
        handle.emit("ringing")
        handle.task = asyncio.create_task(self._script(handle.phone))
        return handle

    async def close(self) -> None:
        return None
