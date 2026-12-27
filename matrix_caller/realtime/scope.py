"""Per-call authorization scope for the realtime speech path.

One scope is built at startup (like ``synth``) and bound to at most one call at a time, only after the
controller has minted the call's ``Grant``. It holds the *same* grant object the controller revokes, plus the
controller's own per-frame liveness predicate, so ``authorized()`` turns false the moment the caller hangs
up, the call is cancelled, the deadline passes or the grant is revoked, before any hook runs. Every
provider request, every chunk handed to playback and every caller frame forwarded to a provider re-checks
it. Release cancels every tracked provider task.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Protocol

logger = logging.getLogger(__name__)

__all__ = ["GrantLike", "RealtimeMetrics", "RealtimeScope"]


class GrantLike(Protocol):
    """Structural match for ``verifier.Grant``; nothing else from the verifier is used."""

    @property
    def revoked(self) -> bool: ...
    def valid_for(self, call_id: str, connection_id: str) -> bool: ...


@dataclass
class RealtimeMetrics:
    """Numbers only: never text, ids or audio. Logged once per call at release."""

    tts_requests: int = 0                 # provider synthesis requests (one per segment)
    tts_first_audio_ms: list[float] = field(default_factory=list)   # synthesize() -> first chunk yielded
    cancel_to_silence_ms: list[float] = field(default_factory=list)  # aclose() -> provider task stopped
    max_ahead_ms: float = 0.0             # peak synthesized audio waiting for playback
    fallbacks: int = 0                    # switched to the local synthesizer before any audio
    truncations: int = 0                  # stopped after audio had played (no replay)
    guard_mismatches: int = 0             # text that did not pass the guard reached the synthesizer
    refused_unauthorized: int = 0         # synthesis refused because the scope was not authorized
    frames_forwarded: int = 0
    frames_dropped_unauthorized: int = 0  # should stay 0: the controller already gates
    frames_dropped_overflow: int = 0
    finals_dropped_overflow: int = 0
    max_send_backlog_ms: float = 0.0
    stt_faults: int = 0

    def summary(self) -> str:
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, list):
                parts.append(f"{f.name}_n={len(value)}")
                if value:
                    parts.append(f"{f.name}_max={max(value):.0f}")
            elif isinstance(value, float):
                parts.append(f"{f.name}={value:.0f}")
            else:
                parts.append(f"{f.name}={int(value)}")
        return " ".join(parts)


class RealtimeScope:
    def __init__(self, *, release_timeout_s: float = 1.0) -> None:
        self.release_timeout_s = release_timeout_s
        self.generation = 0
        self.metrics = RealtimeMetrics()
        self.last_metrics: RealtimeMetrics | None = None
        self.release_reason = ""
        self._grant: GrantLike | None = None
        self._ids = ("", "")
        self._alive: Callable[[], bool] | None = None
        self._not_before: Callable[[], float] | None = None
        self._released = True
        self._tasks: set[asyncio.Task[object]] = set()

    def __repr__(self) -> str:
        return f"RealtimeScope(bound={self.bound})"

    @property
    def bound(self) -> bool:
        return self._grant is not None and not self._released

    # ── controller hooks ────────────────────────────────────────────────────────────────────────────

    async def on_granted(self, grant: GrantLike, *, call_id: str, connection_id: str, alive: Callable[[], bool],
                         not_before: Callable[[], float]) -> bool:
        """Bind to the call the grant was minted for. Never raises; on any doubt the scope stays unbound and
        every realtime component refuses (the default path is unaffected)."""
        if self._grant is not None:
            await self.on_call_closed("rebind")
        try:
            ok = bool(not grant.revoked and grant.valid_for(call_id, connection_id) and alive())
        except Exception:
            ok = False
        if not ok:
            logger.warning("rtc_realtime stage=bind outcome=refused")
            return False
        self.generation += 1
        self.metrics = RealtimeMetrics()
        self.release_reason = ""
        self._grant, self._ids, self._alive, self._not_before = grant, (call_id, connection_id), alive, not_before
        self._released = False
        logger.info("rtc_realtime stage=bind outcome=ok")
        return True

    def on_revoked_nowait(self, reason: str) -> None:
        """Synchronous: closes the scope at once and cancels every tracked provider task."""
        if self._released:
            return
        self._released = True
        self.release_reason = reason
        for task in list(self._tasks):
            task.cancel()

    async def on_call_closed(self, reason: str = "stop") -> None:
        """Idempotent and bounded. Called from the controller's per-call ``finally``."""
        if self._grant is None:
            return
        self.on_revoked_nowait(reason)
        pending = [t for t in self._tasks if not t.done()]
        if pending:
            _, still = await asyncio.wait(pending, timeout=self.release_timeout_s)
            if still:
                logger.warning("rtc_realtime stage=release outcome=slow tasks=%d", len(still))
        logger.info("rtc_realtime stage=release %s", self.metrics.summary())
        self.last_metrics = self.metrics
        self._grant, self._alive, self._not_before, self._ids = None, None, None, ("", "")

    # ── checks used by the realtime components ───────────────────────────────────────────────────────

    def authorized(self, generation: int | None = None) -> bool:
        grant, alive = self._grant, self._alive
        if self._released or grant is None or alive is None:
            return False
        if generation is not None and generation != self.generation:
            return False
        try:
            return bool(not grant.revoked and grant.valid_for(*self._ids) and alive())
        except Exception:
            return False

    def input_open(self, generation: int | None = None) -> bool:
        """Caller audio may reach a provider: authorized and past the post-auth guard instant."""
        if not self.authorized(generation):
            return False
        try:
            return time.monotonic() >= float(self._not_before()) if self._not_before is not None else False
        except Exception:
            return False

    def track(self, task: asyncio.Task[object]) -> None:
        """Register a provider task so release cancels it. A task started after release is cancelled now."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if self._released:
            task.cancel()

    async def drain(self) -> None:
        """Test helper: wait for tracked tasks (bounded)."""
        with contextlib.suppress(Exception):
            if self._tasks:
                await asyncio.wait(list(self._tasks), timeout=self.release_timeout_s)
