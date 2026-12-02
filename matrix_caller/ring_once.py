"""Exactly one bot-first ring, the reviewed orchestration that rang the pinned Element X handset.

The bot makes its own call membership live so the handset's NSE sees an active room call. It then sends
exactly one encrypted ``m.rtc.notification`` ring that references that membership and mentions exactly the
pinned owner (so the decrypted ring notifies on the handset), and watches for one of:
- the pinned owner declining *this* ring;
- the pinned owner device joining (the phone answered);
- the ring's lifetime running out.
Every path leaves the bot membership and nothing is ever retried, except after an answer with
``keep_on_answer``: the bot-first call then owns the live membership and its leave. The orchestration talks
only to a ``RingPort``, so each gate and cleanup path is tested offline; the live port is
``transport/rtc_ring.CallRingPort``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .ringing import RING_EVENT, ring_content

__all__ = ["DECLINE_EVENT", "RING_EVENT", "RING_LIFETIME_MS", "WATCH_GRACE_S", "RingOutcome", "RingPort",
           "is_decline", "ring_once"]

logger = logging.getLogger(__name__)

DECLINE_EVENT = "m.rtc.decline"  # pinned matrix-rust-sdk RtcDeclineEventContent::new(notification_event_id)
RING_LIFETIME_MS = 30_000
WATCH_GRACE_S = 3.0  # covers push delivery and the NSE's 5 s room-info wait inside the ring lifetime


class RingPort(Protocol):
    async def preflight(self) -> None: ...                    # exact room, pinned devices, cross-signing; raises
    async def other_live_members(self) -> int: ...            # live RTC memberships already in the room
    async def join(self) -> str: ...                          # bot membership event id (the ring references it)
    async def prepare_ring(self, content: dict[str, Any]) -> dict[str, Any]: ...  # Megolm-encrypt; key to pinned device
    async def send_ring(self, encrypted: dict[str, Any]) -> str: ...  # the room PUT only; ring event id
    async def events(self, since: str | None) -> tuple[str, list[dict[str, Any]]]: ...
    def is_pinned_peer_join(self, event: dict[str, Any], armed_ms: int, now_ms: int) -> bool: ...
    @property
    def peer_user(self) -> str: ...
    async def leave(self) -> None: ...


@dataclass
class RingOutcome:
    outcome: str  # declined | answered | missed | refused | failed
    stage: str = ""
    timings_ms: dict[str, int] = field(default_factory=dict)
    ring_attempted: bool = False  # the PUT was made: the phone may have rung even if confirmation was lost
    ring_sent: bool = False       # the server confirmed the ring event id
    reason: str = ""              # fixed SignalingError text, or the exception class; never content
    membership_id: str = ""       # the bot's own membership event; kept on answer only with ``keep_on_answer``


def _reason(exc: BaseException) -> str:
    """SignalingError messages are fixed, non-secret strings (as MatrixCall logs them); anything else: its class."""
    from .transport.rtc_signaling import SignalingError

    return str(exc) if isinstance(exc, SignalingError) else type(exc).__name__


def _relates_to_ring(event: dict[str, Any], ring_id: str) -> bool:
    content = event.get("content")
    relation = content.get("m.relates_to") if isinstance(content, dict) else None
    return (isinstance(relation, dict) and relation.get("rel_type") == "m.reference"
            and relation.get("event_id") == ring_id)


def is_decline(event: dict[str, Any], *, ring_id: str, peer_user: str) -> bool:
    """A decline of *this* ring by the pinned owner account. Relations stay in clear on an encrypted event,
    so an ``m.room.encrypted`` reference to the ring counts as well as a clear ``m.rtc.decline``. Only the
    owner can author it, and in the exact two-member room the owner has one E2EE device, the pinned one."""
    return (event.get("sender") == peer_user and event.get("type") in (DECLINE_EVENT, "m.room.encrypted")
            and _relates_to_ring(event, ring_id))


async def ring_once(port: RingPort, *, clock: Callable[[], float] = time.time,
                    sleep: Callable[[float], Awaitable[None]] | None = None,
                    lifetime_ms: int = RING_LIFETIME_MS, poll_s: float = 0.5,
                    keep_on_answer: bool = False) -> RingOutcome:
    """Exactly one ring. Returns a metadata-only outcome; the bot membership is always left if it was joined,
    except after an answer when ``keep_on_answer`` hands the live membership to the caller."""
    import asyncio

    pause = sleep or asyncio.sleep
    started = clock()
    result = RingOutcome("failed")

    def mark(name: str) -> None:
        result.timings_ms[name] = int((clock() - started) * 1000)

    joined = False
    try:
        result.stage = "preflight"
        await port.preflight()
        if await port.other_live_members():
            result.outcome = "refused"  # never ring into a call that is already live
            return result
        result.stage = "watch_start"
        since, _ = await port.events(None)  # anything before the ring never counts as a reply
        result.stage = "join"
        joined = True  # set before the write: a join committed server-side but lost in transit still gets left
        membership_id = result.membership_id = await port.join()
        mark("joined")
        result.stage = "ring"
        sent_ms = int(clock() * 1000)
        content = ring_content(membership_id, mention=port.peer_user, now_ms=sent_ms, lifetime_ms=lifetime_ms)
        result.stage = "ring_key"
        encrypted = await port.prepare_ring(content)  # a failure here never reaches the room
        result.stage = "ring"
        result.ring_attempted = True  # from here the phone may ring even if the confirmation is lost
        ring_id = await port.send_ring(encrypted)
        result.ring_sent = True
        mark("ring_sent")
        deadline = sent_ms / 1000 + lifetime_ms / 1000 + WATCH_GRACE_S
        result.stage = "watch"
        while clock() < deadline:
            since, events = await port.events(since)
            now_ms = int(clock() * 1000)
            for event in events:
                if is_decline(event, ring_id=ring_id, peer_user=port.peer_user):
                    result.outcome = "declined"
                    mark("declined")
                    return result
                if port.is_pinned_peer_join(event, sent_ms, now_ms):
                    result.outcome = "answered"
                    mark("answered")
                    return result
            await pause(poll_s)
        result.outcome = "missed"
        mark("missed")
        return result
    except Exception as exc:
        result.outcome = "failed"
        result.reason = _reason(exc)
        logger.info("ring_once stage=%s outcome=failed reason=%s", result.stage, result.reason)
        return result
    finally:
        if joined and not (keep_on_answer and result.outcome == "answered"):
            try:
                await port.leave()
                result.timings_ms["left"] = int((clock() - started) * 1000)
            except Exception as exc:
                logger.info("ring_once stage=leave outcome=failed class=%s", type(exc).__name__)
                result.outcome, result.stage = "failed", "leave"
