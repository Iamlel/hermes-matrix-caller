"""The bot's encrypted ``m.rtc.notification`` ring content for a bot-first owner call.

Pure data and validation; nothing here sends anything. Ported from the lab ring spike that rang the pinned
Element X handset. References are to Element X iOS ``release/26.11.0`` (975651ac), matrix-rust-sdk 3ff03638 and
the ruma revision it pins (0ed7fba3). The handset decision model used by the lab spike stays out of the
package; only what the shipped ring path needs is here.
"""

from __future__ import annotations

from typing import Any

__all__ = ["MAX_LIFETIME_MS", "MIN_LIFETIME_MS", "RING_EVENT", "RING_PUSH_RULE", "RingError", "mentions_user",
           "ring_content"]

RING_EVENT = "m.rtc.notification"  # ruma ``#[ruma_event(type = "m.rtc.notification")]``, no unstable alias
MIN_LIFETIME_MS = 5_000
MAX_LIFETIME_MS = 60_000  # the app also caps ringing at 90 s (ElementCallManager.swift:440); stay well under
INTENTS = ("audio", "video")
# The rule the *decrypted* ring must match on the handset. The SDK recomputes push actions after decryption and
# drops an event none of whose actions notify; no served or default rule covers ``m.rtc.notification``, so only
# this type-agnostic override can notify. The ring therefore mentions exactly the enrolled owner.
RING_PUSH_RULE = ".m.rule.is_user_mention"


class RingError(ValueError):
    pass


def ring_content(member_event_id: str, *, mention: str, now_ms: int, lifetime_ms: int = 30_000,
                 intent: str | None = "audio") -> dict[str, Any]:
    """Content of the one ring the bot sends after its own call membership is live.

    ``m.relates_to`` references that membership. ``audio`` matches the bot's membership intent and its
    microphone-only grant; leaving it out makes the handset treat the call as video.
    ``m.mentions`` names exactly one user, the enrolled owner, so the decrypted ring matches ``RING_PUSH_RULE``.
    It is inside the Megolm ciphertext; a room mention is never used."""
    if not isinstance(member_event_id, str) or not member_event_id.startswith("$") or len(member_event_id) > 255:
        raise RingError("ring must reference the bot's own call membership event")
    if type(now_ms) is not int or now_ms <= 0:
        raise RingError("sender_ts must be a positive millisecond timestamp")
    if type(lifetime_ms) is not int or not MIN_LIFETIME_MS <= lifetime_ms <= MAX_LIFETIME_MS:
        raise RingError(f"lifetime must be {MIN_LIFETIME_MS}-{MAX_LIFETIME_MS} ms")
    if intent is not None and intent not in INTENTS:
        raise RingError("call intent must be audio, video or absent")
    if not isinstance(mention, str) or not mention.startswith("@") or ":" not in mention or len(mention) > 255:
        raise RingError("ring must mention exactly the enrolled owner's Matrix user id")
    content: dict[str, Any] = {
        "notification_type": "ring", "sender_ts": now_ms, "lifetime": lifetime_ms,
        "m.relates_to": {"rel_type": "m.reference", "event_id": member_event_id},
        "m.mentions": {"user_ids": [mention]},
    }
    if intent is not None:
        content["m.call.intent"] = intent
    return content


def mentions_user(content: dict[str, Any], user_id: str) -> bool:
    """``.m.rule.is_user_mention``: ``event_property_contains content.m\\.mentions.user_ids == user_id``."""
    mentions = content.get("m.mentions")
    user_ids = mentions.get("user_ids") if isinstance(mentions, dict) else None
    return isinstance(user_ids, list) and user_id in user_ids
