"""Same-DM binding of a call to its originating DM room, shared by the plugin, scheduled calls and the controller."""

from __future__ import annotations

from .config import _ROOM, EligibleRoom, Recipient, Settings
from .origin import OriginError, origin_room
from .owner_trust import room_policy_fingerprint

__all__ = ["auto_eligible_room", "bound_origin", "enabled_room_ids", "find_room", "policy_fingerprint",
           "recipient_identity"]


def auto_eligible_room(room_id: str) -> EligibleRoom:
    """Synthetic same-DM policy for an unlisted room checked live under ``auto_rooms``.

    Uses the exact same fixed invariants as a listed ``EligibleRoom`` (``owner_and_bot``, ``origin_room``,
    E2EE/invite-only/non-federating required). Fails closed on any malformed room ID.
    """
    if not isinstance(room_id, str) or _ROOM.fullmatch(room_id) is None:
        raise OriginError("room_id_invalid")
    return EligibleRoom(room_id, enabled=True)


def enabled_room_ids(settings: Settings) -> list[str]:
    return [room.room_id for room in settings.eligible_rooms if room.enabled]


def find_room(settings: Settings, room_id: str) -> EligibleRoom | None:
    return next((room for room in settings.eligible_rooms if room.enabled and room.room_id == room_id), None)


def recipient_identity(recipient: Recipient) -> str:
    """What identifies the owner's device trust: the master key (cross-signed mode) or the pinned device."""
    return recipient.owner_master_key or recipient.device_id


def policy_fingerprint(settings: Settings, room: EligibleRoom, recipient: Recipient, *, bot_user_id: str = "",
                       bot_device_id: str = "") -> str:
    return room_policy_fingerprint(room, owner_user_id=recipient.matrix_user_id,
                                   owner_identity=recipient_identity(recipient), bot_user_id=bot_user_id,
                                   bot_device_id=bot_device_id)


def bound_origin(settings: Settings, route_key: str, platform: str, recipient: Recipient) -> tuple[str, str]:
    """``(room_id, room_policy_fingerprint)`` for a route key, or :class:`OriginError` (fail closed)."""
    enabled = enabled_room_ids(settings)
    room_id = origin_room(route_key, platform, enabled)
    room = find_room(settings, room_id)
    if room is None or recipient.room_id not in enabled:
        raise OriginError("recipient_room_mismatch")
    return room_id, policy_fingerprint(settings, room, recipient)
