"""Room assignment v1/v2 and the room-policy fingerprint for MSC4153 owner trust. Stdlib only."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .native_rtc import MEMBER_EVENT, NativeRoom, RtcProfile, join_expiry, state_key, unique_object
from .origin import OriginError, check_unambiguous_rooms

__all__ = ["MASTER_KEY_RE", "RoomAssignmentV2", "load_assignment", "master_key_valid", "owner_join_expiry",
           "owner_join_expiry_reason", "room_policy_fingerprint"]

MASTER_KEY_RE = re.compile(r"^[A-Za-z0-9+/]{43}$")
_ROOM = re.compile(r"![!-~]{1,254}", re.ASCII)
_DEVICE = re.compile(r"[A-Za-z0-9._-]{1,128}", re.ASCII)
_V2_KEYS = {"version", "room_id", "bot", "owner"}
_V3_KEYS = {"version", "rooms", "bot", "owner"}
_V4_KEYS = {"version", "rooms", "bot", "owner", "auto_rooms"}
_OWNER_MEMBER_KEYS = frozenset({
    "application", "call_id", "scope", "device_id", "membershipID",
    "created_ts", "expires", "focus_active", "foci_preferred",
    "m.call.intent", "rtc_backend_id",
})
_OWNER_MAX_EXPIRES_MS = 14_405_000  # 4h Element Web default + 5s tolerance


def owner_join_expiry_reason(event: Mapping[str, Any], room: NativeRoom, user: str, device: str, *,
                             armed_ms: int | None, now_ms: int) -> tuple[float | None, str]:
    """Browser-tolerant MSC3401 membership validation for a cross-signed owner device.

    Returns ``(deadline_seconds, "ok")`` or ``(None, fixed_reason_code)``. Reason codes are fixed
    metadata-only tokens and never echo event content, keys, URLs, room IDs, or user IDs.
    """
    strict = join_expiry(event, room, user, device, armed_ms=armed_ms, now_ms=now_ms)
    if strict is not None:
        return strict, "ok"
    if event.get("type") != MEMBER_EVENT:
        return None, "bad_event_type"
    if event.get("sender") != user:
        return None, "bad_sender"
    if device != room.devices.get(user):
        return None, "bad_device_pin"
    if event.get("state_key") != state_key(user, device):
        return None, "bad_state_key"
    content = event.get("content")
    unsigned = event.get("unsigned", {})
    timestamp = event.get("origin_server_ts")
    event_id = event.get("event_id")
    if (not isinstance(content, dict) or not isinstance(unsigned, dict) or "redacted_because" in unsigned
            or not isinstance(event_id, str) or not event_id.startswith("$")
            or type(timestamp) is not int):
        return None, "bad_envelope"
    if timestamp > now_ms + 1000 or (armed_ms is not None and timestamp < max(armed_ms, now_ms - 15_000)):
        return None, "stale_or_future_ts"
    if not (set(content) <= _OWNER_MEMBER_KEYS):
        return None, "bad_keys"
    if (content.get("application") != "m.call" or content.get("call_id") != ""
            or content.get("scope") != "m.room"):
        return None, "bad_scope"
    if content.get("device_id") != device:
        return None, "bad_device_id"
    if "membershipID" in content:
        mid = content["membershipID"]
        if not isinstance(mid, str) or not 1 <= len(mid) <= 256:
            return None, "bad_membership_id"
    if "created_ts" in content:
        created = content["created_ts"]
        if type(created) is not int or not timestamp - 15_000 <= created <= timestamp + 15_000:
            return None, "bad_created_ts"
    else:
        created = timestamp
    expires = content.get("expires")
    if type(expires) is not int or not 0 < expires <= _OWNER_MAX_EXPIRES_MS:
        return None, "bad_expires"
    focus_active = content.get("focus_active")
    if (not isinstance(focus_active, dict) or set(focus_active) != {"type", "focus_selection"}
            or focus_active.get("type") != "livekit"
            or focus_active.get("focus_selection") not in ("multi_sfu", "oldest_membership")):
        return None, "bad_focus_active"
    foci = content.get("foci_preferred")
    if not isinstance(foci, list) or len(foci) != 1 or not isinstance(foci[0], dict):
        return None, "bad_foci_shape"
    focus = foci[0]
    if set(focus) != {"type", "livekit_service_url", "livekit_alias"} or focus.get("type") != "livekit":
        return None, "bad_foci_shape"
    url = focus.get("livekit_service_url")
    if not isinstance(url, str) or url.rstrip("/") != room.profile.origin:
        return None, "bad_focus_url"
    if focus.get("livekit_alias") != room.room_id:
        return None, "bad_alias"
    if "m.call.intent" in content and content["m.call.intent"] not in ("audio", "video", "voice"):
        return None, "bad_intent"
    if "rtc_backend_id" in content:
        backend_id = content["rtc_backend_id"]
        if not isinstance(backend_id, str) or not 1 <= len(backend_id) <= 128:
            return None, "bad_backend_id"
    deadline = min(timestamp, created) + expires
    if now_ms >= deadline:
        return None, "expired"
    return deadline / 1000, "ok"


def owner_join_expiry(event: Mapping[str, Any], room: NativeRoom, user: str, device: str, *,
                      armed_ms: int | None, now_ms: int) -> float | None:
    """Browser-tolerant MSC3401 membership validation for a cross-signed owner device.

    Element X iOS hits the unchanged ``join_expiry`` fast path; Element Web (``app.element.io``) may omit
    ``created_ts`` or ``m.call.intent``, use ``oldest_membership`` focus selection, a 4-hour ``expires``,
    a custom ``membershipID``, optional ``rtc_backend_id``, or a trailing slash on ``livekit_service_url``.
    Every unknown key, foreign focus URL, wrong alias, or mismatched sender/device/state_key fails closed.
    """
    return owner_join_expiry_reason(event, room, user, device, armed_ms=armed_ms, now_ms=now_ms)[0]


def master_key_valid(key: object) -> bool:
    """A 32-byte Ed25519 key in unpadded standard base64."""
    if not isinstance(key, str) or MASTER_KEY_RE.fullmatch(key) is None:
        return False
    try:
        return len(base64.b64decode(key + "=", validate=True)) == 32
    except (binascii.Error, ValueError):
        return False


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class RoomAssignmentV2:
    """One room assignment. ``version`` 1 is the legacy pinned-device file (``owner_master_key`` is ``None`` and
    ``owner_device_id`` is the pinned device); version 2 trusts the owner's cross-signed devices in one room;
    version 3 trusts the owner's cross-signed devices across an explicit list of opted-in rooms; version 4 adds
    ``auto_rooms: true`` to also allow unlisted rooms that pass the full live room checks."""

    version: int
    room_id: str
    bot_user_id: str | None
    bot_device_id: str | None
    owner_user_id: str | None
    owner_master_key: str | None
    owner_device_id: str | None
    revision: str
    profile: RtcProfile
    devices: Mapping[str, str]
    room_ids: tuple[str, ...] = ()
    auto_rooms: bool = False

    def __post_init__(self) -> None:
        if not self.room_ids:
            object.__setattr__(self, "room_ids", (self.room_id,))

    def allows_room(self, room_id: str) -> bool:
        if room_id in self.room_ids:
            return True
        return self.auto_rooms and isinstance(room_id, str) and _ROOM.fullmatch(room_id) is not None

    def sfu_room_for(self, room_id: str) -> str:
        if not self.allows_room(room_id):
            raise ValueError("room is not in the assignment")
        return "native-" + hashlib.sha256(room_id.encode()).hexdigest()

    @property
    def sfu_room(self) -> str:
        return self.sfu_room_for(self.room_id)

    def focus(self, room_id: str | None = None) -> dict[str, str]:
        target = self.room_id if room_id is None else room_id
        if not self.allows_room(target):
            raise ValueError("room is not in the assignment")
        return {"type": "livekit", "livekit_service_url": self.profile.origin, "livekit_alias": target}

    def for_room(self, room_id: str) -> NativeRoom:
        """One assigned room with the bot's pinned device mapping (used for ``join_content``)."""
        if not self.allows_room(room_id):
            raise ValueError("room is not in the assignment")
        return NativeRoom(room_id, self.devices, self.profile)

    def for_owner_device(self, owner_device_id: str, profile: RtcProfile, *,
                         room_id: str | None = None) -> NativeRoom:
        """The unchanged two-device room ``native_rtc.join_expiry`` validates against."""
        target = self.room_id if room_id is None else room_id
        if (not self.allows_room(target) or self.owner_user_id is None or self.bot_user_id is None
                or self.bot_device_id is None or not isinstance(owner_device_id, str)
                or not _DEVICE.fullmatch(owner_device_id)):
            raise ValueError("assignment does not name an owner and a bot")
        return NativeRoom(target, MappingProxyType({self.owner_user_id: owner_device_id,
                                                    self.bot_user_id: self.bot_device_id}), profile)


def load_assignment(path: str | Path, profile: RtcProfile, *, owner_user_id: str | None = None) -> RoomAssignmentV2:
    """Read ``room.json`` (v1, v2, v3, or v4). A v1 file does not say who is the owner; pass ``owner_user_id`` to
    resolve the owner and bot roles from it."""
    if not isinstance(profile, RtcProfile):
        raise TypeError("native room requires a validated RtcProfile")
    raw = Path(path).read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError("invalid native room assignment")
    version = data.get("version") if type(data.get("version")) is int else None
    auto_rooms = False
    if version == 1:
        room = NativeRoom.read(path, profile)
        owner = bot = None
        if owner_user_id is not None:
            if owner_user_id not in room.devices:
                raise ValueError("owner is not part of the assignment")
            owner = owner_user_id
            bot = next(user for user in room.devices if user != owner_user_id)
        return RoomAssignmentV2(
            1, room.room_id, bot, room.devices[bot] if bot else None, owner, None,
            room.devices[owner] if owner else None, room.revision, profile, room.devices)
    if version == 2:
        if set(data) != _V2_KEYS:
            raise ValueError("invalid native room assignment version")
        room_id = data["room_id"]
        if not isinstance(room_id, str) or not _ROOM.fullmatch(room_id):
            raise ValueError("invalid native room id")
        rooms = (room_id,)
    elif version in (3, 4):
        expected_keys = _V3_KEYS if version == 3 else _V4_KEYS
        if set(data) != expected_keys:
            raise ValueError("invalid native room assignment version")
        if version == 4:
            if data["auto_rooms"] is not True:
                raise ValueError("invalid native room assignment version")
            auto_rooms = True
        raw_rooms = data["rooms"]
        if (not isinstance(raw_rooms, list) or not 1 <= len(raw_rooms) <= 32
                or any(not isinstance(r, str) or not _ROOM.fullmatch(r) for r in raw_rooms)):
            raise ValueError("invalid native room ids")
        try:
            check_unambiguous_rooms(raw_rooms)
        except OriginError:
            raise ValueError("invalid native room ids") from None
        rooms = tuple(raw_rooms)
    else:
        raise ValueError("invalid native room assignment version")
    bot, owner = data["bot"], data["owner"]
    if (not isinstance(bot, dict) or set(bot) != {"user_id", "device_id"}
            or not isinstance(owner, dict) or set(owner) != {"user_id", "master_key"}):
        raise ValueError("invalid native room participants")
    pattern = re.compile(profile.user_id_pattern())
    if (not isinstance(bot["user_id"], str) or not pattern.fullmatch(bot["user_id"])
            or not isinstance(owner["user_id"], str) or not pattern.fullmatch(owner["user_id"])
            or bot["user_id"] == owner["user_id"]):
        raise ValueError("invalid native room user ids")
    if not isinstance(bot["device_id"], str) or not _DEVICE.fullmatch(bot["device_id"]):
        raise ValueError("invalid native bot device")
    if not master_key_valid(owner["master_key"]):
        raise ValueError("invalid owner master key")
    if owner_user_id is not None and owner_user_id != owner["user_id"]:
        raise ValueError("owner does not match the assignment")
    return RoomAssignmentV2(
        version, rooms[0], bot["user_id"], bot["device_id"], owner["user_id"], owner["master_key"], None,
        hashlib.sha256(_canonical(data)).hexdigest(), profile, MappingProxyType({bot["user_id"]: bot["device_id"]}),
        room_ids=rooms, auto_rooms=auto_rooms)


def room_policy_fingerprint(policy: Any, *, owner_user_id: str, owner_identity: str, bot_user_id: str,
                            bot_device_id: str) -> str:
    """sha256 over the room policy plus the pinned owner and bot identities. ``owner_identity`` is the owner master
    key (cross-signed mode) or the pinned device id (legacy mode)."""
    body = {
        "v": 1, "room_id": policy.room_id, "participant_policy": policy.participant_policy,
        "context_scope": policy.context_scope, "require_e2ee": policy.require_e2ee,
        "require_invite_only": policy.require_invite_only, "require_non_federating": policy.require_non_federating,
        "owner": {"user_id": owner_user_id, "identity": owner_identity},
        "bot": {"user_id": bot_user_id, "device_id": bot_device_id},
    }
    return hashlib.sha256(_canonical(body)).hexdigest()
