"""Standalone room-state mode constants and join validation for the Synapse broker.

Licensed under the GNU Affero General Public License v3.0 (see broker/LICENSE).

Stdlib only: Synapse loads this file standalone next to ``native_broker.py``.
Deployment endpoints come from environment variables (fail closed if unset):
  - ``MATRIX_CALLER_SERVER_NAME`` (e.g. ``example.org``)
  - ``MATRIX_CALLER_ORIGIN`` (e.g. ``https://matrix.example.org:8448``)
  - ``MATRIX_CALLER_SFU_URL`` (e.g. ``wss://matrix.example.org:8448/livekit/sfu``)
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip().rstrip("/")
    if not value:
        raise ValueError(f"{name} must be set for the native RTC broker")
    return value


SERVER = _require_env("MATRIX_CALLER_SERVER_NAME")
ORIGIN = _require_env("MATRIX_CALLER_ORIGIN")
# The stock app exchanges frame keys only in an encrypted room (MSC4143).
ROOM_ENCRYPTION = "m.megolm.v1.aes-sha2"
SFU = _require_env("MATRIX_CALLER_SFU_URL")
MEMBER_EVENT = "org.matrix.msc3401.call.member"
MEMBER_EVENTS = (MEMBER_EVENT, "m.call.member", "m.rtc.member", "org.matrix.msc4143.rtc.member")
DISCOVERY = "/_matrix/client/v1/rtc/transports"
LIFETIME_MS = 300_000


@dataclass(frozen=True)
class NativeRoom:
    room_id: str
    devices: Mapping[str, str]

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_object)
        if set(data) != {"version", "room_id", "devices"} or type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("invalid native room assignment version")
        room, devices = data["room_id"], data["devices"]
        if (not isinstance(room, str) or not re.fullmatch(r"![!-~]{1,254}", room)
                or not isinstance(devices, dict) or len(devices) != 2
                or any(not re.fullmatch(r"@[a-z0-9._=/+-]+:" + re.escape(SERVER), user)
                       or not isinstance(device, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", device)
                       for user, device in devices.items())):
            raise ValueError("invalid native room or device assignment")
        return cls(room, MappingProxyType(devices))

    @property
    def sfu_room(self):
        return "native-" + hashlib.sha256(self.room_id.encode()).hexdigest()

    def focus(self):
        return {"type": "livekit", "livekit_service_url": ORIGIN, "livekit_alias": self.room_id}

    @property
    def revision(self):
        return hashlib.sha256(json.dumps({"version": 1, "room_id": self.room_id, "devices": dict(self.devices)},
                                         sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def state_key(user, device):
    return f"_{user}_{device}_m.call"


def identity(user, device):
    return f"{user}:{device}"


def join_content(room, user, device, created_ms):
    return {
        "application": "m.call", "call_id": "", "scope": "m.room", "device_id": device,
        "membershipID": identity(user, device), "created_ts": created_ms, "expires": LIFETIME_MS,
        "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"},
        "foci_preferred": [room.focus()], "m.call.intent": "audio",
    }


def join_expiry(event, room, user, device, *, armed_ms, now_ms):
    content = event.get("content")
    unsigned = event.get("unsigned", {})
    timestamp = event.get("origin_server_ts")
    event_id = event.get("event_id")
    if (event.get("type") != MEMBER_EVENT or event.get("sender") != user or device != room.devices.get(user)
            or event.get("state_key") != state_key(user, device) or not isinstance(content, dict)
            or not isinstance(unsigned, dict) or "redacted_because" in unsigned
            or not isinstance(event_id, str) or not event_id.startswith("$")
            or type(timestamp) is not int or timestamp > now_ms + 1000
            or (armed_ms is not None and timestamp < max(armed_ms, now_ms - 15_000))):
        return None
    created, expires, intent = (content.get(key) for key in ("created_ts", "expires", "m.call.intent"))
    if (type(created) is not int or not timestamp - 15_000 <= created <= timestamp + 15_000
            or type(expires) is not int or not 0 < expires <= LIFETIME_MS + 5000
            or intent not in ("audio", "video")):
        return None
    deadline = min(timestamp, created) + expires
    expected = join_content(room, user, device, created)
    expected.update({"expires": expires, "m.call.intent": intent})
    if now_ms >= deadline or content != expected:
        return None
    return deadline / 1000
