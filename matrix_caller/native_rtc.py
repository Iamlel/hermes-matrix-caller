"""Explicit room-state mode for the pinned Element X native stack.

Stdlib only: Synapse loads this file standalone next to the lab broker module. Deployment values
(server name, origin, SFU URL, assignment file) come from an `RtcProfile`; there are no defaults.
"""

import hashlib
import json
import re
import socket
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping
from urllib.parse import urlsplit

# The stock app exchanges frame keys only in an encrypted room (MSC4143).
ROOM_ENCRYPTION = "m.megolm.v1.aes-sha2"
MEMBER_EVENT = "org.matrix.msc3401.call.member"
MEMBER_EVENTS = (MEMBER_EVENT, "m.call.member", "m.rtc.member", "org.matrix.msc4143.rtc.member")
DISCOVERY = "/_matrix/client/v1/rtc/transports"
LIFETIME_MS = 300_000
# The core transport only accepts an SFU co-located behind the homeserver origin at this path.
SFU_PATH = "/livekit/sfu"
PROFILE_KEYS = frozenset({"server_name", "origin", "sfu_url", "assignment_file"})
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOSTNAME = re.compile(rf"(?=.{{1,253}}\Z){_LABEL}(?:\.{_LABEL})+", re.ASCII)
_NUMERIC_LABEL = re.compile(r"[0-9]+|0x[0-9a-f]*", re.ASCII)
_PATH_SEGMENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}", re.ASCII)


class RtcProfileError(ValueError):
    """Invalid or missing `rtc` deployment profile. Messages never echo the rejected value."""


def _hostname(value):
    # Lowercase DNS name with at least two labels and no IP literal in any spelling: the last label may not be a
    # number (WHATWG "ends in a number": decimal or 0x-hex), and anything the resolver parses as IPv4 is refused.
    if not isinstance(value, str) or _HOSTNAME.fullmatch(value) is None:
        return False
    if _NUMERIC_LABEL.fullmatch(value.rsplit(".", 1)[-1]):
        return False
    try:
        socket.inet_aton(value)
    except OSError:
        return True
    return False


def _endpoint(value, scheme, field):
    if not isinstance(value, str) or not value.isascii() or not value.isprintable():
        raise RtcProfileError(f"rtc.{field} must be a {scheme}:// URL")
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        raise RtcProfileError(f"rtc.{field} must be a {scheme}:// URL") from None
    if (parts.scheme != scheme or not _hostname(parts.hostname) or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment or "?" in value or "#" in value
            or (port is not None and not 0 < port < 65536)):
        raise RtcProfileError(f"rtc.{field} must be a {scheme}:// URL with a DNS host and no credentials, query or fragment")
    netloc = parts.hostname if port is None else f"{parts.hostname}:{port}"
    if value != f"{scheme}://{netloc}{parts.path}":
        raise RtcProfileError(f"rtc.{field} must be in canonical lowercase form")
    return netloc, parts.path


@dataclass(frozen=True)
class RtcProfile:
    """Validated deployment values for the native room mode. Construction fails closed."""

    server_name: str
    origin: str
    sfu_url: str
    assignment_file: str

    def __post_init__(self):
        if not _hostname(self.server_name):
            raise RtcProfileError("rtc.server_name must be a lowercase DNS name without port")
        origin_netloc, origin_path = _endpoint(self.origin, "https", "origin")
        if origin_path:
            raise RtcProfileError("rtc.origin must be an https origin without path or trailing slash")
        sfu_netloc, sfu_path = _endpoint(self.sfu_url, "wss", "sfu_url")
        if sfu_netloc != origin_netloc or sfu_path != SFU_PATH:
            raise RtcProfileError(f"rtc.sfu_url must be wss on the origin's host and port at {SFU_PATH}")
        name = self.assignment_file
        if (not isinstance(name, str) or not name or name.startswith("/") or "\\" in name
                or not all(_PATH_SEGMENT.fullmatch(part) for part in name.split("/"))
                or ".." in name.split("/") or PurePosixPath(name).is_absolute()):
            raise RtcProfileError("rtc.assignment_file must be a relative path without '..' or empty segments")

    @classmethod
    def from_mapping(cls, raw):
        if raw is None:
            raise RtcProfileError("rtc profile is required for native calling; there is no default")
        if not isinstance(raw, Mapping):
            raise RtcProfileError("rtc profile must be a mapping")
        keys = set(raw)
        if keys != PROFILE_KEYS:
            missing, unknown = sorted(PROFILE_KEYS - keys), sorted(str(key) for key in keys - PROFILE_KEYS)
            raise RtcProfileError(f"rtc profile keys invalid (missing: {missing}, unknown: {unknown})")
        if any(type(raw[key]) is not str for key in PROFILE_KEYS):
            raise RtcProfileError("rtc profile values must be strings")
        return cls(raw["server_name"], raw["origin"], raw["sfu_url"], raw["assignment_file"])

    def assignment_path(self, home):
        """The assignment file under `home` (the profile home); `assignment_file` cannot escape it lexically."""
        return Path(home) / self.assignment_file

    def user_id_pattern(self):
        return r"@[a-z0-9._=/+-]+:" + re.escape(self.server_name)


@dataclass(frozen=True)
class NativeRoom:
    room_id: str
    devices: Mapping[str, str]
    profile: RtcProfile

    def __post_init__(self):
        if not isinstance(self.profile, RtcProfile):
            raise TypeError("native room requires a validated RtcProfile")

    @classmethod
    def read(cls, path, profile):
        if not isinstance(profile, RtcProfile):
            raise TypeError("native room requires a validated RtcProfile")
        data = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_object)
        if set(data) != {"version", "room_id", "devices"} or type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("invalid native room assignment version")
        room, devices = data["room_id"], data["devices"]
        if (not isinstance(room, str) or not re.fullmatch(r"![!-~]{1,254}", room)
                or not isinstance(devices, dict) or len(devices) != 2
                or any(not re.fullmatch(profile.user_id_pattern(), user)
                       or not isinstance(device, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", device)
                       for user, device in devices.items())):
            raise ValueError("invalid native room or device assignment")
        return cls(room, MappingProxyType(devices), profile)

    @property
    def sfu_room(self):
        return "native-" + hashlib.sha256(self.room_id.encode()).hexdigest()

    def focus(self):
        return {"type": "livekit", "livekit_service_url": self.profile.origin, "livekit_alias": self.room_id}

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
