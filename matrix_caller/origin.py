"""Origin-room resolution for eligible-room (same-DM) calling. Stdlib only.

A Hermes route key for a direct message is ``agent:main:matrix:dm:<room_id>`` and, for a v3+ thread inside it,
``...:<room_id>:$<event_id>``. Room IDs may contain ``:`` (classic ``!id:server``) or not (room v12), so the key is
never split on ``:``. The room is recovered only by exact comparison with the configured enabled rooms.
"""

from __future__ import annotations

import re
from collections.abc import Collection

__all__ = ["DM_PREFIX", "MAX_ROUTE_KEY", "OriginError", "check_unambiguous_rooms", "origin_room"]

DM_PREFIX = "agent:main:matrix:dm:"
MAX_ROUTE_KEY = 1024
_PRINTABLE = re.compile(r"[ -~]*", re.ASCII)
#: Room version 3+ event ID (unpadded url-safe base64 of a 32-byte hash). Legacy ``$id:server`` IDs never match.
_EVENT_TAIL = re.compile(r"\$[A-Za-z0-9+/_-]{43}", re.ASCII)


class OriginError(ValueError):
    """The origin is not a single enabled direct-message room. ``code`` is a fixed reason, never the input."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def check_unambiguous_rooms(rooms: Collection[str]) -> None:
    """Refuse duplicate rooms and any pair where one room ID plus ``:`` prefixes another."""
    ordered = list(rooms)
    if len(set(ordered)) != len(ordered):
        raise OriginError("duplicate_room")
    for first in ordered:
        for second in ordered:
            if first != second and second.startswith(first + ":"):
                raise OriginError("ambiguous_rooms")


def origin_room(route_key: str, platform: str, enabled_rooms: Collection[str]) -> str:
    """The one enabled DM room a route key names; raises :class:`OriginError` for anything else (fail closed)."""
    if platform != "matrix":
        raise OriginError("platform_not_matrix")
    if not isinstance(route_key, str) or len(route_key) > MAX_ROUTE_KEY or _PRINTABLE.fullmatch(route_key) is None:
        raise OriginError("route_key_invalid")
    if not route_key.startswith(DM_PREFIX):
        raise OriginError("not_a_default_profile_dm")
    rooms = list(enabled_rooms)
    check_unambiguous_rooms(rooms)
    rest = route_key[len(DM_PREFIX):]
    hits = [room for room in rooms if isinstance(room, str) and room
            and (rest == room or rest.startswith(room + ":$"))]
    if not hits:
        raise OriginError("room_not_enabled")
    if len(hits) != 1:
        raise OriginError("ambiguous_room")
    room = hits[0]
    if rest != room and _EVENT_TAIL.fullmatch(rest[len(room) + 1:]) is None:
        raise OriginError("thread_event_invalid")
    return room
