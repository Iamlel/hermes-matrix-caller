"""Restrict the internal Synapse appservice proxy to the lab's one call slot."""

import http.client
import hashlib
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SLOT = "m.call#room"
ROOM_ID = re.compile(r"![!-~]{1,254}")
PATHS = {f"/_matrix/client/{prefix}/rtc/livekit/{action}"
         for prefix in ("v1", "unstable/io.element.msc4195")
         for action in ("get_token", "delegate_delayed_leave")}
MAX_BYTES = 8192
FORWARDED = ("Authorization", "X-Matrix-User-Identifier", "Content-Type")


def unique_object(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON keys")
    return result


def exact_slot(body, excluded_room=None):
    try:
        payload = json.loads(body.decode("utf-8"), object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return False
    if not isinstance(payload, dict) or payload.get("slot_id") != SLOT:
        return False
    if excluded_room is None:
        return True
    room_id = payload.get("room_id")
    if not isinstance(room_id, str):
        return False
    if isinstance(excluded_room, str):
        return room_id != excluded_room
    return room_id not in excluded_room


class ScopeHandler(BaseHTTPRequestHandler):
    timeout = 10
    excluded_room: str | tuple[str, ...] | None = None
    mode_revision: str | None = None

    def log_message(self, *_args):
        pass

    def reply(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/mode" or self.mode_revision is None:
            self.reply(404, b'{"errcode":"M_UNRECOGNIZED"}')
            return
        self.reply(200, json.dumps({"revision": self.mode_revision}).encode("ascii"))

    def do_POST(self):
        if self.path not in PATHS:
            self.reply(404, b'{"errcode":"M_UNRECOGNIZED","error":"Unsupported route"}')
            return
        size = self.headers.get_all("Content-Length", [])
        if (len(size) != 1 or not size[0].isascii() or not size[0].isdecimal() or len(size[0]) > 5
                or not 0 < int(size[0]) <= MAX_BYTES or "Transfer-Encoding" in self.headers):
            self.reply(400, b'{"errcode":"M_BAD_JSON","error":"Invalid request size"}')
            return
        if any(len(self.headers.get_all(name, [])) != 1 for name in FORWARDED):
            self.reply(400, b'{"errcode":"M_INVALID_PARAM","error":"Invalid request headers"}')
            return
        body = self.rfile.read(int(size[0]))
        if len(body) != int(size[0]) or not exact_slot(body, self.excluded_room):
            self.reply(400, b'{"errcode":"M_INVALID_PARAM","error":"Unsupported RTC slot"}')
            return
        upstream = http.client.HTTPConnection("jwt", 8080, timeout=10)
        try:
            upstream.request("POST", self.path, body, {name: self.headers[name] for name in FORWARDED})
            response = upstream.getresponse()
            payload = response.read(MAX_BYTES + 1)
            if len(payload) > MAX_BYTES or 300 <= response.status < 400:
                raise ValueError("unexpected token service response")
            status = response.status
        except (OSError, http.client.HTTPException, ValueError):
            status, payload = 502, b'{"errcode":"M_UNKNOWN","error":"RTC token service unavailable"}'
        finally:
            upstream.close()
        self.reply(status, payload)


def read_assignment(path):
    """``room.json`` version 1 (two pinned devices), version 2 (bot device, owner master key, one room),
    version 3 (bot device, owner master key, list of opted-in rooms), or version 4 (version 3 plus
    ``"auto_rooms": true``). Returns ``(room_id_or_tuple, revision)``; the revision is the SHA-256 of the
    file's canonical JSON, exactly what the broker module computes, so both sides name one assignment.
    Anything else raises."""
    assignment = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_object)
    if not isinstance(assignment, dict) or type(assignment.get("version")) is not int:
        raise ValueError("invalid native room assignment")
    revision = hashlib.sha256(json.dumps(assignment, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    version = assignment["version"]
    if version in (1, 2):
        shape = {"version", "room_id", "devices"} if version == 1 else {"version", "room_id", "bot", "owner"}
        room = assignment.get("room_id")
        if set(assignment) != shape or not isinstance(room, str) or not room.startswith("!"):
            raise ValueError("invalid native room assignment")
        return room, revision
    if version in (3, 4):
        shape = {"version", "rooms", "bot", "owner"} if version == 3 else {"version", "rooms", "bot", "owner", "auto_rooms"}
        if set(assignment) != shape:
            raise ValueError("invalid native room assignment")
        if version == 4 and assignment["auto_rooms"] is not True:
            raise ValueError("invalid native room assignment")
        rooms = assignment["rooms"]
        if (not isinstance(rooms, list) or not 1 <= len(rooms) <= 32
                or any(not isinstance(room, str) or ROOM_ID.fullmatch(room) is None for room in rooms)
                or len(set(rooms)) != len(rooms)
                or any(a != b and b.startswith(a + ":") for a in rooms for b in rooms)
                or not isinstance(assignment["bot"], dict) or not isinstance(assignment["owner"], dict)):
            raise ValueError("invalid native room assignment")
        return tuple(rooms), revision
    raise ValueError("invalid native room assignment")


if __name__ == "__main__":
    if path := os.environ.get("MATRIX_CALLER_NATIVE_ROOM_FILE"):
        ScopeHandler.excluded_room, ScopeHandler.mode_revision = read_assignment(path)
    ThreadingHTTPServer(("0.0.0.0", 8080), ScopeHandler).serve_forever()
