"""Strict room-local MatrixRTC signaling for the project's Synapse/JWT deployment."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import secrets
import time
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

import httpx

from ..config import Recipient

SLOT = "m.call#room"
MEMBER = "m.rtc.member"
LEGACY_STICKY_MEMBER = "org.matrix.msc4143.rtc.member"
MEMBER_TYPES = (MEMBER, LEGACY_STICKY_MEMBER)
SLOT_TYPES = ("m.rtc.slot", "org.matrix.msc4143.rtc.slot")
SLOT_FOR_MEMBER = dict(zip(MEMBER_TYPES, SLOT_TYPES, strict=True))
STATE_TYPES = ("m.room.encryption", "m.room.join_rules", "m.room.member")
TIMELINE_TYPES = (*MEMBER_TYPES, *SLOT_TYPES, *STATE_TYPES, "m.room.redaction")
STICKY_PARAM = "org.matrix.msc4354.sticky_duration_ms"
TOKEN_PATH = "/_matrix/client/v1/rtc/livekit/get_token"
TRANSPORT_TYPE = {MEMBER: "m.livekit", LEGACY_STICKY_MEMBER: "livekit"}
STICKY_KEY = {MEMBER: "sticky_key", LEGACY_STICKY_MEMBER: "msc4354_sticky_key"}
_MEMBER_ID = re.compile(r"[A-Za-z0-9_+/=-]{16,128}", re.ASCII)
MAX_TTL_MS = 3_600_000
LEAVE_SEND_GAP_S = 0.002
JOIN_AGE_MS = 15_000


class SignalingError(RuntimeError):
    pass


def object_or_empty(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def rtc_hash(*parts: str) -> str:
    canonical = json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode()
    return base64.b64encode(hashlib.sha256(canonical).digest()).decode().rstrip("=")


@dataclass(frozen=True)
class Membership:
    event_id: str
    event_type: str
    member_id: str
    identity: str
    valid_until: float


def parse_join(event: dict, peer: Recipient, sfu: str, *, armed_ms: int, now_ms: int) -> Membership | None:
    event_type = event.get("type")
    if event_type not in MEMBER_TYPES or event.get("sender") != peer.matrix_user_id or "state_key" in event:
        return None
    event_id, timestamp = event.get("event_id"), event.get("origin_server_ts")
    duration = object_or_empty(event.get("msc4354_sticky")).get("duration_ms")
    if (not isinstance(event_id, str) or not event_id.startswith("$") or type(timestamp) is not int
            or not max(armed_ms, now_ms - JOIN_AGE_MS) <= timestamp <= now_ms + 1000
            or type(duration) is not int or not 0 < duration <= MAX_TTL_MS or now_ms >= timestamp + duration
            or object_or_empty(event.get("unsigned")).get("redacted_because") is not None):
        return None
    content = object_or_empty(event.get("content"))
    member = object_or_empty(content.get("member"))
    member_id = member.get("id")
    if (content.get("slot_id") != SLOT or member.get("membership") != "join"
            or not isinstance(member_id, str) or not _MEMBER_ID.fullmatch(member_id)
            or content.get(STICKY_KEY[event_type]) != member_id
            or any(key in content and key != STICKY_KEY[event_type] for key in STICKY_KEY.values())
            or ("user_id" in member and member.get("user_id") != peer.matrix_user_id)
            or (peer.device_id and member.get("device_id") != peer.device_id)
            or object_or_empty(content.get("application")).get("type") != "m.call"):
        return None
    if event_type == LEGACY_STICKY_MEMBER and (member.get("user_id") != peer.matrix_user_id
                                               or not isinstance(member.get("device_id"), str)
                                               or not member["device_id"]):
        return None
    transports = object_or_empty(content.get("transports"))
    allowed = TRANSPORT_TYPE[event_type]
    if (transports.get("published") != [{"type": allowed, "url": sfu}]
            or transports.get("can_subscribe") != [allowed]):
        return None
    return Membership(event_id, event_type, member_id, rtc_hash(peer.matrix_user_id, member_id),
                      (timestamp + duration) / 1000)


def room_changed(event: dict, allowed_users: set[str], *, reject_invites: bool = False) -> bool:
    kind = event.get("type")
    if kind in ("m.room.encryption", "m.room.join_rules"):
        return True
    if kind in SLOT_TYPES:
        return event.get("state_key") == SLOT and not slot_open(object_or_empty(event.get("content")))
    if kind == "m.room.member":
        key = event.get("state_key")
        membership = object_or_empty(event.get("content")).get("membership")
        other_bad = ("join", "invite", "knock") if reject_invites else ("join",)
        return (key in allowed_users and membership != "join") or (key not in allowed_users and membership in other_bad)
    return False


def membership_changed(event: dict, member: Membership, bot_id: str, own_member_id: str,
                       own_event_id: str = "") -> bool:
    content = object_or_empty(event.get("content"))
    if event.get("type") == "m.room.redaction":
        target = content.get("redacts", event.get("redacts"))
        return target == member.event_id or bool(own_event_id and target == own_event_id)
    if event.get("type") not in MEMBER_TYPES or content.get("slot_id") != SLOT:
        return False
    if event.get("event_id") == member.event_id:
        return False
    fields = object_or_empty(content.get("member"))
    return not (event.get("sender") == bot_id and fields.get("id") == own_member_id
                and fields.get("membership") == "join")


def slot_open(content: dict) -> bool:
    return (content.get("status") == "open" and "encryption" not in content
            and object_or_empty(content.get("application")).get("type") == "m.call")


class MatrixSignaling:
    state_types: tuple[str, ...] = STATE_TYPES
    timeline_types: tuple[str, ...] = TIMELINE_TYPES
    parse_join = staticmethod(parse_join)
    membership_changed = staticmethod(membership_changed)
    media_keys = None
    # MatrixRTC ties media encryption to the room (MSC4143): the sticky path runs unencrypted;
    # the stock app refuses frame keys in an unencrypted room, so native calls need Megolm.
    room_encryption: str | None = None

    def __init__(self, base: str, token: str, sfu: str, bot_id: str) -> None:
        origin, media = urlsplit(base), urlsplit(sfu)
        if (origin.scheme != "https" or media.scheme != "wss" or not origin.hostname or origin.username is not None
                or origin.netloc != media.netloc or origin.path not in ("", "/") or media.path != "/livekit/sfu"
                or any((origin.query, origin.fragment, media.query, media.fragment)) or not token or not bot_id):
            raise SignalingError("Matrix and SFU must use the configured HTTPS/WSS origin")
        self.bot_id = bot_id
        self.sfu = sfu
        self.client = httpx.AsyncClient(base_url=base, headers={"Authorization": f"Bearer {token}"},
                                        timeout=6, trust_env=False, follow_redirects=False)

    async def request(self, method: str, path: str, *, query: dict | None = None, body: dict | None = None) -> dict:
        try:
            result = await self.client.request(method, path, params=query, json=body)
            result.raise_for_status()
            payload = result.json()
        except (httpx.HTTPError, ValueError):
            raise SignalingError("Matrix request failed") from None
        if not isinstance(payload, dict):
            raise SignalingError("invalid Matrix response")
        return payload

    async def verify_account(self) -> None:
        who = await self.request("GET", "/_matrix/client/v3/account/whoami")
        versions = await self.request("GET", "/_matrix/client/versions")
        if (who.get("user_id") != self.bot_id
                or object_or_empty(versions.get("unstable_features")).get("org.matrix.msc4354") is not True):
            raise SignalingError("wrong Matrix account or sticky events disabled")

    def room_path(self, room: str) -> str:
        return f"/_matrix/client/v3/rooms/{quote(room, safe='')}"

    async def verify_room(self, peer: Recipient) -> None:
        room = self.room_path(peer.room_id)
        members = await self.request("GET", f"{room}/joined_members")
        if set(object_or_empty(members.get("joined"))) != {self.bot_id, peer.matrix_user_id}:
            raise SignalingError("call room must contain exactly the two approved accounts")
        create = await self.request("GET", f"{room}/state/m.room.create/")
        rules = await self.request("GET", f"{room}/state/m.room.join_rules/")
        encrypted = await self.client.get(f"{room}/state/m.room.encryption/")
        try:
            body = object_or_empty(encrypted.json())
        except ValueError:
            body = {}
        if self.room_encryption is None:
            matches = encrypted.status_code == 404 and body.get("errcode") == "M_NOT_FOUND"
        else:
            matches = encrypted.status_code == 200 and body.get("algorithm") == self.room_encryption
        if create.get("m.federate") is not False or rules.get("join_rule") != "invite" or not matches:
            raise SignalingError("RTC requires a non-federating invite-only room with the mode's room encryption")

    async def verify_no_pending_invites(self, peer: Recipient) -> None:
        """Refuse any third-party join, invite or knock in ``peer.room_id`` (fail closed on state errors)."""
        try:
            result = await self.client.get(f"{self.room_path(peer.room_id)}/state")
            result.raise_for_status()
            snapshot = result.json()
        except (httpx.HTTPError, ValueError):
            raise SignalingError("room state unavailable") from None
        if not isinstance(snapshot, list) or not all(isinstance(event, dict) for event in snapshot):
            raise SignalingError("room state unavailable")
        allowed = {self.bot_id, peer.matrix_user_id}
        for event in snapshot:
            if event.get("type") != "m.room.member":
                continue
            key = event.get("state_key")
            membership = object_or_empty(event.get("content")).get("membership")
            if key not in allowed and membership in ("join", "invite", "knock"):
                raise SignalingError("pending_invite_or_extra_member")

    async def verify_room_for_handoff(self, peer: Recipient) -> None:
        """Pre-handoff room check: full ``verify_room`` plus refusing pending invites/knocks in every room."""
        await self.verify_room(peer)
        await self.verify_no_pending_invites(peer)

    @staticmethod
    def is_pinned_owner_leave(event: dict, member: Membership, peer: Recipient) -> bool:
        """True only when ``event`` is the pinned owner member explicitly leaving the call."""
        if event.get("type") != member.event_type or event.get("sender") != peer.matrix_user_id:
            return False
        content = object_or_empty(event.get("content"))
        fields = object_or_empty(content.get("member"))
        return (content.get("slot_id") == SLOT
                and fields.get("id") == member.member_id
                and fields.get("membership") == "leave"
                and content.get(STICKY_KEY[member.event_type]) == member.member_id)

    async def verify_slot(self, room: str, member_type: str) -> None:
        slot = await self.request("GET", f"{self.room_path(room)}/state/{SLOT_FOR_MEMBER[member_type]}/{quote(SLOT, safe='')}")
        if not slot_open(slot):
            raise SignalingError("required unencrypted RTC slot is not open")

    async def verify_membership(self, room: str, member: Membership) -> None:
        await self.verify_slot(room, member.event_type)

    async def prepare_media(self, peer: Recipient) -> None:
        pass

    async def sync_auxiliary(self, result: dict) -> None:
        pass

    def end_media(self) -> None:
        pass

    @classmethod
    def sync_filter(cls, room: str) -> str:
        excluded: dict[str, list[str]] = {"types": []}
        return json.dumps({"presence": excluded, "account_data": excluded, "room": {
            "rooms": [room], "timeline": {"types": cls.timeline_types, "limit": 64},
            "state": {"types": cls.state_types}, "ephemeral": excluded, "account_data": excluded,
        }}, separators=(",", ":"))

    async def sync(self, room: str, since: str | None = None) -> tuple[str, list[dict]]:
        query = {"filter": self.sync_filter(room), "timeout": 0 if since is None else 1500, "set_presence": "offline"}
        if since is not None:
            query["since"] = since
        result = await self.request("GET", "/_matrix/client/v3/sync", query=query)
        rooms = object_or_empty(result.get("rooms"))
        next_batch = result.get("next_batch")
        joined = object_or_empty(rooms.get("join"))
        if (not isinstance(next_batch, str) or not next_batch or room in object_or_empty(rooms.get("leave"))
                or (since is None and room not in joined)):
            raise SignalingError("Matrix room sync lost")
        await self.sync_auxiliary(result)
        if since is None or room not in joined:
            return next_batch, []
        update = object_or_empty(joined.get(room))
        timeline = object_or_empty(update.get("timeline"))
        events = timeline.get("events", [])
        state = object_or_empty(update.get("state")).get("events", [])
        if (not isinstance(events, list) or not isinstance(state, list) or timeline.get("limited") is True
                or not all(isinstance(event, dict) for event in (*state, *events))):
            raise SignalingError("Matrix timeline is incomplete")
        return next_batch, [*state, *events]

    async def token(self, room: str, member_id: str) -> tuple[str, str]:
        token = (await self.request("POST", TOKEN_PATH, body={"room_id": room, "slot_id": SLOT,
                                                            "member_id": member_id, "url": self.sfu})).get("jwt")
        if not isinstance(token, str):
            raise SignalingError("wrong SFU token scope")
        identity = rtc_hash(self.bot_id, member_id)
        try:
            payload = token.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            if claims["sub"] != identity or claims["video"]["room"] != rtc_hash(room, SLOT):
                raise ValueError
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise SignalingError("wrong SFU token scope") from None
        return identity, token

    async def member_event(self, room: str, event_type: str, member_id: str, membership: str) -> str:
        member = {"id": member_id, "membership": membership}
        body: dict = {"slot_id": SLOT, "member": member, STICKY_KEY[event_type]: member_id}
        if membership == "join":
            allowed = TRANSPORT_TYPE[event_type]
            body.update(application={"type": "m.call"}, transports={"published": [{"type": allowed, "url": self.sfu}],
                                                                   "can_subscribe": [allowed]})
        elif membership == "leave":
            await asyncio.sleep(LEAVE_SEND_GAP_S)
        result = await self.request("PUT", f"{self.room_path(room)}/send/{event_type}/{secrets.token_hex(16)}",
                                    query={STICKY_PARAM: MAX_TTL_MS}, body=body)
        event_id = result.get("event_id")
        if not isinstance(event_id, str) or not event_id.startswith("$"):
            raise SignalingError("Matrix did not confirm the membership event")
        return event_id

    async def close(self) -> None:
        await self.client.aclose()


def now_ms() -> int:
    return time.time_ns() // 1_000_000
