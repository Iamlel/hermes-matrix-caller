"""Native room-state signaling; no sticky or scoped-token fallback."""

import base64
import json
import logging
import re
import time
from urllib.parse import quote

import httpx

from ..owner_trust import RoomAssignmentV2, owner_join_expiry_reason
from ..native_rtc import DISCOVERY, MEMBER_EVENT, MEMBER_EVENTS, ROOM_ENCRYPTION, NativeRoom, identity, join_content, join_expiry, state_key
from .rtc_native_crypto import NativeCallKeys
from .rtc_signaling import STATE_TYPES, MatrixSignaling, Membership, SignalingError, now_ms, object_or_empty

logger = logging.getLogger(__name__)
_ROOM_ID = re.compile(r"![!-~]{1,254}", re.ASCII)
MAX_UNLISTED_ROOMS_PER_SYNC = 256
MAX_AUTO_ROOMS_PER_SYNC = 16

class NativeSignaling(MatrixSignaling):
    state_types = (*STATE_TYPES, *MEMBER_EVENTS)
    room_encryption = ROOM_ENCRYPTION
    timeline_types = (*state_types, "m.room.redaction")

    def __init__(self, base, token, sfu, bot_id, assignment, *, crypto=None, auto_rooms=False, enabled_rooms=None):
        # ``NativeRoom`` is the legacy pinned-device assignment; ``RoomAssignmentV2`` (version 2/3/4) trusts the
        # owner's cross-signed devices under one pinned master key.
        self.cross_signed_owner = isinstance(assignment, RoomAssignmentV2) and assignment.owner_master_key is not None
        if (not isinstance(assignment, (NativeRoom, RoomAssignmentV2)) or base.rstrip("/") != assignment.profile.origin
                or sfu != assignment.profile.sfu_url
                or (self.cross_signed_owner and bot_id != assignment.bot_user_id)
                or (not self.cross_signed_owner and bot_id not in assignment.devices)):
            raise SignalingError("native calling is only available for the configured assignment")
        if type(auto_rooms) is not bool:
            raise SignalingError("auto_rooms must be a boolean")
        if auto_rooms and not (self.cross_signed_owner and getattr(assignment, "auto_rooms", False) is True):
            raise SignalingError("auto_rooms requires a v4 cross-signed assignment")
        self.origin = assignment.profile.origin
        super().__init__(base, token, sfu, bot_id)
        self.assignment = assignment
        self.auto_rooms = auto_rooms
        self._enabled_rooms = frozenset(enabled_rooms) if enabled_rooms is not None else None
        self.device = assignment.bot_device_id if self.cross_signed_owner else assignment.devices[bot_id]
        self.crypto = crypto
        self.owner_devices = {}  # device id -> verified identity, from the latest fresh query
        self.exchange = httpx.AsyncClient(base_url=self.origin, timeout=6, trust_env=False, follow_redirects=False)
        self._pending_join = None

    async def verify_account(self):
        who = await self.request("GET", "/_matrix/client/v3/account/whoami")
        if who.get("user_id") != self.bot_id or who.get("device_id") != self.device or who.get("is_guest"):
            raise SignalingError("wrong Matrix user or native device")
        if self.crypto is None:
            raise SignalingError("native calling requires Olm media-key support")
        await self.crypto.start()

    def _owner_peer(self, peer):
        """Cross-signed mode: the peer must be exactly the assignment's owner under its pinned master key."""
        if (not self.cross_signed_owner or peer.matrix_user_id != self.assignment.owner_user_id
                or peer.owner_master_key != self.assignment.owner_master_key):
            raise SignalingError("native recipient does not match the broker assignment")
        return self.assignment.owner_master_key

    async def refresh_owner_devices(self, peer):
        """Fresh MSC4153 check of every owner device (no cache): ``owner_devices`` becomes exactly the devices that
        are cross-signed under the pinned master key, or empty on any failure."""
        master = self._owner_peer(peer)
        self.owner_devices = {}
        verified = await self.crypto.verified_devices(peer.matrix_user_id, pinned_master=master)
        self.owner_devices = {device.device_id: device for device in verified}
        return verified

    def member_device(self, peer, member):
        prefix = peer.matrix_user_id + ":"
        if not member.identity.startswith(prefix):
            raise SignalingError("native member identity does not match the owner")
        return member.identity[len(prefix):]

    async def prepare_media(self, peer):
        self.check_room(peer.room_id)
        if self.crypto is None or self.media_keys is not None:
            raise SignalingError("native media key context unavailable")
        if self.cross_signed_owner:
            verified = await self.refresh_owner_devices(peer)
            if peer.device_id:  # the answering device is known: only its keys
                device = self.owner_devices.get(peer.device_id)
                if device is None:
                    raise SignalingError("no_verified_owner_device")
                self.media_keys = NativeCallKeys(self.crypto, peer.room_id, device)
            else:  # before the answer: buffer every verified device's keys until ``bind``
                self.media_keys = NativeCallKeys(self.crypto, peer.room_id, candidate_devices=verified)
            return
        device = await self.crypto.get_device(peer.matrix_user_id, peer.device_id)
        self.media_keys = NativeCallKeys(self.crypto, peer.room_id, device)

    def bind_answer(self, peer, member):
        """The device that joined is the call's one owner device: bind its media keys; refuse any other."""
        device = self.member_device(peer, member)
        if device not in self.owner_devices:
            raise SignalingError("no_verified_owner_device")
        if self.media_keys is not None:
            self.media_keys.bind(device)
        return device

    async def sync_auxiliary(self, result):
        if self.cross_signed_owner and self._carries_member_event(result):
            # A call member event arrived: judge it against a fresh cross-signing query, never an older answer.
            try:
                await self.refresh_owner_devices(self._query_peer())
            except Exception:
                self.owner_devices = {}
        if self.media_keys is not None:
            if hasattr(self.media_keys, "record_sync_batch"):
                self.media_keys.record_sync_batch(result.get("next_batch"))
            await self.media_keys.ingest(result.get("to_device", {}).get("events", []))

    def _query_peer(self):
        from types import SimpleNamespace

        return SimpleNamespace(matrix_user_id=self.assignment.owner_user_id, device_id="",
                               owner_master_key=self.assignment.owner_master_key)

    @staticmethod
    def _carries_member_event(result):
        rooms = result.get("rooms")
        joined = rooms.get("join") if isinstance(rooms, dict) else None
        if not isinstance(joined, dict):
            return False
        for update in joined.values():
            if not isinstance(update, dict):
                continue
            for section in (update.get("timeline"), update.get("state")):
                events = section.get("events") if isinstance(section, dict) else None
                if isinstance(events, list) and any(
                        isinstance(event, dict) and event.get("type") in MEMBER_EVENTS and event.get("content")
                        for event in events):
                    return True
        return False

    def end_media(self):
        self.media_keys = None

    def _room_ids(self):
        return self.assignment.room_ids if isinstance(self.assignment, RoomAssignmentV2) else (self.assignment.room_id,)

    def is_listed_room(self, room):
        return room in self._room_ids()

    def is_enabled_listed_room(self, room):
        if self._enabled_rooms is not None:
            return room in self._enabled_rooms and room in self._room_ids()
        return room in self._room_ids()

    def check_room(self, room):
        if room in self._room_ids():
            return
        if self.auto_rooms and isinstance(room, str) and _ROOM_ID.fullmatch(room) is not None:
            return
        raise SignalingError("wrong native room")

    @staticmethod
    def _check_snapshot_members(snapshot, allowed_users):
        for event in snapshot:
            if event.get("type") != "m.room.member":
                continue
            key = event.get("state_key")
            membership = object_or_empty(event.get("content")).get("membership")
            if key not in allowed_users and membership in ("join", "invite", "knock"):
                raise SignalingError("pending_invite_or_extra_member")

    async def _verify_no_pending_invites(self, peer):
        try:
            result = await self.client.get(f"{self.room_path(peer.room_id)}/state")
            result.raise_for_status()
            snapshot = result.json()
        except (httpx.HTTPError, ValueError):
            raise SignalingError("native room state unavailable") from None
        if not isinstance(snapshot, list) or not all(isinstance(event, dict) for event in snapshot):
            raise SignalingError("native room state unavailable")
        self._check_snapshot_members(snapshot, {self.bot_id, peer.matrix_user_id})

    async def verify_room(self, peer):
        self.check_room(peer.room_id)
        if self.cross_signed_owner:
            self._owner_peer(peer)  # exact {owner, bot} roster is then checked by the base class
        elif (set(self.assignment.devices) != {self.bot_id, peer.matrix_user_id}
                or self.assignment.devices[peer.matrix_user_id] != peer.device_id):
            raise SignalingError("native recipient does not match the broker assignment")
        await super().verify_room(peer)
        if self.auto_rooms and not self.is_enabled_listed_room(peer.room_id):
            await self._verify_no_pending_invites(peer)

    async def verify_room_for_handoff(self, peer):
        """Pre-handoff room check: full ``verify_room`` plus refusing pending invites/knocks in every room."""
        await self.verify_room(peer)
        if not (self.auto_rooms and not self.is_enabled_listed_room(peer.room_id)):
            await self._verify_no_pending_invites(peer)

    def is_pinned_owner_leave(self, event, member, peer):
        """True only when ``event`` is the pinned owner device clearing its own MSC3401 call membership."""
        if event.get("type") != MEMBER_EVENT or event.get("sender") != peer.matrix_user_id:
            return False
        device = peer.device_id
        if not device:
            prefix = peer.matrix_user_id + ":"
            if not member.identity.startswith(prefix):
                return False
            device = member.identity[len(prefix):]
        return bool(device) and event.get("state_key") == state_key(peer.matrix_user_id, device) and event.get("content") == {}

    async def verify_slot(self, room, member_type):
        self.check_room(room)
        advertised = await self.request("GET", DISCOVERY)
        if member_type != MEMBER_EVENT or advertised.get("transports") != [{"type": "livekit", "livekit_service_url": self.origin}]:
            raise SignalingError("native focus is not the single configured classic focus")

    async def verify_membership(self, room, member, *, own_event_id=""):
        """Exactly the peer's membership is live; in a bot-first call (G3) the bot's own join must be live too,
        and nothing else."""
        await self.verify_slot(room, member.event_type)
        result = await self.client.get(f"{self.room_path(room)}/state")
        result.raise_for_status()
        snapshot = result.json()
        if not isinstance(snapshot, list) or not all(isinstance(event, dict) for event in snapshot):
            raise SignalingError("native room state unavailable")
        if self.auto_rooms and not self.is_enabled_listed_room(room):
            self._check_snapshot_members(snapshot, {self.bot_id, self.assignment.owner_user_id})
        present = [event for event in snapshot if event.get("type") in MEMBER_EVENTS and event.get("content") != {}]
        own = [event for event in present if own_event_id and event.get("event_id") == own_event_id]
        present = [event for event in present if event not in own]
        if (len(present) != 1 or present[0].get("event_id") != member.event_id or bool(own_event_id) != bool(own)
                or time.time() >= member.valid_until):
            raise SignalingError("native member replaced or an unexpected membership exists")
        if self.cross_signed_owner:
            # The answering device must still be cross-signed right now, not merely when its event arrived.
            owner = self._query_peer()
            await self.refresh_owner_devices(owner)
            if self.member_device(owner, member) not in self.owner_devices:
                raise SignalingError("no_verified_owner_device")

    def resolve_owner(self, event, peer):
        """Cross-signed mode: the owner device a join event names (content and state key agree) when it is in the
        latest fresh verified list, else ``None``."""
        content = event.get("content")
        device = content.get("device_id") if isinstance(content, dict) else None
        if (not isinstance(device, str) or device not in self.owner_devices
                or event.get("state_key") != state_key(peer.matrix_user_id, device)):
            return None
        return device

    def parse_join(self, event, peer, sfu, *, armed_ms, now_ms):
        self.check_room(peer.room_id)
        if self.cross_signed_owner:
            self._owner_peer(peer)
            is_owner_member = (event.get("type") == MEMBER_EVENT
                               and event.get("sender") == peer.matrix_user_id
                               and bool(event.get("content")))
            device = self.resolve_owner(event, peer)
            if device is None:
                if is_owner_member:
                    content = event.get("content")
                    cand = content.get("device_id") if isinstance(content, dict) else None
                    if not isinstance(cand, str):
                        reason = "bad_device_id"
                    elif cand not in self.owner_devices:
                        reason = "device_untrusted"
                    else:
                        reason = "bad_state_key"
                    logger.info("rtc_client actor=bot stage=parse_join outcome=rejected reason=%s", reason)
                return None
            room = self.assignment.for_owner_device(device, self.assignment.profile, room_id=peer.room_id)
            expiry, reason = owner_join_expiry_reason(
                event, room, peer.matrix_user_id, device, armed_ms=armed_ms, now_ms=now_ms)
            if expiry is None and is_owner_member:
                logger.info("rtc_client actor=bot stage=parse_join outcome=rejected reason=%s", reason)
        else:
            device = peer.device_id
            expiry = join_expiry(event, self.assignment, peer.matrix_user_id, device, armed_ms=armed_ms, now_ms=now_ms)
        if expiry is None:
            return None
        peer_identity = identity(peer.matrix_user_id, device)
        return Membership(event["event_id"], MEMBER_EVENT, peer_identity, peer_identity, expiry)

    def membership_changed(self, event, member, bot_id, own_member_id, own_event_id=""):
        if event.get("type") == "m.room.redaction":
            return super().membership_changed(event, member, bot_id, own_member_id, own_event_id)
        if event.get("type") not in MEMBER_EVENTS or event.get("event_id") == member.event_id:
            return False
        if event.get("type") == MEMBER_EVENT and event.get("sender") == bot_id and event.get("state_key") == state_key(bot_id, self.device):
            if own_event_id:
                return event.get("event_id") != own_event_id
            if self._pending_join is not None and event.get("content") == self._pending_join:
                return False
        return True

    async def sync_rooms(self, rooms, since=None):
        """Watch multiple opted-in rooms in one ``/sync`` call with the same strict validation as ``sync``."""
        room_list = list(rooms)
        if not room_list:
            raise SignalingError("wrong native room")
        for room in room_list:
            self.check_room(room)
        excluded = {"types": []}
        filt = json.dumps({"presence": excluded, "account_data": excluded, "room": {
            "rooms": room_list, "timeline": {"types": self.timeline_types, "limit": 64},
            "state": {"types": self.state_types}, "ephemeral": excluded, "account_data": excluded,
        }}, separators=(",", ":"))
        query = {"filter": filt, "timeout": 0 if since is None else 1500, "set_presence": "offline"}
        if since is not None:
            query["since"] = since
        result = await self.request("GET", "/_matrix/client/v3/sync", query=query)
        rooms_obj = object_or_empty(result.get("rooms"))
        next_batch = result.get("next_batch")
        joined = object_or_empty(rooms_obj.get("join"))
        left = object_or_empty(rooms_obj.get("leave"))
        if (not isinstance(next_batch, str) or not next_batch
                or any(room in left for room in room_list)
                or (since is None and any(room not in joined for room in room_list))):
            raise SignalingError("Matrix room sync lost")
        await self.sync_auxiliary(result)
        if since is None:
            return next_batch, {room: [] for room in room_list}
        out = {}
        for room in room_list:
            if room not in joined:
                out[room] = []
                continue
            update = object_or_empty(joined.get(room))
            timeline = object_or_empty(update.get("timeline"))
            events = timeline.get("events", [])
            state = object_or_empty(update.get("state")).get("events", [])
            if (not isinstance(events, list) or not isinstance(state, list) or timeline.get("limited") is True
                    or not all(isinstance(event, dict) for event in (*state, *events))):
                raise SignalingError("Matrix timeline is incomplete")
            out[room] = [*state, *events]
        return next_batch, out

    async def sync_all_rooms(self, listed_rooms, since=None):
        """Watch listed rooms plus all other rooms the bot is joined to (``auto_rooms`` mode).

        Listed rooms keep the exact strict sync checks of ``sync_rooms`` (leave, missing on initial sync,
        or limited timeline raises). Unlisted candidate rooms with incomplete/malformed timelines are
        skipped independently so one bad room never forces a refusal or re-arm across other rooms.
        """
        if not self.auto_rooms:
            raise SignalingError("auto_rooms is not enabled")
        listed = list(listed_rooms)
        if not listed:
            raise SignalingError("wrong native room")
        for room in listed:
            if not self.is_listed_room(room):
                raise SignalingError("wrong native room")
        listed_set = set(listed)
        excluded = {"types": []}
        room_filter = {
            "timeline": {"types": self.timeline_types, "limit": 64},
            "state": {"types": self.state_types}, "ephemeral": excluded, "account_data": excluded,
        }
        if since is None:
            # Initial arming sync only needs listed rooms; the next_batch token covers the full account,
            # so later incremental syncs still deliver events from unlisted rooms without downloading them here.
            room_filter["rooms"] = listed
        filt = json.dumps({"presence": excluded, "account_data": excluded, "room": room_filter},
                          separators=(",", ":"))
        query = {"filter": filt, "timeout": 0 if since is None else 1500, "set_presence": "offline"}
        if since is not None:
            query["since"] = since
        result = await self.request("GET", "/_matrix/client/v3/sync", query=query)
        rooms_obj = object_or_empty(result.get("rooms"))
        next_batch = result.get("next_batch")
        joined = object_or_empty(rooms_obj.get("join"))
        left = object_or_empty(rooms_obj.get("leave"))
        if (not isinstance(next_batch, str) or not next_batch
                or any(room in left for room in listed)
                or (since is None and any(room not in joined for room in listed))):
            raise SignalingError("Matrix room sync lost")
        await self.sync_auxiliary(result)
        if since is None:
            return next_batch, {room: [] for room in listed}
        out = {}
        for room in listed:
            if room not in joined:
                out[room] = []
                continue
            update = object_or_empty(joined.get(room))
            timeline = object_or_empty(update.get("timeline"))
            events = timeline.get("events", [])
            state = object_or_empty(update.get("state")).get("events", [])
            if (not isinstance(events, list) or not isinstance(state, list) or timeline.get("limited") is True
                    or not all(isinstance(event, dict) for event in (*state, *events))):
                raise SignalingError("Matrix timeline is incomplete")
            out[room] = [*state, *events]
        unlisted_seen = 0
        unlisted_emitted = 0
        for room_id, raw_update in joined.items():
            if room_id in listed_set:
                continue
            if unlisted_seen >= MAX_UNLISTED_ROOMS_PER_SYNC or unlisted_emitted >= MAX_AUTO_ROOMS_PER_SYNC:
                logger.info("matrix-caller: auto room sync candidates capped (reason=candidate_limit)")
                break
            unlisted_seen += 1
            if not isinstance(room_id, str) or _ROOM_ID.fullmatch(room_id) is None:
                continue
            update = object_or_empty(raw_update)
            timeline = object_or_empty(update.get("timeline"))
            events = timeline.get("events", [])
            state = object_or_empty(update.get("state")).get("events", [])
            if (not isinstance(events, list) or not isinstance(state, list) or timeline.get("limited") is True
                    or not all(isinstance(event, dict) for event in (*state, *events))):
                logger.info("matrix-caller: auto room candidate skipped (reason=candidate_timeline_incomplete)")
                continue
            combined = [*state, *events]
            if any(event.get("type") in MEMBER_EVENTS and event.get("content") for event in combined):
                out[room_id] = combined
                unlisted_emitted += 1
        return next_batch, out

    async def token(self, room, member_id):
        self.check_room(room)
        user = quote(self.bot_id, safe="")
        openid = await self.request("POST", f"/_matrix/client/v3/user/{user}/openid/request_token", body={})
        expected = identity(self.bot_id, self.device)
        expected_sfu_room = (self.assignment.sfu_room_for(room)
                             if isinstance(self.assignment, RoomAssignmentV2) else self.assignment.sfu_room)
        try:
            response = await self.exchange.post("/sfu/get", json={"room": room, "device_id": self.device, "openid_token": openid})
            response.raise_for_status()
            payload = response.json()
            token = payload["jwt"]
            claims_part = token.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(claims_part + "=" * (-len(claims_part) % 4)))
            grant = claims["video"]
            if (payload["url"] != self.sfu or claims["sub"] != expected
                    or grant["room"] != expected_sfu_room or grant["roomJoin"] is not True):
                raise ValueError
        except (httpx.HTTPError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise SignalingError("native SFU token exchange denied or wrong scope") from None
        return expected, token

    async def member_event(self, room, event_type, member_id, membership):
        self.check_room(room)
        if event_type != MEMBER_EVENT or membership not in ("join", "leave"):
            raise SignalingError("unexpected native membership write")
        target = self.assignment.for_room(room) if isinstance(self.assignment, RoomAssignmentV2) else self.assignment
        body = join_content(target, self.bot_id, self.device, now_ms()) if membership == "join" else {}
        self._pending_join = body if membership == "join" else None
        key = quote(state_key(self.bot_id, self.device), safe="")
        response = await self.request("PUT", f"{self.room_path(room)}/state/{MEMBER_EVENT}/{key}", body=body)
        event_id = response.get("event_id")
        if not isinstance(event_id, str) or not event_id.startswith("$"):
            raise SignalingError("Matrix did not confirm the native state write")
        return event_id

    async def close(self):
        self.end_media()
        if self.crypto is not None:
            await self.crypto.close()
        await self.exchange.aclose()
        await super().close()
