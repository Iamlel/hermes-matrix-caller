"""Synapse module for session-bound OpenID and tailnet SFU admission in one native room."""

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from synapse.api.errors import Codes, HttpResponseException, SynapseError
from synapse.http.server import JsonResource
from synapse.rest.client.openid import IdTokenServlet
from synapse.types.state import StateFilter
from twisted.internet.defer import DeferredLock, ensureDeferred

from native_rtc import MEMBER_EVENT, MEMBER_EVENTS, ORIGIN, ROOM_ENCRYPTION, SERVER, SFU, NativeRoom, identity, join_expiry, state_key, unique_object

LOGGER = logging.getLogger(__name__)
ISSUE_TTL = 45
MAX_OPENID = 128
NATIVE_PREFIX = "native-"
STATE = StateFilter.from_types((("m.room.member", None), ("m.room.create", ""), ("m.room.join_rules", ""),
                                ("m.room.encryption", ""), *((kind, None) for kind in MEMBER_EVENTS)))
POLICY_STATE = StateFilter.from_types((("m.room.create", ""), ("m.room.join_rules", ""), ("m.room.encryption", "")))


MASTER_KEY = re.compile(r"[A-Za-z0-9+/]{43}")
DEVICE_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
ROOM_ID = re.compile(r"![!-~]{1,254}")
MAX_DYNAMIC_SFU = 256
MAX_UNLISTED_SCAN = 256
UNLISTED_STATE_TIMEOUT_S = 0.5
UNLISTED_LIVE_TIMEOUT_S = 5.0
UNLISTED_LIVE_MISS_LIMIT = 3
UNLISTED_SCAN_BUDGET_S = 2.0
CALL_SUFFIX = "_m.call"
OWNER_MEMBER_KEYS = frozenset({
    "application", "call_id", "scope", "device_id", "membershipID",
    "created_ts", "expires", "focus_active", "foci_preferred",
    "m.call.intent", "rtc_backend_id",
})
OWNER_MAX_EXPIRES_MS = 14_405_000  # 4h Element Web default + 5s tolerance


def owner_join_expiry_reason(event, room, user, device, *, armed_ms, now_ms):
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
    if not (set(content) <= OWNER_MEMBER_KEYS):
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
    if type(expires) is not int or not 0 < expires <= OWNER_MAX_EXPIRES_MS:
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
    if not isinstance(url, str) or url.rstrip("/") != ORIGIN:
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


def owner_join_expiry(event, room, user, device, *, armed_ms, now_ms):
    """Browser-tolerant MSC3401 membership validation for a cross-signed owner device."""
    return owner_join_expiry_reason(event, room, user, device, armed_ms=armed_ms, now_ms=now_ms)[0]


class BrokerAssignment:
    """``room.json`` version 1 (two pinned devices), version 2 (bot device pin, owner master key pin, one room),
    version 3 (bot device pin, owner master key pin, list of opted-in rooms), or version 4 (version 3 plus
    ``"auto_rooms": true`` to also allow unlisted rooms that pass the full live checks).

    ``revision`` is the SHA-256 of the canonical JSON of the whole file; ``rtc_scope`` computes the same value, so
    the proxy and this module agree on exactly one assignment."""

    def __init__(self, path):
        data = json.loads(Path(path).read_bytes(), object_pairs_hook=unique_object)
        if not isinstance(data, dict):
            raise ValueError("invalid native room assignment")
        self.revision = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.version = data.get("version") if type(data.get("version")) is int else None
        self.auto_rooms = False
        if self.version == 1:
            self.native = NativeRoom.read(path)
            self.room_id, self.devices = self.native.room_id, self.native.devices
            self.room_ids = (self.room_id,)
            self.owner = self.bot = self.bot_device = self.owner_master_key = None
        elif self.version in (2, 3, 4):
            if self.version == 2:
                expected_keys = {"version", "room_id", "bot", "owner"}
            elif self.version == 3:
                expected_keys = {"version", "rooms", "bot", "owner"}
            else:
                expected_keys = {"version", "rooms", "bot", "owner", "auto_rooms"}
            if set(data) != expected_keys:
                raise ValueError("invalid native room assignment")
            if self.version == 4:
                if data["auto_rooms"] is not True:
                    raise ValueError("invalid native room assignment")
                self.auto_rooms = True
            if self.version == 2:
                room = data["room_id"]
                if not isinstance(room, str) or not ROOM_ID.fullmatch(room):
                    raise ValueError("invalid native room or participant assignment")
                rooms = (room,)
            else:
                raw_rooms = data["rooms"]
                if (not isinstance(raw_rooms, list) or not 1 <= len(raw_rooms) <= 32
                        or any(not isinstance(r, str) or not ROOM_ID.fullmatch(r) for r in raw_rooms)
                        or len(set(raw_rooms)) != len(raw_rooms)
                        or any(a != b and b.startswith(a + ":") for a in raw_rooms for b in raw_rooms)):
                    raise ValueError("invalid native room or participant assignment")
                rooms = tuple(raw_rooms)
            bot, owner = data["bot"], data["owner"]
            user = r"@[a-z0-9._=/+-]+:" + re.escape(SERVER)
            if (not isinstance(bot, dict) or set(bot) != {"user_id", "device_id"}
                    or not isinstance(owner, dict) or set(owner) != {"user_id", "master_key"}
                    or not isinstance(bot["user_id"], str) or not re.fullmatch(user, bot["user_id"])
                    or not isinstance(owner["user_id"], str) or not re.fullmatch(user, owner["user_id"])
                    or bot["user_id"] == owner["user_id"] or not isinstance(bot["device_id"], str)
                    or not DEVICE_ID.fullmatch(bot["device_id"]) or not isinstance(owner["master_key"], str)
                    or not MASTER_KEY.fullmatch(owner["master_key"])
                    or len(base64.b64decode(owner["master_key"] + "=", validate=True)) != 32):
                raise ValueError("invalid native room or participant assignment")
            self.native = None
            self.room_ids = rooms
            self.room_id = self.room_ids[0]
            self.bot, self.bot_device = bot["user_id"], bot["device_id"]
            self.owner, self.owner_master_key = owner["user_id"], owner["master_key"]
            self.devices = MappingProxyType({self.bot: self.bot_device})
        else:
            raise ValueError("invalid native room assignment version")
        self._sfu_to_room = {self.sfu_room_for(rid): rid for rid in self.room_ids}

    @property
    def cross_signed(self):
        return self.version in (2, 3, 4)

    def allows_room(self, room_id):
        if room_id in self.room_ids:
            return True
        return self.auto_rooms and isinstance(room_id, str) and ROOM_ID.fullmatch(room_id) is not None

    def sfu_room_for(self, room_id):
        if not self.allows_room(room_id):
            raise ValueError("unknown native room")
        return "native-" + hashlib.sha256(room_id.encode()).hexdigest()

    def room_for_sfu(self, sfu_room):
        return self._sfu_to_room.get(sfu_room)

    @property
    def sfu_room(self):
        return self.sfu_room_for(self.room_id)

    @property
    def users(self):
        return {self.owner, self.bot} if self.cross_signed else set(self.devices)

    def lab_room(self, owner_device, room_id=None):
        """The unchanged two-device room ``join_expiry`` validates one candidate owner device against."""
        target = self.room_id if room_id is None else room_id
        if not self.allows_room(target):
            raise ValueError("unknown native room")
        if self.cross_signed:
            return NativeRoom(target, MappingProxyType({self.owner: owner_device, self.bot: self.bot_device}))
        return self.native


def verify_chain(owner, master_pin, master, self_signing, device_keys, device):
    """MSC4153: the pinned master key signs the self-signing key, which signs this exact device's keys.
    Every shape check fails closed; the signatures are real Ed25519 verifications (``signedjson``)."""
    from signedjson.key import decode_verify_key_bytes
    from signedjson.sign import SignatureVerifyException, verify_signed_json
    from unpaddedbase64 import decode_base64

    def single(part, usage):
        (key_id, key), = part["keys"].items()
        if part["user_id"] != owner or part["usage"] != [usage] or key_id != f"ed25519:{key}":
            raise ValueError
        return key

    try:
        pinned = single(master, "master")
        ssk = single(self_signing, "self_signing")
        if pinned != master_pin or not MASTER_KEY.fullmatch(ssk):
            return False
        if (device_keys["user_id"] != owner or device_keys["device_id"] != device
                or f"ed25519:{device}" not in device_keys["keys"]):
            return False
        verify_signed_json(self_signing, owner, decode_verify_key_bytes(f"ed25519:{pinned}", decode_base64(pinned)))
        verify_signed_json(device_keys, owner, decode_verify_key_bytes(f"ed25519:{ssk}", decode_base64(ssk)))
        return True
    except (SignatureVerifyException, KeyError, TypeError, ValueError, AttributeError):
        return False


def signature_self_test():
    """Startup self-test of the full MSC4153 verification path (``verify_chain``, ``decode_verify_key_bytes``,
    ``verify_signed_json``, ``unpaddedbase64``): a fresh valid chain verifies and tampered, wrong-master, or
    foreign-signed chains fail closed. Anything unexpected raises, so a broken or missing ``signedjson`` keeps
    version 2 from starting."""
    from signedjson.key import generate_signing_key, get_verify_key
    from signedjson.sign import SignatureVerifyException, sign_json, verify_signed_json
    from unpaddedbase64 import encode_base64

    def pub_b64(signing_key):
        vk = get_verify_key(signing_key)
        raw = vk.raw if hasattr(vk, "raw") else bytes(vk)
        return encode_base64(raw)

    owner = "@selftest:t"
    master_sk = generate_signing_key("master")
    ssk_sk = generate_signing_key("ssk")
    dev_sk = generate_signing_key("DEV")
    foreign_sk = generate_signing_key("other")
    master_pub, ssk_pub, dev_pub = pub_b64(master_sk), pub_b64(ssk_sk), pub_b64(dev_sk)
    # Match Matrix's key_id convention (ed25519:<pub_b64>) for master and self-signing signatures.
    master_sk.version = master_pub
    ssk_sk.version = ssk_pub
    foreign_sk.version = master_pub

    master = {"user_id": owner, "usage": ["master"], "keys": {f"ed25519:{master_pub}": master_pub}}
    ssk = sign_json({"user_id": owner, "usage": ["self_signing"], "keys": {f"ed25519:{ssk_pub}": ssk_pub}},
                    owner, master_sk)
    dev = sign_json({"user_id": owner, "device_id": "DEV", "keys": {f"ed25519:DEV": dev_pub}}, owner, ssk_sk)
    if not verify_chain(owner, master_pub, master, ssk, dev, "DEV"):
        raise ValueError("signature self-test failed")
    tampered_dev = dict(dev, keys={"ed25519:DEV": "A" * 43})
    foreign_ssk = sign_json({"user_id": owner, "usage": ["self_signing"], "keys": {f"ed25519:{ssk_pub}": ssk_pub}},
                            owner, foreign_sk)
    if (verify_chain(owner, master_pub, master, ssk, tampered_dev, "DEV")
            or verify_chain(owner, master_pub, master, foreign_ssk, dev, "DEV")
            or verify_chain(owner, pub_b64(foreign_sk), master, ssk, dev, "DEV")):
        raise ValueError("signature self-test failed")
    try:
        verify_signed_json(tampered_dev, owner, get_verify_key(ssk_sk))
    except SignatureVerifyException:
        return
    raise ValueError("signature self-test failed")


class Calls(dict):
    """user -> live call membership event id, plus ``devices``: user -> the device that membership names."""

    def __init__(self, calls=(), devices=None):
        super().__init__(calls)
        self.devices = dict(devices or {})


def denied():
    return SynapseError(403, "RTC admission denied", Codes.FORBIDDEN)


def actor(user, bot_user=None):
    if bot_user is not None and user == bot_user:
        return "bot"
    return "other"


@dataclass
class Decision:
    actor: str = "unknown"
    kind: str = "unavailable"

    def refuse(self, kind):
        self.kind = kind
        return denied()


def diagnosed(route, handler):
    async def handle(request, **kwargs):
        decision = Decision()
        status = 500
        try:
            result = await handler(request, diagnostic=decision, **kwargs)
            status = result[0]
            return result
        except SynapseError as exc:
            status = exc.code
            raise
        finally:
            LOGGER.info("rtc_broker route=%s actor=%s decision=%s status=%d", route, decision.actor,
                        decision.kind, status)

    return handle


def fingerprint(value):
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def b64(data):
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def json_request(request):
    raw = request.content.read(8193)
    try:
        if len(raw) > 8192:
            raise ValueError
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (ValueError, RecursionError):
        raise SynapseError(400, "Invalid RTC request", Codes.BAD_JSON) from None


@dataclass(frozen=True)
class Session:
    user: str
    device: str
    token_id: int


@dataclass(frozen=True)
class Ticket:
    session: Session
    expires: int
    fingerprint: str
    epoch: tuple[str, ...]
    member_event_id: str
    room_id: str | None = None


def _policy_ok(state):
    create, rules, encryption = (state.get((kind, "")) for kind in ("m.room.create", "m.room.join_rules", "m.room.encryption"))
    return not (create is None or create.content.get("m.federate") is not False or rules is None
                or rules.content.get("join_rule") != "invite" or encryption is None
                or encryption.content.get("algorithm") != ROOM_ENCRYPTION)


def _is_timeout_error(exc):
    return isinstance(exc, TimeoutError) or type(exc).__name__ == "TimeoutError"


class NativeBroker:
    def __init__(self, config, api):
        hs = api._hs
        self.api = api
        self.auth = hs.get_auth()
        self.store = hs.get_datastores().main
        self.state = hs.get_storage_controllers().state
        self.http = hs.get_simple_http_client()
        self.reactor = hs.get_reactor()
        self.room = BrokerAssignment(config["assignment"])
        self.sessions = json.loads(Path(config["sessions"]).read_bytes(), object_pairs_hook=unique_object)
        # Version 2 pins only the bot's token; the owner may log in again on any cross-signed device.
        if (set(self.sessions) != set(self.room.devices)
                or any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                       for value in self.sessions.values())):
            raise ValueError("native session assignment is invalid")
        if self.room.cross_signed:
            signature_self_test()
        line = Path(config["signing_key"]).read_text(encoding="ascii").strip()
        self.api_key, self.secret = line.split(": ")
        if not self.api_key or len(self.secret) < 32 or hs.hostname != SERVER:
            raise ValueError("invalid lab RTC signing configuration")
        self.openid = {}
        self.room_tickets = {rid: {} for rid in self.room.room_ids}
        self.epochs = {rid: None for rid in self.room.room_ids}
        self.cleanups = {rid: True for rid in self.room.room_ids}
        self._dynamic_sfu_to_room = {}
        self._dynamic_locks = {}
        self._reconcile_misses = {}
        self.lock = DeferredLock()
        self.stock_openid = IdTokenServlet(hs)
        self.stock_transports = [transport for transport in hs.config.matrix_rtc.transports
                                 if "livekit_service_url" not in transport]

        resource = JsonResource(hs)
        routes = (("openid", "POST", r"/openid/(?P<user>[^/]+)$", self.issue_openid),
                  ("exchange", "POST", r"/sfu/get$", self.exchange),
                  ("discover", "GET", r"/transports/(?P<dialect>stable|unstable)$", self.discover),
                  ("admit", "GET", r"/admit$", self.admit))
        for route, method, path, handler in routes:
            resource.register_paths(method, [re.compile("^/_matrix_caller" + path)], diagnosed(route, handler), "NativeRTC")
        api.register_web_resource("/_matrix_caller", resource)
        api.looping_background_call(self.reconcile, 2000)

    @property
    def tickets(self):
        """Primary room's ticket map (exact v1/v2 single-room compatibility)."""
        return self.room_tickets[self.room.room_id]

    @asynccontextmanager
    async def _room_guard(self, room_id):
        """Serialize listed rooms on ``self.lock`` and unlisted rooms on a per-room lock so reading or
        reconciling an unlisted room never holds the global lock."""
        if room_id in self.room.room_ids:
            async with self.lock:
                yield
            return
        entry = self._dynamic_locks.get(room_id)
        if entry is None:
            entry = [DeferredLock(), 0]
            self._dynamic_locks[room_id] = entry
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if entry[1] <= 0 and self._dynamic_locks.get(room_id) is entry:
                self._dynamic_locks.pop(room_id, None)

    async def _with_timeout(self, awaitable, timeout):
        if self.reactor is not None:
            return await ensureDeferred(awaitable).addTimeout(timeout, self.reactor)
        return await asyncio.wait_for(awaitable, timeout=timeout)

    def _remember_dynamic_sfu(self, room_id):
        if room_id in self.room.room_ids:
            return
        sfu_room = self.room.sfu_room_for(room_id)
        self._dynamic_sfu_to_room.pop(sfu_room, None)
        self._dynamic_sfu_to_room[sfu_room] = room_id
        if len(self._dynamic_sfu_to_room) > MAX_DYNAMIC_SFU:
            for old_sfu, old_rid in list(self._dynamic_sfu_to_room.items()):
                if old_rid not in self.room_tickets and not self.cleanups.get(old_rid):
                    self._dynamic_sfu_to_room.pop(old_sfu, None)
                    if len(self._dynamic_sfu_to_room) <= MAX_DYNAMIC_SFU:
                        break

    def _room_for_sfu(self, sfu_room):
        room_id = self.room.room_for_sfu(sfu_room)
        if room_id is None and self.room.auto_rooms:
            room_id = self._dynamic_sfu_to_room.get(sfu_room)
        return room_id

    async def _unlisted_candidate_rooms(self):
        if not self.room.auto_rooms:
            return []
        owner_rooms = await self._with_timeout(self.store.get_rooms_for_user(self.room.owner), UNLISTED_STATE_TIMEOUT_S)
        bot_rooms = await self._with_timeout(self.store.get_rooms_for_user(self.room.bot), UNLISTED_STATE_TIMEOUT_S)
        shared = {rid for rid in (set(owner_rooms) & set(bot_rooms))
                  if isinstance(rid, str) and ROOM_ID.fullmatch(rid) is not None}
        listed = set(self.room.room_ids)
        return sorted(shared - listed)

    async def owner_device_trusted(self, device):
        """Version 2/3: ``device`` is a live device of the owner whose keys chain to the pinned master key
        (master -> self-signing -> device). Read fresh from Synapse's stores on every call; any failure is False."""
        if not self.room.cross_signed or not isinstance(device, str) or not DEVICE_ID.fullmatch(device):
            return False
        owner = self.room.owner
        try:
            if not await self.store.get_device(owner, device):
                return False
            master = await self.store.get_e2e_cross_signing_key(owner, "master")
            self_signing = await self.store.get_e2e_cross_signing_key(owner, "self_signing")
            found = await self.store.get_e2e_device_keys_and_signatures([(owner, device)])
            result = found[owner][device]
            keys = result if isinstance(result, dict) else getattr(result, "keys", None)
            if not master or not self_signing or not isinstance(keys, dict):
                return False
            return verify_chain(owner, self.room.owner_master_key, master, self_signing, keys, device)
        except Exception:
            return False

    async def authenticated_session(self, request, *, allow_guest=False):
        requester = await self.api.get_user_by_req(request, allow_guest=allow_guest)
        user, device = requester.user.to_string(), requester.device_id
        if (user not in self.room.users or not device or not requester.access_token_id or requester.app_service_id
                or requester.is_guest or requester.authenticated_entity != user or requester.shadow_banned):
            return None
        approved = self.sessions.get(user)
        if approved is not None:
            # Pinned session: the bot (and both users in version 1) keep their device pin and token hash.
            if self.room.devices.get(user) != device:
                return None
            token = self.auth.get_access_token_from_request(request)
            if not hmac.compare_digest(fingerprint(token), approved):
                return None
        elif user != self.room.owner or not await self.owner_device_trusted(device):
            return None
        return Session(user, device, requester.access_token_id)

    async def current_session(self, session):
        user = await self.store.get_user_by_id(session.user)
        if (user is None or user.is_deactivated or user.locked or user.is_guest or user.is_shadow_banned
                or user.suspended or not user.approved):
            return False
        row = await self.store.db_pool.simple_select_one(
            table="access_tokens", keyvalues={"id": session.token_id},
            retcols=("user_id", "device_id", "valid_until_ms", "puppets_user_id"),
            allow_none=True, desc="native_rtc_session")
        if row is None:
            return False
        user_id, device, valid_until, puppets_user = row
        return (user_id == session.user and device == session.device and puppets_user is None
                and (valid_until is None or valid_until > time.time() * 1000))

    async def require_room_mode(self):
        try:
            result = await ensureDeferred(self.http.get_json("http://rtc-scope:8080/mode")).addTimeout(2, self.reactor)
        except Exception:
            raise denied() from None
        if result != {"revision": self.room.revision}:
            raise denied()

    async def room_snapshot(self, room_id=None, *, _mode_checked=False, state_timeout=None):
        target = self.room.room_id if room_id is None else room_id
        if not self.room.allows_room(target):
            return None, Calls()
        if not _mode_checked:
            await self.require_room_mode()
        is_unlisted = self.room.auto_rooms and target not in self.room.room_ids
        if is_unlisted:
            timeout = UNLISTED_LIVE_TIMEOUT_S if state_timeout is None else state_timeout
            start = time.monotonic()
            policy_state = await self._with_timeout(self.state.get_current_state(target, POLICY_STATE), timeout)
            if not _policy_ok(policy_state):
                return None, Calls()
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                raise TimeoutError("unlisted room state timeout")
            state = await self._with_timeout(self.state.get_current_state(target, STATE), remaining)
        else:
            state = await self.state.get_current_state(target, STATE)
        if not _policy_ok(state):
            return None, Calls()
        joined = {key: event.event_id for (kind, key), event in state.items()
                  if kind == "m.room.member" and event.content.get("membership") == "join"}
        if set(joined) != self.room.users:
            return None, Calls()
        if is_unlisted:
            # Safest policy for unlisted auto rooms: refuse when any third user has a pending invite or knock.
            if any(kind == "m.room.member" and key not in self.room.users
                   and event.content.get("membership") in ("invite", "knock")
                   for (kind, key), event in state.items()):
                return None, Calls()
        calls, devices = {}, {}
        if self.room.cross_signed:
            owner, bot = self.room.owner, self.room.bot
            prefix = f"_{owner}_"
            recognized = {}
            for key in state:
                if key[0] not in MEMBER_EVENTS or not state[key].content:
                    continue
                if key[0] == MEMBER_EVENT and key[1] == state_key(bot, self.room.bot_device):
                    recognized[key] = (bot, self.room.bot_device)
                elif (key[0] == MEMBER_EVENT and key[1].startswith(prefix) and key[1].endswith(CALL_SUFFIX)
                        and DEVICE_ID.fullmatch(key[1][len(prefix):-len(CALL_SUFFIX)])):
                    recognized[key] = (owner, key[1][len(prefix):-len(CALL_SUFFIX)])
                else:
                    return None, Calls()
            for key, (user, device) in recognized.items():
                if user == owner and not await self.owner_device_trusted(device):
                    return None, Calls()
                event = state[key]
                wire_event = event.get_dict() | {"event_id": event.event_id}
                now_ms = time.time_ns() // 1_000_000
                if user == owner:
                    expiry, reason = owner_join_expiry_reason(
                        wire_event, self.room.lab_room(device, target), user, device, armed_ms=None, now_ms=now_ms)
                    if expiry is None:
                        LOGGER.info("rtc_broker event=owner_join_rejected reason=%s", reason)
                else:
                    expiry = join_expiry(
                        wire_event, self.room.lab_room(device, target), user, device, armed_ms=None, now_ms=now_ms)
                if expiry:
                    if user in calls:  # at most one live membership per user: a second owner device is refused
                        return None, Calls()
                    calls[user], devices[user] = event.event_id, device
            return tuple(sorted(joined.values())), Calls(calls, devices)
        recognized = {(MEMBER_EVENT, state_key(user, device)): (user, device) for user, device in self.room.devices.items()}
        for key, event in state.items():
            if key[0] not in MEMBER_EVENTS or not event.content:
                continue
            if key not in recognized:
                return None, Calls()
            user, device = recognized[key]
            wire_event = event.get_dict() | {"event_id": event.event_id}
            if join_expiry(wire_event, self.room.native, user, device, armed_ms=None, now_ms=time.time_ns() // 1_000_000):
                calls[user], devices[user] = event.event_id, device
        return tuple(sorted(joined.values())), Calls(calls, devices)

    def sign(self, subject, grant):
        issued = int(time.time())
        header = b64(b'{"alg":"HS256","typ":"JWT"}')
        body = b64(json.dumps({"iss": self.api_key, "sub": subject, "iat": issued, "nbf": issued - 1,
                               "exp": issued + ISSUE_TTL, "jti": secrets.token_hex(16), "video": grant},
                              separators=(",", ":")).encode())
        message = f"{header}.{body}"
        signature = b64(hmac.digest(self.secret.encode(), message.encode("ascii"), "sha256"))
        return f"{message}.{signature}"

    def claims(self, token):
        try:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{64,8192}", token):
                raise ValueError
            header, body, signature = token.split(".")
            expected = b64(hmac.digest(self.secret.encode(), f"{header}.{body}".encode("ascii"), "sha256"))
            if not hmac.compare_digest(signature, expected):
                raise ValueError
            if json.loads(unb64(header), object_pairs_hook=unique_object)["alg"] != "HS256":
                raise ValueError
            claims = json.loads(unb64(body), object_pairs_hook=unique_object)
            if (claims["iss"] != self.api_key or type(claims["exp"]) is not int
                    or not isinstance(claims["sub"], str) or not claims["sub"]
                    or claims["exp"] <= time.time() or claims.get("nbf", 0) > time.time()
                    or claims["video"]["roomJoin"] is not True or not isinstance(claims["video"]["room"], str)):
                raise ValueError
            return claims
        except (KeyError, TypeError, ValueError, RecursionError):
            raise denied() from None

    async def room_rpc(self, operation, grant, body):
        token = self.sign("matrix-caller-native-broker", grant)
        return await ensureDeferred(self.http.post_json_get_json(
            f"http://rtc-api:8081/twirp/livekit.RoomService/{operation}", body,
            headers={b"Authorization": [f"Bearer {token}".encode("ascii")]})).addTimeout(4, self.reactor)

    async def remove_room(self, room_id=None):
        target = self.room.room_id if room_id is None else room_id
        try:
            await self.room_rpc("DeleteRoom", {"roomCreate": True}, {"room": self.room.sfu_room_for(target)})
        except HttpResponseException as exc:
            if exc.code != 404:
                raise

    async def reconcile(self):
        result = None
        try:
            async with self.lock:
                result = await self.reconcile_locked()
        except Exception as exc:
            LOGGER.warning("Native RTC reconciliation unavailable (%s)", type(exc).__name__)
        if self.room.auto_rooms:
            dynamic = [rid for rid in list(dict.fromkeys([*self.room_tickets, *self.cleanups]))
                       if rid not in self.room.room_ids]
            for rid in dynamic:
                try:
                    async with self._room_guard(rid):
                        if rid in self.room_tickets or self.cleanups.get(rid):
                            await self.reconcile_locked(rid, background=True)
                except Exception as exc:
                    LOGGER.warning("Native RTC reconciliation unavailable for room (%s)", type(exc).__name__)
        return result

    async def reconcile_locked(self, room_id=None, *, background=False):
        if room_id is None:
            if len(self.room.room_ids) == 1 and not self.room.auto_rooms:
                return await self.reconcile_locked(self.room.room_id)
            for rid in self.room.room_ids:
                try:
                    await self.reconcile_locked(rid)
                except Exception as exc:
                    LOGGER.warning("Native RTC reconciliation unavailable for room (%s)", type(exc).__name__)
            return None
        is_dynamic = room_id not in self.room.room_ids
        if is_dynamic:
            if not self.room.allows_room(room_id):
                return None, Calls()
            if room_id not in self.room_tickets and not self.cleanups.get(room_id):
                epoch, calls = await self.room_snapshot(room_id)
                if epoch is None:
                    return None, Calls()
                self.room_tickets[room_id] = {}
                self.epochs[room_id] = epoch
                self.cleanups[room_id] = False
                self._remember_dynamic_sfu(room_id)
                return epoch, calls
            self.room_tickets.setdefault(room_id, {})
            self.epochs.setdefault(room_id, None)
            self.cleanups.setdefault(room_id, False)
        tickets = self.room_tickets[room_id]
        promoted = {}
        try:
            epoch, calls = await self.room_snapshot(room_id)
            invalid = epoch != self.epochs[room_id] or (epoch is None and bool(tickets))
            if not invalid:
                now = time.time()
                for user, ticket in list(tickets.items()):
                    if (not await self.current_session(ticket.session)
                            or (self.room.cross_signed and user == self.room.owner
                                and not await self.owner_device_trusted(ticket.session.device))):
                        invalid = True
                        break
                    if ticket.member_event_id:
                        if (calls.get(user) != ticket.member_event_id
                                or calls.devices.get(user) != ticket.session.device):
                            invalid = True
                            break
                    else:
                        if not (self.room.cross_signed and user == self.room.owner and ticket.expires > now):
                            invalid = True
                            break
                        if calls.get(user):
                            if calls.devices.get(user) != ticket.session.device:
                                invalid = True
                                break
                            promoted[user] = Ticket(
                                ticket.session, ticket.expires, ticket.fingerprint, epoch, calls[user], room_id=room_id)
        except Exception as exc:
            if is_dynamic and background and bool(tickets) and _is_timeout_error(exc):
                misses = self._reconcile_misses.get(room_id, 0) + 1
                if misses < UNLISTED_LIVE_MISS_LIMIT:
                    self._reconcile_misses[room_id] = misses
                    LOGGER.warning("Native RTC unlisted room check timed out (miss=%d/%d)",
                                   misses, UNLISTED_LIVE_MISS_LIMIT)
                    return self.epochs[room_id], Calls()
            self._reconcile_misses.pop(room_id, None)
            tickets.clear()
            self.epochs[room_id] = None
            self.cleanups[room_id] = True
            await self.remove_room(room_id)
            self.cleanups[room_id] = False
            if is_dynamic:
                self.room_tickets.pop(room_id, None)
                self.epochs.pop(room_id, None)
                self.cleanups.pop(room_id, None)
            raise
        self._reconcile_misses.pop(room_id, None)
        if invalid:
            tickets.clear()
            self.epochs[room_id] = epoch
            self.cleanups[room_id] = True
        elif promoted:
            tickets.update(promoted)
        if self.cleanups[room_id]:
            await self.remove_room(room_id)
            self.cleanups[room_id] = False
        if is_dynamic and not tickets and not self.cleanups[room_id]:
            self.room_tickets.pop(room_id, None)
            self.epochs.pop(room_id, None)
            self.cleanups.pop(room_id, None)
            self._reconcile_misses.pop(room_id, None)
        return epoch, calls

    async def issue_openid(self, request, user, *, diagnostic):
        if user not in self.room.users:
            diagnostic.kind = "stock_openid"
            return await self.stock_openid.on_POST(request, user)
        diagnostic.kind = "matrix_auth"
        session = await self.authenticated_session(request)
        if session is None or user != session.user:
            raise diagnostic.refuse("session_binding")
        diagnostic.actor = actor(session.user, self.room.bot)
        diagnostic.kind = "openid_request_shape"
        if json_request(request) != {} or request.args:
            raise denied()
        diagnostic.kind = "room_snapshot"
        if not await self.current_session(session):
            raise diagnostic.refuse("no_current_member_session")
        matched = []
        conflicting_device = False
        valid_room_exists = False
        if self.room.auto_rooms:
            await self.require_room_mode()
            for rid in self.room.room_ids:
                epoch, calls = await self.room_snapshot(rid, _mode_checked=True)
                if epoch is not None:
                    valid_room_exists = True
                member_event_id = calls.get(session.user)
                if member_event_id:
                    if epoch is not None and calls.devices.get(session.user) == session.device:
                        matched.append((rid, epoch, member_event_id))
                    else:
                        conflicting_device = True
            try:
                unlisted_rooms = await self._unlisted_candidate_rooms()
            except Exception as exc:
                LOGGER.warning("Native RTC unlisted room discovery unavailable (%s)", type(exc).__name__)
                unlisted_rooms = []
            if len(unlisted_rooms) > MAX_UNLISTED_SCAN:
                LOGGER.warning("Native RTC unlisted room scan capped (skipped=%d)",
                               len(unlisted_rooms) - MAX_UNLISTED_SCAN)
                unlisted_rooms = unlisted_rooms[:MAX_UNLISTED_SCAN]
            deadline = time.monotonic() + UNLISTED_SCAN_BUDGET_S
            for rid in unlisted_rooms:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    LOGGER.warning("Native RTC unlisted room scan budget exhausted")
                    break
                try:
                    epoch, calls = await self.room_snapshot(
                        rid, _mode_checked=True, state_timeout=min(UNLISTED_STATE_TIMEOUT_S, remaining))
                except Exception as exc:
                    LOGGER.warning("Native RTC unlisted room check skipped (%s)", type(exc).__name__)
                    continue
                if epoch is not None:
                    valid_room_exists = True
                member_event_id = calls.get(session.user)
                if member_event_id:
                    if epoch is not None and calls.devices.get(session.user) == session.device:
                        matched.append((rid, epoch, member_event_id))
                    else:
                        conflicting_device = True
        else:
            for rid in self.room.room_ids:
                epoch, calls = await self.room_snapshot(rid)
                if epoch is not None:
                    valid_room_exists = True
                member_event_id = calls.get(session.user)
                if member_event_id:
                    if epoch is not None and calls.devices.get(session.user) == session.device:
                        matched.append((rid, epoch, member_event_id))
                    else:
                        conflicting_device = True
        if conflicting_device or len(matched) > 1:
            raise diagnostic.refuse("no_current_member_session")
        if len(matched) == 1:
            ticket_room, ticket_epoch, ticket_member = matched[0]
        elif self.room.cross_signed and session.user == self.room.owner and valid_room_exists:
            # Element Web requests OpenID and exchanges for an SFU JWT before publishing call.member;
            # exchange() pins the room/session/cross-signed device, and reconcile_locked() promotes the
            # ticket to the published call.member or evicts it once ISSUE_TTL expires.
            ticket_room, ticket_epoch, ticket_member = None, (), ""
        else:
            raise diagnostic.refuse("no_current_member_session")
        now = int(time.time())
        self.openid = {key: ticket for key, ticket in self.openid.items() if ticket.expires > now}
        if len(self.openid) >= MAX_OPENID:
            diagnostic.kind = "busy"
            raise SynapseError(429, "RTC admission busy", Codes.LIMIT_EXCEEDED)
        token = secrets.token_urlsafe(32)
        key = fingerprint(token)
        self.openid[key] = Ticket(session, now + ISSUE_TTL, key, ticket_epoch, ticket_member, room_id=ticket_room)
        request.setHeader(b"Cache-Control", b"no-store")
        diagnostic.kind = "issued"
        return 200, {"access_token": token, "expires_in": ISSUE_TTL, "matrix_server_name": SERVER, "token_type": "Bearer"}

    async def discover(self, request, dialect, *, diagnostic):
        key = "transports" if dialect == "stable" else "rtc_transports"
        diagnostic.kind = "matrix_auth"
        session = await self.authenticated_session(request, allow_guest=dialect == "stable")
        if session is None:
            diagnostic.kind = "no_classic_focus"
            return 200, {key: self.stock_transports} if self.stock_transports or dialect == "stable" else {}
        diagnostic.actor = actor(session.user, self.room.bot)
        diagnostic.kind = "room_mode"
        await self.require_room_mode()
        request.setHeader(b"Cache-Control", b"no-store")
        diagnostic.kind = "classic_focus"
        return 200, {key: [{"type": "livekit", "livekit_service_url": ORIGIN}]}

    async def exchange(self, request, *, diagnostic):
        diagnostic.kind = "exchange_request_shape"
        data = json_request(request)
        if (not ({"room", "device_id", "openid_token"} <= set(data) <= {"room", "device_id", "openid_token", "member_id"})
                or request.args):
            raise diagnostic.refuse("exchange_request_shape")
        if "member_id" in data and (not isinstance(data["member_id"], str) or not 0 < len(data["member_id"]) <= 256):
            raise diagnostic.refuse("bad_member_id")
        room_id = data["room"]
        if not self.room.allows_room(room_id):
            raise diagnostic.refuse("room_mismatch")
        openid = data["openid_token"]
        if not isinstance(openid, dict) or set(openid) != {"access_token", "expires_in", "matrix_server_name", "token_type"}:
            raise diagnostic.refuse("openid_fields")
        candidate = openid["access_token"]
        if openid["matrix_server_name"] != SERVER:
            raise diagnostic.refuse("openid_server")
        if openid["token_type"] != "Bearer":
            raise diagnostic.refuse("openid_type")
        if type(openid["expires_in"]) is not int or openid["expires_in"] != ISSUE_TTL:
            raise diagnostic.refuse("openid_lifetime")
        if not isinstance(candidate, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", candidate):
            raise diagnostic.refuse("openid_format")
        ticket = self.openid.pop(fingerprint(candidate), None)
        if ticket is None:
            raise diagnostic.refuse("openid_unknown_or_used")
        session = ticket.session
        diagnostic.actor = actor(session.user, self.room.bot)
        if ticket.expires <= time.time():
            raise diagnostic.refuse("openid_expired")
        if data["device_id"] != session.device:
            raise diagnostic.refuse("device_mismatch")
        if ticket.room_id is not None and ticket.room_id != room_id:
            raise diagnostic.refuse("room_mismatch")
        try:
            async with self._room_guard(room_id):
                diagnostic.kind = "room_epoch"
                epoch, calls = await self.reconcile_locked(room_id)
                if epoch is None:
                    raise diagnostic.refuse("epoch_none")
                if calls.get(session.user) and calls.devices.get(session.user) != session.device:
                    raise diagnostic.refuse("conflicting_device")
                if not await self.current_session(session):
                    raise diagnostic.refuse("session_inactive")
                if (self.room.cross_signed and session.user == self.room.owner
                        and not await self.owner_device_trusted(session.device)):
                    raise diagnostic.refuse("device_untrusted")
                if ticket.member_event_id:
                    if epoch != ticket.epoch:
                        raise diagnostic.refuse("epoch_changed")
                    if calls.get(session.user) != ticket.member_event_id:
                        raise diagnostic.refuse("membership_changed")
                    member_event_id = ticket.member_event_id
                else:
                    if not (self.room.cross_signed and session.user == self.room.owner):
                        raise diagnostic.refuse("no_membership_yet")
                    member_event_id = calls.get(session.user) or ""
                sfu_room = self.room.sfu_room_for(room_id)
                diagnostic.kind = "sfu_room_create"
                await self.room_rpc("CreateRoom", {"roomCreate": True}, {"name": sfu_room, "max_participants": 2})
                diagnostic.kind = "room_epoch_recheck"
                final_epoch, final_calls = await self.room_snapshot(room_id)
                if final_epoch is None:
                    raise diagnostic.refuse("epoch_none")
                if final_epoch != epoch:
                    raise diagnostic.refuse("epoch_changed")
                if final_calls.get(session.user) and final_calls.devices.get(session.user) != session.device:
                    raise diagnostic.refuse("conflicting_device")
                if member_event_id:
                    if final_calls.get(session.user) != member_event_id:
                        raise diagnostic.refuse("membership_changed")
                elif final_calls.get(session.user):
                    member_event_id = final_calls[session.user]
                if not await self.current_session(session):
                    raise diagnostic.refuse("session_inactive")
                if (self.room.cross_signed and session.user == self.room.owner
                        and not await self.owner_device_trusted(session.device)):
                    raise diagnostic.refuse("device_untrusted")
                if ticket.expires <= time.time():
                    raise diagnostic.refuse("ticket_expired")
                token = self.sign(identity(session.user, session.device), {"roomJoin": True, "room": sfu_room,
                                  "canPublish": True, "canSubscribe": True, "canPublishSources": ["microphone"],
                                  "canUpdateOwnMetadata": False, "canPublishData": False})
                if room_id not in self.room_tickets:
                    self.room_tickets[room_id] = {}
                    self.epochs[room_id] = epoch
                    self.cleanups[room_id] = False
                self.room_tickets[room_id][session.user] = Ticket(
                    session, int(time.time()) + ISSUE_TTL, fingerprint(token), epoch, member_event_id, room_id=room_id)
                self._remember_dynamic_sfu(room_id)
        except SynapseError:
            if (room_id not in self.room.room_ids
                    and not self.room_tickets.get(room_id)
                    and not self.cleanups.get(room_id)):
                self.room_tickets.pop(room_id, None)
                self.epochs.pop(room_id, None)
                self.cleanups.pop(room_id, None)
            raise
        except Exception:
            if (room_id not in self.room.room_ids
                    and not self.room_tickets.get(room_id)
                    and not self.cleanups.get(room_id)):
                self.room_tickets.pop(room_id, None)
                self.epochs.pop(room_id, None)
                self.cleanups.pop(room_id, None)
            raise SynapseError(503, "RTC admission unavailable") from None
        request.setHeader(b"Cache-Control", b"no-store")
        diagnostic.kind = "issued"
        return 200, {"url": SFU, "jwt": token}

    async def admit(self, request, *, diagnostic):
        header = request.getHeader("X-RTC-Authorization") or ""
        query = request.getHeader("X-RTC-Token") or ""
        if header and (not header.startswith("Bearer ") or (query and header[7:] != query)):
            raise diagnostic.refuse("ambiguous_credentials")
        token = header.removeprefix("Bearer ") if header else query
        diagnostic.kind = "jwt_rejected" if token else "missing_credentials"
        claims = self.claims(token)
        sfu_room = claims["video"]["room"]
        if sfu_room.startswith(NATIVE_PREFIX):
            room_id = self._room_for_sfu(sfu_room)
            if room_id is None:
                raise diagnostic.refuse("room_mismatch")
            async with self._room_guard(room_id):
                tickets = self.room_tickets.get(room_id)
                if tickets is None:
                    raise diagnostic.refuse("stale_or_unbound_ticket")
                candidate = next((ticket for ticket in tickets.values()
                                  if identity(ticket.session.user, ticket.session.device) == claims["sub"]), None)
                if candidate is not None:
                    diagnostic.actor = actor(candidate.session.user, self.room.bot)
                diagnostic.kind = "room_epoch"
                try:
                    epoch, _ = await self.reconcile_locked(room_id)
                except Exception:
                    raise denied() from None
                tickets = self.room_tickets.get(room_id) or {}
                expected = next((ticket for ticket in tickets.values()
                                 if identity(ticket.session.user, ticket.session.device) == claims["sub"]), None)
                if expected is not None:
                    diagnostic.actor = actor(expected.session.user, self.room.bot)
                if (epoch is None or expected is None or tickets.get(expected.session.user) != expected
                        or expected.expires <= time.time() or not hmac.compare_digest(expected.fingerprint, fingerprint(token))):
                    raise diagnostic.refuse("stale_or_unbound_ticket")
            diagnostic.kind = "native_admitted"
        else:
            diagnostic.kind = "scoped_admitted"
        request.setHeader(b"X-RTC-Bearer", f"Bearer {token}".encode("ascii"))
        return 200, {}
