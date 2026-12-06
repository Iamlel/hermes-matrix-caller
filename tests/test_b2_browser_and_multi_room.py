"""Item 3 (Element Web browser calling) and Item 2 (Track B2 multi-room opt-in v3) tests.

All network/Synapse/Twisted/LiveKit interactions are stubbed locally; Ed25519 signatures and
canonical JSON revisions are real."""

import asyncio
import base64
import copy
import hashlib
import hmac
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

import broker_stubs
from b1_support import (
    BOT,
    BOT_DEVICE,
    OWNER,
    PROFILE,
    ROOM_CLASSIC,
    ROOM_V12,
    ROOM_V12_DASH_UNDER,
    OwnerKeys,
    b64key,
    dm_key,
    room_v1,
    room_v2,
    write_json,
)
from matrix_caller import eligible, plugin, service
from matrix_caller.config import ConfigError, EligibleRoom, Recipient, load_settings
from matrix_caller.native_rtc import MEMBER_EVENT, NativeRoom, join_content, state_key
from matrix_caller.origin import OriginError
from matrix_caller.owner_trust import load_assignment, owner_join_expiry, owner_join_expiry_reason
from matrix_caller.store import CallStore
from matrix_caller.transport.matrixrtc import CallContext, MatrixRTCTransport
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_ring import RingSignaling
from matrix_caller.transport.rtc_signaling import Membership, SignalingError
from secret_route_support import secret_route  # noqa: F401  (opt-in pytest fixture)

TOKEN_BOT = "bot-token-synthetic"
TOKEN_OWNER = "owner-token-synthetic"
SIGNING = "synthetic-key: " + "s" * 40
ROOM_A = ROOM_V12
ROOM_B = ROOM_V12_DASH_UNDER
ROOM_C = ROOM_CLASSIC
RTC_CFG = {
    "server_name": PROFILE.server_name,
    "origin": PROFILE.origin,
    "sfu_url": PROFILE.sfu_url,
    "assignment_file": PROFILE.assignment_file,
}


@pytest.fixture
def stubs(monkeypatch):
    broker, rtc = broker_stubs.install(monkeypatch)
    return SimpleNamespace(broker=broker, rtc=rtc, SERVER=rtc.SERVER)


class Event:
    def __init__(self, event_id, content, wire):
        self.event_id, self.content, self._wire = event_id, content, wire

    def get_dict(self):
        return dict(self._wire)


class MultiRoomEnv:
    """Fake Synapse serving one or more rooms (v1, v2, or v3) around the real NativeBroker."""

    def __init__(self, stubs, tmp_path, *, version=3, rooms=None, owner_devices=("PHONE", "WEBDEV")):
        self.rtc, self.broker = stubs.rtc, stubs.broker
        self.server = stubs.SERVER
        self.owner, self.bot = f"@owner:{self.server}", f"@bot:{self.server}"
        self.rooms = tuple(rooms or (ROOM_A, ROOM_B))
        self.room_id = self.rooms[0]
        self.keys = OwnerKeys(user=self.owner, devices=owner_devices)
        self.version = version
        self.live_devices = set(owner_devices)
        self.room_states = {}
        self.tokens_rows = {}
        self.requests = []
        self.rpc = []

        if version == 1:
            room_data = {"version": 1, "room_id": self.room_id,
                         "devices": {self.owner: "PHONE", self.bot: "BOTDEV"}}
        elif version == 2:
            room_data = {"version": 2, "room_id": self.room_id,
                         "bot": {"user_id": self.bot, "device_id": "BOTDEV"},
                         "owner": {"user_id": self.owner, "master_key": self.keys.master_pub}}
        else:
            room_data = {"version": 3, "rooms": list(self.rooms),
                         "bot": {"user_id": self.bot, "device_id": "BOTDEV"},
                         "owner": {"user_id": self.owner, "master_key": self.keys.master_pub}}

        self.room_json = tmp_path / "room.json"
        self.room_json.write_text(json.dumps(room_data))
        sessions = {self.bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest()}
        if version == 1:
            sessions[self.owner] = hashlib.sha256(TOKEN_OWNER.encode()).hexdigest()
        self.sessions_json = tmp_path / "sessions.json"
        self.sessions_json.write_text(json.dumps(sessions))
        signing = tmp_path / "keys.yaml"
        signing.write_text(SIGNING)
        self.config = {
            "assignment": str(self.room_json),
            "sessions": str(self.sessions_json),
            "signing_key": str(signing),
        }
        self.mode_revision = hashlib.sha256(
            json.dumps(room_data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        for rid in self.rooms:
            self.build_state(rid)

    def build_state(self, room_id=None, *, owner_joins=(), bot_join=False, encrypted=True, extra_members=()):
        rid = room_id or self.room_id
        state = {
            ("m.room.create", ""): Event(f"$create_{rid}", {"m.federate": False}, {}),
            ("m.room.join_rules", ""): Event(f"$rules_{rid}", {"join_rule": "invite"}, {}),
            ("m.room.member", self.owner): Event(f"$m1_{rid}", {"membership": "join"}, {}),
            ("m.room.member", self.bot): Event(f"$m2_{rid}", {"membership": "join"}, {}),
        }
        if encrypted:
            state[("m.room.encryption", "")] = Event(f"$enc_{rid}", {"algorithm": self.rtc.ROOM_ENCRYPTION}, {})
        for user in extra_members:
            state[("m.room.member", user)] = Event(f"$mx_{rid}", {"membership": "join"}, {})
        for item in owner_joins:
            if len(item) == 2:
                device, event_id = item
                ev = self.join_event(rid, self.owner, device, event_id)
            else:
                device, event_id, ev = item
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.owner, device))] = ev
        if bot_join:
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.bot, "BOTDEV"))] = self.join_event(
                rid, self.bot, "BOTDEV", f"$bot_{rid}"
            )
        self.room_states[rid] = state

    def join_event(self, room_id, user, device, event_id, *, stamp=None):
        stamp = stamp or int(time.time() * 1000)
        room = self.rtc.NativeRoom(room_id, {user: device})
        content = self.rtc.join_content(room, user, device, stamp)
        wire = {
            "type": self.rtc.MEMBER_EVENT, "sender": user,
            "state_key": self.rtc.state_key(user, device),
            "origin_server_ts": stamp, "content": content,
        }
        return Event(event_id, content, wire)

    def web_join_event(self, room_id, user, device, event_id, *, stamp=None, **overrides):
        stamp = stamp or int(time.time() * 1000)
        content = {
            "application": "m.call",
            "call_id": "",
            "scope": "m.room",
            "device_id": device,
            "membershipID": f"web-{device}-1",
            "expires": 14_400_000,
            "focus_active": {"type": "livekit", "focus_selection": "oldest_membership"},
            "foci_preferred": [{
                "type": "livekit",
                "livekit_service_url": self.rtc.ORIGIN + "/",
                "livekit_alias": room_id,
            }],
            "rtc_backend_id": "lk-backend-1",
        }
        content.update(overrides)
        wire = {
            "type": self.rtc.MEMBER_EVENT,
            "sender": user,
            "state_key": self.rtc.state_key(user, device),
            "origin_server_ts": stamp,
            "content": content,
        }
        return Event(event_id, content, wire)

    def make(self):
        env = self
        store = SimpleNamespace()

        async def get_user_by_id(user):
            return SimpleNamespace(is_deactivated=False, locked=False, is_guest=False,
                                   is_shadow_banned=False, suspended=False, approved=True)

        async def get_device(user, device):
            return {"device_id": device, "user_id": user} if user == env.owner and device in env.live_devices else None

        async def get_e2e_cross_signing_key(user, kind):
            if user != env.owner:
                return None
            return copy.deepcopy({"master": env.keys.master_key, "self_signing": env.keys.self_signing}.get(kind))

        async def get_e2e_device_keys_and_signatures(query):
            ((user, device),) = query
            keys = env.keys.device_keys.get(device) if user == env.owner else None
            return {user: {device: SimpleNamespace(display_name=None, keys=copy.deepcopy(keys)) if keys else None}}

        async def simple_select_one(**kwargs):
            return env.tokens_rows.get(kwargs["keyvalues"]["id"])

        store.get_user_by_id = get_user_by_id
        store.get_device = get_device
        store.get_e2e_cross_signing_key = get_e2e_cross_signing_key
        store.get_e2e_device_keys_and_signatures = get_e2e_device_keys_and_signatures
        store.db_pool = SimpleNamespace(simple_select_one=simple_select_one)

        async def get_current_state(room, state_filter):
            return dict(env.room_states.get(room, {}))

        async def get_json(url):
            env.requests.append(url)
            return {"revision": env.mode_revision}

        async def post_json_get_json(url, body, headers=None):
            env.rpc.append((url, body))
            return {}

        http = SimpleNamespace(get_json=get_json, post_json_get_json=post_json_get_json)
        hs = SimpleNamespace(
            get_auth=lambda: SimpleNamespace(get_access_token_from_request=lambda request: request.token),
            get_datastores=lambda: SimpleNamespace(main=store),
            get_storage_controllers=lambda: SimpleNamespace(state=SimpleNamespace(get_current_state=get_current_state)),
            get_simple_http_client=lambda: http,
            get_reactor=lambda: None,
            hostname=env.server,
            config=SimpleNamespace(matrix_rtc=SimpleNamespace(transports=[])),
        )

        async def get_user_by_req(request, allow_guest=False):
            return request.requester

        api = SimpleNamespace(_hs=hs, get_user_by_req=get_user_by_req,
                              register_web_resource=lambda *a: None,
                              looping_background_call=lambda *a: None)
        return self.broker.NativeBroker(self.config, api)

    def request(self, user, device, token="t", body=None, *, headers_in=None):
        import zlib

        token_id = zlib.crc32(f"{user}|{device}".encode())
        self.tokens_rows[token_id] = (user, device, None, None)
        requester = SimpleNamespace(
            user=SimpleNamespace(to_string=lambda: user), device_id=device, access_token_id=token_id,
            app_service_id=None, is_guest=False, authenticated_entity=user, shadow_banned=False,
        )
        content = json.dumps(body if body is not None else {}).encode()
        headers_out = {}
        headers_in = dict(headers_in or {})
        return SimpleNamespace(
            token=token,
            requester=requester,
            args={},
            content=SimpleNamespace(read=lambda n: content[:n]),
            setHeader=lambda name, value: headers_out.__setitem__(name, value),
            getHeader=lambda name: headers_in.get(name),
            headers_out=headers_out,
        )


def claims_of(jwt):
    part = jwt.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


# ── Item 3: Element Web browser calling ──────────────────────────────────────────────────────────────────


async def test_broker_accepts_element_web_owner_membership(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    web_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$web1")
    env.build_state(ROOM_A, owner_joins=[("WEBDEV", "$web1", web_ev)])
    broker = env.make()
    epoch, calls = await broker.room_snapshot()
    assert epoch is not None
    assert dict(calls) == {env.owner: "$web1"}
    assert calls.devices == {env.owner: "WEBDEV"}

    # Optional m.call.intent="voice" is also accepted.
    voice_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$web2", **{"m.call.intent": "voice"})
    env.build_state(ROOM_A, owner_joins=[("WEBDEV", "$web2", voice_ev)])
    epoch2, calls2 = await broker.room_snapshot()
    assert epoch2 is not None and calls2[env.owner] == "$web2"


@pytest.mark.parametrize("mut", [
    lambda ev: ev.content["foci_preferred"][0].update(livekit_service_url="https://evil.example"),
    lambda ev: ev.content["foci_preferred"][0].update(livekit_alias=ROOM_C),
    lambda ev: ev.content.update(device_id="OTHERDEV"),
    lambda ev: ev.content.update(expires=14_405_001),
    lambda ev: ev.content.update(expires=0),
    lambda ev: ev.content.update(smuggled_key="nope"),
    lambda ev: ev.content.update(**{"m.call.intent": "screenshare"}),
    lambda ev: ev.content["focus_active"].update(focus_selection="unknown"),
    lambda ev: ev.content.update(created_ts=None),
    lambda ev: ev.content.update(rtc_backend_id=""),
])
async def test_broker_rejects_malformed_or_forged_browser_memberships(stubs, tmp_path, mut):
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    web_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$bad")
    mut(web_ev)
    web_ev._wire["content"] = web_ev.content
    env.build_state(ROOM_A, owner_joins=[("WEBDEV", "$bad", web_ev)])
    broker = env.make()
    _, calls = await broker.room_snapshot()
    assert env.owner not in calls


async def test_broker_rejects_browser_shape_for_bot_v1_and_untrusted_owner(stubs, tmp_path):
    # Bot cannot use browser shape (must stay on strict join_expiry).
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    bot_web = env.web_join_event(ROOM_A, env.bot, "BOTDEV", "$botweb")
    env.build_state(ROOM_A)
    env.room_states[ROOM_A][(env.rtc.MEMBER_EVENT, env.rtc.state_key(env.bot, "BOTDEV"))] = bot_web
    _, calls = await env.make().room_snapshot()
    assert env.bot not in calls

    # Untrusted owner device fails snapshot closed.
    env.keys.add_device("EVILWEB", cross_sign=False)
    env.live_devices.add("EVILWEB")
    evil_ev = env.web_join_event(ROOM_A, env.owner, "EVILWEB", "$evil")
    env.build_state(ROOM_A, owner_joins=[("EVILWEB", "$evil", evil_ev)])
    epoch, calls = await env.make().room_snapshot()
    assert epoch is None and dict(calls) == {}

    # v1 owner cannot use browser shape.
    (tmp_path / "v1").mkdir()
    env_v1 = MultiRoomEnv(stubs, tmp_path / "v1", version=1, rooms=(ROOM_A,), owner_devices=("PHONE",))
    v1_web = env_v1.web_join_event(ROOM_A, env_v1.owner, "PHONE", "$v1web")
    env_v1.build_state(ROOM_A, owner_joins=[("PHONE", "$v1web", v1_web)])
    _, calls_v1 = await env_v1.make().room_snapshot()
    assert env_v1.owner not in calls_v1


async def test_broker_prejoin_openid_flow_for_element_web_owner(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    env.build_state(ROOM_A)  # empty call.member state
    broker = env.make()

    # 1) Pre-join OpenID succeeds for cross-signed owner when room is valid and no call.member exists.
    d_oid = env.broker.Decision()
    status, openid = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner, diagnostic=d_oid)
    assert status == 200 and openid["token_type"] == "Bearer" and d_oid.kind == "issued"

    # 2) Pre-membership exchange BEFORE call.member appears succeeds for cross-signed owner with optional member_id.
    d_ex = env.broker.Decision()
    ex_status, ex_body = await broker.exchange(
        env.request(env.owner, "WEBDEV", body={
            "room": ROOM_A, "device_id": "WEBDEV", "openid_token": openid, "member_id": "web-WEBDEV-1",
        }),
        diagnostic=d_ex,
    )
    assert ex_status == 200 and ex_body["url"] == env.rtc.SFU and d_ex.kind == "issued"
    claims = claims_of(ex_body["jwt"])
    assert claims["sub"] == f"{env.owner}:WEBDEV" and claims["video"]["room"] == broker.room.sfu_room
    assert claims["video"]["canPublishSources"] == ["microphone"]
    assert claims["exp"] - claims["iat"] == env.broker.ISSUE_TTL
    assert any(url.endswith("/CreateRoom") and body == {"name": broker.room.sfu_room, "max_participants": 2}
               for url, body in env.rpc)
    assert broker.tickets[env.owner].member_event_id == ""

    # 3) admit() binds that minted pre-membership JWT BEFORE call.member appears.
    d_admit1 = env.broker.Decision()
    admit_req = env.request(env.owner, "WEBDEV", headers_in={"X-RTC-Authorization": f"Bearer {ex_body['jwt']}"})
    admit_status, _ = await broker.admit(admit_req, diagnostic=d_admit1)
    assert admit_status == 200 and d_admit1.kind == "native_admitted"

    # 4) Once the owner device publishes a valid browser call.member, reconcile() promotes/binds the ticket
    #    to that member_event_id and admit() still admits it.
    web_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$web_live")
    env.build_state(ROOM_A, owner_joins=[("WEBDEV", "$web_live", web_ev)])
    await broker.reconcile()
    assert broker.tickets[env.owner].member_event_id == "$web_live"
    d_admit2 = env.broker.Decision()
    admit_status2, _ = await broker.admit(admit_req, diagnostic=d_admit2)
    assert admit_status2 == 200 and d_admit2.kind == "native_admitted"

    # 5) Removing or replacing that membership evicts the ticket and deletes the SFU room.
    env.rpc.clear()
    env.build_state(ROOM_A)  # owner left
    await broker.reconcile()
    assert broker.tickets == {}
    assert any(url.endswith("/DeleteRoom") and body == {"room": broker.room.sfu_room} for url, body in env.rpc)
    d_stale = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.admit(admit_req, diagnostic=d_stale)
    assert d_stale.kind == "stale_or_unbound_ticket"

    # 6) Pre-membership ticket that never publishes call.member is evicted on reconcile() once expired.
    _, oid_exp = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner, diagnostic=env.broker.Decision())
    _, ex_exp = await broker.exchange(
        env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_exp}),
        diagnostic=env.broker.Decision(),
    )
    t_pre = broker.tickets[env.owner]
    assert t_pre.member_event_id == ""
    broker.room_tickets[ROOM_A][env.owner] = replace(t_pre, expires=int(time.time()) - 1)
    env.rpc.clear()
    await broker.reconcile()
    assert broker.tickets == {}
    assert any(url.endswith("/DeleteRoom") and body == {"room": broker.room.sfu_room} for url, body in env.rpc)


async def test_broker_refuses_prejoin_openid_when_conflicting_or_unauthorized(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,), owner_devices=("PHONE", "TABLET"))
    broker = env.make()

    # Another owner device is already live (PHONE): TABLET must NOT get pre-join OpenID.
    env.build_state(ROOM_A, owner_joins=[("PHONE", "$p")])
    d1 = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.issue_openid(env.request(env.owner, "TABLET"), env.owner, diagnostic=d1)
    assert d1.kind == "no_current_member_session"

    # Untrusted owner device refused at openid with session_binding even when room is empty.
    env.build_state(ROOM_A)
    env.keys.add_device("UNSIGNED", cross_sign=False)
    env.live_devices.add("UNSIGNED")
    d2 = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.issue_openid(env.request(env.owner, "UNSIGNED"), env.owner, diagnostic=d2)
    assert d2.kind == "session_binding"

    # Bot never gets pre-join OpenID without its own live call.member.
    d3 = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.issue_openid(env.request(env.bot, "BOTDEV", TOKEN_BOT), env.bot, diagnostic=d3)
    assert d3.kind == "no_current_member_session"

    # Room failing policy (unencrypted) refuses pre-join OpenID for owner.
    env.build_state(ROOM_A, encrypted=False)
    d4 = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=d4)
    assert d4.kind == "no_current_member_session"

    # v1 never gets pre-join OpenID when call.member is empty.
    (tmp_path / "v1").mkdir()
    env_v1 = MultiRoomEnv(stubs, tmp_path / "v1", version=1, rooms=(ROOM_A,), owner_devices=("PHONE",))
    env_v1.build_state(ROOM_A)
    d5 = env_v1.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await env_v1.make().issue_openid(env_v1.request(env_v1.owner, "PHONE", TOKEN_OWNER), env_v1.owner,
                                         diagnostic=d5)
    assert d5.kind == "no_current_member_session"


async def test_broker_exchange_refusal_diagnostic_codes(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,), owner_devices=("PHONE", "WEBDEV"))
    env.build_state(ROOM_A)
    broker = env.make()

    async def fresh_oid(dev="WEBDEV"):
        st, body = await broker.issue_openid(env.request(env.owner, dev), env.owner, diagnostic=env.broker.Decision())
        assert st == 200
        return body

    # 1) bad_member_id
    oid = await fresh_oid()
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid, "member_id": ""}),
            diagnostic=d,
        )
    assert d.kind == "bad_member_id"

    # 2) room_mismatch
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_C, "device_id": "WEBDEV", "openid_token": oid}),
            diagnostic=d,
        )
    assert d.kind == "room_mismatch"

    # 3) replayed ticket -> openid_unknown_or_used
    st, _ = await broker.exchange(
        env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st == 200
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid}),
            diagnostic=d,
        )
    assert d.kind == "openid_unknown_or_used"

    # 4) conflicting_device at exchange & eviction in reconcile()
    oid_web = await fresh_oid("WEBDEV")
    env.build_state(ROOM_A, owner_joins=[("PHONE", "$phone_live")])
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_web}),
            diagnostic=d,
        )
    assert d.kind == "conflicting_device"
    # Pre-membership ticket held by WEBDEV is also evicted if PHONE publishes call.member.
    env.build_state(ROOM_A)
    oid_web2 = await fresh_oid("WEBDEV")
    await broker.exchange(
        env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_web2}),
        diagnostic=env.broker.Decision(),
    )
    assert broker.tickets[env.owner].member_event_id == ""
    env.build_state(ROOM_A, owner_joins=[("PHONE", "$phone_conflict")])
    await broker.reconcile()
    assert broker.tickets == {}

    # 5) untrusted owner device revoked between openid and exchange -> device_untrusted
    env.build_state(ROOM_A)
    oid_dev = await fresh_oid("WEBDEV")
    env.live_devices.discard("WEBDEV")
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_dev}),
            diagnostic=d,
        )
    assert d.kind == "device_untrusted"
    env.live_devices.add("WEBDEV")

    # 6) invalid room policy -> epoch_none
    oid_ep = await fresh_oid("WEBDEV")
    env.build_state(ROOM_A, encrypted=False)
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_ep}),
            diagnostic=d,
        )
    assert d.kind == "epoch_none"
    env.build_state(ROOM_A)

    # 7) revoked session -> session_inactive
    oid_sess = await fresh_oid("WEBDEV")
    req_sess = env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_sess})
    env.tokens_rows.clear()
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(req_sess, diagnostic=d)
    assert d.kind == "session_inactive"

    # 8) expired ticket before exchange -> openid_expired
    oid_old = await fresh_oid("WEBDEV")
    key_old = env.broker.fingerprint(oid_old["access_token"])
    broker.openid[key_old] = replace(broker.openid[key_old], expires=int(time.time()) - 1)
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_old}),
            diagnostic=d,
        )
    assert d.kind == "openid_expired"

    # 9) ticket expires during CreateRoom -> ticket_expired
    oid_race = await fresh_oid("WEBDEV")
    orig_rpc = broker.room_rpc
    orig_mod_time = env.broker.time.time
    t0 = orig_mod_time()
    clock = {"now": t0}

    async def advance_during_create(op, grant, body):
        res = await orig_rpc(op, grant, body)
        if op == "CreateRoom":
            clock["now"] = t0 + env.broker.ISSUE_TTL + 5
        return res

    broker.room_rpc = advance_during_create
    env.broker.time.time = lambda: clock["now"]
    try:
        d = env.broker.Decision()
        with pytest.raises(broker_stubs.SynapseError):
            await broker.exchange(
                env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid_race}),
                diagnostic=d,
            )
        assert d.kind == "ticket_expired"
    finally:
        env.broker.time.time = orig_mod_time
        broker.room_rpc = orig_rpc

    # 10) synthetic pre-join ticket for bot or v1 -> no_membership_yet
    bot_tok = "B" * 43
    bot_req = env.request(env.bot, "BOTDEV", TOKEN_BOT)
    bot_sess = env.broker.Session(env.bot, "BOTDEV", bot_req.requester.access_token_id)
    broker.openid[env.broker.fingerprint(bot_tok)] = env.broker.Ticket(
        bot_sess, int(time.time()) + 45, env.broker.fingerprint(bot_tok), (), "", room_id=None
    )
    d = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.bot, "BOTDEV", TOKEN_BOT, body={
                "room": ROOM_A, "device_id": "BOTDEV",
                "openid_token": {"access_token": bot_tok, "expires_in": 45,
                                 "matrix_server_name": env.server, "token_type": "Bearer"},
            }),
            diagnostic=d,
        )
    assert d.kind == "no_membership_yet"

    (tmp_path / "v1_ex").mkdir()
    env_v1 = MultiRoomEnv(stubs, tmp_path / "v1_ex", version=1, rooms=(ROOM_A,), owner_devices=("PHONE",))
    env_v1.build_state(ROOM_A)
    b_v1 = env_v1.make()
    v1_tok = "V" * 43
    v1_req = env_v1.request(env_v1.owner, "PHONE", TOKEN_OWNER)
    v1_sess = env_v1.broker.Session(env_v1.owner, "PHONE", v1_req.requester.access_token_id)
    b_v1.openid[env_v1.broker.fingerprint(v1_tok)] = env_v1.broker.Ticket(
        v1_sess, int(time.time()) + 45, env_v1.broker.fingerprint(v1_tok), (), "", room_id=None
    )
    d_v1 = env_v1.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await b_v1.exchange(
            env_v1.request(env_v1.owner, "PHONE", TOKEN_OWNER, body={
                "room": ROOM_A, "device_id": "PHONE",
                "openid_token": {"access_token": v1_tok, "expires_in": 45,
                                 "matrix_server_name": env_v1.server, "token_type": "Bearer"},
            }),
            diagnostic=d_v1,
        )
    assert d_v1.kind == "no_membership_yet"


async def test_owner_join_expiry_reason_codes_and_metadata_only_logs(stubs, tmp_path, caplog):
    import logging

    now = int(time.time() * 1000)
    # Broker side
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    broker = env.make()
    b_room = broker.room.lab_room("WEBDEV", ROOM_A)
    base_broker_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$ok").get_dict() | {"event_id": "$ok"}
    exp, reason = env.broker.owner_join_expiry_reason(
        base_broker_ev, b_room, env.owner, "WEBDEV", armed_ms=now - 1000, now_ms=now + 10
    )
    assert exp is not None and reason == "ok"

    # Client owner_trust side
    master = b64key()
    p = write_json(tmp_path / "room.json", room_v2(room=ROOM_A, master=master))
    assign = load_assignment(p, PROFILE)
    c_room = assign.for_owner_device("WEBDEV", PROFILE, room_id=ROOM_A)
    base_client_ev = {
        "type": MEMBER_EVENT, "event_id": "$okc", "sender": OWNER,
        "state_key": state_key(OWNER, "WEBDEV"), "origin_server_ts": now,
        "content": {
            "application": "m.call", "call_id": "", "scope": "m.room", "device_id": "WEBDEV",
            "expires": 14_400_000,
            "focus_active": {"type": "livekit", "focus_selection": "oldest_membership"},
            "foci_preferred": [{"type": "livekit", "livekit_service_url": PROFILE.origin + "/", "livekit_alias": ROOM_A}],
        },
    }
    cexp, creason = owner_join_expiry_reason(
        base_client_ev, c_room, OWNER, "WEBDEV", armed_ms=now - 1000, now_ms=now + 10
    )
    assert cexp is not None and creason == "ok"

    cases = [
        (lambda e: e["content"].update(smuggled="SECRET_PAYLOAD"), "bad_keys"),
        (lambda e: e["content"]["foci_preferred"][0].update(livekit_service_url="https://evil.example/leak"), "bad_focus_url"),
        (lambda e: e["content"]["foci_preferred"][0].update(livekit_alias=ROOM_C), "bad_alias"),
        (lambda e: e["content"].update(expires=14_405_001), "bad_expires"),
        (lambda e: e["content"].update(**{"m.call.intent": "screenshare"}), "bad_intent"),
        (lambda e: e.update(state_key="_wrong_key"), "bad_state_key"),
        (lambda e: e.update(origin_server_ts=now + 5000), "stale_or_future_ts"),
        (lambda e: e.update(origin_server_ts=now - 10_000, content={**e["content"], "expires": 5_000}), "expired"),
    ]
    for mutate, expected_reason in cases:
        be = copy.deepcopy(base_broker_ev)
        mutate(be)
        b_res, b_r = env.broker.owner_join_expiry_reason(
            be, b_room, env.owner, "WEBDEV", armed_ms=None if expected_reason == "expired" else now - 1000, now_ms=now
        )
        assert (b_res, b_r) == (None, expected_reason)

        ce = copy.deepcopy(base_client_ev)
        mutate(ce)
        c_res, c_r = owner_join_expiry_reason(
            ce, c_room, OWNER, "WEBDEV", armed_ms=None if expected_reason == "expired" else now - 1000, now_ms=now
        )
        assert (c_res, c_r) == (None, expected_reason)

    # Metadata-only logs: broker room_snapshot and client parse_join emit fixed reason only (no content/URLs/room IDs).
    bad_ev = env.web_join_event(ROOM_A, env.owner, "WEBDEV", "$badlog")
    bad_ev.content["foci_preferred"][0]["livekit_service_url"] = "https://evil.example/secret-url"
    bad_ev._wire["content"] = bad_ev.content
    env.build_state(ROOM_A, owner_joins=[("WEBDEV", "$badlog", bad_ev)])
    with caplog.at_level(logging.INFO):
        await broker.room_snapshot()
    broker_logs = [rec.getMessage() for rec in caplog.records if "owner_join_rejected" in rec.getMessage()]
    assert any("reason=bad_focus_url" in msg for msg in broker_logs)
    for msg in broker_logs:
        assert "evil.example" not in msg and "secret-url" not in msg and ROOM_A not in msg and env.owner not in msg

    caplog.clear()
    sig = NativeSignaling(PROFILE.origin, "tok-secret-value", PROFILE.sfu_url, BOT, assign)
    try:
        sig.owner_devices = {"WEBDEV": SimpleNamespace(device_id="WEBDEV")}
        peer = Recipient("owner", OWNER, ROOM_A, device_id="", rtc_mode="native", owner_master_key=master)
        forged_client = copy.deepcopy(base_client_ev)
        forged_client["content"]["foci_preferred"][0]["livekit_service_url"] = "https://evil.example/secret-url"
        with caplog.at_level(logging.INFO):
            assert sig.parse_join(forged_client, peer, PROFILE.sfu_url, armed_ms=now - 1000, now_ms=now) is None
            sig.owner_devices = {}
            assert sig.parse_join(base_client_ev, peer, PROFILE.sfu_url, armed_ms=now - 1000, now_ms=now) is None
        client_logs = [rec.getMessage() for rec in caplog.records if "stage=parse_join" in rec.getMessage()]
        assert any("reason=bad_focus_url" in msg for msg in client_logs)
        assert any("reason=device_untrusted" in msg for msg in client_logs)
        for msg in client_logs:
            assert ("evil.example" not in msg and "secret-url" not in msg and ROOM_A not in msg
                    and OWNER not in msg and "tok-secret-value" not in msg)
    finally:
        await sig.close()


async def test_inbound_watcher_does_not_trigger_without_call_member_after_prejoin_exchange(stubs, tmp_path):
    # Even after a pre-membership broker exchange succeeds, InboundWatcher MUST NOT record a call
    # when room state has no valid call.member event.
    env = MultiRoomEnv(stubs, tmp_path, version=2, rooms=(ROOM_A,))
    env.build_state(ROOM_A)
    broker = env.make()
    _, oid = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner, diagnostic=env.broker.Decision())
    ex_st, _ = await broker.exchange(
        env.request(env.owner, "WEBDEV", body={"room": ROOM_A, "device_id": "WEBDEV", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert ex_st == 200 and broker.tickets[env.owner].member_event_id == ""

    master = b64key()
    home = tmp_path / "w_home"
    (home / "sessions").mkdir(parents=True)
    sf = home / "sessions" / "sessions.json"
    sf.write_text(json.dumps({dm_key(ROOM_A): {"session_key": dm_key(ROOM_A), "session_id": "sess-a"}}))
    sf.chmod(0o600)
    settings = load_settings(_raw_multi(master, (ROOM_A,)))
    store = CallStore(tmp_path / "w_empty.db")

    class EmptySig:
        bot_id = BOT
        sfu = PROFILE.sfu_url

        async def verify_room(self, p):
            pass

        async def sync(self, room, since=None):
            return ("s0", []) if since is None else ("s1", [])

        def parse_join(self, event, p, sfu, *, armed_ms, now_ms):
            return None

        async def verify_membership(self, room, member):
            raise AssertionError("must not verify membership when no call.member exists")

    watcher = service.InboundWatcher(
        signaling=EmptySig(), store=store, settings=settings, peer=settings.recipients["owner"],
        room=settings.eligible_rooms[0], home=home, clock=lambda: 100.0,
    )
    assert await watcher.poll() is None  # arm
    assert await watcher.poll() is None  # empty room -> nothing recorded
    assert store.claim_next(now=101.0) is None


async def test_native_signaling_parse_join_accepts_element_web_for_verified_owner_and_rejects_forged(tmp_path):
    master = b64key()
    path = write_json(tmp_path / "room.json", room_v2(room=ROOM_A, master=master))
    assignment = load_assignment(path, PROFILE)
    sig = NativeSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assignment)
    try:
        sig.owner_devices = {"WEBDEV": SimpleNamespace(device_id="WEBDEV")}
        peer = Recipient("owner", OWNER, ROOM_A, device_id="", rtc_mode="native", owner_master_key=master)
        now = int(time.time() * 1000)
        web_event = {
            "type": MEMBER_EVENT,
            "event_id": "$web_ev_1",
            "sender": OWNER,
            "state_key": state_key(OWNER, "WEBDEV"),
            "origin_server_ts": now,
            "content": {
                "application": "m.call",
                "call_id": "",
                "scope": "m.room",
                "device_id": "WEBDEV",
                "membershipID": "custom-web-id",
                "expires": 14_400_000,
                "focus_active": {"type": "livekit", "focus_selection": "oldest_membership"},
                "foci_preferred": [{
                    "type": "livekit",
                    "livekit_service_url": PROFILE.origin + "/",
                    "livekit_alias": ROOM_A,
                }],
                "rtc_backend_id": "lk-1",
            },
        }
        parsed = sig.parse_join(web_event, peer, PROFILE.sfu_url, armed_ms=now - 1000, now_ms=now + 100)
        assert parsed is not None
        assert parsed.event_id == "$web_ev_1" and parsed.identity == f"{OWNER}:WEBDEV"

        # Untrusted device is rejected.
        sig.owner_devices = {}
        assert sig.parse_join(web_event, peer, PROFILE.sfu_url, armed_ms=now - 1000, now_ms=now + 100) is None

        # Foreign focus URL is rejected even when device is verified.
        sig.owner_devices = {"WEBDEV": SimpleNamespace(device_id="WEBDEV")}
        forged = copy.deepcopy(web_event)
        forged["content"]["foci_preferred"][0]["livekit_service_url"] = "https://evil.example"
        assert sig.parse_join(forged, peer, PROFILE.sfu_url, armed_ms=now - 1000, now_ms=now + 100) is None

        # Direct owner_join_expiry check rejects wrong alias and unknown key.
        native_room = assignment.for_owner_device("WEBDEV", PROFILE)
        bad_alias = copy.deepcopy(web_event)
        bad_alias["content"]["foci_preferred"][0]["livekit_alias"] = ROOM_B
        assert owner_join_expiry(bad_alias, native_room, OWNER, "WEBDEV", armed_ms=now - 1000, now_ms=now) is None
        bad_key = copy.deepcopy(web_event)
        bad_key["content"]["extra"] = True
        assert owner_join_expiry(bad_key, native_room, OWNER, "WEBDEV", armed_ms=now - 1000, now_ms=now) is None
    finally:
        await sig.close()


# ── Item 2: Multi-room opt-in (room.json v3) ─────────────────────────────────────────────────────────────


def test_v3_assignment_loads_consistently_across_broker_scope_and_client(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=3, rooms=(ROOM_A, ROOM_B))
    scope = broker_stubs.load_scope()
    broker_assignment = stubs.broker.BrokerAssignment(env.room_json)
    scope_rooms, scope_rev = scope.read_assignment(env.room_json)

    # Same file with example.org users for client load_assignment.
    master = b64key()
    v3_client = {
        "version": 3,
        "rooms": [ROOM_A, ROOM_B],
        "bot": {"user_id": BOT, "device_id": BOT_DEVICE},
        "owner": {"user_id": OWNER, "master_key": master},
    }
    client_path = write_json(tmp_path / "client_v3.json", v3_client)
    loaded = load_assignment(client_path, PROFILE, owner_user_id=OWNER)
    client_scope_rooms, client_scope_rev = scope.read_assignment(client_path)

    assert broker_assignment.version == 3 and broker_assignment.room_ids == (ROOM_A, ROOM_B)
    assert scope_rooms == (ROOM_A, ROOM_B) and scope_rev == broker_assignment.revision == env.mode_revision
    assert loaded.version == 3 and loaded.room_ids == (ROOM_A, ROOM_B) and loaded.room_id == ROOM_A
    assert loaded.revision == client_scope_rev and client_scope_rooms == (ROOM_A, ROOM_B)
    assert loaded.sfu_room_for(ROOM_A) != loaded.sfu_room_for(ROOM_B)
    assert loaded.for_room(ROOM_B).focus()["livekit_alias"] == ROOM_B
    with pytest.raises(ValueError):
        loaded.sfu_room_for(ROOM_C)


@pytest.mark.parametrize("mut", [
    lambda d: d.update(rooms=[]),
    lambda d: d.update(rooms=[f"!r{i}" for i in range(33)]),
    lambda d: d.update(rooms=[ROOM_A, ROOM_A]),
    lambda d: d.update(rooms=["not-a-room"]),
    lambda d: d.update(rooms=["!abc", "!abc:example.org"]),
    lambda d: d.update(extra=1),
    lambda d: d.update(rooms=ROOM_A),
    lambda d: (d.pop("rooms"), d.update(room_id=ROOM_A)),
    lambda d: d["owner"].update(master_key="short"),
])
def test_v3_assignment_fails_closed_on_malformed_inputs(stubs, tmp_path, mut):
    master = b64key()
    base_client = {
        "version": 3,
        "rooms": [ROOM_A, ROOM_B],
        "bot": {"user_id": BOT, "device_id": BOT_DEVICE},
        "owner": {"user_id": OWNER, "master_key": master},
    }
    data_client = copy.deepcopy(base_client)
    mut(data_client)
    p_client = tmp_path / "bad_client.json"
    p_client.write_text(json.dumps(data_client))
    with pytest.raises(ValueError):
        load_assignment(p_client, PROFILE)

    base_broker = {
        "version": 3,
        "rooms": [ROOM_A, ROOM_B],
        "bot": {"user_id": f"@bot:{stubs.SERVER}", "device_id": "BOTDEV"},
        "owner": {"user_id": f"@owner:{stubs.SERVER}", "master_key": master},
    }
    data_broker = copy.deepcopy(base_broker)
    mut(data_broker)
    p_broker = tmp_path / "bad_broker.json"
    p_broker.write_text(json.dumps(data_broker))
    with pytest.raises(ValueError):
        stubs.broker.BrokerAssignment(p_broker)

    # Duplicate JSON keys refused by all three loaders.
    dup = tmp_path / "dup.json"
    dup.write_text('{"version": 3, "version": 3}')
    scope = broker_stubs.load_scope()
    for fn in (lambda p: load_assignment(p, PROFILE), stubs.broker.BrokerAssignment, scope.read_assignment):
        with pytest.raises(ValueError):
            fn(dup)


def test_rtc_scope_exact_slot_excludes_all_v3_rooms_and_preserves_v1_v2_compat():
    scope = broker_stubs.load_scope()
    body_a = json.dumps({"slot_id": "m.call#room", "room_id": ROOM_A}).encode()
    body_b = json.dumps({"slot_id": "m.call#room", "room_id": ROOM_B}).encode()
    body_c = json.dumps({"slot_id": "m.call#room", "room_id": ROOM_C}).encode()

    assert scope.exact_slot(body_a, (ROOM_A, ROOM_B)) is False
    assert scope.exact_slot(body_b, (ROOM_A, ROOM_B)) is False
    assert scope.exact_slot(body_c, (ROOM_A, ROOM_B)) is True
    # Single-room str compatibility.
    assert scope.exact_slot(body_a, ROOM_A) is False
    assert scope.exact_slot(body_b, ROOM_A) is True
    assert scope.exact_slot(body_a, None) is True


async def test_broker_multi_room_isolation_and_admission(stubs, tmp_path):
    env = MultiRoomEnv(stubs, tmp_path, version=3, rooms=(ROOM_A, ROOM_B))
    broker = env.make()
    assert broker.room.sfu_room_for(ROOM_A) != broker.room.sfu_room_for(ROOM_B)

    # Non-opted-in Room C is refused everywhere.
    assert (await broker.room_snapshot(ROOM_C))[0] is None

    # Owner calls in Room B (via Element Web pre-join flow).
    st, oid_b = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner,
                                          diagnostic=env.broker.Decision())
    assert st == 200
    web_b = env.web_join_event(ROOM_B, env.owner, "WEBDEV", "$web_b")
    env.build_state(ROOM_B, owner_joins=[("WEBDEV", "$web_b", web_b)], bot_join=True)
    st_ex_b, ex_b = await broker.exchange(
        env.request(env.owner, "WEBDEV", body={"room": ROOM_B, "device_id": "WEBDEV", "openid_token": oid_b}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex_b == 200
    assert claims_of(ex_b["jwt"])["video"]["room"] == broker.room.sfu_room_for(ROOM_B)

    # Bot joins Room A and gets a Room A ticket (bound to Room A).
    env.build_state(ROOM_A, bot_join=True)
    # Remove bot from Room B so bot has exactly one live room for issue_openid.
    env.build_state(ROOM_B, owner_joins=[("WEBDEV", "$web_b", web_b)], bot_join=False)
    st_bot, oid_bot_a = await broker.issue_openid(env.request(env.bot, "BOTDEV", TOKEN_BOT), env.bot,
                                                  diagnostic=env.broker.Decision())
    assert st_bot == 200
    # Bound Room A ticket cannot be exchanged for Room B.
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.bot, "BOTDEV", TOKEN_BOT,
                        body={"room": ROOM_B, "device_id": "BOTDEV", "openid_token": oid_bot_a}),
            diagnostic=env.broker.Decision(),
        )
    # Re-issue and exchange for Room A.
    _, oid_bot_a2 = await broker.issue_openid(env.request(env.bot, "BOTDEV", TOKEN_BOT), env.bot,
                                              diagnostic=env.broker.Decision())
    st_ex_a, ex_a = await broker.exchange(
        env.request(env.bot, "BOTDEV", TOKEN_BOT,
                    body={"room": ROOM_A, "device_id": "BOTDEV", "openid_token": oid_bot_a2}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex_a == 200
    assert claims_of(ex_a["jwt"])["video"]["room"] == broker.room.sfu_room_for(ROOM_A)

    # Exchange for non-opted-in Room C is refused.
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_C, "device_id": "WEBDEV", "openid_token": oid_bot_a2}),
            diagnostic=env.broker.Decision(),
        )

    # Both tickets admit cleanly to their own rooms.
    admit_a_st, _ = await broker.admit(
        env.request(env.bot, "BOTDEV", headers_in={"X-RTC-Authorization": f"Bearer {ex_a['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    admit_b_st, _ = await broker.admit(
        env.request(env.owner, "WEBDEV", headers_in={"X-RTC-Authorization": f"Bearer {ex_b['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    assert admit_a_st == 200 and admit_b_st == 200

    # Invalidating Room A clears ONLY Room A's ticket; Room B's ticket survives and still admits!
    env.rpc.clear()
    env.build_state(ROOM_A, encrypted=False)
    await broker.reconcile()
    assert broker.room_tickets[ROOM_A] == {}
    assert env.owner in broker.room_tickets[ROOM_B]
    deleted_rooms = [body["room"] for url, body in env.rpc if url.endswith("/DeleteRoom")]
    assert broker.room.sfu_room_for(ROOM_A) in deleted_rooms
    assert broker.room.sfu_room_for(ROOM_B) not in deleted_rooms

    # Room A JWT now fails admit; Room B JWT still succeeds.
    with pytest.raises(broker_stubs.SynapseError):
        await broker.admit(
            env.request(env.bot, "BOTDEV", headers_in={"X-RTC-Authorization": f"Bearer {ex_a['jwt']}"}),
            diagnostic=env.broker.Decision(),
        )
    admit_b_after, _ = await broker.admit(
        env.request(env.owner, "WEBDEV", headers_in={"X-RTC-Authorization": f"Bearer {ex_b['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    assert admit_b_after == 200


def _make_home(tmp_path, master, rooms=(ROOM_A, ROOM_B)):
    home = tmp_path / "home"
    for rel in ("prompts", "vosk", "espeak"):
        (home / rel).mkdir(parents=True)
    if len(rooms) > 1:
        assign = {"version": 3, "rooms": list(rooms),
                  "bot": {"user_id": BOT, "device_id": BOT_DEVICE},
                  "owner": {"user_id": OWNER, "master_key": master}}
    else:
        assign = room_v2(room=rooms[0], master=master)
    write_json(home / "rtc-native" / "room.json", assign)
    write_json(home / "rtc-native" / "bot.json", {"mxid": BOT, "device": BOT_DEVICE, "token": "rtc-tok"})
    return home


def _raw_multi(master, rooms=(ROOM_A, ROOM_B)):
    return {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": rooms[0],
                                 "owner_master_key": master, "rtc_mode": "native"}},
        "default_recipient": "owner",
        "transport": "matrixrtc",
        "rtc": dict(RTC_CFG),
        "eligible_rooms": [{"room_id": r, "enabled": True} for r in rooms],
        "ring": {"enabled": True, "inbound": True},
        "auth": {"verifier": "mental_math", "mode": "env", "rule_env": "TEST_CALLER_RULE",
                 "inputs": {"a": 4}, "answer_digits": [4, 4], "max_attempts": 3},
        "speech": {"prompt_pack_dir": "prompts", "vosk_model_dir": "vosk", "espeak_root": "espeak"},
    }


def test_multi_room_plan_service_bound_origin_plugin_and_origin_refusal(tmp_path, monkeypatch, secret_route):
    master = b64key()
    home = _make_home(tmp_path, master, rooms=(ROOM_A, ROOM_B))
    binding = service.ProfileBinding(home, home / "plugins" / "matrix-caller")
    settings = load_settings(_raw_multi(master, (ROOM_A, ROOM_B)))
    text_env = {
        "MATRIX_ACCESS_TOKEN": "text-tok",
        "MATRIX_DEVICE_ID": "TEXTDEV",
        "MATRIX_ALLOWED_ROOMS": f"{ROOM_A},{ROOM_B}",
        "MATRIX_ALLOWED_USERS": OWNER,
        "MATRIX_E2EE_MODE": "required",
    }
    # Synthetic test-only rule, delivered through Hermes's scoped helper or, genuinely standalone, the environment.
    with secret_route.secrets({"TEST_CALLER_RULE": "(a * 7 + 3) % 10000"}) as env:
        plan = service.plan_service(binding, settings, env, text_env)
        assert plan.eligible.room_id == ROOM_A
        assert tuple(r.room_id for r in plan.eligible_rooms) == (ROOM_A, ROOM_B)
        assert plan.assignment.version == 3 and plan.assignment.room_ids == (ROOM_A, ROOM_B)

        # Missing second room from MATRIX_ALLOWED_ROOMS fails closed.
        with pytest.raises(ConfigError, match="typed rooms"):
            service.plan_service(binding, settings, env, {**text_env, "MATRIX_ALLOWED_ROOMS": ROOM_A})

        # Missing second room from room.json fails closed.
        write_json(home / "rtc-native" / "room.json", room_v2(room=ROOM_A, master=master))
        with pytest.raises(ConfigError, match="master key and room"):
            service.plan_service(binding, settings, env, text_env)

    # bound_origin resolves both Room A and Room B with distinct fingerprints, and rejects Room C.
    recipient = settings.recipients["owner"]
    ra, fpa = eligible.bound_origin(settings, dm_key(ROOM_A), "matrix", recipient)
    rb, fpb = eligible.bound_origin(settings, dm_key(ROOM_B), "matrix", recipient)
    assert (ra, rb) == (ROOM_A, ROOM_B) and fpa != fpb
    with pytest.raises(OriginError):
        eligible.bound_origin(settings, dm_key(ROOM_C), "matrix", recipient)

    # plugin.call_me binds whichever opted-in room originated the request, and refuses Room C.
    for target in (ROOM_A, ROOM_B):
        store = CallStore(tmp_path / f"calls_{target[-4:]}.db")
        ctx = SimpleNamespace(session_surface=lambda: "matrix", current_cron_execution=lambda: None)
        monkeypatch.setattr(plugin, "_route_key", lambda t=target: dm_key(t))
        caller = plugin.CallerPlugin(ctx, settings, None, lambda s=store: s)
        res = json.loads(caller.call_me({"reason": "multi-room test"}, session_id="sess-1"))
        rec = store.get(res["call_id"])
        assert (rec.target_room_id, rec.origin_room_id, rec.direction) == (target, target, "ring")
        assert service.origin_refusal(rec, settings, (ROOM_A, ROOM_B)) is None
        other = ROOM_B if target == ROOM_A else ROOM_A
        assert service.origin_refusal(rec, settings, (other,)) == "origin_room_mismatch"

    store_c = CallStore(tmp_path / "calls_c.db")
    ctx_c = SimpleNamespace(session_surface=lambda: "matrix", current_cron_execution=lambda: None)
    monkeypatch.setattr(plugin, "_route_key", lambda: dm_key(ROOM_C))
    caller_c = plugin.CallerPlugin(ctx_c, settings, None, lambda: store_c)
    res_c = json.loads(caller_c.call_me({"reason": "nope"}, session_id="sess-c"))
    assert "error" in res_c and "call_id" not in res_c


async def test_multi_room_transport_native_signaling_and_inbound_watcher(tmp_path):
    master = b64key()
    v3_path = write_json(tmp_path / "room_v3.json", {
        "version": 3,
        "rooms": [ROOM_A, ROOM_B],
        "bot": {"user_id": BOT, "device_id": BOT_DEVICE},
        "owner": {"user_id": OWNER, "master_key": master},
    })
    assignment = load_assignment(v3_path, PROFILE)
    settings = load_settings(_raw_multi(master, (ROOM_A, ROOM_B)))
    peer = settings.recipients["owner"]

    # 1) NativeSignaling multi-room checks: check_room, member_event, token, prepare_media, sync_rooms.
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assignment)
    try:
        sig.check_room(ROOM_A)
        sig.check_room(ROOM_B)
        with pytest.raises(SignalingError):
            sig.check_room(ROOM_C)

        # member_event writes livekit_alias == ROOM_B.
        written = {}

        async def fake_request(method, path, *, query=None, body=None):
            written["call"] = (method, path, query, body)
            if path.endswith("/openid/request_token"):
                return {"access_token": "A" * 43, "expires_in": 45,
                        "matrix_server_name": PROFILE.server_name, "token_type": "Bearer"}
            return {"event_id": "$bot_join_b"}

        sig.request = fake_request
        ev_id = await sig.member_event(ROOM_B, MEMBER_EVENT, "m1", "join")
        assert ev_id == "$bot_join_b"
        assert written["call"][3]["foci_preferred"][0]["livekit_alias"] == ROOM_B

        # token() verifies grant["room"] == assignment.sfu_room_for(ROOM_B).
        def make_jwt(sfu_room):
            hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
            body_b = base64.urlsafe_b64encode(json.dumps({
                "sub": f"{BOT}:{BOT_DEVICE}",
                "video": {"room": sfu_room, "roomJoin": True},
            }).encode()).decode().rstrip("=")
            sig_b = base64.urlsafe_b64encode(hmac.digest(b"k" * 32, b"x", "sha256")).decode().rstrip("=")
            return f"{hdr}.{body_b}.{sig_b}"

        async def post_ok(url, json=None):
            return httpx.Response(200, json={"url": PROFILE.sfu_url, "jwt": make_jwt(assignment.sfu_room_for(ROOM_B))},
                                  request=httpx.Request("POST", PROFILE.origin + url))

        sig.exchange.post = post_ok
        ident, tok = await sig.token(ROOM_B, "m1")
        assert ident == f"{BOT}:{BOT_DEVICE}" and tok

        # Rejects wrong room's SFU grant (Room A grant returned when asking for Room B).
        async def post_wrong_room(url, json=None):
            return httpx.Response(200, json={"url": PROFILE.sfu_url, "jwt": make_jwt(assignment.sfu_room_for(ROOM_A))},
                                  request=httpx.Request("POST", PROFILE.origin + url))

        sig.exchange.post = post_wrong_room
        with pytest.raises(SignalingError):
            await sig.token(ROOM_B, "m1")

        # prepare_media binds NativeCallKeys to peer.room_id (ROOM_B, not ROOM_A).
        fake_dev = SimpleNamespace(device_id="WEBDEV", user_id=OWNER, identity_key="c", signing_key="e")

        async def verified_devices(user_id, *, pinned_master):
            return [fake_dev]

        async def _noop_close():
            return None

        sig.crypto = SimpleNamespace(verified_devices=verified_devices, close=_noop_close)
        await sig.prepare_media(replace(peer, room_id=ROOM_B, device_id="WEBDEV"))
        assert sig.media_keys.room == ROOM_B
        sig.end_media()
        sig.crypto = None

        # sync_rooms validates initial sync, incremental per-room events, leave, and limited.
        aux_seen = []

        async def fake_aux(res):
            aux_seen.append(res["next_batch"])

        sig.sync_auxiliary = fake_aux
        responses = iter([
            {"next_batch": "b0", "rooms": {"join": {ROOM_A: {}, ROOM_B: {}}}},
            {"next_batch": "b1", "rooms": {"join": {ROOM_B: {"timeline": {"events": [{"type": "m.dummy"}]},
                                                             "state": {"events": []}}}}},
            {"next_batch": "b2", "rooms": {"leave": {ROOM_A: {}}}},
            {"next_batch": "b3", "rooms": {"join": {ROOM_A: {"timeline": {"events": [], "limited": True}}}}},
        ])

        async def sync_req(method, path, *, query=None, body=None):
            return next(responses)

        sig.request = sync_req
        nb0, ev0 = await sig.sync_rooms([ROOM_A, ROOM_B])
        assert nb0 == "b0" and ev0 == {ROOM_A: [], ROOM_B: []} and aux_seen == ["b0"]
        nb1, ev1 = await sig.sync_rooms([ROOM_A, ROOM_B], nb0)
        assert nb1 == "b1" and ev1[ROOM_A] == [] and ev1[ROOM_B] == [{"type": "m.dummy"}]
        with pytest.raises(SignalingError):
            await sig.sync_rooms([ROOM_A, ROOM_B], nb1)
        with pytest.raises(SignalingError):
            await sig.sync_rooms([ROOM_A, ROOM_B], nb1)

        # 2) MatrixRTCTransport enforces allowed_rooms and updates peer.room_id to target_room_id.
        async def hang_req(method, path, *, query=None, body=None):
            await asyncio.sleep(10)
            return {}

        sig.request = hang_req
        transport = MatrixRTCTransport(sig, [peer], allowed_rooms=(ROOM_A, ROOM_B))
        transport.expect_call(CallContext("c-bad", direction="rendezvous", target_room_id=ROOM_C))
        with pytest.raises(SignalingError, match="not an allowed room"):
            await transport.place_call(OWNER)

        transport.expect_call(CallContext("c-ok", direction="rendezvous", target_room_id=ROOM_B))
        call = await transport.place_call(OWNER)
        try:
            assert call._peer.room_id == ROOM_B
        finally:
            await call.hangup()
    finally:
        await sig.close()

    # 3) InboundWatcher multi-room: calling in Room B binds Room B's session & policy.
    home = tmp_path / "watcher_home"
    (home / "sessions").mkdir(parents=True)
    sessions_file = home / "sessions" / "sessions.json"
    sessions_file.write_text(json.dumps({
        dm_key(ROOM_A): {"session_key": dm_key(ROOM_A), "session_id": "sess-room-a"},
        dm_key(ROOM_B): {"session_key": dm_key(ROOM_B), "session_id": "sess-room-b"},
    }))
    sessions_file.chmod(0o600)
    store = CallStore(tmp_path / "watcher.db")

    def make_web_join(room_id, event_id):
        return {
            "type": MEMBER_EVENT, "event_id": event_id, "sender": OWNER,
            "state_key": state_key(OWNER, "WEBDEV"), "origin_server_ts": int(time.time() * 1000),
            "content": {
                "application": "m.call", "call_id": "", "scope": "m.room", "device_id": "WEBDEV",
                "expires": 14_400_000,
                "focus_active": {"type": "livekit", "focus_selection": "oldest_membership"},
                "foci_preferred": [{"type": "livekit", "livekit_service_url": PROFILE.origin, "livekit_alias": room_id}],
            },
        }

    verified_rooms = []
    verified_memberships = []
    sync_batches = [
        lambda: ("s1", {ROOM_A: [], ROOM_B: [make_web_join(ROOM_B, "$join_in_b")]}),
    ]

    class StubMultiSig:
        bot_id = BOT
        sfu = PROFILE.sfu_url

        async def verify_room(self, p):
            verified_rooms.append(p.room_id)

        async def sync_rooms(self, rooms, since=None):
            if since is None:
                return "s0", {r: [] for r in rooms}
            return sync_batches.pop(0)()

        def parse_join(self, event, p, sfu, *, armed_ms, now_ms):
            room = assignment.for_owner_device("WEBDEV", PROFILE, room_id=p.room_id)
            exp = owner_join_expiry(event, room, OWNER, "WEBDEV", armed_ms=armed_ms, now_ms=now_ms)
            if exp is None:
                return None
            return Membership(event["event_id"], MEMBER_EVENT, f"{OWNER}:WEBDEV", f"{OWNER}:WEBDEV", exp)

        async def verify_membership(self, room_id, member):
            verified_memberships.append((room_id, member.event_id))

    watcher = service.InboundWatcher(
        signaling=StubMultiSig(), store=store, settings=settings, peer=peer,
        room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 500.0,
    )
    assert await watcher.poll() is None  # arms both rooms
    assert verified_rooms == [ROOM_A, ROOM_B]
    found = await watcher.poll()
    assert found is not None
    rec, member = found
    assert (rec.direction, rec.target_room_id, rec.origin_room_id) == ("inbound", ROOM_B, ROOM_B)
    assert (rec.origin.session_id, rec.origin.route_key) == ("sess-room-b", dm_key(ROOM_B))
    assert rec.room_policy_fingerprint == eligible.policy_fingerprint(settings, settings.eligible_rooms[1], peer)
    assert verified_memberships == [(ROOM_B, "$join_in_b")]
    assert service.origin_refusal(rec, settings, (ROOM_A, ROOM_B)) is None

    # Simultaneous joins in Room A and Room B are refused (ambiguous).
    watcher.reset()
    sync_batches.append(lambda: ("s2", {ROOM_A: [make_web_join(ROOM_A, "$join_in_a")],
                                        ROOM_B: [make_web_join(ROOM_B, "$join_in_b2")]}))
    assert await watcher.poll() is None  # re-arm
    assert await watcher.poll() is None  # refused & reset
    assert watcher.since is None


def test_v1_and_v2_backward_compatibility_preserved(stubs, tmp_path):
    scope = broker_stubs.load_scope()
    for version in (1, 2):
        d = tmp_path / f"v{version}"
        d.mkdir()
        env = MultiRoomEnv(stubs, d, version=version, rooms=(ROOM_A,))
        room_str, rev = scope.read_assignment(env.room_json)
        assert isinstance(room_str, str) and room_str == ROOM_A and rev == env.mode_revision
        broker = env.make()
        assert broker.room.version == version and broker.room.room_ids == (ROOM_A,)
        assert broker.tickets is broker.room_tickets[ROOM_A]

    p1 = write_json(tmp_path / "c1.json", room_v1(room=ROOM_A))
    p2 = write_json(tmp_path / "c2.json", room_v2(room=ROOM_A, master=b64key()))
    a1 = load_assignment(p1, PROFILE, owner_user_id=OWNER)
    a2 = load_assignment(p2, PROFILE, owner_user_id=OWNER)
    assert a1.version == 1 and a1.room_ids == (ROOM_A,)
    assert a2.version == 2 and a2.room_ids == (ROOM_A,)


# ── Attempt 3: media-key diagnostics (metadata-only, zero behavior change) ───────────────────────────────


def test_parse_key_message_reason_reports_fixed_codes_without_changing_parse_key_message():
    from matrix_caller.transport.rtc_native_crypto import (
        media_key_message,
        parse_key_message,
        parse_key_message_reason,
    )

    now = time.time_ns() // 1_000_000
    after = now - 500
    raw_key = b"\x2a" * 32
    valid = media_key_message(ROOM_A, OWNER, "WEBDEV", raw_key, now)
    parsed, reason = parse_key_message_reason(valid, ROOM_A, OWNER, "WEBDEV", after, now)
    assert reason == "none" and parsed == (now, 0, raw_key)
    assert parse_key_message(valid, ROOM_A, OWNER, "WEBDEV", after, now) == (now, 0, raw_key)

    cases = [
        ("not-a-dict", "bad_keys_shape"),
        ({**valid, "room_id": ROOM_B}, "bad_room"),
        ({k: v for k, v in valid.items() if k != "device_id"}, "bad_device"),
        ({**valid, "device_id": "OTHER"}, "bad_device"),
        ({**valid, "session": {"application": "m.other"}}, "bad_session"),
        ({**valid, "call_id": "nonempty"}, "bad_call_id"),
        ({**valid, "member": {"id": f"{OWNER}:WEBDEV", "claimed_device_id": "WRONG"}}, "bad_member"),
        ({**valid, "keys": [{"index": 0, "key": valid["keys"]["key"]}]}, "bad_keys_shape"),
        ({k: v for k, v in valid.items() if k != "sent_ts"}, "bad_keys_shape"),
        ({**valid, "sent_ts": after - 5000}, "bad_sent_ts_window"),
        ({**valid, "sent_ts": now + 20_000}, "bad_sent_ts_window"),
        ({**valid, "keys": {"index": 255, "key": valid["keys"]["key"]}}, "bad_index"),
        ({**valid, "keys": {"index": -1, "key": valid["keys"]["key"]}}, "bad_index"),
        ({**valid, "keys": {"index": 0, "key": valid["keys"]["key"].rstrip("=")}}, "bad_key_len"),
        ({**valid, "keys": {"index": 0, "key": "!" * 44}}, "bad_key_len"),
        ({**valid, "keys": {"index": 0, "key": base64.b64encode(b"x" * 31).decode("ascii")}}, "bad_key_len"),
    ]
    for payload, expected_reason in cases:
        res, code = parse_key_message_reason(payload, ROOM_A, OWNER, "WEBDEV", after, now)
        assert (res, code) == (None, expected_reason)
        assert parse_key_message(payload, ROOM_A, OWNER, "WEBDEV", after, now) is None


async def test_native_call_keys_diagnostics_counters_sync_moved_and_zero_secrets_in_logs(monkeypatch, caplog):
    import logging
    from mautrix.types import ToDeviceEvent
    from matrix_caller.transport.rtc_native_crypto import KEY_EVENT, NativeCallKeys, media_key_message

    monkeypatch.setattr(ToDeviceEvent, "deserialize", classmethod(lambda cls, data: data))

    secret_key_b64 = base64.b64encode(b"\xab" * 32).decode("ascii")
    secret_sender_key = "CURVE25519_SECRET_SENDER_KEY_999"
    secret_ciphertext = "OLM_SECRET_CIPHERTEXT_BLOB_888"
    secret_batch_1 = "next_batch_secret_token_alpha"
    secret_batch_2 = "next_batch_secret_token_beta"

    dev_web = SimpleNamespace(user_id=OWNER, device_id="WEBDEV", signing_key="ED_WEB", identity_key=secret_sender_key)
    dev_phone = SimpleNamespace(user_id=OWNER, device_id="PHONE", signing_key="ED_PH", identity_key="CURVE_PHONE")

    async def fake_decrypt(event):
        payload = event["_plain"]
        return SimpleNamespace(
            type=payload["type"],
            keys=SimpleNamespace(ed25519=dev_web.signing_key),
            content=SimpleNamespace(serialize=lambda c=payload["content"]: c),
        )

    crypto = SimpleNamespace(
        record={"mxid": BOT, "device": BOT_DEVICE},
        machine=SimpleNamespace(_decrypt_olm_event=fake_decrypt),
    )
    keys = NativeCallKeys(crypto, ROOM_A, candidate_devices=[dev_web, dev_phone])
    assert keys.diag.expected_candidates == 2 and keys.diag.peer_in_candidates is False
    keys.bind("WEBDEV")
    assert keys.diag.peer_in_candidates is True

    # Sync batch movement tracking (boolean only; never logs the token).
    assert keys.diag.sync_next_batch_moved is False
    keys.record_sync_batch(secret_batch_1)
    assert keys.diag.sync_next_batch_moved is False
    keys.record_sync_batch(secret_batch_1)
    assert keys.diag.sync_next_batch_moved is False
    keys.record_sync_batch(secret_batch_2)
    assert keys.diag.sync_next_batch_moved is True

    now = time.time_ns() // 1_000_000
    bad_array_payload = media_key_message(ROOM_A, OWNER, "WEBDEV", b"\xab" * 32, now)
    bad_array_payload["keys"] = [{"index": 0, "key": secret_key_b64}]
    bad_room_payload = media_key_message(ROOM_B, OWNER, "WEBDEV", b"\xab" * 32, now)

    def enc_ev(sender_key, plain):
        return {
            "type": "m.room.encrypted",
            "sender": OWNER,
            "content": {"algorithm": "m.olm.v1.curve25519-aes-sha2", "sender_key": sender_key,
                        "ciphertext": secret_ciphertext},
            "_plain": plain,
        }

    await keys.ingest([
        {"type": "m.dummy", "sender": OWNER, "content": {}},
        enc_ev("UNKNOWN_SENDER_KEY", {"type": KEY_EVENT, "content": {}}),
        enc_ev(secret_sender_key, {"type": "m.room_key", "content": {}}),
        enc_ev(secret_sender_key, {"type": KEY_EVENT, "content": bad_array_payload}),
        enc_ev(secret_sender_key, {"type": KEY_EVENT, "content": bad_room_payload}),
    ])
    assert not keys.ready.is_set()
    assert keys.diag.to_device_events == 5
    assert keys.diag.encrypted_events == 4
    assert keys.diag.sender_key_matched == 3
    assert keys.diag.olm_decrypted == 3
    assert keys.diag.decrypted_type_class == "key_event"
    assert keys.diag.first_parse_reject == "bad_keys_shape"  # preserved from first rejection

    with caplog.at_level(logging.INFO):
        keys.log_diagnostics(trigger="timeout")
        keys.log_diagnostics(trigger="call_end")
        keys.log_diagnostics(trigger="call_end")  # idempotent on duplicate call_end

    lines = [rec.getMessage() for rec in caplog.records if "rtc_media_keys" in rec.getMessage()]
    assert len(lines) == 2
    assert "trigger=timeout" in lines[0]
    assert "trigger=call_end" in lines[1]
    expected_tail = (
        "to_device=5 encrypted=4 sender_matched=3 olm_decrypted=3 "
        "decrypted_type=key_event first_reject=bad_keys_shape "
        "js_attempted=1 js_accepted=0 first_js_reject=bad_extra_keys "
        "candidates=2 peer_in_candidates=True sync_moved=True"
    )
    for line in lines:
        assert expected_tail in line
        for secret in (secret_key_b64, secret_sender_key, secret_ciphertext,
                       secret_batch_1, secret_batch_2, OWNER, "WEBDEV", ROOM_A, ROOM_B):
            assert secret not in line


# ── Attempt 4: additive JS-SDK media-key parser ──────────────────────────────────────────────────────────


def test_parse_key_message_js_reason_accepts_padded_unpadded_and_fallbacks_and_rejects_every_bad_shape():
    from matrix_caller.transport.rtc_native_crypto import (
        KEY_RING,
        parse_key_message,
        parse_key_message_js_reason,
        parse_key_message_reason,
    )

    now = 1_700_000_010_000
    after = now - 500
    raw_key = b"\x3c" * 32
    padded = base64.b64encode(raw_key).decode("ascii")
    unpadded = padded.rstrip("=")
    assert len(padded) == 44 and len(unpadded) == 43
    raw_key16 = b"\x5a" * 16
    padded16 = base64.b64encode(raw_key16).decode("ascii")
    unpadded16 = padded16.rstrip("=")
    assert len(padded16) == 24 and len(unpadded16) == 22

    full_js = {
        "room_id": ROOM_A,
        "member_id": f"{OWNER}:WEBDEV",
        "media_key": {"index": 0, "key": padded},
        "keys": {"index": 0, "key": padded},
        "member": {"claimed_device_id": "WEBDEV", "id": f"{OWNER}:WEBDEV"},
    }
    # Strict Rust/phone parser stays unchanged: STILL rejects JS shape (bad_device) and 16-byte keys (bad_key_len).
    assert parse_key_message_reason(full_js, ROOM_A, OWNER, "WEBDEV", after, now) == (None, "bad_device")
    assert parse_key_message(full_js, ROOM_A, OWNER, "WEBDEV", after, now) is None
    strict_16 = {
        "room_id": ROOM_A, "device_id": "WEBDEV", "call_id": "", "sent_ts": now,
        "session": {"application": "m.call", "call_id": "", "scope": "m.room"},
        "member": {"id": f"{OWNER}:WEBDEV", "claimed_device_id": "WEBDEV"},
        "keys": {"index": 0, "key": padded16},
    }
    assert parse_key_message_reason(strict_16, ROOM_A, OWNER, "WEBDEV", after, now) == (None, "bad_key_len")
    assert parse_key_message(strict_16, ROOM_A, OWNER, "WEBDEV", after, now) is None

    # Additive JS parser accepts 32-byte and 16-byte (padded/unpadded), fallbacks, and optional sent_ts.
    valid_shapes = [
        (full_js, 0, raw_key),
        ({**full_js, "media_key": {"index": 1, "key": unpadded}, "keys": {"index": 1, "key": unpadded}}, 1, raw_key),
        ({**full_js, "media_key": {"index": 4, "key": padded16}, "keys": {"index": 4, "key": padded16}}, 4, raw_key16),
        ({**full_js, "media_key": {"index": 5, "key": unpadded16}, "keys": {"index": 5, "key": unpadded16}}, 5, raw_key16),
        ({"room_id": ROOM_A, "member_id": f"{OWNER}:WEBDEV", "media_key": {"index": 2, "key": padded},
          "member": {"claimed_device_id": "WEBDEV"}}, 2, raw_key),
        ({"room_id": ROOM_A, "keys": {"index": 3, "key": unpadded16},
          "member": {"claimed_device_id": "WEBDEV", "id": f"{OWNER}:WEBDEV"}}, 3, raw_key16),
        ({**full_js, "sent_ts": now}, 0, raw_key),
    ]
    for shape, expected_idx, expected_mat in valid_shapes:
        assert parse_key_message_js_reason(shape, ROOM_A, OWNER, "WEBDEV", after, now) == (
            (now, expected_idx, expected_mat), "none"
        )

    # Non-canonical base64: flip lowest bit of last base64 char (non-zero trailing pad bits).
    non_canonical = padded[:-2] + ("B" if padded[-2] != "B" else "F") + "="
    non_canonical16 = padded16[:-3] + ("B" if padded16[-3] != "B" else "F") + "=="
    urlsafe_key = base64.urlsafe_b64encode(b"\xff" * 32).decode("ascii")
    urlsafe_key16 = base64.urlsafe_b64encode(b"\xff" * 16).decode("ascii")
    assert ("_" in urlsafe_key or "-" in urlsafe_key) and ("_" in urlsafe_key16 or "-" in urlsafe_key16)

    def with_key(k):
        return {**full_js, "media_key": {"index": 0, "key": k}, "keys": {"index": 0, "key": k}}

    bad_len_keys = [
        "short",
        urlsafe_key,
        urlsafe_key16,
        non_canonical,
        non_canonical16,
        unpadded16 + "=",        # malformed 23-char padding
        " " + padded16,          # leading whitespace
        padded16 + " ",          # trailing whitespace
        padded16[:10] + " " + padded16[10:],  # inner whitespace
        " " + padded,
    ]
    for bad_n in (0, 15, 17, 24, 31, 33):
        b = base64.b64encode(b"x" * bad_n).decode("ascii")
        bad_len_keys.extend((b, b.rstrip("=")))

    bad_cases = [
        ("not-a-dict", after, now, "bad_keys_shape"),
        ({**full_js, "room_id": ROOM_B}, after, now, "bad_room"),
        ({**full_js, "member": {"claimed_device_id": "OTHER", "id": f"{OWNER}:WEBDEV"}}, after, now, "bad_device"),
        ({**full_js, "member_id": f"{OWNER}:OTHER"}, after, now, "bad_member"),
        ({k: v for k, v in full_js.items() if k != "member_id"} | {"member": {"claimed_device_id": "WEBDEV"}},
         after, now, "bad_member"),
        ({**full_js, "member": {"claimed_device_id": "WEBDEV", "id": f"{OWNER}:WEBDEV", "extra": 1}},
         after, now, "bad_member"),
        ({**full_js, "device_id": "WEBDEV"}, after, now, "bad_extra_keys"),
        ({**full_js, "session": {"application": "m.call", "call_id": "", "scope": "m.room"}},
         after, now, "bad_extra_keys"),
        ({**full_js, "call_id": ""}, after, now, "bad_extra_keys"),
        ({**full_js, "extra": 1}, after, now, "bad_extra_keys"),
        ({**full_js, "media_key": {"index": 0, "key": padded, "extra": 1}}, after, now, "bad_keys_shape"),
        ({**full_js, "keys": {"index": 1, "key": padded}}, after, now, "bad_keys_shape"),
        ({k: v for k, v in full_js.items() if k not in ("media_key", "keys")}, after, now, "bad_keys_shape"),
        *((with_key(k), after, now, "bad_key_len") for k in bad_len_keys),
        ({**full_js, "media_key": {"index": -1, "key": padded}, "keys": {"index": -1, "key": padded}},
         after, now, "bad_index"),
        ({**full_js, "media_key": {"index": KEY_RING, "key": padded}, "keys": {"index": KEY_RING, "key": padded}},
         after, now, "bad_index"),
        ({**full_js, "media_key": {"index": True, "key": padded}, "keys": {"index": True, "key": padded}},
         after, now, "bad_index"),
        (full_js, now + 5000, now, "bad_sent_ts_window"),
        ({**full_js, "sent_ts": after - 5000}, after, now, "bad_sent_ts_window"),
        ({**full_js, "sent_ts": now + 20_000}, after, now, "bad_sent_ts_window"),
    ]
    for payload, a_ms, n_ms, expected_code in bad_cases:
        assert parse_key_message_js_reason(payload, ROOM_A, OWNER, "WEBDEV", a_ms, n_ms) == (None, expected_code)


async def test_native_call_keys_ingest_js_lifecycle_security_and_strict_unchanged(monkeypatch, caplog):
    import logging
    from mautrix.types import ToDeviceEvent
    from matrix_caller.transport.rtc_native_crypto import KEY_EVENT, NativeCallKeys, media_key_message

    monkeypatch.setattr(ToDeviceEvent, "deserialize", classmethod(lambda cls, data: data))

    secret_sender_key = "CURVE_SECRET_JS_123"
    secret_cipher = "OLM_SECRET_CIPHER_456"
    dev_web = SimpleNamespace(user_id=OWNER, device_id="WEBDEV", signing_key="ED_WEB", identity_key=secret_sender_key)
    dev_phone = SimpleNamespace(user_id=OWNER, device_id="PHONE", signing_key="ED_PH", identity_key="CURVE_PHONE")

    async def fake_decrypt(event):
        p = event["_plain"]
        return SimpleNamespace(
            type=p["type"],
            keys=SimpleNamespace(ed25519=p.get("ed", dev_web.signing_key)),
            content=SimpleNamespace(serialize=lambda c=p["content"]: c),
        )

    crypto = SimpleNamespace(
        record={"mxid": BOT, "device": BOT_DEVICE},
        machine=SimpleNamespace(_decrypt_olm_event=fake_decrypt),
    )

    def js_payload(raw_bytes, *, index=0, padded=True, room=ROOM_A):
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        if not padded:
            b64 = b64.rstrip("=")
        return {
            "room_id": room,
            "member_id": f"{OWNER}:WEBDEV",
            "media_key": {"index": index, "key": b64},
            "keys": {"index": index, "key": b64},
            "member": {"claimed_device_id": "WEBDEV", "id": f"{OWNER}:WEBDEV"},
        }

    def enc_ev(sender_key, content, *, ed=None):
        return {
            "type": "m.room.encrypted",
            "sender": OWNER,
            "content": {"algorithm": "m.olm.v1.curve25519-aes-sha2", "sender_key": sender_key,
                        "ciphertext": secret_cipher},
            "_plain": {"type": KEY_EVENT, "content": content, "ed": ed or dev_web.signing_key},
        }

    # 1) Unbound peer (self.peer is None) NEVER accepts or buffers a JS-shaped key -> peer_unbound.
    clock = {"ms": 1_700_000_000_000}
    unbound = NativeCallKeys(crypto, ROOM_A, candidate_devices=[dev_web, dev_phone], clock_ms=lambda: clock["ms"])
    await unbound.ingest([enc_ev(secret_sender_key, js_payload(b"\x11" * 32))])
    assert not unbound.ready.is_set() and unbound.buffered == {} and unbound.remote == {}
    assert unbound.diag.js_attempted == 1 and unbound.diag.js_accepted == 0
    assert unbound.diag.first_js_reject == "peer_unbound"

    # 2) Cleartext to-device event with JS-shaped key is ignored (encrypted == 0); non-candidate sender key ignored.
    installed = []
    provider = SimpleNamespace(set_key=lambda ident, key, idx: installed.append((ident, key, idx)))
    bound = NativeCallKeys(crypto, ROOM_A, dev_web, clock_ms=lambda: clock["ms"])
    bound.key_provider = provider
    await bound.ingest([
        {"type": KEY_EVENT, "sender": OWNER, "content": js_payload(b"\x22" * 32)},
        enc_ev("STRANGER_CURVE_KEY", js_payload(b"\x33" * 32)),
    ])
    assert not bound.ready.is_set() and installed == []
    assert bound.diag.encrypted_events == 1 and bound.diag.sender_key_matched == 0

    # 3) Valid JS-shaped key (unpadded 43-char) installs into key_provider, sets ready, increments js_accepted.
    k1 = b"\x44" * 32
    k1_b64 = base64.b64encode(k1).decode("ascii").rstrip("=")
    clock["ms"] += 100
    await bound.ingest([enc_ev(secret_sender_key, js_payload(k1, index=0, padded=False))])
    assert bound.ready.is_set() and bound.remote[0] == (clock["ms"], k1)
    assert installed == [(f"{OWNER}:WEBDEV", k1, 0)]
    assert bound.diag.js_attempted == 1 and bound.diag.js_accepted == 1 and bound.diag.first_parse_reject == "none"

    # 4) Replay with older/equal receipt timestamp on same index does NOT overwrite earlier key.
    k_replay = b"\x55" * 32
    clock["ms"] -= 10  # older receipt timestamp
    await bound.ingest([enc_ev(secret_sender_key, js_payload(k_replay, index=0, padded=True))])
    assert bound.remote[0][1] == k1 and len(installed) == 1

    # 5) Newer receipt timestamp with padded 32-byte key on index 1 and 16-byte (unpadded & padded) keys on 2 & 3 install cleanly.
    k2 = b"\x66" * 32
    k16_unp = b"\x88" * 16
    k16_pad = b"\x99" * 16
    clock["ms"] += 200
    await bound.ingest([
        enc_ev(secret_sender_key, js_payload(k2, index=1, padded=True)),
        enc_ev(secret_sender_key, js_payload(k16_unp, index=2, padded=False)),
        enc_ev(secret_sender_key, js_payload(k16_pad, index=3, padded=True)),
    ])
    assert bound.remote[1] == (clock["ms"], k2)
    assert bound.remote[2] == (clock["ms"], k16_unp)
    assert bound.remote[3] == (clock["ms"], k16_pad)
    assert installed[-3:] == [
        (f"{OWNER}:WEBDEV", k2, 1),
        (f"{OWNER}:WEBDEV", k16_unp, 2),
        (f"{OWNER}:WEBDEV", k16_pad, 3),
    ]

    # 6) Metadata-only log check: includes js_attempted/js_accepted/first_js_reject, zero secrets leaked.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        bound.log_diagnostics(trigger="call_end")
    lines = [rec.getMessage() for rec in caplog.records if "rtc_media_keys" in rec.getMessage()]
    assert len(lines) == 1
    assert "js_attempted=5 js_accepted=5 first_js_reject=none" in lines[0]
    for secret in (k1_b64, secret_sender_key, secret_cipher, OWNER, "WEBDEV", ROOM_A):
        assert secret not in lines[0]

    # 7) Strict Rust/phone key works via strict parser with js_attempted == 0.
    strict_keys = NativeCallKeys(crypto, ROOM_A, dev_phone, clock_ms=lambda: clock["ms"])
    k_phone = b"\x77" * 32
    strict_msg = media_key_message(ROOM_A, OWNER, "PHONE", k_phone, clock["ms"])
    await strict_keys.ingest([enc_ev(dev_phone.identity_key, strict_msg, ed=dev_phone.signing_key)])
    assert strict_keys.ready.is_set() and strict_keys.remote[0][1] == k_phone
    assert strict_keys.diag.js_attempted == 0 and strict_keys.diag.js_accepted == 0
