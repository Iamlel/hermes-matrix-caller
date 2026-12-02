"""Synapse broker and room-scope proxy with ``room.json`` version 2 (owner trust by cross-signing).

Synapse and Twisted are stubbed (``broker_stubs``); the Ed25519 signatures are real. Nothing here touches a network."""

import asyncio
import base64
import copy
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

import broker_stubs
from b1_support import ROOM_V12_DASH_UNDER, OwnerKeys, b64key, canonical, keypair

TOKEN_BOT, TOKEN_OWNER_OLD, TOKEN_OWNER_NEW = "bot-token-synthetic", "owner-token-old", "owner-token-new"
SIGNING = "synthetic-key: " + "s" * 40


@pytest.fixture
def stubs(monkeypatch):
    broker, rtc = broker_stubs.install(monkeypatch)
    return SimpleNamespace(broker=broker, rtc=rtc, SERVER=rtc.SERVER)


# ── a fake Synapse around the real broker module ─────────────────────────────────────────────────────────


class Event:
    def __init__(self, event_id, content, wire):
        self.event_id, self.content, self._wire = event_id, content, wire

    def get_dict(self):
        return dict(self._wire)


class Env:
    """The broker's collaborators, with the owner's key material served the way Synapse's stores serve it."""

    def __init__(self, stubs, tmp_path, *, version=2, owner_devices=("PHONE",), room_id=None):
        self.rtc, self.broker = stubs.rtc, stubs.broker
        self.server = stubs.SERVER
        self.owner, self.bot = f"@owner:{self.server}", f"@bot:{self.server}"
        self.room_id = room_id or "!a1b2c3OzGfAkeRoomV12IdWithoutAnyColonXyZ0123456789"
        self.keys = OwnerKeys(user=self.owner, devices=owner_devices)
        self.version = version
        self.live_devices = set(owner_devices)
        self.state_events, self.tokens, self.requests = {}, {}, []
        self.tokens_rows = {}
        self.cross_signing_override = {}
        self.rpc = []
        room = (self._v2() if version == 2 else {"version": 1, "room_id": self.room_id,
                                                 "devices": {self.owner: "PHONE", self.bot: "BOTDEV"}})
        self.room_json = self._write(tmp_path / "room.json", room)
        sessions = {self.bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest()}
        if version == 1:
            sessions[self.owner] = hashlib.sha256(TOKEN_OWNER_OLD.encode()).hexdigest()
        self.sessions_json = self._write(tmp_path / "sessions.json", sessions)
        signing = tmp_path / "keys.yaml"
        signing.write_text(SIGNING)
        self.config = {"assignment": str(self.room_json), "sessions": str(self.sessions_json), "signing_key": str(signing)}
        self.mode_revision = hashlib.sha256(json.dumps(json.loads(self.room_json.read_text()), sort_keys=True,
                                                       separators=(",", ":")).encode()).hexdigest()
        self.build_state()

    def _v2(self):
        return {"version": 2, "room_id": self.room_id, "bot": {"user_id": self.bot, "device_id": "BOTDEV"},
                "owner": {"user_id": self.owner, "master_key": self.keys.master_pub}}

    @staticmethod
    def _write(path, data):
        path.write_text(json.dumps(data))
        return path

    # the Synapse side
    def build_state(self, *, owner_joins=(), bot_join=True, encrypted=True, extra_members=()):
        state = {("m.room.create", ""): Event("$create", {"m.federate": False}, {}),
                 ("m.room.join_rules", ""): Event("$rules", {"join_rule": "invite"}, {}),
                 ("m.room.member", self.owner): Event("$m1", {"membership": "join"}, {}),
                 ("m.room.member", self.bot): Event("$m2", {"membership": "join"}, {})}
        if encrypted:
            state[("m.room.encryption", "")] = Event("$enc", {"algorithm": self.rtc.ROOM_ENCRYPTION}, {})
        for user in extra_members:
            state[("m.room.member", user)] = Event("$mx", {"membership": "join"}, {})
        for device, event_id in owner_joins:
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.owner, device))] = self.join_event(self.owner, device, event_id)
        if bot_join:
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.bot, "BOTDEV"))] = self.join_event(self.bot, "BOTDEV", "$botjoin")
        self.state_events = state

    def join_event(self, user, device, event_id, *, stamp=None):
        stamp = stamp or int(time.time() * 1000)
        room = self.rtc.NativeRoom(self.room_id, {user: device})
        content = self.rtc.join_content(room, user, device, stamp)
        wire = {"type": self.rtc.MEMBER_EVENT, "sender": user, "state_key": self.rtc.state_key(user, device),
                "origin_server_ts": stamp, "content": content}
        return Event(event_id, content, wire)

    def hs(self):
        env = self
        store = SimpleNamespace()

        async def get_user_by_id(user):
            return SimpleNamespace(is_deactivated=False, locked=False, is_guest=False, is_shadow_banned=False,
                                   suspended=False, approved=True)

        async def get_device(user, device):
            return {"device_id": device, "user_id": user} if user == env.owner and device in env.live_devices else None

        async def get_e2e_cross_signing_key(user, kind):
            if (user, kind) in env.cross_signing_override:
                return env.cross_signing_override[(user, kind)]
            if user != env.owner:
                return None
            return copy.deepcopy({"master": env.keys.master_key, "self_signing": env.keys.self_signing}.get(kind))

        async def get_e2e_device_keys_and_signatures(query):
            ((user, device),) = query
            keys = env.keys.device_keys.get(device) if user == env.owner else None
            return {user: {device: SimpleNamespace(display_name=None, keys=copy.deepcopy(keys)) if keys else None}}

        async def simple_select_one(**kwargs):
            return env.tokens_rows.get(kwargs["keyvalues"]["id"])

        store.get_user_by_id, store.get_device = get_user_by_id, get_device
        store.get_e2e_cross_signing_key = get_e2e_cross_signing_key
        store.get_e2e_device_keys_and_signatures = get_e2e_device_keys_and_signatures
        store.db_pool = SimpleNamespace(simple_select_one=simple_select_one)

        async def get_current_state(room, state_filter):
            return dict(env.state_events)

        async def get_json(url):
            env.requests.append(url)
            return {"revision": env.mode_revision}

        async def post_json_get_json(url, body, headers=None):
            env.rpc.append((url, body))
            return {}

        http = SimpleNamespace(get_json=get_json, post_json_get_json=post_json_get_json)
        return SimpleNamespace(
            get_auth=lambda: SimpleNamespace(get_access_token_from_request=lambda request: request.token),
            get_datastores=lambda: SimpleNamespace(main=store),
            get_storage_controllers=lambda: SimpleNamespace(state=SimpleNamespace(get_current_state=get_current_state)),
            get_simple_http_client=lambda: http, get_reactor=lambda: None, hostname=env.server,
            config=SimpleNamespace(matrix_rtc=SimpleNamespace(transports=[{"type": "livekit", "livekit_service_url": "x"}])))

    def api(self):
        env = self

        async def get_user_by_req(request, allow_guest=False):
            return request.requester

        return SimpleNamespace(_hs=self.hs(), get_user_by_req=get_user_by_req, register_web_resource=lambda *a: None,
                               looping_background_call=lambda *a: None)

    def make(self):
        return self.broker.NativeBroker(self.config, self.api())

    # requests
    def requester(self, user, device, *, token_id=None, **over):
        import zlib

        if token_id is None:  # a live access token for exactly this user and device
            token_id = zlib.crc32(f"{user}|{device}".encode())
            self.tokens_rows[token_id] = (user, device, None, None)
        fields = dict(user=SimpleNamespace(to_string=lambda: user), device_id=device, access_token_id=token_id,
                      app_service_id=None, is_guest=False, authenticated_entity=user, shadow_banned=False)
        fields.update(over)
        return SimpleNamespace(**fields)

    def request(self, user, device, token, body=None, **over):
        content = json.dumps(body if body is not None else {}).encode()
        headers = {}
        return SimpleNamespace(token=token, requester=self.requester(user, device, **over), args={},
                               content=SimpleNamespace(read=lambda n: content[:n]),
                               setHeader=lambda name, value: headers.__setitem__(name, value))


async def session(env, broker, user, device, token="whatever", **over):
    return await broker.authenticated_session(env.request(user, device, token, **over))


# ── startup ──────────────────────────────────────────────────────────────────────────────────────────────


def test_v2_loads_with_only_the_bots_token_pinned(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    assert broker.room.version == 2 and broker.room.owner == env.owner and broker.room.bot_device == "BOTDEV"
    assert set(broker.sessions) == {env.bot} and broker.room.users == {env.owner, env.bot}
    assert broker.room.owner_master_key == env.keys.master_pub


def test_v2_refuses_an_owner_token_pin_a_missing_bot_pin_or_a_bad_hash(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    for sessions in ({env.bot: "a" * 64, env.owner: "b" * 64}, {}, {env.bot: "short"}, {env.bot: 5},
                     {env.owner: "a" * 64}):
        env.sessions_json.write_text(json.dumps(sessions))
        with pytest.raises(ValueError):
            env.make()


@pytest.mark.parametrize("change", [
    lambda d: d.update(extra=1), lambda d: d["owner"].update(master_key="short"),
    lambda d: d["owner"].update(master_key=b64key()[:-1] + "="), lambda d: d["bot"].update(device_id="bad device"),
    lambda d: d["bot"].update(user_id="@bot:other.example"), lambda d: d.update(room_id="nope"),
    lambda d: d["owner"].update(device_id="PHONE"), lambda d: d.update(version=3),
])
def test_v2_assignment_validation_is_strict(stubs, tmp_path, change):
    env = Env(stubs, tmp_path)
    data = json.loads(env.room_json.read_text())
    change(data)
    env.room_json.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        env.make()


def test_duplicate_keys_in_room_json_are_refused(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.room_json.write_text('{"version": 2, "version": 2}')
    with pytest.raises(ValueError):
        env.make()


def test_startup_self_test_fails_closed_without_a_working_signature_library(stubs, tmp_path, monkeypatch):
    env = Env(stubs, tmp_path)
    broker_stubs.install(monkeypatch, signedjson=False)
    import sys

    with pytest.raises(ImportError):
        sys.modules["native_broker"].NativeBroker(env.config, env.api())


def test_startup_self_test_fails_closed_if_verification_accepts_a_forgery(stubs, tmp_path, monkeypatch):
    env = Env(stubs, tmp_path)
    import signedjson.sign

    monkeypatch.setattr(signedjson.sign, "verify_signed_json", lambda *a, **k: None)  # accepts everything
    with pytest.raises(ValueError, match="self-test"):
        env.make()


def test_v1_assignment_keeps_both_pins_and_its_behavior(stubs, tmp_path):
    env = Env(stubs, tmp_path, version=1)
    broker = env.make()
    assert broker.room.version == 1 and set(broker.sessions) == {env.owner, env.bot}
    assert broker.room.devices == {env.owner: "PHONE", env.bot: "BOTDEV"}


# ── authentication ───────────────────────────────────────────────────────────────────────────────────────


async def test_owner_relogin_on_a_new_device_with_a_new_token_is_accepted_when_cross_signed(stubs, tmp_path):
    env = Env(stubs, tmp_path, owner_devices=("PHONE",))
    broker = env.make()
    first = await session(env, broker, env.owner, "PHONE", TOKEN_OWNER_OLD)
    assert (first.user, first.device) == (env.owner, "PHONE")
    env.keys.add_device("NEWPHONE")  # a fresh login on a new device, cross-signed from the old one
    env.live_devices.add("NEWPHONE")
    again = await session(env, broker, env.owner, "NEWPHONE", TOKEN_OWNER_NEW, token_id=9)
    assert (again.user, again.device, again.token_id) == (env.owner, "NEWPHONE", 9)
    assert await session(env, broker, env.owner, "PHONE", "any other token at all") is not None  # no token pin


async def test_an_unverified_or_foreign_device_of_the_owner_is_refused(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    env.keys.add_device("UNSIGNED", cross_sign=False)
    env.live_devices.add("UNSIGNED")
    assert await session(env, broker, env.owner, "UNSIGNED") is None
    assert await session(env, broker, env.owner, "NOKEYS") is None          # no keys at all
    env.live_devices.add("NOKEYS")
    assert await session(env, broker, env.owner, "NOKEYS") is None          # live but never uploaded keys
    assert await session(env, broker, env.owner, "") is None
    assert await session(env, broker, env.owner, None) is None
    assert await session(env, broker, env.owner, "bad device!") is None


async def test_a_complete_chain_under_another_master_is_refused(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    attacker = OwnerKeys(user=env.owner, devices=("EVIL",))
    env.keys.device_keys["EVIL"] = attacker.device_keys["EVIL"]
    env.cross_signing_override = {(env.owner, "master"): attacker.master_key,
                                  (env.owner, "self_signing"): attacker.self_signing}
    env.live_devices.add("EVIL")
    assert await session(env, broker, env.owner, "EVIL") is None
    assert await session(env, broker, env.owner, "PHONE") is None  # even the old device: the store now says another master


async def test_a_deleted_device_stops_being_trusted_at_once(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    assert await session(env, broker, env.owner, "PHONE") is not None
    env.live_devices.discard("PHONE")
    assert await session(env, broker, env.owner, "PHONE") is None
    env.live_devices.add("PHONE")
    env.keys.delete_device("PHONE")
    assert await session(env, broker, env.owner, "PHONE") is None


@pytest.mark.parametrize("break_it", [
    lambda e: e.keys.self_signing.update(signatures={}),
    lambda e: e.keys.self_signing["signatures"][e.owner].update({f"ed25519:{e.keys.master_pub}": "A" * 86}),
    lambda e: e.keys.device_keys["PHONE"]["signatures"][e.owner].pop(f"ed25519:{e.keys.ssk_pub}"),
    lambda e: e.keys.device_keys["PHONE"]["keys"].update({"curve25519:PHONE": "z" * 43}),
    lambda e: e.keys.master_key["keys"].update({"ed25519:extra": "x" * 43}),
    lambda e: e.keys.master_key.update(usage=["self_signing"]),
    lambda e: e.keys.self_signing.update(usage=["master"]),
    lambda e: e.keys.self_signing["keys"].update({"ed25519:extra": "x" * 43}),
    lambda e: e.keys.master_key.update(user_id="@someone:else"),
    lambda e: e.keys.device_keys["PHONE"].update(user_id="@someone:else"),
    lambda e: e.keys.device_keys["PHONE"].update(device_id="OTHER"),
], ids=range(11))
async def test_every_broken_link_in_the_chain_refuses(stubs, tmp_path, break_it):
    env = Env(stubs, tmp_path)
    broker = env.make()
    assert await session(env, broker, env.owner, "PHONE") is not None
    break_it(env)
    assert await session(env, broker, env.owner, "PHONE") is None


async def test_a_signature_by_a_stranger_in_place_of_the_self_signing_key_is_refused(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    rogue, _ = keypair()
    device = env.keys.device_keys["PHONE"]
    device["signatures"][env.owner][f"ed25519:{env.keys.ssk_pub}"] = rogue.sign(canonical(device))
    assert await session(env, broker, env.owner, "PHONE") is None


async def test_store_failures_fail_closed(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    api = env.api()
    broker = env.broker.NativeBroker(env.config, api)
    store = api._hs.get_datastores().main

    async def boom(*args):
        raise RuntimeError("database unavailable")

    for name in ("get_device", "get_e2e_cross_signing_key", "get_e2e_device_keys_and_signatures"):
        original = getattr(store, name)
        setattr(store, name, boom)
        assert await broker.authenticated_session(env.request(env.owner, "PHONE", "t")) is None
        setattr(store, name, original)
    assert await broker.authenticated_session(env.request(env.owner, "PHONE", "t")) is not None


@pytest.mark.parametrize("over", [
    dict(access_token_id=None), dict(app_service_id="as"), dict(is_guest=True), dict(shadow_banned=True),
    dict(authenticated_entity="@other:example"),
], ids=["no-token", "appservice", "guest", "shadow", "puppet"])
async def test_requester_checks_still_apply_to_the_owner_and_the_bot(stubs, tmp_path, over):
    env = Env(stubs, tmp_path)
    broker = env.make()
    assert await broker.authenticated_session(env.request(env.owner, "PHONE", "t", **over)) is None
    assert await broker.authenticated_session(env.request(env.bot, "BOTDEV", TOKEN_BOT, **over)) is None


async def test_the_bots_device_and_token_pin_is_kept(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    ok = await session(env, broker, env.bot, "BOTDEV", TOKEN_BOT)
    assert (ok.user, ok.device) == (env.bot, "BOTDEV")
    assert await session(env, broker, env.bot, "BOTDEV", "another-bot-token") is None
    assert await session(env, broker, env.bot, "OTHERDEV", TOKEN_BOT) is None
    assert await session(env, broker, env.bot, "", TOKEN_BOT) is None
    assert await session(env, broker, f"@stranger:{env.server}", "BOTDEV", TOKEN_BOT) is None
    assert await session(env, broker, env.owner, "BOTDEV", TOKEN_BOT) is None  # the bot's device is not the owner's


async def test_version_1_pins_both_users_exactly_as_before(stubs, tmp_path):
    env = Env(stubs, tmp_path, version=1)
    broker = env.make()
    assert await session(env, broker, env.owner, "PHONE", TOKEN_OWNER_OLD) is not None
    assert await session(env, broker, env.owner, "PHONE", TOKEN_OWNER_NEW) is None
    assert await session(env, broker, env.owner, "NEWPHONE", TOKEN_OWNER_OLD) is None
    assert await session(env, broker, env.bot, "BOTDEV", TOKEN_BOT) is not None
    assert await broker.owner_device_trusted("PHONE") is False  # the cross-signing path is v2 only


# ── room snapshot ────────────────────────────────────────────────────────────────────────────────────────


async def test_snapshot_names_the_one_live_owner_membership_and_its_device(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.keys.add_device("TABLET")
    env.live_devices.add("TABLET")
    env.build_state(owner_joins=[("TABLET", "$tablet")])
    broker = env.make()
    epoch, calls = await broker.room_snapshot()
    assert epoch is not None and dict(calls) == {env.owner: "$tablet", env.bot: "$botjoin"}
    assert calls.devices == {env.owner: "TABLET", env.bot: "BOTDEV"}
    env.build_state()  # the owner has not joined
    _, calls = await broker.room_snapshot()
    assert dict(calls) == {env.bot: "$botjoin"} and env.requests  # the scope proxy's mode was consulted


async def test_snapshot_refuses_a_membership_from_an_untrusted_owner_device(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.keys.add_device("UNSIGNED", cross_sign=False)
    env.live_devices.add("UNSIGNED")
    env.build_state(owner_joins=[("UNSIGNED", "$u")])
    epoch, calls = await env.make().room_snapshot()
    assert epoch is None and dict(calls) == {}


async def test_snapshot_refuses_two_simultaneous_owner_memberships(stubs, tmp_path):
    env = Env(stubs, tmp_path, owner_devices=("PHONE", "TABLET"))
    env.build_state(owner_joins=[("PHONE", "$p"), ("TABLET", "$t")])
    epoch, calls = await env.make().room_snapshot()
    assert epoch is None and dict(calls) == {}


async def test_an_expired_or_left_membership_is_not_live_so_a_new_device_can_join(stubs, tmp_path):
    env = Env(stubs, tmp_path, owner_devices=("PHONE", "TABLET"))
    env.build_state(owner_joins=[("TABLET", "$t")])
    old = env.join_event(env.owner, "PHONE", "$old", stamp=int(time.time() * 1000) - 10 * 60_000)
    env.state_events[(env.rtc.MEMBER_EVENT, env.rtc.state_key(env.owner, "PHONE"))] = old
    left = Event("$left", {}, {})
    env.state_events[(env.rtc.MEMBER_EVENT, env.rtc.state_key(env.owner, "OTHER"))] = left
    _, calls = await env.make().room_snapshot()
    assert calls[env.owner] == "$t"


@pytest.mark.parametrize("key", [
    "_@owner:HOST_dev one_m.call", "_@owner:HOST__m.call", "_@owner:HOST_PHONE", "@owner:HOST_PHONE_m.call",
    "_@someone:HOST_PHONE_m.call", "_@owner:HOST_PHONE_m.call_extra", "_@owner:HOST_PH/ONE_m.call",
])
async def test_unrecognized_member_state_keys_refuse_the_snapshot(stubs, tmp_path, key):
    env = Env(stubs, tmp_path)
    env.build_state()
    env.state_events[(env.rtc.MEMBER_EVENT, key.replace("HOST", env.server))] = env.join_event(env.owner, "PHONE", "$x")
    epoch, _ = await env.make().room_snapshot()
    assert epoch is None


async def test_other_member_event_types_and_non_matching_content_refuse_or_are_not_live(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state()
    env.state_events[("m.call.member", env.rtc.state_key(env.owner, "PHONE"))] = env.join_event(env.owner, "PHONE", "$x")
    assert (await env.make().room_snapshot())[0] is None
    env.build_state()
    forged = env.join_event(env.owner, "PHONE", "$x")
    forged.content["foci_preferred"] = [{"type": "livekit", "livekit_service_url": "https://evil.example"}]
    forged._wire["content"] = forged.content
    env.state_events[(env.rtc.MEMBER_EVENT, env.rtc.state_key(env.owner, "PHONE"))] = forged
    _, calls = await env.make().room_snapshot()
    assert env.owner not in calls  # join_expiry (unchanged) rejects a content that is not the exact join


async def test_room_policy_still_gates_the_snapshot(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state(encrypted=False)
    assert (await env.make().room_snapshot())[0] is None
    env.build_state(extra_members=(f"@third:{env.server}",))
    assert (await env.make().room_snapshot())[0] is None
    env.build_state()
    env.state_events[("m.room.create", "")] = Event("$c", {"m.federate": True}, {})
    assert (await env.make().room_snapshot())[0] is None
    env.build_state()
    assert (await env.make().room_snapshot())[0] is not None


async def test_mode_mismatch_with_the_scope_proxy_denies(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state()
    env.mode_revision = "0" * 64
    with pytest.raises(broker_stubs.SynapseError):
        await env.make().room_snapshot()


# ── the admission flow ───────────────────────────────────────────────────────────────────────────────────


async def issue(env, broker, user, device, token):
    request = env.request(user, device, token)
    status, body = await broker.issue_openid(request, user, diagnostic=env.broker.Decision())
    return body


def exchange_body(env, openid, device):
    return {"room": env.room_id, "device_id": device, "openid_token": openid}


async def admit_owner(env, broker, device, token="t", token_id=None):
    openid = await issue(env, broker, env.owner, device, token)
    request = env.request(env.owner, device, token, exchange_body(env, openid, device), token_id=token_id)
    return await broker.exchange(request, diagnostic=env.broker.Decision())


def claims_of(jwt):
    part = jwt.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


async def test_a_cross_signed_owner_device_that_joined_gets_an_sfu_token_for_exactly_that_identity(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.keys.add_device("NEWPHONE")
    env.live_devices.add("NEWPHONE")
    env.build_state(owner_joins=[("NEWPHONE", "$new")])
    broker = env.make()
    env.tokens_rows[11] = (env.owner, "NEWPHONE", None, None)
    openid = await issue(env, broker, env.owner, "NEWPHONE", TOKEN_OWNER_NEW)
    status, answer = await broker.exchange(env.request(env.owner, "NEWPHONE", TOKEN_OWNER_NEW,
                                                       exchange_body(env, openid, "NEWPHONE"), token_id=11),
                                           diagnostic=env.broker.Decision())
    claims = claims_of(answer["jwt"])
    assert status == 200 and claims["sub"] == f"{env.owner}:NEWPHONE" and claims["video"]["room"] == broker.room.sfu_room
    assert claims["video"]["canPublishSources"] == ["microphone"] and answer["url"] == env.rtc.SFU
    assert any(body.get("max_participants") == 2 for _, body in env.rpc)  # the SFU room is created for two


async def test_no_openid_without_a_live_membership_of_that_very_device(stubs, tmp_path):
    env = Env(stubs, tmp_path, owner_devices=("PHONE", "TABLET"))
    env.build_state(owner_joins=[("PHONE", "$p")])
    broker = env.make()
    with pytest.raises(broker_stubs.SynapseError):  # TABLET is trusted but never joined; PHONE did
        await issue(env, broker, env.owner, "TABLET", "t")
    assert (await issue(env, broker, env.owner, "PHONE", "t"))["token_type"] == "Bearer"


async def test_an_untrusted_device_cannot_obtain_an_openid_token(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.keys.add_device("UNSIGNED", cross_sign=False)
    env.live_devices.add("UNSIGNED")
    env.build_state(owner_joins=[("UNSIGNED", "$u")])
    broker = env.make()
    with pytest.raises(broker_stubs.SynapseError):
        await issue(env, broker, env.owner, "UNSIGNED", "t")


async def test_trust_is_rechecked_before_the_jwt_is_signed(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state(owner_joins=[("PHONE", "$p")])
    broker = env.make()
    openid = await issue(env, broker, env.owner, "PHONE", "t")
    env.keys.self_signing["signatures"] = {}  # the owner's cross-signing chain broke between the two steps
    request = env.request(env.owner, "PHONE", "t", exchange_body(env, openid, "PHONE"))
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(request, diagnostic=env.broker.Decision())
    assert env.owner not in broker.tickets  # nothing was signed


async def test_a_second_owner_device_joining_invalidates_the_ticket_and_blocks_new_ones(stubs, tmp_path):
    env = Env(stubs, tmp_path, owner_devices=("PHONE", "TABLET"))
    env.build_state(owner_joins=[("PHONE", "$p")])
    broker = env.make()
    status, answer = await admit_owner(env, broker, "PHONE")
    assert status == 200 and broker.tickets[env.owner].session.device == "PHONE"
    env.build_state(owner_joins=[("PHONE", "$p"), ("TABLET", "$t")])  # the owner's other device joins too
    await broker.reconcile()
    assert broker.tickets == {}
    with pytest.raises(broker_stubs.SynapseError):
        await issue(env, broker, env.owner, "TABLET", "t")
    with pytest.raises(broker_stubs.SynapseError):
        await issue(env, broker, env.owner, "PHONE", "t")


async def test_a_ticket_dies_with_its_devices_membership(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state(owner_joins=[("PHONE", "$p")])
    broker = env.make()
    await admit_owner(env, broker, "PHONE")
    assert env.owner in broker.tickets
    env.build_state(owner_joins=[("PHONE", "$p2")])  # the membership was replaced
    await broker.reconcile()
    assert broker.tickets == {}


async def test_the_bot_is_admitted_with_its_pinned_session_only(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    env.build_state()
    broker = env.make()
    openid = await issue(env, broker, env.bot, "BOTDEV", TOKEN_BOT)
    request = env.request(env.bot, "BOTDEV", TOKEN_BOT, exchange_body(env, openid, "BOTDEV"))
    status, answer = await broker.exchange(request, diagnostic=env.broker.Decision())
    assert claims_of(answer["jwt"])["sub"] == f"{env.bot}:BOTDEV"
    with pytest.raises(broker_stubs.SynapseError):
        await issue(env, broker, env.bot, "BOTDEV", "stolen-or-new-token")


async def test_other_users_still_get_stock_openid(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    broker = env.make()
    status, body = await broker.issue_openid(env.request(f"@x:{env.server}", "D", "t"), f"@x:{env.server}",
                                             diagnostic=env.broker.Decision())
    assert body == {"stock": True}


# ── the room-scope proxy and the shared revision ─────────────────────────────────────────────────────────


def test_scope_reads_v1_and_v2_and_matches_the_broker_revision(stubs, tmp_path):
    scope = broker_stubs.load_scope()
    for version in (1, 2):
        (tmp_path / f"v{version}").mkdir()
        env = Env(stubs, tmp_path / f"v{version}", version=version)
        room, revision = scope.read_assignment(env.room_json)
        assert room == env.room_id and revision == env.mode_revision == env.make().room.revision


def test_scope_v1_revision_is_the_legacy_native_room_revision(stubs, tmp_path):
    env = Env(stubs, tmp_path, version=1)
    scope = broker_stubs.load_scope()
    legacy = stubs.rtc.NativeRoom.read(env.room_json)
    assert scope.read_assignment(env.room_json)[1] == legacy.revision


@pytest.mark.parametrize("data", [
    {"version": 3, "room_id": "!r"}, {"version": 2, "room_id": "!r", "bot": {}}, {"version": 1, "room_id": "!r"},
    {"version": 2, "room_id": "r", "bot": {}, "owner": {}}, {"version": 2, "room_id": "!r", "bot": {}, "owner": {}, "x": 1},
    {"version": True, "room_id": "!r", "devices": {}}, [], "x",
])
def test_scope_refuses_malformed_assignments(tmp_path, data):
    scope = broker_stubs.load_scope()
    path = tmp_path / "room.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        scope.read_assignment(path)
    path.write_text('{"version": 2, "version": 2}')
    with pytest.raises(ValueError):
        scope.read_assignment(path)


def test_scope_still_excludes_the_room_from_the_stock_token_route():
    scope = broker_stubs.load_scope()
    body = json.dumps({"slot_id": "m.call#room", "room_id": "!r"}).encode()
    assert scope.exact_slot(body, "!other") is True and scope.exact_slot(body, "!r") is False


async def test_room_v12_with_dash_and_underscore_works_in_broker_and_scope(stubs, tmp_path):
    assert "-" in ROOM_V12_DASH_UNDER and "_" in ROOM_V12_DASH_UNDER and ":" not in ROOM_V12_DASH_UNDER
    env = Env(stubs, tmp_path, room_id=ROOM_V12_DASH_UNDER)
    env.build_state(owner_joins=[("PHONE", "$p")])
    scope = broker_stubs.load_scope()
    room, rev = scope.read_assignment(env.room_json)
    assert room == ROOM_V12_DASH_UNDER and rev == env.mode_revision
    broker = env.make()
    status, answer = await admit_owner(env, broker, "PHONE")
    assert status == 200 and claims_of(answer["jwt"])["video"]["room"] == broker.room.sfu_room


def test_startup_self_test_fails_closed_if_decode_verify_key_bytes_is_broken(stubs, tmp_path, monkeypatch):
    env = Env(stubs, tmp_path)
    import signedjson.key

    monkeypatch.setattr(signedjson.key, "decode_verify_key_bytes", lambda *a, **k: (_ for _ in ()).throw(TypeError("bad api")))
    with pytest.raises(ValueError, match="self-test"):
        env.make()


async def test_owner_device_trusted_accepts_plain_dict_lookup_result(stubs, tmp_path):
    env = Env(stubs, tmp_path)
    api = env.api()
    store = api._hs.get_datastores().main

    async def dict_lookup(query):
        ((user, device),) = query
        return {user: {device: copy.deepcopy(env.keys.device_keys.get(device))}}

    store.get_e2e_device_keys_and_signatures = dict_lookup
    broker = env.broker.NativeBroker(env.config, api)
    assert await broker.owner_device_trusted("PHONE") is True
