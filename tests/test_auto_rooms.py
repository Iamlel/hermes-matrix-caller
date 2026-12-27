"""Tests for optional automatic call rooms (``auto_rooms``) across config, controller, signaling, and broker v4.

All network, Synapse, Twisted, and LiveKit boundaries are stubbed locally; Ed25519 cross-signing chains
and canonical JSON revisions are real.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import logging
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
    room_v2,
    write_json,
)
from matrix_caller import eligible, plugin, service
from matrix_caller.config import ConfigError, EligibleRoom, Recipient, load_settings
from matrix_caller.native_rtc import MEMBER_EVENT, ROOM_ENCRYPTION, join_content, state_key
from matrix_caller.origin import OriginError
from matrix_caller.owner_trust import load_assignment, owner_join_expiry
from matrix_caller.scheduled_calls import CRON_PLATFORM, ScheduledCalls, route_fingerprint
from matrix_caller.store import CallRecord, CallStore, Origin
from matrix_caller.transport.matrixrtc import CallContext, MatrixRTCTransport
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_ring import RingSignaling
from matrix_caller.transport.rtc_signaling import Membership, SignalingError, room_changed
from secret_route_support import secret_route  # noqa: F401

TOKEN_BOT = "bot-token-synthetic"
SIGNING = "synthetic-key: " + "s" * 40
ROOM_LISTED = ROOM_V12
ROOM_AUTO = ROOM_V12_DASH_UNDER
ROOM_GROUP = ROOM_CLASSIC
ROOM_OTHER = "!otherautoRoomId0123456789abcdef"
RTC_CFG = {
    "server_name": PROFILE.server_name,
    "origin": PROFILE.origin,
    "sfu_url": PROFILE.sfu_url,
    "assignment_file": PROFILE.assignment_file,
}
TEXT_ENV_BASE = {
    "MATRIX_ACCESS_TOKEN": "text-tok",
    "MATRIX_DEVICE_ID": "TEXTDEV",
    "MATRIX_ALLOWED_ROOMS": ROOM_LISTED,
    "MATRIX_ALLOWED_USERS": OWNER,
    "MATRIX_E2EE_MODE": "required",
}


def _raw_auto(master: str, *, auto_rooms: bool = True, rooms: tuple[str, ...] = (ROOM_LISTED,), **over):
    raw = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": rooms[0],
                                 "owner_master_key": master, "rtc_mode": "native"}},
        "default_recipient": "owner",
        "transport": "matrixrtc",
        "rtc": dict(RTC_CFG),
        "eligible_rooms": [{"room_id": r, "enabled": True} for r in rooms],
        "auto_rooms": auto_rooms,
        "ring": {"enabled": True, "inbound": True},
        "auth": {"verifier": "mental_math", "mode": "env", "rule_env": "TEST_CALLER_RULE",
                 "inputs": {"a": 4}, "answer_digits": [4, 4], "max_attempts": 3},
        "speech": {"prompt_pack_dir": "prompts", "vosk_model_dir": "vosk", "espeak_root": "espeak"},
    }
    raw.update(over)
    return raw


def _room_v4(master: str, rooms=(ROOM_LISTED,), *, owner=OWNER, bot=BOT, bot_device=BOT_DEVICE):
    return {
        "version": 4,
        "rooms": list(rooms),
        "auto_rooms": True,
        "bot": {"user_id": bot, "device_id": bot_device},
        "owner": {"user_id": owner, "master_key": master},
    }


def _write_sessions(home, entries: dict[str, str]):
    path = home / "sessions" / "sessions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {dm_key(rid): {"session_key": dm_key(rid), "session_id": sid} for rid, sid in entries.items()}
    path.write_text(json.dumps(payload))
    path.chmod(0o600)
    return path


def _make_home(tmp_path, master, *, assign=None):
    home = tmp_path / "home"
    for rel in ("prompts", "vosk", "espeak"):
        (home / rel).mkdir(parents=True)
    write_json(home / "rtc-native" / "room.json", assign or _room_v4(master))
    write_json(home / "rtc-native" / "bot.json", {"mxid": BOT, "device": BOT_DEVICE, "token": "rtc-tok"})
    return home


def _owner_join_event(room_id: str, device: str, event_id: str, *, sender: str = OWNER,
                      stamp: int | None = None, url: str = PROFILE.origin):
    stamp = stamp if stamp is not None else int(time.time() * 1000)
    return {
        "type": MEMBER_EVENT,
        "event_id": event_id,
        "sender": sender,
        "state_key": state_key(sender, device),
        "origin_server_ts": stamp,
        "content": {
            "application": "m.call",
            "call_id": "",
            "scope": "m.room",
            "device_id": device,
            "membershipID": f"{sender}:{device}",
            "created_ts": stamp,
            "expires": 300_000,
            "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"},
            "foci_preferred": [{"type": "livekit", "livekit_service_url": url, "livekit_alias": room_id}],
            "m.call.intent": "audio",
        },
    }


# ── Config, manifest, v4 assignment, and plan_service ────────────────────────────────────────────────────


def test_auto_rooms_config_default_and_strict_bool():
    master = b64key()
    default_raw = _raw_auto(master)
    del default_raw["auto_rooms"]
    assert load_settings(default_raw).auto_rooms is False
    assert load_settings(_raw_auto(master, auto_rooms=False)).auto_rooms is False
    assert load_settings(_raw_auto(master, auto_rooms=True)).auto_rooms is True
    assert "auto_rooms" in plugin.SETTINGS_KEYS

    for bad in ("true", "false", "yes", 1, 0, None, [], {}):
        with pytest.raises(ConfigError, match="auto_rooms"):
            load_settings(_raw_auto(master, auto_rooms=bad))


def test_v4_assignment_loads_consistently_and_maps_unlisted_sfu_deterministically(tmp_path, monkeypatch):
    broker, rtc = broker_stubs.install(monkeypatch)
    scope = broker_stubs.load_scope()
    master = b64key()

    v4_client = _room_v4(master, rooms=(ROOM_LISTED,))
    p_client = write_json(tmp_path / "client_v4.json", v4_client)
    loaded = load_assignment(p_client, PROFILE, owner_user_id=OWNER)
    scope_rooms, scope_rev = scope.read_assignment(p_client)

    v4_broker = _room_v4(master, rooms=(ROOM_LISTED,), owner=f"@owner:{rtc.SERVER}", bot=f"@bot:{rtc.SERVER}")
    p_broker = write_json(tmp_path / "broker_v4.json", v4_broker)
    b_assign = broker.BrokerAssignment(p_broker)
    b_scope_rooms, b_scope_rev = scope.read_assignment(p_broker)

    assert loaded.version == 4 and loaded.auto_rooms is True and loaded.room_ids == (ROOM_LISTED,)
    assert loaded.revision == scope_rev and scope_rooms == (ROOM_LISTED,)
    assert b_assign.version == 4 and b_assign.auto_rooms is True and b_assign.room_ids == (ROOM_LISTED,)
    assert b_assign.revision == b_scope_rev and b_scope_rooms == (ROOM_LISTED,)

    expected_sfu = "native-" + hashlib.sha256(ROOM_AUTO.encode()).hexdigest()
    assert loaded.sfu_room_for(ROOM_AUTO) == expected_sfu
    assert b_assign.sfu_room_for(ROOM_AUTO) == expected_sfu
    assert loaded.for_room(ROOM_AUTO).focus()["livekit_alias"] == ROOM_AUTO
    assert loaded.for_owner_device("PHONE", PROFILE, room_id=ROOM_AUTO).room_id == ROOM_AUTO

    # Malformed room ID still fails closed.
    with pytest.raises(ValueError):
        loaded.sfu_room_for("not-a-room")
    with pytest.raises(ValueError):
        b_assign.sfu_room_for("not-a-room")


@pytest.mark.parametrize("mut", [
    lambda d: d.pop("auto_rooms"),
    lambda d: d.update(auto_rooms=False),
    lambda d: d.update(auto_rooms="true"),
    lambda d: d.update(auto_rooms=1),
    lambda d: d.update(auto_rooms=None),
    lambda d: d.update(extra=1),
    lambda d: d.update(rooms=[]),
    lambda d: d.update(rooms=[f"!r{i}" for i in range(33)]),
    lambda d: d.update(rooms=[ROOM_LISTED, ROOM_LISTED]),
    lambda d: d.update(rooms=["!abc", "!abc:example.org"]),
    lambda d: d.update(rooms=["bad"]),
    lambda d: (d.pop("rooms"), d.update(room_id=ROOM_LISTED)),
    lambda d: d["owner"].update(master_key="short"),
    lambda d: d["bot"].update(device_id="bad dev"),
    lambda d: d.update(version=5),
])
def test_malformed_v4_fails_closed_everywhere(tmp_path, monkeypatch, mut):
    broker, rtc = broker_stubs.install(monkeypatch)
    scope = broker_stubs.load_scope()
    master = b64key()

    c_data = _room_v4(master)
    mut(c_data)
    p_c = tmp_path / "bad_c.json"
    p_c.write_text(json.dumps(c_data))
    with pytest.raises(ValueError):
        load_assignment(p_c, PROFILE)

    b_data = _room_v4(master, owner=f"@owner:{rtc.SERVER}", bot=f"@bot:{rtc.SERVER}")
    mut(b_data)
    p_b = tmp_path / "bad_b.json"
    p_b.write_text(json.dumps(b_data))
    with pytest.raises(ValueError):
        broker.BrokerAssignment(p_b)

    # Duplicate keys in v4 also fail closed everywhere.
    dup = tmp_path / "dup_v4.json"
    dup.write_text('{"version": 4, "version": 4, "auto_rooms": true}')
    for loader in (lambda p: load_assignment(p, PROFILE), broker.BrokerAssignment, scope.read_assignment):
        with pytest.raises(ValueError):
            loader(dup)

    # scope refuses structural v4 defects too.
    if not any(k in str(c_data) for k in ("short", "bad dev")):
        with pytest.raises(ValueError):
            scope.read_assignment(p_c)


def test_plan_service_with_auto_rooms_requires_v4_and_does_not_require_auto_rooms_in_matrix_allowed_rooms(
    tmp_path, secret_route
):
    master = b64key()
    home = _make_home(tmp_path, master, assign=_room_v4(master, rooms=(ROOM_LISTED,)))
    binding = service.ProfileBinding(home, home / "plugins" / "matrix-caller")
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))

    with secret_route.secrets({"TEST_CALLER_RULE": "(a * 7 + 3) % 10000"}) as env:
        # MATRIX_ALLOWED_ROOMS lists ONLY the primary listed room, NOT ROOM_AUTO: plan_service succeeds!
        plan = service.plan_service(binding, settings, env, dict(TEXT_ENV_BASE))
        assert plan.settings.auto_rooms is True and plan.assignment.version == 4 and plan.assignment.auto_rooms is True

        # v2/v3 room.json fails closed when auto_rooms: true.
        write_json(home / "rtc-native" / "room.json", room_v2(room=ROOM_LISTED, master=master))
        with pytest.raises(ConfigError, match="version 4"):
            service.plan_service(binding, settings, env, dict(TEXT_ENV_BASE))

        # Turning auto_rooms off allows v2/v3 again (and also works with v4 if controller turned off first).
        off_settings = load_settings(_raw_auto(master, auto_rooms=False, rooms=(ROOM_LISTED,)))
        assert service.plan_service(binding, off_settings, env, dict(TEXT_ENV_BASE)).settings.auto_rooms is False
        write_json(home / "rtc-native" / "room.json", _room_v4(master, rooms=(ROOM_LISTED,)))
        assert service.plan_service(binding, off_settings, env, dict(TEXT_ENV_BASE)).settings.auto_rooms is False


# ── Auto on: Signaling + InboundWatcher full qualification matrix ────────────────────────────────────────


def _make_signaling_http(
    *,
    rooms_meta: dict[str, dict],
    sync_batches: list[dict],
    bot_user: str = BOT,
    bot_device: str = BOT_DEVICE,
):
    """Build an httpx.MockTransport simulating Synapse Client-Server API for NativeSignaling."""
    batches = list(sync_batches)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/_matrix/client/v3/account/whoami":
            return httpx.Response(200, json={"user_id": bot_user, "device_id": bot_device, "is_guest": False})
        if path == "/_matrix/client/v1/rtc/transports":
            return httpx.Response(200, json={"transports": [{"type": "livekit", "livekit_service_url": PROFILE.origin}]})
        if path == "/_matrix/client/v3/sync":
            raw_next = batches.pop(0) if batches else {"next_batch": "s_idle", "rooms": {"join": {}}}
            payload = raw_next() if callable(raw_next) else raw_next
            return httpx.Response(200, json=payload)
        if path.startswith("/_matrix/client/v3/rooms/"):
            rest = path[len("/_matrix/client/v3/rooms/"):]
            encoded_room, _, tail = rest.partition("/")
            from urllib.parse import unquote
            rid = unquote(encoded_room)
            meta = rooms_meta.get(rid)
            if meta is None:
                return httpx.Response(404, json={"errcode": "M_NOT_FOUND"})
            if tail == "joined_members":
                return httpx.Response(200, json={"joined": {u: {} for u in meta["joined"]}})
            if tail == "state/m.room.create/":
                return httpx.Response(200, json=meta["create"])
            if tail == "state/m.room.join_rules/":
                return httpx.Response(200, json={"join_rule": meta["join_rule"]})
            if tail == "state/m.room.encryption/":
                if meta["encryption"] is None:
                    return httpx.Response(404, json={"errcode": "M_NOT_FOUND"})
                return httpx.Response(200, json=meta["encryption"])
            if tail == "state":
                return httpx.Response(200, json=meta["state"])
        return httpx.Response(404, json={"errcode": "M_UNRECOGNIZED"})

    return httpx.MockTransport(handler)


def _qualifying_room_meta(room_id: str, *, joined=(OWNER, BOT), invited=(), knocked=(),
                          encryption=None, encrypted=True, join_rule="invite",
                          federate=False, call_events=()):
    state = [
        {"type": "m.room.create", "state_key": "", "content": {} if federate is None else {"m.federate": federate}},
        {"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": join_rule}},
        *({"type": "m.room.member", "state_key": u, "content": {"membership": "join"}} for u in joined),
        *({"type": "m.room.member", "state_key": u, "content": {"membership": "invite"}} for u in invited),
        *({"type": "m.room.member", "state_key": u, "content": {"membership": "knock"}} for u in knocked),
        *call_events,
    ]
    enc_body = None
    if encrypted:
        enc_body = encryption if encryption is not None else {"algorithm": ROOM_ENCRYPTION}
        state.append({"type": "m.room.encryption", "state_key": "", "content": enc_body})
    return {
        "joined": list(joined),
        "create": {} if federate is None else {"m.federate": federate},
        "join_rule": join_rule,
        "encryption": enc_body,
        "state": state,
    }


def _attach_fake_crypto(sig: NativeSignaling, verified_device_ids: tuple[str, ...]):
    async def verified_devices(user_id, *, pinned_master):
        return [SimpleNamespace(device_id=d, user_id=user_id, identity_key="c", signing_key="e")
                for d in verified_device_ids]

    async def _noop():
        return None

    sig.crypto = SimpleNamespace(verified_devices=verified_devices, start=_noop, close=_noop)


async def test_auto_rooms_admits_qualifying_unlisted_room_end_to_end(tmp_path):
    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed", ROOM_AUTO: "sess-auto"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]

    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        ROOM_AUTO: _qualifying_room_meta(ROOM_AUTO),
    }

    def batch_auto_join():
        ev = _owner_join_event(ROOM_AUTO, "PHONE", "$auto_join_1")
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(ROOM_AUTO, call_events=[ev])
        return {"next_batch": "s1", "rooms": {"join": {
            ROOM_AUTO: {"timeline": {"events": [ev]}, "state": {"events": []}},
        }}}

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}, ROOM_AUTO: {}}}},
        batch_auto_join,
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        store = CallStore(tmp_path / "calls.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 200.0,
        )
        assert await watcher.poll() is None  # arm
        assert watcher.since == "s0"
        found = await watcher.poll()
        assert found is not None
        rec, member = found
        # Context scope stays origin_room (ROOM_AUTO).
        assert (rec.direction, rec.target_room_id, rec.origin_room_id) == ("inbound", ROOM_AUTO, ROOM_AUTO)
        assert (rec.origin.session_id, rec.origin.route_key) == ("sess-auto", dm_key(ROOM_AUTO))
        assert member.event_id == "$auto_join_1" and member.identity == f"{OWNER}:PHONE"
        assert rec.room_policy_fingerprint == eligible.policy_fingerprint(
            settings, EligibleRoom(ROOM_AUTO, True), peer)
        # origin_refusal accepts the auto inbound call with v4, refuses with non-v4.
        assert service.origin_refusal(rec, settings, (ROOM_LISTED,), assignment_auto_rooms=True) is None
        assert service.origin_refusal(rec, settings, (ROOM_LISTED,), assignment_auto_rooms=False) == "origin_room_mismatch"
        # MatrixRTCTransport accepts inbound for ROOM_AUTO when auto_rooms=True.
        transport = MatrixRTCTransport(sig, [peer], allowed_rooms=(ROOM_LISTED,), auto_rooms=True)
        transport.expect_call(CallContext(rec.call_id, "inbound", ROOM_AUTO, member))
        call = await transport.place_call(OWNER)
        try:
            assert call._peer.room_id == ROOM_AUTO
        finally:
            await call.hangup()
    finally:
        await sig.close()


@pytest.mark.parametrize("case, meta_kw, verified_devs, expected_reason", [
    ("third_member", dict(joined=(OWNER, BOT, "@third:example.org")), ("PHONE",), "room_members"),
    ("pending_invite", dict(invited=("@third:example.org",)), ("PHONE",), "room_pending_invite"),
    ("pending_knock", dict(knocked=("@third:example.org",)), ("PHONE",), "room_pending_invite"),
    ("unencrypted", dict(encrypted=False), ("PHONE",), "room_policy"),
    ("wrong_algo", dict(encryption={"algorithm": "m.other"}), ("PHONE",), "room_policy"),
    ("public_join_rule", dict(join_rule="public"), ("PHONE",), "room_policy"),
    ("knock_join_rule", dict(join_rule="knock"), ("PHONE",), "room_policy"),
    ("federating_true", dict(federate=True), ("PHONE",), "room_policy"),
    ("federating_unset", dict(federate=None), ("PHONE",), "room_policy"),
    ("unpinned_owner_device", dict(), ("OTHERDEV",), None),
], ids=lambda x: x if isinstance(x, str) else "")
async def test_auto_rooms_refuses_each_single_failing_check(
    tmp_path, caplog, case, meta_kw, verified_devs, expected_reason
):
    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed", ROOM_AUTO: "sess-auto"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]

    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        ROOM_AUTO: _qualifying_room_meta(ROOM_AUTO, **meta_kw),
    }

    def batch_bad_join():
        ev = _owner_join_event(ROOM_AUTO, "PHONE", "$join_bad")
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(ROOM_AUTO, call_events=[ev], **meta_kw)
        return {"next_batch": "s1", "rooms": {"join": {
            ROOM_AUTO: {"timeline": {"events": [ev]}, "state": {"events": []}},
        }}}

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}, ROOM_AUTO: {}}}},
        batch_bad_join,
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, verified_devs)
    try:
        store = CallStore(tmp_path / "calls.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 200.0,
        )
        assert await watcher.poll() is None  # arm
        with caplog.at_level(logging.INFO):
            assert await watcher.poll() is None  # refused & skipped
        assert watcher.since == "s1"  # non-qualifying auto room NEVER resets watcher cursor!
        assert store.claim_next(now=201.0) is None
        info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
        for msg in info_logs:
            assert ROOM_AUTO not in msg and OWNER not in msg and "@third:example.org" not in msg
        if expected_reason is not None:
            assert any(f"reason={expected_reason}" in msg for msg in info_logs)
    finally:
        await sig.close()


async def test_auto_rooms_refuses_wrong_bot_device(tmp_path):
    master = b64key()
    home = _make_home(tmp_path, master)
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta={}, sync_batches=[], bot_device="WRONG_BOT_DEV"))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        with pytest.raises(SignalingError, match="wrong Matrix user or native device"):
            await sig.verify_account()
    finally:
        await sig.close()


async def test_non_qualifying_group_room_does_not_block_qualifying_room_or_loop(tmp_path, caplog):
    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed", ROOM_AUTO: "sess-auto", ROOM_GROUP: "sess-group"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]

    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        ROOM_GROUP: _qualifying_room_meta(ROOM_GROUP, joined=(OWNER, BOT, "@third:example.org")),
        ROOM_AUTO: _qualifying_room_meta(ROOM_AUTO),
    }

    def batch_group_only():
        gj = _owner_join_event(ROOM_GROUP, "PHONE", "$group_join")
        rooms_meta[ROOM_GROUP] = _qualifying_room_meta(
            ROOM_GROUP, joined=(OWNER, BOT, "@third:example.org"), call_events=[gj])
        return {"next_batch": "s1", "rooms": {"join": {
            ROOM_GROUP: {"timeline": {"events": [
                {"type": "m.room.member", "state_key": "@fourth:example.org", "content": {"membership": "join"}},
                gj,
            ]}, "state": {"events": []}},
        }}}

    def batch_group_and_auto():
        gj = _owner_join_event(ROOM_GROUP, "PHONE", "$group_join_2")
        aj = _owner_join_event(ROOM_AUTO, "PHONE", "$auto_join_ok")
        rooms_meta[ROOM_GROUP] = _qualifying_room_meta(
            ROOM_GROUP, joined=(OWNER, BOT, "@third:example.org"), call_events=[gj])
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(ROOM_AUTO, call_events=[aj])
        return {"next_batch": "s2", "rooms": {"join": {
            ROOM_GROUP: {"timeline": {"events": [gj]}, "state": {"events": []}},
            ROOM_AUTO: {"timeline": {"events": [aj]}, "state": {"events": []}},
        }}}

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}, ROOM_GROUP: {}, ROOM_AUTO: {}}}},
        batch_group_only,
        batch_group_and_auto,
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        store = CallStore(tmp_path / "calls.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 300.0,
        )
        assert await watcher.poll() is None and watcher.since == "s0"
        with caplog.at_level(logging.INFO):
            assert await watcher.poll() is None
            assert watcher.since == "s1"  # cursor stays armed; no re-arm refusal loop
            found = await watcher.poll()
        assert found is not None
        rec, member = found
        assert (rec.target_room_id, rec.origin_room_id, rec.origin.session_id) == (ROOM_AUTO, ROOM_AUTO, "sess-auto")
        assert member.event_id == "$auto_join_ok"
        info_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert not any("inbound watch refused" in m for m in info_logs)
        assert all(ROOM_GROUP not in m and ROOM_AUTO not in m for m in info_logs)
    finally:
        await sig.close()


async def test_auto_room_that_stops_qualifying_mid_watch_is_refused(tmp_path):
    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed", ROOM_AUTO: "sess-auto"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]

    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        ROOM_AUTO: _qualifying_room_meta(ROOM_AUTO),
    }

    def batch_first_ok():
        j1 = _owner_join_event(ROOM_AUTO, "PHONE", "$j1")
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(ROOM_AUTO, call_events=[j1])
        return {"next_batch": "s1", "rooms": {"join": {ROOM_AUTO: {"timeline": {"events": [j1]}, "state": {"events": []}}}}}

    def batch_second_invited():
        j2 = _owner_join_event(ROOM_AUTO, "PHONE", "$j2")
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(
            ROOM_AUTO, invited=("@third:example.org",), call_events=[j2])
        return {"next_batch": "s3", "rooms": {"join": {ROOM_AUTO: {"timeline": {"events": [j2]}, "state": {"events": []}}}}}

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}, ROOM_AUTO: {}}}},
        batch_first_ok,
        {"next_batch": "s2", "rooms": {"join": {ROOM_LISTED: {}, ROOM_AUTO: {}}}},
        batch_second_invited,
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        store = CallStore(tmp_path / "calls.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 400.0,
        )
        # First call: ROOM_AUTO qualifies -> admitted.
        assert await watcher.poll() is None
        found = await watcher.poll()
        assert found is not None
        store.transition(found[0].call_id, "failed", now=401.0)
        watcher.reset()

        # Mid-watch: a third user is invited to ROOM_AUTO -> stops qualifying!
        assert await watcher.poll() is None  # re-arm
        assert await watcher.poll() is None  # refused!
        assert watcher.since == "s3"  # no refusal loop
    finally:
        await sig.close()


def test_room_changed_reject_invites_flag():
    users = {OWNER, BOT}
    invite_ev = {"type": "m.room.member", "state_key": "@third:example.org", "content": {"membership": "invite"}}
    knock_ev = {"type": "m.room.member", "state_key": "@third:example.org", "content": {"membership": "knock"}}
    leave_ev = {"type": "m.room.member", "state_key": "@third:example.org", "content": {"membership": "leave"}}
    # Default keeps base behavior unchanged.
    assert room_changed(invite_ev, users) is False
    assert room_changed(knock_ev, users) is False
    # With reject_invites=True (auto rooms): invite & knock trigger room_changed, leave does not.
    assert room_changed(invite_ev, users, reject_invites=True) is True
    assert room_changed(knock_ev, users, reject_invites=True) is True
    assert room_changed(leave_ev, users, reject_invites=True) is False


# ── Cron routes and bot-first rings stay strictly limited to eligible_rooms ──────────────────────────────


async def test_cron_routes_and_bot_first_rings_still_reject_unlisted_rooms_with_auto_on(tmp_path, monkeypatch):
    master = b64key()
    raw = _raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,))
    raw["cron_routes"] = {
        "job_unlisted": {
            "session_id": "sess-auto",
            "recipient": "owner",
            "call_enabled": True,
            "route_key": dm_key(ROOM_AUTO),
            "ring": True,
        }
    }
    settings = load_settings(raw)
    recipient = settings.recipients["owner"]
    # Even if someone forged a fingerprint for the unlisted room, ScheduledCalls rejects it.
    fake_fp = route_fingerprint(
        settings.cron_routes["job_unlisted"], recipient,
        target_room_id=ROOM_AUTO,
        room_policy_fingerprint=eligible.policy_fingerprint(settings, EligibleRoom(ROOM_AUTO, True), recipient),
    )
    raw["cron_routes"]["job_unlisted"]["approval"] = fake_fp
    settings = load_settings(raw)
    store = CallStore(tmp_path / "cron.db")
    sched = ScheduledCalls(store, settings, clock=lambda: 100.0)
    assert sched.check_route("job_unlisted") == "route_origin_invalid"
    with pytest.raises(ValueError):
        sched.approve("job_unlisted")
    res = sched.request(
        {"job_id": "job_unlisted", "execution_id": "exec1", "session_id": "runner1"},
        {"reason": "cron test"}, runner_session_id="runner1", reason="cron test",
    )
    assert res["reason"] == "route_origin_invalid" and "call_id" not in res

    # plugin.call_me rejects bot-first ring from an unlisted room even with auto_rooms: true.
    ctx = SimpleNamespace(session_surface=lambda: "matrix", current_cron_execution=lambda: None)
    monkeypatch.setattr(plugin, "_route_key", lambda: dm_key(ROOM_AUTO))
    caller = plugin.CallerPlugin(ctx, settings, None, lambda: store)
    ring_res = json.loads(caller.call_me({"reason": "ring unlisted"}, session_id="sess-auto"))
    assert "error" in ring_res and "call_id" not in ring_res

    # origin_refusal rejects ring, rendezvous, and scheduled calls in an unlisted room even with auto_rooms: true.
    auto_fp = eligible.policy_fingerprint(settings, EligibleRoom(ROOM_AUTO, True), recipient)
    for direction, extra in (
        ("ring", {}),
        ("rendezvous", {}),
        ("ring", {"cron_job_id": "job_unlisted", "cron_execution_id": "exec1",
                  "origin": Origin("sess-auto", dm_key(ROOM_AUTO), CRON_PLATFORM)}),
    ):
        fields = dict(
            call_id="c1", status="dialing", recipient="owner", reason="r",
            origin=Origin("sess-auto", dm_key(ROOM_AUTO), "matrix"),
            target_room_id=ROOM_AUTO, origin_room_id=ROOM_AUTO,
            room_policy_fingerprint=auto_fp, direction=direction,
        )
        fields.update(extra)
        assert service.origin_refusal(CallRecord(**fields), settings, (ROOM_LISTED,), assignment_auto_rooms=True) == "origin_room_invalid"

    # MatrixRTCTransport refuses ring and rendezvous for an unlisted room even with auto_rooms=True.
    home = _make_home(tmp_path, master)
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign, auto_rooms=True)
    try:
        transport = MatrixRTCTransport(sig, [recipient], allowed_rooms=(ROOM_LISTED,), auto_rooms=True)
        for bad_dir in ("ring", "rendezvous"):
            transport.expect_call(CallContext("c_bad", direction=bad_dir, target_room_id=ROOM_AUTO))
            with pytest.raises(SignalingError, match="not an allowed room"):
                await transport.place_call(OWNER)
    finally:
        await sig.close()


# ── Broker v4 full matrix ────────────────────────────────────────────────────────────────────────────────


class FakeEvent:
    def __init__(self, event_id, content, wire):
        self.event_id, self.content, self._wire = event_id, content, wire

    def get_dict(self):
        return dict(self._wire)


class BrokerV4Env:
    """Fake Synapse store/state around the real NativeBroker with room.json version 4."""

    def __init__(self, stubs, tmp_path, *, listed_rooms=(ROOM_LISTED,), owner_devices=("PHONE", "WEBDEV")):
        self.rtc, self.broker = stubs.rtc, stubs.broker
        self.server = stubs.SERVER
        self.owner, self.bot = f"@owner:{self.server}", f"@bot:{self.server}"
        self.listed_rooms = tuple(listed_rooms)
        self.keys = OwnerKeys(user=self.owner, devices=owner_devices)
        self.live_devices = set(owner_devices)
        self.room_states = {}
        self.user_rooms = {self.owner: set(self.listed_rooms), self.bot: set(self.listed_rooms)}
        self.tokens_rows = {}
        self.requests = []
        self.rpc = []
        self.rpc_error = None
        self.state_calls = []
        self.state_hook = None
        self.rooms_for_user_error = None

        room_data = {
            "version": 4,
            "rooms": list(self.listed_rooms),
            "auto_rooms": True,
            "bot": {"user_id": self.bot, "device_id": "BOTDEV"},
            "owner": {"user_id": self.owner, "master_key": self.keys.master_pub},
        }
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.room_json = tmp_path / "room.json"
        self.room_json.write_text(json.dumps(room_data))
        self.sessions_json = tmp_path / "sessions.json"
        self.sessions_json.write_text(json.dumps({self.bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest()}))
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
        for rid in self.listed_rooms:
            self.build_state(rid)

    def build_state(
        self,
        room_id,
        *,
        owner_joins=(),
        bot_join=False,
        encrypted=True,
        encryption_algo=None,
        join_rule="invite",
        federate=False,
        extra_members=(),
        invited_members=(),
        knocked_members=(),
        track_membership=True,
    ):
        state = {
            ("m.room.create", ""): FakeEvent(
                f"$create_{room_id}", {} if federate is None else {"m.federate": federate}, {}),
            ("m.room.join_rules", ""): FakeEvent(f"$rules_{room_id}", {"join_rule": join_rule}, {}),
            ("m.room.member", self.owner): FakeEvent(f"$m1_{room_id}", {"membership": "join"}, {}),
            ("m.room.member", self.bot): FakeEvent(f"$m2_{room_id}", {"membership": "join"}, {}),
        }
        if encrypted:
            algo = encryption_algo or self.rtc.ROOM_ENCRYPTION
            state[("m.room.encryption", "")] = FakeEvent(f"$enc_{room_id}", {"algorithm": algo}, {})
        for u in extra_members:
            state[("m.room.member", u)] = FakeEvent(f"$mx_{room_id}_{u}", {"membership": "join"}, {})
        for u in invited_members:
            state[("m.room.member", u)] = FakeEvent(f"$mi_{room_id}_{u}", {"membership": "invite"}, {})
        for u in knocked_members:
            state[("m.room.member", u)] = FakeEvent(f"$mk_{room_id}_{u}", {"membership": "knock"}, {})
        for item in owner_joins:
            if len(item) == 2:
                device, event_id = item
                ev = self.join_event(room_id, self.owner, device, event_id)
            else:
                device, event_id, ev = item
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.owner, device))] = ev
        if bot_join:
            state[(self.rtc.MEMBER_EVENT, self.rtc.state_key(self.bot, "BOTDEV"))] = self.join_event(
                room_id, self.bot, "BOTDEV", f"$bot_{room_id}"
            )
        self.room_states[room_id] = state
        if track_membership:
            self.user_rooms[self.owner].add(room_id)
            self.user_rooms[self.bot].add(room_id)

    def join_event(self, room_id, user, device, event_id, *, stamp=None):
        stamp = stamp or int(time.time() * 1000)
        room = self.rtc.NativeRoom(room_id, {user: device})
        content = self.rtc.join_content(room, user, device, stamp)
        wire = {
            "type": self.rtc.MEMBER_EVENT, "sender": user,
            "state_key": self.rtc.state_key(user, device),
            "origin_server_ts": stamp, "content": content,
        }
        return FakeEvent(event_id, content, wire)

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

        async def get_rooms_for_user(user):
            if env.rooms_for_user_error is not None:
                raise env.rooms_for_user_error
            return frozenset(env.user_rooms.get(user, ()))

        async def simple_select_one(**kwargs):
            return env.tokens_rows.get(kwargs["keyvalues"]["id"])

        store.get_user_by_id = get_user_by_id
        store.get_device = get_device
        store.get_e2e_cross_signing_key = get_e2e_cross_signing_key
        store.get_e2e_device_keys_and_signatures = get_e2e_device_keys_and_signatures
        store.get_rooms_for_user = get_rooms_for_user
        store.db_pool = SimpleNamespace(simple_select_one=simple_select_one)

        async def get_current_state(room, state_filter):
            env.state_calls.append((room, state_filter))
            if env.state_hook is not None:
                res = env.state_hook(room, state_filter)
                if asyncio.iscoroutine(res):
                    res = await res
                if res is not None:
                    return res
            return dict(env.room_states.get(room, {}))

        async def get_json(url):
            env.requests.append(url)
            return {"revision": env.mode_revision}

        async def post_json_get_json(url, body, headers=None):
            env.rpc.append((url, body))
            if env.rpc_error is not None and url.endswith("/DeleteRoom"):
                raise env.rpc_error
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


def _claims_of(jwt):
    part = jwt.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))


@pytest.fixture
def stubs(monkeypatch):
    broker, rtc = broker_stubs.install(monkeypatch)
    return SimpleNamespace(broker=broker, rtc=rtc, SERVER=rtc.SERVER)


async def test_broker_v4_admits_unlisted_qualifying_room_and_evicts_when_invalidated(stubs, tmp_path):
    env = BrokerV4Env(stubs, tmp_path)
    # Non-qualifying group room shared alongside the unlisted qualifying room must not block anything.
    env.build_state(ROOM_GROUP, extra_members=(f"@third:{env.server}",))
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$owner_auto")], bot_join=True)
    broker = env.make()

    expected_sfu = "native-" + hashlib.sha256(ROOM_AUTO.encode()).hexdigest()
    assert broker.room.sfu_room_for(ROOM_AUTO) == expected_sfu

    # 1) Owner obtains room-bound OpenID and exchanges for ROOM_AUTO SFU JWT.
    st_oid, oid = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    assert st_oid == 200
    st_ex, ex_owner = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_AUTO, "device_id": "PHONE", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex == 200
    assert _claims_of(ex_owner["jwt"])["video"]["room"] == expected_sfu

    # 2) Bot obtains room-bound OpenID and exchanges for ROOM_AUTO SFU JWT.
    st_boid, boid = await broker.issue_openid(
        env.request(env.bot, "BOTDEV", TOKEN_BOT), env.bot, diagnostic=env.broker.Decision())
    assert st_boid == 200
    st_bex, ex_bot = await broker.exchange(
        env.request(env.bot, "BOTDEV", TOKEN_BOT, body={"room": ROOM_AUTO, "device_id": "BOTDEV", "openid_token": boid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_bex == 200
    assert _claims_of(ex_bot["jwt"])["video"]["room"] == expected_sfu

    # 3) Both owner and bot JWTs admit cleanly via /admit.
    for tok in (ex_owner["jwt"], ex_bot["jwt"]):
        d_ad = env.broker.Decision()
        ad_st, _ = await broker.admit(
            env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {tok}"}),
            diagnostic=d_ad,
        )
        assert ad_st == 200 and d_ad.kind == "native_admitted"

    # 4) A third user is invited to ROOM_AUTO -> reconcile evicts tickets, deletes SFU room, and admit denies!
    env.rpc.clear()
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$owner_auto")], bot_join=True,
                    invited_members=(f"@third:{env.server}",))
    await broker.reconcile()
    assert ROOM_AUTO not in broker.room_tickets
    assert any(url.endswith("/DeleteRoom") and body == {"room": expected_sfu} for url, body in env.rpc)
    d_stale = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.admit(
            env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {ex_owner['jwt']}"}),
            diagnostic=d_stale,
        )
    assert d_stale.kind == "stale_or_unbound_ticket"


@pytest.mark.parametrize("case, state_kw", [
    ("third_member", dict(extra_members=("@third:example.org",))),
    ("pending_invite", dict(invited_members=("@third:example.org",))),
    ("pending_knock", dict(knocked_members=("@third:example.org",))),
    ("unencrypted", dict(encrypted=False)),
    ("wrong_algo", dict(encryption_algo="m.other")),
    ("public_join_rule", dict(join_rule="public")),
    ("knock_join_rule", dict(join_rule="knock")),
    ("federating_true", dict(federate=True)),
    ("federating_unset", dict(federate=None)),
])
async def test_broker_v4_refuses_each_failing_room_policy_check(stubs, tmp_path, case, state_kw):
    env = BrokerV4Env(stubs, tmp_path)
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$p")], bot_join=True, **state_kw)
    broker = env.make()

    epoch, calls = await broker.room_snapshot(ROOM_AUTO)
    assert epoch is None and dict(calls) == {}

    # Even if owner gets a pre-join OpenID (because ROOM_LISTED is valid), exchange for ROOM_AUTO MUST fail closed!
    _, oid = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    d_ex = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "PHONE", body={"room": ROOM_AUTO, "device_id": "PHONE", "openid_token": oid}),
            diagnostic=d_ex,
        )
    assert d_ex.kind == "epoch_none"
    assert ROOM_AUTO not in broker.room_tickets


async def test_broker_v4_refuses_unpinned_owner_device_and_wrong_bot_device(stubs, tmp_path):
    env = BrokerV4Env(stubs, tmp_path)
    env.keys.add_device("UNSIGNED", cross_sign=False)
    env.live_devices.add("UNSIGNED")
    env.build_state(ROOM_AUTO, owner_joins=[("UNSIGNED", "$u")])
    broker = env.make()

    # Unpinned/unsigned owner device fails snapshot and openid.
    epoch, calls = await broker.room_snapshot(ROOM_AUTO)
    assert epoch is None and dict(calls) == {}
    d_u = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.issue_openid(env.request(env.owner, "UNSIGNED"), env.owner, diagnostic=d_u)
    assert d_u.kind == "session_binding"

    # Wrong bot device or wrong bot token is refused.
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$p")], bot_join=True)
    for dev, tok in (("WRONGDEV", TOKEN_BOT), ("BOTDEV", "wrong-bot-token")):
        d_b = env.broker.Decision()
        with pytest.raises(broker_stubs.SynapseError):
            await broker.issue_openid(env.request(env.bot, dev, tok), env.bot, diagnostic=d_b)
        assert d_b.kind == "session_binding"


# ── Fix 2 regression tests (M1, M2, M3, M4, L3) ──────────────────────────────────────────────────────────


def test_l3_auto_rooms_requires_ring_inbound():
    master = b64key()
    with pytest.raises(ConfigError, match="ring.inbound"):
        load_settings(_raw_auto(master, auto_rooms=True, ring={"enabled": True, "inbound": False}))
    no_ring = _raw_auto(master, auto_rooms=True)
    no_ring.pop("ring")
    with pytest.raises(ConfigError, match="ring.inbound"):
        load_settings(no_ring)
    # Turning auto_rooms off still allows ring.inbound: false as before.
    assert load_settings(_raw_auto(master, auto_rooms=False, ring={"enabled": True, "inbound": False})).auto_rooms is False


async def test_m1_disabled_and_unconfigured_assigned_rooms_never_admitted_and_enforce_pending_invite(
    stubs, tmp_path, caplog
):
    master = b64key()
    room_a, room_b, room_c = ROOM_LISTED, ROOM_AUTO, ROOM_OTHER
    room_unlisted = "!genuinelyunlistedroom00001"
    home = _make_home(tmp_path, master, assign=_room_v4(master, rooms=(room_a, room_b, room_c)))
    _write_sessions(home, {room_a: "sess-a", room_b: "sess-b", room_c: "sess-c", room_unlisted: "sess-u"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)

    raw = _raw_auto(master, auto_rooms=True, rooms=(room_a,))
    raw["eligible_rooms"] = [{"room_id": room_a, "enabled": True}, {"room_id": room_b, "enabled": False}]
    settings = load_settings(raw)
    peer = settings.recipients["owner"]
    enabled_rooms = tuple(r for r in settings.eligible_rooms if r.enabled)

    # 1) Watcher must NEVER admit a disabled eligible room (room_b) or a room.json room missing from
    #    eligible_rooms (room_c) as an auto room, even when both rooms otherwise fully qualify.
    rooms_meta = {
        room_a: _qualifying_room_meta(room_a),
        room_b: _qualifying_room_meta(room_b),
        room_c: _qualifying_room_meta(room_c),
    }

    def batch_join(rid, eid):
        def _build():
            ev = _owner_join_event(rid, "PHONE", eid)
            rooms_meta[rid] = _qualifying_room_meta(rid, call_events=[ev])
            return {"next_batch": f"s_{eid}", "rooms": {"join": {
                rid: {"timeline": {"events": [ev]}, "state": {"events": []}},
            }}}
        return _build

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {room_a: {}}}},
        batch_join(room_b, "$jb"),
        batch_join(room_c, "$jc"),
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign,
                        auto_rooms=True, enabled_rooms=(room_a,))
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        store = CallStore(tmp_path / "m1.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=enabled_rooms[0], rooms=enabled_rooms, home=home, clock=lambda: 200.0,
        )
        assert await watcher.poll() is None and watcher.since == "s0"
        with caplog.at_level(logging.INFO):
            assert await watcher.poll() is None and watcher.since == "s_$jb"
            assert await watcher.poll() is None and watcher.since == "s_$jc"
        assert store.claim_next(now=201.0) is None
        info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
        assert sum("reason=room_disabled" in msg for msg in info_logs) == 2
        assert all(room_b not in msg and room_c not in msg for msg in info_logs)

        # 2) origin_refusal and MatrixRTCTransport both refuse room_b and room_c while allowing a genuinely unlisted room.
        for bad_room in (room_b, room_c):
            rec = CallRecord(
                call_id="c_bad", status="dialing", recipient="owner", reason="inbound",
                origin=Origin("sess", dm_key(bad_room), "matrix"),
                target_room_id=bad_room, origin_room_id=bad_room,
                room_policy_fingerprint=eligible.policy_fingerprint(settings, EligibleRoom(bad_room, True), peer),
                direction="inbound",
            )
            assert service.origin_refusal(
                rec, settings, (room_a, room_b, room_c), assignment_auto_rooms=True
            ) == "origin_room_invalid"

        good_rec = CallRecord(
            call_id="c_ok", status="dialing", recipient="owner", reason="inbound",
            origin=Origin("sess-u", dm_key(room_unlisted), "matrix"),
            target_room_id=room_unlisted, origin_room_id=room_unlisted,
            room_policy_fingerprint=eligible.policy_fingerprint(settings, EligibleRoom(room_unlisted, True), peer),
            direction="inbound",
        )
        assert service.origin_refusal(
            good_rec, settings, (room_a, room_b, room_c), assignment_auto_rooms=True
        ) is None

        transport = MatrixRTCTransport(
            sig, [peer], allowed_rooms=(room_a,), disabled_rooms=(room_b,), auto_rooms=True,
        )
        dummy_member = Membership("$m", MEMBER_EVENT, f"{OWNER}:PHONE", f"{OWNER}:PHONE", time.time() + 300)
        for bad_room in (room_b, room_c):
            transport.expect_call(CallContext("c_bad", "inbound", bad_room, dummy_member))
            with pytest.raises(SignalingError, match="not an allowed room"):
                await transport.place_call(OWNER)

        # 3) Signaling enforces pending-invite/knock check on every room that is not an ENABLED listed room
        #    (both room_b and room_c, even though both are in room.json).
        assert sig.is_enabled_listed_room(room_a) is True
        assert sig.is_enabled_listed_room(room_b) is False
        assert sig.is_enabled_listed_room(room_c) is False
        for non_enabled in (room_b, room_c):
            ev = _owner_join_event(non_enabled, "PHONE", f"$inv_{non_enabled}")
            rooms_meta[non_enabled] = _qualifying_room_meta(
                non_enabled, invited=("@third:example.org",), call_events=[ev])
            with pytest.raises(SignalingError, match="pending_invite_or_extra_member"):
                await sig.verify_room(replace(peer, room_id=non_enabled))
            member = Membership(ev["event_id"], MEMBER_EVENT, f"{OWNER}:PHONE", f"{OWNER}:PHONE", time.time() + 300)
            with pytest.raises(SignalingError, match="pending_invite_or_extra_member"):
                await sig.verify_membership(non_enabled, member)
    finally:
        await sig.close()

    # 4) Broker v4 enforces pending-invite/knock refusal on unlisted auto rooms, while keeping base
    #    behaviour for listed rooms in room.json (L5).
    env = BrokerV4Env(stubs, tmp_path / "broker_m1", listed_rooms=(room_a, room_b))
    env.build_state(room_a, owner_joins=[("PHONE", "$pa")], bot_join=True,
                    invited_members=(f"@third:{env.server}",))
    env.build_state(room_unlisted, owner_joins=[("PHONE", "$pu")], bot_join=True,
                    invited_members=(f"@third:{env.server}",))
    broker = env.make()
    epoch_a, _ = await broker.room_snapshot(room_a)
    assert epoch_a is not None
    epoch_u, calls_u = await broker.room_snapshot(room_unlisted)
    assert epoch_u is None and dict(calls_u) == {}


async def test_m2_broker_keeps_cleanup_flag_across_livekit_outage_and_exchange_errors(stubs, tmp_path):
    env = BrokerV4Env(stubs, tmp_path)
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$p1")], bot_join=True)
    broker = env.make()
    expected_sfu = broker.room.sfu_room_for(ROOM_AUTO)

    # 1) Owner on PHONE establishes a call in unlisted auto room ROOM_AUTO.
    st_oid, oid = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    assert st_oid == 200
    st_ex, _ = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_AUTO, "device_id": "PHONE", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex == 200 and env.owner in broker.room_tickets[ROOM_AUTO]

    # 2) Owner revokes PHONE while LiveKit DeleteRoom is failing.
    env.live_devices.remove("PHONE")
    env.rpc_error = broker_stubs.HttpResponseException(500)
    await broker.reconcile()
    assert broker.room_tickets[ROOM_AUTO] == {}
    assert broker.cleanups[ROOM_AUTO] is True

    # 3) During the outage, owner taps join on WEBDEV: exchange retries DeleteRoom, fails in except Exception,
    #    and MUST keep ROOM_AUTO's cleanup flag (and entry) so DeleteRoom will still be retried.
    env.build_state(ROOM_AUTO, owner_joins=[("WEBDEV", "$w1")], bot_join=True)
    st_w1, oid_w1 = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner, diagnostic=env.broker.Decision())
    assert st_w1 == 200
    with pytest.raises(broker_stubs.SynapseError) as exc1:
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_AUTO, "device_id": "WEBDEV", "openid_token": oid_w1}),
            diagnostic=env.broker.Decision(),
        )
    assert exc1.value.code == 503
    assert broker.cleanups.get(ROOM_AUTO) is True and ROOM_AUTO in broker.room_tickets

    # 4) Same check for the except SynapseError handler path.
    st_w2, oid_w2 = await broker.issue_openid(env.request(env.owner, "WEBDEV"), env.owner, diagnostic=env.broker.Decision())
    assert st_w2 == 200
    env.rpc_error = broker_stubs.SynapseError(503, "livekit outage")
    with pytest.raises(broker_stubs.SynapseError):
        await broker.exchange(
            env.request(env.owner, "WEBDEV", body={"room": ROOM_AUTO, "device_id": "WEBDEV", "openid_token": oid_w2}),
            diagnostic=env.broker.Decision(),
        )
    assert broker.cleanups.get(ROOM_AUTO) is True and ROOM_AUTO in broker.room_tickets

    # 5) LiveKit recovers: reconcile retries DeleteRoom and then drops the dynamic entry.
    env.rpc_error = None
    env.rpc.clear()
    await broker.reconcile()
    assert any(url.endswith("/DeleteRoom") and body == {"room": expected_sfu} for url, body in env.rpc)
    assert ROOM_AUTO not in broker.room_tickets and ROOM_AUTO not in broker.cleanups


async def test_m3_broker_unlisted_scan_cheap_policy_first_cap_isolation_and_no_global_lock(
    stubs, tmp_path, monkeypatch, caplog
):
    # A) Cheap policy state is checked first; non-qualifying unlisted rooms never load m.room.member.
    env = BrokerV4Env(stubs, tmp_path / "m3_a")
    room_public = "!m3public00000001"
    room_fed = "!m3federate000001"
    room_noenc = "!m3unenc000000001"
    room_broken = "!m3broken00000001"
    room_slow = "!m3slow0000000001"
    env.build_state(ROOM_LISTED, owner_joins=[("PHONE", "$listed_ok")], bot_join=True)
    env.build_state(room_public, join_rule="public")
    env.build_state(room_fed, federate=True)
    env.build_state(room_noenc, encrypted=False)
    env.user_rooms[env.owner].update({room_broken, room_slow})
    env.user_rooms[env.bot].update({room_broken, room_slow})

    monkeypatch.setattr(stubs.broker, "UNLISTED_STATE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(stubs.broker, "UNLISTED_SCAN_BUDGET_S", 0.5)

    async def state_hook(room, state_filter):
        if room == room_broken:
            raise RuntimeError("corrupt room state")
        if room == room_slow:
            await asyncio.sleep(5.0)
        return None

    env.state_hook = state_hook
    broker = env.make()

    # Raising and slow unlisted rooms MUST NOT fail a listed-room OpenID or exchange request.
    st_oid, oid = await asyncio.wait_for(
        broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision()),
        timeout=1.0,
    )
    assert st_oid == 200
    st_ex, _ = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_LISTED, "device_id": "PHONE", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex == 200

    # Non-qualifying unlisted rooms were queried ONLY with POLICY_STATE (never m.room.member).
    for cheap_skip in (room_public, room_fed, room_noenc):
        filters = [sf for r, sf in env.state_calls if r == cheap_skip]
        assert filters and all(sf == stubs.broker.POLICY_STATE for sf in filters)
        assert all(("m.room.member", None) not in sf for sf in filters)

    # Even if get_rooms_for_user fails, listed-room OpenID STILL succeeds (fail closed for unlisted only).
    env.rooms_for_user_error = RuntimeError("db timeout")
    st_oid2, _ = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    assert st_oid2 == 200
    env.rooms_for_user_error = None

    # B) Cap MAX_UNLISTED_SCAN (default 256): unlisted rooms past the cap are skipped (fail closed) and logged.
    assert stubs.broker.MAX_UNLISTED_SCAN == 256
    env_cap = BrokerV4Env(stubs, tmp_path / "m3_cap")
    monkeypatch.setattr(stubs.broker, "MAX_UNLISTED_SCAN", 2)
    monkeypatch.setattr(stubs.broker, "UNLISTED_STATE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(stubs.broker, "UNLISTED_SCAN_BUDGET_S", 2.0)
    capped_rooms = ["!u01cap", "!u02cap", "!u03cap", "!u04cap"]
    for rid in capped_rooms[:-1]:
        env_cap.build_state(rid)
    env_cap.build_state(capped_rooms[-1], owner_joins=[("PHONE", "$p_cap")], bot_join=True)
    broker_cap = env_cap.make()
    # Bot OpenID requires a matched call membership; !u04cap is past cap=2 so it must fail closed and not be read.
    with caplog.at_level(logging.WARNING), pytest.raises(broker_stubs.SynapseError):
        await broker_cap.issue_openid(
            env_cap.request(env_cap.bot, "BOTDEV", TOKEN_BOT), env_cap.bot, diagnostic=env_cap.broker.Decision()
        )
    assert any("unlisted room scan capped (skipped=2)" in r.getMessage() for r in caplog.records)
    queried_rooms = {r for r, _ in env_cap.state_calls}
    assert "!u01cap" in queried_rooms and "!u02cap" in queried_rooms
    assert "!u03cap" not in queried_rooms and "!u04cap" not in queried_rooms

    # C) Global broker.lock is NOT held while reading unlisted-room state in exchange().
    env_lock = BrokerV4Env(stubs, tmp_path / "m3_lock")
    monkeypatch.setattr(stubs.broker, "UNLISTED_STATE_TIMEOUT_S", 2.0)
    broker_lock = env_lock.make()
    _, oid_slow = await broker_lock.issue_openid(
        env_lock.request(env_lock.owner, "PHONE"), env_lock.owner, diagnostic=env_lock.broker.Decision()
    )
    _, oid_listed = await broker_lock.issue_openid(
        env_lock.request(env_lock.owner, "PHONE"), env_lock.owner, diagnostic=env_lock.broker.Decision()
    )
    entered_slow = asyncio.Event()
    release_slow = asyncio.Event()

    async def lock_hook(room, state_filter):
        if room == room_slow:
            entered_slow.set()
            await release_slow.wait()
            return {}
        return None

    env_lock.state_hook = lock_hook
    task_slow = asyncio.create_task(broker_lock.exchange(
        env_lock.request(env_lock.owner, "PHONE", body={"room": room_slow, "device_id": "PHONE", "openid_token": oid_slow}),
        diagnostic=env_lock.broker.Decision(),
    ))
    await asyncio.wait_for(entered_slow.wait(), timeout=1.0)
    # Listed-room exchange completes immediately while unlisted room_slow is blocked reading state!
    st_listed, _ = await asyncio.wait_for(
        broker_lock.exchange(
            env_lock.request(env_lock.owner, "PHONE", body={"room": ROOM_LISTED, "device_id": "PHONE", "openid_token": oid_listed}),
            diagnostic=env_lock.broker.Decision(),
        ),
        timeout=0.5,
    )
    assert st_listed == 200
    release_slow.set()
    with pytest.raises(broker_stubs.SynapseError):
        await task_slow
    assert room_slow not in broker_lock._dynamic_locks


async def test_m4_initial_sync_filters_to_listed_rooms_and_bounds_unlisted_sync_work(tmp_path):
    from matrix_caller.transport import rtc_native

    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed", ROOM_AUTO: "sess-auto"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]

    sync_queries = []
    many_unlisted = [f"!floodauto{i:04d}" for i in range(rtc_native.MAX_AUTO_ROOMS_PER_SYNC + 5)]
    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        ROOM_AUTO: _qualifying_room_meta(ROOM_AUTO),
        **{rid: _qualifying_room_meta(rid, joined=(OWNER, BOT, "@third:example.org")) for rid in many_unlisted},
    }

    def batch_flood():
        joined = {}
        for idx, rid in enumerate(many_unlisted):
            ev = _owner_join_event(rid, "PHONE", f"$fl_{idx}")
            joined[rid] = {"timeline": {"events": [ev]}, "state": {"events": []}}
        return {"next_batch": "s_flood", "rooms": {"join": joined}}

    def batch_auto():
        ev = _owner_join_event(ROOM_AUTO, "PHONE", "$auto_after_arm")
        rooms_meta[ROOM_AUTO] = _qualifying_room_meta(ROOM_AUTO, call_events=[ev])
        return {"next_batch": "s_auto", "rooms": {"join": {
            ROOM_AUTO: {"timeline": {"events": [ev]}, "state": {"events": []}},
        }}}

    batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}}}},
        batch_flood,
        batch_auto,
    ]
    base_transport = _make_signaling_http(rooms_meta=rooms_meta, sync_batches=batches)
    verified_unlisted = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/_matrix/client/v3/sync":
            sync_queries.append((request.url.params.get("since"), json.loads(request.url.params["filter"])))
        elif request.url.path.startswith("/_matrix/client/v3/rooms/") and request.url.path.endswith("/joined_members"):
            from urllib.parse import unquote
            rid = unquote(request.url.path[len("/_matrix/client/v3/rooms/"):-len("/joined_members")])
            if rid != ROOM_LISTED:
                verified_unlisted.append(rid)
        return base_transport.handle_request(request)

    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign,
                        auto_rooms=True, enabled_rooms=(ROOM_LISTED,))
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=httpx.MockTransport(recording_handler))
    _attach_fake_crypto(sig, ("PHONE",))
    try:
        store = CallStore(tmp_path / "m4.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 500.0,
        )
        # 1) Initial sync (since=None) MUST filter rooms to listed rooms only.
        assert await watcher.poll() is None and watcher.since == "s0"
        assert sync_queries[0][0] is None
        assert sync_queries[0][1]["room"]["rooms"] == [ROOM_LISTED]

        # 2) Incremental sync omits rooms filter and bounds per-sync unlisted candidate verification.
        assert await watcher.poll() is None and watcher.since == "s_flood"
        assert sync_queries[1][0] == "s0"
        assert "rooms" not in sync_queries[1][1]["room"]
        assert len(verified_unlisted) == service._MAX_AUTO_CANDIDATES_PER_POLL

        # 3) Later incremental sync still discovers and admits a qualifying unlisted room!
        found = await watcher.poll()
        assert found is not None and found[0].target_room_id == ROOM_AUTO
    finally:
        await sig.close()


async def test_m4_watcher_raising_and_slow_unlisted_room_does_not_fail_listed_room_call(
    tmp_path, monkeypatch, caplog
):
    master = b64key()
    home = _make_home(tmp_path, master)
    _write_sessions(home, {ROOM_LISTED: "sess-listed"})
    assign = load_assignment(home / "rtc-native" / "room.json", PROFILE)
    settings = load_settings(_raw_auto(master, auto_rooms=True, rooms=(ROOM_LISTED,)))
    peer = settings.recipients["owner"]
    room_broken = "!watcherbroken00001"
    room_slow = "!watcherslow0000001"

    monkeypatch.setattr(service, "_AUTO_CANDIDATE_TIMEOUT_S", 0.05)

    rooms_meta = {
        ROOM_LISTED: _qualifying_room_meta(ROOM_LISTED),
        room_broken: _qualifying_room_meta(room_broken),
        room_slow: _qualifying_room_meta(room_slow),
    }

    def batch_mixed():
        ev_broken = _owner_join_event(room_broken, "PHONE", "$wb")
        ev_slow = _owner_join_event(room_slow, "PHONE", "$ws")
        ev_listed = _owner_join_event(ROOM_LISTED, "PHONE", "$wl")
        rooms_meta[ROOM_LISTED] = _qualifying_room_meta(ROOM_LISTED, call_events=[ev_listed])
        return {"next_batch": "s1", "rooms": {"join": {
            room_broken: {"timeline": {"events": [ev_broken]}, "state": {"events": []}},
            room_slow: {"timeline": {"events": [ev_slow]}, "state": {"events": []}},
            ROOM_LISTED: {"timeline": {"events": [ev_listed]}, "state": {"events": []}},
        }}}

    sync_batches = [
        {"next_batch": "s0", "rooms": {"join": {ROOM_LISTED: {}}}},
        batch_mixed,
    ]
    sig = RingSignaling(PROFILE.origin, "tok", PROFILE.sfu_url, BOT, assign,
                        auto_rooms=True, enabled_rooms=(ROOM_LISTED,))
    sig.client = httpx.AsyncClient(base_url=PROFILE.origin, transport=_make_signaling_http(
        rooms_meta=rooms_meta, sync_batches=sync_batches))
    _attach_fake_crypto(sig, ("PHONE",))

    orig_verify_room = sig.verify_room

    async def fault_verify_room(p):
        if p.room_id == room_broken:
            raise RuntimeError("broken unlisted room")
        if p.room_id == room_slow:
            await asyncio.sleep(5.0)
        return await orig_verify_room(p)

    monkeypatch.setattr(sig, "verify_room", fault_verify_room)
    try:
        store = CallStore(tmp_path / "m4_iso.db")
        watcher = service.InboundWatcher(
            signaling=sig, store=store, settings=settings, peer=peer,
            room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=home, clock=lambda: 600.0,
        )
        assert await watcher.poll() is None and watcher.since == "s0"
        with caplog.at_level(logging.INFO):
            found = await asyncio.wait_for(watcher.poll(), timeout=1.0)
        assert found is not None
        rec, member = found
        assert rec.target_room_id == ROOM_LISTED and member.event_id == "$wl"
        assert watcher.since == "s1"
        info_logs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any("reason=room_state_timeout" in m for m in info_logs)
        assert all(room_broken not in m and room_slow not in m for m in info_logs)
    finally:
        await sig.close()


# ── Fix 4 regression tests (M5, L5, L7) ──────────────────────────────────────────────────────────────────


async def test_m5_broker_live_unlisted_timeout_and_three_consecutive_misses(stubs, tmp_path, monkeypatch):
    # Verify production defaults: 0.5 s OpenID scan limit, 5 s live-call limit, 3-miss threshold, 6 s watcher budget.
    assert stubs.broker.UNLISTED_STATE_TIMEOUT_S == 0.5
    assert stubs.broker.UNLISTED_LIVE_TIMEOUT_S == 5.0
    assert stubs.broker.UNLISTED_LIVE_MISS_LIMIT == 3
    assert service._AUTO_CANDIDATE_TIMEOUT_S == 6.0

    env = BrokerV4Env(stubs, tmp_path / "m5")
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$m5_1")], bot_join=True)
    delay = 0.0

    async def slow_hook(room, state_filter):
        if room == ROOM_AUTO and delay > 0:
            await asyncio.sleep(delay)
        return None

    env.state_hook = slow_hook
    broker = env.make()
    expected_sfu = broker.room.sfu_room_for(ROOM_AUTO)
    # Run the one-time startup reconcile for listed rooms so ROOM_LISTED's initial cleanup does not appear below.
    await broker.reconcile()
    env.rpc.clear()

    # 1) Live-call paths (exchange, admit, reconcile) use UNLISTED_LIVE_TIMEOUT_S (not the 0.5 s OpenID scan limit).
    monkeypatch.setattr(stubs.broker, "UNLISTED_STATE_TIMEOUT_S", 0.02)
    monkeypatch.setattr(stubs.broker, "UNLISTED_LIVE_TIMEOUT_S", 0.5)
    st_oid, oid = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    assert st_oid == 200
    delay = 0.03  # 0.06 s total across two state reads: exceeds scan timeout (0.02 s), well under live timeout (0.5 s)
    st_ex, ex = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_AUTO, "device_id": "PHONE", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex == 200
    st_ad, _ = await broker.admit(
        env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {ex['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ad == 200
    env.rpc.clear()
    await broker.reconcile()
    assert env.owner in broker.room_tickets[ROOM_AUTO] and env.rpc == []

    # 2) One or two slow timeouts during a live auto call MUST NOT end it; a healthy check resets the streak;
    #    three consecutive timeouts tear the call down.
    monkeypatch.setattr(stubs.broker, "UNLISTED_LIVE_TIMEOUT_S", 0.03)
    delay = 0.1  # exceeds 0.03 s live timeout
    env.rpc.clear()
    await broker.reconcile()  # miss 1
    assert env.owner in broker.room_tickets[ROOM_AUTO] and env.rpc == []
    await broker.reconcile()  # miss 2
    assert env.owner in broker.room_tickets[ROOM_AUTO] and env.rpc == []

    # Healthy check resets consecutive miss count back to 0.
    delay = 0.0
    await broker.reconcile()
    assert broker._reconcile_misses.get(ROOM_AUTO, 0) == 0
    st_ad2, _ = await broker.admit(
        env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {ex['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ad2 == 200

    # Three consecutive timeouts in a row DO tear down the call and delete the SFU room.
    delay = 0.1
    env.rpc.clear()
    await broker.reconcile()  # miss 1
    assert env.owner in broker.room_tickets[ROOM_AUTO] and env.rpc == []
    await broker.reconcile()  # miss 2
    assert env.owner in broker.room_tickets[ROOM_AUTO] and env.rpc == []
    await broker.reconcile()  # miss 3 -> tear down!
    assert ROOM_AUTO not in broker.room_tickets
    assert any(url.endswith("/DeleteRoom") and body == {"room": expected_sfu} for url, body in env.rpc)
    d_stale = env.broker.Decision()
    with pytest.raises(broker_stubs.SynapseError):
        await broker.admit(
            env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {ex['jwt']}"}),
            diagnostic=d_stale,
        )
    assert d_stale.kind == "stale_or_unbound_ticket"

    # 3) A real policy failure (third member joining) MUST still tear down immediately on the first check.
    delay = 0.0
    monkeypatch.setattr(stubs.broker, "UNLISTED_LIVE_TIMEOUT_S", 0.5)
    _, oid2 = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    st_ex2, _ = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_AUTO, "device_id": "PHONE", "openid_token": oid2}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex2 == 200 and env.owner in broker.room_tickets[ROOM_AUTO]
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$m5_1")], bot_join=True,
                    extra_members=(f"@third:{env.server}",))
    env.rpc.clear()
    await broker.reconcile()
    assert ROOM_AUTO not in broker.room_tickets
    assert any(url.endswith("/DeleteRoom") and body == {"room": expected_sfu} for url, body in env.rpc)


async def test_l5_broker_v4_listed_room_keeps_base_pending_invite_behavior(stubs, tmp_path):
    env = BrokerV4Env(stubs, tmp_path / "l5", listed_rooms=(ROOM_LISTED,))
    env.build_state(ROOM_LISTED, owner_joins=[("PHONE", "$pl")], bot_join=True,
                    invited_members=(f"@third:{env.server}",))
    env.build_state(ROOM_AUTO, owner_joins=[("PHONE", "$pu")], bot_join=True,
                    invited_members=(f"@third:{env.server}",))
    broker = env.make()

    # Listed room under v4 keeps base behaviour for pending invites.
    epoch_l, calls_l = await broker.room_snapshot(ROOM_LISTED)
    assert epoch_l is not None and calls_l.get(env.owner) == "$pl"
    st_oid, oid = await broker.issue_openid(env.request(env.owner, "PHONE"), env.owner, diagnostic=env.broker.Decision())
    assert st_oid == 200
    st_ex, ex = await broker.exchange(
        env.request(env.owner, "PHONE", body={"room": ROOM_LISTED, "device_id": "PHONE", "openid_token": oid}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ex == 200
    st_ad, _ = await broker.admit(
        env.request(env.owner, "PHONE", headers_in={"X-RTC-Authorization": f"Bearer {ex['jwt']}"}),
        diagnostic=env.broker.Decision(),
    )
    assert st_ad == 200

    # Unlisted auto room with a pending invite is still refused by the broker.
    epoch_u, calls_u = await broker.room_snapshot(ROOM_AUTO)
    assert epoch_u is None and dict(calls_u) == {}
