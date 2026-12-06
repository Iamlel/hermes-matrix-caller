"""Same-DM calling through the plugin, the production entrypoint, the origin re-check and the inbound watcher."""

import asyncio
import dataclasses
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from b1_support import (
    BOT, BOT_DEVICE, EVENT_V3, OWNER, PROFILE, ROOM_CLASSIC, ROOM_V12, ROOM_V12_DASH_UNDER,
    b64key, dm_key, room_v1, room_v2, write_json)
from matrix_caller import plugin, service
from matrix_caller.config import ConfigError, Limits, load_settings
from matrix_caller.eligible import bound_origin
from matrix_caller.scheduled_calls import CRON_PLATFORM
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import CallRecord, CallStore, Origin, TrialApprovalError
from matrix_caller.transport.base import CallHandle
from matrix_caller.verifier import DenyVerifier
from secret_route_support import secret_route  # noqa: F401  (opt-in pytest fixture)
from test_b1_transport import FakeSignaling, join

MASTER = b64key()
ROUTE = dm_key(ROOM_V12)
RULE_ENV, RULE = "TEST_CALLER_RULE", "(a * 7 + 3) % 10000"
RTC_TOKEN = "synthetic-rtc-token"
RTC = {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
       "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"}
TEXT_ENV = {"MATRIX_ACCESS_TOKEN": "synthetic-text-token", "MATRIX_DEVICE_ID": "TEXTDEV",
            "MATRIX_ALLOWED_ROOMS": ROOM_V12, "MATRIX_E2EE_MODE": "required", "MATRIX_ALLOWED_USERS": OWNER}


def raw_settings(*, master=True, **over):
    owner = {"matrix_user_id": OWNER, "room_id": ROOM_V12, "rtc_mode": "native"}
    owner.update({"owner_master_key": MASTER} if master else {"device_id": "PHONE"})
    raw = {"recipients": {"owner": owner}, "default_recipient": "owner", "rtc": dict(RTC),
           "auth": {"verifier": "mental_math", "mode": "env", "rule_env": RULE_ENV, "inputs": {"a": 4},
                    "answer_digits": [4, 4], "max_attempts": 3},
           "speech": {"prompt_pack_dir": "speech/prompts", "vosk_model_dir": "speech/vosk",
                      "espeak_root": "speech/espeak"},
           "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True}],
           "ring": {"enabled": True, "inbound": True}}
    raw.update(over)
    return raw


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "profile"
    (root / "rtc-native").mkdir(parents=True)
    write_json(root / "rtc-native" / "room.json", room_v2(master=MASTER))
    write_json(root / "rtc-native" / "bot.json", {"mxid": BOT, "device": BOT_DEVICE, "token": RTC_TOKEN})
    for name in ("prompts", "vosk", "espeak"):
        (root / "speech" / name).mkdir(parents=True)
    return root.resolve()


def binding_for(home):
    return service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home / "plugin-data" / "matrix-caller")


ENVIRON = {RULE_ENV: RULE}


def make_plan(home, raw=None, text_env=None, ring_first=False, *, secret_route=None):
    """``secret_route`` (the opt-in fixture) delivers the synthetic rule through Hermes's scoped helper or, genuinely
    standalone, the explicit controller environment; without it the plain mapping is passed as before."""
    settings = load_settings(raw_settings() if raw is None else raw)
    text = TEXT_ENV if text_env is None else text_env
    if secret_route is None:
        return service.plan_service(binding_for(home), settings, ENVIRON, text, ring_first=ring_first)
    with secret_route.secrets(ENVIRON) as environ:
        return service.plan_service(binding_for(home), settings, environ, text, ring_first=ring_first)


# ── text separation ──────────────────────────────────────────────────────────────────────────────────────


def recipient(**kw):
    return load_settings(raw_settings(**kw)).recipients["owner"]


def test_same_dm_allows_the_dm_to_be_the_typed_room_and_ignores_media_rooms():
    peer = recipient()
    service.check_text_separation(peer, TEXT_ENV, exact_owner=False, same_dm=True)
    service.check_text_separation(peer, {**TEXT_ENV, "MATRIX_CALL_MEDIA_ROOMS": "!unrelated:example.org"},
                                  exact_owner=False, same_dm=True)
    with pytest.raises(ConfigError, match="media room, never a typed"):  # the legacy rule is untouched
        service.check_text_separation(peer, TEXT_ENV, exact_owner=False)


@pytest.mark.parametrize("change, message", [
    ({"MATRIX_ALLOWED_ROOMS": ""}, "typed room"),
    ({"MATRIX_ALLOWED_ROOMS": "!other:example.org"}, "typed rooms"),
    ({"MATRIX_E2EE_MODE": "optional"}, "MATRIX_E2EE_MODE=required"),
    ({"MATRIX_E2EE_MODE": ""}, "MATRIX_E2EE_MODE=required"),
    ({"MATRIX_ALLOWED_USERS": "@someone:example.org"}, "allowed Matrix user"),
    ({"MATRIX_ALLOWED_USERS": ""}, "allowed Matrix user"),
])
def test_same_dm_still_requires_typed_room_e2ee_and_the_owner(change, message):
    with pytest.raises(ConfigError, match=message):
        service.check_text_separation(recipient(), {**TEXT_ENV, **change}, exact_owner=False, same_dm=True)


def test_the_typed_room_may_list_other_rooms_but_must_contain_the_dm():
    service.check_text_separation(recipient(), {**TEXT_ENV, "MATRIX_ALLOWED_ROOMS": f"!x:example.org, {ROOM_V12}"},
                                  exact_owner=False, same_dm=True)


# ── plan and native_bot ──────────────────────────────────────────────────────────────────────────────────


def test_plan_serves_one_enabled_dm_from_the_ring_settings_without_ring_first(home, secret_route):
    plan = make_plan(home, secret_route=secret_route)
    assert plan.eligible.room_id == ROOM_V12 and plan.durable_ring and not plan.ring_first
    assert plan.assignment.version == 2 and plan.assignment.owner_master_key == MASTER
    assert plan.peer.owner_master_key == MASTER and plan.peer.device_id == ""
    assert (plan.record["mxid"], plan.record["device"]) == (BOT, BOT_DEVICE)
    assert RTC_TOKEN not in repr(plan)
    rendezvous_only = make_plan(home, raw_settings(ring={}), secret_route=secret_route)
    assert rendezvous_only.eligible is not None and not rendezvous_only.durable_ring


def test_plan_refuses_zero_or_several_enabled_rooms_and_the_legacy_bundle_flags(home):
    with pytest.raises(ConfigError, match="at least one"):
        make_plan(home, raw_settings(eligible_rooms=[{"room_id": ROOM_V12, "enabled": False}], ring={}))
    with pytest.raises(ConfigError, match="master key and room"):
        make_plan(
            home,
            raw_settings(eligible_rooms=[{"room_id": ROOM_V12, "enabled": True},
                                         {"room_id": ROOM_CLASSIC, "enabled": True}]),
            {**TEXT_ENV, "MATRIX_ALLOWED_ROOMS": f"{ROOM_V12},{ROOM_CLASSIC}"},
        )
    with pytest.raises(ConfigError, match="owner bundle"):
        make_plan(home, ring_first=True)
    with pytest.raises(ConfigError, match="not used with eligible"):
        make_plan(home, raw_settings(owner_trial_id="a" * 32))
    other = raw_settings(eligible_rooms=[{"room_id": ROOM_CLASSIC, "enabled": True}])
    with pytest.raises(ConfigError, match="enabled eligible room"):
        make_plan(home, other)


def test_legacy_plan_is_unchanged_without_eligible_rooms(home, secret_route):
    write_json(home / "rtc-native" / "room.json", room_v1(room="!media:example.org", owner_device="PHONE"))
    raw = raw_settings(master=False)
    del raw["eligible_rooms"], raw["ring"]
    raw["recipients"]["owner"]["room_id"] = "!media:example.org"
    raw["owner_trial_id"] = "a" * 32
    text = {**TEXT_ENV, "MATRIX_ALLOWED_ROOMS": "!typed:example.org", "MATRIX_CALL_MEDIA_ROOMS": "!media:example.org"}
    plan = make_plan(home, raw, text, ring_first=True, secret_route=secret_route)
    assert plan.eligible is None and not plan.durable_ring and dict(plan.assignment.devices) == {OWNER: "PHONE", BOT: BOT_DEVICE}
    with pytest.raises(ConfigError, match="media room, never a typed"):
        make_plan(home, raw, {**text, "MATRIX_ALLOWED_ROOMS": "!media:example.org"}, ring_first=True,
                  secret_route=secret_route)  # DM == typed is only for eligible mode


def test_v1_assignment_works_for_a_pinned_device_dm(home, secret_route):
    write_json(home / "rtc-native" / "room.json", room_v1(owner_device="PHONE"))
    plan = make_plan(home, raw_settings(master=False), secret_route=secret_route)
    assert plan.eligible is not None and plan.assignment.devices[OWNER] == "PHONE"


@pytest.mark.parametrize("mutate, message", [
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v2(master=b64key())), "master key and room"),
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v2(owner="@else:example.org", master=MASTER)), "master key and room"),
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v2(room=ROOM_CLASSIC, master=MASTER)), "master key and room"),
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v2(bot_device="OTHERDEV", master=MASTER)), "bot device"),
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v2(bot="@other:example.org", master=MASTER)), "bot device"),
    (lambda h: write_json(h / "rtc-native" / "bot.json", {"mxid": BOT, "device": "OTHERDEV", "token": RTC_TOKEN}), "bot device"),
    (lambda h: write_json(h / "rtc-native" / "bot.json", {"mxid": OWNER, "device": BOT_DEVICE, "token": RTC_TOKEN}), "bot device"),
    (lambda h: write_json(h / "rtc-native" / "bot.json", {"mxid": BOT, "device": BOT_DEVICE}), "incomplete"),
    (lambda h: write_json(h / "rtc-native" / "room.json", {"version": 2}), "invalid"),
    (lambda h: write_json(h / "rtc-native" / "room.json", room_v1()), "pinned device"),
], ids=range(10))
def test_v2_binding_mismatches_are_refused(home, mutate, message):
    mutate(home)
    with pytest.raises(ConfigError, match=message):
        make_plan(home)


def test_a_v2_assignment_cannot_serve_a_pinned_device_owner_and_v1_not_a_master_key_owner(home):
    with pytest.raises(ConfigError, match="master key and room"):
        make_plan(home, raw_settings(master=False))
    write_json(home / "rtc-native" / "room.json", room_v1())
    with pytest.raises(ConfigError, match="pinned device and room"):
        make_plan(home)


def test_the_rtc_bot_may_not_reuse_the_text_gateways_device(home):
    # The text gateway's token is never looked up (catalog rule 11); a distinct, well-formed device is required, and
    # run's whoami check binds the RTC token to the assignment's bot device.
    with pytest.raises(ConfigError, match="own device session"):
        make_plan(home, text_env={**TEXT_ENV, "MATRIX_DEVICE_ID": BOT_DEVICE})
    with pytest.raises(ConfigError, match="cannot prove"):
        make_plan(home, text_env={k: v for k, v in TEXT_ENV.items() if k != "MATRIX_DEVICE_ID"})
    with pytest.raises(ConfigError, match="cannot prove"):
        make_plan(home, text_env={**TEXT_ENV, "MATRIX_DEVICE_ID": f"{BOT_DEVICE} "})


async def test_build_transport_wires_durable_rings_and_cross_signed_signaling(home, tmp_path, secret_route):
    from matrix_caller.transport.rtc_ring import RingSignaling

    store = CallStore(tmp_path / "calls.db")
    matrix, transport = await service.build_transport(make_plan(home, secret_route=secret_route), store)
    try:
        assert type(matrix) is RingSignaling and matrix.cross_signed_owner and matrix.device == BOT_DEVICE
        assert transport._ring_gate is None and transport._ring_gate_factory is not None
        assert matrix.crypto.cross_signed_self is True and matrix.crypto.record["device"] == BOT_DEVICE
    finally:
        await transport.close()
    assert store.ring_approval("a" * 32) is None
    plan = make_plan(home, raw_settings(ring={}), secret_route=secret_route)
    matrix, transport = await service.build_transport(plan, store)
    try:
        assert transport._ring_gate_factory is not None  # rendezvous still dispatches per call
    finally:
        await transport.close()


# ── origin_refusal ───────────────────────────────────────────────────────────────────────────────────────


def bound_rec(settings, **over):
    room_id, policy = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    fields = dict(call_id="c1", status="dialing", recipient="owner", reason="r", origin=Origin("sess", ROUTE, "matrix"),
                  target_room_id=room_id, origin_room_id=room_id, room_policy_fingerprint=policy, direction="ring")
    fields.update(over)
    return CallRecord(**fields)


def refusal(rec, settings=None, room=ROOM_V12):
    return service.origin_refusal(rec, settings or load_settings(raw_settings()), room)


def test_a_properly_bound_call_is_accepted_for_every_direction():
    settings = load_settings(raw_settings())
    for direction in ("ring", "rendezvous", "inbound"):
        assert refusal(bound_rec(settings, direction=direction), settings) is None
    thread = Origin("sess", dm_key(ROOM_V12, EVENT_V3), "matrix")
    assert refusal(bound_rec(settings, origin=thread), settings) is None


@pytest.mark.parametrize("over, reason", [
    (dict(target_room_id=None), "room_binding_missing"),
    (dict(origin_room_id=None), "room_binding_missing"),
    (dict(room_policy_fingerprint=None), "room_binding_missing"),
    (dict(room_policy_fingerprint=""), "room_binding_missing"),
    (dict(room_policy_fingerprint="0" * 64), "room_policy_drift"),
    (dict(target_room_id=ROOM_CLASSIC), "origin_room_mismatch"),
    (dict(origin_room_id=ROOM_CLASSIC), "origin_room_mismatch"),
    (dict(origin=Origin("sess", dm_key(ROOM_CLASSIC), "matrix")), "origin_room_invalid"),
    (dict(origin=Origin("sess", f"agent:main:matrix:group:{ROOM_V12}", "matrix")), "origin_room_invalid"),
    (dict(origin=Origin("sess", f"agent:main~:matrix:dm:{ROOM_V12}", "matrix")), "origin_room_invalid"),
    (dict(origin=Origin("sess", dm_key(ROOM_V12, "$legacy:example.org"), "matrix")), "origin_room_invalid"),
    (dict(origin=Origin("sess", "", "matrix")), "origin_room_invalid"),
    (dict(origin=Origin("", ROUTE, "matrix")), "origin_missing"),
    (dict(origin=Origin("sess", ROUTE, "telegram")), "origin_platform_not_allowed"),
    (dict(origin=Origin("sess", ROUTE, CRON_PLATFORM)), "origin_platform_not_allowed"),
    (dict(recipient="ghost"), "origin_recipient_mismatch"),
    (dict(direction="sideways"), "origin_direction_invalid"),
    (dict(cron_job_id="job", cron_execution_id="exec"), "origin_mismatch"),
    (dict(cron_job_id="job", cron_execution_id="exec", origin=Origin("s", ROUTE, CRON_PLATFORM), direction="rendezvous"),
     "origin_direction_invalid"),
], ids=range(19))
def test_origin_refusals_in_eligible_mode(over, reason):
    settings = load_settings(raw_settings())
    assert refusal(bound_rec(settings, **over), settings) == reason


def test_origin_refusal_depends_on_the_assignment_and_current_settings():
    settings = load_settings(raw_settings())
    rec = bound_rec(settings)
    assert refusal(rec, settings, room=None) == "origin_room_mismatch"
    assert refusal(rec, settings, room=ROOM_CLASSIC) == "origin_room_mismatch"
    assert refusal(rec, load_settings(raw_settings(ring={})), ) == "ring_disabled"
    assert refusal(bound_rec(settings, direction="inbound"), load_settings(raw_settings(ring={"enabled": True}))) == "inbound_disabled"
    disabled = load_settings(raw_settings(eligible_rooms=[{"room_id": ROOM_V12, "enabled": False}, {"room_id": ROOM_CLASSIC, "enabled": True}],
                                          recipients={"owner": {"matrix_user_id": OWNER, "room_id": ROOM_CLASSIC,
                                                                "owner_master_key": MASTER, "rtc_mode": "native"}}))
    assert refusal(rec, disabled) == "origin_room_invalid"  # the room was disabled after the call was queued
    drifted_owner = load_settings(raw_settings(recipients={"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12,
                                                                     "owner_master_key": b64key(), "rtc_mode": "native"}}))
    assert refusal(rec, drifted_owner) == "room_policy_drift"  # a different owner master changes the policy
    cron = bound_rec(settings, cron_job_id="job", cron_execution_id="exec", origin=Origin("s", ROUTE, CRON_PLATFORM))
    assert refusal(cron, settings) is None


def test_legacy_origin_refusal_ignores_binding_columns():
    legacy = load_settings({"recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12, "device_id": "PHONE",
                                                    "rtc_mode": "native"}}, "default_recipient": "owner", "rtc": dict(RTC)})
    rec = CallRecord("c", "dialing", "owner", "r", Origin("sess", "route", "matrix"))
    assert service.origin_refusal(rec, legacy) is None


# ── plugin ───────────────────────────────────────────────────────────────────────────────────────────────


def make_plugin(tmp_path, monkeypatch, route=ROUTE, platform="matrix", raw=None):
    settings = load_settings(raw or raw_settings())
    store = CallStore(tmp_path / "calls.db")
    ctx = SimpleNamespace(session_surface=lambda: platform, current_cron_execution=lambda: None)
    monkeypatch.setattr(plugin, "_route_key", lambda: route)
    return plugin.CallerPlugin(ctx, settings, None, lambda: store), store


def request(caller, **kw):
    return json.loads(caller.call_me({"reason": "need to talk"}, session_id="sess", **kw))


def test_call_me_binds_the_originating_dm_and_queues_a_durable_ring(tmp_path, monkeypatch):
    caller, store = make_plugin(tmp_path, monkeypatch)
    result = request(caller)
    rec = store.get(result["call_id"])
    assert (rec.direction, rec.target_room_id, rec.origin_room_id) == ("ring", ROOM_V12, ROOM_V12)
    assert rec.room_policy_fingerprint and store.call_ring(rec.call_id)["claimed_at"] is None
    assert service.origin_refusal(rec, caller.settings, ROOM_V12) is None
    assert "owner_trial_id" not in json.dumps(result)  # no one-shot approval is involved


def test_call_me_without_ring_is_a_bound_rendezvous(tmp_path, monkeypatch):
    caller, store = make_plugin(tmp_path, monkeypatch, raw=raw_settings(ring={}))
    rec = store.get(request(caller)["call_id"])
    assert (rec.direction, rec.target_room_id) == ("rendezvous", ROOM_V12) and store.call_ring(rec.call_id) is None


@pytest.mark.parametrize("route, platform", [
    ("", "matrix"), (f"agent:main:matrix:group:{ROOM_V12}", "matrix"), (dm_key(ROOM_CLASSIC), "matrix"),
    (f"agent:main~:matrix:dm:{ROOM_V12}", "matrix"), (dm_key(ROOM_V12, "$legacy:example.org"), "matrix"),
    (f"detached:{ROOM_V12}", "matrix"),
])
def test_call_me_from_any_other_origin_queues_nothing(tmp_path, monkeypatch, route, platform):
    caller, store = make_plugin(tmp_path, monkeypatch, route=route, platform=platform)
    result = request(caller)
    assert "error" in result and "call_id" not in result
    assert store.claim_next(now=time.time()) is None


def test_call_me_ring_budget_errors_are_fixed_codes(tmp_path, monkeypatch):
    caller, store = make_plugin(tmp_path, monkeypatch)
    first = request(caller)
    again = json.loads(caller.call_me({"reason": "something else"}, session_id="sess"))
    assert again == {"error": "ring_live_call"} and first["call_id"]


def test_legacy_call_me_is_unchanged_without_eligible_rooms(tmp_path, monkeypatch):
    legacy = {"recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12, "device_id": "PHONE", "rtc_mode": "native"}},
              "default_recipient": "owner", "rtc": dict(RTC)}
    caller, store = make_plugin(tmp_path, monkeypatch, route="anything", raw=legacy)
    rec = store.get(request(caller)["call_id"])
    assert (rec.direction, rec.target_room_id, rec.room_policy_fingerprint) == ("rendezvous", None, None)
    assert service.origin_refusal(rec, caller.settings) is None


def test_plugin_still_registers_exactly_five_hooks_and_two_tools():
    hooks, tools = [], []
    ctx = SimpleNamespace(get_config=lambda key: None, register_tool=lambda **kw: tools.append(kw["name"]),
                          register_hook=lambda name, fn: hooks.append(name))
    plugin.register(ctx)
    assert len(hooks) == 5 and tools == ["call_me_matrix", "call_status"]


# ── controller dispatch ──────────────────────────────────────────────────────────────────────────────────

PACK = PromptPack({name: b"\x00\x00" * 960 for name in PromptPack.REQUIRED}, rate=48000)


class ScriptedHandle(CallHandle):
    def __init__(self):
        super().__init__("scripted")
        self.emit("ringing")
        self.emit("answered")

    async def send_audio(self, frame):
        pass

    async def hangup(self):
        self.emit("ended", "local hangup")


class RecordingTransport:
    is_loopback = True

    def __init__(self):
        self.contexts, self.placed = [], []

    def expect_call(self, context):
        self.contexts.append(context)

    async def place_call(self, user_id):
        self.placed.append(user_id)
        return ScriptedHandle()

    async def close(self):
        pass


class ExplodingBridge:
    def __init__(self):
        self.submitted = []

    async def submit(self, **kwargs):
        self.submitted.append(kwargs)
        raise AssertionError("context was opened before the caller check")

    async def receipt(self, **kwargs):
        return "terminal"


def controller_for(store, transport, settings, **kw):
    bridge = ExplodingBridge()
    controller = service.ProfileCallController(
        store=store, settings=settings, verifier=DenyVerifier(), transport=transport, prompts=PACK,
        digit_recognizer_factory=None, stt_factory=None, synth=None, info=None, bridge=bridge,
        frame_pacing_s=0.0, poll_s=0.01, assignment_room=ROOM_V12, **kw)
    return controller, bridge


def eligible_settings():
    return dataclasses.replace(load_settings(raw_settings()), limits=Limits(ring_timeout_s=10, max_call_s=5, reply_timeout_s=2))


async def test_controller_tells_the_transport_each_calls_direction_and_room(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    transport = RecordingTransport()
    settings = eligible_settings()
    controller, bridge = controller_for(store, transport, settings)
    await controller.start()
    room_id, policy = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    rec = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=time.time(),
                            target_room_id=room_id, origin_room_id=room_id, room_policy_fingerprint=policy,
                            direction="ring", ring_settings=settings.ring)
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    first = transport.contexts[0]
    assert (first.call_id, first.direction, first.target_room_id, first.member) == (rec.call_id, "ring", ROOM_V12, None)
    assert transport.contexts[-1] is None and transport.placed == [OWNER]
    assert store.get(rec.call_id).status == "auth_failed" and bridge.submitted == []  # verifier first, no context


async def test_an_unbound_or_drifted_queued_call_is_never_placed(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    transport = RecordingTransport()
    controller, _ = controller_for(store, transport, eligible_settings())
    await controller.start()
    rec = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=time.time())
    assert await controller.run_once() == rec.call_id
    after = store.get(rec.call_id)
    assert after.status == "failed" and after.detail == "origin refused: room_binding_missing"
    assert transport.placed == [] and transport.contexts == []


async def test_a_ring_that_waited_past_its_ttl_fails_at_claim_not_by_ringing(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = eligible_settings()
    room_id, policy = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    rec = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=time.time() - 500,
                            target_room_id=room_id, origin_room_id=room_id, room_policy_fingerprint=policy,
                            direction="ring", ring_settings=settings.ring)
    gate = service.call_ring_gate(store, rec.call_id)
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        gate.claim()
    assert store.call_ring(rec.call_id)["claimed_at"] is None


def test_call_ring_gate_claims_then_finishes_once(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = eligible_settings()
    room_id, policy = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    rec = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=time.time(),
                            target_room_id=room_id, origin_room_id=room_id, room_policy_fingerprint=policy,
                            direction="ring", ring_settings=settings.ring)
    gate = service.call_ring_gate(store, rec.call_id)
    gate.claim()
    with pytest.raises(TrialApprovalError):
        gate.claim()
    gate.finish("declined")
    gate.finish("answered")
    assert store.call_ring(rec.call_id)["outcome"] == "declined"


# ── inbound watcher ──────────────────────────────────────────────────────────────────────────────────────


def write_sessions(home, entries):
    path = home / "sessions" / "sessions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"_README": "mirror", **entries}))
    path.chmod(0o600)
    return path


def watcher_for(home, tmp_path, assignment, *, devices=("PHONE",), raw=None, store=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    settings = load_settings(raw or raw_settings())
    sig = FakeSignaling([], assignment, devices=devices)
    store = store or CallStore(tmp_path / "calls.db")
    peer = settings.recipients["owner"]
    return service.InboundWatcher(signaling=sig, store=store, settings=settings, peer=peer,
                                  room=settings.eligible_rooms[0], home=home), sig, store


@pytest.fixture
def assignment(tmp_path):
    from matrix_caller.owner_trust import load_assignment

    return load_assignment(write_json(tmp_path / "assign.json", room_v2(master=MASTER)), PROFILE)


def test_read_session_id_is_read_only_and_fails_closed(home):
    assert service.read_session_id(home, ROUTE) is None  # no file
    path = write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "20260101_abc"}})
    before = path.read_bytes()
    assert service.read_session_id(home, ROUTE) == "20260101_abc"
    assert path.read_bytes() == before
    for bad_mode in (0o660, 0o602):
        path.chmod(bad_mode)
        assert service.read_session_id(home, ROUTE) is None
    path.chmod(0o600)
    assert service.read_session_id(home, dm_key(ROOM_CLASSIC)) is None
    for entry in ({"session_key": "other", "session_id": "s"}, {"session_id": ""}, {"session_id": 5}, {}, "x", None,
                  {"session_key": ROUTE, "session_id": "s" * 300}):
        write_sessions(home, {ROUTE: entry})
        assert service.read_session_id(home, ROUTE) is None
    path.write_text("{not json")
    assert service.read_session_id(home, ROUTE) is None
    path.write_text("[]")
    assert service.read_session_id(home, ROUTE) is None
    path.unlink()
    target = home / "elsewhere.json"
    target.write_text(json.dumps({ROUTE: {"session_id": "s"}}))
    target.chmod(0o600)
    path.symlink_to(target)
    assert service.read_session_id(home, ROUTE) is None


def test_read_session_id_accepts_large_sessions_file_over_1_mib(home):
    assert service._MAX_FILE == 1 << 20
    assert service._MAX_SESSIONS_FILE == 64 << 20
    path = write_sessions(
        home,
        {"_padding": "x" * (6 * 1024 * 1024), ROUTE: {"session_key": ROUTE, "session_id": "20260401_live_dm"}},
    )
    assert path.stat().st_size > 6 * 1024 * 1024
    assert service.read_session_id(home, ROUTE) == "20260401_live_dm"


def test_read_session_id_rejects_file_exceeding_max_sessions_cap(home, monkeypatch):
    monkeypatch.setattr(service, "_MAX_SESSIONS_FILE", 4096)
    small = write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "within-cap"}})
    assert small.stat().st_size <= 4096
    assert service.read_session_id(home, ROUTE) == "within-cap"

    large = write_sessions(home, {"_padding": "x" * 5000, ROUTE: {"session_key": ROUTE, "session_id": "over-cap"}})
    assert large.stat().st_size > 4096
    assert service.read_session_id(home, ROUTE) is None


def test_read_session_id_returns_none_for_large_sessions_file_missing_route(home):
    path = write_sessions(
        home,
        {"_padding": "x" * (2 * 1024 * 1024), dm_key(ROOM_CLASSIC): {"session_key": dm_key(ROOM_CLASSIC), "session_id": "other"}},
    )
    assert path.stat().st_size > service._MAX_FILE
    assert service.read_session_id(home, ROUTE) is None


def test_read_session_id_rejects_symlink_and_directory(home):
    sessions_dir = home / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    path = sessions_dir / "sessions.json"

    target = home / "real-sessions.json"
    target.write_text(json.dumps({ROUTE: {"session_key": ROUTE, "session_id": "from-symlink"}}))
    target.chmod(0o600)
    path.symlink_to(target)
    assert service.read_session_id(home, ROUTE) is None

    path.unlink()
    path.mkdir(mode=0o700)
    assert service.read_session_id(home, ROUTE) is None


def test_read_session_id_rejects_malformed_and_non_dict_json(home):
    path = write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "valid"}})
    assert service.read_session_id(home, ROUTE) == "valid"

    for payload in (b"{malformed json", b"\xff\xfe", b"[]", b'"str"', b"123"):
        path.write_bytes(payload)
        path.chmod(0o600)
        assert service.read_session_id(home, ROUTE) is None


async def arm(watcher):
    assert await watcher.poll() is None  # the first poll only takes a sync position
    assert watcher.since == "s0"


async def test_a_fresh_verified_owner_join_creates_a_bound_inbound_call(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    watcher, sig, store = watcher_for(home, tmp_path, assignment)
    try:
        await arm(watcher)
        assert await watcher.poll() is None  # idle room
        sig.batches = [[join("PHONE", "$owner")]]
        found = await watcher.poll()
        assert found is not None
        rec, member = found
        assert (rec.direction, rec.status, rec.origin.session_id, rec.origin.route_key) == ("inbound", "dialing", "sess-dm-1", ROUTE)
        assert (rec.target_room_id, rec.origin_room_id) == (ROOM_V12, ROOM_V12) and member.event_id == "$owner"
        assert ("verify_membership", "$owner", "") in sig.log and member.identity == f"{OWNER}:PHONE"
        assert service.origin_refusal(rec, watcher.settings, ROOM_V12) is None
        assert not [e for e in sig.log if isinstance(e, tuple) and e[0] in ("member_event", "request")]  # the bot wrote nothing
    finally:
        await sig.close()


async def test_without_a_readable_session_nothing_is_recorded(home, tmp_path, assignment):
    watcher, sig, store = watcher_for(home, tmp_path, assignment)  # no sessions.json at all
    try:
        await arm(watcher)
        sig.batches = [[join("PHONE", "$owner")]]
        assert await watcher.poll() is None
        assert watcher.since is None  # re-armed from a fresh position
        assert store.claim_next(now=time.time()) is None
        with pytest.raises(TrialApprovalError):  # and a revoked session is refused too
            store.create_inbound_call(Origin("s", ROUTE, "matrix"), recipient="owner", target_room_id="", origin_room_id="x",
                                      room_policy_fingerprint="f", now=1.0, ring_settings=watcher.settings.ring)
        import sqlite3

        assert sqlite3.connect(store.path).execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 0
    finally:
        await sig.close()


async def test_a_revoked_dm_session_is_refused(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    watcher, sig, store = watcher_for(home, tmp_path, assignment)
    store.revoke_thread(session_ids=["sess-dm-1"], now=1.0)
    try:
        await arm(watcher)
        sig.batches = [[join("PHONE", "$owner")]]
        assert await watcher.poll() is None
    finally:
        await sig.close()


async def test_session_reset_revokes_only_old_session_and_inbound_watcher_accepts_new_dm(
    home, tmp_path, assignment, monkeypatch
):
    caller, store = make_plugin(tmp_path, monkeypatch)
    store.record_compaction(old_session_id="older-dm", new_session_id="old-dm")
    caller.on_session_reset(session_id="new-dm", old_session_id="old-dm")

    assert store.sessions_revoked("old-dm")
    assert store.aliases_revoked("old-dm")
    assert store.aliases_revoked("older-dm")
    assert not store.sessions_revoked("new-dm")
    assert not store.aliases_revoked("new-dm")

    # Compaction propagation on the reset old-dm lineage remains unchanged.
    store.record_compaction(old_session_id="old-dm", new_session_id="old-compacted")
    assert store.sessions_revoked("old-compacted")
    assert store.aliases_revoked("old-compacted")
    assert not store.aliases_revoked("new-dm")

    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "new-dm"}})
    watcher, sig, _ = watcher_for(home, tmp_path, assignment, store=store)
    try:
        await arm(watcher)
        sig.batches = [[join("PHONE", "$owner")]]
        found = await watcher.poll()
        assert found is not None
        rec, member = found
        assert (rec.direction, rec.status, rec.origin.session_id) == ("inbound", "dialing", "new-dm")
        assert member.event_id == "$owner"
    finally:
        await sig.close()


def test_session_reset_legacy_signatures_revoke_only_old_session(tmp_path, monkeypatch):
    caller, store = make_plugin(tmp_path, monkeypatch)
    caller.on_session_reset(session_id="legacy-only")
    assert store.sessions_revoked("legacy-only")

    caller.on_session_reset(session_id="legacy-old", new_session_id="legacy-new")
    assert store.sessions_revoked("legacy-old")
    assert not store.sessions_revoked("legacy-new")

    caller.on_session_reset(session_id="same-new", new_session_id="same-new")
    assert not store.sessions_revoked("same-new")


@pytest.mark.parametrize("batch", [
    lambda: [join("GHOST", "$g")],                                  # not cross-signed
    lambda: [join("PHONE", "$p", sender="@other:example.org")],     # not the owner
    lambda: [join("PHONE", "$p", content_device="TABLET")],         # names disagree
    lambda: [join("PHONE", "$old", stamp=int(time.time() * 1000) - 600_000)],  # before the watch began
    lambda: [{"event_id": "$m", "type": "m.room.message", "sender": OWNER, "content": {}}],
], ids=["unverified", "stranger", "mismatch", "stale", "chatter"])
async def test_only_a_fresh_verified_owner_join_counts(home, tmp_path, assignment, batch):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    watcher, sig, store = watcher_for(home, tmp_path, assignment)
    try:
        await arm(watcher)
        sig.batches = [batch()]
        assert await watcher.poll() is None
        assert store.claim_next(now=time.time()) is None
    finally:
        await sig.close()


async def test_a_second_device_or_the_bots_own_membership_or_a_room_change_refuses(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    bot_join = {"event_id": "$bot", "type": "org.matrix.msc3401.call.member", "sender": BOT,
                "state_key": f"_{BOT}_{BOT_DEVICE}_m.call", "content": {"application": "m.call"}}
    for make in (lambda: [join("PHONE", "$a"), join("TABLET", "$b")], lambda: [join("PHONE", "$a"), bot_join],
                 lambda: [{"type": "m.room.encryption", "state_key": "", "content": {}}]):
        watcher, sig, store = watcher_for(home, tmp_path / str(len(os.listdir(tmp_path))), assignment,
                                          devices=("PHONE", "TABLET"))
        try:
            await arm(watcher)
            batch = make()
            sig.batches = [batch]
            assert await watcher.poll() is None, batch
            assert watcher.since is None, batch
            import sqlite3

            assert sqlite3.connect(store.path).execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 0
        finally:
            await sig.close()


async def test_a_membership_check_failure_or_a_live_call_blocks_the_inbound_call(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    watcher, sig, store = watcher_for(home, tmp_path, assignment)
    try:
        await arm(watcher)
        sig.membership_error = "native member replaced or an unexpected membership exists"
        sig.batches = [[join("PHONE", "$a")]]
        assert await watcher.poll() is None
        sig.membership_error = ""
        await arm(watcher)
        store.create_call(Origin("other", ROUTE, "matrix"), recipient="owner", reason="busy", now=time.time())
        sig.batches = [[join("PHONE", "$b")]]
        assert await watcher.poll() is None  # a call is already waiting or live: ring_live_call
        import sqlite3

        assert sqlite3.connect(store.path).execute("SELECT COUNT(*) FROM calls WHERE direction = 'inbound'").fetchone()[0] == 0
    finally:
        await sig.close()


async def test_reset_forgets_the_position_so_an_old_join_never_starts_a_call(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    watcher, sig, store = watcher_for(home, tmp_path, assignment)
    try:
        await arm(watcher)
        watcher.reset()
        sig.batches = [[join("PHONE", "$during-an-outbound-call")]]
        assert await watcher.poll() is None  # re-arms; the batch is not read as an inbound join
        assert sig.batches  # the stale batch was never even consumed
    finally:
        await sig.close()


async def test_a_failing_room_check_never_leaves_a_half_trusted_state(home, tmp_path, assignment):
    watcher, sig, store = watcher_for(home, tmp_path, assignment)

    async def broken(peer):
        raise SignalingErrorLike("room is not private")

    sig.verify_room = broken
    try:
        assert await watcher.poll() is None and watcher.since is None
    finally:
        await sig.close()


class SignalingErrorLike(Exception):
    pass


# ── inbound through the controller: the caller check comes first ─────────────────────────────────────────


async def test_inbound_call_runs_the_verifier_before_any_context(home, tmp_path, assignment):
    write_sessions(home, {ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-1"}})
    settings = eligible_settings()
    store = CallStore(tmp_path / "calls.db")
    sig = FakeSignaling([], assignment)
    transport = RecordingTransport()
    watcher = service.InboundWatcher(signaling=sig, store=store, settings=settings, peer=settings.recipients["owner"],
                                     room=settings.eligible_rooms[0], home=home)
    controller, bridge = controller_for(store, transport, settings, inbound=watcher)
    try:
        await controller.start()
        assert await controller.run_once() is None  # arms the watcher
        sig.batches = [[join("PHONE", "$owner")]]
        call_id = await asyncio.wait_for(controller.run_once(), 10)
        rec = store.get(call_id)
        assert rec.direction == "inbound" and rec.status == "auth_failed" and rec.origin.session_id == "sess-dm-1"
        assert bridge.submitted == []  # DenyVerifier: no private context was ever opened
        context = transport.contexts[0]
        assert (context.direction, context.member.event_id) == ("inbound", "$owner")
        assert transport.contexts[-1] is None and watcher.since is None
    finally:
        await sig.close()


async def test_the_watcher_stays_quiet_while_a_queued_call_is_served(home, tmp_path, assignment):
    settings = eligible_settings()
    store = CallStore(tmp_path / "calls.db")
    transport = RecordingTransport()
    polled = []

    class CountingWatcher:
        since = None

        async def poll(self):
            polled.append(1)

        def reset(self):
            polled.append("reset")

    controller, _ = controller_for(store, transport, settings, inbound=CountingWatcher())
    await controller.start()
    room_id, policy = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=time.time(),
                      target_room_id=room_id, origin_room_id=room_id, room_policy_fingerprint=policy)
    assert await controller.run_once() is not None
    assert polled == ["reset"]  # served the queued call, then re-armed; it did not poll
    assert await controller.run_once() is None and polled == ["reset", 1]


# ── entrypoint ───────────────────────────────────────────────────────────────────────────────────────────


def test_run_serves_ring_rendezvous_and_inbound_without_ring_first(home, monkeypatch):
    binding = binding_for(home)
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings()))
    monkeypatch.setattr(service, "read_text_settings", lambda environ: dict(TEXT_ENV))
    monkeypatch.setenv(RULE_ENV, RULE)
    ran = []

    async def fake_run(plan, store):
        ran.append((plan.eligible.room_id, plan.ring_first, plan.durable_ring, plan.settings.ring.inbound))

    monkeypatch.setattr(service, "run_service", fake_run)
    assert service.main(["check"]) == 0
    assert service.main(["run"]) == 0
    assert ran == [(ROOM_V12, False, True, True)]
    assert service.main(["run", "--ring-first"]) == 1 and len(ran) == 1  # the legacy flag is for the owner bundle only
    assert service.main(["authorize-ring", "--owner-approved"]) == 1  # and no approval is ever opened here
    assert CallStore(binding.store_path).ring_approval("a" * 32) is None


def test_controller_parser_keeps_the_legacy_flags():
    parser = service.build_parser()
    assert parser.parse_args(["run"]).ring_first is False
    assert parser.parse_args(["run", "--ring-first"]).ring_first is True


def test_room_v12_with_dash_and_underscore_end_to_end_plan_and_plugin(home, tmp_path, monkeypatch, secret_route):
    assert "-" in ROOM_V12_DASH_UNDER and "_" in ROOM_V12_DASH_UNDER and ":" not in ROOM_V12_DASH_UNDER
    write_json(home / "rtc-native" / "room.json", room_v2(room=ROOM_V12_DASH_UNDER, master=MASTER))
    raw = raw_settings(
        recipients={"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12_DASH_UNDER, "owner_master_key": MASTER,
                              "rtc_mode": "native"}},
        eligible_rooms=[{"room_id": ROOM_V12_DASH_UNDER, "enabled": True}],
    )
    plan = make_plan(home, raw, {**TEXT_ENV, "MATRIX_ALLOWED_ROOMS": ROOM_V12_DASH_UNDER}, secret_route=secret_route)
    assert plan.eligible.room_id == ROOM_V12_DASH_UNDER and plan.assignment.room_id == ROOM_V12_DASH_UNDER
    caller, store = make_plugin(tmp_path / "dash", monkeypatch, route=dm_key(ROOM_V12_DASH_UNDER, EVENT_V3), raw=raw)
    result = request(caller)
    rec = store.get(result["call_id"])
    assert rec.target_room_id == ROOM_V12_DASH_UNDER and rec.origin_room_id == ROOM_V12_DASH_UNDER
    assert service.origin_refusal(rec, caller.settings, ROOM_V12_DASH_UNDER) is None
