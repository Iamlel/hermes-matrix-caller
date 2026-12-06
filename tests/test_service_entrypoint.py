"""Production default-profile entrypoint (matrix_caller/service.py). Offline only: a temporary profile home, synthetic
identifiers and tokens, a temporary call store, the in-process loopback transport and in-memory fakes. Nothing here
reads a real profile, account, homeserver, credential or scheduled job, and nothing opens a network connection.
"""

import ast
import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import secrets
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from matrix_caller import service
from matrix_caller.config import ConfigError, Limits, load_settings
from matrix_caller.scheduled_calls import CRON_PLATFORM
from matrix_caller.service import ProfileBinding
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import RING_APPROVAL_S, CallStore, Origin, TrialApprovalError
from matrix_caller.transport.base import CallHandle
from matrix_caller.transport.loopback import LoopbackTransport
from matrix_caller.verifier import DenyVerifier
from secret_route_support import secret_route  # noqa: F401  (opt-in pytest fixture)

OWNER = "@owner:example.org"
BOT = "@bot:example.org"
MEDIA = "!media:example.org"
TYPED = "!typed:example.org"
TRIAL = "a" * 32
RULE_ENV = "TEST_CALLER_RULE"
RULE = "(a * 7 + 3) % 10000"
ENVIRON = {RULE_ENV: RULE}
RTC_TOKEN = "synthetic-rtc-token"
TEXT_ENV = {"MATRIX_ACCESS_TOKEN": "synthetic-text-token", "MATRIX_DEVICE_ID": "TEXTDEV",
            "MATRIX_ALLOWED_ROOMS": TYPED, "MATRIX_CALL_MEDIA_ROOMS": MEDIA, "MATRIX_E2EE_MODE": "required",
            "MATRIX_ALLOWED_USERS": OWNER}
RTC = {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
       "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"}


def raw_settings(**overrides):
    raw = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": MEDIA, "device_id": "PHONE", "rtc_mode": "native"}},
        "default_recipient": "owner",
        "auth": {"verifier": "mental_math", "mode": "env", "rule_env": RULE_ENV, "inputs": {"a": 4},
                 "answer_digits": [4, 4], "max_attempts": 3},
        "rtc": dict(RTC),
        "speech": {"prompt_pack_dir": "speech/prompts", "vosk_model_dir": "speech/vosk", "espeak_root": "speech/espeak"},
        "owner_trial_id": TRIAL,
    }
    raw.update(overrides)
    return raw


def write_private(path, data, mode=0o600):
    path.write_text(data)
    path.chmod(mode)


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "profile"
    (root / "rtc-native").mkdir(parents=True)
    write_private(root / "rtc-native" / "room.json",
                  json.dumps({"version": 1, "room_id": MEDIA, "devices": {OWNER: "PHONE", BOT: "BOTDEV"}}))
    write_private(root / "rtc-native" / "bot.json", json.dumps({"mxid": BOT, "device": "BOTDEV", "token": RTC_TOKEN}))
    for name in ("prompts", "vosk", "espeak"):
        (root / "speech" / name).mkdir(parents=True)
    return root.resolve()


@pytest.fixture
def keep_umask():
    previous = os.umask(0o022)
    os.umask(previous)
    yield
    os.umask(previous)


def binding_for(home):
    return service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home / "plugin-data" / "matrix-caller")


def make_plan(home, *, raw=None, text_env=None, environ=None, ring_first=True, secret_route=None):
    """``environ`` holds the explicit synthetic test secrets. ``secret_route`` (the opt-in fixture) delivers them
    through Hermes's scoped helper or, genuinely standalone, as the explicit controller environment; without it the
    plain mapping is passed as before."""
    settings = load_settings(raw_settings() if raw is None else raw)
    secrets_ = ENVIRON if environ is None else environ
    text = TEXT_ENV if text_env is None else text_env
    if secret_route is None:
        return service.plan_service(binding_for(home), settings, secrets_, text, ring_first=ring_first)
    with secret_route.secrets(secrets_) as controller_environ:
        return service.plan_service(binding_for(home), settings, controller_environ, text, ring_first=ring_first)


# ── profile binding ─────────────────────────────────────────────────────────────────────────────────


def test_binding_uses_one_home_for_store_and_refuses_a_split_or_escaping_binding(home, tmp_path):
    data = home / "plugin-data" / "matrix-caller"
    binding = service.bind_profile({"HERMES_HOME": str(home)}, hermes_home=lambda: home, data_dir=lambda: data)
    assert binding == ProfileBinding(home, data)
    assert binding.store_path == data / "calls.db" and binding.lock_path == data / "controller.lock"
    other = tmp_path / "other-profile"
    other.mkdir()
    with pytest.raises(ConfigError, match="split binding"):
        service.bind_profile({"HERMES_HOME": str(other)}, hermes_home=lambda: home, data_dir=lambda: data)
    with pytest.raises(ConfigError, match="outside the bound profile home"):
        service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: other / "plugin-data")
    with pytest.raises(ConfigError, match="outside the bound profile home"):
        service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home / ".." / "elsewhere")
    with pytest.raises(ConfigError, match="existing absolute directory"):
        service.bind_profile({}, hermes_home=lambda: tmp_path / "missing", data_dir=lambda: data)
    with pytest.raises(ConfigError, match="existing absolute directory"):
        service.bind_profile({}, hermes_home=lambda: "relative/profile", data_dir=lambda: data)

    def broken():
        raise RuntimeError("resolver failed")

    with pytest.raises(ConfigError, match="could not be resolved"):
        service.bind_profile({}, hermes_home=broken, data_dir=lambda: data)
    with pytest.raises(ConfigError, match="could not be resolved"):
        service.bind_profile({}, hermes_home=lambda: home, data_dir=broken)


def test_profile_settings_need_the_enabled_policy_gate():
    entry = {"plugins": {"enabled": ["matrix-caller"], "entries": {"matrix-caller": {"settings": raw_settings()}}}}
    assert service.load_profile_settings(config_loader=lambda: entry).owner_trial_id == TRIAL
    for config in ({}, {"plugins": {"enabled": [], "entries": entry["plugins"]["entries"]}},
                   {"plugins": {"enabled": "matrix-caller"}}, {"plugins": {"enabled": ["matrix-caller"]}}, []):
        with pytest.raises(ConfigError):
            service.load_profile_settings(config_loader=lambda config=config: config)


def test_text_settings_come_from_the_controller_environment_never_the_profile_env(home):
    environ = {**TEXT_ENV, "UNRELATED_SECRET": "x"}
    expected = {k: v for k, v in TEXT_ENV.items() if k != "MATRIX_ACCESS_TOKEN"}
    assert service.read_text_settings(environ) == expected  # known nonsecret keys only, never the token
    write_private(home / ".env", "MATRIX_E2EE_MODE=optional\nMATRIX_DEVICE_ID=BOTDEV\n", 0o644)
    assert service.read_text_settings(environ) == expected  # a profile .env (even an unsafe one) is irrelevant
    assert service.read_text_settings({}) == {}


def test_exclusive_lock_admits_one_writer_at_a_time(tmp_path):
    lock = tmp_path / "data" / "controller.lock"
    with service.exclusive_lock(lock, "controller"):
        assert oct(lock.stat().st_mode & 0o777) == oct(0o600)
        with pytest.raises(ConfigError, match="already holds"):
            with service.exclusive_lock(lock, "controller"):
                pass
    with service.exclusive_lock(lock, "controller"):  # released on exit
        pass


# ── plan: existing owner, pinned device, existing room, separate RTC device ─────────────────────────


def test_plan_binds_the_existing_owner_device_room_and_the_separate_rtc_device(home, secret_route):
    plan = make_plan(home, secret_route=secret_route)
    assert plan.binding.home == home and plan.binding.store_path == home / "plugin-data/matrix-caller/calls.db"
    assert (plan.peer.matrix_user_id, plan.peer.device_id, plan.peer.room_id) == (OWNER, "PHONE", MEDIA)
    assert plan.assignment.room_id == MEDIA and dict(plan.assignment.devices) == {OWNER: "PHONE", BOT: "BOTDEV"}
    assert (plan.record["mxid"], plan.record["device"]) == (BOT, "BOTDEV")
    assert plan.crypto_dir == home / "rtc-native/crypto/bot-BOTDEV"
    assert plan.device_lock == home / "rtc-native/crypto/bot-BOTDEV.lock"
    assert plan.verifier.name == "mental_math" and plan.verifier.demo is False and plan.ring_first
    assert set(plan.speech) == set(service.SPEECH_DIRS)
    assert RTC_TOKEN not in repr(plan) and RULE not in repr(plan)
    phone_first = make_plan(home, ring_first=False, secret_route=secret_route)
    assert not phone_first.ring_first


def _symlinked_record(case):
    record = case.home / "rtc-native" / "bot.json"
    target = case.home / "bot-copy.json"
    write_private(target, record.read_text())
    record.unlink()
    record.symlink_to(target)


def _record(**fields):
    def apply(case):
        record = case.home / "rtc-native" / "bot.json"
        write_private(record, json.dumps({**json.loads(record.read_text()), **fields}))
    return apply


def _owner(**fields):
    return lambda case: case.raw["recipients"]["owner"].update(fields)


def _phone_first_without_bundle(case):
    case.raw["owner_trial_id"] = None
    case.ring = False


def _two_recipients(case):
    _phone_first_without_bundle(case)
    case.raw["recipients"]["other"] = {"matrix_user_id": "@other:example.org", "room_id": MEDIA, "device_id": "X",
                                       "rtc_mode": "native"}


REFUSALS = {
    "ring-first-without-owner-bundle": lambda c: c.raw.update(owner_trial_id=None),
    "loopback-transport": lambda c: c.raw.update(transport="loopback", owner_trial_id=None),
    "two-recipients": _two_recipients,
    "sticky-owner": lambda c: (_phone_first_without_bundle(c), _owner(rtc_mode="sticky")(c)),
    "verifier-none": lambda c: c.raw.update(auth={"verifier": "none"}),
    "rule-missing": lambda c: c.environ.clear(),
    "demo-rule": lambda c: c.environ.update({RULE_ENV: "(a * 3 + 7) % 10000"}),
    "owner-device-mismatch": _owner(device_id="OTHERPHONE"),
    "owner-room-mismatch": lambda c: (_owner(room_id="!other:example.org")(c),
                                      c.text.update(MATRIX_CALL_MEDIA_ROOMS="!other:example.org")),
    "call-room-is-typed-room": lambda c: c.text.update(MATRIX_ALLOWED_ROOMS=f"{TYPED},{MEDIA}"),
    "typed-room-unpinned": lambda c: c.text.pop("MATRIX_ALLOWED_ROOMS"),
    "call-room-not-media-room": lambda c: c.text.update(MATRIX_CALL_MEDIA_ROOMS="!another:example.org"),
    "text-e2ee-optional": lambda c: c.text.update(MATRIX_E2EE_MODE="optional"),
    "owner-not-allowed-user": lambda c: c.text.update(MATRIX_ALLOWED_USERS="@other:example.org"),
    "extra-allowed-user-with-bundle": lambda c: c.text.update(MATRIX_ALLOWED_USERS=f"{OWNER},@other:example.org"),
    "text-device-reused-for-rtc": lambda c: c.text.update(MATRIX_DEVICE_ID="BOTDEV"),
    "text-device-missing-token-present": lambda c: c.text.pop("MATRIX_DEVICE_ID"),
    "text-device-malformed": lambda c: c.text.update(MATRIX_DEVICE_ID="TEXT DEV"),
    "separation-unprovable": lambda c: (c.text.pop("MATRIX_ACCESS_TOKEN"), c.text.pop("MATRIX_DEVICE_ID")),
    "rtc-record-not-private": lambda c: (c.home / "rtc-native" / "bot.json").chmod(0o644),
    "rtc-record-symlink": _symlinked_record,
    "rtc-record-wrong-device": _record(device="OTHERDEV"),
    "rtc-record-is-the-owner": _record(mxid=OWNER, device="PHONE"),
    "rtc-record-incomplete": _record(token=""),
    "assignment-missing": lambda c: (c.home / "rtc-native" / "room.json").unlink(),
    "assignment-writable-by-others": lambda c: (c.home / "rtc-native" / "room.json").chmod(0o666),
    "rtc-profile-missing": lambda c: c.raw.pop("rtc"),
    "speech-escapes-home": lambda c: c.raw["speech"].update(prompt_pack_dir="../outside"),
    "speech-dir-missing": lambda c: (c.home / "speech" / "vosk").rmdir(),
    "cloud-speech": lambda c: c.raw["speech"].update(provider="elevenlabs"),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_plan_fails_closed(home, name, secret_route):
    case = SimpleNamespace(home=home, raw=raw_settings(), text=dict(TEXT_ENV), environ=dict(ENVIRON), ring=True)
    REFUSALS[name](case)
    with pytest.raises(ConfigError):
        make_plan(home, raw=case.raw, text_env=case.text, environ=case.environ, ring_first=case.ring,
                  secret_route=secret_route)


# ── persistent one-shot ring approval ───────────────────────────────────────────────────────────────


def test_store_backed_ring_gate_is_one_shot_and_a_crashed_claim_never_rings_again(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    clock = [1000.0]
    gate = service.ring_gate(store, TRIAL, clock=lambda: clock[0])
    with pytest.raises(TrialApprovalError):
        gate.claim()  # nothing approved: nothing may ring
    store.approve_ring(TRIAL, now=1000.0)
    clock[0] = 1001.0
    gate.claim()
    with pytest.raises(TrialApprovalError):
        gate.claim()  # consumed
    store.recover_after_restart(now=1002.0)  # the run died between claim and outcome
    assert store.ring_approval(TRIAL)["outcome"] == "failed"
    gate.finish("answered")  # a late finish never rewrites the recovered outcome
    assert store.ring_approval(TRIAL)["outcome"] == "failed"
    with pytest.raises(TrialApprovalError):
        gate.claim()
    for missing in (None, ""):
        with pytest.raises(ConfigError):
            service.ring_gate(store, missing)


def test_store_backed_ring_gate_expires_and_records_exactly_one_outcome(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    clock = [100.0]
    gate = service.ring_gate(store, TRIAL, clock=lambda: clock[0])
    store.approve_ring(TRIAL, now=100.0)
    clock[0] = 100.0 + RING_APPROVAL_S
    with pytest.raises(TrialApprovalError):
        gate.claim()  # the window closed
    other = "b" * 32
    gate = service.ring_gate(store, other, clock=lambda: clock[0])
    store.approve_ring(other, now=clock[0])
    gate.claim()
    with pytest.raises(ValueError):
        gate.finish("retry")
    gate.finish("declined")
    gate.finish("failed")
    assert store.ring_approval(other)["outcome"] == "declined"
    assert store.ring_approval(TRIAL)["claimed_at"] is None


# ── transport wiring (constructed only; nothing is contacted) ───────────────────────────────────────


@pytest.mark.parametrize("ring_first", [True, False], ids=["bot-first", "phone-first"])
async def test_build_transport_uses_the_rtc_device_and_swaps_only_the_signaling_class(home, tmp_path, ring_first,
                                                                                      secret_route):
    from matrix_caller.transport.matrixrtc import MatrixRTCTransport
    from matrix_caller.transport.rtc_native import NativeSignaling
    from matrix_caller.transport.rtc_ring import RingSignaling

    store = CallStore(tmp_path / "calls.db")
    plan = make_plan(home, ring_first=ring_first, secret_route=secret_route)
    matrix, transport = await service.build_transport(plan, store)
    try:
        assert type(matrix) is (RingSignaling if ring_first else NativeSignaling)
        assert isinstance(transport, MatrixRTCTransport) and (transport._ring_gate is not None) == ring_first
        assert (matrix.bot_id, matrix.device, matrix.origin) == (BOT, "BOTDEV", RTC["origin"])
        assert matrix.client.headers["Authorization"] == f"Bearer {RTC_TOKEN}"
        assert matrix.crypto.directory == plan.crypto_dir and matrix.crypto.cross_signed_self is True
        assert matrix.crypto.record["device"] == "BOTDEV"
    finally:
        await transport.close()
    assert store.ring_approval(TRIAL) is None  # building a ring-first transport approves nothing


# ── origin-bound controller and scheduler hooks ─────────────────────────────────────────────────────

PACK = PromptPack({name: b"\x00\x00" * 960 for name in PromptPack.REQUIRED}, rate=48000)


def loop_settings():
    settings = load_settings({"recipients": {"owner": {"matrix_user_id": OWNER}}, "default_recipient": "owner",
                              "transport": "loopback"})
    return dataclasses.replace(settings, limits=Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2))


def controller_for(store, transport, settings=None):
    return service.ProfileCallController(
        store=store, settings=settings or loop_settings(), verifier=DenyVerifier(), transport=transport,
        prompts=PACK, digit_recognizer_factory=None, stt_factory=None, synth=None, info=None, bridge=None,
        frame_pacing_s=0.0, poll_s=0.01)


async def declining(phone):
    await phone.decline()


@pytest.mark.parametrize("origin, recipient, reason", [
    (Origin("", "route", "matrix"), "owner", "origin_missing"),
    (Origin("sess", "route", "telegram"), "owner", "origin_platform_not_allowed"),
    (Origin("sess", "route", CRON_PLATFORM), "owner", "origin_platform_not_allowed"),
    (Origin("sess", "route", "matrix"), "ghost", "origin_recipient_mismatch"),
], ids=["no-session", "platform", "cron-platform-without-cron-identity", "recipient"])
async def test_controller_refuses_a_call_whose_origin_is_not_the_trusted_conversation(tmp_path, origin, recipient,
                                                                                     reason):
    store = CallStore(tmp_path / "calls.db")
    transport = LoopbackTransport(declining)
    controller = controller_for(store, transport)
    await controller.start()
    rec = store.create_call(origin, recipient=recipient, reason="r", now=time.time())
    assert await controller.run_once() == rec.call_id
    after = store.get(rec.call_id)
    assert after.status == "failed" and after.detail == f"origin refused: {reason}"
    assert transport.placed == []  # never dialed


async def test_controller_dials_a_call_from_its_trusted_conversation(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    transport = LoopbackTransport(declining)
    controller = controller_for(store, transport)
    await controller.start()
    rec = store.create_call(Origin("sess", "route", "matrix"), recipient="owner", reason="r", now=time.time())
    assert await controller.run_once() == rec.call_id
    assert store.get(rec.call_id).status == "declined" and transport.placed == [OWNER]


async def test_scheduled_call_keeps_its_route_gate_and_a_forged_cron_origin_is_refused(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    transport = LoopbackTransport(declining)
    controller = controller_for(store, transport)
    await controller.start()
    common = dict(job_id="job-1", recipient="owner", reason="r", max_calls=1, window_s=3600.0, max_queue_depth=3)
    queued = store.create_scheduled_call(execution_id="exec-1", origin=Origin("sess", "route", CRON_PLATFORM),
                                         now=time.time(), **common)
    assert await controller.run_once() == queued.call_id
    rec = store.get(queued.call_id)
    assert rec.status == "cancelled" and rec.detail == "scheduled:route_missing"  # dial_gate still decides
    forged = store.create_scheduled_call(execution_id="exec-2", origin=Origin("sess", "route", "matrix"),
                                         now=time.time() + 7200.0, **common)
    assert await controller.run_once() == forged.call_id
    rec = store.get(forged.call_id)
    assert rec.status == "failed" and rec.detail == "origin refused: origin_mismatch"
    assert transport.placed == []


class FakeRingHandle(CallHandle):
    def __init__(self, *, bound, decline_after, outcome):
        super().__init__("fake_" + secrets.token_hex(8))
        if bound is None:
            del self.answer_deadline  # a handle that does not expose the attribute at all
        else:
            self.answer_deadline = time.time() + bound
        self.ring_outcome = outcome
        self.task = asyncio.get_running_loop().create_task(self._script(decline_after))

    async def _script(self, after):
        self.emit("ringing")
        await asyncio.sleep(after)
        self.emit("declined")

    async def send_audio(self, frame):
        pass

    async def hangup(self):
        self.emit("ended", "local hangup")
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task


class FakeRingTransport:
    is_loopback = True

    def __init__(self, **handle):
        self.handle, self.placed = handle, []

    async def place_call(self, user_id):
        self.placed.append(user_id)
        return FakeRingHandle(**self.handle)

    async def close(self):
        pass


@pytest.mark.parametrize("bound, outcome, expected", [
    (5.0, "declined", "declined"),  # the ring's own bound extends the 1 s controller window
    (None, "", "missed"),           # no attribute: the controller window is unchanged
], ids=["ring-bound", "no-attribute"])
async def test_controller_honours_answer_deadline_and_logs_the_ring_outcome(tmp_path, caplog, bound, outcome,
                                                                          expected):
    caplog.set_level(logging.INFO, logger="matrix_caller.service")
    store = CallStore(tmp_path / "calls.db")
    transport = FakeRingTransport(bound=bound, decline_after=1.4, outcome=outcome)
    controller = controller_for(store, transport)
    await controller.start()
    rec = store.create_call(Origin("sess", "route", "matrix"), recipient="owner", reason="r", now=time.time())
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    assert store.get(rec.call_id).status == expected
    logged = [r.getMessage() for r in caplog.records if "ring_outcome=" in r.getMessage()]
    assert logged == ([f"matrix-caller: call {rec.call_id} ring_outcome={outcome}"] if outcome else [])


async def test_controller_start_fails_a_claimed_but_unfinished_ring_closed(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    store.approve_ring(TRIAL, now=time.time())
    service.ring_gate(store, TRIAL).claim()  # a previous run claimed it and died before the outcome
    await controller_for(store, LoopbackTransport(declining)).start()
    assert store.ring_approval(TRIAL)["outcome"] == "failed"
    with pytest.raises(TrialApprovalError):
        service.ring_gate(store, TRIAL).claim()


# ── no synthetic authorization anywhere ─────────────────────────────────────────────────────────────

APPROVALS = ("approve_ring", "approve_owner_trial", "approve_cron_route")


def _approval_calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(function):
                if isinstance(node, ast.Attribute) and node.attr in APPROVALS:
                    found.append((function.name, node.attr))
    return found


def test_only_the_explicit_operator_subcommands_open_an_approval():
    core = Path(service.__file__).resolve().parent
    assert sorted(set(_approval_calls(core / "service.py"))) == [("_authorize", "approve_owner_trial"),
                                                                ("_authorize", "approve_ring")]
    assert _approval_calls(core / "scheduled_calls.py") == [("approve", "approve_cron_route")]
    for name in ("plugin.py", "controller.py", "bridge.py", "verifier.py", "ring_once.py", "ringing.py",
                 *(f"transport/{p.name}" for p in sorted((core / "transport").glob("*.py")))):
        assert _approval_calls(core / name) == [], name
    for function in (service.plan_service, service.run_service, service.build_transport, service.ring_gate):
        assert "_authorize" not in function.__code__.co_names
    parser = service.build_parser()
    for action in ("authorize-ring", "authorize-owner-call"):
        with pytest.raises(SystemExit):
            parser.parse_args([action])  # the owner's approval is an explicit operator flag, never implied
    run = parser.parse_args(["run", "--ring-first"])
    assert run.ring_first is True and not hasattr(run, "owner_approved")


def test_main_opens_a_ring_window_only_through_the_owner_approved_subcommand(home, monkeypatch, keep_umask):
    binding = binding_for(home)
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings()))
    monkeypatch.setattr(service, "read_text_settings", lambda environ: dict(TEXT_ENV))
    monkeypatch.setenv(RULE_ENV, RULE)
    ran = []

    async def fake_run(plan, store):
        ran.append((plan.ring_first, store.ring_approval(TRIAL)))

    monkeypatch.setattr(service, "run_service", fake_run)
    assert service.main(["check", "--ring-first"]) == 0
    assert service.main(["run", "--ring-first"]) == 0
    assert ran == [(True, None)]  # running ring-first approves nothing
    store = CallStore(binding.store_path)
    assert store.ring_approval(TRIAL) is None
    assert service.main(["authorize-ring", "--owner-approved"]) == 0
    assert store.ring_approval(TRIAL)["claimed_at"] is None
    assert service.main(["authorize-ring", "--owner-approved"]) == 1  # one window per owner bundle, ever
    monkeypatch.delenv(RULE_ENV)
    assert service.main(["run", "--ring-first"]) == 1 and len(ran) == 1  # no rule: refused before running
