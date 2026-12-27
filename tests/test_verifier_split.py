"""Core/verifier split (docs/PORTABLE-SPLIT.md) — SIMULATED: LoopbackTransport phone, scripted fakes.

Proves the seam fails closed: the default DenyVerifier never grants, a configured but unavailable verifier
refuses startup, a crashing or lying verifier cannot open a call, demo verifiers stay on loopback, and the
transport identity checks do not depend on any verifier. Synthetic rules and identities only.
"""

import ast
import asyncio
import dataclasses
import importlib.abc
import importlib.util
import logging
import sys
import time
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

import matrix_caller.config as core_config
from matrix_caller.bridge import BridgeReply
from matrix_caller.config import ConfigError, Limits, load_settings
from matrix_caller.controller import CallController
from matrix_caller.native_rtc import NativeRoom, RtcProfile, join_content, join_expiry
from matrix_caller.policy import InfoPolicy
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.loopback import LoopbackTransport
from matrix_caller.verifier import DenyVerifier, Grant, load_verifier

ROOT = Path(__file__).resolve().parents[1]
FRAME = 1920
ORIGIN = Origin("sess_split", "agent:main:matrix:group:!thread:example.invalid", "matrix")
SYNTHETIC_RULE = "(a * 7 + 3) % 10000"  # the same synthetic rule the controller tests use
RULE_ENV = {"MATRIX_CALLER_AUTH_RULE": SYNTHETIC_RULE}
#: Explicit test injection at the pure verifier seam (the controller injects Hermes's get_secret instead).
RULE_LOOKUP = RULE_ENV.get


def marker(prefix, text):
    raw = (prefix + text).encode()[:FRAME]
    return raw + b"\x00" * (FRAME - len(raw))


def decode(frame):
    return frame.rstrip(b"\x00").decode(errors="replace")


PACK = PromptPack({name: marker("CLIP:", name) for name in PromptPack.REQUIRED}, rate=48000)


def raw_settings(auth=None, transport="loopback"):
    recipient = {"matrix_user_id": "@qa:example.invalid"}
    if transport == "matrixrtc":
        recipient["room_id"] = "!call:example.invalid"
    raw = {"recipients": {"primary": recipient}, "default_recipient": "primary", "transport": transport}
    if auth is not None:
        raw["auth"] = auth
    return raw


MENTAL = {"verifier": "mental_math", "mode": "env", "inputs": {"a": 4}, "answer_digits": [4, 4], "max_attempts": 3}


# --------------------------------------------------------------------------- #
# fakes that record whether anything past the pre-auth boundary was touched
# --------------------------------------------------------------------------- #
class Recorder:
    def __init__(self):
        self.digit_recognizers = 0
        self.stt_created = 0
        self.synth_texts = []
        self.submissions = []

    def digits(self):
        self.digit_recognizers += 1
        return SimpleNamespace(sample_rate=48000, accept=lambda pcm: None, reset=lambda: None)

    def stt(self):
        self.stt_created += 1
        raise AssertionError("post-auth STT must not be created without a grant")


class RecordingSynth:
    sample_rate = 48000

    def __init__(self, recorder):
        self.recorder = recorder

    async def synthesize(self, text):
        self.recorder.synth_texts.append(text)
        yield marker("TTS:", text)


class RecordingBridge:
    def __init__(self, recorder):
        self.recorder = recorder

    async def submit(self, **kw):
        self.recorder.submissions.append(kw)
        raise AssertionError("no owner submission is expected without a grant")


@pytest.fixture
def store(tmp_path):
    return CallStore(tmp_path / "calls.db")


def settings_for(auth=None):
    settings = load_settings(raw_settings(auth))
    return dataclasses.replace(settings, limits=Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2))


def build(store, verifier, script, recorder, *, settings=None):
    controller = CallController(
        store=store, settings=settings or settings_for(), verifier=verifier, transport=LoopbackTransport(script),
        prompts=PACK, digit_recognizer_factory=recorder.digits, stt_factory=recorder.stt,
        synth=RecordingSynth(recorder), info=InfoPolicy(redactor=lambda t: t), bridge=RecordingBridge(recorder),
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.01)
    return controller


async def answer_and_wait(phone):
    await phone.answer()
    await asyncio.sleep(5)  # the controller hangs up; hangup cancels this script


async def run_one(store, verifier, recorder, script=answer_and_wait):
    rec = store.create_call(ORIGIN, recipient="primary", reason="synthetic", now=time.time(),
                            result_summary="synthetic private result")
    controller = build(store, verifier, script, recorder)
    await controller.start()
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    phone = controller.transport.phones[0]
    return controller, rec, phone


def heard(phone):
    return [decode(frame) for frame in phone.heard]


def assert_nothing_private_opened(controller, store, rec, recorder):
    assert store.get(rec.call_id).status == "auth_failed"
    assert recorder.stt_created == 0
    assert recorder.synth_texts == []
    assert recorder.submissions == []
    assert store.pending_admissions(rec.call_id) == []
    assert store.utterances(rec.call_id) == []
    assert controller.active_grant is None
    assert controller._live == {}


# --------------------------------------------------------------------------- #
# DenyVerifier: the default never grants
# --------------------------------------------------------------------------- #
async def test_deny_verifier_never_grants_and_the_call_ends_auth_failed(store):
    recorder = Recorder()
    controller, rec, phone = await run_one(store, DenyVerifier(), recorder)
    assert_nothing_private_opened(controller, store, rec, recorder)
    # only the fixed local announcement and goodbye clips were played; no challenge, no TTS
    assert heard(phone) == ["CLIP:announce", "CLIP:goodbye"]
    assert recorder.digit_recognizers == 0
    assert phone._handle.ended


async def test_deny_verifier_touches_nothing_on_the_context():
    class Untouchable:
        call_id, connection_id, deadline = "c", "k", 0.0

        def __getattr__(self, name):
            raise AssertionError(f"DenyVerifier used ctx.{name}")

    verifier = DenyVerifier()
    assert (verifier.name, verifier.demo) == ("none", False)
    assert await verifier.verify(Untouchable()) is None


@pytest.mark.parametrize("auth", [None, {}, {"verifier": "none"}, {"verifier": "none", "mode": "env"}])
def test_absent_or_none_verifier_loads_deny(auth):
    settings = load_settings(raw_settings(auth))
    assert isinstance(load_verifier(settings, RULE_LOOKUP), DenyVerifier)


# --------------------------------------------------------------------------- #
# configured but unavailable or unknown: fail closed at startup
# --------------------------------------------------------------------------- #
def test_mental_math_with_the_package_unimportable_raises_config_error(monkeypatch):
    settings = load_settings(raw_settings(MENTAL))
    monkeypatch.setitem(sys.modules, "matrix_caller_verifier", None)  # makes the import raise ImportError
    with pytest.raises(ConfigError, match="matrix_caller_verifier"):
        load_verifier(settings, RULE_LOOKUP)


class BrokenPackage(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds matrix_caller_verifier, but executing it raises: a broken install, not a missing one."""

    def find_spec(self, name, path, target=None):
        return importlib.util.spec_from_loader(name, self) if name == "matrix_caller_verifier" else None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise RuntimeError("synthetic-broken-install-detail")


def test_mental_math_package_that_raises_on_import_is_config_error(monkeypatch):
    settings = load_settings(raw_settings(MENTAL))
    monkeypatch.delitem(sys.modules, "matrix_caller_verifier", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenPackage(), *sys.meta_path])
    with pytest.raises(ConfigError, match="RuntimeError") as caught:
        load_verifier(settings, RULE_LOOKUP)
    assert "synthetic-broken-install-detail" not in str(caught.value)


def test_mental_math_loader_crash_is_config_error_without_echoing(monkeypatch):
    import matrix_caller_verifier

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic-internal-detail")

    monkeypatch.setattr(matrix_caller_verifier, "load", boom)
    with pytest.raises(ConfigError) as caught:
        load_verifier(load_settings(raw_settings(MENTAL)), RULE_LOOKUP)
    assert "synthetic-internal-detail" not in str(caught.value)


def test_mental_math_loader_returning_garbage_is_config_error(monkeypatch):
    import matrix_caller_verifier

    for bad in (None, SimpleNamespace(name="mental_math", demo=False),
                SimpleNamespace(name="mental_math", demo="no", verify=lambda ctx: None),
                SimpleNamespace(name="other", demo=False, verify=lambda ctx: None)):
        monkeypatch.setattr(matrix_caller_verifier, "load", lambda *a, _bad=bad, **k: _bad)
        with pytest.raises(ConfigError):
            load_verifier(load_settings(raw_settings(MENTAL)), RULE_LOOKUP)


def test_mental_math_loads_with_a_valid_synthetic_rule():
    from matrix_caller_verifier.mental_math import MentalMathVerifier

    verifier = load_verifier(load_settings(raw_settings(MENTAL)), RULE_LOOKUP)
    assert isinstance(verifier, MentalMathVerifier)
    assert (verifier.name, verifier.demo) == ("mental_math", False)
    assert "a * 7" not in repr(verifier) and "10000" not in repr(verifier)


@pytest.mark.parametrize("env", [{}, {"MATRIX_CALLER_AUTH_RULE": "   "}, {"MATRIX_CALLER_AUTH_RULE": "a"},
                                 {"OTHER": SYNTHETIC_RULE}])
def test_mental_math_without_a_usable_rule_raises_config_error(env):
    with pytest.raises(ConfigError) as caught:
        load_verifier(load_settings(raw_settings(MENTAL)), env.get)
    assert SYNTHETIC_RULE not in str(caught.value)


@pytest.mark.parametrize("name", ["totp", "", "NONE", " none", "mental-math", True, 1, ["mental_math"]])
def test_unknown_verifier_name_raises_config_error(name):
    with pytest.raises(ConfigError, match="auth.verifier"):
        load_settings(raw_settings({"verifier": name}))
    # Settings built some other way are still checked by the loader itself.
    settings = dataclasses.replace(load_settings(raw_settings()), auth_config={"verifier": name})
    with pytest.raises(ConfigError, match="auth.verifier"):
        load_verifier(settings, RULE_LOOKUP)


def test_non_mapping_auth_raises_config_error():
    with pytest.raises(ConfigError):
        load_settings(raw_settings(["verifier", "none"]))
    settings = dataclasses.replace(load_settings(raw_settings()), auth_config="mental_math")
    with pytest.raises(ConfigError):
        load_verifier(settings, RULE_LOOKUP)


def test_core_config_rejects_a_pasted_rule_whatever_the_verifier():
    for auth in ({"rule": "a + 1"}, {"verifier": "none", "rule": "a + 1"}, {**MENTAL, "rule": "a + 1"}):
        with pytest.raises(ConfigError, match="auth.rule") as caught:
            load_settings(raw_settings(auth))
        assert "a + 1" not in str(caught.value)


@pytest.mark.parametrize("auth", [{"verifer": "mental_math"}, {**MENTAL, "max_attempt": 3},
                                  {"verifier": "none", "rule_evn": "MATRIX_CALLER_AUTH_RULE"}, {"Verifier": "none"}],
                         ids=["verifer", "max_attempt", "rule_evn", "capitalised"])
def test_auth_key_typos_are_unknown_key_errors(auth):
    with pytest.raises(ConfigError, match="unknown keys"):
        load_settings(raw_settings(auth))


def test_core_auth_key_list_matches_the_verifier_package():
    from matrix_caller_verifier import config as verifier_config

    assert core_config.VERIFIER_AUTH_KEYS["none"] == frozenset()
    assert core_config.CORE_AUTH_KEYS == frozenset({"verifier", "skip_for_owner_calls"})
    assert core_config.VERIFIER_AUTH_KEYS["mental_math"] | core_config.CORE_AUTH_KEYS == verifier_config._AUTH_KEYS
    assert set(core_config.VERIFIER_AUTH_KEYS) == set(core_config.VERIFIERS)


def test_mental_math_keys_without_a_verifier_warn_and_still_deny(caplog):
    with caplog.at_level(logging.WARNING, logger="matrix_caller.config"):
        settings = load_settings(raw_settings({"mode": "env", "inputs": {"a": 4}}))
    warnings = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.config"]
    assert len(warnings) == 1 and "auth.verifier" in warnings[0]
    assert isinstance(load_verifier(settings, RULE_LOOKUP), DenyVerifier)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.config"):
        load_settings(raw_settings(MENTAL))
        load_settings(raw_settings({}))
        load_settings(raw_settings({"verifier": "none"}))
    assert not [r for r in caplog.records if r.name == "matrix_caller.config"]


def test_shipped_auth_config_is_read_only_and_defaults_to_fail_closed_none():
    settings = load_settings(raw_settings({"mode": "env"}))
    assert settings.auth_config.get("verifier", "none") == "none"
    assert isinstance(settings.auth_config, MappingProxyType)
    with pytest.raises(TypeError):
        settings.auth_config["verifier"] = "mental_math"
    mental = load_settings(raw_settings(MENTAL))
    assert mental.auth_config["verifier"] == "mental_math"
    assert isinstance(mental.auth_config, MappingProxyType)
    assert isinstance(load_verifier(settings, RULE_LOOKUP), DenyVerifier)


def test_core_settings_keep_a_read_only_copy_of_the_raw_auth_section():
    raw = raw_settings({**MENTAL, "inputs": {"a": 4}})
    settings = load_settings(raw)
    raw["auth"]["verifier"] = "none"
    raw["auth"]["inputs"]["a"] = 2
    assert settings.auth_config["verifier"] == "mental_math" and settings.auth_config["inputs"] == {"a": 4}
    assert isinstance(settings.auth_config, MappingProxyType)
    with pytest.raises(TypeError):
        settings.auth_config["verifier"] = "none"
    assert not hasattr(settings, "auth_mode") and not hasattr(settings, "spec")


def test_core_config_no_longer_imports_auth_or_challenge():
    tree = ast.parse((ROOT / "matrix_caller" / "config.py").read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not imported & {"auth", "challenge", "challenge_dsl", "numeric_stt"}
    assert not any(m and m.startswith("matrix_caller_verifier") for m in imported)
    for moved in ("auth", "challenge", "challenge_dsl", "numeric_stt"):
        assert not (ROOT / "matrix_caller" / f"{moved}.py").exists()
        assert (ROOT / "matrix_caller_verifier" / f"{moved}.py").is_file()


# --------------------------------------------------------------------------- #
# misbehaving verifiers cannot open a call
# --------------------------------------------------------------------------- #
class Scripted:
    name = "scripted"
    demo = False

    def __init__(self, action):
        self.action = action
        self.ctx = None

    async def verify(self, ctx):
        self.ctx = ctx
        return await self.action(ctx)


async def test_verifier_exception_means_auth_failed_and_the_call_ends(store):
    async def boom(ctx):
        await ctx.play_digits(["12"])
        raise RuntimeError("synthetic verifier failure")

    recorder = Recorder()
    controller, rec, phone = await run_one(store, Scripted(boom), recorder)
    assert_nothing_private_opened(controller, store, rec, recorder)
    assert heard(phone)[0] == "CLIP:announce" and heard(phone)[-1] == "CLIP:goodbye"
    assert phone._handle.ended


class SyntheticAbort(BaseException):
    """A BaseException that is not cancellation or interpreter exit."""


async def test_verifier_that_never_returns_is_bounded_by_the_call_deadline(store):
    """Final-gate review: a verifier awaiting something other than the context cannot hold the one-call queue; it is
    cut off at the call deadline (max_call_s=5 here) and the call ends auth_failed with nothing private opened."""
    async def hang(ctx):
        await asyncio.Event().wait()

    async def answer_and_stay(phone):
        await phone.answer()
        await asyncio.sleep(30)  # outlives the deadline; hangup cancels this script

    recorder = Recorder()
    started = time.monotonic()
    controller, rec, phone = await run_one(store, Scripted(hang), recorder, script=answer_and_stay)
    assert time.monotonic() - started < 9
    assert_nothing_private_opened(controller, store, rec, recorder)
    assert heard(phone) == ["CLIP:announce", "CLIP:goodbye"]


async def test_verifier_base_exception_is_auth_failed_and_the_call_ends(store):
    async def abort(ctx):
        raise SyntheticAbort

    recorder = Recorder()
    controller, rec, phone = await run_one(store, Scripted(abort), recorder)
    assert_nothing_private_opened(controller, store, rec, recorder)
    assert heard(phone) == ["CLIP:announce", "CLIP:goodbye"]
    assert phone._handle.ended


async def test_verifier_cancellation_is_not_swallowed(store):
    async def cancelled(ctx):
        raise asyncio.CancelledError

    recorder = Recorder()
    rec = store.create_call(ORIGIN, recipient="primary", reason="synthetic", now=time.time())
    controller = build(store, Scripted(cancelled), answer_and_wait, recorder)
    await controller.start()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(controller.run_once(), 10)
    assert recorder.stt_created == 0 and recorder.submissions == []
    assert store.get(rec.call_id).status != "active"


class PermissiveGrant(Grant):
    """A Grant subclass claiming validity for everything; only the exact core class is accepted."""

    def valid_for(self, call_id, connection_id):
        return True

    def revoke(self):
        pass


@pytest.mark.parametrize("forge", ["other_call", "other_connection", "revoked", "duck", "subclass",
                                   "instance_override"])
async def test_grant_for_another_call_or_connection_is_rejected(store, forge):
    issued = []

    async def lie(ctx):
        if forge == "duck":  # not a core Grant, even though it claims to be valid for everything
            grant = SimpleNamespace(valid_for=lambda *a: True, revoke=lambda: None, revoked=False)
        elif forge == "subclass":  # bound to this very call, but not exactly a core Grant
            grant = PermissiveGrant(ctx.call_id, ctx.connection_id, ctx.clock())
        elif forge == "instance_override":  # exact core Grant for another call, permissive valid_for set
            grant = Grant("call_elsewhere", ctx.connection_id, ctx.clock())  # on the instance; core
            grant.valid_for = lambda *a: True  # must call the class method, not this attribute
        else:
            grant = Grant("call_elsewhere" if forge == "other_call" else ctx.call_id,
                          "conn_elsewhere" if forge == "other_connection" else ctx.connection_id, ctx.clock())
            if forge == "revoked":
                grant.revoke()
        issued.append(grant)
        return grant

    recorder = Recorder()
    controller, rec, phone = await run_one(store, Scripted(lie), recorder)
    assert_nothing_private_opened(controller, store, rec, recorder)
    if isinstance(issued[0], Grant):
        assert issued[0].revoked  # the base revoke ran, whatever a subclass overrides
    assert heard(phone) == ["CLIP:announce", "CLIP:goodbye"]


# A granted call that stays live until the test lets it finish, so post-verify behavior can be observed.
class LiveSTT:
    sample_rate = 48000

    def __init__(self):
        self.finals = asyncio.Queue()

    async def start(self):
        pass

    async def feed(self, pcm):
        pass

    async def next_final(self):
        return await self.finals.get()

    async def close(self):
        pass


class OkBridge:
    def __init__(self):
        self.submissions = []

    async def submit(self, **kw):
        self.submissions.append(kw)
        return BridgeReply(text="Hello there.", admission_id="adm_" + kw["submission_id"])


class QuietSynth:
    sample_rate = 48000

    async def synthesize(self, text):
        yield marker("TTS:", text)


class TextDigits:
    """Local digit recognizer fake: 'hears' TXT: marker frames."""

    sample_rate = 48000

    def accept(self, pcm):
        text = decode(pcm)
        return text[4:] if text.startswith("TXT:") else None

    def reset(self):
        pass


async def wait_heard(phone, prefix, *, after=0, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for index, frame in enumerate(phone.heard[after:], start=after):
            if decode(frame).startswith(prefix):
                return index
        await asyncio.sleep(0.005)
    raise AssertionError(f"phone never heard {prefix!r}")


async def run_granted(store, verifier, during, *, phone_auth=None, digits=None):
    """Run one call whose verifier grants; ``during(phone, rig)`` runs while the call is live and post-auth."""
    rig = SimpleNamespace(stt=None, controller=None, active_at_stt=None, digits_created=0, rec=None)

    def stt():
        rig.active_at_stt = rig.controller.active_grant
        rig.stt = LiveSTT()
        return rig.stt

    def digit_factory():
        rig.digits_created += 1
        return (digits or TextDigits)()

    async def phone(p):
        await p.answer()
        if phone_auth is not None:
            await phone_auth(p)
        await wait_heard(p, "TTS:Hello there.")
        await during(p, rig)
        await rig.stt.finals.put(None)  # the caller is done; the conversation completes
        await asyncio.sleep(5)

    rig.rec = store.create_call(ORIGIN, recipient="primary", reason="synthetic", now=time.time())
    rig.bridge = OkBridge()
    rig.controller = CallController(
        store=store, settings=settings_for(), verifier=verifier, transport=LoopbackTransport(phone), prompts=PACK,
        digit_recognizer_factory=digit_factory, stt_factory=stt, synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t), bridge=rig.bridge, frame_pacing_s=0.0, post_auth_guard_s=0.0,
        poll_s=0.01)
    await rig.controller.start()
    assert await asyncio.wait_for(rig.controller.run_once(), 10) == rig.rec.call_id
    rig.phone = rig.controller.transport.phones[0]
    return rig


async def test_core_mints_its_own_grant_and_verifier_tampering_has_no_effect(store):
    class Keeper:
        name, demo = "keeper", False
        grant = None

        async def verify(self, ctx):
            self.grant = Grant(ctx.call_id, ctx.connection_id, ctx.clock())
            return self.grant

    keeper = Keeper()
    seen = {}

    async def during(phone, rig):
        core = rig.controller.active_grant
        seen["core"] = core
        assert core is rig.active_at_stt and type(core) is Grant and core is not keeper.grant
        assert core.valid_for(rig.rec.call_id, phone._handle.connection_id)
        assert keeper.grant.revoked  # the verifier's object was only evidence
        keeper.grant._revoked = False  # tampering with the kept object changes nothing for core
        keeper.grant.call_id = "call_elsewhere"
        assert core.valid_for(rig.rec.call_id, phone._handle.connection_id)

    rig = await run_granted(store, keeper, during)
    assert store.get(rig.rec.call_id).status == "completed"
    assert seen["core"].revoked  # revocation at hangup holds on the core grant
    assert rig.controller.active_grant is None
    assert not keeper.grant.revoked  # the un-revoked verifier object never mattered


async def test_context_is_inert_after_verify_returns_on_a_live_call(store):
    class Lingering:
        name, demo = "lingering", False
        ctx = early = None

        async def verify(self, ctx):
            self.ctx = ctx
            # a listener left running in a background task while verify returns
            self.early = asyncio.create_task(ctx.listen_digits(ctx.clock() + 30, 4, lambda text: text))
            await asyncio.sleep(0.03)  # it has opened auth_listen and is waiting for frames
            return Grant(ctx.call_id, ctx.connection_id, ctx.clock())

    verifier = Lingering()
    checks = {}

    async def during(phone, rig):
        call = rig.controller._live[rig.rec.call_id]
        assert call.phase == "post" and not phone._handle.ended
        # the background listener stops once verify returns, while the call is still live
        await asyncio.wait_for(asyncio.shield(verifier.early), 1.0)
        checks["early"] = verifier.early.result()
        checks["live_after_early"] = not phone._handle.ended
        before = len(phone.heard)
        assert verifier.ctx.stopped()
        await verifier.ctx.play_clip("retry")
        await verifier.ctx.play_digits(["1234"])
        checks["late_listen"] = await verifier.ctx.listen_digits(time.time() + 10, 4, lambda text: text)
        checks["phase"] = call.phase
        checks["new_frames"] = [decode(frame) for frame in phone.heard[before:]]

    rig = await run_granted(store, verifier, during)
    assert checks == {"early": None, "live_after_early": True, "late_listen": None, "phase": "post",
                      "new_frames": []}
    assert rig.digits_created == 1  # only the early listener made a recognizer; the late one did nothing
    assert not any(text.startswith("CLIP:retry") or text.startswith("CLIP:digit_") for text in heard(rig.phone))
    assert store.get(rig.rec.call_id).status == "completed"


async def test_full_mental_math_call_logs_no_challenge_or_answer_digits(store, monkeypatch, caplog):
    """Real MentalMathVerifier through the real controller: one wrong answer, then the right one. No record at
    any logger may carry a challenge input, the expected answer or the caller's reply (including stage=listen)."""
    import matrix_caller_verifier.auth as verifier_auth

    value = 7395  # synthetic fixed draw; the synthetic rule makes the answer 1768
    real_secrets = verifier_auth.secrets
    monkeypatch.setattr(verifier_auth, "secrets", SimpleNamespace(randbelow=lambda bound: value,
                                                                  token_hex=real_secrets.token_hex))
    expected = f"{(value * 7 + 3) % 10000:04d}"
    verifier = load_verifier(load_settings(raw_settings(MENTAL)), RULE_LOOKUP)

    async def say_after_challenge(p, start, text):
        index = await wait_heard(p, "CLIP:digit_", after=start)
        while len(p.heard) < index + 4:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.03)  # listening is open once the challenge has been played
        await p.send(marker("TXT:", text))
        return index + 4

    async def phone_auth(p):
        after = await say_after_challenge(p, 0, "1 1 1 1")
        retry = await wait_heard(p, "CLIP:retry", after=after)
        await say_after_challenge(p, retry, " ".join(expected))
        await wait_heard(p, "CLIP:verified")

    async def during(phone, rig):
        pass

    with caplog.at_level(logging.DEBUG):
        rig = await run_granted(store, verifier, during, phone_auth=phone_auth)
    assert store.get(rig.rec.call_id).status == "completed"
    messages = [r.getMessage() for r in caplog.records]
    assert "rtc_auth stage=submit outcome=retry" in messages and "rtc_auth stage=submit outcome=granted" in messages
    assert any(m.startswith("rtc_auth stage=listen") for m in messages)
    ids = (rig.rec.call_id, rig.phone._handle.connection_id)
    forbidden = {f"{value:04d}", expected, " ".join(expected), "1111", "1 1 1 1"}
    leaks = []
    for message in messages:
        for ident in ids:  # random ids are hex and could contain a digit run by chance
            message = message.replace(ident, "")
        leaks += [(text, message) for text in forbidden if text in message]
    assert not leaks


@pytest.mark.parametrize("play", ["unknown_clip", "non_digit_group"])
async def test_verify_context_plays_only_the_local_pack(store, play):
    async def bad_playback(ctx):
        if play == "unknown_clip":
            await ctx.play_clip("not-in-the-pack")
        else:
            await ctx.play_digits(["12a"])  # digit playback is digits-only, from local clips
        return Grant(ctx.call_id, ctx.connection_id, ctx.clock())  # never reached: playback refused first

    recorder = Recorder()
    controller, rec, phone = await run_one(store, Scripted(bad_playback), recorder)
    assert_nothing_private_opened(controller, store, rec, recorder)
    assert heard(phone) == ["CLIP:announce", "CLIP:goodbye"]


# --------------------------------------------------------------------------- #
# demo verifiers are loopback-only
# --------------------------------------------------------------------------- #
class RealishTransport:
    is_loopback = False


@pytest.mark.parametrize("verifier", [
    SimpleNamespace(name="demo", demo=True, verify=None),
    SimpleNamespace(name="unlabelled", verify=None),  # no demo attribute: treated as demo
    SimpleNamespace(name="truthy", demo=1, verify=None),
], ids=["demo", "unlabelled", "truthy"])
def test_demo_verifier_is_refused_off_loopback(store, verifier):
    async def verify(ctx):
        return None

    verifier.verify = verify
    with pytest.raises(ValueError, match="demo"):
        CallController(store=store, settings=settings_for(), verifier=verifier, transport=RealishTransport(),
                       prompts=PACK, digit_recognizer_factory=None, stt_factory=None, synth=None, info=None,
                       bridge=None)


def test_demo_mental_math_loads_on_loopback_only(store):
    demo = load_settings(raw_settings({"verifier": "mental_math", "mode": "demo", "inputs": {"a": 4}}))
    verifier = load_verifier(demo, {}.get)
    assert verifier.demo is True
    CallController(store=store, settings=demo, verifier=verifier, transport=LoopbackTransport(answer_and_wait),
                   prompts=PACK, digit_recognizer_factory=None, stt_factory=None, synth=None, info=None, bridge=None)
    with pytest.raises(ValueError, match="demo"):
        CallController(store=store, settings=demo, verifier=verifier, transport=RealishTransport(), prompts=PACK,
                       digit_recognizer_factory=None, stt_factory=None, synth=None, info=None, bridge=None)
    with pytest.raises(ConfigError, match="demo"):
        load_verifier(dataclasses.replace(demo, transport="matrixrtc"), {}.get)
    with pytest.raises(ConfigError, match="demo"):
        load_settings(raw_settings({"verifier": "mental_math", "mode": "demo"}, transport="matrixrtc"))


def test_published_demo_rule_cannot_protect_a_real_call():
    from matrix_caller_verifier.config import DEMO_RULE

    settings = load_settings(raw_settings({"verifier": "mental_math", "mode": "env", "inputs": {"a": 4}},
                                          transport="matrixrtc"))
    with pytest.raises(ConfigError, match="demonstration"):
        load_verifier(settings, {"MATRIX_CALLER_AUTH_RULE": DEMO_RULE}.get)


def test_verifier_object_must_be_callable(store):
    with pytest.raises(TypeError):
        CallController(store=store, settings=settings_for(), verifier=SimpleNamespace(name="x", demo=False),
                       transport=LoopbackTransport(answer_and_wait), prompts=PACK, digit_recognizer_factory=None,
                       stt_factory=None, synth=None, info=None, bridge=None)


# --------------------------------------------------------------------------- #
# transport identity checks stay in core, independent of the verifier
# --------------------------------------------------------------------------- #
PROFILE = RtcProfile("example.org", "https://matrix.example.org:8448", "wss://matrix.example.org:8448/livekit/sfu",
                     "rtc-native/room.json")
CALLER, BOT, STAMP = "@caller:example.org", "@bot:example.org", 1_700_000_000_000
ROOM = NativeRoom("!test", {CALLER: "PHONE", BOT: "BOT"}, PROFILE)


def member_event(**change):
    event = {"event_id": "$native", "type": "org.matrix.msc3401.call.member", "sender": CALLER,
             "state_key": f"_{CALLER}_PHONE_m.call", "origin_server_ts": STAMP,
             "content": join_content(ROOM, CALLER, "PHONE", STAMP - 20)}
    event.update(change)
    return event


def test_core_still_refuses_a_non_pinned_peer_or_device():
    def expiry(event):
        return join_expiry(event, ROOM, CALLER, "PHONE", armed_ms=STAMP - 100, now_ms=STAMP + 100)

    assert expiry(member_event()) is not None  # the pinned peer and device are accepted
    assert expiry(member_event(sender="@intruder:example.org")) is None
    assert expiry(member_event(state_key=f"_{CALLER}_OTHER_m.call")) is None
    other_device = member_event()
    other_device["content"] = {**other_device["content"], "device_id": "OTHER"}
    assert expiry(other_device) is None
    # see tests/test_native_rtc.py and tests/test_rtc_signaling.py for the full transport identity suite


def test_identity_modules_never_consult_the_verifier():
    paths = [ROOT / "matrix_caller" / "native_rtc.py", *sorted((ROOT / "matrix_caller" / "transport").glob("*.py"))]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [alias.name for alias in node.names]
            assert not any("verifier" in name for name in names), f"{path.name} imports {names}"


# --------------------------------------------------------------------------- #
# the shipped example config and manifest load through core config
# --------------------------------------------------------------------------- #
def _yaml(path):
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_example_config_loads_through_load_settings():
    raw = _yaml(ROOT / "examples" / "config.example.yaml")["plugins"]["entries"]["matrix-caller"]["settings"]
    settings = load_settings(raw)
    assert isinstance(settings.rtc, RtcProfile) and settings.rtc.server_name == "example.org"
    assert settings.auth_config["verifier"] == "mental_math" and "rule" not in settings.auth_config
    with pytest.raises(ConfigError, match="not set"):
        load_verifier(settings, {}.get)
    verifier = load_verifier(settings, {settings.auth_config["rule_env"]: "3*a+b+7"}.get)  # synthetic (test_mental_qa)
    assert verifier.name == "mental_math" and verifier.demo is False


def test_manifest_config_keys_are_accepted_settings_keys():
    schema = _yaml(ROOT / "matrix_caller" / "plugin.yaml")["config_schema"]
    assert {"auth", "rtc"} <= set(schema) <= core_config._TOP_KEYS


def test_rtc_section_is_optional_and_strict():
    assert load_settings(raw_settings()).rtc is None
    good = {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
            "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"}
    assert load_settings({**raw_settings(), "rtc": good}).rtc == RtcProfile.from_mapping(good)
    for bad in ({**good, "origin": "http://matrix.example.org:8448"}, {**good, "extra": "x"}, "example.org", []):
        with pytest.raises(ConfigError, match="rtc") as caught:
            load_settings({**raw_settings(), "rtc": bad})
        assert "http://matrix.example.org:8448" not in str(caught.value)
