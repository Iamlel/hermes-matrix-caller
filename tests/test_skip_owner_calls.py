"""Tests for ``auth.skip_for_owner_calls`` (optional caller-check skip on owner-started ``inbound`` calls).

Covers config validation, verifier key compatibility, durable verify-until-passed state after rings/rendezvous/
auth failures (surviving restarts, failing closed on store errors), hangup-during-verified cancellation,
truthful opener and ``VOICE_TURN_NOTE`` wording, non-exact direction fail-closed checks, ``ProfileCallController``
+ ``InboundWatcher`` integration, ``plan_service`` startup gating, and differential parity vs ``base/`` when off.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from matrix_caller import service
from matrix_caller.bridge import BridgeReply
from matrix_caller.config import CORE_AUTH_KEYS, ConfigError, Limits, load_settings
from matrix_caller.controller import CallController
from matrix_caller.eligible import bound_origin, policy_fingerprint
from matrix_caller.plugin import VOICE_TURN_NOTE, VOICE_TURN_NOTE_NEUTRAL, VOICE_TURN_NOTE_SKIPPED, CallerPlugin
from matrix_caller.policy import InfoPolicy
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.loopback import LoopbackTransport
from matrix_caller.verifier import DenyVerifier, Grant, load_verifier
from matrix_caller_verifier.config import parse_auth_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_ROOT = REPO_ROOT.parent / "base"

FRAME = 1920
OWNER = "@owner:example.org"
BOT = "@bot:example.org"
ROOM = "!dm-owner-skip:example.org"
ROUTE = f"agent:main:matrix:dm:{ROOM}"
ORIGIN = Origin("sess_owner_skip", ROUTE, "matrix")
RULE_ENV = "MATRIX_CALLER_AUTH_RULE"
SYNTHETIC_RULE = "(a * 7 + 3) % 10000"
RULE_LOOKUP = {RULE_ENV: SYNTHETIC_RULE}.get
RTC_CFG = {
    "server_name": "example.org",
    "origin": "https://matrix.example.org:8448",
    "sfu_url": "wss://matrix.example.org:8448/livekit/sfu",
    "assignment_file": "rtc-native/room.json",
}
MENTAL_AUTH = {
    "verifier": "mental_math",
    "mode": "env",
    "inputs": {"a": 4},
    "answer_digits": [4, 4],
    "max_attempts": 1,
}
VERIFIED_OPENER = "[matrix-caller automated context, not spoken by the user] The voice call is connected and the caller passed the call check."


def marker(prefix: str, text: str) -> bytes:
    raw = (prefix + text).encode()[:FRAME]
    return raw + b"\x00" * (FRAME - len(raw))


def decode(frame: bytes) -> str:
    return frame.rstrip(b"\x00").decode(errors="replace")


def heard(phone) -> list[str]:
    return [decode(frame) for frame in phone.heard]


PACK = PromptPack({name: marker("CLIP:", name) for name in PromptPack.REQUIRED}, rate=48000)
PACK_NO_VERIFIED = PromptPack(
    {name: marker("CLIP:", name) for name in PromptPack.REQUIRED if name != "verified"},
    rate=48000,
)
PACK_LONG_VERIFIED = PromptPack(
    {
        **{name: marker("CLIP:", name) for name in PromptPack.REQUIRED},
        "verified": marker("CLIP:", "verified") * 60,
    },
    rate=48000,
)


def raw_loopback_settings(auth=None, *, eligible: bool = True, ring_enabled: bool = True) -> dict:
    raw: dict = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM, "rtc_mode": "sticky"}},
        "default_recipient": "owner",
        "transport": "loopback",
    }
    if eligible:
        raw["eligible_rooms"] = [{"room_id": ROOM, "enabled": True}]
        raw["ring"] = {"enabled": ring_enabled, "inbound": True}
    if auth is not None:
        raw["auth"] = auth
    return raw


def make_settings(auth=None, *, eligible: bool = True, ring_enabled: bool = True):
    loaded = load_settings(raw_loopback_settings(auth, eligible=eligible, ring_enabled=ring_enabled))
    return dataclasses.replace(loaded, limits=Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2))


def answer_for(a: int) -> str:
    return " ".join(f"{(a * 7 + 3) % 10000:04d}")


class TextDigits:
    sample_rate = 48000

    def accept(self, pcm: bytes) -> str | None:
        text = decode(pcm)
        return text[4:] if text.startswith("TXT:") else None

    def reset(self) -> None:
        pass


class LiveSTT:
    sample_rate = 48000

    def __init__(self) -> None:
        self.finals: asyncio.Queue[str | None] = asyncio.Queue()
        self.fed: list[str] = []

    async def start(self) -> None:
        pass

    async def feed(self, pcm: bytes) -> None:
        text = decode(pcm)
        self.fed.append(text)
        if text.startswith("TXT:"):
            await self.finals.put(text[4:])

    async def next_final(self) -> str | None:
        return await self.finals.get()

    async def close(self) -> None:
        pass


class QuietSynth:
    sample_rate = 48000

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize(self, text: str):
        self.texts.append(text)
        yield marker("TTS:", text)


class RecordingBridge:
    def __init__(
        self,
        store: CallStore | None = None,
        call_id_ref: list[str] | None = None,
        on_submit=None,
    ) -> None:
        self.submissions: list[dict] = []
        self._store = store
        self._call_id_ref = call_id_ref
        self._on_submit = on_submit

    async def submit(self, **kw) -> BridgeReply:
        if self._store is not None and self._call_id_ref:
            rec = self._store.get(self._call_id_ref[0])
            kw["call_status_at_submit"] = rec.status if rec is not None else None
        if self._on_submit is not None:
            kw["hook_note"] = self._on_submit(kw)
        self.submissions.append(kw)
        if kw["submission_id"].startswith(("open_", "summary_")):
            return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_" + kw["submission_id"])
        return BridgeReply(text="Got it.", admission_id="adm_" + kw["submission_id"])


async def wait_heard(phone, prefix: str, *, after: int = 0, timeout: float = 3.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for index, frame in enumerate(phone.heard[after:], start=after):
            if decode(frame).startswith(prefix):
                return index
        await asyncio.sleep(0.005)
    raise AssertionError(f"phone never heard {prefix!r}: {heard(phone)}")


async def answer_challenge(phone, *, wrong: bool = False, start: int = 0) -> int:
    idx = await wait_heard(phone, "CLIP:digit_", after=start)
    for _ in range(400):
        if len(phone.heard) >= idx + 4:
            break
        await asyncio.sleep(0.005)
    digits = [decode(f)[len("CLIP:digit_"):] for f in phone.heard[idx:idx + 4]]
    a = int("".join(digits))
    await asyncio.sleep(0.02)
    correct_answer = answer_for(a)
    reply = ("1 1 1 1" if correct_answer != "1 1 1 1" else "2 2 2 2") if wrong else correct_answer
    await phone.send(marker("TXT:", reply))
    return idx + 4


async def answer_and_wait(phone) -> None:
    await phone.answer()
    await asyncio.sleep(5)


def make_inbound_record(store: CallStore, settings, *, now: float | None = None) -> object:
    fp = policy_fingerprint(settings, settings.eligible_rooms[0], settings.recipients["owner"])
    return store.create_inbound_call(
        ORIGIN,
        recipient="owner",
        target_room_id=ROOM,
        origin_room_id=ROOM,
        room_policy_fingerprint=fp,
        now=time.time() if now is None else now,
        ring_settings=settings.ring,
    )


def make_outbound_record(
    store: CallStore,
    settings,
    *,
    direction: str,
    now: float | None = None,
    reason: str | None = None,
) -> object:
    room_id, fp = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    return store.create_call(
        ORIGIN,
        recipient="owner",
        reason=reason or f"test-{direction}",
        now=time.time() if now is None else now,
        target_room_id=room_id,
        origin_room_id=room_id,
        room_policy_fingerprint=fp,
        direction=direction,
        ring_settings=settings.ring if direction == "ring" else None,
    )


def _settle(store: CallStore, call_id: str, final_status: str, *, now: float) -> None:
    path = {
        "missed": ("dialing", "missed"),
        "declined": ("dialing", "declined"),
        "auth_failed": ("dialing", "ringing", "authenticating", "auth_failed"),
        "completed": ("dialing", "ringing", "authenticating", "active", "completed"),
    }[final_status]
    rec = store.get(call_id)
    assert rec is not None
    steps = path[1:] if rec.status == "dialing" else path
    for step in steps:
        store.transition(call_id, step, now=now)


class ExplodingVerifier:
    name = "exploding"
    demo = False

    def __init__(self) -> None:
        self.calls = 0

    async def verify(self, ctx):
        self.calls += 1
        raise AssertionError("verifier must not be called when skipping owner call")


# ── 1. Config & validation ───────────────────────────────────────────────────────────────────────────


def test_skip_for_owner_calls_defaults_false_and_requires_configured_verifier(caplog):
    assert CORE_AUTH_KEYS == frozenset({"verifier", "skip_for_owner_calls"})

    default_settings = load_settings(raw_loopback_settings())
    assert default_settings.skip_for_owner_calls is False
    assert "skip_for_owner_calls" not in default_settings.auth_config

    # verifier: none (explicit or omitted) with skip_for_owner_calls: true is rejected at config load.
    for bad_auth in (
        {"skip_for_owner_calls": True},
        {"verifier": "none", "skip_for_owner_calls": True},
        {"mode": "env", "inputs": {"a": 4}, "skip_for_owner_calls": True},
    ):
        with pytest.raises(ConfigError, match="verifier"):
            load_settings(raw_loopback_settings(bad_auth, ring_enabled=False))

    with caplog.at_level(logging.WARNING, logger="matrix_caller.config"):
        for auth, expected in (
            ({"skip_for_owner_calls": False}, False),
            ({"verifier": "none", "skip_for_owner_calls": False}, False),
            ({**MENTAL_AUTH, "skip_for_owner_calls": False}, False),
            ({**MENTAL_AUTH, "skip_for_owner_calls": True}, True),
        ):
            settings = load_settings(raw_loopback_settings(auth))
            assert settings.skip_for_owner_calls is expected
            verifier = load_verifier(settings, RULE_LOOKUP)
            if auth.get("verifier") == "mental_math":
                assert verifier.name == "mental_math" and verifier.demo is False
            else:
                assert isinstance(verifier, DenyVerifier)
    assert not [r for r in caplog.records if r.name == "matrix_caller.config"]


@pytest.mark.parametrize("bad", ["yes", "true", "false", 1, 0, None, [], {}])
def test_skip_for_owner_calls_rejects_non_bools(bad):
    for base_auth in ({}, {"verifier": "none"}, dict(MENTAL_AUTH)):
        with pytest.raises(ConfigError, match="skip_for_owner_calls"):
            load_settings(raw_loopback_settings({**base_auth, "skip_for_owner_calls": bad}))
    with pytest.raises(ConfigError, match="skip_for_owner_calls"):
        parse_auth_settings({**MENTAL_AUTH, "skip_for_owner_calls": bad}, transport="loopback")
    # Direct Settings construction with a non-bool value still fails closed.
    bypassed = dataclasses.replace(load_settings(raw_loopback_settings()), auth_config={"skip_for_owner_calls": bad})
    assert bypassed.skip_for_owner_calls is False


@pytest.mark.parametrize(
    "bad_key",
    ["skip_cooldown_s", "skip_for_owner_call", "skip_owner_calls", "skip_for_owner_calls_extra",
     "verifer", "max_attempt"],
)
def test_unknown_auth_keys_still_rejected(bad_key):
    for base_auth in ({"verifier": "none"}, dict(MENTAL_AUTH)):
        with pytest.raises(ConfigError, match="unknown keys"):
            load_settings(raw_loopback_settings({**base_auth, bad_key: 300}))


def test_only_create_inbound_call_can_create_inbound_direction(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = make_settings()
    with pytest.raises(ValueError, match="direction"):
        store.create_call(ORIGIN, recipient="owner", reason="bad", now=1.0, direction="inbound")
    with pytest.raises(ValueError, match="direction"):
        store.create_scheduled_call(
            execution_id="exec-1",
            job_id="job-1",
            origin=Origin("sess", ROUTE, "cron-route"),
            recipient="owner",
            reason="bad",
            now=1.0,
            max_calls=1,
            window_s=3600.0,
            max_queue_depth=3,
            direction="inbound",
        )
    rec = make_inbound_record(store, settings)
    assert rec.direction == "inbound" and rec.status == "dialing"
    assert store.claim_next(now=time.time()) is None  # already claimed in dialing state


def test_plan_service_requires_real_verifier_even_with_skip_enabled(tmp_path):
    home = (tmp_path / "profile").resolve()
    (home / "rtc-native").mkdir(parents=True)
    room_path = home / "rtc-native" / "room.json"
    room_path.write_text(json.dumps({"version": 1, "room_id": ROOM, "devices": {OWNER: "PHONE", BOT: "BOTDEV"}}))
    room_path.chmod(0o600)
    bot_path = home / "rtc-native" / "bot.json"
    bot_path.write_text(json.dumps({"mxid": BOT, "device": "BOTDEV", "token": "synthetic-rtc-token"}))
    bot_path.chmod(0o600)
    for sub in ("prompts", "vosk", "espeak"):
        (home / "speech" / sub).mkdir(parents=True)

    binding = service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home / "plugin-data" / "matrix-caller")
    text_env = {
        "MATRIX_DEVICE_ID": "TEXTDEV",
        "MATRIX_ALLOWED_ROOMS": ROOM,
        "MATRIX_E2EE_MODE": "required",
        "MATRIX_ALLOWED_USERS": OWNER,
    }

    def raw_prod(auth) -> dict:
        return {
            "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM, "device_id": "PHONE", "rtc_mode": "native"}},
            "default_recipient": "owner",
            "rtc": dict(RTC_CFG),
            "eligible_rooms": [{"room_id": ROOM, "enabled": True}],
            "ring": {"enabled": True, "inbound": True},
            "speech": {"prompt_pack_dir": "speech/prompts", "vosk_model_dir": "speech/vosk", "espeak_root": "speech/espeak"},
            "auth": auth,
        }

    with pytest.raises(ConfigError, match="verifier"):
        load_settings(raw_prod({"verifier": "none", "skip_for_owner_calls": True}))
    with pytest.raises(ConfigError, match="verifier"):
        service.plan_service(binding, load_settings(raw_prod({"verifier": "none"})), {}, text_env, secret_getter=None)

    plan_mm = service.plan_service(
        binding,
        load_settings(raw_prod({**MENTAL_AUTH, "skip_for_owner_calls": True})),
        {RULE_ENV: SYNTHETIC_RULE},
        text_env,
        secret_getter=None,
    )
    assert plan_mm.verifier.name == "mental_math" and plan_mm.settings.skip_for_owner_calls is True


# ── 2. Never-rung fresh install: first owner call skips; ring/rendezvous still verify ────────────────


async def test_fresh_install_first_owner_call_skips_and_sets_truthful_opener_and_turn_note(tmp_path, caplog):
    store = CallStore(tmp_path / "calls.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    rec = make_inbound_record(store, settings)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    verifier = ExplodingVerifier()
    digits_called = 0
    stt_holder: list[LiveSTT] = []
    seen_grants: list[Grant | None] = []
    bridge = RecordingBridge(
        store,
        [rec.call_id],
        on_submit=lambda kw: plugin.pre_llm_call(session_id=ORIGIN.session_id),
    )
    synth = QuietSynth()

    def digits_factory():
        nonlocal digits_called
        digits_called += 1
        raise AssertionError("digit recognizer must not be created when skipping owner call")

    def stt_factory():
        stt = LiveSTT()
        stt_holder.append(stt)
        seen_grants.append(controller.active_grant)
        return stt

    async def phone_script(phone):
        await phone.answer()
        verified_idx = await wait_heard(phone, "CLIP:verified")
        opener_idx = await wait_heard(phone, "TTS:Hi, it's Hermes.", after=verified_idx + 1)
        assert verified_idx < opener_idx
        await phone.send(marker("TXT:", "hello there"))
        await wait_heard(phone, "TTS:Got it.", after=opener_idx + 1)
        await stt_holder[0].finals.put(None)
        await asyncio.sleep(5)

    controller = CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(phone_script),
        prompts=PACK,
        digit_recognizer_factory=digits_factory,
        stt_factory=stt_factory,
        synth=synth,
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await controller._run_call(rec)

    phone = controller.transport.phones[0]
    clips_and_tts = heard(phone)
    assert verifier.calls == 0
    assert digits_called == 0
    assert "CLIP:verified" in clips_and_tts
    assert not any(x.startswith(("CLIP:announce", "CLIP:digit_", "CLIP:retry", "CLIP:sorry", "CLIP:goodbye"))
                   for x in clips_and_tts)
    assert clips_and_tts.index("CLIP:verified") < clips_and_tts.index("TTS:Hi, it's Hermes.")
    assert len(seen_grants) == 1 and type(seen_grants[0]) is Grant
    assert seen_grants[0].revoked is True
    assert controller.active_grant is None
    assert store.get(rec.call_id).status == "completed"
    # Opener, user turn, and summary all ran on the active call with truthful wording.
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    assert bridge.submissions[0]["call_status_at_submit"] == "active"
    assert bridge.submissions[1]["call_status_at_submit"] == "active"
    opener_text = bridge.submissions[0]["text"]
    assert "passed the call check" not in opener_text
    assert "verified device" in opener_text and "skipped" in opener_text
    # Gateway pre_llm_call must not say "authenticated" on skipped calls (live_call and pending_admission).
    assert bridge.submissions[0]["hook_note"] == {"context": VOICE_TURN_NOTE_SKIPPED}
    assert bridge.submissions[1]["hook_note"] == {"context": VOICE_TURN_NOTE_SKIPPED}
    assert "authenticated" not in VOICE_TURN_NOTE_SKIPPED.lower()
    log_lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_auth stage=verify outcome=skipped reason=owner_call" in log_lines


async def test_setting_on_inbound_works_without_verified_clip_and_without_digit_factory(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    rec = make_inbound_record(store, settings)
    stt_holder: list[LiveSTT] = []
    bridge = RecordingBridge(store, [rec.call_id])

    def stt_factory():
        stt = LiveSTT()
        stt_holder.append(stt)
        return stt

    async def phone_script(phone):
        await phone.answer()
        await wait_heard(phone, "TTS:Hi, it's Hermes.")
        await stt_holder[0].finals.put(None)
        await asyncio.sleep(5)

    controller = CallController(
        store=store,
        settings=settings,
        verifier=ExplodingVerifier(),
        transport=LoopbackTransport(phone_script),
        prompts=PACK_NO_VERIFIED,
        digit_recognizer_factory=None,
        stt_factory=stt_factory,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await controller._run_call(rec)
    phone = controller.transport.phones[0]
    assert heard(phone) == ["TTS:Hi, it's Hermes."]
    assert store.get(rec.call_id).status == "completed"
    assert bridge.submissions[0]["call_status_at_submit"] == "active"


async def test_setting_on_inbound_grant_revokes_on_thread_revoke(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    rec = make_inbound_record(store, settings)
    seen_grants: list[Grant | None] = []

    def stt_factory():
        seen_grants.append(controller.active_grant)
        return LiveSTT()

    async def phone_script(phone):
        await phone.answer()
        await wait_heard(phone, "TTS:Hi, it's Hermes.")
        store.revoke_thread(session_ids=[ORIGIN.session_id], now=time.time())
        await asyncio.sleep(5)

    controller = CallController(
        store=store,
        settings=settings,
        verifier=ExplodingVerifier(),
        transport=LoopbackTransport(phone_script),
        prompts=PACK,
        digit_recognizer_factory=None,
        stt_factory=stt_factory,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=RecordingBridge(),
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await controller._run_call(rec)
    assert len(seen_grants) == 1 and seen_grants[0] is not None and seen_grants[0].revoked is True
    assert controller.active_grant is None
    assert store.get(rec.call_id).status == "thread_revoked"


@pytest.mark.parametrize("direction", ["ring", "rendezvous"])
async def test_setting_on_ring_and_rendezvous_still_run_verifier_and_keep_verified_wording(tmp_path, caplog, direction):
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    # Wrong answer -> fails closed, nothing private opened
    store_wrong = CallStore(tmp_path / f"{direction}_wrong.db")
    rec_wrong = make_outbound_record(store_wrong, settings, direction=direction)
    bridge_wrong = RecordingBridge()
    stt_created = 0

    def forbid_stt():
        nonlocal stt_created
        stt_created += 1
        raise AssertionError("post-auth STT must not open on wrong answer")

    async def wrong_phone(phone):
        await phone.answer()
        await answer_challenge(phone, wrong=True)
        await asyncio.sleep(5)

    controller_wrong = CallController(
        store=store_wrong,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(wrong_phone),
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=forbid_stt,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge_wrong,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await controller_wrong.start()
        assert await asyncio.wait_for(controller_wrong.run_once(), 10) == rec_wrong.call_id

    heard_wrong = heard(controller_wrong.transport.phones[0])
    assert store_wrong.get(rec_wrong.call_id).status == "auth_failed"
    assert heard_wrong[0] == "CLIP:announce" and heard_wrong[-1] == "CLIP:goodbye"
    assert any(x.startswith("CLIP:digit_") for x in heard_wrong)
    assert "CLIP:verified" not in heard_wrong
    assert stt_created == 0 and bridge_wrong.submissions == []
    assert not any("outcome=skipped" in r.getMessage() for r in caplog.records)

    # Correct answer -> passes verifier, reaches active, keeps verified opener & VOICE_TURN_NOTE byte-identical.
    store_ok = CallStore(tmp_path / f"{direction}_ok.db")
    rec_ok = make_outbound_record(store_ok, settings, direction=direction)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store_ok)
    stt_holder: list[LiveSTT] = []
    bridge_ok = RecordingBridge(on_submit=lambda kw: plugin.pre_llm_call(session_id=ORIGIN.session_id))

    def ok_stt():
        stt = LiveSTT()
        stt_holder.append(stt)
        return stt

    async def ok_phone(phone):
        await phone.answer()
        await answer_challenge(phone, wrong=False)
        await wait_heard(phone, "CLIP:verified")
        await wait_heard(phone, "TTS:Hi, it's Hermes.")
        await stt_holder[0].finals.put(None)
        await asyncio.sleep(5)

    controller_ok = CallController(
        store=store_ok,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(ok_phone),
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=ok_stt,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge_ok,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await controller_ok.start()
    assert await asyncio.wait_for(controller_ok.run_once(), 10) == rec_ok.call_id
    heard_ok = heard(controller_ok.transport.phones[0])
    assert store_ok.get(rec_ok.call_id).status == "completed"
    assert heard_ok[0] == "CLIP:announce" and any(x.startswith("CLIP:digit_") for x in heard_ok)
    assert "CLIP:verified" in heard_ok
    assert VERIFIED_OPENER in bridge_ok.submissions[0]["text"]
    assert bridge_ok.submissions[0]["hook_note"] == {"context": VOICE_TURN_NOTE}
    # A ring or rendezvous call passing its own check must NOT clear the durable flag.
    assert store_ok.owner_skip_block_reason() == "recent_ring"


def test_voice_turn_note_pending_admission_reflects_skipped_and_verified(tmp_path):
    store = CallStore(tmp_path / "notes.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)

    # Skipped call with a pending admission after hangup still gets VOICE_TURN_NOTE_SKIPPED.
    rec_skip = make_inbound_record(store, settings, now=100.0)
    store.mark_auth_skipped(rec_skip.call_id)
    store.open_admission(rec_skip.call_id, "sub_skip", session_id=ORIGIN.session_id, route_key=ROUTE, now=101.0)
    _settle(store, rec_skip.call_id, "completed", now=102.0)
    assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ROUTE, now=103.0) == "pending_admission:sub_skip"
    assert plugin.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_SKIPPED}
    store.close_admission("sub_skip")

    # Verified call with a pending admission gets byte-identical VOICE_TURN_NOTE.
    rec_ver = make_inbound_record(store, settings, now=200.0)
    store.open_admission(rec_ver.call_id, "sub_ver", session_id=ORIGIN.session_id, route_key=ROUTE, now=201.0)
    _settle(store, rec_ver.call_id, "completed", now=202.0)
    assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ROUTE, now=203.0) == "pending_admission:sub_ver"
    assert plugin.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE}


# ── 3. Durable verify-until-passed rule (Findings 5 & 6) ─────────────────────────────────────────────


async def _run_inbound(
    store: CallStore,
    settings,
    verifier,
    *,
    mode: str,
    prompts=PACK,
    frame_pacing_s: float = 0.0,
    now: float | None = None,
):
    rec = make_inbound_record(store, settings, now=now)
    stt_holder: list[LiveSTT] = []
    bridge = RecordingBridge(store, [rec.call_id])

    def stt_factory():
        if mode == "wrong":
            raise AssertionError("STT must not open on wrong answer")
        stt = LiveSTT()
        stt_holder.append(stt)
        return stt

    async def phone_script(phone):
        await phone.answer()
        if mode == "skip":
            await wait_heard(phone, "CLIP:verified")
            await wait_heard(phone, "TTS:Hi, it's Hermes.")
            await stt_holder[0].finals.put(None)
        elif mode == "correct":
            await answer_challenge(phone, wrong=False)
            await wait_heard(phone, "CLIP:verified")
            await wait_heard(phone, "TTS:Hi, it's Hermes.")
            await stt_holder[0].finals.put(None)
        elif mode == "wrong":
            await answer_challenge(phone, wrong=True)
        elif mode == "hangup_during_verified":
            await wait_heard(phone, "CLIP:verified")
            await phone.hang_up()
            return
        await asyncio.sleep(5)

    controller = CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(phone_script),
        prompts=prompts,
        digit_recognizer_factory=TextDigits,
        stt_factory=stt_factory,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        clock=(lambda: now) if now is not None else time.time,
        frame_pacing_s=frame_pacing_s,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await controller._run_call(rec)
    return rec, controller, bridge


async def test_ring_requires_verify_until_pass_then_next_owner_call_skips(tmp_path, caplog):
    store = CallStore(tmp_path / "ring_pass_skip.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    # 1. Bot ring claimed and missed.
    ring_rec = make_outbound_record(store, settings, direction="ring", now=1000.0)
    store.claim_call_ring(ring_rec.call_id, now=1001.0)
    store.finish_call_ring(ring_rec.call_id, "missed", now=1034.0)
    _settle(store, ring_rec.call_id, "missed", now=1034.0)
    assert store.owner_skip_block_reason() == "recent_ring"

    # 2. Next owner-started inbound call (even hours later) MUST run verifier; passing clears state.
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec_ver, ctrl_ver, bridge_ver = await _run_inbound(store, settings, verifier, mode="correct", now=90_000.0)
    assert store.get(rec_ver.call_id).status == "completed"
    assert VERIFIED_OPENER in bridge_ver.submissions[0]["text"]
    assert heard(ctrl_ver.transport.phones[0])[0] == "CLIP:announce"
    assert "rtc_auth stage=verify outcome=not_skipped reason=recent_ring" in [r.getMessage() for r in caplog.records]
    assert store.owner_skip_block_reason() is None

    # 3. Following owner-started inbound call skips cleanly.
    caplog.clear()
    spy = ExplodingVerifier()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec_skip, ctrl_skip, bridge_skip = await _run_inbound(store, settings, spy, mode="skip", now=90_100.0)
    assert spy.calls == 0
    assert store.get(rec_skip.call_id).status == "completed"
    assert "passed the call check" not in bridge_skip.submissions[0]["text"]
    assert "rtc_auth stage=verify outcome=skipped reason=owner_call" in [r.getMessage() for r in caplog.records]


async def test_ring_then_failed_owner_call_keeps_verifier_on_for_next_call(tmp_path, caplog):
    store = CallStore(tmp_path / "ring_fail_still_verifies.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    # 1. Bot ring claimed and missed.
    ring_rec = make_outbound_record(store, settings, direction="ring", now=1000.0)
    store.claim_call_ring(ring_rec.call_id, now=1001.0)
    store.finish_call_ring(ring_rec.call_id, "missed", now=1034.0)
    _settle(store, ring_rec.call_id, "missed", now=1034.0)

    # 2. First inbound call fails the verifier.
    rec1, _, bridge1 = await _run_inbound(store, settings, verifier, mode="wrong", now=2000.0)
    assert store.get(rec1.call_id).status == "auth_failed"
    assert bridge1.submissions == []
    assert store.owner_skip_block_reason() == "recent_auth_failure"

    # 3. Second inbound call STILL runs the verifier (logs recent_auth_failure) and fails closed on wrong answer.
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec2, _, bridge2 = await _run_inbound(store, settings, verifier, mode="wrong", now=50_000.0)
    assert store.get(rec2.call_id).status == "auth_failed"
    assert bridge2.submissions == []
    assert "rtc_auth stage=verify outcome=not_skipped reason=recent_auth_failure" in [r.getMessage() for r in caplog.records]
    assert store.owner_skip_block_reason() == "recent_auth_failure"


async def test_rendezvous_requires_verifier_on_subsequent_owner_call(tmp_path, caplog):
    store = CallStore(tmp_path / "rendezvous_verifies.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    rdv = make_outbound_record(store, settings, direction="rendezvous", now=1000.0)
    _settle(store, rdv.call_id, "missed", now=1045.0)
    assert store.owner_skip_block_reason() == "recent_ring"

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec, _, bridge = await _run_inbound(store, settings, verifier, mode="wrong", now=80_000.0)
    assert store.get(rec.call_id).status == "auth_failed"
    assert bridge.submissions == []
    assert "rtc_auth stage=verify outcome=not_skipped reason=recent_ring" in [r.getMessage() for r in caplog.records]


async def test_restart_keeps_verify_required_state_across_store_reopen_and_recovery(tmp_path):
    db_path = tmp_path / "restart.db"
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    # Simulate a bot ring claimed right before a crash.
    store1 = CallStore(db_path)
    ring_rec = make_outbound_record(store1, settings, direction="ring", now=1000.0)
    store1.claim_call_ring(ring_rec.call_id, now=1001.0)
    assert store1.owner_skip_block_reason() == "recent_ring"

    # Reopen store as a brand-new controller process and run restart recovery.
    store2 = CallStore(db_path)
    store2.recover_after_restart(now=2000.0)
    assert store2.owner_skip_block_reason() == "recent_ring"

    # Owner call after restart MUST still run the verifier.
    rec, _, bridge = await _run_inbound(store2, settings, verifier, mode="wrong", now=3000.0)
    assert store2.get(rec.call_id).status == "auth_failed"
    assert bridge.submissions == []
    assert store2.owner_skip_block_reason() == "recent_auth_failure"


async def test_state_read_error_fails_closed_to_verifier(tmp_path, monkeypatch, caplog):
    store = CallStore(tmp_path / "store_err.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    def broken_read():
        raise sqlite3.OperationalError("synthetic disk I/O error")

    monkeypatch.setattr(store, "owner_skip_block_reason", broken_read)
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec, _, bridge = await _run_inbound(store, settings, verifier, mode="wrong")
    assert store.get(rec.call_id).status == "auth_failed"
    assert bridge.submissions == []
    log_lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_auth stage=verify outcome=not_skipped reason=store_error" in log_lines
    assert not any("disk I/O" in line for line in log_lines)


async def test_skipped_grant_never_clears_verify_required_state(tmp_path, monkeypatch):
    store = CallStore(tmp_path / "skip_never_clears.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    clear_calls = 0

    def forbid_clear(*, now: float):
        nonlocal clear_calls
        clear_calls += 1
        raise AssertionError("a skipped grant must never clear verify-required state")

    monkeypatch.setattr(store, "clear_owner_verify_requirement", forbid_clear)
    rec, _, _ = await _run_inbound(store, settings, ExplodingVerifier(), mode="skip")
    assert store.get(rec.call_id).status == "completed"
    assert clear_calls == 0


async def test_setting_off_never_consults_owner_skip_state(tmp_path, monkeypatch):
    store = CallStore(tmp_path / "setting_off.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": False})
    verifier = load_verifier(settings, RULE_LOOKUP)

    def forbid_read():
        raise AssertionError("owner_skip_block_reason must not be called when skip_for_owner_calls is off")

    monkeypatch.setattr(store, "owner_skip_block_reason", forbid_read)
    rec, _, _ = await _run_inbound(store, settings, verifier, mode="wrong")
    assert store.get(rec.call_id).status == "auth_failed"


# ── 4. Finding 7: hangup during verified clip ends cancelled, not auth_failed ────────────────────────


async def test_hangup_during_verified_clip_on_skip_path_ends_cancelled_not_auth_failed(tmp_path):
    store = CallStore(tmp_path / "hangup_verified.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})

    rec1, _, bridge1 = await _run_inbound(
        store,
        settings,
        ExplodingVerifier(),
        mode="hangup_during_verified",
        prompts=PACK_LONG_VERIFIED,
        frame_pacing_s=0.01,
    )
    assert store.get(rec1.call_id).status == "cancelled"
    assert bridge1.submissions == []
    # Must NOT have triggered verify-required state.
    assert store.owner_skip_block_reason() is None

    # Owner's next call still skips cleanly.
    spy = ExplodingVerifier()
    rec2, _, _ = await _run_inbound(store, settings, spy, mode="skip")
    assert spy.calls == 0 and store.get(rec2.call_id).status == "completed"


# ── 5. Non-exact direction never skips ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_direction",
    ["ring", "rendezvous", "", "INBOUND", "Inbound", "inbound ", " inbound", "owner", None],
)
async def test_non_exact_inbound_direction_never_skips(tmp_path, caplog, bad_direction):
    class CountingDeny:
        name = "counting_deny"
        demo = False

        def __init__(self) -> None:
            self.calls = 0

        async def verify(self, ctx):
            self.calls += 1
            return None

    store = CallStore(tmp_path / "calls.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    rec = make_inbound_record(store, settings)
    tampered = dataclasses.replace(rec, direction=bad_direction)
    verifier = CountingDeny()
    bridge = RecordingBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(answer_and_wait),
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=lambda: (_ for _ in ()).throw(AssertionError("STT must not open")),
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await controller._run_call(tampered)
    assert verifier.calls == 1
    assert store.get(rec.call_id).status == "auth_failed"
    assert heard(controller.transport.phones[0]) == ["CLIP:announce", "CLIP:goodbye"]
    assert bridge.submissions == []
    assert not any("outcome=skipped" in r.getMessage() for r in caplog.records)


# ── 6. ProfileCallController + InboundWatcher end-to-end ─────────────────────────────────────────────


class _StubSignaling:
    bot_id = BOT
    sfu = RTC_CFG["origin"]

    def __init__(self, batches: list[list[dict]]) -> None:
        self.batches = list(batches)

    async def verify_room(self, peer) -> None:
        return None

    async def sync(self, room_id: str, since: str | None = None) -> tuple[str, list[dict]]:
        if since is None:
            return "s0", []
        return "s1", (self.batches.pop(0) if self.batches else [])

    def parse_join(self, event: dict, peer, sfu: str, *, armed_ms: int, now_ms: int):
        if event.get("type") == "org.matrix.msc3401.call.member" and event.get("sender") == OWNER:
            return SimpleNamespace(event_id=event["event_id"], identity=f"{OWNER}:PHONE")
        return None

    async def verify_membership(self, room_id: str, member) -> None:
        return None


class _ContextLoopback(LoopbackTransport):
    def __init__(self, script) -> None:
        super().__init__(script)
        self.contexts: list[object] = []

    def expect_call(self, context) -> None:
        self.contexts.append(context)


@pytest.mark.parametrize("skip_enabled", [False, True], ids=["skip-off", "skip-on"])
async def test_profile_controller_inbound_watcher_honors_setting(tmp_path, skip_enabled):
    home = tmp_path / "home"
    sessions_path = home / "sessions" / "sessions.json"
    sessions_path.parent.mkdir(parents=True)
    sessions_path.write_text(json.dumps({ROUTE: {"session_key": ROUTE, "session_id": "sess-dm-live"}}))
    sessions_path.chmod(0o600)

    store = CallStore(tmp_path / "calls.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": skip_enabled})
    join_ev = {"event_id": "$owner_join", "type": "org.matrix.msc3401.call.member", "sender": OWNER, "content": {"a": 1}}
    sig = _StubSignaling([[join_ev]])
    watcher = service.InboundWatcher(
        signaling=sig,
        store=store,
        settings=settings,
        peer=settings.recipients["owner"],
        room=settings.eligible_rooms[0],
        home=home,
    )
    stt_holder: list[LiveSTT] = []
    bridge = RecordingBridge()

    def stt_factory():
        stt = LiveSTT()
        stt_holder.append(stt)
        return stt

    async def phone_script(phone):
        await phone.answer()
        if skip_enabled:
            await wait_heard(phone, "CLIP:verified")
            await wait_heard(phone, "TTS:Hi, it's Hermes.")
            await stt_holder[0].finals.put(None)
        await asyncio.sleep(5)

    transport = _ContextLoopback(phone_script)
    controller = service.ProfileCallController(
        assignment_room=ROOM,
        inbound=watcher,
        store=store,
        settings=settings,
        verifier=ExplodingVerifier() if skip_enabled else DenyVerifier(),
        transport=transport,
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=stt_factory,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await controller.start()
    assert await controller.run_once() is None  # arms watcher
    call_id = await asyncio.wait_for(controller.run_once(), 10)
    assert call_id is not None
    rec = store.get(call_id)
    assert rec.direction == "inbound" and rec.origin.session_id == "sess-dm-live"
    assert transport.contexts[0].direction == "inbound"
    if skip_enabled:
        assert rec.status == "completed"
        assert heard(transport.phones[0]) == ["CLIP:verified", "TTS:Hi, it's Hermes."]
        assert len(bridge.submissions) == 2  # opener + summary
    else:
        assert rec.status == "auth_failed"
        assert heard(transport.phones[0]) == ["CLIP:announce", "CLIP:goodbye"]
        assert bridge.submissions == []


# ── 7. Setting OFF: differential parity vs base/ ─────────────────────────────────────────────────────


def _require_base() -> Path:
    if not BASE_ROOT.is_dir():
        if os.environ.get("MATRIX_CALLER_REQUIRE_BASE") == "1":
            pytest.fail(f"sibling base/ read-only snapshot is missing at {BASE_ROOT} (MATRIX_CALLER_REQUIRE_BASE=1)")
        pytest.skip("sibling base/ read-only snapshot is not present")
    return BASE_ROOT


def _is_caller_module(name: str) -> bool:
    return (
        name == "matrix_caller"
        or name.startswith("matrix_caller.")
        or name == "matrix_caller_verifier"
        or name.startswith("matrix_caller_verifier.")
    )


async def _run_async_against_tree(root: Path, callback):
    saved_modules = {k: v for k, v in sys.modules.items() if _is_caller_module(k)}
    saved_path = list(sys.path)
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(root))
    try:
        return await callback()
    finally:
        for k in list(sys.modules):
            if _is_caller_module(k):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


async def _run_setting_off_matrix(db_dir: Path, *, explicit_false: bool = False) -> dict[str, tuple]:
    import matrix_caller_verifier.auth as verifier_auth
    from matrix_caller.bridge import BridgeReply as _BridgeReply
    from matrix_caller.config import Limits as _Limits
    from matrix_caller.config import load_settings as _load_settings
    from matrix_caller.controller import CallController as _CallController
    from matrix_caller.eligible import bound_origin as _bound_origin
    from matrix_caller.eligible import policy_fingerprint as _policy_fingerprint
    from matrix_caller.policy import InfoPolicy as _InfoPolicy
    from matrix_caller.speech.base import PromptPack as _PromptPack
    from matrix_caller.store import CallStore as _CallStore
    from matrix_caller.store import Origin as _Origin
    from matrix_caller.transport.loopback import LoopbackTransport as _LoopbackTransport
    from matrix_caller.verifier import load_verifier as _load_verifier

    pack = _PromptPack({name: marker("CLIP:", name) for name in _PromptPack.REQUIRED}, rate=48000)
    origin = _Origin("sess_diff", ROUTE, "matrix")
    real_secrets = verifier_auth.secrets
    verifier_auth.secrets = SimpleNamespace(randbelow=lambda bound: 7395, token_hex=real_secrets.token_hex)

    class _Bridge:
        def __init__(self) -> None:
            self.submissions: list[str] = []

        async def submit(self, **kw):
            self.submissions.append(kw["submission_id"].split("_")[0])
            return _BridgeReply(text="Hi, it's Hermes.", admission_id="adm_" + kw["submission_id"])

    results: dict[str, tuple] = {}
    try:
        for direction in ("inbound", "ring"):
            for verifier_kind, outcome_mode in (("mental_math", "correct"), ("mental_math", "wrong"), ("none", "wait")):
                auth_cfg: dict = dict(MENTAL_AUTH) if verifier_kind == "mental_math" else {"verifier": "none"}
                if explicit_false:
                    auth_cfg["skip_for_owner_calls"] = False
                raw = raw_loopback_settings(auth_cfg, eligible=True)
                settings = dataclasses.replace(
                    _load_settings(raw),
                    limits=_Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2),
                )
                verifier = _load_verifier(settings, RULE_LOOKUP)
                store = _CallStore(db_dir / f"{direction}_{verifier_kind}_{outcome_mode}.db")
                if direction == "inbound":
                    fp = _policy_fingerprint(settings, settings.eligible_rooms[0], settings.recipients["owner"])
                    rec = store.create_inbound_call(
                        origin,
                        recipient="owner",
                        target_room_id=ROOM,
                        origin_room_id=ROOM,
                        room_policy_fingerprint=fp,
                        now=time.time(),
                        ring_settings=settings.ring,
                    )
                else:
                    room_id, fp = _bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
                    rec = store.create_call(
                        origin,
                        recipient="owner",
                        reason=f"diff-{verifier_kind}-{outcome_mode}",
                        now=time.time(),
                        target_room_id=room_id,
                        origin_room_id=room_id,
                        room_policy_fingerprint=fp,
                        direction="ring",
                        ring_settings=settings.ring,
                    )

                stt_holder: list[LiveSTT] = []
                counts = {"digits": 0, "stt": 0}
                bridge = _Bridge()

                def make_digits(_counts=counts):
                    _counts["digits"] += 1
                    return TextDigits()

                def make_stt(_counts=counts, _holder=stt_holder):
                    _counts["stt"] += 1
                    stt = LiveSTT()
                    _holder.append(stt)
                    return stt

                async def phone_script(phone, _mode=outcome_mode, _holder=stt_holder):
                    await phone.answer()
                    if _mode == "correct":
                        await answer_challenge(phone, wrong=False)
                        await wait_heard(phone, "CLIP:verified")
                        await wait_heard(phone, "TTS:Hi, it's Hermes.")
                        await _holder[0].finals.put(None)
                    elif _mode == "wrong":
                        await answer_challenge(phone, wrong=True)
                    await asyncio.sleep(5)

                controller = _CallController(
                    store=store,
                    settings=settings,
                    verifier=verifier,
                    transport=_LoopbackTransport(phone_script),
                    prompts=pack,
                    digit_recognizer_factory=make_digits,
                    stt_factory=make_stt,
                    synth=QuietSynth(),
                    info=_InfoPolicy(redactor=lambda t: t),
                    bridge=bridge,
                    frame_pacing_s=0.0,
                    post_auth_guard_s=0.0,
                    poll_s=0.01,
                )
                if direction == "inbound":
                    await controller._run_call(rec)
                else:
                    await controller.start()
                    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

                key = f"{direction}:{verifier_kind}:{outcome_mode}"
                results[key] = (
                    store.get(rec.call_id).status,
                    tuple(heard(controller.transport.phones[0])),
                    tuple(bridge.submissions),
                    counts["digits"],
                    counts["stt"],
                )
    finally:
        verifier_auth.secrets = real_secrets
    return results


async def test_setting_off_differential_inbound_and_ring_match_base(tmp_path):
    base = _require_base()
    repo_default = await _run_async_against_tree(REPO_ROOT, lambda: _run_setting_off_matrix(tmp_path / "repo_default"))
    repo_explicit = await _run_async_against_tree(
        REPO_ROOT,
        lambda: _run_setting_off_matrix(tmp_path / "repo_explicit", explicit_false=True),
    )
    base_default = await _run_async_against_tree(base, lambda: _run_setting_off_matrix(tmp_path / "base_default"))
    assert repo_default == base_default
    assert repo_explicit == base_default
    assert repo_default["inbound:mental_math:correct"][0] == "completed"
    assert repo_default["inbound:mental_math:wrong"][0] == "auth_failed"
    assert repo_default["inbound:none:wait"][0] == "auth_failed"
    assert repo_default["ring:mental_math:correct"][0] == "completed"
    assert repo_default["ring:mental_math:wrong"][0] == "auth_failed"
    assert repo_default["ring:none:wait"][0] == "auth_failed"


# ── 8. Findings 12, 13 & 14 ──────────────────────────────────────────────────────────────────────────


async def test_ring_pass_does_not_clear_flag_until_owner_call_passes(tmp_path, caplog):
    store = CallStore(tmp_path / "ring_pass_stays_set.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)

    # 1. A ring call runs the verifier and PASSES.
    ring_rec = make_outbound_record(store, settings, direction="ring", now=1000.0)
    stt_holder: list[LiveSTT] = []

    def ok_stt():
        stt = LiveSTT()
        stt_holder.append(stt)
        return stt

    async def ok_ring_phone(phone):
        await phone.answer()
        await answer_challenge(phone, wrong=False)
        await wait_heard(phone, "CLIP:verified")
        await wait_heard(phone, "TTS:Hi, it's Hermes.")
        await stt_holder[0].finals.put(None)
        await asyncio.sleep(5)

    ring_ctrl = CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(ok_ring_phone),
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=ok_stt,
        synth=QuietSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=RecordingBridge(),
        clock=lambda: 1000.0,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
    )
    await ring_ctrl.start()
    assert await asyncio.wait_for(ring_ctrl.run_once(), 10) == ring_rec.call_id
    assert store.get(ring_rec.call_id).status == "completed"
    assert store.owner_skip_block_reason() == "recent_ring"

    # 2. Next owner-started inbound call MUST still run the verifier; passing clears the flag.
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec_in1, ctrl_in1, _ = await _run_inbound(store, settings, verifier, mode="correct", now=2000.0)
    assert store.get(rec_in1.call_id).status == "completed"
    assert heard(ctrl_in1.transport.phones[0])[0] == "CLIP:announce"
    assert "rtc_auth stage=verify outcome=not_skipped reason=recent_ring" in [r.getMessage() for r in caplog.records]
    assert store.owner_skip_block_reason() is None

    # 3. The owner-started call after that skips cleanly.
    caplog.clear()
    spy = ExplodingVerifier()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec_in2, _, _ = await _run_inbound(store, settings, spy, mode="skip", now=3000.0)
    assert spy.calls == 0 and store.get(rec_in2.call_id).status == "completed"
    assert "rtc_auth stage=verify outcome=skipped reason=owner_call" in [r.getMessage() for r in caplog.records]


def _make_old_db_with_past_ring(path: Path) -> None:
    """Build a pre-owner_skip_state calls.db (same pattern as test_b1_config_store.make_v2_db) with a past ring."""
    CallStore(path)
    db = sqlite3.connect(path)
    db.executescript("""
        DROP TABLE owner_skip_state;
        ALTER TABLE calls DROP COLUMN auth_skipped;
        INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,
                           origin_route_key, origin_platform, created_at, updated_at, ended_at,
                           target_room_id, origin_room_id, room_policy_fingerprint, direction)
        VALUES ('old_ring', 'missed', 'owner', 'r', 'h', 'sess', 'agent:main:matrix:dm:!dm:example.org',
                'matrix', 100.0, 133.0, 133.0, '!dm:example.org', '!dm:example.org', 'fp', 'ring');
        INSERT INTO call_rings (call_id, approved_at, expires_at, claimed_at, outcome, finished_at)
        VALUES ('old_ring', 100.0, 190.0, 101.0, 'missed', 133.0);
    """)
    db.commit()
    db.close()


async def test_upgrade_old_schema_db_with_past_ring_verifies_first_owner_call(tmp_path, caplog):
    db_path = tmp_path / "old_calls.db"
    _make_old_db_with_past_ring(db_path)

    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    verifier = load_verifier(settings, RULE_LOOKUP)
    store = CallStore(db_path)

    # Controller start runs recover_after_restart, which reconciles owner_skip_state from past rings.
    startup_ctrl = CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(answer_and_wait),
        prompts=PACK,
        digit_recognizer_factory=TextDigits,
        stt_factory=None,
        synth=None,
        info=None,
        bridge=None,
        clock=lambda: 500.0,
    )
    await startup_ctrl.start()
    assert store.owner_skip_block_reason() == "recent_ring"

    # First owner-started call after upgrade MUST verify (wrong answer fails closed).
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        rec1, _, bridge1 = await _run_inbound(store, settings, verifier, mode="wrong", now=600.0)
    assert store.get(rec1.call_id).status == "auth_failed"
    assert bridge1.submissions == []
    assert "rtc_auth stage=verify outcome=not_skipped reason=recent_ring" in [r.getMessage() for r in caplog.records]

    # Once an owner-started call passes, restarting with no newer rings/failures keeps the flag clear.
    rec2, _, _ = await _run_inbound(store, settings, verifier, mode="correct", now=700.0)
    assert store.get(rec2.call_id).status == "completed"
    assert store.owner_skip_block_reason() is None
    store.recover_after_restart(now=800.0)
    assert store.owner_skip_block_reason() is None

    # Rollback + re-upgrade: a ring recorded after updated_at without updating owner_skip_state trips on restart.
    db = sqlite3.connect(db_path)
    db.execute(
        "INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
        " origin_route_key, origin_platform, created_at, updated_at, ended_at, direction)"
        " VALUES ('rollback_ring', 'missed', 'owner', 'r', 'h', 'sess', 'k', 'matrix', 900.0, 930.0, 930.0, 'ring')"
    )
    db.commit()
    db.close()
    store.recover_after_restart(now=1000.0)
    assert store.owner_skip_block_reason() == "recent_ring"


async def test_fresh_empty_db_after_recover_still_skips(tmp_path):
    store = CallStore(tmp_path / "fresh.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    store.recover_after_restart(now=100.0)
    assert store.owner_skip_block_reason() is None
    spy = ExplodingVerifier()
    rec, _, _ = await _run_inbound(store, settings, spy, mode="skip", now=200.0)
    assert spy.calls == 0 and store.get(rec.call_id).status == "completed"


async def test_auth_skipped_write_failure_logged_and_read_failure_uses_neutral_turn_note(tmp_path, monkeypatch, caplog):
    store = CallStore(tmp_path / "note_errors.db")
    settings = make_settings({**MENTAL_AUTH, "skip_for_owner_calls": True})
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)

    # 1. Failed mark_auth_skipped write is logged (metadata only, no exception message) and call still completes.
    def broken_mark(call_id: str):
        raise sqlite3.OperationalError("synthetic secret-path write failure")

    monkeypatch.setattr(store, "mark_auth_skipped", broken_mark)
    with caplog.at_level(logging.WARNING, logger="matrix_caller.controller"):
        rec, _, _ = await _run_inbound(store, settings, ExplodingVerifier(), mode="skip")
    assert store.get(rec.call_id).status == "completed"
    warnings = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert any("could not record auth_skipped marker (OperationalError)" in w for w in warnings)
    assert not any("secret-path" in w for w in warnings)

    # 2. Failed is_fence_auth_skipped read returns neutral wording (neither "authenticated" nor "skipped").
    rec2 = make_inbound_record(store, settings, now=500.0)
    store.transition(rec2.call_id, "ringing", now=501.0)
    store.transition(rec2.call_id, "authenticating", now=502.0)
    store.transition(rec2.call_id, "active", now=503.0)

    def broken_read(fence: str):
        raise sqlite3.OperationalError("synthetic read failure")

    monkeypatch.setattr(store, "is_fence_auth_skipped", broken_read)
    note = plugin.pre_llm_call(session_id=ORIGIN.session_id)
    assert note == {"context": VOICE_TURN_NOTE_NEUTRAL}
    assert "authenticated" not in VOICE_TURN_NOTE_NEUTRAL.lower()
    assert "skipped" not in VOICE_TURN_NOTE_NEUTRAL.lower()
