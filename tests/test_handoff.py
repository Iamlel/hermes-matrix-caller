"""Tests for briefing calls and post-hangup unfenced handoff (``handoff.enabled``).

Covers:
  - Config validation (default false, strict bool, unknown keys, plugin.yaml & SETTINGS_KEYS parity)
  - In-call briefing turn notes across all three variants (authenticated, auth-skipped, neutral) and unchanged tool gating
  - Bridge ``submit_thread_message`` (no voice-live/finite/voice_turn/unattended, on_target fence check, receipt-only)
  - Handoff ON happy path: terminal call + closed admissions -> unfenced handoff (``voice_fence()`` is None,
    non-voice tool like ``terminal`` allowed by ``pre_tool_call``), fixed text instructions, metadata-only log
  - Pending admission closing within bound via receipt reconciliation -> handoff sent unfenced
  - Pending admission staying pending past bound (or on redirected target session) -> counts-only fenced fallback,
    logged, fence intact
  - Zero owner turns, redirected-only turns, failed, missed, declined, auth_failed, thread_revoked -> no handoff
  - Differential parity vs ``base/`` when ``handoff.enabled`` is omitted or ``false``
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from matrix_caller.bridge import BridgeRefused, BridgeReply, BridgeUnconfirmed, HermesGatewayBridge
from matrix_caller.config import ConfigError, HandoffSettings, Limits, load_settings
from matrix_caller.controller import CallController
from matrix_caller.plugin import (
    SETTINGS_KEYS,
    VOICE_TURN_NOTE,
    VOICE_TURN_NOTE_BRIEFING,
    VOICE_TURN_NOTE_NEUTRAL,
    VOICE_TURN_NOTE_NEUTRAL_BRIEFING,
    VOICE_TURN_NOTE_SKIPPED,
    VOICE_TURN_NOTE_SKIPPED_BRIEFING,
    CallerPlugin,
)
from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.loopback import LoopbackTransport
from matrix_caller.verifier import load_verifier

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_ROOT = REPO_ROOT.parent / "base"

FRAME = 1920
ORIGIN = Origin("sess_handoff", "agent:main:matrix:dm:!dm-handoff:example.org", "matrix")
RULE_ENV = "MATRIX_CALLER_AUTH_RULE"
SYNTHETIC_RULE = "(a * 7 + 3) % 10000"
RULE_LOOKUP = {RULE_ENV: SYNTHETIC_RULE}.get


def marker(prefix: str, text: str) -> bytes:
    raw = (prefix + text).encode()[:FRAME]
    return raw + b"\x00" * (FRAME - len(raw))


def decode(frame: bytes) -> str:
    return frame.rstrip(b"\x00").decode(errors="replace")


PACK = PromptPack({name: marker("CLIP:", name) for name in PromptPack.REQUIRED}, rate=48000)


def answer_for(a: int) -> str:
    return " ".join(f"{(a * 7 + 3) % 10000:04d}")


def raw_settings(*, handoff=None, auth=None) -> dict:
    raw: dict = {
        "recipients": {"primary": {"matrix_user_id": "@qa:matrix.test"}},
        "default_recipient": "primary",
        "auth": auth
        or {
            "verifier": "mental_math",
            "mode": "env",
            "inputs": {"a": 4},
            "answer_digits": [4, 4],
            "max_attempts": 1,
        },
        "transport": "loopback",
    }
    if handoff is not None:
        raw["handoff"] = handoff
    return raw


def make_settings(*, handoff_enabled: bool = True, explicit_handoff: bool = True):
    handoff = {"enabled": handoff_enabled} if explicit_handoff else None
    loaded = load_settings(raw_settings(handoff=handoff))
    return dataclasses.replace(loaded, limits=Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2))


class FakeDigits:
    sample_rate = 48000

    def accept(self, frame: bytes) -> str | None:
        text = decode(frame)
        return text[4:] if text.startswith("TXT:") else None

    def reset(self) -> None:
        pass


class FakeSTT:
    sample_rate = 48000

    def __init__(self, *, fail_after_finals: int | None = None) -> None:
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._fail_after = fail_after_finals
        self._emitted = 0

    async def start(self) -> None:
        pass

    async def feed(self, frame: bytes) -> None:
        text = decode(frame)
        if text.startswith("TXT:"):
            await self.queue.put(text[4:])

    async def next_final(self) -> str | None:
        if self._fail_after is not None and self._emitted >= self._fail_after:
            raise RuntimeError("synthetic stt failure")
        item = await self.queue.get()
        self._emitted += 1
        return item

    async def close(self) -> None:
        pass


class FakeSynth:
    sample_rate = 48000

    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize(self, text: str):
        self.texts.append(text)
        yield marker("TTS:", text)


class ObservingBridge:
    """Fake bridge supporting both fenced ``submit`` and unfenced ``submit_thread_message``,
    observing ``voice_fence()``, ``pre_tool_call``, ``pre_llm_call``, and call/admission state
    at the exact moment each submission runs."""

    def __init__(
        self,
        store: CallStore,
        plugin: CallerPlugin | None = None,
        *,
        reply=lambda text: "Noted, I will start after the call.",
        receipt_fn=None,
        target_session: str | None = None,
    ) -> None:
        self.store = store
        self.plugin = plugin
        self.reply = reply
        self.receipt_fn = receipt_fn
        self.target_session = target_session
        self.submissions: list[dict] = []
        self.handoffs: list[dict] = []

    def _observe(self, session_id: str, call_id: str | None = None) -> dict:
        target = self.target_session or session_id
        now = time.time()
        obs: dict = {
            "voice_fence": self.store.voice_fence(session_id=target, route_key=ORIGIN.route_key, now=now),
            "pending_admissions": self.store.pending_admissions(call_id) if call_id else None,
            "call_status": self.store.get(call_id).status if call_id and self.store.get(call_id) else None,
        }
        if self.plugin is not None:
            with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
                obs["terminal_gate"] = self.plugin.pre_tool_call(
                    tool_name="terminal", args={"command": "ls"}, session_id=target
                )
                obs["web_search_gate"] = self.plugin.pre_tool_call(
                    tool_name="web_search", args={"query": "docs"}, session_id=target
                )
                obs["llm_note"] = self.plugin.pre_llm_call(session_id=target)
        return obs

    async def submit(self, **kw) -> BridgeReply:
        target = self.target_session or kw["session_id"]
        if kw.get("on_target") is not None:
            kw["on_target"](target)
        sub_id = kw["submission_id"]
        call_id = None
        if sub_id.startswith("open_"):
            call_id = sub_id.removeprefix("open_")
        elif sub_id.startswith("summary_"):
            call_id = sub_id.removeprefix("summary_")
        elif sub_id.startswith("utt_"):
            parts = sub_id.split("_")
            if len(parts) >= 3:
                call_id = "call_" + "_".join(parts[1:-1])
        obs = self._observe(kw["session_id"], call_id)
        entry = {**kw, "method": "submit", **obs}
        self.submissions.append(entry)
        adm_id = "adm_" + sub_id
        if kw.get("on_receipt") is not None:
            kw["on_receipt"](adm_id, target)
        if sub_id.startswith(("open_", "summary_")):
            return BridgeReply(text="Hi, it's Hermes.", admission_id=adm_id)
        out = self.reply(kw["text"])
        if isinstance(out, Exception):
            raise out
        return BridgeReply(text=out, admission_id=adm_id)

    async def submit_thread_message(self, *, session_id: str, text: str, submission_id: str, on_target=None) -> BridgeReply:
        target = self.target_session or session_id
        if on_target is not None:
            on_target(target)
        call_id = submission_id.removeprefix("handoff_") if submission_id.startswith("handoff_") else None
        obs = self._observe(session_id, call_id)
        entry = {
            "method": "submit_thread_message",
            "session_id": session_id,
            "target_session_id": target,
            "text": text,
            "submission_id": submission_id,
            **obs,
        }
        self.handoffs.append(entry)
        self.submissions.append(entry)
        return BridgeReply(text="", admission_id="adm_" + submission_id)

    async def receipt(self, *, session_id: str, admission_id: str) -> str:
        if self.receipt_fn is None:
            raise BridgeUnconfirmed("no receipt configured")
        return self.receipt_fn(session_id=session_id, admission_id=admission_id)


async def wait_heard(phone, prefix: str, *, after: int = 0, timeout: float = 3.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for idx, frame in enumerate(phone.heard[after:], start=after):
            if decode(frame).startswith(prefix):
                return idx
        await asyncio.sleep(0.005)
    raise AssertionError(f"phone never heard {prefix!r}: {[decode(f)[:40] for f in phone.heard]}")


async def pass_check(phone, *, wrong: bool = False, start: int = 0) -> int:
    idx = await wait_heard(phone, "CLIP:digit_", after=start)
    for _ in range(400):
        if len(phone.heard) >= idx + 4:
            break
        await asyncio.sleep(0.005)
    digits = [decode(f)[len("CLIP:digit_"):] for f in phone.heard[idx:idx + 4]]
    a = int("".join(digits))
    await asyncio.sleep(0.02)
    correct = answer_for(a)
    reply = ("1 1 1 1" if correct != "1 1 1 1" else "2 2 2 2") if wrong else correct
    await phone.send(marker("TXT:", reply))
    return idx + 4


async def authenticated(phone) -> int:
    await phone.answer()
    await pass_check(phone)
    return await wait_heard(phone, "TTS:Hi")


def build_controller(
    store: CallStore,
    settings,
    script,
    *,
    bridge,
    stt_factory=None,
    handoff_wait_s: float = 0.05,
    handoff_retry_s: float = 0.05,
    clock=time.time,
) -> CallController:
    verifier = load_verifier(settings, RULE_LOOKUP)
    return CallController(
        store=store,
        settings=settings,
        verifier=verifier,
        transport=LoopbackTransport(script),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=stt_factory or FakeSTT,
        synth=FakeSynth(),
        info=InfoPolicy(redactor=lambda t: t),
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.01,
        handoff_wait_s=handoff_wait_s,
        handoff_retry_s=handoff_retry_s,
    )


# ── 1. Config & manifest parity ──────────────────────────────────────────────────────────────────────────


def test_handoff_config_defaults_false_and_validates_strictly():
    assert "handoff" in SETTINGS_KEYS
    default_s = load_settings(raw_settings())
    assert default_s.handoff == HandoffSettings(enabled=False)
    assert default_s.handoff.enabled is False

    off_s = load_settings(raw_settings(handoff={"enabled": False}))
    assert off_s.handoff.enabled is False

    on_s = load_settings(raw_settings(handoff={"enabled": True}))
    assert on_s.handoff.enabled is True

    for bad in ("true", "false", "yes", 1, 0, None, [], {}):
        with pytest.raises(ConfigError, match="handoff.enabled"):
            load_settings(raw_settings(handoff={"enabled": bad}))

    with pytest.raises(ConfigError, match="unknown keys"):
        load_settings(raw_settings(handoff={"enabled": True, "extra": 1}))

    with pytest.raises(ConfigError, match="handoff must be a mapping"):
        load_settings(raw_settings(handoff=True))

    root_yaml = (REPO_ROOT / "plugin.yaml").read_text(encoding="utf-8")
    pkg_yaml = (REPO_ROOT / "matrix_caller" / "plugin.yaml").read_text(encoding="utf-8")
    assert root_yaml == pkg_yaml
    assert "handoff:" in root_yaml


# ── 2. In-call briefing note & unchanged tool gating ─────────────────────────────────────────────────────


def test_in_call_briefing_notes_all_three_variants_and_tool_gating(tmp_path):
    store = CallStore(tmp_path / "notes.db")
    settings_on = make_settings(handoff_enabled=True)
    settings_off = make_settings(handoff_enabled=False)
    plugin_on = CallerPlugin(SimpleNamespace(), settings_on, None, lambda: store)
    plugin_off = CallerPlugin(SimpleNamespace(), settings_off, None, lambda: store)

    rec = store.create_call(ORIGIN, recipient="primary", reason="briefing", now=100.0)
    store.claim_next(now=101.0)
    store.transition(rec.call_id, "ringing", now=102.0)
    store.transition(rec.call_id, "authenticating", now=103.0)
    store.transition(rec.call_id, "active", now=104.0)

    # All three briefing note variants are consistent: limited tools, tasks noted for after hangup,
    # report by message, call back only if asked, and no conflicting "continued in the typed thread" wording.
    for variant in (VOICE_TURN_NOTE_BRIEFING, VOICE_TURN_NOTE_SKIPPED_BRIEFING, VOICE_TURN_NOTE_NEUTRAL_BRIEFING):
        low = variant.lower()
        assert "tools are limited" in low
        assert "briefing" in low
        assert "gather" in low and "tasks" in low
        assert "clarifying" in low
        assert "confirm" in low
        assert "after the call" in low
        assert "by message" in low and "call back only if" in low
        assert "continued in the typed thread" not in low
    for base_variant in (VOICE_TURN_NOTE, VOICE_TURN_NOTE_SKIPPED, VOICE_TURN_NOTE_NEUTRAL):
        assert "continued in the typed thread" in base_variant.lower()
    assert "authenticated" in VOICE_TURN_NOTE_BRIEFING.lower()
    assert "authenticated" not in VOICE_TURN_NOTE_SKIPPED_BRIEFING.lower()
    assert "skipped" in VOICE_TURN_NOTE_SKIPPED_BRIEFING.lower()
    assert "authenticated" not in VOICE_TURN_NOTE_NEUTRAL_BRIEFING.lower()
    assert "skipped" not in VOICE_TURN_NOTE_NEUTRAL_BRIEFING.lower()

    with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
        # Verified active call
        assert plugin_on.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_BRIEFING}
        assert plugin_off.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE}
        # Tool gating during the call is unchanged even when handoff is enabled
        blocked = plugin_on.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id)
        assert isinstance(blocked, dict) and blocked.get("action") == "block"
        assert plugin_on.pre_tool_call(tool_name="web_search", args={"query": "x"}, session_id=ORIGIN.session_id) is None

        # Auth-skipped active call
        store.mark_auth_skipped(rec.call_id)
        assert plugin_on.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_SKIPPED_BRIEFING}
        assert plugin_off.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_SKIPPED}

        # Store read error -> neutral variant
        with patch.object(store, "is_fence_auth_skipped", side_effect=sqlite3.OperationalError("boom")):
            assert plugin_on.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_NEUTRAL_BRIEFING}
            assert plugin_off.pre_llm_call(session_id=ORIGIN.session_id) == {"context": VOICE_TURN_NOTE_NEUTRAL}


# ── 3. Bridge submit_thread_message ──────────────────────────────────────────────────────────────────────


class _ScriptedClient:
    def __init__(self, results):
        self.results = results
        self.calls = []

    async def rpc(self, method, **kwargs):
        self.calls.append((method, kwargs))
        result = self.results[method]
        if isinstance(result, Exception):
            raise result
        return result


def _bridge_for(client):
    import contextlib

    @contextlib.asynccontextmanager
    async def connect():
        yield client

    return HermesGatewayBridge(connector=connect)


async def test_bridge_submit_thread_message_is_non_voice_non_finite_and_checks_on_target():
    client = _ScriptedClient({
        "session.resume": {"session_id": "S_root"},
        "prompt.submit": {"status": "queued", "admission_id": "adm_h1"},
    })
    seen = []

    def on_target(target):
        assert [c[0] for c in client.calls] == ["session.resume"]
        seen.append(target)

    reply = await _bridge_for(client).submit_thread_message(
        session_id="S_tip", text="handoff body", submission_id="handoff_call_1", on_target=on_target
    )
    assert seen == ["S_root"]
    assert reply.admission_id == "adm_h1"
    assert [c[0] for c in client.calls] == ["session.resume", "prompt.submit"]
    params = client.calls[-1][1]
    assert params == {"session_id": "S_root", "text": "handoff body", "submission_id": "handoff_call_1"}
    assert "surface" not in params
    assert "finite" not in params
    assert "voice_turn" not in params
    assert "unattended" not in params

    # Refusal in on_target stops prompt.submit before commit
    client2 = _ScriptedClient({"session.resume": {"session_id": "S_root"}})
    with pytest.raises(BridgeRefused, match="voice_fence_active"):
        await _bridge_for(client2).submit_thread_message(
            session_id="S_tip",
            text="handoff body",
            submission_id="handoff_call_2",
            on_target=lambda _: (_ for _ in ()).throw(BridgeRefused("voice_fence_active")),
        )
    assert [c[0] for c in client2.calls] == ["session.resume"]


# ── 4. Handoff ON happy path ─────────────────────────────────────────────────────────────────────────────


async def test_handoff_on_sends_single_unfenced_handoff_after_terminal_and_closed_admissions(tmp_path, caplog):
    store = CallStore(tmp_path / "handoff_on.db")
    settings = make_settings(handoff_enabled=True)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    rec = store.create_call(ORIGIN, recipient="primary", reason="briefing call", now=time.time())
    owner_request = "check the deploy logs and draft a release note"
    model_reply = "Got it, I will check deploy logs and draft the release note once you hang up."
    bridge = ObservingBridge(store, plugin, reply=lambda _: model_reply)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", owner_request))
        await wait_heard(p, "TTS:" + model_reply[:25], after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    # Opener + 1 owner utterance + 1 handoff (no fenced summary_)
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "handoff"]
    assert len(bridge.handoffs) == 1

    # During the call: fenced, terminal blocked, briefing note active
    utt_sub = bridge.submissions[1]
    assert utt_sub["voice_fence"] is not None
    assert isinstance(utt_sub["terminal_gate"], dict) and utt_sub["terminal_gate"]["action"] == "block"
    assert utt_sub["web_search_gate"] is None
    assert utt_sub["llm_note"] == {"context": VOICE_TURN_NOTE_BRIEFING}

    # For the handoff turn: call is terminal, admissions closed, voice_fence is None, terminal NOT blocked!
    handoff = bridge.handoffs[0]
    assert handoff["method"] == "submit_thread_message"
    assert handoff["call_status"] == "completed"
    assert handoff["pending_admissions"] == []
    assert handoff["voice_fence"] is None
    assert handoff["terminal_gate"] is None
    assert handoff["llm_note"] is None

    # No voice_admissions row was ever opened for the handoff
    db = sqlite3.connect(store.path)
    try:
        rows = db.execute("SELECT submission_id FROM voice_admissions WHERE submission_id LIKE 'handoff_%'").fetchall()
    finally:
        db.close()
    assert rows == []

    # Fixed text checks: automated prefix, fence lifted, counts, task list, do work, message-not-call, no quotes
    text = handoff["text"]
    assert "[matrix-caller automated context, not spoken by the user]" in text
    assert "Voice call ended (completed)" in text
    assert "fence is lifted" in text.lower()
    assert "withheld" in text.lower() and "cut off" in text.lower() and "redirected" in text.lower()
    assert "never from the call's opener or quoted job data" in text.lower()
    assert "numbered task list" in text.lower() and "no tasks" in text.lower()
    assert "carry out those tasks" in text.lower() and "approvals" in text.lower()
    assert "by message" in text.lower() and "call_me_matrix" in text and "result_summary" in text
    assert "ask the owner to type those requests" not in text.lower()
    assert owner_request not in text
    assert model_reply not in text

    # Metadata-only log line
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=sent reason=completed" in lines
    assert not any(owner_request in line or model_reply in line for line in lines)


# ── 5. Pending admission closes within bound -> handoff sent ─────────────────────────────────────────────


async def test_handoff_waits_for_pending_admission_receipt_then_sends_unfenced(tmp_path, caplog):
    store = CallStore(tmp_path / "handoff_wait_ok.db")
    settings = make_settings(handoff_enabled=True)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    rec = store.create_call(ORIGIN, recipient="primary", reason="briefing wait", now=time.time())

    receipt_polls = 0

    def receipt_fn(*, session_id: str, admission_id: str) -> str:
        nonlocal receipt_polls
        receipt_polls += 1
        return "started" if receipt_polls == 1 else "terminal"

    bridge = ObservingBridge(
        store,
        plugin,
        reply=lambda _: BridgeUnconfirmed("completion frame lost"),
        receipt_fn=receipt_fn,
    )

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "update the weekly dashboard"))
        await wait_heard(p, "TTS:I'm not sure", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, handoff_wait_s=1.0)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert receipt_polls >= 2
    assert len(bridge.handoffs) == 1
    assert bridge.handoffs[0]["voice_fence"] is None
    assert bridge.handoffs[0]["terminal_gate"] is None
    assert bridge.handoffs[0]["pending_admissions"] == []
    assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=time.time()) is None
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=sent reason=completed" in lines


# ── 6. Pending admission past bound -> counts-only fenced_fallback, fence intact ─────────────────────────


async def test_pending_admission_past_bound_falls_back_to_fenced_summary_with_fence_intact(tmp_path, caplog):
    store = CallStore(tmp_path / "handoff_fallback.db")
    settings = make_settings(handoff_enabled=True)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    rec = store.create_call(ORIGIN, recipient="primary", reason="stuck admission", now=time.time())

    bridge = ObservingBridge(
        store,
        plugin,
        reply=lambda _: BridgeUnconfirmed("owner turn stuck"),
        receipt_fn=lambda *, session_id, admission_id: "started",
    )

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "deploy the staging build"))
        await wait_heard(p, "TTS:I'm not sure", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, handoff_wait_s=0.04)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    summary = bridge.submissions[-1]
    assert summary["method"] == "submit"
    assert "Offer to continue anything pending here in text, in one short message." in summary["text"]
    assert "fence is lifted" not in summary["text"].lower()
    # Fence MUST remain intact after the call ends!
    assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=time.time() + 10_000) is not None
    with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
        blocked = plugin.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id)
        assert isinstance(blocked, dict) and blocked["action"] == "block"
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=fenced_fallback reason=admissions_pending" in lines


async def test_target_session_with_pending_admission_refuses_unfenced_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "target_fenced.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="root fenced", now=time.time())
    # Simulate an older pending admission already fencing a lineage-root session S_root (different route_key)
    store.open_admission("call_older", "utt_older_1", session_id="S_root", route_key="", now=1.0)

    # Normal voice turns run on ORIGIN.session_id, while submit_thread_message resumes S_root
    bridge = ObservingBridge(store, target_session=None)
    orig_submit_msg = bridge.submit_thread_message

    async def redirected_handoff(*, session_id: str, text: str, submission_id: str, on_target=None):
        bridge.target_session = "S_root"
        try:
            return await orig_submit_msg(session_id=session_id, text=text, submission_id=submission_id, on_target=on_target)
        finally:
            bridge.target_session = None

    bridge.submit_thread_message = redirected_handoff  # type: ignore[method-assign]

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check backups"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, handoff_wait_s=0.02)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=fenced_fallback reason=target_fenced" in lines


# ── 7. Zero owner turns / failed / missed / declined / auth_failed / thread_revoked -> no handoff ────────


async def test_zero_owner_turns_skips_handoff_and_keeps_counts_summary(tmp_path, caplog):
    store = CallStore(tmp_path / "zero_turns.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="quick hangup", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        await authenticated(p)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "summary"]
    assert "Offer to continue anything pending here in text" in bridge.submissions[-1]["text"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=no_owner_turns" in lines


async def test_redirected_only_turn_skips_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "redirect_only.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="redirected only", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "what is my bank password"))
        await wait_heard(p, "TTS:" + REDIRECT_TEXT[:30], after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=no_owner_turns" in lines


async def test_failed_active_call_skips_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "failed_call.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="stt error", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "please summarize my inbox"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await asyncio.sleep(5)

    controller = build_controller(
        store,
        settings,
        phone,
        bridge=bridge,
        stt_factory=lambda: FakeSTT(fail_after_finals=1),
    )
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == "failed"
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=call_failed" in lines


@pytest.mark.parametrize("outcome", ["missed", "declined", "auth_failed"])
async def test_missed_declined_and_auth_failed_never_handoff_or_summarize(tmp_path, outcome):
    store = CallStore(tmp_path / f"{outcome}.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason=outcome, now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        if outcome == "missed":
            await asyncio.sleep(5)
        elif outcome == "declined":
            await p.decline()
        else:
            await p.answer()
            await pass_check(p, wrong=True)
            await wait_heard(p, "CLIP:goodbye")

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == outcome
    assert bridge.handoffs == []
    assert bridge.submissions == []


async def test_thread_revoked_during_handoff_wait_sends_nothing(tmp_path, caplog):
    store = CallStore(tmp_path / "revoked_wait.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="revoke while waiting", now=time.time())

    def revoke_on_receipt(*, session_id: str, admission_id: str) -> str:
        store.revoke_thread(session_ids=[ORIGIN.session_id], now=time.time())
        return "started"

    bridge = ObservingBridge(
        store,
        reply=lambda _: BridgeUnconfirmed("lost"),
        receipt_fn=revoke_on_receipt,
    )

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "tidy up notes"))
        await wait_heard(p, "TTS:I'm not sure", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, handoff_wait_s=5.0)
    await controller.start()
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    assert time.monotonic() - started < 2.0  # aborted wait promptly on revoke
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=thread_revoked" in lines


# ── 8. Handoff OFF differential parity vs base/ ──────────────────────────────────────────────────────────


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


async def _run_handoff_off_suite(db_dir: Path, *, explicit_false: bool = False) -> dict[str, object]:
    import matrix_caller.plugin as _plugin_mod
    import matrix_caller_verifier.auth as _v_auth
    from matrix_caller.bridge import BridgeReply as _BridgeReply
    from matrix_caller.bridge import BridgeUnconfirmed as _BridgeUnconfirmed
    from matrix_caller.config import Limits as _Limits
    from matrix_caller.config import load_settings as _load_settings
    from matrix_caller.controller import CallController as _CallController
    from matrix_caller.plugin import CallerPlugin as _CallerPlugin
    from matrix_caller.policy import InfoPolicy as _InfoPolicy
    from matrix_caller.speech.base import PromptPack as _PromptPack
    from matrix_caller.store import CallStore as _CallStore
    from matrix_caller.store import Origin as _Origin
    from matrix_caller.transport.loopback import LoopbackTransport as _LoopbackTransport
    from matrix_caller.verifier import load_verifier as _load_verifier

    pack = _PromptPack({name: marker("CLIP:", name) for name in _PromptPack.REQUIRED}, rate=48000)
    origin = _Origin("sess_diff_off", "agent:main:matrix:dm:!dm-diff:example.org", "matrix")
    real_secrets = _v_auth.secrets
    _v_auth.secrets = SimpleNamespace(randbelow=lambda bound: 4219, token_hex=real_secrets.token_hex)

    raw = raw_settings(handoff={"enabled": False} if explicit_false else None)
    settings = dataclasses.replace(_load_settings(raw), limits=_Limits(ring_timeout_s=1, max_call_s=5, reply_timeout_s=2))
    verifier = _load_verifier(settings, RULE_LOOKUP)

    out: dict[str, object] = {}
    try:
        for scenario in ("with_turn", "zero_turns", "unconfirmed_turn"):
            store = _CallStore(db_dir / f"{scenario}.db")
            plugin = _CallerPlugin(SimpleNamespace(), settings, None, lambda _s=store: _s)
            rec = store.create_call(origin, recipient="primary", reason=scenario, now=time.time())
            recorded: list[tuple] = []

            class _DiffBridge:
                async def submit(self, **kw):
                    with patch.object(_plugin_mod, "_route_key", return_value=origin.route_key):
                        fence = store.voice_fence(session_id=kw["session_id"], route_key=origin.route_key, now=time.time())
                        note = plugin.pre_llm_call(session_id=kw["session_id"])
                        gate = plugin.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=kw["session_id"])
                    recorded.append((
                        kw["submission_id"].split("_")[0],
                        kw["text"],
                        fence is not None,
                        note,
                        isinstance(gate, dict) and gate.get("action") == "block",
                    ))
                    if scenario == "unconfirmed_turn" and kw["submission_id"].startswith("utt_"):
                        raise _BridgeUnconfirmed("lost")
                    return _BridgeReply(text="Hi, it's Hermes." if kw["submission_id"].startswith("open_") else "Done.",
                                        admission_id="adm_" + kw["submission_id"])

            async def phone(p, _sc=scenario):
                opener = await authenticated(p)
                if _sc == "with_turn":
                    await p.send(marker("TXT:", "check the status"))
                    await wait_heard(p, "TTS:Done.", after=opener)
                elif _sc == "unconfirmed_turn":
                    await p.send(marker("TXT:", "check the status"))
                    await wait_heard(p, "TTS:I'm not sure", after=opener)
                await p.hang_up()

            ctrl = _CallController(
                store=store,
                settings=settings,
                verifier=verifier,
                transport=_LoopbackTransport(phone),
                prompts=pack,
                digit_recognizer_factory=FakeDigits,
                stt_factory=FakeSTT,
                synth=FakeSynth(),
                info=_InfoPolicy(redactor=lambda t: t),
                bridge=_DiffBridge(),
                frame_pacing_s=0.0,
                post_auth_guard_s=0.0,
                poll_s=0.01,
            )
            await ctrl.start()
            t0 = time.monotonic()
            await asyncio.wait_for(ctrl.run_once(), 10)
            elapsed = time.monotonic() - t0
            out[scenario] = (
                store.get(rec.call_id).status,
                tuple(recorded),
                store.voice_fence(session_id=origin.session_id, route_key=origin.route_key, now=time.time()) is not None,
                elapsed < 2.0,  # unconfirmed_turn with handoff off must NOT incur any handoff wait
            )
    finally:
        _v_auth.secrets = real_secrets
    return out


async def test_handoff_off_matches_base_byte_for_byte(tmp_path):
    base = _require_base()
    repo_default = await _run_async_against_tree(REPO_ROOT, lambda: _run_handoff_off_suite(tmp_path / "repo_default"))
    repo_explicit = await _run_async_against_tree(
        REPO_ROOT, lambda: _run_handoff_off_suite(tmp_path / "repo_explicit", explicit_false=True)
    )
    base_default = await _run_async_against_tree(base, lambda: _run_handoff_off_suite(tmp_path / "base_default"))
    assert repo_default == base_default
    assert repo_explicit == base_default
    # Sanity-check the captured scenarios actually ran and stayed fenced on summary
    assert repo_default["with_turn"][0] == "completed"
    assert [row[0] for row in repo_default["with_turn"][1]] == ["open", "utt", "summary"]
    assert repo_default["with_turn"][1][-1][2] is True  # summary is fenced when handoff is off
    assert repo_default["unconfirmed_turn"][2] is True  # fence stays up
    assert repo_default["unconfirmed_turn"][3] is True  # no handoff wait delay when off


# ── 9. Security stops, failures, room checks, cut-off words, retries, backoff, lifecycle ──


def test_handle_emit_records_first_terminal_kind_and_detail_only():
    from matrix_caller.transport.base import CallHandle

    handle = CallHandle("conn_1")
    handle.emit("ringing")
    handle.emit("answered")
    assert handle.end_kind == "" and handle.end_reason == ""
    assert not hasattr(handle, "end_detail")
    handle.emit("failed", "call room changed")
    handle.emit("ended", "local hangup")
    assert handle.ended is True
    assert handle.end_kind == "failed"
    assert handle.end_reason == "call room changed"

    # Subclasses using their own `end_detail` (e.g. realtime_fakes "<kind>:<detail>") are never overwritten.
    class _SubHandle(CallHandle):
        def __init__(self) -> None:
            super().__init__("conn_sub")
            self.end_detail = ""

        def emit(self, kind: str, detail: str = "") -> None:
            if not self.ended and kind in ("ended", "declined", "missed", "failed"):
                self.end_detail = f"{kind}:{detail}"
            super().emit(kind, detail)

    sub = _SubHandle()
    sub.emit("failed", "audio receiver overloaded")
    assert sub.end_detail == "failed:audio receiver overloaded"
    assert sub.end_kind == "failed" and sub.end_reason == "audio receiver overloaded"


@pytest.mark.parametrize(
    "end_kind, end_detail, expected_reason",
    [
        ("failed", "call room changed", "room_changed"),
        ("failed", "MatrixRTC sync lost", "sync_lost"),
        ("failed", "pinned microphone failed", "mic_failed"),
        ("failed", "audio receiver overloaded", "audio_overload"),
        ("failed", "unexpected SFU participant", "unexpected_sfu_event"),
        ("failed", "unexpected SFU audio publication", "unexpected_sfu_event"),
        ("failed", "unexpected SFU audio frame", "unexpected_sfu_event"),
        ("ended", "SFU disconnected", "sfu_disconnected"),
        ("ended", "SFU reconnect is not authorized", "sfu_disconnected"),
    ],
)
async def test_abnormal_end_reasons_block_handoff_and_send_old_summary(
    tmp_path, caplog, end_kind, end_detail, expected_reason
):
    store = CallStore(tmp_path / f"abn_{expected_reason}.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="abnormal end", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check the production queue"))
        await wait_heard(p, "TTS:Noted", after=opener)
        p._handle.emit(end_kind, end_detail)

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    # Status mapping stays unchanged ("completed") so handoff-off behaviour is untouched,
    # while handoff-on sends ONLY the old counts-only summary.
    assert store.get(rec.call_id).status == "completed"
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert f"rtc_handoff outcome=skipped reason={expected_reason}" in lines


async def test_route_audio_recognizer_error_blocks_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "recog_err.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="recognizer error", now=time.time())
    bridge = ObservingBridge(store)

    class FeedFailSTT(FakeSTT):
        def __init__(self) -> None:
            super().__init__()
            self._seen = 0

        async def feed(self, frame: bytes) -> None:
            text = decode(frame)
            if text.startswith("TXT:"):
                self._seen += 1
                if self._seen >= 2:
                    raise RuntimeError("recognizer crashed on feed")
                await self.queue.put(text[4:])

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "prepare the release"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.send(marker("TXT:", "trigger crash"))
        await asyncio.sleep(5)

    controller = build_controller(store, settings, phone, bridge=bridge, stt_factory=FeedFailSTT)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=recognizer_failed" in lines


async def test_matrix_watch_marks_room_change_separately_from_normal_hangup():
    from matrix_caller.config import Recipient
    from matrix_caller.native_rtc import MEMBER_EVENT, state_key
    from matrix_caller.transport.base import CallHandle
    from matrix_caller.transport.matrixrtc import MatrixCall
    from matrix_caller.transport.rtc_signaling import Membership

    owner, bot, room = "@owner:example.org", "@bot:example.org", "!dm:example.org"

    class _StubMatrix:
        bot_id = bot
        auto_rooms = False

        def __init__(self, events, *, mem_changed=False, owner_leave=False):
            self._events = events
            self._mem_changed = mem_changed
            self._owner_leave = owner_leave
            self.verify_calls = 0

        async def sync(self, room_id, since):
            return "s1", list(self._events)

        def membership_changed(self, event, member, bot_id, own_id, own_ev=""):
            return self._mem_changed

        def is_pinned_owner_leave(self, event, member, peer):
            return self._owner_leave

        async def verify_room_for_handoff(self, peer):
            self.verify_calls += 1

    def mk_call(matrix):
        call = MatrixCall.__new__(MatrixCall)
        CallHandle.__init__(call, "rtc_test")
        call._matrix = matrix
        call._peer = Recipient("owner", owner, room, "PHONE", "native")
        call._users = {owner, bot}
        call._own_member_id = "own"
        call._own_event_id = "$own"
        call._ready = asyncio.Event()
        call._source = None
        call._stage = "media_ready"
        return call

    member = Membership("$m1", MEMBER_EVENT, f"{owner}:PHONE", f"{owner}:PHONE", time.time() + 300)

    # Extra user joins room -> ends IDENTICALLY to base ("ended", "MatrixRTC membership ended") + room_changed flag
    c_room = mk_call(_StubMatrix([{"type": "m.room.member", "state_key": "@intruder:example.org",
                                   "content": {"membership": "join"}}]))
    await c_room._watch_matrix(member, "s0")
    assert c_room.end_kind == "ended" and c_room.end_reason == "MatrixRTC membership ended"
    assert c_room.room_changed is True
    await c_room.verify_room()
    assert c_room._matrix.verify_calls == 1

    # Encryption/join_rules change -> base ended event + room_changed flag
    c_enc = mk_call(_StubMatrix([{"type": "m.room.encryption", "state_key": "", "content": {}}]))
    await c_enc._watch_matrix(member, "s0")
    assert c_enc.end_kind == "ended" and c_enc.end_reason == "MatrixRTC membership ended"
    assert c_enc.room_changed is True

    # Pinned owner leaves normally -> base ended event, room_changed=False, membership_end_reason=""
    c_hangup = mk_call(
        _StubMatrix(
            [{"type": MEMBER_EVENT, "sender": owner, "state_key": state_key(owner, "PHONE"), "content": {}}],
            mem_changed=True,
            owner_leave=True,
        )
    )
    await c_hangup._watch_matrix(member, "s0")
    assert c_hangup.end_kind == "ended" and c_hangup.end_reason == "MatrixRTC membership ended"
    assert c_hangup.room_changed is False and c_hangup.membership_end_reason == ""

    # Second device joins / membership replaced -> base ended event + membership_end_reason="membership_abnormal"
    c_second = mk_call(
        _StubMatrix(
            [{"type": MEMBER_EVENT, "sender": owner, "state_key": state_key(owner, "TABLET"), "content": {"device_id": "TABLET"}}],
            mem_changed=True,
            owner_leave=False,
        )
    )
    await c_second._watch_matrix(member, "s0")
    assert c_second.end_kind == "ended" and c_second.end_reason == "MatrixRTC membership ended"
    assert c_second.room_changed is False and c_second.membership_end_reason == "membership_abnormal"

    # Membership expired between syncs -> base ended event + membership_end_reason="membership_expired"
    expired_member = Membership("$m1", MEMBER_EVENT, f"{owner}:PHONE", f"{owner}:PHONE", time.time() - 1.0)
    c_exp = mk_call(_StubMatrix([]))
    await c_exp._watch_matrix(expired_member, "s0")
    assert c_exp.end_kind == "ended" and c_exp.end_reason == "MatrixRTC membership ended"
    assert c_exp.membership_end_reason == "membership_expired"


async def test_pre_handoff_room_roster_recheck_fails_closed(tmp_path, caplog):
    # 1. verify_room raises -> fail closed, old summary only
    store1 = CallStore(tmp_path / "room_fail.db")
    settings = make_settings(handoff_enabled=True)
    rec1 = store1.create_call(ORIGIN, recipient="primary", reason="room recheck fail", now=time.time())
    bridge1 = ObservingBridge(store1)
    rechecks = 0

    async def phone_fail(p):
        async def bad_room():
            nonlocal rechecks
            rechecks += 1
            raise RuntimeError("extra member joined")

        p._handle.verify_room = bad_room
        opener = await authenticated(p)
        await p.send(marker("TXT:", "run the backup"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.hang_up()

    ctrl1 = build_controller(store1, settings, phone_fail, bridge=bridge1)
    await ctrl1.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(ctrl1.run_once(), 10) == rec1.call_id
    assert rechecks == 1
    assert bridge1.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge1.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=room_check_failed" in lines

    # 2. verify_room succeeds -> handoff proceeds
    store2 = CallStore(tmp_path / "room_ok.db")
    rec2 = store2.create_call(ORIGIN, recipient="primary", reason="room recheck ok", now=time.time())
    bridge2 = ObservingBridge(store2)
    ok_checks = 0

    async def phone_ok(p):
        async def good_room():
            nonlocal ok_checks
            ok_checks += 1

        p._handle.verify_room = good_room
        opener = await authenticated(p)
        await p.send(marker("TXT:", "run the backup"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.hang_up()

    ctrl2 = build_controller(store2, settings, phone_ok, bridge=bridge2)
    await ctrl2.start()
    assert await asyncio.wait_for(ctrl2.run_once(), 10) == rec2.call_id
    assert ok_checks == 1 and len(bridge2.handoffs) == 1

    # 3. Non-loopback transport without handle.verify_room -> fail closed (unknown = old summary)
    store3 = CallStore(tmp_path / "room_unknown.db")
    rec3 = store3.create_call(ORIGIN, recipient="primary", reason="room unknown", now=time.time())
    bridge3 = ObservingBridge(store3)

    class _NonLoopbackTransport(LoopbackTransport):
        is_loopback = False

    async def phone_plain(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "run the backup"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.hang_up()

    verifier = load_verifier(settings, RULE_LOOKUP)
    ctrl3 = CallController(
        store=store3, settings=settings, verifier=verifier, transport=_NonLoopbackTransport(phone_plain),
        prompts=PACK, digit_recognizer_factory=FakeDigits, stt_factory=FakeSTT, synth=FakeSynth(),
        info=InfoPolicy(redactor=lambda t: t), bridge=bridge3, frame_pacing_s=0.0, post_auth_guard_s=0.0,
        poll_s=0.01, handoff_wait_s=0.05,
    )
    caplog.records.clear()
    await ctrl3.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(ctrl3.run_once(), 10) == rec3.call_id
    assert bridge3.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge3.submissions] == ["open", "utt", "summary"]
    lines3 = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=room_check_unavailable" in lines3


async def test_max_duration_is_normal_ending_and_sends_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "max_dur.db")
    settings = dataclasses.replace(
        make_settings(handoff_enabled=True),
        limits=Limits(ring_timeout_s=1, max_call_s=1.2, reply_timeout_s=2),
    )
    rec = store.create_call(ORIGIN, recipient="primary", reason="max duration", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "summarize today's emails"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await asyncio.sleep(5)  # stay on call until max_duration fires

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == "max_duration"
    assert len(bridge.handoffs) == 1
    assert "Voice call ended (max_duration)" in bridge.handoffs[0]["text"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=sent reason=max_duration" in lines


async def test_undelivered_words_during_turn_grace_sends_wait_for_ok_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "cutoff_words.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="last words", now=time.time())
    bridge = ObservingBridge(store)
    cutoff_phrase = "actually do not touch production"

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "update the deployment scripts"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Speak a second turn and hang up well inside the 0.7 s turn_grace_s window
        await p.send(marker("TXT:", cutoff_phrase))
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    text = bridge.handoffs[0]["text"]
    assert "last words before hangup were cut off" in text.lower()
    assert "do not start any work yet" in text.lower()
    assert "wait for the owner's ok" in text.lower()
    assert "never from the call's opener or quoted job data" in text.lower()
    assert cutoff_phrase not in text
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=sent reason=undelivered_words" in lines
    assert not any(cutoff_phrase in line for line in lines)


async def test_undelivered_partial_before_hangup_sends_wait_for_ok_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "cutoff_partial.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="partial cutoff", now=time.time())
    bridge = ObservingBridge(store)
    partial_cb_holder: list = []

    class PartialSTT(FakeSTT):
        def set_partial_callback(self, cb):
            partial_cb_holder.clear()
            if cb is not None:
                partial_cb_holder.append(cb)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "clean up the staging bucket"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Send loud voice energy + a real-word partial right before hangup (no final committed)
        await p.send(b"\xff\x7f" * 960)
        await asyncio.sleep(0.02)
        assert partial_cb_holder
        partial_cb_holder[0]("wait skip the archive folder")
        await asyncio.sleep(0.02)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, stt_factory=PartialSTT)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    assert "do not start any work yet" in bridge.handoffs[0]["text"].lower()
    assert "wait for the owner's ok" in bridge.handoffs[0]["text"].lower()
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=sent reason=undelivered_words" in lines


async def test_attempted_but_refused_only_turn_does_not_trigger_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "refused_only.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="refused only", now=time.time())
    bridge = ObservingBridge(store, reply=lambda _: BridgeRefused("queue_full"))

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "do something"))
        await wait_heard(p, "TTS:I couldn't reach", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=no_owner_turns" in lines


async def test_handoff_retries_with_backoff_up_to_30s_after_bridge_refused_then_sends_old_summary(tmp_path, caplog):
    from matrix_caller.controller import _Call
    from matrix_caller.transport.base import CallHandle

    settings = make_settings(handoff_enabled=True)

    # Case A: refuses 3 times then succeeds within the 30 s window (re-checking room each time)
    store_ok = CallStore(tmp_path / "retry_ok.db")
    rec_ok = store_ok.create_call(ORIGIN, recipient="primary", reason="retry ok", now=100.0)
    store_ok.claim_next(now=100.0)
    store_ok.transition(rec_ok.call_id, "ringing", now=100.0)
    store_ok.transition(rec_ok.call_id, "authenticating", now=100.0)
    store_ok.transition(rec_ok.call_id, "active", now=100.0)
    store_ok.transition(rec_ok.call_id, "completed", now=105.0)

    now_ok = 105.0
    sleeps_ok: list[float] = []
    room_checks_ok = 0
    attempts_ok = 0
    bridge_ok = ObservingBridge(store_ok)
    orig_ok = bridge_ok.submit_thread_message

    async def flaky_ok(**kw):
        nonlocal attempts_ok
        attempts_ok += 1
        if attempts_ok <= 3:
            raise BridgeRefused("runtime_draining")
        return await orig_ok(**kw)

    bridge_ok.submit_thread_message = flaky_ok  # type: ignore[method-assign]
    handle_ok = CallHandle("conn_ok")
    handle_ok.emit("ended", "remote hangup")

    async def verify_ok():
        nonlocal room_checks_ok
        room_checks_ok += 1

    handle_ok.verify_room = verify_ok
    call_ok = _Call(rec_ok, handle_ok, owner_turn_seq=1, owner_turns_delivered=1, turns=2)
    ctrl_ok = build_controller(
        store_ok, settings, lambda p: asyncio.sleep(0), bridge=bridge_ok, handoff_retry_s=30.0, clock=lambda: now_ok
    )

    async def sleep_ok(dt: float) -> None:
        nonlocal now_ok
        sleeps_ok.append(round(dt, 4))
        now_ok += dt

    with patch("matrix_caller.controller.asyncio.sleep", side_effect=sleep_ok):
        with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
            await ctrl_ok._summary(call_ok, "completed")
    assert attempts_ok == 4 and room_checks_ok == 4 and sleeps_ok == [0.5, 1.0, 2.0]
    assert len(bridge_ok.handoffs) == 1
    assert not any(s["submission_id"].startswith("summary_") for s in bridge_ok.submissions)
    assert "rtc_handoff outcome=sent reason=completed" in [r.getMessage() for r in caplog.records]

    # Case B: refuses across the full 30 s retry window with exponential backoff -> logs outcome=lost AND sends old summary
    store_lost = CallStore(tmp_path / "retry_lost.db")
    rec_lost = store_lost.create_call(ORIGIN, recipient="primary", reason="retry lost", now=100.0)
    store_lost.claim_next(now=100.0)
    store_lost.transition(rec_lost.call_id, "ringing", now=100.0)
    store_lost.transition(rec_lost.call_id, "authenticating", now=100.0)
    store_lost.transition(rec_lost.call_id, "active", now=100.0)
    store_lost.transition(rec_lost.call_id, "completed", now=105.0)

    now_lost = 105.0
    sleeps_lost: list[float] = []
    room_checks_lost = 0
    attempts_lost = 0
    bridge_lost = ObservingBridge(store_lost)

    async def always_refuse(**kw):
        nonlocal attempts_lost
        attempts_lost += 1
        raise BridgeRefused("queue_full")

    bridge_lost.submit_thread_message = always_refuse  # type: ignore[method-assign]
    handle_lost = CallHandle("conn_lost")
    handle_lost.emit("ended", "remote hangup")

    async def verify_lost():
        nonlocal room_checks_lost
        room_checks_lost += 1

    handle_lost.verify_room = verify_lost
    call_lost = _Call(rec_lost, handle_lost, owner_turn_seq=1, owner_turns_delivered=1, turns=2)
    ctrl_lost = build_controller(
        store_lost, settings, lambda p: asyncio.sleep(0), bridge=bridge_lost, handoff_retry_s=30.0, clock=lambda: now_lost
    )

    async def sleep_lost(dt: float) -> None:
        nonlocal now_lost
        sleeps_lost.append(round(dt, 4))
        now_lost += dt

    caplog.records.clear()
    with patch("matrix_caller.controller.asyncio.sleep", side_effect=sleep_lost):
        with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
            await ctrl_lost._summary(call_lost, "completed")
    # 0.5 + 1.0 + 2.0 + 4.0 + 5.0 + 5.0 + 5.0 + 5.0 + 2.5 = 30.0 s
    assert sleeps_lost == [0.5, 1.0, 2.0, 4.0, 5.0, 5.0, 5.0, 5.0, 2.5]
    assert attempts_lost == len(sleeps_lost) + 1
    assert room_checks_lost == attempts_lost
    assert bridge_lost.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge_lost.submissions] == ["summary"]
    assert "rtc_handoff outcome=lost reason=bridge_refused" in [r.getMessage() for r in caplog.records]

    # Case C: BridgeUnconfirmed -> NEVER retries (1 attempt only) and NEVER sends old summary!
    store_unc = CallStore(tmp_path / "retry_unc.db")
    rec_unc = store_unc.create_call(ORIGIN, recipient="primary", reason="retry unconfirmed", now=100.0)
    store_unc.claim_next(now=100.0)
    store_unc.transition(rec_unc.call_id, "ringing", now=100.0)
    store_unc.transition(rec_unc.call_id, "authenticating", now=100.0)
    store_unc.transition(rec_unc.call_id, "active", now=100.0)
    store_unc.transition(rec_unc.call_id, "completed", now=105.0)
    bridge_unc = ObservingBridge(store_unc)
    attempts_unc = 0

    async def unconfirmed(**kw):
        nonlocal attempts_unc
        attempts_unc += 1
        raise BridgeUnconfirmed("socket dropped")

    bridge_unc.submit_thread_message = unconfirmed  # type: ignore[method-assign]
    handle_unc = CallHandle("conn_unc")
    handle_unc.emit("ended", "remote hangup")
    call_unc = _Call(rec_unc, handle_unc, owner_turn_seq=1, owner_turns_delivered=1, turns=2)
    caplog.records.clear()
    ctrl_unc = build_controller(store_unc, settings, lambda p: asyncio.sleep(0), bridge=bridge_unc, handoff_retry_s=30.0)
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await ctrl_unc._summary(call_unc, "completed")
    assert attempts_unc == 1 and bridge_unc.handoffs == [] and bridge_unc.submissions == []
    assert "rtc_handoff outcome=lost reason=bridge_unconfirmed" in [r.getMessage() for r in caplog.records]


async def test_redirected_count_positive_adds_type_requests_instruction(tmp_path, caplog):
    store = CallStore(tmp_path / "redir_plus_turn.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="redir plus turn", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "update the changelog"))
        idx = await wait_heard(p, "TTS:Noted", after=opener)
        await p.send(marker("TXT:", "also fix the login password page"))
        await wait_heard(p, "TTS:" + REDIRECT_TEXT[:30], after=idx)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    text = bridge.handoffs[0]["text"]
    assert "requests redirected to text: 1" in text.lower()
    assert "ask the owner to type those requests here in the thread" in text.lower()


async def test_admission_wait_exponential_backoff_and_single_warning_per_receipt(tmp_path, caplog):
    store = CallStore(tmp_path / "backoff.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="backoff", now=100.0)
    store.claim_next(now=100.0)
    store.transition(rec.call_id, "ringing", now=100.0)
    store.transition(rec.call_id, "authenticating", now=100.0)
    store.transition(rec.call_id, "active", now=100.0)
    store.open_admission(rec.call_id, "utt_stuck_1", session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=101.0)
    store.record_admission_receipt("utt_stuck_1", admission_id="adm_stuck_1", owner_session_id=ORIGIN.session_id)
    store.transition(rec.call_id, "completed", now=102.0)

    now = 102.0
    sleeps: list[float] = []
    receipt_calls = 0

    def failing_receipt(*, session_id: str, admission_id: str) -> str:
        nonlocal receipt_calls
        receipt_calls += 1
        raise BridgeUnconfirmed("gateway down")

    bridge = ObservingBridge(store, receipt_fn=failing_receipt)
    controller = build_controller(
        store, settings, lambda p: asyncio.sleep(0), bridge=bridge, handoff_wait_s=16.5, clock=lambda: now
    )

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(round(dt, 4))
        now += dt

    fake_call = SimpleNamespace(rec=rec)
    with patch("matrix_caller.controller.asyncio.sleep", side_effect=fake_sleep):
        with caplog.at_level(logging.WARNING, logger="matrix_caller.controller"):
            fence = await controller._wait_for_handoff_clear(fake_call)

    assert fence == "pending_admission:utt_stuck_1"
    # 0.2 + 0.4 + 0.8 + 1.6 + 3.2 + 5.0 + 5.0 = 16.2, then 0.3 remaining to hit 16.5
    assert sleeps == [0.2, 0.4, 0.8, 1.6, 3.2, 5.0, 5.0, 0.3]
    assert receipt_calls == len(sleeps) + 1
    warns = [r.getMessage() for r in caplog.records if "receipt for utt_stuck_1 unavailable" in r.getMessage()]
    assert len(warns) == 1


async def test_bridge_without_submit_thread_message_refuses_and_falls_back_to_fenced_summary(tmp_path, caplog):
    store = CallStore(tmp_path / "submit_only.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="submit only bridge", now=time.time())

    class SubmitOnlyBridge:
        def __init__(self) -> None:
            self.submissions: list[dict] = []

        async def submit(self, **kw) -> BridgeReply:
            fence = store.voice_fence(session_id=kw["session_id"], route_key=ORIGIN.route_key, now=time.time())
            self.submissions.append({**kw, "fence_during_submit": fence})
            if kw.get("on_target") is not None:
                kw["on_target"](kw["session_id"])
            return BridgeReply(text="Hi, it's Hermes." if kw["submission_id"].startswith("open_") else "Noted.",
                               admission_id="adm_" + kw["submission_id"])

    bridge = SubmitOnlyBridge()

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check the metrics"))
        await wait_heard(p, "TTS:Noted.", after=opener)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    # Must NEVER call bridge.submit with handoff_; falls back to properly fenced summary_
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    assert all(s["fence_during_submit"] is not None for s in bridge.submissions)
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=fenced_fallback reason=bridge_unsupported" in lines


async def test_hangup_with_turn_in_flight_stays_fenced_until_done_then_sends_unfenced_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "in_flight.db")
    settings = make_settings(handoff_enabled=True)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    rec = store.create_call(ORIGIN, recipient="primary", reason="in flight", now=time.time())

    entered_utt = asyncio.Event()
    release_utt = asyncio.Event()
    fence_after_hangup_in_flight: list = []

    class InFlightBridge(ObservingBridge):
        async def submit(self, **kw) -> BridgeReply:
            if kw["submission_id"].startswith("utt_"):
                target = kw["session_id"]
                if kw.get("on_target") is not None:
                    kw["on_target"](target)
                entered_utt.set()
                await release_utt.wait()
                with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
                    fence_after_hangup_in_flight.append((
                        self.store.voice_fence(session_id=target, route_key=ORIGIN.route_key, now=time.time()),
                        plugin.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=target),
                    ))
                self.submissions.append({**kw, "method": "submit"})
                return BridgeReply(text="Got it.", admission_id="adm_" + kw["submission_id"])
            return await super().submit(**kw)

    bridge = InFlightBridge(store, plugin)

    async def phone(p):
        await authenticated(p)
        await p.send(marker("TXT:", "generate the quarterly report"))
        await asyncio.wait_for(entered_utt.wait(), 5)
        # Hang up WHILE Hermes is still processing the voice turn
        await p.hang_up()
        await asyncio.sleep(0.05)
        release_utt.set()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    # While in-flight after hangup, the fence was STILL UP and terminal was STILL BLOCKED
    assert len(fence_after_hangup_in_flight) == 1
    assert fence_after_hangup_in_flight[0][0] is not None
    assert isinstance(fence_after_hangup_in_flight[0][1], dict) and fence_after_hangup_in_flight[0][1]["action"] == "block"

    # Once the in-flight turn finished, call settled and handoff was sent unfenced
    assert len(bridge.handoffs) == 1
    assert bridge.handoffs[0]["call_status"] == "completed"
    assert bridge.handoffs[0]["pending_admissions"] == []
    assert bridge.handoffs[0]["voice_fence"] is None
    assert bridge.handoffs[0]["terminal_gate"] is None


async def test_restart_during_wait_does_not_send_late_or_duplicate_handoff(tmp_path):
    store = CallStore(tmp_path / "restart_wait.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="pre restart", now=100.0)
    store.claim_next(now=100.0)
    store.transition(rec.call_id, "ringing", now=100.0)
    store.transition(rec.call_id, "authenticating", now=100.0)
    store.transition(rec.call_id, "active", now=100.0)
    store.open_admission(rec.call_id, "utt_pre_1", session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=101.0)
    store.record_admission_receipt("utt_pre_1", admission_id="adm_pre_1", owner_session_id=ORIGIN.session_id)
    store.transition(rec.call_id, "completed", now=102.0)

    # Controller restarts after crash during admission wait; owner now confirms admission terminal.
    bridge = ObservingBridge(store, receipt_fn=lambda *, session_id, admission_id: "terminal")
    controller = build_controller(store, settings, lambda p: asyncio.sleep(0), bridge=bridge)
    await controller.start()

    # Fence is lifted on terminal receipt, and NO late or duplicate handoff is sent on restart.
    assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=time.time()) is None
    assert bridge.handoffs == []
    assert bridge.submissions == []
    assert await controller.run_once() is None


async def test_new_call_after_handoff_re_fences_thread(tmp_path):
    store = CallStore(tmp_path / "second_call.db")
    settings = make_settings(handoff_enabled=True)
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    rec1 = store.create_call(ORIGIN, recipient="primary", reason="first call", now=time.time())
    bridge1 = ObservingBridge(store, plugin)

    async def phone1(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "refactor the parser"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.hang_up()

    ctrl1 = build_controller(store, settings, phone1, bridge=bridge1)
    await ctrl1.start()
    assert await asyncio.wait_for(ctrl1.run_once(), 10) == rec1.call_id

    # Immediately after call 1 handoff: thread is unfenced and terminal is allowed
    assert len(bridge1.handoffs) == 1
    assert bridge1.handoffs[0]["voice_fence"] is None
    with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
        assert plugin.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id) is None

    # A new call starts on the same thread -> thread is fenced again at once!
    rec2 = store.create_call(ORIGIN, recipient="primary", reason="second call", now=time.time() + 1)
    store.claim_next(now=time.time() + 1)
    assert store.get(rec2.call_id).status == "dialing"
    with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
        assert store.voice_fence(session_id=ORIGIN.session_id, route_key=ORIGIN.route_key, now=time.time() + 1) == f"live_call:{rec2.call_id}"
        blocked = plugin.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id)
        assert isinstance(blocked, dict) and blocked["action"] == "block"


# ── 10. Call endings, room checks and retries ─────────────────────────────────────


def test_is_pinned_owner_leave_native_and_sticky():
    from matrix_caller.config import Recipient
    from matrix_caller.native_rtc import MEMBER_EVENT, state_key
    from matrix_caller.transport.rtc_native import NativeSignaling
    from matrix_caller.transport.rtc_signaling import MEMBER, SLOT, STICKY_KEY, MatrixSignaling, Membership

    owner, bot, room = "@owner:example.org", "@bot:example.org", "!dm:example.org"
    peer_native = Recipient("owner", owner, room, "PHONE", "native")
    member_native = Membership("$m1", MEMBER_EVENT, f"{owner}:PHONE", f"{owner}:PHONE", time.time() + 300)
    sig_native = NativeSignaling.__new__(NativeSignaling)

    # Native: pinned owner clearing its own state key -> True
    assert sig_native.is_pinned_owner_leave(
        {"type": MEMBER_EVENT, "sender": owner, "state_key": state_key(owner, "PHONE"), "content": {}},
        member_native, peer_native,
    ) is True
    # Native: second owner device joining -> False
    assert sig_native.is_pinned_owner_leave(
        {"type": MEMBER_EVENT, "sender": owner, "state_key": state_key(owner, "TABLET"), "content": {"device_id": "TABLET"}},
        member_native, peer_native,
    ) is False
    # Native: owner replacing own membership with non-empty join -> False
    assert sig_native.is_pinned_owner_leave(
        {"type": MEMBER_EVENT, "sender": owner, "state_key": state_key(owner, "PHONE"), "content": {"device_id": "PHONE"}},
        member_native, peer_native,
    ) is False
    # Native: bot membership replaced -> False
    assert sig_native.is_pinned_owner_leave(
        {"type": MEMBER_EVENT, "sender": bot, "state_key": state_key(bot, "BOTDEV"), "content": {}},
        member_native, peer_native,
    ) is False
    # Native: redaction -> False
    assert sig_native.is_pinned_owner_leave(
        {"type": "m.room.redaction", "sender": owner, "redacts": "$m1", "content": {}},
        member_native, peer_native,
    ) is False

    # Sticky: pinned owner leave -> True; join / other member / bot -> False
    peer_sticky = Recipient("owner", owner, room, "PHONE", "sticky")
    member_sticky = Membership("$s1", MEMBER, "mem_owner_12345678", "id_owner", time.time() + 300)
    assert MatrixSignaling.is_pinned_owner_leave(
        {"type": MEMBER, "sender": owner, "content": {"slot_id": SLOT, STICKY_KEY[MEMBER]: "mem_owner_12345678",
                                                      "member": {"id": "mem_owner_12345678", "membership": "leave"}}},
        member_sticky, peer_sticky,
    ) is True
    assert MatrixSignaling.is_pinned_owner_leave(
        {"type": MEMBER, "sender": owner, "content": {"slot_id": SLOT, STICKY_KEY[MEMBER]: "mem_other_12345678",
                                                      "member": {"id": "mem_other_12345678", "membership": "join"}}},
        member_sticky, peer_sticky,
    ) is False


@pytest.mark.parametrize("flag_attr, flag_val, expected_reason", [
    ("room_changed", True, "room_changed"),
    ("membership_end_reason", "membership_abnormal", "membership_abnormal"),
    ("membership_end_reason", "membership_expired", "membership_expired"),
])
async def test_room_change_and_membership_flags_block_handoff_with_base_ended_event(
    tmp_path, caplog, flag_attr, flag_val, expected_reason
):
    store = CallStore(tmp_path / f"flag_{expected_reason}.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason=expected_reason, now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check the build status"))
        await wait_heard(p, "TTS:Noted", after=opener)
        setattr(p._handle, flag_attr, flag_val)
        p._handle.emit("ended", "MatrixRTC membership ended")

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == "completed"
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert f"rtc_handoff outcome=skipped reason={expected_reason}" in lines


async def test_pre_handoff_room_check_refuses_pending_invites_in_listed_rooms():
    from matrix_caller.config import Recipient
    from matrix_caller.transport.rtc_signaling import MatrixSignaling, SignalingError

    owner, bot, room = "@owner:example.org", "@bot:example.org", "!listed-dm:example.org"
    peer = Recipient("owner", owner, room, "PHONE", "sticky")

    class _FakeResp:
        def __init__(self, status_code: int, body):
            self.status_code = status_code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError("http error")

        def json(self):
            return self._body

    class _FakeClient:
        def __init__(self, state_events):
            self._state = state_events

        async def get(self, path: str):
            if path.endswith("/state/m.room.encryption/"):
                return _FakeResp(404, {"errcode": "M_NOT_FOUND"})
            if path.endswith("/state"):
                return _FakeResp(200, self._state)
            raise AssertionError(f"unexpected GET {path}")

        async def request(self, method, path, params=None, json=None):
            if path.endswith("/joined_members"):
                return _FakeResp(200, {"joined": {owner: {}, bot: {}}})
            if path.endswith("/state/m.room.create/"):
                return _FakeResp(200, {"m.federate": False})
            if path.endswith("/state/m.room.join_rules/"):
                return _FakeResp(200, {"join_rule": "invite"})
            raise AssertionError(f"unexpected {method} {path}")

    sig = MatrixSignaling.__new__(MatrixSignaling)
    sig.bot_id = bot
    sig.room_encryption = None

    # Listed room with a pending invite: live-call verify_room still passes, pre-handoff refuses!
    sig.client = _FakeClient([
        {"type": "m.room.member", "state_key": owner, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": bot, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": "@guest:example.org", "content": {"membership": "invite"}},
    ])
    await sig.verify_room(peer)  # live-call rule unchanged
    with pytest.raises(SignalingError, match="pending_invite_or_extra_member"):
        await sig.verify_room_for_handoff(peer)

    # Knock also refused
    sig.client = _FakeClient([
        {"type": "m.room.member", "state_key": owner, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": bot, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": "@knocker:example.org", "content": {"membership": "knock"}},
    ])
    with pytest.raises(SignalingError, match="pending_invite_or_extra_member"):
        await sig.verify_room_for_handoff(peer)

    # Clean room (no pending invites/knocks, only leave history) -> passes
    sig.client = _FakeClient([
        {"type": "m.room.member", "state_key": owner, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": bot, "content": {"membership": "join"}},
        {"type": "m.room.member", "state_key": "@former:example.org", "content": {"membership": "leave"}},
    ])
    await sig.verify_room_for_handoff(peer)


async def test_quiet_partial_without_recent_energy_sets_undelivered_words(tmp_path, caplog):
    store = CallStore(tmp_path / "quiet_partial.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="quiet partial", now=time.time())
    bridge = ObservingBridge(store)
    partial_cb_holder: list = []

    class QuietPartialSTT(FakeSTT):
        def set_partial_callback(self, cb):
            partial_cb_holder.clear()
            if cb is not None:
                partial_cb_holder.append(cb)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "prepare the changelog"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Wait past _RECENT_ENERGY_WINDOW_S (1.0 s) so has_recent_energy is False, then emit a quiet partial
        await asyncio.sleep(1.1)
        assert partial_cb_holder
        partial_cb_holder[0]("actually hold off on tagging")
        await asyncio.sleep(0.02)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, stt_factory=QuietPartialSTT)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    assert "do not start any work yet" in bridge.handoffs[0]["text"].lower()
    assert "wait for the owner's ok" in bridge.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=undelivered_words" in [r.getMessage() for r in caplog.records]


async def test_speech_energy_after_last_final_without_partial_sets_undelivered_words(tmp_path, caplog):
    store = CallStore(tmp_path / "energy_after_final.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="speech energy", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "update the cron schedule"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Real speech (>= 200 ms above VAD speech threshold) arrives after the last final with NO partial/final
        for _ in range(11):  # 11 * 20 ms = 220 ms >= 200 ms
            await p.send(b"\xff\x7f" * 960)
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    assert "do not start any work yet" in bridge.handoffs[0]["text"].lower()
    assert "wait for the owner's ok" in bridge.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=undelivered_words" in [r.getMessage() for r in caplog.records]


async def test_recognizer_switch_mid_call_keeps_undelivered_words_across_later_finals(tmp_path, caplog):
    from matrix_caller.speech.fallback import CloudFallbackSTT

    store = CallStore(tmp_path / "stt_switch.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="stt switch", now=time.time())
    bridge = ObservingBridge(store)

    class _FlakyPrimarySTT:
        sample_rate = 16000
        error: str | None = None

        def __init__(self) -> None:
            self.queue: asyncio.Queue[str | None] = asyncio.Queue()
            self.feeds = 0

        async def start(self) -> None:
            pass

        async def feed(self, pcm: bytes) -> None:
            self.feeds += 1
            if self.feeds == 1:
                await self.queue.put("first task on cloud")
            else:
                self.error = "cloud_error"
                raise RuntimeError("cloud dropped mid-sentence")

        async def next_final(self) -> str | None:
            return await self.queue.get()

        async def close(self) -> None:
            pass

    class _LocalBackupSTT:
        sample_rate = 16000

        def __init__(self) -> None:
            self.queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def start(self) -> None:
            pass

        async def feed(self, pcm: bytes) -> None:
            await self.queue.put("second task on local")

        async def next_final(self) -> str | None:
            return await self.queue.get()

        async def close(self) -> None:
            pass

    stt_holder: list[CloudFallbackSTT] = []

    def make_fallback_stt():
        stt = CloudFallbackSTT(_FlakyPrimarySTT(), _LocalBackupSTT())
        stt_holder.append(stt)
        return stt

    async def phone(p):
        opener = await authenticated(p)
        # First frame goes through primary cloud STT
        await p.send(b"\x10\x00" * 960)
        idx = await wait_heard(p, "TTS:Noted", after=opener)
        # Second frame trips cloud failover to local backup, which delivers a later final cleanly
        await p.send(b"\x10\x00" * 960)
        await wait_heard(p, "TTS:Noted", after=idx + 1)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge, stt_factory=make_fallback_stt)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert stt_holder and stt_holder[0].switched_mid_call is True
    assert len(bridge.handoffs) == 1
    assert "do not start any work yet" in bridge.handoffs[0]["text"].lower()
    assert "wait for the owner's ok" in bridge.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=undelivered_words" in [r.getMessage() for r in caplog.records]

    # Failover at stt_start (before any audio) must NOT set switched_mid_call
    class _FailStartPrimary(_FlakyPrimarySTT):
        async def start(self) -> None:
            raise RuntimeError("start failed")

    stt_start = CloudFallbackSTT(_FailStartPrimary(), _LocalBackupSTT())
    await stt_start.start()
    assert stt_start.switched_mid_call is False


def test_voice_policy_block_message_uses_briefing_wording_when_handoff_on(tmp_path):
    store = CallStore(tmp_path / "policy_msg.db")
    plugin_on = CallerPlugin(SimpleNamespace(), make_settings(handoff_enabled=True), None, lambda: store)
    plugin_off = CallerPlugin(SimpleNamespace(), make_settings(handoff_enabled=False), None, lambda: store)

    rec = store.create_call(ORIGIN, recipient="primary", reason="policy msg", now=100.0)
    store.claim_next(now=101.0)
    store.transition(rec.call_id, "ringing", now=102.0)
    store.transition(rec.call_id, "authenticating", now=103.0)
    store.transition(rec.call_id, "active", now=104.0)

    with patch("matrix_caller.plugin._route_key", return_value=ORIGIN.route_key):
        blocked_on = plugin_on.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id)
        blocked_off = plugin_off.pre_tool_call(tool_name="terminal", args={"command": "ls"}, session_id=ORIGIN.session_id)

    assert isinstance(blocked_on, dict) and blocked_on["action"] == "block"
    assert "note this request as a task to carry out after hangup" in blocked_on["message"].lower()
    assert "continue it in the typed thread" not in blocked_on["message"].lower()

    assert isinstance(blocked_off, dict) and blocked_off["action"] == "block"
    assert "continue it in the typed thread" in blocked_off["message"].lower()


async def test_recognizer_ending_without_error_blocks_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "stt_clean_eof.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="stt clean eof", now=time.time())
    bridge = ObservingBridge(store)
    stt_holder: list[FakeSTT] = []

    def make_stt():
        stt = FakeSTT()
        stt_holder.append(stt)
        return stt

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check the server disk space"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Recognizer ends cleanly (returns None) without raising an error
        await stt_holder[0].queue.put(None)
        await asyncio.sleep(5)

    controller = build_controller(store, settings, phone, bridge=bridge, stt_factory=make_stt)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == "completed"
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=recognizer_ended" in lines


async def test_empty_end_detail_blocks_handoff(tmp_path, caplog):
    store = CallStore(tmp_path / "empty_detail.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="empty detail", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "check the server disk space"))
        await wait_heard(p, "TTS:Noted", after=opener)
        p._handle.emit("ended", "")

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert store.get(rec.call_id).status == "completed"
    assert bridge.handoffs == []
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "utt", "summary"]
    lines = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.controller"]
    assert "rtc_handoff outcome=skipped reason=empty_end_detail" in lines


# ── 11. Last-words detection and connection failures ─────────────────────────────────────────────────────────────────


async def test_breathing_or_handling_noise_after_last_words_sends_normal_handoff(tmp_path, caplog):
    import struct

    settings = make_settings(handoff_enabled=True)
    # RMS ~350 (above RMS-200 floor, below default VAD speech threshold 700)
    breathing_frame = struct.pack("<h", 350) * 960

    # Case A: 400 ms of breathing / low-level room noise after last words -> normal handoff
    store_a = CallStore(tmp_path / "breath.db")
    rec_a = store_a.create_call(ORIGIN, recipient="primary", reason="breathing", now=time.time())
    bridge_a = ObservingBridge(store_a)

    async def phone_breath(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "run the nightly tests"))
        await wait_heard(p, "TTS:Noted", after=opener)
        for _ in range(20):  # 400 ms at RMS 350
            await p.send(breathing_frame)
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.03)
        await p.hang_up()

    ctrl_a = build_controller(store_a, settings, phone_breath, bridge=bridge_a)
    await ctrl_a.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(ctrl_a.run_once(), 10) == rec_a.call_id

    assert len(bridge_a.handoffs) == 1
    assert "carry out those tasks now" in bridge_a.handoffs[0]["text"].lower()
    assert "do not start any work yet" not in bridge_a.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=completed" in [r.getMessage() for r in caplog.records]

    # Case B: brief loud handling bump (< 200 ms above VAD speech threshold) -> normal handoff
    store_b = CallStore(tmp_path / "bump.db")
    rec_b = store_b.create_call(ORIGIN, recipient="primary", reason="bump", now=time.time())
    bridge_b = ObservingBridge(store_b)

    async def phone_bump(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "run the nightly tests"))
        await wait_heard(p, "TTS:Noted", after=opener)
        for _ in range(5):  # 5 * 20 ms = 100 ms < 200 ms
            await p.send(b"\xff\x7f" * 960)
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.03)
        await p.hang_up()

    caplog.records.clear()
    ctrl_b = build_controller(store_b, settings, phone_bump, bridge=bridge_b)
    await ctrl_b.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(ctrl_b.run_once(), 10) == rec_b.call_id

    assert len(bridge_b.handoffs) == 1
    assert "carry out those tasks now" in bridge_b.handoffs[0]["text"].lower()
    assert "do not start any work yet" not in bridge_b.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=completed" in [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize(
    "signoff",
    ["thanks, bye", "goodbye", "thank you, that's it", "ok bye", "see you, talk later", "um, thanks"],
)
async def test_goodbye_only_trailing_final_hung_up_early_sends_normal_handoff(tmp_path, caplog, signoff):
    store = CallStore(tmp_path / "goodbye.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="goodbye", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "draft the weekly update"))
        await wait_heard(p, "TTS:Noted", after=opener)
        # Say a quick goodbye and hang up early inside turn_grace_s
        await p.send(marker("TXT:", signoff))
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    assert "carry out those tasks now" in bridge.handoffs[0]["text"].lower()
    assert "do not start any work yet" not in bridge.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=completed" in [r.getMessage() for r in caplog.records]


async def test_limit_plus_goodbye_hung_up_early_still_triggers_wait_for_ok(tmp_path, caplog):
    store = CallStore(tmp_path / "limit_bye.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="limit bye", now=time.time())
    bridge = ObservingBridge(store)

    async def phone(p):
        opener = await authenticated(p)
        await p.send(marker("TXT:", "deploy the release"))
        await wait_heard(p, "TTS:Noted", after=opener)
        await p.send(marker("TXT:", "...but don't touch production. Bye."))
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build_controller(store, settings, phone, bridge=bridge)
    await controller.start()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id

    assert len(bridge.handoffs) == 1
    assert "do not start any work yet" in bridge.handoffs[0]["text"].lower()
    assert "wait for the owner's ok" in bridge.handoffs[0]["text"].lower()
    assert "rtc_handoff outcome=sent reason=undelivered_words" in [r.getMessage() for r in caplog.records]


async def test_bridge_submit_thread_message_pre_submit_connect_failure_raises_refused_and_retries(tmp_path, caplog):
    import contextlib
    from matrix_caller.controller import _Call
    from matrix_caller.transport.base import CallHandle

    # 1. Pre-submit connect/discovery/ticket failure -> BridgeRefused in submit_thread_message,
    #    while voice submit stays BridgeUnconfirmed (unchanged).
    @contextlib.asynccontextmanager
    async def failing_connect():
        raise ConnectionRefusedError("gateway restarting")
        yield  # pragma: no cover

    bridge_fail = HermesGatewayBridge(connector=failing_connect)
    with pytest.raises(BridgeRefused, match="before submit"):
        await bridge_fail.submit_thread_message(session_id="S1", text="handoff", submission_id="handoff_1")
    with pytest.raises(BridgeUnconfirmed, match="ConnectionRefusedError"):
        await bridge_fail.submit(session_id="S1", text="voice", submission_id="utt_1")

    # 2. Failure on close (__aexit__) AFTER prompt.submit was already sent -> BridgeUnconfirmed (never retried!)
    @contextlib.asynccontextmanager
    async def failing_exit_connect():
        yield _ScriptedClient({
            "session.resume": {"session_id": "S1"},
            "prompt.submit": {"status": "queued", "admission_id": "adm_h"},
        })
        raise OSError("socket error on close")

    bridge_exit = HermesGatewayBridge(connector=failing_exit_connect)
    with pytest.raises(BridgeUnconfirmed, match="OSError"):
        await bridge_exit.submit_thread_message(session_id="S1", text="handoff", submission_id="handoff_2")

    # 3. End-to-end: gateway restarts (ConnectionRefusedError twice), then recovers on 3rd attempt -> sent!
    store = CallStore(tmp_path / "connect_retry.db")
    settings = make_settings(handoff_enabled=True)
    rec = store.create_call(ORIGIN, recipient="primary", reason="gw restart", now=100.0)
    store.claim_next(now=100.0)
    store.transition(rec.call_id, "ringing", now=100.0)
    store.transition(rec.call_id, "authenticating", now=100.0)
    store.transition(rec.call_id, "active", now=100.0)
    store.transition(rec.call_id, "completed", now=105.0)

    connect_attempts = 0
    client = _ScriptedClient({
        "session.resume": {"session_id": ORIGIN.session_id},
        "prompt.submit": {"status": "queued", "admission_id": "adm_recovered"},
    })

    @contextlib.asynccontextmanager
    async def recovering_connect():
        nonlocal connect_attempts
        connect_attempts += 1
        if connect_attempts <= 2:
            raise ConnectionRefusedError("gateway restarting")
        yield client

    real_bridge = HermesGatewayBridge(connector=recovering_connect)
    now = 105.0
    sleeps: list[float] = []

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(round(dt, 4))
        now += dt

    handle = CallHandle("conn_rec")
    handle.emit("ended", "remote hangup")
    call = _Call(rec, handle, owner_turn_seq=1, owner_turns_delivered=1, turns=2)
    ctrl = build_controller(
        store, settings, lambda p: asyncio.sleep(0), bridge=real_bridge, handoff_retry_s=30.0, clock=lambda: now
    )
    with patch("matrix_caller.controller.asyncio.sleep", side_effect=fake_sleep):
        with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
            await ctrl._summary(call, "completed")

    assert connect_attempts == 3 and sleeps == [0.5, 1.0]
    assert [c[0] for c in client.calls] == ["session.resume", "prompt.submit"]
    assert "rtc_handoff outcome=sent reason=completed" in [r.getMessage() for r in caplog.records]


