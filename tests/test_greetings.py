"""Synthetic offline tests for instant local greetings and hold clips (``speech.greetings``).

Covers:
  - Config validation (default false, strict bool, unknown keys, plugin.yaml parity)
  - Owner-started inbound call -> instant greeting clip played, no ``open_`` submission, nothing posted,
    first owner turn handled normally, in-call note tells Hermes not to greet again
  - Owner already talking -> greeting clip skipped, owner words handled normally
  - Post-auth guard (``call.open_at``) enforced before greeting playback
  - Ring / rendezvous / ``result_summary`` / ``opening_message`` call -> hold clip then model opener turn
  - Unspoken opener (barge-in and hangup) -> recorded unheard and marked ``(not spoken)``
  - Missing / invalid / partial greeting clips -> fail soft to base behaviour + one metadata-only warning
  - ``speech.greetings.enabled: false`` -> identical to base even when clips exist
  - ``render-acks`` CLI renders ack, greeting, and hold clips in one run
  - Auth failure -> no greeting or hold clip played
  - Owner-skip (``auth.skip_for_owner_calls``) + greetings ON -> verified clip, greeting clip, no opener
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import math
import os
import random
import stat
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from matrix_caller import service
from matrix_caller.audio import read_wav, rms, write_wav
from matrix_caller.bridge import BridgeRefused, BridgeReply, BridgeUnconfirmed
from matrix_caller.config import ConfigError, GreetingSettings, Limits, load_settings
from matrix_caller.controller import CallController, _strip_leading_clip_phrase
from matrix_caller.eligible import bound_origin, policy_fingerprint
from matrix_caller.plugin import (
    VOICE_TURN_NOTE,
    VOICE_TURN_NOTE_BRIEFING,
    VOICE_TURN_NOTE_GREETING_SUFFIX,
    VOICE_TURN_NOTE_SKIPPED,
    VOICE_TURN_NOTE_SKIPPED_BRIEFING,
    CallerPlugin,
)
from matrix_caller.speech.acks import (
    ACK_PHRASES,
    GREETING_PHRASES,
    HOLD_PHRASES,
    RENDER_PHRASES,
    TARGET_ACK_RMS,
    AckClip,
    AckPack,
    GreetingPack,
    load_greeting_pack,
)
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.base import TRANSPORT_RATE
from test_turn_taking import (
    FRAME48_SAMPLES,
    INFO,
    PACK,
    ControlledHandle,
    ControlledTransport,
    FakeClock,
    FakeDigits,
    GrantingVerifier,
    IndexedSynth,
    ScheduledSTT,
    ScriptedBridge,
    _advance,
    _tick,
    _wait_for,
    const_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER = "@owner:example.org"
ROOM = "!dm-greet:example.org"
ROUTE = f"agent:main:matrix:dm:{ROOM}"
ORIGIN = Origin("sess_greet", ROUTE, "matrix")

GREET_TAG_BASE = 0xB000
HOLD_TAG_BASE = 0xC000


def _make_tagged_frame(base: int, clip_idx: int, frame_idx: int) -> bytes:
    return struct.pack("<HH", base + clip_idx, frame_idx) + b"\x03\x00" * (FRAME48_SAMPLES - 2)


def _is_greet_frame(frame: bytes) -> bool:
    if len(frame) < 4:
        return False
    tag = struct.unpack("<H", frame[:2])[0]
    return GREET_TAG_BASE <= tag < HOLD_TAG_BASE


def _is_hold_frame(frame: bytes) -> bool:
    if len(frame) < 4:
        return False
    tag = struct.unpack("<H", frame[:2])[0]
    return tag >= HOLD_TAG_BASE


def _greet_frame_info(frame: bytes) -> tuple[int, int]:
    tag, idx = struct.unpack("<HH", frame[:4])
    return tag - GREET_TAG_BASE, idx


def _hold_frame_info(frame: bytes) -> tuple[int, int]:
    tag, idx = struct.unpack("<HH", frame[:4])
    return tag - HOLD_TAG_BASE, idx


def _make_greeting_pack(
    *,
    greet_count: int = len(GREETING_PHRASES),
    hold_count: int = len(HOLD_PHRASES),
    frames_per_clip: int = 5,
    seed: int = 1,
) -> GreetingPack:
    greet_pack = None
    if greet_count > 0:
        g_clips = tuple(
            AckClip(
                index=i,
                name=f"greet_{i}.wav",
                pcm=b"".join(_make_tagged_frame(GREET_TAG_BASE, i, f) for f in range(frames_per_clip)),
                rate=TRANSPORT_RATE,
                phrase=GREETING_PHRASES[i][1] if i < len(GREETING_PHRASES) else "",
            )
            for i in range(greet_count)
        )
        greet_pack = AckPack(g_clips, rng=random.Random(seed))
    hold_pack = None
    if hold_count > 0:
        h_clips = tuple(
            AckClip(
                index=i,
                name=f"hold_{i}.wav",
                pcm=b"".join(_make_tagged_frame(HOLD_TAG_BASE, i, f) for f in range(frames_per_clip)),
                rate=TRANSPORT_RATE,
                phrase=HOLD_PHRASES[i][1] if i < len(HOLD_PHRASES) else "",
            )
            for i in range(hold_count)
        )
        hold_pack = AckPack(h_clips, rng=random.Random(seed))
    return GreetingPack(greetings=greet_pack, holds=hold_pack)


def _sine(freq: float, rate: int, seconds: float, amp: int) -> bytes:
    n = int(rate * seconds)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def _make_settings(
    *,
    greetings: dict[str, Any] | None = None,
    acks: dict[str, Any] | None = None,
    turns: dict[str, Any] | None = None,
    handoff: dict[str, Any] | None = None,
    auth: dict[str, Any] | None = None,
    max_call_s: float = 60.0,
):
    raw: dict[str, Any] = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM, "rtc_mode": "sticky"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "eligible_rooms": [{"room_id": ROOM, "enabled": True}],
        "ring": {"enabled": True, "inbound": True},
        "auth": auth or {"verifier": "none"},
    }
    speech: dict[str, Any] = {}
    if greetings is not None:
        speech["greetings"] = greetings
    if acks is not None:
        speech["acks"] = acks
    if turns is not None:
        speech["turns"] = turns
    if speech:
        raw["speech"] = speech
    if handoff is not None:
        raw["handoff"] = handoff
    loaded = load_settings(raw)
    return dataclasses.replace(loaded, limits=Limits(ring_timeout_s=5.0, max_call_s=max_call_s, reply_timeout_s=5.0))


def _create_record(
    store: CallStore,
    settings,
    *,
    direction: str = "inbound",
    now: float = 1000.0,
    result_summary: str | None = None,
    opening_message: str | None = None,
):
    if direction == "inbound":
        fp = policy_fingerprint(settings, settings.eligible_rooms[0], settings.recipients["owner"])
        rec = store.create_inbound_call(
            ORIGIN,
            recipient="owner",
            target_room_id=ROOM,
            origin_room_id=ROOM,
            room_policy_fingerprint=fp,
            now=now,
            ring_settings=settings.ring,
        )
        if result_summary is not None or opening_message is not None:
            with store._tx() as db:
                db.execute(
                    "UPDATE calls SET result_summary = ?, opening_message = ? WHERE call_id = ?",
                    (result_summary, opening_message, rec.call_id),
                )
            rec = store.get(rec.call_id)
            assert rec is not None
        return rec
    room_id, fp = bound_origin(settings, ROUTE, "matrix", settings.recipients["owner"])
    rec = store.create_call(
        ORIGIN,
        recipient="owner",
        reason=f"greet-test-{direction}",
        now=now,
        result_summary=result_summary,
        opening_message=opening_message,
        target_room_id=room_id,
        origin_room_id=room_id,
        room_policy_fingerprint=fp,
        direction=direction,
        ring_settings=settings.ring if direction == "ring" else None,
    )
    store.transition(rec.call_id, "dialing", now=now)
    claimed = store.get(rec.call_id)
    assert claimed is not None
    return claimed


class _DenyingVerifier:
    name = "denying"
    demo = False

    async def verify(self, ctx: Any):
        return None


class _FakeRenderTTS:
    def __init__(self, *, sample_rate: int = 16000, amp: int = 700) -> None:
        self.sample_rate = sample_rate
        self.amp = amp
        self.texts: list[str] = []

    async def synthesize(self, text: str):
        self.texts.append(text)
        tone = _sine(420 + 15 * len(self.texts), self.sample_rate, 0.25, amp=self.amp)
        pad = b"\x00\x00" * (self.sample_rate // 5)
        yield pad + tone + pad


@pytest.fixture
def keep_umask():
    previous = os.umask(0o022)
    os.umask(previous)
    yield
    os.umask(previous)


# ── 1. Config validation and manifest parity ─────────────────────────────────────────────────────


def test_greetings_config_validation_and_manifest_parity():
    defaults = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
    })
    assert defaults.greetings == GreetingSettings(enabled=False)
    assert dict(defaults.speech) == {}

    enabled = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {"provider": "local", "greetings": {"enabled": True}},
    })
    assert enabled.greetings == GreetingSettings(enabled=True)
    assert dict(enabled.speech) == {"provider": "local"}

    disabled = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {"greetings": {"enabled": False}},
    })
    assert disabled.greetings == GreetingSettings(enabled=False)

    bad_cases: list[Any] = [
        "yes",
        [],
        True,
        123,
        {"unknown": True},
        {"dir": "speech/acks"},
        {"enabled": "true"},
        {"enabled": "false"},
        {"enabled": 1},
        {"enabled": 0},
        {"enabled": None},
        {"enabled": []},
    ]
    for bad in bad_cases:
        with pytest.raises(ConfigError):
            load_settings({
                "recipients": {"owner": {"matrix_user_id": OWNER}},
                "default_recipient": "owner",
                "transport": "loopback",
                "speech": {"greetings": bad},
            })

    root_yaml = (REPO_ROOT / "plugin.yaml").read_text(encoding="utf-8")
    pkg_yaml = (REPO_ROOT / "matrix_caller" / "plugin.yaml").read_text(encoding="utf-8")
    assert root_yaml == pkg_yaml
    assert "speech.greetings" in root_yaml


# ── 2. Owner-started call: instant greeting clip, no opener, normal first turn & system note ─────


async def test_owner_inbound_call_plays_greeting_clip_skips_opener_and_handles_first_turn(tmp_path, caplog):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=12, chunk_frames=6)
    seen_notes: list[Any] = []

    def responder(kw: dict[str, Any]) -> str:
        with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
            seen_notes.append(plugin.pre_llm_call(session_id=ORIGIN.session_id))
        return "It is twenty two degrees."

    bridge = ScriptedBridge(responder)
    pack = _make_greeting_pack(frames_per_clip=5, seed=3)
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=pack,
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(controller._run_call(rec))
        await _wait_for(lambda: rec.call_id in controller._live and controller._live[rec.call_id].phase == "post")
        call = controller._live[rec.call_id]
        await _wait_for(lambda: any(_is_greet_frame(f) for f in handle.sent) and not call.speaking)

        # Greeting clip played; zero open_ submission, zero replies, zero history, nothing posted.
        greet_frames = [f for f in handle.sent if _is_greet_frame(f)]
        assert len(greet_frames) == 5
        clip_ids = {_greet_frame_info(f)[0] for f in greet_frames}
        assert len(clip_ids) == 1
        assert [_greet_frame_info(f)[1] for f in greet_frames] == list(range(5))
        assert bridge.submissions == []
        assert store.replies(rec.call_id) == []
        assert call.history == []
        assert call.turns == 0

        # Owner speaks first turn -> handled normally.
        stt.schedule_final(clock.now, "what is the weather")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await _wait_for(lambda: "It is twenty two degrees." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert store.get(rec.call_id).status == "completed"
    sub_ids = [s["submission_id"] for s in bridge.submissions]
    assert not any(sid.startswith("open_") for sid in sub_ids)
    assert [sid.split("_")[0] for sid in sub_ids] == ["utt", "summary"]
    assert call.turns == 1
    assert call.history == ["Caller: what is the weather", "You (heard by caller): It is twenty two degrees."]
    assert seen_notes == [{"context": VOICE_TURN_NOTE + VOICE_TURN_NOTE_GREETING_SUFFIX}]
    assert "don't greet again" in seen_notes[0]["context"].lower()
    assert f"rtc_turns greeting=played clip={next(iter(clip_ids))}" in caplog.text


# ── 3. Owner already talking -> skip greeting clip ───────────────────────────────────────────────


@pytest.mark.parametrize("trigger", ["vad", "final"], ids=["vad_energy", "stt_final"])
async def test_owner_already_talking_skips_greeting_clip(tmp_path, caplog, trigger):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=10, chunk_frames=5)
    bridge = ScriptedBridge(lambda kw: "Your inbox is empty.")
    pack = _make_greeting_pack(frames_per_clip=5, seed=2)
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.06,
        poll_s=0.002,
        greetings=pack,
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(controller._run_call(rec))
        await _wait_for(lambda: rec.call_id in controller._live and controller._live[rec.call_id].phase == "post")
        call = controller._live[rec.call_id]

        if trigger == "vad":
            # Feed speech frames during the post-auth guard; VAD detects speech without feeding STT.
            await handle.feed_frames(const_frame(8000), 6)
        else:
            stt.schedule_final(clock.now, "check my inbox")
            stt.flush(clock.now)

        # Let post-auth guard finish and owner's words arrive.
        await asyncio.sleep(0.08)
        if trigger == "vad":
            stt.schedule_final(clock.now, "check my inbox")
            stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await _wait_for(lambda: "Your inbox is empty." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert not any(_is_greet_frame(f) for f in handle.sent)
    assert not any(s["submission_id"].startswith("open_") for s in bridge.submissions)
    assert "rtc_turns greeting=skipped reason=owner_speaking" in caplog.text
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["check my inbox"]


# ── 4. Post-auth guard (call.open_at) enforced before greeting playback ──────────────────────────


async def test_greeting_waits_for_post_auth_guard_open_at(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    bridge = ScriptedBridge()
    greet_sent_at: list[float] = []

    def on_sent(_count: int, frame: bytes) -> None:
        if _is_greet_frame(frame) and not greet_sent_at:
            greet_sent_at.append(time.monotonic())

    handle.on_sent = on_sent
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=IndexedSynth(),
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.08,
        poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(controller._run_call(rec))
    await _wait_for(lambda: rec.call_id in controller._live and controller._live[rec.call_id].phase == "post")
    call = controller._live[rec.call_id]
    open_at = call.open_at
    await _wait_for(lambda: len(greet_sent_at) == 1 and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert greet_sent_at[0] >= open_at


# ── 5. Ring / rendezvous / news calls -> hold clip then model opener turn ────────────────────────


@pytest.mark.parametrize(
    "direction, result_summary, opening_message",
    [
        ("ring", None, None),
        ("rendezvous", None, None),
        ("inbound", "Nightly backup finished cleanly.", None),
        ("inbound", None, "Your build passed."),
    ],
    ids=["ring", "rendezvous", "inbound_with_result_summary", "inbound_with_opening_message"],
)
async def test_ring_rendezvous_and_news_calls_play_hold_clip_then_opener_turn(
    tmp_path, caplog, direction, result_summary, opening_message
):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(
        store, settings, direction=direction, now=clock(),
        result_summary=result_summary, opening_message=opening_message,
    )
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=10, chunk_frames=5)
    events: list[str] = []
    seen_opener_note: list[Any] = []

    def on_sent(_count: int, frame: bytes) -> None:
        if _is_hold_frame(frame) and "hold" not in events:
            events.append("hold")

    handle.on_sent = on_sent

    class RecordingOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                events.append("open_submit")
                with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
                    seen_opener_note.append(plugin.pre_llm_call(session_id=ORIGIN.session_id))
                return BridgeReply(text="Here is the update.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_" + kw["submission_id"])

    bridge = RecordingOpenerBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=5),
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(controller._run_call(rec))
        await _wait_for(lambda: "Here is the update." in synth.texts and not controller._live[rec.call_id].speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    hold_frames = [f for f in handle.sent if _is_hold_frame(f)]
    assert len(hold_frames) == 5
    assert [_hold_frame_info(f) for f in hold_frames] == [(0, i) for i in range(5)]
    assert not any(_is_greet_frame(f) for f in handle.sent)
    assert events == ["hold", "open_submit"]
    assert "Here is the update." in synth.texts
    assert any(s["submission_id"] == f"open_{rec.call_id}" for s in bridge.submissions)
    # Non-owner-started calls keep normal VOICE_TURN_NOTE without the owner-greeting suffix.
    assert seen_opener_note == [{"context": VOICE_TURN_NOTE}]
    assert "rtc_turns hold=played clip=0" in caplog.text


# ── 6. Unspoken opener (barge-in and hangup) -> marked (not spoken), never as spoken ─────────────


@pytest.mark.parametrize("handoff_enabled", [False, True], ids=["counts_summary", "handoff"])
async def test_unspoken_opener_on_barge_in_marked_not_spoken(tmp_path, caplog, handoff_enabled):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True}, handoff={"enabled": handoff_enabled})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Build done.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=10, chunk_frames=5)
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()
    handoff_messages: list[dict[str, Any]] = []

    class BargeOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Unheard ring opener.", admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            return BridgeReply(text="Checking your email instead.", admission_id="adm_" + kw["submission_id"])

        async def submit_thread_message(self, *, session_id: str, text: str, submission_id: str,
                                        on_target=None) -> BridgeReply:
            if on_target is not None:
                on_target(session_id)
            handoff_messages.append({"session_id": session_id, "text": text, "submission_id": submission_id})
            return BridgeReply(text="", admission_id="adm_" + submission_id)

    bridge = BargeOpenerBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(controller._run_call(rec))
        await asyncio.wait_for(opener_started.wait(), timeout=3.0)
        call = controller._live[rec.call_id]

        # Owner speaks real words while opener is generating.
        stt.schedule_final(clock.now, "wait check my email instead")
        stt.flush(clock.now)
        await _tick(4)
        release_opener.set()
        await _advance(clock, stt, 0.9)
        await _wait_for(lambda: "Checking your email instead." in synth.texts and not call.speaking)

    handle.emit("ended", "remote hangup")
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Unheard ring opener." not in synth.texts
    assert "Checking your email instead." in synth.texts
    replies = store.replies(rec.call_id)
    assert replies[0]["utterance_id"] == f"open_{rec.call_id}"
    assert replies[0]["heard"] == ""
    assert "rtc_turns opener=unspoken reason=barge_in" in caplog.text

    utt = next(s for s in bridge.submissions if s["submission_id"].startswith("utt_"))
    assert "(not spoken)" in utt["voice_context"]

    if handoff_enabled:
        assert len(handoff_messages) == 1
        assert "(not spoken)" in handoff_messages[0]["text"]
    else:
        summary = next(s for s in bridge.submissions if s["submission_id"].startswith("summary_"))
        assert "(not spoken)" in summary["text"]


async def test_unspoken_opener_on_hangup_recorded_and_marked_not_spoken(tmp_path, caplog):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), result_summary="Job finished.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=10, chunk_frames=5)
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()

    class HangupOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Unheard opener on hangup.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_" + kw["submission_id"])

    bridge = HangupOpenerBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(controller._run_call(rec))
        await asyncio.wait_for(opener_started.wait(), timeout=3.0)
        await handle.hangup()
        await _tick(4)
        release_opener.set()
        await asyncio.wait_for(run_task, timeout=5.0)

    assert store.get(rec.call_id).status == "completed"
    assert "Unheard opener on hangup." not in synth.texts
    replies = store.replies(rec.call_id)
    assert len(replies) == 1
    assert replies[0]["utterance_id"] == f"open_{rec.call_id}"
    assert replies[0]["heard"] == ""
    assert "rtc_turns opener=unspoken reason=call_ended" in caplog.text
    summary = next(s for s in bridge.submissions if s["submission_id"].startswith("summary_"))
    assert "Spoken turns: 0" in summary["text"]
    assert "(not spoken)" in summary["text"]


# ── 7. Missing / invalid / partial greeting clips -> fail soft + one warning ─────────────────────


async def test_missing_or_invalid_greeting_clips_fall_back_to_base_with_one_warning(tmp_path, caplog):
    # A) Missing directory -> one warning, owner inbound call falls back to base model opener.
    clock = FakeClock()
    store = CallStore(tmp_path / "missing.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth()
    bridge = ScriptedBridge()
    missing_dir = tmp_path / "no-such-greetings"

    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        controller = CallController(
            store=store,
            settings=settings,
            verifier=GrantingVerifier(),
            transport=ControlledTransport(handle),
            prompts=PACK,
            digit_recognizer_factory=FakeDigits,
            stt_factory=lambda: stt,
            synth=synth,
            info=INFO,
            bridge=bridge,
            clock=clock,
            frame_pacing_s=0.0,
            post_auth_guard_s=0.0,
            poll_s=0.002,
            greetings=missing_dir,
        )
    assert controller._greetings is None
    warnings = [r.getMessage() for r in caplog.records if r.name == "matrix_caller.speech.acks"]
    assert warnings == ["rtc_turns greeting=disabled reason=dir_missing"]

    run_task = asyncio.create_task(controller._run_call(rec))
    await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not controller._live[rec.call_id].speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert any(s["submission_id"] == f"open_{rec.call_id}" for s in bridge.submissions)
    assert store.get(rec.call_id).status == "completed"

    # B) Empty dir and corrupt/too-long WAVs disable cleanly with metadata-only warnings.
    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_greeting_pack(empty_dir) is None
    assert [r.getMessage() for r in caplog.records if r.name == "matrix_caller.speech.acks"] == [
        "rtc_turns greeting=disabled reason=no_clips"
    ]

    bad_dir = tmp_path / "bad-dir"
    bad_dir.mkdir()
    (bad_dir / "greet_0.wav").write_bytes(b"not a wav")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_greeting_pack(bad_dir) is None
    assert "rtc_turns greeting=disabled reason=bad_clip" in caplog.text

    long_dir = tmp_path / "long-dir"
    long_dir.mkdir()
    write_wav(long_dir / "hold_0.wav", _sine(440, 16000, 1.4, amp=3000), 16000)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_greeting_pack(long_dir) is None
    assert "rtc_turns greeting=disabled reason=too_long" in caplog.text

    # C) Partial pack (greet_* present, hold_* missing): logs one hold_disabled warning;
    #    inbound plays greeting, ring falls back to base opener cleanly.
    partial_dir = tmp_path / "greet-only"
    partial_dir.mkdir()
    write_wav(partial_dir / "greet_0.wav", _sine(440, 16000, 0.3, amp=3000), 16000)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        partial_pack = load_greeting_pack(partial_dir)
    assert partial_pack is not None and partial_pack.greetings is not None and partial_pack.holds is None
    assert [r.getMessage() for r in caplog.records if r.name == "matrix_caller.speech.acks"] == [
        "rtc_turns greeting=hold_disabled reason=no_clips"
    ]

    ring_store = CallStore(tmp_path / "partial_ring.db")
    ring_rec = _create_record(ring_store, settings, direction="ring", now=clock())
    ring_handle = ControlledHandle()
    ring_synth = IndexedSynth()
    ring_bridge = ScriptedBridge()
    ring_ctrl = CallController(
        store=ring_store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(ring_handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT,
        synth=ring_synth,
        info=INFO,
        bridge=ring_bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=partial_pack,
    )
    ring_task = asyncio.create_task(ring_ctrl._run_call(ring_rec))
    await _wait_for(lambda: "Hi, it's Hermes." in ring_synth.texts and not ring_ctrl._live[ring_rec.call_id].speaking)
    await ring_handle.hangup()
    await asyncio.wait_for(ring_task, timeout=5.0)
    assert any(s["submission_id"] == f"open_{ring_rec.call_id}" for s in ring_bridge.submissions)


# ── 8. Greetings disabled -> identical to base ───────────────────────────────────────────────────


@pytest.mark.parametrize("direction", ["inbound", "ring"])
async def test_greetings_disabled_is_identical_to_base(tmp_path, direction):
    clock = FakeClock()
    store = CallStore(tmp_path / f"disabled_{direction}.db")
    settings = _make_settings(greetings={"enabled": False})
    rec = _create_record(store, settings, direction=direction, now=clock())
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth()
    seen_notes: list[Any] = []

    class NoteBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
                seen_notes.append(plugin.pre_llm_call(session_id=ORIGIN.session_id))
            return await super().submit(**kw)

    bridge = NoteBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=5),
    )
    assert controller._greetings is None

    run_task = asyncio.create_task(controller._run_call(rec))
    await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not controller._live[rec.call_id].speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert not any(_is_greet_frame(f) or _is_hold_frame(f) for f in handle.sent)
    assert [s["submission_id"].split("_")[0] for s in bridge.submissions] == ["open", "summary"]
    assert seen_notes[0] == {"context": VOICE_TURN_NOTE}
    assert "(not spoken)" not in bridge.submissions[-1]["text"]


# ── 9. render-acks renders ack, greeting, and hold clips in one run ──────────────────────────────


def test_render_acks_creates_greeting_and_hold_clips_with_modes_and_normalisation(
    tmp_path, monkeypatch, capsys, keep_umask
):
    from matrix_caller.speech import espeak_local

    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    binding = service.ProfileBinding(home, home / "plugin-data" / "matrix-caller")
    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "espeak_root": "speech/espeak",
            "acks": {"dir": "speech/acks"},
            "greetings": {"enabled": True},
        },
    })
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: settings)
    fake_tts = _FakeRenderTTS(sample_rate=16000)
    monkeypatch.setattr(espeak_local, "EspeakLocal", lambda root: fake_tts)

    assert service.main(["render-acks", "--local"]) == 0
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
    assert len(lines) == len(RENDER_PHRASES)
    assert fake_tts.texts == [phrase for _, phrase in RENDER_PHRASES]
    for line, (stem, phrase) in zip(lines, RENDER_PHRASES, strict=True):
        assert line.startswith(f"{stem}.wav ") and line.endswith("s")
        assert phrase not in out

    acks_dir = home / "speech" / "acks"
    assert stat.S_IMODE(acks_dir.stat().st_mode) == 0o700
    for stem, _ in RENDER_PHRASES:
        wav_path = acks_dir / f"{stem}.wav"
        assert stat.S_IMODE(wav_path.stat().st_mode) == 0o600
        pcm, rate = read_wav(wav_path)
        assert rate == 16000
        assert rms(pcm) == pytest.approx(TARGET_ACK_RMS, rel=0.1)

    ack_pack = AckPack.load(acks_dir)
    greet_pack = GreetingPack.load(acks_dir)
    assert len(ack_pack) == len(ACK_PHRASES)
    assert greet_pack.greetings is not None and len(greet_pack.greetings) == len(GREETING_PHRASES)
    assert greet_pack.holds is not None and len(greet_pack.holds) == len(HOLD_PHRASES)


# ── 10. Auth failure -> no greeting or hold clip played ──────────────────────────────────────────


@pytest.mark.parametrize("direction", ["inbound", "ring"])
async def test_auth_failure_plays_no_greeting_or_hold_clip(tmp_path, direction):
    clock = FakeClock()
    store = CallStore(tmp_path / f"auth_fail_{direction}.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction=direction, now=clock())
    handle = ControlledHandle()
    bridge = ScriptedBridge()
    stt_created = 0

    def forbid_stt():
        nonlocal stt_created
        stt_created += 1
        raise AssertionError("STT must not open on auth failure")

    controller = CallController(
        store=store,
        settings=settings,
        verifier=_DenyingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=forbid_stt,
        synth=IndexedSynth(),
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=5),
    )

    await controller._run_call(rec)

    assert store.get(rec.call_id).status == "auth_failed"
    assert stt_created == 0
    assert bridge.submissions == []
    assert not any(_is_greet_frame(f) or _is_hold_frame(f) for f in handle.sent)


# ── 11. Owner-skip + greetings ON -> verified clip, greeting clip, no opener, truthful note ──────


async def test_owner_skip_with_greetings_enabled_plays_verified_then_greeting_no_opener(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "skip_greet.db")
    settings = _make_settings(
        greetings={"enabled": True},
        handoff={"enabled": True},
        auth={
            "verifier": "mental_math",
            "mode": "env",
            "inputs": {"a": 4},
            "answer_digits": [4, 4],
            "max_attempts": 1,
            "skip_for_owner_calls": True,
        },
    )
    rec = _create_record(store, settings, direction="inbound", now=clock())
    plugin = CallerPlugin(SimpleNamespace(), settings, None, lambda: store)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    seen_notes: list[Any] = []

    def responder(kw: dict[str, Any]) -> str:
        with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
            seen_notes.append(plugin.pre_llm_call(session_id=ORIGIN.session_id))
        return "Noted, I will run it after the call."

    bridge = ScriptedBridge(responder)
    controller = CallController(
        store=store,
        settings=settings,
        verifier=_DenyingVerifier(),  # must not be called when owner-skip applies
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=synth,
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )

    run_task = asyncio.create_task(controller._run_call(rec))
    await _wait_for(lambda: rec.call_id in controller._live and any(_is_greet_frame(f) for f in handle.sent)
                    and not controller._live[rec.call_id].speaking)
    call = controller._live[rec.call_id]
    assert call.auth_skipped is True
    assert bridge.submissions == []

    stt.schedule_final(clock.now, "deploy the fix")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await _wait_for(lambda: "Noted, I will run it after the call." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert not any(s["submission_id"].startswith("open_") for s in bridge.submissions)
    assert seen_notes == [{"context": VOICE_TURN_NOTE_SKIPPED_BRIEFING + VOICE_TURN_NOTE_GREETING_SUFFIX}]
    assert "authenticated" not in seen_notes[0]["context"].lower()
    # Ring call with handoff enabled keeps VOICE_TURN_NOTE_BRIEFING without greeting suffix.
    ring_rec = _create_record(store, settings, direction="ring", now=clock() + 10.0)
    store.transition(ring_rec.call_id, "ringing", now=clock() + 10.0)
    store.transition(ring_rec.call_id, "authenticating", now=clock() + 10.0)
    store.transition(ring_rec.call_id, "active", now=clock() + 10.0)
    with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
        ring_note = plugin.pre_llm_call(session_id=ORIGIN.session_id)
    assert ring_note == {"context": VOICE_TURN_NOTE_BRIEFING}


# ── 12. Speech-start echo classification & tolerant leading-phrase stripping ─────────────────


def _single_greeting_pack(phrase: str, *, clip_idx: int = 1, frames_per_clip: int = 5) -> GreetingPack:
    clip = AckClip(
        index=clip_idx,
        name=f"greet_{clip_idx}.wav",
        pcm=b"".join(_make_tagged_frame(GREET_TAG_BASE, clip_idx, f) for f in range(frames_per_clip)),
        rate=TRANSPORT_RATE,
        phrase=phrase,
    )
    return GreetingPack(greetings=AckPack((clip,)), holds=None)


def test_m1_strip_leading_clip_phrase_handles_variants():
    assert _strip_leading_clip_phrase("What's up? Can you check my calendar?", "What's up?") == (
        True, "Can you check my calendar?"
    )
    assert _strip_leading_clip_phrase("whats up, check status", "What's up?") == (True, "check status")
    assert _strip_leading_clip_phrase("What is up?", "What's up?") == (True, "")
    assert _strip_leading_clip_phrase("Hey, 1 sec.", "Hey, one sec.") == (True, "")
    assert _strip_leading_clip_phrase("Hey 1 second, check my email", "Hey, one sec.") == (True, "check my email")
    assert _strip_leading_clip_phrase("I am listening.", "I'm listening.") == (True, "")
    assert _strip_leading_clip_phrase("I am listening, tell me the weather", "I'm listening.") == (
        True, "tell me the weather"
    )
    assert _strip_leading_clip_phrase("Go ahead.", "Go ahead.") == (True, "")
    assert _strip_leading_clip_phrase("Check my calendar", "What's up?") == (False, "Check my calendar")


async def test_m1_greeting_echo_quick_reply_late_transcript_variants_and_genuine_post_clip(tmp_path):
    # Case A: Quick reply joined to echo ("What's up? Can you check my calendar?") whose speech started
    # during the clip -> strips leading echo, submits only "Can you check my calendar?".
    clock = FakeClock()
    store = CallStore(tmp_path / "m1_quick.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    bridge = ScriptedBridge(lambda kw: "Your calendar is clear.")
    mid_clip = asyncio.Event()
    release_clip = asyncio.Event()

    async def pause_mid(count: int, frame: bytes) -> None:
        if _is_greet_frame(frame) and not mid_clip.is_set():
            mid_clip.set()
            await release_clip.wait()

    handle.on_sent = pause_mid
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(mid_clip.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]
    # Echo energy starts while the greeting clip is playing.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    release_clip.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)

    # Combined echo + quick reply finalises 1.0 s later.
    clock.advance(1.0)
    stt.schedule_final(clock.now, "What's up? Can you check my calendar?")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Your calendar is clear." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == [
        "Can you check my calendar?"
    ]

    # Case B: Late transcript (> 1.5 s after clip ended) + different wording ("I am listening.") whose
    # speech started during the clip (or within 300 ms tail) -> dropped cleanly!
    clock_b = FakeClock()
    store_b = CallStore(tmp_path / "m1_late.db")
    rec_b = _create_record(store_b, settings, direction="inbound", now=clock_b())
    handle_b = ControlledHandle()
    stt_b = ScheduledSTT()
    synth_b = IndexedSynth(frame_count=8, chunk_frames=4)
    bridge_b = ScriptedBridge(lambda kw: "Sunny today.")
    ctrl_b = CallController(
        store=store_b, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_b), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_b, synth=synth_b, info=INFO, bridge=bridge_b, clock=clock_b,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("I'm listening.", clip_idx=2),
    )
    run_task_b = asyncio.create_task(ctrl_b._run_call(rec_b))
    await _wait_for(lambda: rec_b.call_id in ctrl_b._live and any(_is_greet_frame(f) for f in handle_b.sent)
                    and not ctrl_b._live[rec_b.call_id].speaking)
    call_b = ctrl_b._live[rec_b.call_id]
    # Echo speech starts 150 ms into the 300 ms tail after clip end.
    clock_b.advance(0.15)
    await handle_b.feed_frames(const_frame(400), 1)
    await _tick(2)
    # Transcript arrives 2.5 s after clip ended (> old 1.5 s window) with contraction expanded.
    clock_b.advance(2.35)
    stt_b.schedule_final(clock_b.now, "I am listening.")
    stt_b.flush(clock_b.now)
    await _advance(clock_b, stt_b, 0.9)
    assert bridge_b.submissions == []  # completely dropped, never submitted!

    # Now owner speaks a real question later -> handled normally.
    clock_b.advance(1.0)
    await handle_b.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt_b.schedule_final(clock_b.now, "how is the weather")
    stt_b.flush(clock_b.now)
    await _advance(clock_b, stt_b, 0.9)
    await _wait_for(lambda: "Sunny today." in synth_b.texts and not call_b.speaking)
    await handle_b.hangup()
    await asyncio.wait_for(run_task_b, timeout=5.0)
    assert [s["text"] for s in bridge_b.submissions if s["submission_id"].startswith("utt_")] == [
        "how is the weather"
    ]

    # Case C: Owner genuinely answers "What's up?" AFTER the clip + 300 ms tail -> NEVER dropped!
    clock_c = FakeClock()
    store_c = CallStore(tmp_path / "m1_genuine.db")
    rec_c = _create_record(store_c, settings, direction="inbound", now=clock_c())
    handle_c = ControlledHandle()
    stt_c = ScheduledSTT()
    synth_c = IndexedSynth(frame_count=8, chunk_frames=4)
    bridge_c = ScriptedBridge(lambda kw: "Not much, how can I help?")
    ctrl_c = CallController(
        store=store_c, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_c), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_c, synth=synth_c, info=INFO, bridge=bridge_c, clock=clock_c,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_task_c = asyncio.create_task(ctrl_c._run_call(rec_c))
    await _wait_for(lambda: rec_c.call_id in ctrl_c._live and any(_is_greet_frame(f) for f in handle_c.sent)
                    and not ctrl_c._live[rec_c.call_id].speaking)
    call_c = ctrl_c._live[rec_c.call_id]
    # Wait past the 300 ms echo tail (e.g. 0.5 s after clip ends), then owner genuinely says "What's up?".
    clock_c.advance(0.5)
    await handle_c.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt_c.schedule_final(clock_c.now + 0.9, "What's up?")
    await _advance(clock_c, stt_c, 1.8)
    await _wait_for(lambda: "Not much, how can I help?" in synth_c.texts and not call_c.speaking)
    await handle_c.hangup()
    await asyncio.wait_for(run_task_c, timeout=5.0)
    assert [s["text"] for s in bridge_c.submissions if s["submission_id"].startswith("utt_")] == ["What's up?"]


async def test_m1_hold_clip_echo_variant_late_and_joined_reply(tmp_path):
    # Hold clip "Hey, one sec." echoes as late "Hey, 1 sec" while opener is generating -> dropped,
    # opener is NOT dropped and speaks normally!
    clock = FakeClock()
    store = CallStore(tmp_path / "m1_hold.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Build done.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()
    mid_hold = asyncio.Event()
    release_hold = asyncio.Event()

    async def on_sent(_count: int, frame: bytes) -> None:
        if _is_hold_frame(frame) and not mid_hold.is_set():
            mid_hold.set()
            await release_hold.wait()

    handle.on_sent = on_sent

    class SlowRingBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Your build succeeded.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_" + kw["submission_id"])

    bridge = SlowRingBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(mid_hold.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]
    # Echo starts during hold clip.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    release_hold.set()
    handle.on_sent = None
    await asyncio.wait_for(opener_started.wait(), timeout=3.0)

    # Late transcript "Hey, 1 sec" arrives 2.2 s later while opener is generating.
    clock.advance(2.2)
    stt.schedule_final(clock.now, "Hey, 1 sec")
    stt.flush(clock.now)
    await _tick(4)
    release_opener.set()
    await _wait_for(lambda: "Your build succeeded." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Your build succeeded." in synth.texts
    assert not any(s["submission_id"].startswith("utt_") for s in bridge.submissions)


# ── 13. Ack-only reply ("Okay.") after hold clip does not drop opener ────────────────────────


async def test_m2_okay_after_hold_clip_keeps_opener_and_is_not_submitted(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "m2_okay.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Deploy finished.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()

    class SlowBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Your deploy finished cleanly.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_" + kw["submission_id"])

    bridge = SlowBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(opener_started.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]

    # Owner replies "Okay." to "Hey, one sec." while Hermes generates the opener.
    clock.advance(0.6)
    stt.schedule_final(clock.now, "Okay.")
    stt.flush(clock.now)
    await _tick(4)
    release_opener.set()
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Your deploy finished cleanly." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Your deploy finished cleanly." in synth.texts
    assert not any(s["submission_id"].startswith("utt_") for s in bridge.submissions)
    assert "(not spoken)" not in bridge.submissions[-1]["text"]


# ── 14. Greeting note absent on fallback and absent on post-call summary ────────────────


async def test_m3_l7_greeting_note_absent_on_fallback_and_summary(tmp_path):
    # A) Missing clips fallback on owner-started call -> pre_llm_call must NOT include greeting suffix.
    clock = FakeClock()
    store_fb = CallStore(tmp_path / "m3_fb.db")
    settings = _make_settings(greetings={"enabled": True})
    rec_fb = _create_record(store_fb, settings, direction="inbound", now=clock())
    plugin_fb = CallerPlugin(SimpleNamespace(), settings, None, lambda: store_fb)
    handle_fb = ControlledHandle()
    stt_fb = ScheduledSTT()
    synth_fb = IndexedSynth(frame_count=6, chunk_frames=3)
    fb_notes: list[tuple[str, Any]] = []

    class ObservingNoteBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
                fb_notes.append((kw["submission_id"], plugin_fb.pre_llm_call(session_id=ORIGIN.session_id)))
            return await super().submit(**kw)

    ctrl_fb = CallController(
        store=store_fb, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_fb), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_fb, synth=synth_fb, info=INFO, bridge=ObservingNoteBridge(), clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=tmp_path / "missing-clips",
    )
    run_fb = asyncio.create_task(ctrl_fb._run_call(rec_fb))
    await _wait_for(lambda: "Hi, it's Hermes." in synth_fb.texts and not ctrl_fb._live[rec_fb.call_id].speaking)
    await handle_fb.hangup()
    await asyncio.wait_for(run_fb, timeout=5.0)
    for sub_id, note in fb_notes:
        assert note == {"context": VOICE_TURN_NOTE}, (sub_id, note)
        assert VOICE_TURN_NOTE_GREETING_SUFFIX not in note["context"]

    # B) Greeting clip played -> in-call utt_ gets greeting suffix, post-call summary_ does NOT .
    store_ok = CallStore(tmp_path / "m3_ok.db")
    rec_ok = _create_record(store_ok, settings, direction="inbound", now=clock())
    plugin_ok = CallerPlugin(SimpleNamespace(), settings, None, lambda: store_ok)
    handle_ok = ControlledHandle()
    stt_ok = ScheduledSTT()
    synth_ok = IndexedSynth(frame_count=6, chunk_frames=3)
    ok_notes: dict[str, Any] = {}

    class OkNoteBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            with patch("matrix_caller.plugin._route_key", return_value=ROUTE):
                ok_notes[kw["submission_id"].split("_")[0]] = plugin_ok.pre_llm_call(session_id=ORIGIN.session_id)
            return await super().submit(**kw)

    ctrl_ok = CallController(
        store=store_ok, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_ok), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_ok, synth=synth_ok, info=INFO, bridge=OkNoteBridge(lambda kw: "Done."), clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_ok = asyncio.create_task(ctrl_ok._run_call(rec_ok))
    await _wait_for(lambda: rec_ok.call_id in ctrl_ok._live and any(_is_greet_frame(f) for f in handle_ok.sent)
                    and not ctrl_ok._live[rec_ok.call_id].speaking)
    call_ok = ctrl_ok._live[rec_ok.call_id]
    stt_ok.schedule_final(clock.now, "check status")
    stt_ok.flush(clock.now)
    await _advance(clock, stt_ok, 0.8)
    await _wait_for(lambda: "Done." in synth_ok.texts and not call_ok.speaking)
    await handle_ok.hangup()
    await asyncio.wait_for(run_ok, timeout=5.0)

    assert ok_notes["utt"] == {"context": VOICE_TURN_NOTE + VOICE_TURN_NOTE_GREETING_SUFFIX}
    assert ok_notes["summary"] == {"context": VOICE_TURN_NOTE}
    assert VOICE_TURN_NOTE_GREETING_SUFFIX not in ok_notes["summary"]["context"]


# ── 15. VAD runs during post-auth guard (no STT feed) so speech skips greeting ───────────────


async def test_m4_speech_during_post_auth_guard_skips_clip_without_feeding_stt(tmp_path, caplog):
    clock = FakeClock()
    store = CallStore(tmp_path / "m4_guard.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    bridge = ScriptedBridge(lambda kw: "Checking that now.")
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.12, poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=5),
    )

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_task = asyncio.create_task(ctrl._run_call(rec))
        await _wait_for(lambda: rec.call_id in ctrl._live and ctrl._live[rec.call_id].phase == "post")
        call = ctrl._live[rec.call_id]

        # Feed loud speech frames strictly BEFORE call.open_at (inside the post-auth guard).
        assert time.monotonic() < call.open_at
        await handle.feed_frames(const_frame(8000), 6)  # 120 ms of loud speech during guard
        await _tick(3)
        assert time.monotonic() < call.open_at
        # Zero frames reached STT during the guard!
        assert stt.fed_frames == 0
        assert call.vad is not None and call.vad.speech_ms >= 100.0

        # Wait past call.open_at: greeting clip must be skipped!
        while time.monotonic() < call.open_at + 0.03:
            await asyncio.sleep(0.005)
        await _tick(4)
        assert not any(_is_greet_frame(f) for f in handle.sent)

        # Speech after open_at reaches STT normally and is not lost.
        await handle.feed_frames(const_frame(8000), 2)
        await _tick(3)
        assert stt.fed_frames == 2
        stt.schedule_final(clock.now, "check my servers")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await _wait_for(lambda: "Checking that now." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert not any(_is_greet_frame(f) for f in handle.sent)
    assert "rtc_turns greeting=skipped reason=owner_speaking" in caplog.text
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["check my servers"]


# ── 16. unspoken_opener cleared on report, scoped to opener only, unset if resumed ───────────


async def test_l1_unspoken_opener_scoped_cleared_on_report_and_unset_on_resume(tmp_path):
    # A) Opener dropped -> utt_1 voice_context mentions opening message; later utt_2 dropped ->
    #    utt_3 voice_context does NOT misdescribe it as the opening message; after summary, cleared.
    clock = FakeClock()
    store = CallStore(tmp_path / "l1_scope.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Update ready.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    open_started, release_open = asyncio.Event(), asyncio.Event()
    t2_started, release_t2 = asyncio.Event(), asyncio.Event()

    class MultiDropBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            sid = kw["submission_id"]
            if sid.startswith("open_"):
                open_started.set()
                await release_open.wait()
                return BridgeReply(text="Unheard opener.", admission_id="adm_open")
            if sid.startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            if kw["text"] == "check the weather":
                t2_started.set()
                await release_t2.wait()
                return BridgeReply(text="Stale weather.", admission_id="adm_t2")
            return BridgeReply(text=f"Answered: {kw['text']}", admission_id="adm_" + sid)

    bridge = MultiDropBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(open_started.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]

    # Drop opener via barge-in.
    stt.schedule_final(clock.now, "first question")
    stt.flush(clock.now)
    await _tick(4)
    release_open.set()
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Answered: first question" in synth.texts and not call.speaking)

    # Now drop a LATER turn (utt_2) via generation hold.
    stt.schedule_final(clock.now, "check the weather")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(t2_started.wait(), timeout=3.0)
    stt.schedule_final(clock.now + 0.1, "in Lisbon")
    await _advance(clock, stt, 0.2)
    release_t2.set()
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Answered: check the weather in Lisbon" in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    utts = [s for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert "call opening message" in utts[0]["voice_context"]
    assert "call opening message" not in utts[2]["voice_context"]
    assert "previous reply was not spoken" in utts[2]["voice_context"].lower()
    # Summary reported it, then cleared call.unspoken_opener.
    assert "(not spoken)" in bridge.submissions[-1]["text"]
    assert call.unspoken_opener is False

    # B) Opener cut at char 0 by unconfirmed partial and then resumed -> unspoken_opener unset!
    clock_b = FakeClock()
    store_b = CallStore(tmp_path / "l1_resume.db")
    rec_b = _create_record(store_b, settings, direction="ring", now=clock_b(), opening_message="Build done.")
    handle_b = ControlledHandle()
    stt_b = ScheduledSTT()
    synth_b = IndexedSynth(frame_count=10, chunk_frames=5)
    opener_cut = asyncio.Event()
    release_cut = asyncio.Event()

    class FastOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                return BridgeReply(text="Your nightly build finished cleanly.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge_b = FastOpenerBridge()
    ctrl_b = CallController(
        store=store_b, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_b), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_b, synth=synth_b, info=INFO, bridge=bridge_b, clock=clock_b,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )

    # Pause right after hold clip finishes so we can trigger partial-cut at char 0 of opener.
    orig_prepare = ctrl_b._synth.prepare

    async def intercept_prepare(text: str):
        verdict, chunks = await orig_prepare(text)
        if text == "Your nightly build finished cleanly." and not opener_cut.is_set():
            async def paused_chunks():
                opener_cut.set()
                await release_cut.wait()
                async for c in chunks:
                    yield c
            return verdict, paused_chunks()
        return verdict, chunks

    ctrl_b._synth.prepare = intercept_prepare  # type: ignore[method-assign]
    run_b = asyncio.create_task(ctrl_b._run_call(rec_b))
    await asyncio.wait_for(opener_cut.wait(), timeout=3.0)
    call_b = ctrl_b._live[rec_b.call_id]

    # Confirm 2-word partial BEFORE frame 0 is sent -> opener cut at spoken == 0!
    await handle_b.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt_b.schedule_partial(clock_b.now, "wait hold on")
    stt_b.flush(clock_b.now)
    await _tick(4)
    release_cut.set()
    await _wait_for(lambda: not call_b.speaking and call_b.unspoken_opener is True)

    # No final arrives for 3.2 s -> _resume_after_partial_cut speaks the opener and clears unspoken_opener!
    await _advance(clock_b, stt_b, 3.2)
    await _wait_for(lambda: call_b.unspoken_opener is False and not call_b.speaking)
    await handle_b.hangup()
    await asyncio.wait_for(run_b, timeout=5.0)
    assert "(not spoken)" not in bridge_b.submissions[-1]["text"]


# ── 17. Actual unspoken opener reasons (error, no_audio, deadline; not BridgeRefused) ───


async def test_l3_l4_unspoken_opener_reasons_error_no_audio_deadline_and_refused(tmp_path, caplog):
    settings = _make_settings(greetings={"enabled": True})

    # A) BridgeUnconfirmed (timeout / connection error) -> reason=error, not "caller spoke first".
    clock_e = FakeClock()
    store_e = CallStore(tmp_path / "l3_err.db")
    rec_e = _create_record(store_e, settings, direction="ring", now=clock_e(), opening_message="Alert.")
    handle_e = ControlledHandle()

    class UnconfirmedOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                raise BridgeUnconfirmed("owner turn did not complete in time")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge_e = UnconfirmedOpenerBridge()
    ctrl_e = CallController(
        store=store_e, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_e), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(frame_count=4, chunk_frames=4), info=INFO,
        bridge=bridge_e, clock=clock_e, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await ctrl_e._run_call(rec_e)
    assert "rtc_turns opener=unspoken reason=error" in caplog.text
    summary_e = next(s for s in bridge_e.submissions if s["submission_id"].startswith("summary_"))
    assert "(not spoken)" in summary_e["text"]
    assert "timeout or error" in summary_e["text"]
    assert "caller spoke first" not in summary_e["text"]

    # B) Empty synth audio (0 frames) -> reason=no_audio, not "caller spoke first".
    class EmptyAudioSynth:
        sample_rate = TRANSPORT_RATE

        async def synthesize(self, text: str):
            if False:
                yield b""

    clock_n = FakeClock()
    store_n = CallStore(tmp_path / "l4_no_audio.db")
    rec_n = _create_record(store_n, settings, direction="ring", now=clock_n(), opening_message="Alert.")
    handle_n = ControlledHandle()
    bridge_n = ScriptedBridge()
    ctrl_n = CallController(
        store=store_n, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_n), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=EmptyAudioSynth(), info=INFO,
        bridge=bridge_n, clock=clock_n, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_n = asyncio.create_task(ctrl_n._run_call(rec_n))
        await _wait_for(lambda: any(s["submission_id"].startswith("open_") for s in bridge_n.submissions)
                        and len(store_n.replies(rec_n.call_id)) == 1)
        await handle_n.hangup()
        await asyncio.wait_for(run_n, timeout=5.0)
    assert "rtc_turns opener=unspoken reason=no_audio" in caplog.text
    summary_n = next(s for s in bridge_n.submissions if s["submission_id"].startswith("summary_"))
    assert "(not spoken)" in summary_n["text"]
    assert "no audio" in summary_n["text"]
    assert "caller spoke first" not in summary_n["text"]

    # C) Call deadline passed while opener generating -> reason=deadline, not "caller spoke first".
    clock_d = FakeClock()
    store_d = CallStore(tmp_path / "l4_deadline.db")
    settings_short = _make_settings(greetings={"enabled": True}, max_call_s=5.0)
    rec_d = _create_record(store_d, settings_short, direction="ring", now=clock_d(), opening_message="Alert.")
    handle_d = ControlledHandle()
    open_d_started, release_d = asyncio.Event(), asyncio.Event()

    class DeadlineBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                open_d_started.set()
                await release_d.wait()
                return BridgeReply(text="Late opener.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge_d = DeadlineBridge()
    ctrl_d = CallController(
        store=store_d, settings=settings_short, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_d), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(), info=INFO,
        bridge=bridge_d, clock=clock_d, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        run_d = asyncio.create_task(ctrl_d._run_call(rec_d))
        await asyncio.wait_for(open_d_started.wait(), timeout=3.0)
        clock_d.advance(6.0)  # past max_call_s=5.0
        release_d.set()
        await asyncio.wait_for(run_d, timeout=5.0)
    assert "rtc_turns opener=unspoken reason=deadline" in caplog.text
    summary_d = next(s for s in bridge_d.submissions if s["submission_id"].startswith("summary_"))
    assert "(not spoken)" in summary_d["text"]
    assert "maximum duration" in summary_d["text"]
    assert "caller spoke first" not in summary_d["text"]

    # D) BridgeRefused (nothing committed by Hermes) -> NOT marked as unspoken.
    clock_r = FakeClock()
    store_r = CallStore(tmp_path / "l3_refused.db")
    rec_r = _create_record(store_r, settings, direction="ring", now=clock_r())
    handle_r = ControlledHandle()

    class RefusedOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                raise BridgeRefused("queue_full")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge_r = RefusedOpenerBridge()
    ctrl_r = CallController(
        store=store_r, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_r), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(frame_count=4, chunk_frames=4), info=INFO,
        bridge=bridge_r, clock=clock_r, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    await ctrl_r._run_call(rec_r)
    summary_r = next(s for s in bridge_r.submissions if s["submission_id"].startswith("summary_"))
    assert "(not spoken)" not in summary_r["text"]


# ── 18. render-acks missing-only default, partial failure isolation, > 1.2s retry/refuse ──


def test_l5_l6_render_acks_missing_only_per_phrase_failure_and_over_1_2s_retry_refuse(
    tmp_path, monkeypatch, capsys, caplog, keep_umask
):
    from matrix_caller.speech import espeak_local

    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    acks_dir = home / "speech" / "acks"
    acks_dir.mkdir(parents=True)
    binding = service.ProfileBinding(home, home / "plugin-data" / "matrix-caller")
    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {"espeak_root": "speech/espeak", "acks": {"dir": "speech/acks"}},
    })
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: settings)

    # Pre-populate existing ack_0..ack_5 clips (simulating an existing install upgrading to greetings).
    existing_pcm = _sine(300, 16000, 0.25, amp=3000)
    for stem, _ in ACK_PHRASES:
        write_wav(acks_dir / f"{stem}.wav", existing_pcm, 16000)
    orig_bytes = (acks_dir / "ack_0.wav").read_bytes()

    # default run (no --force) renders ONLY missing greet_* and hold_* clips, never touches ack_*.
    tts_missing = _FakeRenderTTS(sample_rate=16000)
    monkeypatch.setattr(espeak_local, "EspeakLocal", lambda root: tts_missing)
    assert service.main(["render-acks", "--local"]) == 0
    out = capsys.readouterr().out
    expected_new = GREETING_PHRASES + HOLD_PHRASES
    assert tts_missing.texts == [phrase for _, phrase in expected_new]
    assert (acks_dir / "ack_0.wav").read_bytes() == orig_bytes
    for stem, _ in expected_new:
        assert f"{stem}.wav " in out

    #  + with --force:
    # - greet_1 fails synthesis -> reported FAILED (synth_failed), remaining clips still render
    # - hold_0 is 1.4 s on first try, 0.4 s on retry -> succeeds and is written!
    # - greet_2 is 1.4 s on BOTH tries -> refused (NOT written!), reported FAILED (too_long)
    # - exit code is non-zero (1) because at least one clip failed.
    home2 = (tmp_path / "profile2").resolve()
    (home2 / "speech" / "espeak").mkdir(parents=True)
    binding2 = service.ProfileBinding(home2, home2 / "plugin-data" / "matrix-caller")
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding2)

    attempts: dict[str, int] = {}

    class FlakyAndLongTTS:
        sample_rate = 16000

        async def synthesize(self, text: str):
            attempts[text] = attempts.get(text, 0) + 1
            if text == GREETING_PHRASES[1][1]:
                raise RuntimeError("transient provider error")
            if text == GREETING_PHRASES[2][1]:
                yield _sine(440, 16000, 1.4, amp=3000)  # > 1.2 s on both attempts -> refused
                return
            if text == HOLD_PHRASES[0][1] and attempts[text] == 1:
                yield _sine(440, 16000, 1.4, amp=3000)  # > 1.2 s on attempt 1 -> retried
                return
            yield _sine(440, 16000, 0.3, amp=3000)

    monkeypatch.setattr(espeak_local, "EspeakLocal", lambda root: FlakyAndLongTTS())
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        rc = service.main(["render-acks", "--local"])
    assert rc == 1
    out2 = capsys.readouterr().out
    acks_dir2 = home2 / "speech" / "acks"

    assert attempts[HOLD_PHRASES[0][1]] == 2
    assert attempts[GREETING_PHRASES[2][1]] == 2
    assert (acks_dir2 / "hold_0.wav").is_file()
    assert not (acks_dir2 / "greet_1.wav").exists()
    assert not (acks_dir2 / "greet_2.wav").exists()
    assert (acks_dir2 / "greet_0.wav").is_file()
    assert (acks_dir2 / "ack_0.wav").is_file()
    assert "greet_1.wav FAILED (synth_failed)" in out2
    assert "greet_2.wav FAILED (too_long)" in out2
    assert "hold_0.wav " in out2
    assert "action=retry" in caplog.text
    assert "action=refused" in caplog.text


# ── 19. Ack clips keep exact-match echo only; deadline check scoped to opener ──────


@pytest.mark.parametrize("greetings_on", [False, True], ids=["greetings_off", "greetings_on"])
async def test_n1_ack_clip_never_strips_leading_phrase_from_owner_reply(tmp_path, greetings_on):
    clock = FakeClock()
    store = CallStore(tmp_path / f"n1_ack_{greetings_on}.db")
    settings = _make_settings(
        acks={"enabled": True, "delay_ms": 400, "min_gap_turns": 0},
        greetings={"enabled": greetings_on},
    )
    rec = _create_record(store, settings, direction="ring", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=8, chunk_frames=4)
    t1_started, release_t1 = asyncio.Event(), asyncio.Event()
    ack_mid, release_ack_mid = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the doors":
            t1_started.set()
            await release_t1.wait()
            return "Stale door reply."
        return "Got it, right door."

    right_ack = AckPack((
        AckClip(
            index=3,
            name="ack_3.wav",
            pcm=b"".join(_make_tagged_frame(0xA000, 3, f) for f in range(6)),
            rate=TRANSPORT_RATE,
            phrase="Right.",
        ),
    ))
    bridge = ScriptedBridge(responder)
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        acks=right_ack, greetings=_make_greeting_pack(frames_per_clip=4) if greetings_on else None,
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not ctrl._live[rec.call_id].speaking)
    call = ctrl._live[rec.call_id]

    async def on_sent(_count: int, frame: bytes) -> None:
        tag = struct.unpack("<H", frame[:2])[0]
        if tag == 0xA003 and not ack_mid.is_set():
            ack_mid.set()
            await release_ack_mid.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "check the doors")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(t1_started.wait(), timeout=3.0)
    await _advance(clock, stt, 0.45)
    await asyncio.wait_for(ack_mid.wait(), timeout=3.0)

    # Owner starts speaking DURING the "Right." ack clip with "Right door, not the left".
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    release_ack_mid.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)

    stt.schedule_final(clock.now + 0.1, "Right door, not the left")
    await _advance(clock, stt, 0.2)
    release_t1.set()
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Got it, right door." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    utts = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    # Leading "Right" MUST NOT be stripped from an ack clip!
    assert utts == ["check the doors", "check the doors Right door, not the left"]


@pytest.mark.parametrize("greetings_on", [False, True], ids=["greetings_off", "greetings_on"])
async def test_n1_reply_after_deadline_on_ordinary_turn_keeps_base_recording_and_counts(tmp_path, greetings_on):
    clock = FakeClock()
    store = CallStore(tmp_path / f"n1_deadline_{greetings_on}.db")
    settings = _make_settings(greetings={"enabled": greetings_on}, max_call_s=5.0)
    rec = _create_record(store, settings, direction="ring", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=6, chunk_frames=3)
    t1_started, release_t1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        t1_started.set()
        await release_t1.wait()
        return "Late turn reply."

    bridge = ScriptedBridge(responder)
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4) if greetings_on else None,
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not ctrl._live[rec.call_id].speaking)
    call = ctrl._live[rec.call_id]

    stt.schedule_final(clock.now, "check status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(t1_started.wait(), timeout=3.0)

    # Advance past max_call_s (5.0 s) while the ordinary turn reply is in flight.
    clock.advance(5.0)
    release_t1.set()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert store.get(rec.call_id).status == "max_duration"
    # Base behaviour: the ordinary turn reply is still recorded and counted in summary (never dropped early).
    assert len(store.replies(rec.call_id)) == 2
    assert call.turns == 2
    summary = next(s for s in bridge.submissions if s["submission_id"].startswith("summary_"))
    assert "Spoken turns: 2." in summary["text"]
    assert "(not spoken)" not in summary["text"]


# ── 20.  & LOW 1: Quiet echo, overwritten start, curly apostrophe, tail preservation ───


async def test_n2_low1_quiet_echo_overwritten_start_curly_apostrophe_and_tail_sentence(tmp_path):
    settings = _make_settings(greetings={"enabled": True})

    # A) Quiet echo with NO voice energy arriving at +1.1 s (within >=1.5 s no-onset window) -> dropped!
    clock_a = FakeClock()
    store_a = CallStore(tmp_path / "n2_quiet.db")
    rec_a = _create_record(store_a, settings, direction="inbound", now=clock_a())
    handle_a = ControlledHandle()
    stt_a = ScheduledSTT()
    synth_a = IndexedSynth(frame_count=6, chunk_frames=3)
    bridge_a = ScriptedBridge(lambda kw: "Checked.")
    ctrl_a = CallController(
        store=store_a, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_a), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_a, synth=synth_a, info=INFO, bridge=bridge_a, clock=clock_a,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_a = asyncio.create_task(ctrl_a._run_call(rec_a))
    await _wait_for(lambda: rec_a.call_id in ctrl_a._live and any(_is_greet_frame(f) for f in handle_a.sent)
                    and not ctrl_a._live[rec_a.call_id].speaking)
    # Zero audio frames fed -> quiet echo (< 200 RMS) arrives at +1.1 s with curly apostrophe!
    clock_a.advance(1.1)
    stt_a.schedule_final(clock_a.now, "What\u2019s up?")
    stt_a.flush(clock_a.now)
    await _advance(clock_a, stt_a, 0.9)
    assert bridge_a.submissions == []
    await handle_a.hangup()
    await asyncio.wait_for(run_a, timeout=5.0)
    assert not any(s["submission_id"].startswith("utt_") for s in bridge_a.submissions)

    # B) Curly apostrophe joined to quick reply during clip ("What’s up? Check my calendar") ->
    #    normalised BEFORE word splitting -> strips "What’s up?", keeps "Check my calendar".
    assert _strip_leading_clip_phrase("What\u2019s up?", "What's up?") == (True, "")
    assert _strip_leading_clip_phrase("What\u2019s up? Check my calendar", "What's up?") == (
        True, "Check my calendar"
    )
    assert _strip_leading_clip_phrase("I\u2019m listening.", "I'm listening.") == (True, "")
    assert _strip_leading_clip_phrase("I\u2019m here, run the tests", "I'm here.") == (True, "run the tests")

    # C) Owner starts speaking after >0.8 s quiet gap BEFORE the echo's transcript arrives ->
    #    echo final (< 0.8 s after owner onset) is judged by previous onset (during clip) and dropped,
    #    while owner's onset is preserved so owner's own final is kept!
    clock_c = FakeClock()
    store_c = CallStore(tmp_path / "n2_overwritten.db")
    rec_c = _create_record(store_c, settings, direction="inbound", now=clock_c())
    handle_c = ControlledHandle()
    stt_c = ScheduledSTT()
    synth_c = IndexedSynth(frame_count=6, chunk_frames=3)
    bridge_c = ScriptedBridge(lambda kw: "All good.")
    mid_c, rel_c = asyncio.Event(), asyncio.Event()

    async def pause_c(_count: int, frame: bytes) -> None:
        if _is_greet_frame(frame) and not mid_c.is_set():
            mid_c.set()
            await rel_c.wait()

    handle_c.on_sent = pause_c
    ctrl_c = CallController(
        store=store_c, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_c), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_c, synth=synth_c, info=INFO, bridge=bridge_c, clock=clock_c,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_c = asyncio.create_task(ctrl_c._run_call(rec_c))
    await asyncio.wait_for(mid_c.wait(), timeout=3.0)
    call_c = ctrl_c._live[rec_c.call_id]
    # Echo voice energy during the clip.
    await handle_c.feed_frames(const_frame(400), 1)
    await _tick(2)
    rel_c.set()
    handle_c.on_sent = None
    await _wait_for(lambda: not call_c.speaking)

    # 1.0 s of silence (> 0.8 s), then owner starts speaking BEFORE the echo final arrives!
    clock_c.advance(1.0)
    await handle_c.feed_frames(const_frame(1200), 1)
    await _tick(2)
    assert call_c.prev_speech_started_at <= call_c.last_ack_ended_at
    assert call_c.speech_started_at > call_c.last_ack_ended_at + 0.3

    # Echo's transcript arrives 0.2 s after owner's onset (< 0.8 s) -> judged by previous onset -> DROPPED!
    clock_c.advance(0.2)
    stt_c.schedule_final(clock_c.now, "What\u2019s up?")
    stt_c.flush(clock_c.now)
    await _tick(4)
    assert not call_c.pending_finals
    # Owner's own onset was preserved; owner's final ("What's up?" genuinely!) arrives 0.9 s later -> KEPT!
    clock_c.advance(0.9)
    stt_c.schedule_final(clock_c.now, "What's up?")
    stt_c.flush(clock_c.now)
    await _advance(clock_c, stt_c, 0.9)
    await _wait_for(lambda: "All good." in synth_c.texts and not call_c.speaking)
    await handle_c.hangup()
    await asyncio.wait_for(run_c, timeout=5.0)
    assert [s["text"] for s in bridge_c.submissions if s["submission_id"].startswith("utt_")] == ["What's up?"]

    # D) LOW 1: Owner starts speaking 0.15 s AFTER "What's up?" ends (inside 0.3 s tail) saying
    #    "What's up with the server?" -> MUST stay whole (never stripped to "with the server?")!
    clock_d = FakeClock()
    store_d = CallStore(tmp_path / "low1_tail.db")
    rec_d = _create_record(store_d, settings, direction="inbound", now=clock_d())
    handle_d = ControlledHandle()
    stt_d = ScheduledSTT()
    synth_d = IndexedSynth(frame_count=6, chunk_frames=3)
    bridge_d = ScriptedBridge(lambda kw: "Server is healthy.")
    ctrl_d = CallController(
        store=store_d, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_d), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_d, synth=synth_d, info=INFO, bridge=bridge_d, clock=clock_d,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_d = asyncio.create_task(ctrl_d._run_call(rec_d))
    await _wait_for(lambda: rec_d.call_id in ctrl_d._live and any(_is_greet_frame(f) for f in handle_d.sent)
                    and not ctrl_d._live[rec_d.call_id].speaking)
    call_d = ctrl_d._live[rec_d.call_id]
    clock_d.advance(0.15)  # inside the 0.3 s tail AFTER clip ended
    await handle_d.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt_d.schedule_final(clock_d.now + 0.9, "What's up with the server?")
    await _advance(clock_d, stt_d, 1.8)
    await _wait_for(lambda: "Server is healthy." in synth_d.texts and not call_d.speaking)
    await handle_d.hangup()
    await asyncio.wait_for(run_d, timeout=5.0)
    assert [s["text"] for s in bridge_d.submissions if s["submission_id"].startswith("utt_")] == [
        "What's up with the server?"
    ]


# ── 21. Guard speech ends before open_at, single frame ignored, 1.5 s delayed play ──


async def test_n3_guard_speech_ends_before_open_at_single_frame_and_delayed_greeting(tmp_path):
    settings = _make_settings(greetings={"enabled": True})

    # A) Speech ends inside the guard (120 ms loud + 160 ms silence before open_at) ->
    #    owner is NO LONGER talking at open_at -> greeting clip PLAYS!
    clock_a = FakeClock()
    store_a = CallStore(tmp_path / "n3_ended.db")
    rec_a = _create_record(store_a, settings, direction="inbound", now=clock_a())
    handle_a = ControlledHandle()
    stt_a = ScheduledSTT()
    ctrl_a = CallController(
        store=store_a, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_a), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_a, synth=IndexedSynth(), info=INFO, bridge=ScriptedBridge(), clock=clock_a,
        frame_pacing_s=0.0, post_auth_guard_s=0.12, poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_a = asyncio.create_task(ctrl_a._run_call(rec_a))
    await _wait_for(lambda: rec_a.call_id in ctrl_a._live and ctrl_a._live[rec_a.call_id].phase == "post")
    call_a = ctrl_a._live[rec_a.call_id]
    await handle_a.feed_frames(const_frame(8000), 6)  # 120 ms loud inside guard
    await handle_a.feed_frames(const_frame(0), 8)     # 160 ms silence (> 120 ms dip_tolerance) inside guard
    await _tick(3)
    assert stt_a.fed_frames == 0
    assert call_a.vad is not None and call_a.vad.speech_ms == 0.0
    await _wait_for(lambda: any(_is_greet_frame(f) for f in handle_a.sent) and not call_a.speaking)
    await handle_a.hangup()
    await asyncio.wait_for(run_a, timeout=5.0)
    assert any(_is_greet_frame(f) for f in handle_a.sent)

    # B) Single loud 20 ms frame (< 100 ms minimum) at the end of the guard -> NEVER skips clip!
    clock_b = FakeClock()
    store_b = CallStore(tmp_path / "n3_single.db")
    rec_b = _create_record(store_b, settings, direction="inbound", now=clock_b())
    handle_b = ControlledHandle()
    ctrl_b = CallController(
        store=store_b, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_b), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(), info=INFO, bridge=ScriptedBridge(), clock=clock_b,
        frame_pacing_s=0.0, post_auth_guard_s=0.08, poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_b = asyncio.create_task(ctrl_b._run_call(rec_b))
    await _wait_for(lambda: rec_b.call_id in ctrl_b._live and ctrl_b._live[rec_b.call_id].phase == "post")
    await handle_b.feed_frames(const_frame(8000), 1)  # single 20 ms frame only
    await _wait_for(lambda: any(_is_greet_frame(f) for f in handle_b.sent) and not ctrl_b._live[rec_b.call_id].speaking)
    await handle_b.hangup()
    await asyncio.wait_for(run_b, timeout=5.0)
    assert any(_is_greet_frame(f) for f in handle_b.sent)

    # C) Speech still ongoing at open_at -> clip skipped; then owner stops with NO transcript for 1.5 s ->
    #    greeting clip plays after ~1.5 s (no silent call!) and records mark_greeting_played.
    clock_c = FakeClock()
    store_c = CallStore(tmp_path / "n3_delayed.db")
    rec_c = _create_record(store_c, settings, direction="inbound", now=clock_c())
    handle_c = ControlledHandle()
    stt_c = ScheduledSTT()
    ctrl_c = CallController(
        store=store_c, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle_c), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt_c, synth=IndexedSynth(), info=INFO, bridge=ScriptedBridge(), clock=clock_c,
        frame_pacing_s=0.0, post_auth_guard_s=0.08, poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_c = asyncio.create_task(ctrl_c._run_call(rec_c))
    await _wait_for(lambda: rec_c.call_id in ctrl_c._live and ctrl_c._live[rec_c.call_id].phase == "post")
    call_c = ctrl_c._live[rec_c.call_id]
    await handle_c.feed_frames(const_frame(8000), 6)  # 120 ms loud -> still active at open_at
    await _wait_for(lambda: call_c.delayed_greeting_at < float("inf"))
    assert not any(_is_greet_frame(f) for f in handle_c.sent)

    # Owner stops speaking (silence frames reset VAD) and no transcript arrives for 1.6 s -> clip plays!
    await handle_c.feed_frames(const_frame(0), 8)
    await _advance(clock_c, stt_c, 1.6)
    await _wait_for(lambda: any(_is_greet_frame(f) for f in handle_c.sent) and not call_c.speaking)
    assert store_c.is_fence_greeting_played(f"live_call:{rec_c.call_id}") is True
    await handle_c.hangup()
    await asyncio.wait_for(run_c, timeout=5.0)


# ── 22. LOW (resumed opener cut again), LOW (unconfirmed wording), LOW (bad WAV) ─


async def test_low_l1_resumed_opener_partly_heard_and_cut_again_clears_unspoken(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "low_l1_recut.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Report ready.")
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=20, chunk_frames=5)
    first_cut, release_first = asyncio.Event(), asyncio.Event()
    resumed_mid, release_resumed = asyncio.Event(), asyncio.Event()
    prepare_count = 0

    class ReportBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                return BridgeReply(text="Your detailed quarterly report is ready to review.", admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            return BridgeReply(text="Sure, stopping.", admission_id="adm_" + kw["submission_id"])

    bridge = ReportBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    orig_prepare = ctrl._synth.prepare

    async def intercept_prepare(text: str):
        nonlocal prepare_count
        verdict, chunks = await orig_prepare(text)
        if text == "Your detailed quarterly report is ready to review.":
            prepare_count += 1
            if prepare_count == 1:
                async def paused_first():
                    first_cut.set()
                    await release_first.wait()
                    async for c in chunks:
                        yield c
                return verdict, paused_first()
        return verdict, chunks

    ctrl._synth.prepare = intercept_prepare  # type: ignore[method-assign]
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(first_cut.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]

    # Cut opener at char 0 via partial.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "wait hold on")
    stt.flush(clock.now)
    await _tick(4)
    release_first.set()
    await _wait_for(lambda: not call.speaking and call.unspoken_opener is True)

    # Pause mid-resume (after 8 frames = partly heard!) and barge in AGAIN with real words!
    before_resume = len(handle.sent)

    async def pause_resumed(count: int, _frame: bytes) -> None:
        if count == before_resume + 8 and not resumed_mid.is_set():
            resumed_mid.set()
            await release_resumed.wait()

    handle.on_sent = pause_resumed
    await _advance(clock, stt, 3.2)
    await asyncio.wait_for(resumed_mid.wait(), timeout=3.0)
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_final(clock.now, "stop right there")
    stt.flush(clock.now)
    await _tick(4)
    release_resumed.set()
    handle.on_sent = None
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Sure, stopping." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    # Resumed opener was partly heard before the second cut -> NOT reported as (not spoken)!
    assert call.unspoken_opener is False
    assert "(not spoken)" not in bridge.submissions[-1]["text"]


async def test_low_l3_unconfirmed_opener_does_not_claim_posted_above_unconditionally(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "low_l3.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Alert.")
    handle = ControlledHandle()

    class UnconfirmedBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                raise BridgeUnconfirmed("owner connection failed: ConnectionError")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge = UnconfirmedBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(frame_count=4, chunk_frames=4), info=INFO,
        bridge=bridge, clock=clock, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    await ctrl._run_call(rec)
    summary = next(s for s in bridge.submissions if s["submission_id"].startswith("summary_"))
    assert "(not spoken)" in summary["text"]
    assert "posted above" not in summary["text"]
    assert "if an opening message appears above" in summary["text"]


def test_low_l5_render_acks_rerenders_loader_rejected_clips_without_force(
    tmp_path, monkeypatch, capsys, keep_umask
):
    from matrix_caller.speech import espeak_local

    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    acks_dir = home / "speech" / "acks"
    acks_dir.mkdir(parents=True)
    binding = service.ProfileBinding(home, home / "plugin-data" / "matrix-caller")
    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": OWNER}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {"espeak_root": "speech/espeak", "acks": {"dir": "speech/acks"}},
    })
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: settings)

    # Pre-populate all clips validly EXCEPT:
    # - greet_0.wav is corrupt/half-written
    # - hold_0.wav is > 1.2 s (loader rejects it!)
    valid_pcm = _sine(350, 16000, 0.25, amp=3000)
    for stem, _ in RENDER_PHRASES:
        write_wav(acks_dir / f"{stem}.wav", valid_pcm, 16000)
    (acks_dir / "greet_0.wav").write_bytes(b"half-written-corrupt")
    write_wav(acks_dir / "hold_0.wav", _sine(440, 16000, 1.4, amp=3000), 16000)
    ack0_orig = (acks_dir / "ack_0.wav").read_bytes()

    tts = _FakeRenderTTS(sample_rate=16000)
    monkeypatch.setattr(espeak_local, "EspeakLocal", lambda root: tts)
    assert service.main(["render-acks", "--local"]) == 0
    out = capsys.readouterr().out
    # Only the two loader-rejected clips were re-rendered; valid clips were untouched!
    assert tts.texts == [GREETING_PHRASES[0][1], HOLD_PHRASES[0][1]]
    assert (acks_dir / "ack_0.wav").read_bytes() == ack0_orig
    assert "greet_0.wav " in out and "hold_0.wav " in out and "ack_0.wav" not in out
    # Now GreetingPack loads cleanly!
    pack = GreetingPack.load(acks_dir)
    assert pack.greetings is not None and len(pack.greetings) == len(GREETING_PHRASES)
    assert pack.holds is not None and len(pack.holds) == len(HOLD_PHRASES)


# ── 23. Quiet echo, delayed greeting retry, late opener status, silence setting ───────────────────────────────────────────


async def test_r3_finding1_quiet_echo_followed_by_owner_start_drops_echo_and_keeps_owner_start(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "r3_f1.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=6, chunk_frames=3)
    bridge = ScriptedBridge(lambda kw: "All set.")
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("What's up?"),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await _wait_for(lambda: rec.call_id in ctrl._live and any(_is_greet_frame(f) for f in handle.sent)
                    and not ctrl._live[rec.call_id].speaking)
    call = ctrl._live[rec.call_id]

    # Quiet echo: zero VAD frames during clip (prev_speech_started_at == -inf).
    # At +0.9 s (after clip + 0.3 s tail), owner starts speaking / coughs just before echo final arrives.
    clock.advance(0.9)
    await handle.feed_frames(const_frame(1200), 1)
    await _tick(2)
    owner_onset = call.speech_started_at
    assert owner_onset > call.last_ack_ended_at + 0.3
    assert call.prev_speech_started_at == float("-inf")

    # Quiet echo's transcript arrives 0.2 s later (< 0.8 s vad_silence_threshold_secs, still within 1.5 s
    # no-onset window) -> falls through to no-onset rule, DROPPED, AND owner's own onset is preserved!
    clock.advance(0.2)
    stt.schedule_final(clock.now, "What's up?")
    stt.flush(clock.now)
    await _tick(4)
    assert not call.pending_finals
    assert call.speech_started_at == owner_onset

    # Owner's genuine reply ("What's up?") arrives 0.9 s after owner_onset -> KEPT!
    clock.advance(0.7)
    stt.schedule_final(clock.now, "What's up?")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "All set." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["What's up?"]


async def test_r3_finding2_delayed_greeting_retries_after_noise_and_ignores_stale_partial(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "r3_f2.db")
    settings = _make_settings(greetings={"enabled": True})
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=IndexedSynth(), info=INFO, bridge=ScriptedBridge(), clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.08, poll_s=0.005,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await _wait_for(lambda: rec.call_id in ctrl._live and ctrl._live[rec.call_id].phase == "post")
    call = ctrl._live[rec.call_id]

    # Ongoing speech at open_at skips initial greeting and arms delayed_greeting_at = t0 + 1.5 s.
    await handle.feed_frames(const_frame(8000), 6)
    await _wait_for(lambda: call.delayed_greeting_at < float("inf"))
    assert not any(_is_greet_frame(f) for f in handle.sent)

    # Clear VAD, then right before the +1.5 s attempt an unfinished partial arrives (no final ever follows).
    await handle.feed_frames(const_frame(0), 8)
    await _advance(clock, stt, 1.2)
    await handle.feed_frames(const_frame(1200), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "hello")
    stt.flush(clock.now)
    await _tick(2)
    assert call.real_partial_pending is True

    # Cross the first +1.5 s attempt: recent partial blocks playback, so timer reschedules for another +1.5 s!
    await _advance(clock, stt, 0.4)
    assert not any(_is_greet_frame(f) for f in handle.sent)
    assert call.delayed_greeting_at < float("inf")

    # Wait another 1.6 s with no final: the unfinished partial is now >= 1.5 s old (ignored), so clip plays!
    await handle.feed_frames(const_frame(0), 8)
    await _advance(clock, stt, 1.6)
    await _wait_for(lambda: any(_is_greet_frame(f) for f in handle.sent) and not call.speaking)
    assert store.is_fence_greeting_played(f"live_call:{rec.call_id}") is True
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_r3_finding4_late_opener_past_deadline_ends_as_max_duration(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "r3_f4.db")
    settings = _make_settings(greetings={"enabled": True}, max_call_s=5.0)
    rec = _create_record(store, settings, direction="ring", now=clock(), opening_message="Alert.")
    handle = ControlledHandle()
    open_started, release_open = asyncio.Event(), asyncio.Event()

    class LateOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                open_started.set()
                await release_open.wait()
                return BridgeReply(text="Late opener reply.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_summary")

    bridge = LateOpenerBridge()
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=ScheduledSTT, synth=IndexedSynth(), info=INFO,
        bridge=bridge, clock=clock, frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_make_greeting_pack(frames_per_clip=4),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(open_started.wait(), timeout=3.0)
    clock.advance(6.0)
    release_open.set()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert store.get(rec.call_id).status == "max_duration"
    summary = next(s for s in bridge.submissions if s["submission_id"].startswith("summary_"))
    assert "Voice call ended (max_duration)." in summary["text"]
    assert "maximum duration" in summary["text"]


async def test_r3_finding5_lowered_vad_silence_threshold_uses_setting_not_hardcoded_0_8(tmp_path):
    clock = FakeClock()
    store = CallStore(tmp_path / "r3_f5.db")
    settings = _make_settings(
        greetings={"enabled": True},
        turns={"vad_silence_threshold_secs": 0.3},
    )
    rec = _create_record(store, settings, direction="inbound", now=clock())
    handle = ControlledHandle()
    stt = ScheduledSTT()
    synth = IndexedSynth(frame_count=6, chunk_frames=3)
    bridge = ScriptedBridge(lambda kw: "Go ahead, what do you need?")
    mid_clip, rel_clip = asyncio.Event(), asyncio.Event()

    async def pause_mid(_count: int, frame: bytes) -> None:
        if _is_greet_frame(frame) and not mid_clip.is_set():
            mid_clip.set()
            await rel_clip.wait()

    handle.on_sent = pause_mid
    ctrl = CallController(
        store=store, settings=settings, verifier=GrantingVerifier(),
        transport=ControlledTransport(handle), prompts=PACK, digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt, synth=synth, info=INFO, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.002,
        greetings=_single_greeting_pack("Yeah?", clip_idx=3),
    )
    run_task = asyncio.create_task(ctrl._run_call(rec))
    await asyncio.wait_for(mid_clip.wait(), timeout=3.0)
    call = ctrl._live[rec.call_id]

    # Untranscribed echo/noise during the "Yeah?" clip sets speech_started_at inside the clip.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    rel_clip.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)

    # After 0.5 s (> 0.3 s vad_silence_threshold_secs and > 0.3 s tail), owner genuinely replies "Yeah".
    # Final arrives 0.4 s later (>= 0.3 s setting, < 0.8 s old hardcoded constant): must be judged by
    # owner's onset (+0.5 s) and KEPT rather than falling back to the clip's earlier onset!
    clock.advance(0.5)
    await handle.feed_frames(const_frame(1200), 1)
    await _tick(2)
    assert call.prev_speech_started_at <= call.last_ack_ended_at
    assert call.speech_started_at > call.last_ack_ended_at + 0.3

    clock.advance(0.4)
    stt.schedule_final(clock.now, "Yeah")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: "Go ahead, what do you need?" in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["Yeah"]



