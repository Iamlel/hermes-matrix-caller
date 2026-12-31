"""Synthetic audio/frame-level tests for natural turn-taking, speech-confirmed barge-in,
place retention, and speech-guard financial false-positive fixes.

Uses a deterministic fake clock, synthetic PCM16 frames with exact RMS, a scheduled fake STT
(partials + finals), and indexed output frames to prove zero replayed/skipped frames on resume.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import struct
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from matrix_caller import policy as policy_mod
from matrix_caller import service
from matrix_caller.audio import EnergyVAD, rms
from matrix_caller.bridge import BridgeReply
from matrix_caller.config import ConfigError, Limits, TurnSettings, load_settings
from matrix_caller.controller import (CallController, _barge_words, _is_filler_only, _is_greeting_check_only,
                                      _is_hesitant_ending, _real_words, _resume_split_index, _strip_sound_labels)
from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy
from matrix_caller.realtime import DecoupledRecognizer, RealtimeScope, StreamBounds, StreamingSynthesizer
from matrix_caller.speech.base import PromptPack
from matrix_caller.speech.elevenlabs import ElevenLabsRealtimeSTT
from matrix_caller.speech.fallback import CloudFallbackSTT, build_stt_factory
from matrix_caller.speech.vosk_local import VoskConversation
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.base import TRANSPORT_RATE, CallHandle
from matrix_caller.verifier import Grant

INFO = InfoPolicy(redactor=lambda t: t)
ORIGIN = Origin("sess_turns", "agent:main:matrix:dm:!turns:example.org", "matrix")
FRAME48_SAMPLES = TRANSPORT_RATE * 20 // 1000  # 960 samples = 20 ms at 48 kHz


def const_frame(amp: int, *, rate: int = TRANSPORT_RATE, ms: int = 20) -> bytes:
    """Constant-amplitude PCM16 frame whose RMS is exactly abs(amp) before and after 48k->16k decimation."""
    n = rate * ms // 1000
    return struct.pack(f"<{n}h", *([amp] * n))


PACK = PromptPack({name: const_frame(0) for name in PromptPack.REQUIRED}, rate=TRANSPORT_RATE)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += dt
        return self.now


class ScheduledSTT:
    """Fake STT emitting partials and finals on a deterministic fake-clock schedule."""

    sample_rate = 16000

    def __init__(self) -> None:
        self._finals: asyncio.Queue[str | None] = asyncio.Queue()
        self._on_partial: Callable[[str], None] | None = None
        self._schedule: list[tuple[float, str, str]] = []
        self.fed_frames = 0
        self.closed = False

    def set_partial_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_partial = callback

    def schedule_partial(self, at: float, text: str) -> None:
        self._schedule.append((at, "partial", text))
        self._schedule.sort(key=lambda item: item[0])

    def schedule_final(self, at: float, text: str) -> None:
        self._schedule.append((at, "final", text))
        self._schedule.sort(key=lambda item: item[0])

    def flush(self, now: float) -> None:
        while self._schedule and self._schedule[0][0] <= now + 1e-9:
            _, kind, text = self._schedule.pop(0)
            if kind == "partial":
                if self._on_partial is not None:
                    self._on_partial(text)
            else:
                self._finals.put_nowait(text)

    async def start(self) -> None:
        pass

    async def feed(self, pcm: bytes) -> None:
        self.fed_frames += 1

    async def next_final(self) -> str | None:
        return await self._finals.get()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._finals.put_nowait(None)


class FakeDigits:
    sample_rate = 16000

    def accept(self, pcm: bytes) -> str | None:
        return None

    def reset(self) -> None:
        pass


class GrantingVerifier:
    demo = False

    async def verify(self, ctx: Any) -> Grant:
        return Grant(ctx.call_id, ctx.connection_id, ctx.clock())


class ControlledHandle(CallHandle):
    def __init__(self, connection_id: str = "conn_turns") -> None:
        super().__init__(connection_id)
        self.sent: list[bytes] = []
        self.on_sent: Callable[[int, bytes], Any] | None = None

    async def send_audio(self, frame: bytes) -> None:
        self.sent.append(frame)
        if self.on_sent is not None:
            res = self.on_sent(len(self.sent), frame)
            if asyncio.iscoroutine(res):
                await res

    async def hangup(self) -> None:
        self.emit("ended", "hangup")

    async def feed_frames(self, pcm: bytes, count: int = 1) -> None:
        for _ in range(count):
            while self.audio_in.full():
                await asyncio.sleep(0)
            self.ingest(pcm)
            await asyncio.sleep(0)


class ControlledTransport:
    is_loopback = True

    def __init__(self, handle: ControlledHandle) -> None:
        self.handle = handle

    async def place_call(self, user_id: str) -> CallHandle:
        self.handle.emit("answered")
        return self.handle

    async def close(self) -> None:
        pass


class IndexedSynth:
    """Yields 1 short frame for the opener, and ``frame_count`` uniquely indexed 20 ms 48 kHz frames for replies."""

    sample_rate = TRANSPORT_RATE

    def __init__(self, frame_count: int = 60, chunk_frames: int = 10) -> None:
        self.frame_count = frame_count
        self.chunk_frames = chunk_frames
        self.texts: list[str] = []
        self.reply_requests = 0

    @staticmethod
    def make_frame(idx: int) -> bytes:
        return struct.pack("<H", idx + 1) + b"\x01\x00" * (FRAME48_SAMPLES - 1)

    @staticmethod
    def frame_index(frame: bytes) -> int:
        return struct.unpack("<H", frame[:2])[0] - 1

    async def synthesize(self, text: str):
        self.texts.append(text)
        if text == "Hi, it's Hermes.":
            yield const_frame(10)
            return
        self.reply_requests += 1
        for start in range(0, self.frame_count, self.chunk_frames):
            end = min(self.frame_count, start + self.chunk_frames)
            yield b"".join(self.make_frame(i) for i in range(start, end))


class ScriptedBridge:
    def __init__(self, responder: Callable[[dict[str, Any]], Any] | None = None) -> None:
        self._responder = responder or (lambda kw: "Okay.")
        self.submissions: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def submit(self, **kw: Any) -> BridgeReply:
        self.submissions.append(kw)
        if kw["submission_id"].startswith(("open_", "summary_")):
            return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_" + kw["submission_id"])
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            res = self._responder(kw)
            if asyncio.iscoroutine(res):
                res = await res
            return BridgeReply(text=str(res), admission_id="adm_" + kw["submission_id"])
        finally:
            self.in_flight -= 1


async def _tick(n: int = 4) -> None:
    for _ in range(n):
        await asyncio.sleep(0.002)


async def _advance(
    clock: FakeClock,
    stt: ScheduledSTT,
    dt: float,
    *,
    step: float = 0.05,
    voice_handle: ControlledHandle | None = None,
) -> None:
    remaining = dt
    while remaining > 1e-9:
        inc = min(step, remaining)
        clock.advance(inc)
        if voice_handle is not None and any(
            at <= clock.now + 1e-9 and kind == "partial" for at, kind, _ in stt._schedule
        ):
            await voice_handle.feed_frames(const_frame(400), 1)
            await _tick(2)
        stt.flush(clock.now)
        remaining -= inc
        await _tick(2)


async def _wait_for(predicate: Callable[[], bool], *, timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        if predicate():
            return
        await asyncio.sleep(0.002)
    raise AssertionError("condition not reached before timeout")


def _make_settings(*, turns: dict[str, Any] | None = None, max_call_s: float = 60.0):
    raw: dict[str, Any] = {
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "auth": {"verifier": "none"},
        "transport": "loopback",
    }
    if turns is not None:
        raw["speech"] = {"turns": turns}
    settings = load_settings(raw)
    return dataclasses.replace(settings, limits=Limits(ring_timeout_s=5.0, max_call_s=max_call_s, reply_timeout_s=5.0))


def _setup_call(
    tmp_path,
    *,
    turns: dict[str, Any] | None = None,
    bridge: ScriptedBridge | None = None,
    synth: IndexedSynth | None = None,
    use_realtime: bool = False,
):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(ORIGIN, recipient="owner", reason="turn test", now=clock())
    settings = _make_settings(turns=turns)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    raw_synth = synth or IndexedSynth()
    scope = RealtimeScope(release_timeout_s=0.5) if use_realtime else None
    effective_synth: Any = (
        StreamingSynthesizer(raw_synth, scope=scope, info=INFO, bounds=StreamBounds(max_ahead_ms=2000))
        if scope is not None
        else raw_synth
    )
    effective_bridge = bridge or ScriptedBridge()
    controller = CallController(
        store=store,
        settings=settings,
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=lambda: stt,
        synth=effective_synth,
        info=INFO,
        bridge=effective_bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
        realtime=scope,
    )
    return controller, store, rec, handle, stt, raw_synth, effective_bridge, clock, scope


async def _start_to_post_auth(controller: CallController, rec, bridge: ScriptedBridge):
    await controller.start()
    run_task = asyncio.create_task(controller.run_once())
    await _wait_for(
        lambda: rec.call_id in controller._live
        and controller._live[rec.call_id].phase == "post"
        and len(bridge.submissions) >= 1
        and not controller._live[rec.call_id].speaking
    )
    return run_task, controller._live[rec.call_id]


# ── 1. Configuration validation & wiring ──────────────────────────────────────────────────────────


def test_speech_turns_defaults_and_strict_validation():
    defaults = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
    })
    assert defaults.turns == TurnSettings(
        barge_abs_min_rms=700.0,
        barge_floor_ratio=2.5,
        barge_floor_alpha=0.02,
        barge_min_speech_ms=400,
        barge_confirm_s=1.2,
        barge_min_words=2,
        vad_silence_threshold_secs=0.8,
        turn_grace_s=0.7,
        turn_grace_hesitant_s=1.4,
        turn_max_wait_s=4.0,
    )
    assert dict(defaults.speech) == {}

    custom = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "provider": "local",
            "turns": {
                "barge_abs_min_rms": 900,
                "barge_floor_ratio": 3.0,
                "barge_floor_alpha": 0.05,
                "barge_min_speech_ms": 300,
                "barge_confirm_s": 1.5,
                "barge_min_words": 3,
                "vad_silence_threshold_secs": 1.6,
                "turn_grace_s": 0.6,
                "turn_grace_hesitant_s": 2.0,
                "turn_max_wait_s": 5.0,
            },
        },
    })
    assert custom.turns.barge_abs_min_rms == 900.0
    assert custom.turns.barge_min_speech_ms == 300
    assert custom.turns.vad_silence_threshold_secs == 1.6
    assert dict(custom.speech) == {"provider": "local"}

    bad_cases = [
        {"unknown_key": 1},
        {"barge_abs_min_rms": True},
        {"barge_abs_min_rms": "700"},
        {"barge_abs_min_rms": 10.0},
        {"barge_floor_ratio": 1.0},
        {"barge_floor_alpha": 0.9},
        {"barge_min_speech_ms": 10},
        {"barge_min_speech_ms": 400.5},
        {"barge_confirm_s": 0.05},
        {"barge_min_words": 0},
        {"barge_min_words": True},
        {"vad_silence_threshold_secs": 0.1},
        {"vad_silence_threshold_secs": 5.0},
        {"turn_grace_s": -0.1},
        {"turn_grace_s": 2.0, "turn_grace_hesitant_s": 1.0},
        {"turn_grace_hesitant_s": 2.5, "turn_max_wait_s": 2.0},
    ]
    for bad in bad_cases:
        with pytest.raises(ConfigError):
            load_settings({
                "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
                "default_recipient": "owner",
                "transport": "loopback",
                "speech": {"turns": bad},
            })


def test_stt_factory_passes_vad_silence_threshold_from_turns():
    factory = build_stt_factory(
        lambda: ScheduledSTT(),
        stt_provider="elevenlabs",
        vad_silence_threshold_secs=1.6,
        key_loader=lambda: "sk_test_1234567890abcdef",
    )
    stt = factory()
    assert isinstance(stt, CloudFallbackSTT)
    assert isinstance(stt._primary, ElevenLabsRealtimeSTT)
    assert stt._primary.vad_silence_threshold_secs == 1.6
    assert "vad_silence_threshold_secs=1.6" in stt._primary._url

    default_factory = build_stt_factory(
        lambda: ScheduledSTT(),
        stt_provider="elevenlabs",
        key_loader=lambda: "sk_test_1234567890abcdef",
    )
    default_stt = default_factory()
    assert isinstance(default_stt, CloudFallbackSTT)
    assert isinstance(default_stt._primary, ElevenLabsRealtimeSTT)
    assert default_stt._primary.vad_silence_threshold_secs == 0.8


# ── 2. Adaptive VAD & text classification helpers ─────────────────────────────────────────────────


def test_adaptive_vad_tracks_floor_ignores_short_burst_and_adapts_steady_noise():
    vad = EnergyVAD(threshold=700.0, min_speech_ms=400, rate=16000, floor_ratio=2.5, floor_alpha=0.02)
    ambient = const_frame(200, rate=16000)
    assert rms(ambient) == pytest.approx(200.0)
    for _ in range(25):
        assert vad.update(ambient) is False
    assert vad.noise_floor == pytest.approx(200.0)
    assert vad.effective_threshold == pytest.approx(700.0)

    # 200 ms burst (10 frames) does not trigger 400 ms onset and does not pollute the floor.
    slam = const_frame(10000, rate=16000)
    assert not any(vad.update(slam) for _ in range(10))
    # Pause longer than dip_tolerance_ms (120 ms) resets speech accumulation cleanly.
    for _ in range(10):
        assert vad.update(ambient) is False
    assert vad.noise_floor == pytest.approx(200.0)

    # speech with an internal 100 ms dip (5 quiet frames <= 120 ms dip tolerance) still triggers at 400 ms.
    speech = const_frame(4000, rate=16000)
    assert not any(vad.update(speech) for _ in range(10))  # 200 ms
    assert not any(vad.update(ambient) for _ in range(5))  # 100 ms dip tolerated
    assert [vad.update(speech) for _ in range(10)][-1] is True  # +200 ms = 400 ms total -> onset!
    vad.reset()
    for _ in range(10):
        assert vad.update(ambient) is False

    # Steady noise at 1200 RMS triggers onset at 400 ms; reject_onset adapts floor so it stops triggering.
    steady = const_frame(1200, rate=16000)
    triggered = [vad.update(steady) for _ in range(20)]
    assert triggered[-1] is True and not any(triggered[:-1])
    for _ in range(60):
        vad.update(steady)
    vad.reject_onset()
    assert vad.effective_threshold > 1200.0
    assert not any(vad.update(steady) for _ in range(50))

    # reset clears speech accumulation while keeping the learned noise floor.
    saved_floor = vad.noise_floor
    vad.reset()
    assert vad.noise_floor == saved_floor and vad.speech_ms == 0.0


def test_word_filler_and_hesitation_helpers():
    assert _real_words("um, uh, hmm, mm") == []
    assert _is_filler_only("um") and _is_filler_only("uh, hmm...") and _is_filler_only("mm")
    assert _real_words("um hold on") == ["hold", "on"]
    assert not _is_filler_only("hold on")

    # Bracketed / parenthesised sound labels are ignored; non-Latin text is NOT filler; acks only excluded from cutting.
    assert _strip_sound_labels("(background noise) [music]") == ""
    assert _real_words("(background noise)") == [] and _barge_words("(background noise)") == []
    assert _is_filler_only("(background noise)")
    assert _real_words("Привет мир") == ["привет", "мир"] and not _is_filler_only("Привет мир")
    assert _real_words("你好") == ["你好"] and not _is_filler_only("你好")
    assert _barge_words("Yeah, okay, sure") == []
    assert _real_words("Okay") == ["okay"] and not _is_filler_only("Okay")

    for hesitant in ("Wait...", "First of all,", "I think um", "I mean uh.", "check it and", "not sure because",
                     "it was like", "okay so", "tried that but"):
        assert _is_hesitant_ending(hesitant), hesitant
    for complete in ("We picked Lisbon.", "What time is it?", "I think so.", "Explain the plan"):
        assert not _is_hesitant_ending(complete), complete


# ── 3. Barge-in: steady noise never stops; door-slam pauses & resumes at exact frame ──────────────


@pytest.mark.parametrize("noise_rms", [300, 1200, 3000])
async def test_steady_background_noise_during_playback_never_stops_reply(tmp_path, caplog, noise_rms):
    reply_text = "Here is the complete reply that must play through steady background noise."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reply_done = asyncio.Event()
    noise = const_frame(noise_rms)

    async def on_sent(count: int, _frame: bytes) -> None:
        if count > reply_start:
            await handle.feed_frames(noise, 2)
            clock.advance(0.04)

    async def pump_while_paused() -> None:
        while not reply_done.is_set():
            if call.barge_paused:
                await handle.feed_frames(noise, 1)
                clock.advance(0.02)
            await asyncio.sleep(0.002)

    handle.on_sent = on_sent
    pumper = asyncio.create_task(pump_while_paused())
    try:
        with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
            stt.schedule_final(clock.now, "tell me the update")
            stt.flush(clock.now)
            await _advance(clock, stt, 0.9)
            await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    finally:
        reply_done.set()
        await pumper

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    reply_frames = handle.sent[reply_start:]
    assert [IndexedSynth.frame_index(f) for f in reply_frames] == list(range(synth.frame_count))
    rec_reply = store.replies(rec.call_id)[-1]
    assert rec_reply["interrupted"] is False
    assert rec_reply["heard"] == reply_text
    if noise_rms >= 700:
        assert "rtc_turns barge=false_alarm" in caplog.text
        assert call.vad is not None and call.vad.effective_threshold > noise_rms


@pytest.mark.parametrize("use_realtime", [False, True], ids=["legacy", "realtime"])
async def test_door_slam_200ms_burst_pauses_then_resumes_at_exact_frame(tmp_path, caplog, use_realtime):
    reply_text = "This reply pauses for a brief door slam and resumes at the exact frame."
    bridge = ScriptedBridge(lambda kw: reply_text)
    # Configure barge_min_speech_ms=160 so a 200 ms door-slam burst definitely triggers the pause-confirm path.
    controller, store, rec, handle, stt, synth, _, clock, scope = _setup_call(
        tmp_path,
        turns={"barge_min_speech_ms": 160, "barge_confirm_s": 1.2},
        bridge=bridge,
        use_realtime=use_realtime,
    )
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    # Establish low ambient noise floor before playback.
    await handle.feed_frames(const_frame(100), 10)
    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 15:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "go ahead")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

        # Inject a 200 ms door-slam burst (10 x 20 ms frames) while frame 15 just played.
        await handle.feed_frames(const_frame(10000), 10)
        clock.advance(0.20)
        assert call.barge_paused is True
        release_mid.set()
        await _tick(6)

        # While paused inside barge_confirm_s, zero additional frames are sent.
        assert len(handle.sent) == reply_start + 15
        await handle.feed_frames(const_frame(100), 5)
        await _advance(clock, stt, 0.8)
        assert call.barge_paused is True
        assert len(handle.sent) == reply_start + 15

        # Once barge_confirm_s expires with no real words, playback resumes at exact frame 15 (0-based).
        await _advance(clock, stt, 0.5)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    reply_frames = handle.sent[reply_start:]
    assert [IndexedSynth.frame_index(f) for f in reply_frames] == list(range(synth.frame_count))
    assert synth.reply_requests == 1  # buffered audio kept, no re-request or replay
    assert "rtc_turns barge=false_alarm" in caplog.text
    assert store.replies(rec.call_id)[-1]["interrupted"] is False
    assert call.vad is not None and call.vad.noise_floor < 300.0  # transient did not raise floor
    if scope is not None:
        assert scope.last_metrics is not None and scope.last_metrics.truncations == 0


async def test_door_slam_200ms_does_not_even_pause_with_default_400ms_onset(tmp_path):
    reply_text = "A brief 200 ms knock stays below the 400 ms onset threshold."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 15:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "go ahead")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

    await handle.feed_frames(const_frame(10000), 10)  # 200 ms < 400 ms default
    assert call.barge_paused is False and not call.barge.is_set()
    release_mid.set()
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [IndexedSynth.frame_index(f) for f in handle.sent[reply_start:]] == list(range(synth.frame_count))
    assert store.replies(rec.call_id)[-1]["interrupted"] is False


# ── 4. Barge-in confirmation: real speech stops within ~1.5 s; filler-only ("um") does not ───────


async def test_real_speech_partial_stops_playback_within_1_5s(tmp_path):
    reply_text = "Here is a long detailed reply that will be interrupted by real speech."
    bridge = ScriptedBridge(lambda kw: reply_text if "explain" in kw["text"] else "Got it.")
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 12:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "explain it")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

    speech_started_at = clock.now
    await handle.feed_frames(const_frame(8000), 20)  # 400 ms sustained energy
    clock.advance(0.4)
    assert call.barge_paused is True
    release_mid.set()
    await _tick(4)

    # Partial with 2+ real words arrives 0.3 s later (0.7 s total from speech onset <= 1.5 s).
    stt.schedule_partial(clock.now + 0.3, "hold on wait")
    await _advance(clock, stt, 0.3)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2)
    stop_elapsed = clock.now - speech_started_at

    assert stop_elapsed <= 1.5
    assert call.barge.is_set()
    rec_reply = store.replies(rec.call_id)[1]
    assert rec_reply["interrupted"] is True
    assert len(handle.sent) - reply_start == 12
    assert len(rec_reply["heard"]) < len(reply_text)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_filler_only_um_does_not_stop_playback(tmp_path, caplog):
    reply_text = "This reply should keep playing even if the listener says um."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 12:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "go ahead")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

        await handle.feed_frames(const_frame(8000), 20)
        clock.advance(0.4)
        assert call.barge_paused is True
        release_mid.set()
        await _tick(4)

        stt.schedule_partial(clock.now + 0.2, "um")
        stt.schedule_final(clock.now + 0.4, "uh, hmm")
        await _advance(clock, stt, 0.6)
        assert call.barge_paused is True and not call.barge.is_set()

        await _advance(clock, stt, 0.8)  # past barge_confirm_s=1.2
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2)
        await _advance(clock, stt, 1.0)  # ensure filler final was never queued as a new turn

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert [IndexedSynth.frame_index(f) for f in handle.sent[reply_start:]] == list(range(synth.frame_count))
    assert store.replies(rec.call_id)[-1]["interrupted"] is False
    assert "rtc_turns barge=false_alarm" in caplog.text
    utt_subs = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert utt_subs == ["go ahead"]


async def test_vosk_partial_and_fallback_and_decoupled_partial_forwarding(monkeypatch):
    partials_seen: list[str] = []

    class FakeKaldi:
        def __init__(self, model, rate):
            self._n = 0

        def AcceptWaveform(self, pcm: bytes) -> bool:
            self._n += 1
            return self._n >= 3

        def PartialResult(self) -> str:
            return json.dumps({"partial": "hold on" if self._n == 1 else "hold on wait"})

        def Result(self) -> str:
            return json.dumps({"text": "hold on wait"})

    fake_vosk = types.ModuleType("vosk")
    fake_vosk.KaldiRecognizer = FakeKaldi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vosk", fake_vosk)

    vosk_stt = VoskConversation(model=object())
    vosk_stt.set_partial_callback(partials_seen.append)
    await vosk_stt.start()
    try:
        for _ in range(3):
            await vosk_stt.feed(b"\x00\x00" * 320)
        assert await asyncio.wait_for(vosk_stt.next_final(), timeout=2.0) == "hold on wait"
        assert partials_seen == ["hold on", "hold on wait"]
    finally:
        await vosk_stt.close()

    # CloudFallbackSTT routes partials from primary before failover, then from local after failover.
    primary = ScheduledSTT()
    local = ScheduledSTT()
    routed: list[str] = []
    fallback = CloudFallbackSTT(primary, local)
    fallback.set_partial_callback(routed.append)
    await fallback.start()
    primary.schedule_partial(0.0, "from cloud")
    primary.flush(0.0)
    local.schedule_partial(0.0, "ignored local")
    local.flush(0.0)
    await fallback._failover_to_local("stt_feed", "cloud_error")
    primary.schedule_partial(1.0, "ignored cloud")
    primary.flush(1.0)
    local.schedule_partial(1.0, "from vosk")
    local.flush(1.0)
    await fallback.close()
    assert routed == ["from cloud", "from vosk"]

    # DecoupledRecognizer forwards partials while authorized and drops them once revoked.
    scope = RealtimeScope()
    grant = Grant("c1", "conn1", 0.0)
    await scope.on_granted(grant, call_id="c1", connection_id="conn1", alive=lambda: True, not_before=lambda: 0.0)
    inner = ScheduledSTT()
    decoupled = DecoupledRecognizer(inner, scope=scope)
    decoupled_partials: list[str] = []
    decoupled.set_partial_callback(decoupled_partials.append)
    await decoupled.start()
    inner.schedule_partial(0.0, "authorized partial")
    inner.flush(0.0)
    grant.revoke()
    inner.schedule_partial(1.0, "after revoke")
    inner.flush(1.0)
    await decoupled.close()
    assert decoupled_partials == ["authorized partial"]


# ── 5. Turn assembly: 1.0 s pause merge, hesitation grace, voice onset restart, max wait cap ──────


async def test_turn_assembly_merges_1s_pauses_hesitation_and_honours_max_wait(tmp_path):
    bridge = ScriptedBridge(lambda kw: "Acknowledged.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    def utts() -> list[str]:
        return [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]

    # A) Hesitant ending waits > 0.8 s, merging a second final separated by a 1.0 s pause into one turn.
    t0 = clock.now
    stt.schedule_final(t0, "I checked the schedule, um")
    stt.schedule_final(t0 + 1.0, "and moved the meeting")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    assert utts() == []  # hesitant grace (1.8 s) still waiting past 0.8 s
    await _advance(clock, stt, 0.2)  # t0 + 1.1: second final arrived
    assert utts() == []
    await _advance(clock, stt, 0.8)  # t0 + 1.9: 0.8 s after second final
    await _wait_for(lambda: len(utts()) == 1 and not call.speaking)
    assert utts() == ["I checked the schedule, um and moved the meeting"]

    # B) Non-hesitant final + voice onset during grace merges a final arriving 1.0 s later.
    t1 = clock.now
    stt.schedule_final(t1, "Check the flights")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.5)
    assert utts() == ["I checked the schedule, um and moved the meeting"]
    await handle.feed_frames(const_frame(8000), 20)  # voice onset at t1 + 0.5 restarts grace!
    await _advance(clock, stt, 0.5)  # t1 + 1.0
    stt.schedule_final(clock.now, "for Friday morning")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(utts()) == 2 and not call.speaking)
    assert utts()[-1] == "Check the flights for Friday morning"

    # C) Hesitant ending ("because") waits longer than non-hesitant (0.8 s vs 1.8 s).
    t2 = clock.now
    stt.schedule_final(t2, "I wanted to ask because")
    stt.flush(clock.now)
    await _advance(clock, stt, 1.2)
    assert len(utts()) == 2  # still waiting past 0.8 s
    await _advance(clock, stt, 0.7)  # t2 + 1.9 >= 1.8 s
    await _wait_for(lambda: len(utts()) == 3 and not call.speaking)
    assert utts()[-1] == "I wanted to ask because"

    # D) Max wait cap (4.0 s) is strictly honoured even with repeated hesitant finals.
    t3 = clock.now
    stt.schedule_final(t3, "One...")
    stt.schedule_final(t3 + 1.2, "two...")
    stt.schedule_final(t3 + 2.4, "three...")
    stt.schedule_final(t3 + 3.5, "four...")
    stt.flush(clock.now)
    await _advance(clock, stt, 3.8)
    assert len(utts()) == 3
    await _advance(clock, stt, 0.3)  # t3 + 4.1 >= max_wait (4.0 s), well before 3.5 + 1.8 = 5.3
    await _wait_for(lambda: len(utts()) == 4 and not call.speaking)
    assert utts()[-1] == "One... two... three... four..."

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


# ── 6. Talking during Hermes generation: hold, filler speaks, real words drop stale & merge ──────


async def test_owner_talks_during_generation_drops_stale_and_submits_merged_once(tmp_path, caplog):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "Check the weather":
            turn1_started.set()
            await release_turn1.wait()
            return "It is sunny in London."
        if kw["text"] == "Check the weather actually in Lisbon":
            return "It is 22 degrees in Lisbon."
        return "Unexpected."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "Check the weather")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

        # Owner keeps talking while Hermes is still generating.
        stt.schedule_final(clock.now + 0.1, "actually in Lisbon")
        await _advance(clock, stt, 0.2)
        release_turn1.set()

        # Advance past grace for the added words; stale reply is dropped unheard, merged turn submitted once.
        await _advance(clock, stt, 0.9)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert bridge.max_in_flight == 1
    utt_subs = [(s["submission_id"], s["text"]) for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert [t for _, t in utt_subs] == ["Check the weather", "Check the weather actually in Lisbon"]
    assert len({sid for sid, _ in utt_subs}) == 2
    assert "It is sunny in London." not in synth.texts  # stale reply dropped unheard
    assert "It is 22 degrees in Lisbon." in synth.texts
    assert "rtc_turns generation_hold=dropped_stale" in caplog.text
    assert store.pending_admissions(rec.call_id) == []


async def test_filler_only_during_generation_still_speaks_held_reply(tmp_path):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return "It is sunny in London."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "Check the weather")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    stt.schedule_final(clock.now + 0.1, "um")
    await _advance(clock, stt, 0.2)
    release_turn1.set()
    await _advance(clock, stt, 2.0)  # wait out hesitant grace on "um"
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    utt_subs = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert utt_subs == ["Check the weather"]
    assert "It is sunny in London." in synth.texts


# ── 7. Never lose the place: bounded remainder in voice_context, cleared at call end ─────────────


async def test_interrupted_remainder_in_next_voice_context_bounded_and_cleared_at_end(tmp_path, caplog):
    long_reply = " ".join(f"Segment {i} covers the project milestone." for i in range(40))
    assert len(long_reply) > 1500

    def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "explain everything":
            return long_reply
        if kw["text"] == "go on":
            return "As I was saying, here is the rest."
        return "Final short answer."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 2:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent

    with caplog.at_level(logging.DEBUG, logger="matrix_caller"):
        stt.schedule_final(clock.now, "explain everything")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

        # Confirmed barge-in via energy onset + 2-word partial.
        await handle.feed_frames(const_frame(8000), 20)
        clock.advance(0.4)
        release_mid.set()
        handle.on_sent = None
        await _tick(4)
        stt.schedule_partial(clock.now + 0.1, "wait hold on")
        await _advance(clock, stt, 0.2)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

        assert len(call.interrupted_remainder) > 400
        assert "Segment 39" not in caplog.text  # remainder never logged

        # Next turn receives the bounded interruption note in voice_context.
        stt.schedule_final(clock.now, "go on")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)

        go_on = [s for s in bridge.submissions if s["text"] == "go on"][0]
        assert go_on["interrupted"] is True
        vc = go_on["voice_context"]
        assert "Previous reply was interrupted" in vc
        assert "Not yet spoken" in vc
        assert "..." in vc and "Segment 39" not in vc  # remainder is strictly bounded
        assert len(vc) < 2500
        assert call.interrupted_remainder == ""  # cleared after uninterrupted follow-up

        # Interrupt a second reply and end the call immediately: remainder must be cleared in memory at call end.
        reply2_start = len(handle.sent)
        reached2 = asyncio.Event()
        release2 = asyncio.Event()

        async def on_sent2(count: int, _frame: bytes) -> None:
            if count == reply2_start + 2:
                reached2.set()
                await release2.wait()

        handle.on_sent = on_sent2
        stt.schedule_final(clock.now, "explain everything")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached2.wait(), timeout=3.0)
        await handle.feed_frames(const_frame(8000), 20)
        clock.advance(0.4)
        release2.set()
        handle.on_sent = None
        await _tick(4)
        stt.schedule_partial(clock.now + 0.1, "stop right there")
        await _advance(clock, stt, 0.2)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 4 and not call.speaking)
        assert call.interrupted_remainder != ""

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert call.interrupted_remainder == "" and call.interrupted_heard == ""


async def test_withheld_reply_interrupted_never_stores_secret_remainder(tmp_path):
    def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "check status":
            return "Your salary is 80k and your password is hunter2."
        return "Okay."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 5:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "check status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)

    await handle.feed_frames(const_frame(8000), 20)
    clock.advance(0.4)
    release.set()
    handle.on_sent = None
    await _tick(4)
    stt.schedule_partial(clock.now + 0.1, "never mind stop")
    await _advance(clock, stt, 0.2)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    assert call.interrupted_remainder == ""
    assert all("80k" not in t and "hunter2" not in t for t in synth.texts)
    assert REDIRECT_TEXT in synth.texts

    stt.schedule_final(clock.now, "what were you saying")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)
    nxt = [s for s in bridge.submissions if s["text"] == "what were you saying"][0]
    assert "80k" not in nxt["voice_context"] and "hunter2" not in nxt["voice_context"]

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


# ── 8. Guard regression checks ────────────────────────────────────────────────────────────────────


def test_spoken_amount_regex_and_guard_distinguish_counts_from_money():
    assert policy_mod._SPOKEN_AMOUNT.search("a thousand calls") is None
    assert policy_mod._SPOKEN_AMOUNT.search("five hundred sales calls") is None
    assert policy_mod._SPOKEN_AMOUNT.search("two million rows") is None
    assert policy_mod._SPOKEN_AMOUNT.search("5 grand") is not None
    assert policy_mod._SPOKEN_AMOUNT.search("five thousand dollars") is not None
    assert policy_mod._SPOKEN_AMOUNT.search("$5 thousand") is not None

    assert INFO.speakable("a thousand calls").speak is True
    assert INFO.speakable("Your team made a thousand sales calls last month.").speak is True
    assert INFO.speakable("$5,000 in your account").speak is False
    assert INFO.speakable("your salary is 80k").speak is False


# ── 9. Realtime off keeps legacy pipeline untouched except shared turn-taking improvements ────────


def test_realtime_off_leaves_streaming_pipeline_disabled(tmp_path):
    from test_b1_elevenlabs_tts import FakeRecognizer, FakeSynthesizer, _raw_settings

    # Verify service.build_service_realtime still returns None when speech.realtime is off,
    # even when speech.turns is explicitly configured.
    settings = load_settings({
        **_raw_settings(speech_overrides={"realtime": "off"}),
        "speech": {
            "prompt_pack_dir": "speech/prompts",
            "vosk_model_dir": "speech/vosk",
            "espeak_root": "speech/espeak",
            "realtime": "off",
            "turns": {"turn_grace_s": 0.9},
        },
    })
    assert settings.turns.turn_grace_s == 0.9
    assert settings.speech.get("realtime") == "off"
    assert service.build_service_realtime(
        types.SimpleNamespace(speech_realtime=False), FakeSynthesizer(()), lambda: FakeRecognizer(), INFO
    ) is None


# ── 10. Regressions: non-filler playback finals and immediate stop wakeups ──────────────────


async def test_one_word_utterance_during_playback_tail_is_preserved_not_dropped(tmp_path):
    bridge = ScriptedBridge(lambda kw: "Longer reply." if kw["text"] == "explain" else "First reply.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached_mid = asyncio.Event()
    release_mid = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 10:
            reached_mid.set()
            await release_mid.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "start")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached_mid.wait(), timeout=3.0)

    # Single real word arrives while playback is still running (below barge_min_words=2):
    # must not barge in, and must be preserved once playback finishes.
    stt.schedule_final(clock.now, "explain")
    stt.flush(clock.now)
    await _tick(4)
    assert not call.barge.is_set()
    release_mid.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    assert store.replies(rec.call_id)[1]["interrupted"] is False

    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)
    utt_subs = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert utt_subs == ["start", "explain"]

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


@pytest.mark.parametrize("ending, expected", [
    ("hangup", "completed"),
    ("cancel", "cancelled"),
    ("thread_revoked", "thread_revoked"),
])
@pytest.mark.parametrize("phase", ["paused_playback", "turn_grace"])
async def test_ending_during_paused_playback_or_turn_grace_exits_immediately(tmp_path, ending, expected, phase):
    bridge = ScriptedBridge(lambda kw: "Reply text that is paused mid-speech.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    if phase == "paused_playback":
        reply_start = len(handle.sent)
        reached = asyncio.Event()
        release = asyncio.Event()

        async def on_sent(count: int, _frame: bytes) -> None:
            if count == reply_start + 10:
                reached.set()
                await release.wait()

        handle.on_sent = on_sent
        stt.schedule_final(clock.now, "tell me")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached.wait(), timeout=3.0)
        await handle.feed_frames(const_frame(8000), 20)  # enters paused confirmation wait
        assert call.barge_paused is True
        release.set()
        await _tick(4)
    else:
        stt.schedule_final(clock.now, "I was thinking...")
        stt.flush(clock.now)
        await _wait_for(lambda: call.last_final_text == "I was thinking..." and not call.pending_finals)

    # Fake clock is NOT advanced: stop must wake the wait immediately.
    if ending == "hangup":
        await handle.hangup()
    elif ending == "cancel":
        controller.cancel(rec.call_id)
    else:
        store.revoke_thread(session_ids=[ORIGIN.session_id], now=clock())

    await asyncio.wait_for(run_task, timeout=2.0)
    assert store.get(rec.call_id).status == expected


async def test_stt_eof_during_turn_grace_finishes_cleanly(tmp_path):
    bridge = ScriptedBridge(lambda kw: "Noted.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "I was thinking...")
    stt.flush(clock.now)
    await _wait_for(lambda: call.last_final_text == "I was thinking..." and not call.pending_finals)
    await stt.close()  # next_final() returns None without advancing the fake clock

    await asyncio.wait_for(run_task, timeout=2.0)
    assert store.get(rec.call_id).status == "completed"
    utt_subs = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert utt_subs == ["I was thinking..."]


# ── 11. Turn-assembly timing tests: (partial-aware waits, uncapped hold, greeting hold, call replay), -, LOWs ──


async def test_h1_partials_every_300ms_hold_reply_past_4s_cap_until_final_1_35s_after_last_partial(tmp_path):
    """Timeline: partials every 0.3 s, reply ready mid-sentence, owner talks > 4 s past reply,
    committed final arrives 1.35 s after last partial -> reply stays held, stale dropped, merged once."""
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "Check the calendar":
            turn1_started.set()
            await release_turn1.wait()
            return "Stale answer."
        return "Fresh merged answer."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "Check the calendar")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # Establish quiet room floor, then emit real-word partials with soft voice energy every 0.3 s spanning 6.0 s;
    # release turn 1 mid-sentence at +1.2 s.
    await handle.feed_frames(const_frame(100), 1)
    t_speech = clock.now
    for idx in range(20):
        stt.schedule_partial(t_speech + 0.3 * (idx + 1), f"and also check item {idx}")
    await _advance(clock, stt, 1.2, voice_handle=handle)
    release_turn1.set()

    # Advance through the rest of the 6.0 s of partials (4.8 s after reply was ready -> past 4 s cap!).
    await _advance(clock, stt, 4.8, voice_handle=handle)
    assert "Stale answer." not in synth.texts  # held past turn_max_wait_s while real-word partials arrive!

    # Wait 1.1 s of silence after last partial (past 0.8 s turn_grace_s, before 1.35 s final): STILL held!
    await _advance(clock, stt, 1.1)
    assert "Stale answer." not in synth.texts

    # Committed final arrives 1.35 s after last partial (t_speech + 6.0 + 1.35).
    stt.schedule_final(t_speech + 7.35, "and also check Friday and Saturday")
    await _advance(clock, stt, 0.3)  # crosses 7.35
    await _advance(clock, stt, 0.9)  # grace after final
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Stale answer." not in synth.texts
    assert "Fresh merged answer." in synth.texts
    utts = [s for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert [s["text"] for s in utts] == [
        "Check the calendar",
        "Check the calendar and also check Friday and Saturday",
    ]
    # Hermes is told in voice_context that its previous reply was never heard.
    assert "previous reply was not spoken" in utts[1]["voice_context"].lower()
    assert utts[1]["interrupted"] is False


async def test_h1_evidence_call_replay_first_two_cut_replies(tmp_path):
    """Replay the timing shapes of the first two cut replies from evidence/call-2026-12-27.txt
    (3272.2 s mid-sentence release and 3281.0 s >4 s hesitant utterance) and verify neither cuts."""
    cut1_started, cut1_release = asyncio.Event(), asyncio.Event()
    cut2_started, cut2_release = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        t = kw["text"]
        if t == "first prompt":
            cut1_started.set()
            await cut1_release.wait()
            return "Stale reply one that would have been cut at 5 chars."
        if "first prompt" in t:
            return "Complete answer one."
        if t == "second prompt":
            cut2_started.set()
            await cut2_release.wait()
            return "Stale reply two that would have been cut at 15 chars."
        return "Complete answer two."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    # Cut #1 shape (3272.2 s -> 3273.6 s): reply ready mid-sentence, final arrives 1.35 s after last partial.
    await handle.feed_frames(const_frame(100), 1)
    stt.schedule_final(clock.now, "first prompt")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(cut1_started.wait(), timeout=3.0)
    t1 = clock.now
    stt.schedule_partial(t1 + 0.3, "wait I meant")
    stt.schedule_partial(t1 + 0.6, "wait I meant the second one")
    await _advance(clock, stt, 0.65, voice_handle=handle)
    cut1_release.set()
    await _advance(clock, stt, 1.0)  # +1.05 s after last partial (would have released early at 0.8 s before H1!)
    assert "Stale reply one that would have been cut at 5 chars." not in synth.texts
    stt.schedule_final(t1 + 1.95, "wait I meant the second one")  # 1.35 s after last partial
    await _advance(clock, stt, 1.3)
    await _wait_for(lambda: "Complete answer one." in synth.texts and not call.speaking)
    assert store.replies(rec.call_id)[-1]["interrupted"] is False

    # Cut #2 shape (3281.0 s -> 3288.2 s): 32-word utterance running 6 s past reply completion + 1.35 s silence.
    stt.schedule_final(clock.now, "second prompt")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(cut2_started.wait(), timeout=3.0)
    t2 = clock.now
    for i in range(22):
        stt.schedule_partial(t2 + 0.3 * (i + 1), f"clause number {i} still talking")
    await _advance(clock, stt, 0.7, voice_handle=handle)
    cut2_release.set()
    await _advance(clock, stt, 6.2, voice_handle=handle)  # > 4 s past reply ready
    assert "Stale reply two that would have been cut at 15 chars." not in synth.texts
    stt.schedule_final(t2 + 6.6 + 1.35, "long thirty two word follow up thought finished")
    await _advance(clock, stt, 2.2)
    await _wait_for(lambda: "Complete answer two." in synth.texts and not call.speaking)
    assert store.replies(rec.call_id)[-1]["interrupted"] is False

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "Stale reply one that would have been cut at 5 chars." not in synth.texts
    assert "Stale reply two that would have been cut at 15 chars." not in synth.texts


async def test_h1_greeting_held_while_owner_speaks_and_answers_words_directly(tmp_path):
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()

    class HeldOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            return BridgeReply(text="Your calendar is clear.", admission_id="adm_" + kw["submission_id"])

    bridge = HeldOpenerBridge()
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    await controller.start()
    run_task = asyncio.create_task(controller.run_once())
    await asyncio.wait_for(opener_started.wait(), timeout=3.0)
    call = controller._live[rec.call_id]

    await handle.feed_frames(const_frame(100), 1)
    t0 = clock.now
    stt.schedule_partial(t0 + 0.2, "hey check")
    stt.schedule_partial(t0 + 0.5, "hey check my calendar")
    await _advance(clock, stt, 0.55, voice_handle=handle)
    release_opener.set()
    await _advance(clock, stt, 1.0)
    assert "Hi, it's Hermes." not in synth.texts  # greeting stays held waiting for final!

    stt.schedule_final(t0 + 1.85, "hey check my calendar")  # 1.35 s after last partial
    await _advance(clock, stt, 1.3)
    await _wait_for(lambda: "Your calendar is clear." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Hi, it's Hermes." not in synth.texts
    utts = [s for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert [s["text"] for s in utts] == ["hey check my calendar"]
    assert utts[0]["interrupted"] is False
    assert "previous reply was not spoken" in utts[0]["voice_context"].lower()


async def test_h1_turn_assembly_waits_for_pending_partial_final_1_35s_later(tmp_path):
    bridge = ScriptedBridge(lambda kw: "Done.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    await handle.feed_frames(const_frame(100), 1)
    t0 = clock.now
    stt.schedule_final(t0, "Check the report")
    stt.schedule_partial(t0 + 0.5, "and also")
    stt.flush(clock.now)
    await _advance(clock, stt, 1.5, voice_handle=handle)  # 1.0 s after partial (> 0.8 s grace, < 1.8 s partial wait)
    assert [s for s in bridge.submissions if s["submission_id"].startswith("utt_")] == []

    stt.schedule_final(t0 + 1.85, "and also the budget")  # 1.35 s after partial
    await _advance(clock, stt, 1.3)
    await _wait_for(lambda: len([s for s in bridge.submissions if s["submission_id"].startswith("utt_")]) == 1)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    utts = [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert utts == ["Check the report and also the budget"]


async def test_m1_two_word_partial_alone_stops_playback_and_logs_without_text(tmp_path, caplog):
    reply_text = "A reply that must stop immediately when a two-word partial arrives even without loud energy."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 8:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "start")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached.wait(), timeout=3.0)

        # Soft voice energy (RMS=400: above adaptive floor, below 700 pause threshold): barge_paused stays False,
        # yet 2-word partial stops playback immediately with pause_ms=0.
        await handle.feed_frames(const_frame(400), 1)
        await _tick(2)
        assert call.barge_paused is False
        stt.schedule_partial(clock.now, "hold everything")
        stt.flush(clock.now)
        release.set()
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert store.replies(rec.call_id)[1]["interrupted"] is True
    assert "rtc_turns barge=confirmed source=partial words=2" in caplog.text
    assert "pause_ms=0" in caplog.text
    assert "hold everything" not in caplog.text


async def test_m2_acknowledgements_and_distant_single_word_finals_do_not_cut_playback(tmp_path):
    reply_text = "A steady explanation where backchannels and spaced single words must not cut playback."
    bridge = ScriptedBridge(lambda kw: reply_text if kw["text"] == "go" else "Confirmed.")
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 10:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "go")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)

    # Acknowledgements "Yeah" and "Okay" do not cut; two single real words > 2 s apart do not cut either.
    stt.schedule_final(clock.now, "Yeah")
    stt.flush(clock.now)
    await _tick(3)
    clock.advance(1.0)
    stt.schedule_final(clock.now, "Okay")
    stt.flush(clock.now)
    await _tick(3)
    clock.advance(0.5)
    stt.schedule_final(clock.now, "wait")
    stt.flush(clock.now)
    await _tick(3)
    clock.advance(2.5)  # > 2.0 s window
    stt.schedule_final(clock.now, "actually")
    stt.flush(clock.now)
    await _tick(4)
    assert not call.barge.is_set()
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    assert store.replies(rec.call_id)[1]["interrupted"] is False
    assert [IndexedSynth.frame_index(f) for f in handle.sent[reply_start:reply_start + synth.frame_count]] == list(
        range(synth.frame_count)
    )

    # Flush retained playback-tail finals, then confirm "Okay" still works as a standalone answer.
    await _advance(clock, stt, 1.0)
    await _wait_for(
        lambda: len([s for s in bridge.submissions if s["submission_id"].startswith("utt_")]) >= 2 and not call.speaking
    )
    before = len([s for s in bridge.submissions if s["submission_id"].startswith("utt_")])
    stt.schedule_final(clock.now, "Okay")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len([s for s in bridge.submissions if s["submission_id"].startswith("utt_")]) > before)
    assert bridge.submissions[-1]["text"] == "Okay"

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_m4_recognizer_crash_logs_exception_type_and_fails_call(tmp_path, caplog):
    class CrashingSTT(ScheduledSTT):
        async def next_final(self) -> str | None:
            raise RuntimeError("sensitive_internal_detail")

    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(ORIGIN, recipient="owner", reason="crash test", now=clock())
    handle = ControlledHandle()
    bridge = ScriptedBridge()
    controller = CallController(
        store=store,
        settings=_make_settings(),
        verifier=GrantingVerifier(),
        transport=ControlledTransport(handle),
        prompts=PACK,
        digit_recognizer_factory=FakeDigits,
        stt_factory=CrashingSTT,
        synth=IndexedSynth(),
        info=INFO,
        bridge=bridge,
        clock=clock,
        frame_pacing_s=0.0,
        post_auth_guard_s=0.0,
        poll_s=0.002,
    )
    with caplog.at_level(logging.ERROR, logger="matrix_caller.controller"):
        await controller.start()
        await asyncio.wait_for(controller.run_once(), timeout=5.0)

    assert store.get(rec.call_id).status == "failed"
    assert "RuntimeError" in caplog.text
    assert "sensitive_internal_detail" not in caplog.text


async def test_low_sound_labels_ignored_and_non_latin_redirected_not_dropped(tmp_path):
    reply_text = "Reply that ignores sound labels and redirects non-Latin speech."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached = asyncio.Event()
    release = asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 10:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "start")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)

    # Sound labels in parens/brackets do not cut playback and never become turns.
    stt.schedule_partial(clock.now, "(background noise)")
    stt.schedule_final(clock.now, "[music playing]")
    stt.flush(clock.now)
    await _tick(4)
    assert not call.barge.is_set()
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    assert store.replies(rec.call_id)[1]["interrupted"] is False

    # Non-Latin transcript is NOT treated as filler; it flows to classify_request and speaks REDIRECT_TEXT.
    stt.schedule_final(clock.now, "Привет мир")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: REDIRECT_TEXT in synth.texts)
    assert all("Привет" not in s["text"] for s in bridge.submissions)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_heard_prefix_counts_played_frames_not_tts_startup_delay(tmp_path):
    class SlowStartSynth(IndexedSynth):
        async def synthesize(self, text: str):
            self.texts.append(text)
            if text == "Hi, it's Hermes.":
                yield const_frame(10)
                return
            await asyncio.sleep(0.35)  # TTS startup latency must not count as heard characters
            yield b"".join(self.make_frame(i) for i in range(20))

    reply_text = "One two three four five six seven eight nine ten eleven twelve."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(
        tmp_path, bridge=bridge, synth=SlowStartSynth()
    )
    controller.frame_pacing_s = 0.02
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached = asyncio.Event()

    def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 2:
            reached.set()
            call.barge.set()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "go")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    # 2 played frames = 40 ms -> int(0.04 * 16) = 0 chars (not 0.35 * 16 = 5+ chars from startup delay).
    assert len(store.replies(rec.call_id)[1]["heard"]) <= 1

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_interrupted_note_survives_intermediate_turn_until_continue_or_two_turns(tmp_path):
    long_reply = " ".join(f"Point {i} about the release plan." for i in range(30))

    def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "explain":
            return long_reply
        if kw["text"] == "hold on a second":
            return "Sure, take your time."
        return "Okay."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached, release = asyncio.Event(), asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 2:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "explain")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "wait hold on")
    stt.flush(clock.now)
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    assert call.interrupted_remainder != ""

    # Turn 2 ("hold on a second") does not ask to continue -> note survives into Turn 3 ("go on").
    stt.schedule_final(clock.now, "hold on a second")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)
    assert call.interrupted_remainder != ""

    stt.schedule_final(clock.now, "go on")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 4 and not call.speaking)
    go_on = [s for s in bridge.submissions if s["text"] == "go on"][0]
    assert "Not yet spoken" in go_on["voice_context"]
    assert call.interrupted_remainder == ""  # cleared once asked to continue

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_wait_loops_do_not_poll_sqlite_per_tick_or_per_chunk(tmp_path):
    bridge = ScriptedBridge(lambda kw: "Multi-chunk reply with zero per-chunk store reads.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    controller.poll_s = 0.05  # slow watcher poll so any hot-loop store.get calls stand out immediately
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    get_calls = 0
    orig_get = store.get

    def counting_get(call_id: str):
        nonlocal get_calls
        get_calls += 1
        return orig_get(call_id)

    store.get = counting_get  # type: ignore[method-assign]

    # Run a turn-grace wait (~20 steps) + 6-chunk playback (60 frames).
    stt.schedule_final(clock.now, "hello")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9, step=0.05)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    # Zero per-chunk / per-poll-tick store.get calls: only coarse turn boundaries + watcher poll_s.
    assert get_calls < 20

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_old_noise_during_generation_adds_zero_extra_delay(tmp_path):
    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return "Immediate reply."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # Brief noise early in generation, followed by 2.5 s of silence before reply finishes.
    await handle.feed_frames(const_frame(8000), 20)
    clock.advance(2.5)
    release_turn1.set()

    # Fake clock is NOT advanced after release: reply must speak immediately (no extra 0.8 s delay).
    await _wait_for(lambda: "Immediate reply." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


# ── 12. Noise and greeting tests: - ────────────────────────────────────────────────────────


async def test_n1_collect_turn_uses_30s_cap_with_partials_and_gives_last_final_grace(tmp_path):
    """_collect_turn uses the 30 s safety cap while real-word partials arrive (past 4 s),
    and once the committed final arrives it still gets its full grace to merge a follow-up final."""
    bridge = ScriptedBridge(lambda kw: "All captured.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    def utts() -> list[str]:
        return [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")]

    await handle.feed_frames(const_frame(100), 1)
    t0 = clock.now
    stt.schedule_final(t0, "First part")
    stt.flush(clock.now)
    await _tick(3)

    # Real-word partials stream every 0.3 s through t0 + 5.2 s (well past turn_max_wait_s = 4.0 s).
    for idx in range(17):
        stt.schedule_partial(t0 + 0.4 + 0.3 * idx, f"continuing thought {idx}")
    await _advance(clock, stt, 5.3, voice_handle=handle)
    assert utts() == []

    # Final 2 arrives 1.35 s after the last partial (t0 + 6.55 s).
    stt.schedule_final(t0 + 6.55, "and second part")
    await _advance(clock, stt, 1.3)  # clock.now = t0 + 6.60
    await _advance(clock, stt, 0.35)  # clock.now = t0 + 6.95 (0.4 s into Final 2's 0.8 s grace)
    assert utts() == []  # Final 2 must get its full grace instead of submitting immediately

    # Final 3 arrives inside Final 2's grace window and merges into the same single turn.
    stt.schedule_final(t0 + 7.05, "plus one more detail")
    await _advance(clock, stt, 1.0)
    await _wait_for(lambda: len(utts()) == 1 and not call.speaking)
    assert utts() == ["First part and second part plus one more detail"]

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


@pytest.mark.parametrize("phrase", ["Hello?", "Hi", "Hey", "Can you hear me?", "You there?"])
async def test_n2_short_greeting_check_during_opener_speaks_greeting_instead_of_dropping(tmp_path, caplog, phrase):
    """short greeting/check phrases during opener generation let the greeting speak instead of dropping it."""
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()

    class HeldOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            return BridgeReply(text="Answer.", admission_id="adm_" + kw["submission_id"])

    bridge = HeldOpenerBridge()
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await controller.start()
        run_task = asyncio.create_task(controller.run_once())
        await asyncio.wait_for(opener_started.wait(), timeout=3.0)
        call = controller._live[rec.call_id]

        stt.schedule_final(clock.now + 0.1, phrase)
        await _advance(clock, stt, 0.2)
        release_opener.set()
        await _advance(clock, stt, 1.0)
        await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "Hi, it's Hermes." in synth.texts
    assert [s for s in bridge.submissions if s["submission_id"].startswith("utt_")] == []
    assert "generation_hold=dropped_stale" not in caplog.text


async def test_n3_partial_without_recent_voice_energy_does_not_cut_playback(tmp_path):
    """a 2-word partial alone without recent voice energy above the adaptive floor does not cut playback."""
    reply_text = "A reply that ignores ghost partials when no recent voice energy was present."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached, release = asyncio.Event(), asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 10:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "go ahead")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)

    # Quiet ambient frames only (RMS=100 < voice_energy_threshold=200): partial must NOT cut playback.
    await handle.feed_frames(const_frame(100), 5)
    await _tick(2)
    stt.schedule_partial(clock.now, "hold everything")
    stt.flush(clock.now)
    await _tick(3)
    assert not call.barge.is_set()
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert store.replies(rec.call_id)[1]["interrupted"] is False
    assert [IndexedSynth.frame_index(f) for f in handle.sent[reply_start:]] == list(range(synth.frame_count))


async def test_n3_partial_cut_with_soft_voice_energy_resumes_reguarded_remainder_after_3s(tmp_path, caplog):
    """a partial cut with soft recent voice energy (pause_ms=0) resumes the re-guarded remainder
    if no committed final arrives within 3 s."""
    reply_text = "First part brief. Second segment must resume cleanly after three silent seconds."
    bridge = ScriptedBridge(lambda kw: reply_text)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    reply_start = len(handle.sent)
    reached, release = asyncio.Event(), asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 2:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "explain")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.9)
        await asyncio.wait_for(reached.wait(), timeout=3.0)

        await handle.feed_frames(const_frame(400), 1)  # above adaptive floor, below 700 pause threshold
        await _tick(2)
        stt.schedule_partial(clock.now, "wait hold on")
        stt.flush(clock.now)
        release.set()
        handle.on_sent = None
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
        assert call.interrupted_remainder != ""
        texts_after_cut = len(synth.texts)

        # Still silent at +2.5 s -> has not resumed yet.
        await _advance(clock, stt, 2.5)
        assert len(synth.texts) == texts_after_cut

        # Cross 3.0 s without any final -> re-guarded remainder resumes automatically.
        await _advance(clock, stt, 0.7)
        await _wait_for(lambda: len(synth.texts) > texts_after_cut and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "rtc_turns barge=confirmed source=partial words=3" in caplog.text
    assert "pause_ms=0" in caplog.text
    assert "rtc_turns barge=partial_no_final_resume" in caplog.text
    assert "Second segment" in synth.texts[-1]
    assert "Second segment" not in caplog.text  # remainder text is never logged
    assert call.interrupted_remainder == ""
    assert store.replies(rec.call_id)[1]["interrupted"] is False
    assert store.replies(rec.call_id)[1]["heard"] == reply_text
    assert call.interrupted == 0


def test_n4_vad_requires_60pct_loud_frames_and_learns_floor_after_two_false_alarms():
    """bridged VAD window requires ~60% loud frames, and two consecutive false alarms raise
    the learned noise floor so repeated intermittent noise stops triggering."""
    vad = EnergyVAD(threshold=700.0, min_speech_ms=400, rate=16000, floor_ratio=2.5, floor_alpha=0.02)
    quiet = const_frame(100, rate=16000)
    tap = const_frame(3000, rate=16000)
    for _ in range(15):
        assert vad.update(quiet) is False

    # 1 loud + 5 quiet (16.7% loud ratio) and 2 loud + 3 quiet (40% loud ratio) never reach 60%.
    for _ in range(30):
        assert vad.update(tap) is False
        for _ in range(5):
            assert vad.update(quiet) is False
    vad.reset()
    for _ in range(25):
        for _ in range(2):
            assert vad.update(tap) is False
        for _ in range(3):
            assert vad.update(quiet) is False
    vad.reset()

    # Two consecutive false alarms on intermittent bursts at 1500 RMS learn the noise floor.
    burst = const_frame(1500, rate=16000)
    assert [vad.update(burst) for _ in range(20)][-1] is True
    for _ in range(10):
        vad.update(quiet)
    vad.reject_onset()
    assert vad.noise_floor < 300.0  # first transient alone leaves floor low

    assert [vad.update(burst) for _ in range(20)][-1] is True
    for _ in range(10):
        vad.update(quiet)
    vad.reject_onset()
    assert vad.effective_threshold > 1500.0  # second consecutive false alarm learns the floor
    assert not any(vad.update(burst) for _ in range(25))

    # confirm_speech resets the consecutive false-alarm streak.
    vad2 = EnergyVAD(threshold=700.0, min_speech_ms=400, rate=16000, floor_ratio=2.5, floor_alpha=0.02)
    for _ in range(10):
        vad2.update(quiet)
    assert [vad2.update(burst) for _ in range(20)][-1] is True
    for _ in range(10):
        vad2.update(quiet)
    vad2.reject_onset()
    vad2.confirm_speech()
    assert [vad2.update(burst) for _ in range(20)][-1] is True
    for _ in range(10):
        vad2.update(quiet)
    vad2.reject_onset()
    assert vad2.noise_floor < 300.0  # streak reset by confirm_speech

    # Voice-energy flag is evaluated before floor initialization absorbs the first soft voice frame.
    vad_fresh = EnergyVAD(threshold=700.0, min_speech_ms=400, rate=16000, floor_ratio=2.5, floor_alpha=0.02)
    assert vad_fresh.update(const_frame(400, rate=16000)) is False
    assert vad_fresh.last_voice_energy is True
    vad_quiet = EnergyVAD(threshold=700.0, min_speech_ms=400, rate=16000, floor_ratio=2.5, floor_alpha=0.02)
    for _ in range(5):
        assert vad_quiet.update(quiet) is False
        assert vad_quiet.last_voice_energy is False
    assert vad_quiet.update(const_frame(400, rate=16000)) is False
    assert vad_quiet.last_voice_energy is True


async def test_low_voice_onset_refreshes_while_talking_and_partials_arrive(tmp_path):
    """LOW 1: ongoing voice onset refreshes while talking so a reply finishing > 0.8 s after initial
    onset stays held until partials/final arrive."""
    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "Check the calendar":
            turn1_started.set()
            await release_turn1.wait()
            return "Stale calendar answer."
        return "Fresh merged calendar answer."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "Check the calendar")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # Continuous speech for 1.0 s BEFORE the first partial arrives (> 0.8 s turn_grace_s).
    await handle.feed_frames(const_frame(8000), 20)
    for _ in range(5):
        clock.advance(0.2)
        await handle.feed_frames(const_frame(8000), 10)
        await _tick(2)
    release_turn1.set()
    await _tick(4)
    assert "Stale calendar answer." not in synth.texts  # held because onset kept refreshing!

    t_partial = clock.now + 0.1
    stt.schedule_partial(t_partial, "wait actually Friday")
    stt.schedule_final(t_partial + 1.35, "wait actually Friday")
    await _advance(clock, stt, 2.4)
    await _wait_for(lambda: "Fresh merged calendar answer." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "Stale calendar answer." not in synth.texts


async def test_low_fresh_onset_not_ignored_when_old_filler_is_pending(tmp_path):
    """LOW 2: an old pending 'um' must not cause a fresh voice onset during generation to be ignored."""
    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "Check status":
            turn1_started.set()
            await release_turn1.wait()
            return "Stale status answer."
        return "Merged status answer."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "Check status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # Old filler committed early in generation, then > 4 s silence, then a fresh voice onset right before reply.
    stt.schedule_final(clock.now + 0.1, "um")
    await _advance(clock, stt, 0.2)
    await _advance(clock, stt, 4.3)  # > turn_max_wait_s (4.0 s) past the old "um"
    await handle.feed_frames(const_frame(8000), 20)
    await _tick(2)
    clock.advance(0.1)
    release_turn1.set()
    await _advance(clock, stt, 0.3)
    assert "Stale status answer." not in synth.texts  # fresh onset honoured despite old pending "um"!

    t_p = clock.now + 0.1
    stt.schedule_partial(t_p, "actually check Friday")
    stt.schedule_final(t_p + 1.35, "actually check Friday")
    await _advance(clock, stt, 2.4)
    await _wait_for(lambda: "Merged status answer." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "Stale status answer." not in synth.texts


async def test_low_cut_greeting_keeps_place_in_next_voice_context(tmp_path):
    """LOW 3: cutting off the opening greeting keeps its heard prefix and unspoken remainder in voice_context."""
    greeting_text = "Good morning! I checked your calendar and your inbox and have three updates to share today."

    class LongGreetingBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                return BridgeReply(text=greeting_text, admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            return BridgeReply(text="Here are the three updates.", admission_id="adm_" + kw["submission_id"])

    bridge = LongGreetingBridge()
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)

    reached, release = asyncio.Event(), asyncio.Event()
    greeting_frames = 0

    async def on_sent(count: int, _frame: bytes) -> None:
        nonlocal greeting_frames
        live = controller._live.get(rec.call_id)
        if live is not None and live.speaking:
            greeting_frames += 1
            if greeting_frames == 2:
                reached.set()
                await release.wait()

    handle.on_sent = on_sent
    await controller.start()
    run_task = asyncio.create_task(controller.run_once())
    await asyncio.wait_for(reached.wait(), timeout=3.0)
    call = controller._live[rec.call_id]

    await handle.feed_frames(const_frame(8000), 20)
    clock.advance(0.4)
    release.set()
    handle.on_sent = None
    await _tick(4)
    stt.schedule_partial(clock.now + 0.1, "hold on wait")
    await _advance(clock, stt, 0.2)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 1 and not call.speaking)
    assert "three updates" in call.interrupted_remainder

    stt.schedule_final(clock.now, "go on")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    go_on = [s for s in bridge.submissions if s["text"] == "go on"][0]
    assert go_on["interrupted"] is True
    assert "Previous reply was interrupted" in go_on["voice_context"]
    assert "Not yet spoken" in go_on["voice_context"]
    assert "three updates" in go_on["voice_context"]

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_unclosed_sound_labels_and_mm_hmm_fillers(tmp_path):
    """LOW 4 & LOW 5: unclosed '(' / '[' sound labels do not count as words, and mm-hmm/mhm/uh-huh are fillers."""
    assert _strip_sound_labels("(background noise") == ""
    assert _strip_sound_labels("[music playing") == ""
    assert _barge_words("(background noise") == []
    assert _is_filler_only("mm-hmm") and _is_filler_only("mhm") and _is_filler_only("uh-huh")
    assert _is_greeting_check_only("Hello?") and _is_greeting_check_only("Can you hear me?")
    assert not _is_greeting_check_only("Hello check my calendar")

    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "start":
            turn1_started.set()
            await release_turn1.wait()
            return "Held reply that must survive mm-hmm and unclosed labels."
        return "Unexpected."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    stt.schedule_final(clock.now, "start")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # "mm-hmm" during generation must NOT drop the held reply.
    stt.schedule_final(clock.now + 0.1, "mm-hmm")
    await _advance(clock, stt, 0.2)

    reply_start = len(handle.sent)
    reached, release = asyncio.Event(), asyncio.Event()

    async def on_sent(count: int, _frame: bytes) -> None:
        if count == reply_start + 8:
            reached.set()
            await release.wait()

    handle.on_sent = on_sent
    release_turn1.set()
    await _advance(clock, stt, 2.0)  # wait out hesitant grace on "mm-hmm"
    await asyncio.wait_for(reached.wait(), timeout=3.0)

    # Unclosed sound label during playback (even with soft voice energy) must NOT cut playback.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "(background noise")
    stt.flush(clock.now)
    await _tick(3)
    assert not call.barge.is_set()
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "Held reply that must survive mm-hmm and unclosed labels." in synth.texts
    assert store.replies(rec.call_id)[1]["interrupted"] is False


async def test_low_watcher_store_error_keeps_base_cancelled_status(tmp_path):
    """LOW 6: a store error in _watch_events stops the call, revokes the grant, and keeps base's
    'cancelled' terminal status (not 'thread_revoked')."""
    bridge = ScriptedBridge(lambda kw: "Okay.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    orig_get = store.get
    raised_once = False

    def flaky_get(call_id: str):
        nonlocal raised_once
        if not raised_once:
            raised_once = True
            raise RuntimeError("sqlite busy")
        return orig_get(call_id)

    store.get = flaky_get  # type: ignore[method-assign]
    await asyncio.wait_for(run_task, timeout=3.0)
    store.get = orig_get  # type: ignore[method-assign]

    assert raised_once is True
    assert store.get(rec.call_id).status == "cancelled"
    assert call.grant is not None and not call.grant.valid_for(rec.call_id, handle.connection_id)


# ── 13. Voice-energy gate tests: (recent voice energy on waits) ────────────────────────────


async def test_n5_ghost_partials_without_voice_energy_do_not_extend_turn_assembly_or_held_reply(tmp_path):
    """partials without recent voice energy above the adaptive floor do not extend turn assembly
    and do not hold a finished reply."""
    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "First part":
            turn1_started.set()
            await release_turn1.wait()
            return "Immediate answer without ghost hold."
        return "Unexpected."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    # Quiet ambient floor only (RMS=100 < voice_energy_threshold=200).
    await handle.feed_frames(const_frame(100), 5)

    # Part A: ghost TV partials during turn assembly do NOT extend past turn_grace_s (0.8 s).
    t0 = clock.now
    stt.schedule_final(t0, "First part")
    for idx in range(6):
        stt.schedule_partial(t0 + 0.3 * (idx + 1), f"tv chatter line {idx}")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    # Part B: ghost TV partials during generation do NOT hold the finished reply.
    t1 = clock.now
    stt.schedule_partial(t1 + 0.1, "more tv chatter")
    stt.schedule_partial(t1 + 0.4, "still more tv chatter")
    await _advance(clock, stt, 0.2)
    release_turn1.set()
    await _wait_for(lambda: "Immediate answer without ghost hold." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["First part"]


def test_low_fix7_resume_split_word_and_sentence_boundaries():
    """LOW: resume steps back to sentence boundary if within 1 s (16 chars), else start of current word."""
    assert _resume_split_index("Alpha bravo charlie delta echo.", 10) == 0
    two_sent = "First part brief. Second segment must resume cleanly."
    assert two_sent[18:] == "Second segment must resume cleanly."
    assert _resume_split_index(two_sent, 24) == 18  # 6 chars after boundary (<= 16) -> sentence start
    long_sent = "Alpha bravo charlie delta echo foxtrot golf hotel."
    assert long_sent[31:] == "foxtrot golf hotel."
    assert _resume_split_index(long_sent, 34) == 31  # mid-"foxtrot" -> start of "foxtrot"


async def test_low_fix7_3s_resume_tied_to_cut_reply_and_respects_voice_onset(tmp_path):
    """LOW: 3 s resume is tied to the cut reply (dropped if another reply such as REDIRECT_TEXT plays since)
    and respects last_voice_onset_at so it does not start over ongoing speech."""
    reply_a = "Older reply remainder that must never resume after a redirect."
    reply_b = "Fresh reply that waits for voice onset before resuming cleanly."

    def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "first":
            return reply_a
        return reply_b

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    await handle.feed_frames(const_frame(100), 2)

    # Part A: cut Reply A, then trigger REDIRECT_TEXT and cut REDIRECT_TEXT -> Reply A must NOT resume.
    reply_start = len(handle.sent)
    reached, release = asyncio.Event(), asyncio.Event()

    async def pause_at_2(count: int, _frame: bytes) -> None:
        if count == reply_start + 2:
            reached.set()
            await release.wait()

    handle.on_sent = pause_at_2
    stt.schedule_final(clock.now, "first")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached.wait(), timeout=3.0)
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "wait hold on")
    stt.flush(clock.now)
    release.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    assert call.interrupted_remainder != ""

    # Sensitive request speaks REDIRECT_TEXT (record_remainder=False); cut it with a partial.
    redirect_start = len(handle.sent)
    reached_r, release_r = asyncio.Event(), asyncio.Event()

    async def pause_redirect(count: int, _frame: bytes) -> None:
        if count == redirect_start + 2:
            reached_r.set()
            await release_r.wait()

    handle.on_sent = pause_redirect
    stt.schedule_final(clock.now, "tell me my password")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached_r.wait(), timeout=3.0)
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "hold everything")
    stt.flush(clock.now)
    release_r.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)
    texts_after_redirect = len(synth.texts)
    await _advance(clock, stt, 3.5)
    assert len(synth.texts) == texts_after_redirect  # older Reply A did NOT resume!

    # Part B: cut Reply B with a partial, then trigger voice onset at +2.0 s -> resume waits until +5.0 s.
    b_start = len(handle.sent)
    reached_b, release_b = asyncio.Event(), asyncio.Event()

    async def pause_b(count: int, _frame: bytes) -> None:
        if count == b_start + 2:
            reached_b.set()
            await release_b.wait()

    handle.on_sent = pause_b
    stt.schedule_final(clock.now, "second")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(reached_b.wait(), timeout=3.0)
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "wait hold on")
    stt.flush(clock.now)
    release_b.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)
    texts_after_b = len(synth.texts)

    await _advance(clock, stt, 2.0)
    await handle.feed_frames(const_frame(8000), 20)  # voice onset at cut + 2.0 s
    await handle.feed_frames(const_frame(100), 10)   # reset VAD speech accumulation cleanly
    await _advance(clock, stt, 1.2)  # cut + 3.2 s (> 3.0 s from cut, < 3.0 s from voice onset)
    assert len(synth.texts) == texts_after_b  # did NOT resume over voice onset!

    await _advance(clock, stt, 2.0)  # cut + 5.2 s (> 3.0 s from voice onset)
    await _wait_for(lambda: len(synth.texts) > texts_after_b and not call.speaking)
    assert "Fresh reply" in synth.texts[-1]

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)


async def test_low_fix7_combined_greeting_checks_and_mhmm_uh_huh_fillers(tmp_path):
    """LOW: any sequence of greeting/check phrases lets the greeting play; mhmm and two-word 'uh huh' are fillers."""
    for phrase in (
        "Hey Hermes, can you hear me?",
        "Hello, hello, can you hear me?",
        "Hello, hello, hello?",
        "Hi there, are you there? Can you hear me?",
    ):
        assert _is_greeting_check_only(phrase), phrase
    assert not _is_greeting_check_only("Hello, check my calendar")
    assert _is_filler_only("mhmm") and _is_filler_only("uh huh") and _is_filler_only("mm hmm")
    assert not _is_filler_only("Huh?")

    opener_started, release_opener = asyncio.Event(), asyncio.Event()
    turn1_started, release_turn1 = asyncio.Event(), asyncio.Event()

    class Bridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_open")
            if kw["submission_id"].startswith("summary_"):
                return BridgeReply(text="Summary.", admission_id="adm_summary")
            turn1_started.set()
            await release_turn1.wait()
            return BridgeReply(text="Reply preserved past uh huh.", admission_id="adm_" + kw["submission_id"])

    bridge = Bridge()
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    await controller.start()
    run_task = asyncio.create_task(controller.run_once())
    await asyncio.wait_for(opener_started.wait(), timeout=3.0)
    call = controller._live[rec.call_id]

    stt.schedule_final(clock.now + 0.1, "Hey Hermes, can you hear me?")
    await _advance(clock, stt, 0.2)
    release_opener.set()
    await _advance(clock, stt, 1.0)
    await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not call.speaking)

    stt.schedule_final(clock.now, "status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.9)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)
    stt.schedule_final(clock.now + 0.1, "uh huh mhmm")
    await _advance(clock, stt, 0.2)
    release_turn1.set()
    await _advance(clock, stt, 2.0)
    await _wait_for(lambda: "Reply preserved past uh huh." in synth.texts and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["status"]


async def test_low_fix7_main_loop_store_error_logs_type_and_fails_call(tmp_path, caplog):
    """LOW: a store error in the main call loop logs its exception type and ends the call as 'failed' (as in base)."""
    bridge = ScriptedBridge(lambda kw: "Okay.")
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_call(tmp_path, bridge=bridge)
    controller.poll_s = 10.0  # keep _watch_events idle so the store error hits _stop_status in the main loop
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    orig_get = store.get
    raised_once = False

    def fail_main_loop(call_id: str):
        nonlocal raised_once
        if not raised_once:
            raised_once = True
            raise RuntimeError("secret_main_loop_detail")
        return orig_get(call_id)

    with caplog.at_level(logging.ERROR, logger="matrix_caller.controller"):
        store.get = fail_main_loop  # type: ignore[method-assign]
        stt.schedule_final(clock.now, "status")
        stt.flush(clock.now)
        await _tick(2)
        clock.advance(0.9)
        await asyncio.wait_for(run_task, timeout=3.0)
        store.get = orig_get  # type: ignore[method-assign]

    assert raised_once is True
    assert store.get(rec.call_id).status == "failed"
    assert "RuntimeError" in caplog.text
    assert "secret_main_loop_detail" not in caplog.text
