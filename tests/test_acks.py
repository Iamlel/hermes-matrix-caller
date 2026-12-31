"""Synthetic offline tests for local spoken acknowledgements (speech.acks), faster turn-taking
defaults, audio silence trimming / RMS normalisation, and the ``render-acks`` CLI subcommand.

Uses deterministic fake clock, fake bridge, fake synth/STT, and uniquely tagged 20 ms 48 kHz frames
(matching tests/test_turn_taking.py). No network, no real TTS/STT, no real secrets.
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
from pathlib import Path
from typing import Any

import pytest

from matrix_caller import service
from matrix_caller.audio import normalize_rms, read_wav, rms, trim_silence, write_wav
from matrix_caller.bridge import BridgeReply
from matrix_caller.config import AckSettings, ConfigError, Limits, TurnSettings, load_settings
from matrix_caller.controller import CallController, _barge_words, _is_ack_only, _normalize_phrase
from matrix_caller.policy import REDIRECT_TEXT
from matrix_caller.realtime import RealtimeScope, StreamBounds, StreamingSynthesizer
from matrix_caller.speech.acks import (
    ACK_PHRASES,
    MAX_ACK_DURATION_S,
    RENDER_PHRASES,
    TARGET_ACK_RMS,
    WARN_ACK_DURATION_S,
    AckClip,
    AckPack,
    AckPackError,
    load_ack_pack,
    render_ack_clips,
)
from matrix_caller.store import CallStore
from matrix_caller.transport.base import TRANSPORT_RATE
from test_turn_taking import (
    FRAME48_SAMPLES,
    INFO,
    ORIGIN,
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
    _start_to_post_auth,
    _tick,
    _wait_for,
    const_frame,
)

ACK_TAG_BASE = 0xA000


def _make_ack_frame(clip_idx: int, frame_idx: int) -> bytes:
    return struct.pack("<HH", ACK_TAG_BASE + clip_idx, frame_idx) + b"\x02\x00" * (FRAME48_SAMPLES - 2)


def _is_ack_frame(frame: bytes) -> bool:
    return len(frame) >= 4 and struct.unpack("<H", frame[:2])[0] >= ACK_TAG_BASE


def _ack_frame_info(frame: bytes) -> tuple[int, int]:
    tag, idx = struct.unpack("<HH", frame[:4])
    return tag - ACK_TAG_BASE, idx


def _make_ack_pack(count: int = 3, *, frames_per_clip: int = 6, seed: int = 1) -> AckPack:
    clips = tuple(
        AckClip(
            index=i,
            name=f"ack_{i}.wav",
            pcm=b"".join(_make_ack_frame(i, f) for f in range(frames_per_clip)),
            rate=TRANSPORT_RATE,
            phrase=ACK_PHRASES[i][1] if i < len(ACK_PHRASES) else "",
        )
        for i in range(count)
    )
    return AckPack(clips, rng=random.Random(seed))


def _sine(freq: float, rate: int, seconds: float, amp: int) -> bytes:
    n = int(rate * seconds)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def _make_settings(
    *,
    acks: dict[str, Any] | None = None,
    turns: dict[str, Any] | None = None,
    max_call_s: float = 60.0,
):
    raw: dict[str, Any] = {
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "auth": {"verifier": "none"},
        "transport": "loopback",
    }
    speech: dict[str, Any] = {}
    if acks is not None:
        speech["acks"] = acks
    if turns is not None:
        speech["turns"] = turns
    if speech:
        raw["speech"] = speech
    settings = load_settings(raw)
    return dataclasses.replace(settings, limits=Limits(ring_timeout_s=5.0, max_call_s=max_call_s, reply_timeout_s=5.0))


def _setup_ack_call(
    tmp_path: Path,
    *,
    acks_cfg: dict[str, Any] | None = None,
    acks: AckPack | Path | str | None = None,
    bridge: ScriptedBridge | None = None,
    synth: IndexedSynth | None = None,
    use_realtime: bool = False,
):
    clock = FakeClock()
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(ORIGIN, recipient="owner", reason="ack test", now=clock())
    effective_cfg = {"enabled": True, "delay_ms": 700, "min_gap_turns": 1} if acks_cfg is None else acks_cfg
    settings = _make_settings(acks=effective_cfg)
    handle = ControlledHandle()
    stt = ScheduledSTT()
    raw_synth = synth or IndexedSynth(frame_count=20, chunk_frames=10)
    scope = RealtimeScope(release_timeout_s=0.5) if use_realtime else None
    effective_synth: Any = (
        StreamingSynthesizer(raw_synth, scope=scope, info=INFO, bounds=StreamBounds(max_ahead_ms=2000))
        if scope is not None
        else raw_synth
    )
    effective_bridge = bridge or ScriptedBridge()
    effective_acks = _make_ack_pack() if acks is None else acks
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
        acks=effective_acks,
    )
    return controller, store, rec, handle, stt, raw_synth, effective_bridge, clock, scope


@pytest.fixture
def keep_umask():
    previous = os.umask(0o022)
    os.umask(previous)
    yield
    os.umask(previous)


# ── 1. New turn defaults and speech.acks config validation ────────────────────────────────────────


def test_new_turn_defaults_and_acks_config_validation():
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
    assert defaults.acks == AckSettings(enabled=False, dir="speech/acks", delay_ms=700, min_gap_turns=1)
    assert dict(defaults.speech) == {}

    custom = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "provider": "local",
            "acks": {"enabled": True, "dir": "custom/acks", "delay_ms": 200, "min_gap_turns": 0},
        },
    })
    assert custom.acks == AckSettings(enabled=True, dir="custom/acks", delay_ms=200, min_gap_turns=0)
    assert dict(custom.speech) == {"provider": "local"}

    upper = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {"acks": {"enabled": False, "dir": "acks", "delay_ms": 3000, "min_gap_turns": 5}},
    })
    assert upper.acks == AckSettings(enabled=False, dir="acks", delay_ms=3000, min_gap_turns=5)

    bad_cases: list[Any] = [
        "yes",
        [],
        True,
        123,
        {"unknown_key": 1},
        {"enabled": "true"},
        {"enabled": 1},
        {"enabled": None},
        {"dir": ""},
        {"dir": "   "},
        {"dir": 123},
        {"dir": True},
        {"dir": None},
        {"dir": "/abs/acks"},
        {"dir": "~/acks"},
        {"dir": "../escape"},
        {"dir": "speech/../escape"},
        {"dir": "speech\\acks"},
        {"dir": "speech/acks "},
        {"dir": "."},
        {"delay_ms": True},
        {"delay_ms": 700.0},
        {"delay_ms": "700"},
        {"delay_ms": 199},
        {"delay_ms": 0},
        {"delay_ms": -1},
        {"delay_ms": 3001},
        {"min_gap_turns": True},
        {"min_gap_turns": 1.0},
        {"min_gap_turns": "1"},
        {"min_gap_turns": -1},
        {"min_gap_turns": 6},
    ]
    for bad in bad_cases:
        with pytest.raises(ConfigError):
            load_settings({
                "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
                "default_recipient": "owner",
                "transport": "loopback",
                "speech": {"acks": bad},
            })


# ── 2. Slow reply -> one ack after delay_ms, then reply, history unaffected ───────────────────────


@pytest.mark.parametrize("use_realtime", [False, True], ids=["legacy", "realtime"])
async def test_slow_reply_plays_one_ack_after_delay_then_reply_history_unaffected(tmp_path, caplog, use_realtime):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    reply_text = "It is twenty two degrees and sunny."

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return reply_text

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, scope = _setup_ack_call(
        tmp_path, bridge=bridge, use_realtime=use_realtime
    )
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "check the weather")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)  # > 0.7 s turn_grace_s
        await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

        # Before 700 ms delay_ms: no ack yet.
        await _advance(clock, stt, 0.5)
        assert len(handle.sent) == after_opener

        # Cross 700 ms: exactly one ack clip (6 frames) plays.
        await _advance(clock, stt, 0.25)
        await _wait_for(lambda: len(handle.sent) == after_opener + 6 and not call.speaking)

        # Waiting another 2 s while Hermes still thinks must NOT play a second ack.
        await _advance(clock, stt, 2.0)
        assert len(handle.sent) == after_opener + 6
        assert len(store.replies(rec.call_id)) == 1  # only opener; ack is never stored as a reply

        # Reply finishes -> plays immediately after ack.
        release_turn1.set()
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    sent_after = handle.sent[after_opener:]
    ack_frames = sent_after[:6]
    reply_frames = sent_after[6:]
    assert all(_is_ack_frame(f) for f in ack_frames)
    clip_ids = {_ack_frame_info(f)[0] for f in ack_frames}
    assert len(clip_ids) == 1
    assert [_ack_frame_info(f)[1] for f in ack_frames] == list(range(6))
    assert [IndexedSynth.frame_index(f) for f in reply_frames] == list(range(synth.frame_count))

    rec_reply = store.replies(rec.call_id)[-1]
    assert rec_reply["heard"] == reply_text
    assert rec_reply["interrupted"] is False
    assert call.turns == 2  # opener + 1 real reply
    assert call.interrupted == 0
    assert call.last_interrupted is False
    assert call.history == ["Caller: check the weather", f"You (heard by caller): {reply_text}"]
    assert f"rtc_turns ack=played clip={next(iter(clip_ids))} after_ms=" in caplog.text
    if scope is not None:
        assert scope.last_metrics is not None and scope.last_metrics.truncations == 0


async def test_reply_ready_mid_ack_finishes_ack_then_starts_reply_no_gap(tmp_path):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    reached_mid_ack = asyncio.Event()
    release_mid_ack = asyncio.Event()
    reply_text = "Here is your calendar update."

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return reply_text

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    async def on_sent(count: int, frame: bytes) -> None:
        if count == after_opener + 3 and _is_ack_frame(frame):
            reached_mid_ack.set()
            await release_mid_ack.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "check my calendar")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    await _advance(clock, stt, 0.75)
    await asyncio.wait_for(reached_mid_ack.wait(), timeout=3.0)

    # Reply becomes ready mid-ack (after 3 of 6 ack frames).
    release_turn1.set()
    await _tick(4)
    assert len(handle.sent) == after_opener + 3  # reply waits for short ack to finish

    # Resume ack: remaining 3 ack frames play, followed immediately by all 20 reply frames.
    release_mid_ack.set()
    handle.on_sent = None
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    sent_after = handle.sent[after_opener:]
    assert len(sent_after) == 6 + synth.frame_count
    assert [_ack_frame_info(f)[1] for f in sent_after[:6]] == list(range(6))
    assert [IndexedSynth.frame_index(f) for f in sent_after[6:]] == list(range(synth.frame_count))
    assert store.replies(rec.call_id)[-1]["interrupted"] is False
    assert store.replies(rec.call_id)[-1]["heard"] == reply_text


# ── 3. Fast reply, consecutive turns (min_gap_turns), and no immediate repeat clip ───────────────


async def test_fast_reply_before_delay_plays_no_ack(tmp_path, caplog):
    bridge = ScriptedBridge(lambda kw: "Fast reply.")
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "what time is it")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    sent_after = handle.sent[after_opener:]
    assert not any(_is_ack_frame(f) for f in sent_after)
    assert [IndexedSynth.frame_index(f) for f in sent_after] == list(range(synth.frame_count))
    assert "rtc_turns ack=skipped reason=reply_ready" in caplog.text
    assert "ack=played" not in caplog.text


async def test_consecutive_turns_respect_min_gap_and_no_immediate_repeat_clip(tmp_path, caplog):
    started: list[asyncio.Event] = [asyncio.Event() for _ in range(3)]
    releases: list[asyncio.Event] = [asyncio.Event() for _ in range(3)]
    turn_idx = 0

    async def responder(kw: dict[str, Any]) -> str:
        nonlocal turn_idx
        i = turn_idx
        turn_idx += 1
        started[i].set()
        await releases[i].wait()
        return f"Answer {i + 1}."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(
        tmp_path,
        acks_cfg={"enabled": True, "delay_ms": 700, "min_gap_turns": 1},
        acks=_make_ack_pack(count=2, frames_per_clip=4, seed=7),
        bridge=bridge,
    )
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    clips_played: list[int] = []
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        for i in range(3):
            before = len(handle.sent)
            stt.schedule_final(clock.now, f"question number {i + 1}")
            stt.flush(clock.now)
            await _advance(clock, stt, 0.8)
            await asyncio.wait_for(started[i].wait(), timeout=3.0)
            await _advance(clock, stt, 0.8)
            if i != 1:
                await _wait_for(lambda b=before: len(handle.sent) == b + 4 and not call.speaking)
                ack_frames = [f for f in handle.sent[before:] if _is_ack_frame(f)]
                assert len(ack_frames) == 4
                clips_played.append(_ack_frame_info(ack_frames[0])[0])
            else:
                await _tick(4)
                assert not any(_is_ack_frame(f) for f in handle.sent[before:])
            releases[i].set()
            await _wait_for(lambda n=i + 2: len(store.replies(rec.call_id)) >= n and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert len(clips_played) == 2
    assert clips_played[0] != clips_played[1]  # no immediate repeat clip
    assert "rtc_turns ack=skipped reason=min_gap" in caplog.text


async def test_min_gap_zero_never_repeats_previous_clip_across_many_turns(tmp_path):
    n_turns = 6
    started = [asyncio.Event() for _ in range(n_turns)]
    releases = [asyncio.Event() for _ in range(n_turns)]
    idx = 0

    async def responder(kw: dict[str, Any]) -> str:
        nonlocal idx
        i = idx
        idx += 1
        started[i].set()
        await releases[i].wait()
        return f"Reply {i}."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_ack_call(
        tmp_path,
        acks_cfg={"enabled": True, "delay_ms": 400, "min_gap_turns": 0},
        acks=_make_ack_pack(count=2, frames_per_clip=4, seed=42),
        bridge=bridge,
    )
    run_task, call = await _start_to_post_auth(controller, rec, bridge)

    clips_played: list[int] = []
    for i in range(n_turns):
        before = len(handle.sent)
        stt.schedule_final(clock.now, f"turn {i}")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await asyncio.wait_for(started[i].wait(), timeout=3.0)
        await _advance(clock, stt, 0.5)
        await _wait_for(lambda b=before: len(handle.sent) == b + 4 and not call.speaking)
        ack_frames = [f for f in handle.sent[before:] if _is_ack_frame(f)]
        clips_played.append(_ack_frame_info(ack_frames[0])[0])
        releases[i].set()
        await _wait_for(lambda n=i + 2: len(store.replies(rec.call_id)) >= n and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert len(clips_played) == n_turns
    for a, b in zip(clips_played, clips_played[1:], strict=False):
        assert a != b


# ── 4. Owner speaks during ack (barge-in) or before delay_ms ─────────────────────────────────────


async def test_owner_speaks_during_ack_pauses_stops_no_interrupted_flag_or_remainder(tmp_path, caplog):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    reached_mid_ack = asyncio.Event()
    release_mid_ack = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the weather":
            turn1_started.set()
            await release_turn1.wait()
            return "Stale weather reply."
        return "It is 22 degrees in Lisbon."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    async def on_sent(count: int, frame: bytes) -> None:
        if count == after_opener + 2 and _is_ack_frame(frame):
            reached_mid_ack.set()
            await release_mid_ack.wait()

    handle.on_sent = on_sent
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "check the weather")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

        await _advance(clock, stt, 0.75)
        await asyncio.wait_for(reached_mid_ack.wait(), timeout=3.0)

        # Owner starts speaking during the ack -> barge-in pauses the ack at frame 2.
        await handle.feed_frames(const_frame(8000), 20)
        clock.advance(0.4)
        assert call.barge_paused is True
        release_mid_ack.set()
        handle.on_sent = None
        await _tick(4)
        assert len(handle.sent) == after_opener + 2  # paused, no extra ack frames sent

        # 2+ real words confirm barge-in -> ack stops immediately with no interrupted flag or remainder.
        stt.schedule_partial(clock.now + 0.1, "actually check Lisbon")
        await _advance(clock, stt, 0.15)
        await _wait_for(lambda: not call.speaking)

        assert len(handle.sent) == after_opener + 2
        assert call.interrupted == 0
        assert call.last_interrupted is False
        assert call.interrupted_remainder == ""
        assert call.interrupted_heard == ""
        assert call.partial_cut_at == float("-inf")
        assert len(store.replies(rec.call_id)) == 1  # only opener so far

        # Release stale reply: generation hold merges owner's added words and submits once.
        release_turn1.set()
        stt.schedule_final(clock.now + 0.2, "actually check Lisbon")
        await _advance(clock, stt, 1.1)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "rtc_turns barge=confirmed" in caplog.text
    assert "Stale weather reply." not in synth.texts
    assert "It is 22 degrees in Lisbon." in synth.texts
    utts = [s for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert [u["text"] for u in utts] == ["check the weather", "check the weather actually check Lisbon"]
    assert utts[1]["interrupted"] is False
    assert "Previous reply was interrupted" not in utts[1]["voice_context"]


async def test_owner_speaking_before_delay_skips_ack(tmp_path, caplog):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        if kw["text"] == "check status":
            turn1_started.set()
            await release_turn1.wait()
            return "Stale status."
        return "Merged status."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, _, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        stt.schedule_final(clock.now, "check status")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

        # Owner starts talking at +300 ms and is still speaking past delay_ms (700 ms).
        await _advance(clock, stt, 0.3)
        await handle.feed_frames(const_frame(8000), 20)
        await _advance(clock, stt, 0.5)
        assert not any(_is_ack_frame(f) for f in handle.sent[after_opener:])

        release_turn1.set()
        stt.schedule_final(clock.now + 0.1, "for yesterday")
        await _advance(clock, stt, 1.0)
        await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "rtc_turns ack=skipped reason=owner_speaking" in caplog.text
    assert "ack=played" not in caplog.text


# ── 5. Hangup / cancel / revoke during ack stops immediately ─────────────────────────────────────


@pytest.mark.parametrize("ending, expected", [
    ("hangup", "completed"),
    ("cancel", "cancelled"),
    ("thread_revoked", "thread_revoked"),
])
async def test_hangup_cancel_and_revoke_during_ack_stop_immediately(tmp_path, ending, expected):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()
    reached_mid_ack = asyncio.Event()
    release_mid_ack = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return "Reply that must never be spoken."

    bridge = ScriptedBridge(responder)
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)
    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)

    async def on_sent(count: int, frame: bytes) -> None:
        if count == after_opener + 2 and _is_ack_frame(frame):
            reached_mid_ack.set()
            await release_mid_ack.wait()

    handle.on_sent = on_sent
    stt.schedule_final(clock.now, "check the logs")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)

    await _advance(clock, stt, 0.75)
    await asyncio.wait_for(reached_mid_ack.wait(), timeout=3.0)

    if ending == "hangup":
        await handle.hangup()
    elif ending == "cancel":
        controller.cancel(rec.call_id)
    else:
        store.revoke_thread(session_ids=[ORIGIN.session_id], now=clock())

    await _wait_for(lambda: call.ended.is_set() or call.cancel.is_set())
    release_mid_ack.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)

    # Stopped at once: only the 2 frames sent before stop; frames 2..5 never sent.
    assert len(handle.sent) == after_opener + 2

    release_turn1.set()
    await asyncio.wait_for(run_task, timeout=3.0)
    assert store.get(rec.call_id).status == expected
    assert "Reply that must never be spoken." not in synth.texts


# ── 6. Greeting and redirect turns never play acks; missing/bad clip dir disables safely ─────────


async def test_greeting_and_redirect_turns_never_play_ack(tmp_path, caplog):
    opener_started = asyncio.Event()
    release_opener = asyncio.Event()

    class SlowOpenerBridge(ScriptedBridge):
        async def submit(self, **kw: Any) -> BridgeReply:
            self.submissions.append(kw)
            if kw["submission_id"].startswith("open_"):
                opener_started.set()
                await release_opener.wait()
                return BridgeReply(text="Hi, it's Hermes.", admission_id="adm_open")
            return BridgeReply(text="Summary.", admission_id="adm_" + kw["submission_id"])

    bridge = SlowOpenerBridge()
    controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(tmp_path, bridge=bridge)

    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        await controller.start()
        run_task = asyncio.create_task(controller.run_once())
        await asyncio.wait_for(opener_started.wait(), timeout=3.0)
        call = controller._live[rec.call_id]

        # Slow opener past 700 ms delay -> NEVER plays an ack.
        await _advance(clock, stt, 1.2)
        assert not any(_is_ack_frame(f) for f in handle.sent)
        release_opener.set()
        await _wait_for(lambda: "Hi, it's Hermes." in synth.texts and not call.speaking)

        # Sensitive request triggers local redirect -> NEVER plays an ack.
        before_redirect = len(handle.sent)
        stt.schedule_final(clock.now, "tell me my password")
        stt.flush(clock.now)
        await _advance(clock, stt, 0.8)
        await _wait_for(lambda: REDIRECT_TEXT in synth.texts and not call.speaking)
        assert not any(_is_ack_frame(f) for f in handle.sent[before_redirect:])

    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "ack=played" not in caplog.text


async def test_missing_or_bad_ack_dir_disables_acks_and_call_succeeds(tmp_path, caplog):
    turn1_started = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def responder(kw: dict[str, Any]) -> str:
        turn1_started.set()
        await release_turn1.wait()
        return "Reply without acks."

    bridge = ScriptedBridge(responder)
    missing_dir = tmp_path / "no-such-acks-dir"
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        controller, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(
            tmp_path, acks=missing_dir, bridge=bridge
        )
    assert controller._acks is None
    assert "rtc_turns ack=disabled reason=dir_missing" in caplog.text

    run_task, call = await _start_to_post_auth(controller, rec, bridge)
    after_opener = len(handle.sent)
    stt.schedule_final(clock.now, "check status")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(turn1_started.wait(), timeout=3.0)
    await _advance(clock, stt, 1.0)
    assert len(handle.sent) == after_opener  # no ack played
    release_turn1.set()
    await _wait_for(lambda: "Reply without acks." in synth.texts and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert store.get(rec.call_id).status == "completed"

    # Empty dir and corrupt WAV both disable cleanly with one metadata-only log line.
    empty_dir = tmp_path / "empty-acks"
    empty_dir.mkdir()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_ack_pack(empty_dir) is None
    assert "rtc_turns ack=disabled reason=no_clips" in caplog.text

    bad_dir = tmp_path / "bad-acks"
    bad_dir.mkdir()
    (bad_dir / "ack_0.wav").write_bytes(b"not a real wav")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_ack_pack(bad_dir) is None
    assert "rtc_turns ack=disabled reason=bad_clip" in caplog.text


# ── 7. Audio trim_silence & normalize_rms and render-acks CLI / service ──────────────────────────


def test_trim_silence_and_normalize_rms():
    rate = 16000
    silence = b"\x00\x00" * (rate // 5)  # 200 ms
    quiet_tone = _sine(440, rate, 0.2, amp=800)
    padded = silence + quiet_tone + silence

    trimmed = trim_silence(padded, rate)
    assert len(trimmed) < len(padded)
    assert len(trimmed) >= len(quiet_tone)

    normalised = normalize_rms(trimmed, target_rms=3200.0)
    assert rms(normalised) == pytest.approx(3200.0, rel=0.05)

    loud_tone = _sine(440, rate, 0.2, amp=20000)
    attenuated = normalize_rms(loud_tone, target_rms=3200.0)
    assert rms(attenuated) == pytest.approx(3200.0, rel=0.05)

    assert trim_silence(silence, rate) == silence
    assert normalize_rms(silence, target_rms=3200.0) == silence


class _FakeRenderTTS:
    def __init__(self, *, sample_rate: int = 16000, amp: int = 700, pad_silence: bool = True) -> None:
        self.sample_rate = sample_rate
        self.amp = amp
        self.pad_silence = pad_silence
        self.texts: list[str] = []

    async def synthesize(self, text: str):
        self.texts.append(text)
        tone = _sine(400 + 20 * len(self.texts), self.sample_rate, 0.25, amp=self.amp)
        if self.pad_silence:
            pad = b"\x00\x00" * (self.sample_rate // 5)  # 200 ms silence on each side
            yield pad + tone + pad
        else:
            yield tone


async def test_render_acks_writes_modes_normalises_refuses_overwrite_and_local_fallback(tmp_path):
    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "provider": "elevenlabs",
            "voice_id": "VoiceId_Example123",
            "espeak_root": "speech/espeak",
            "acks": {"enabled": True, "dir": "speech/acks"},
        },
    })

    cloud_calls: list[tuple[str, str]] = []
    local_calls: list[Path] = []
    cloud_synth = _FakeRenderTTS(sample_rate=16000, amp=700, pad_silence=True)
    local_synth = _FakeRenderTTS(sample_rate=22050, amp=15000, pad_silence=True)

    def cloud_factory(key: str, voice_id: str):
        cloud_calls.append((key, voice_id))
        return cloud_synth

    def local_factory(espeak_path: Path):
        local_calls.append(espeak_path)
        return local_synth

    key = "sk_synthetic_render_key_0123456789"
    results = await service.render_service_acks(
        home,
        settings,
        {},
        local_only=False,
        force=False,
        secret_getter=lambda name: key if name == "ELEVENLABS_API_KEY" else None,
        cloud_factory=cloud_factory,
        local_factory=local_factory,
    )
    assert cloud_calls == [(key, "VoiceId_Example123")]
    assert local_calls == []
    assert [name for name, _ in results] == [f"{n}.wav" for n, _ in RENDER_PHRASES]
    assert cloud_synth.texts == [text for _, text in RENDER_PHRASES]

    acks_dir = home / "speech" / "acks"
    assert stat.S_IMODE(acks_dir.stat().st_mode) == 0o700
    for filename, duration_s in results:
        path = acks_dir / filename
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        pcm, rate = read_wav(path)
        assert rate == 16000
        # Silence trimmed: input was 0.65 s (0.2 + 0.25 + 0.2); trimmed should be < 0.40 s.
        assert 0.20 < duration_s < 0.40
        assert rms(pcm) == pytest.approx(TARGET_ACK_RMS, rel=0.1)

    pack = AckPack.load(acks_dir)
    assert len(pack) == len(ACK_PHRASES)

    # Without --force, skips all existing clips without calling TTS again.
    before_count = len(cloud_synth.texts)
    rerun_results = await service.render_service_acks(
        home,
        settings,
        {},
        local_only=False,
        force=False,
        secret_getter=lambda name: key if name == "ELEVENLABS_API_KEY" else None,
        cloud_factory=cloud_factory,
        local_factory=local_factory,
    )
    assert rerun_results == []
    assert len(cloud_synth.texts) == before_count

    # --local with --force uses eSpeak and NEVER queries the secret getter or cloud_factory.
    secret_lookups: list[str] = []

    def recording_secret(name: str):
        secret_lookups.append(name)
        return key

    local_results = await service.render_service_acks(
        home,
        settings,
        {},
        local_only=True,
        force=True,
        secret_getter=recording_secret,
        cloud_factory=cloud_factory,
        local_factory=local_factory,
    )
    assert secret_lookups == []
    assert local_calls == [home / "speech" / "espeak"]
    assert len(local_results) == len(RENDER_PHRASES)
    pcm0, rate0 = read_wav(acks_dir / "ack_0.wav")
    assert rate0 == 22050
    assert rms(pcm0) == pytest.approx(TARGET_ACK_RMS, rel=0.1)

    # Missing key without --local falls back to local eSpeak.
    fallback_dir = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "provider": "elevenlabs",
            "voice_id": "VoiceId_Example123",
            "espeak_root": "speech/espeak",
            "acks": {"dir": "speech/acks-fallback"},
        },
    })
    fallback_local_calls: list[Path] = []
    await service.render_service_acks(
        home,
        fallback_dir,
        {},
        local_only=False,
        force=False,
        secret_getter=lambda name: None,
        cloud_factory=cloud_factory,
        local_factory=lambda p: (fallback_local_calls.append(p) or _FakeRenderTTS(sample_rate=22050)),
    )
    assert fallback_local_calls == [home / "speech" / "espeak"]
    assert len(AckPack.load(home / "speech" / "acks-fallback")) == len(ACK_PHRASES)

    # render_ack_clips refuses symlinks even with force=True.
    sym_dir = tmp_path / "sym-acks"
    sym_dir.symlink_to(acks_dir)
    with pytest.raises(AckPackError) as exc_info:
        await render_ack_clips(sym_dir, _FakeRenderTTS(), force=True)
    assert exc_info.value.reason == "symlink"


def test_main_render_acks_cli_prints_only_filenames_and_durations_and_refuses_overwrite(
    tmp_path, monkeypatch, capsys, keep_umask
):
    from matrix_caller.speech import espeak_local

    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    binding = service.ProfileBinding(home, home / "plugin-data" / "matrix-caller")
    settings = load_settings({
        "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
        "default_recipient": "owner",
        "transport": "loopback",
        "speech": {
            "espeak_root": "speech/espeak",
            "acks": {"dir": "speech/acks"},
        },
    })
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: settings)
    monkeypatch.setattr(espeak_local, "EspeakLocal", lambda root: _FakeRenderTTS(sample_rate=22050))

    assert service.main(["render-acks", "--local"]) == 0
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.strip().splitlines() if line.strip()]
    assert len(lines) == len(RENDER_PHRASES)
    for line, (name, phrase) in zip(lines, RENDER_PHRASES, strict=True):
        assert line.startswith(f"{name}.wav ") and line.endswith("s")
        assert phrase not in out
    assert str(home) not in out

    # Second run without --force skips existing clips (no overwrites, exit 0).
    assert service.main(["render-acks", "--local"]) == 0
    assert capsys.readouterr().out.strip() == ""
    # With --force re-renders all clips.
    assert service.main(["render-acks", "--local", "--force"]) == 0
    force_lines = [line.strip() for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    assert len(force_lines) == len(RENDER_PHRASES)


# ── 8. Fix-2 tests: ack-word/echo handling, unconfirmed pause hold, provider gate, loader subset & cap ──


def _got_it_pack(frames_per_clip: int = 6) -> AckPack:
    return AckPack(
        (
            AckClip(
                index=4,
                name="ack_4.wav",
                pcm=b"".join(_make_ack_frame(4, f) for f in range(frames_per_clip)),
                rate=TRANSPORT_RATE,
                phrase="Got it.",
            ),
        )
    )


async def test_ack_words_after_ack_keep_reply_and_echo_discarded_while_real_sentence_and_no_ack_unchanged(tmp_path):
    # Pure acknowledgement words/phrases never count toward barge-in confirmation.
    for phrase in ("yeah", "okay", "right", "got it", "Got it.", "mm", "mhm", "sure", "one sec", "Hmm, one sec."):
        assert _barge_words(phrase) == [], phrase
        assert _is_ack_only(phrase) is True, phrase
    assert _barge_words("actually check Lisbon") == ["actually", "check", "lisbon"]
    assert _normalize_phrase("Got it!") == "got it"
    assert _normalize_phrase("Hmm, one sec.") == "hmm one sec"

    # A) "yeah" after "Got it." ack keeps the finished reply and is never submitted.
    t1_started, t1_release = asyncio.Event(), asyncio.Event()

    async def responder_a(kw: dict[str, Any]) -> str:
        t1_started.set()
        await t1_release.wait()
        return "It is sunny in Lisbon."

    bridge_a = ScriptedBridge(responder_a)
    ctrl, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(
        tmp_path / "case_a", acks=_got_it_pack(), bridge=bridge_a
    )
    run_task, call = await _start_to_post_auth(ctrl, rec, bridge_a)
    after_opener = len(handle.sent)
    stt.schedule_final(clock.now, "check the weather")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(t1_started.wait(), timeout=3.0)
    await _advance(clock, stt, 0.75)
    await _wait_for(lambda: len(handle.sent) == after_opener + 6 and not call.speaking)

    stt.schedule_final(clock.now + 0.1, "yeah")
    await _advance(clock, stt, 0.2)
    t1_release.set()
    await _advance(clock, stt, 0.9)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 2 and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)

    assert "It is sunny in Lisbon." in synth.texts
    assert store.replies(rec.call_id)[-1]["heard"] == "It is sunny in Lisbon."
    utts_a = [s["text"] for s in bridge_a.submissions if s["submission_id"].startswith("utt_")]
    assert utts_a == ["check the weather"]
    assert all("yeah" not in h.lower() for h in call.history)

    # B) Echo "got it" within 1.5 s of "Got it." ending is discarded: no barge-in, never reaches bridge/history.
    t2_started, t2_release = asyncio.Event(), asyncio.Event()
    reply_mid, release_reply_mid = asyncio.Event(), asyncio.Event()

    async def responder_b(kw: dict[str, Any]) -> str:
        t2_started.set()
        await t2_release.wait()
        return "Your calendar is clear today."

    bridge_b = ScriptedBridge(responder_b)
    ctrl_b, store_b, rec_b, handle_b, stt_b, synth_b, _, clock_b, _ = _setup_ack_call(
        tmp_path / "case_b", acks=_got_it_pack(), bridge=bridge_b
    )
    run_task_b, call_b = await _start_to_post_auth(ctrl_b, rec_b, bridge_b)
    after_opener_b = len(handle_b.sent)
    stt_b.schedule_final(clock_b.now, "check my calendar")
    stt_b.flush(clock_b.now)
    await _advance(clock_b, stt_b, 0.8)
    await asyncio.wait_for(t2_started.wait(), timeout=3.0)
    await _advance(clock_b, stt_b, 0.75)
    await _wait_for(lambda: len(handle_b.sent) == after_opener_b + 6 and not call_b.speaking)

    # Echo arrives 0.2 s after ack ends while Hermes still thinks.
    clock_b.advance(0.2)
    await handle_b.feed_frames(const_frame(400), 1)
    await _tick(2)
    partial_before = call_b.partial_seq
    stt_b.schedule_partial(clock_b.now, "Got it.")
    stt_b.schedule_final(clock_b.now, "got it")
    stt_b.flush(clock_b.now)
    await _tick(4)
    assert call_b.partial_seq == partial_before
    assert not call_b.pending_finals

    # Pause mid-reply at +0.5 s after ack end: echo "Got it." must NOT confirm barge-in.
    async def pause_reply(count: int, _frame: bytes) -> None:
        if count == after_opener_b + 6 + 4:
            reply_mid.set()
            await release_reply_mid.wait()

    handle_b.on_sent = pause_reply
    t2_release.set()
    await asyncio.wait_for(reply_mid.wait(), timeout=3.0)
    clock_b.advance(0.3)
    await handle_b.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt_b.schedule_partial(clock_b.now, "Got it")
    stt_b.schedule_final(clock_b.now, "Got it.")
    stt_b.flush(clock_b.now)
    await _tick(4)
    assert not call_b.barge.is_set()
    release_reply_mid.set()
    handle_b.on_sent = None
    await _wait_for(lambda: len(store_b.replies(rec_b.call_id)) >= 2 and not call_b.speaking)

    # Echo arrives idle at +0.7 s after ack end: discarded, never reaches bridge or history.
    clock_b.advance(0.2)
    stt_b.schedule_final(clock_b.now, "got it")
    stt_b.flush(clock_b.now)
    await _advance(clock_b, stt_b, 0.9)
    await handle_b.hangup()
    await asyncio.wait_for(run_task_b, timeout=5.0)

    assert store_b.replies(rec_b.call_id)[-1]["interrupted"] is False
    utts_b = [s["text"] for s in bridge_b.submissions if s["submission_id"].startswith("utt_")]
    assert utts_b == ["check my calendar"]
    assert all("got it" not in h.lower() for h in call_b.history)

    # C) Real sentence after an ack still drops the stale reply and submits the merged turn.
    t3_started, t3_release = asyncio.Event(), asyncio.Event()

    async def responder_c(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the weather":
            t3_started.set()
            await t3_release.wait()
            return "Stale London weather."
        return "Lisbon is sunny."

    bridge_c = ScriptedBridge(responder_c)
    ctrl_c, store_c, rec_c, handle_c, stt_c, synth_c, _, clock_c, _ = _setup_ack_call(
        tmp_path / "case_c", acks=_got_it_pack(), bridge=bridge_c
    )
    run_task_c, call_c = await _start_to_post_auth(ctrl_c, rec_c, bridge_c)
    after_opener_c = len(handle_c.sent)
    stt_c.schedule_final(clock_c.now, "check the weather")
    stt_c.flush(clock_c.now)
    await _advance(clock_c, stt_c, 0.8)
    await asyncio.wait_for(t3_started.wait(), timeout=3.0)
    await _advance(clock_c, stt_c, 0.75)
    await _wait_for(lambda: len(handle_c.sent) == after_opener_c + 6 and not call_c.speaking)

    stt_c.schedule_final(clock_c.now + 0.1, "actually check Lisbon instead")
    await _advance(clock_c, stt_c, 0.2)
    t3_release.set()
    await _advance(clock_c, stt_c, 0.9)
    await _wait_for(lambda: len(store_c.replies(rec_c.call_id)) >= 3 and not call_c.speaking)
    await handle_c.hangup()
    await asyncio.wait_for(run_task_c, timeout=5.0)

    assert "Stale London weather." not in synth_c.texts
    assert "Lisbon is sunny." in synth_c.texts
    utts_c = [s["text"] for s in bridge_c.submissions if s["submission_id"].startswith("utt_")]
    assert utts_c == ["check the weather", "check the weather actually check Lisbon instead"]

    # D) With NO ack played, "yeah" during generation keeps base behaviour (drops stale reply and merges).
    t4_started, t4_release = asyncio.Event(), asyncio.Event()

    async def responder_d(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the weather":
            t4_started.set()
            await t4_release.wait()
            return "Stale no-ack reply."
        return "Merged no-ack reply."

    bridge_d = ScriptedBridge(responder_d)
    ctrl_d, store_d, rec_d, handle_d, stt_d, synth_d, _, clock_d, _ = _setup_ack_call(
        tmp_path / "case_d", acks_cfg={"enabled": False}, acks=_got_it_pack(), bridge=bridge_d
    )
    run_task_d, call_d = await _start_to_post_auth(ctrl_d, rec_d, bridge_d)
    stt_d.schedule_final(clock_d.now, "check the weather")
    stt_d.flush(clock_d.now)
    await _advance(clock_d, stt_d, 0.8)
    await asyncio.wait_for(t4_started.wait(), timeout=3.0)
    stt_d.schedule_final(clock_d.now + 0.1, "yeah")
    await _advance(clock_d, stt_d, 0.2)
    t4_release.set()
    await _advance(clock_d, stt_d, 0.9)
    await _wait_for(lambda: len(store_d.replies(rec_d.call_id)) >= 3 and not call_d.speaking)
    await handle_d.hangup()
    await asyncio.wait_for(run_task_d, timeout=5.0)

    assert "Stale no-ack reply." not in synth_d.texts
    assert "Merged no-ack reply." in synth_d.texts
    utts_d = [s["text"] for s in bridge_d.submissions if s["submission_id"].startswith("utt_")]
    assert utts_d == ["check the weather", "check the weather yeah"]


async def test_unconfirmed_speech_during_ack_with_reply_waiting_holds_reply(tmp_path):
    # Part A: unconfirmed 1-word partial during ack with reply waiting -> reply held until final arrives.
    t1_started, t1_release = asyncio.Event(), asyncio.Event()
    mid_ack, release_mid_ack = asyncio.Event(), asyncio.Event()

    async def responder_a(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the weather":
            t1_started.set()
            await t1_release.wait()
            return "Stale weather reply."
        return "Fresh Lisbon reply."

    bridge_a = ScriptedBridge(responder_a)
    ctrl, store, rec, handle, stt, synth, _, clock, _ = _setup_ack_call(
        tmp_path / "part_a", acks=_got_it_pack(), bridge=bridge_a
    )
    run_task, call = await _start_to_post_auth(ctrl, rec, bridge_a)
    after_opener = len(handle.sent)

    async def pause_mid(count: int, frame: bytes) -> None:
        if count == after_opener + 3 and _is_ack_frame(frame):
            mid_ack.set()
            await release_mid_ack.wait()

    handle.on_sent = pause_mid
    stt.schedule_final(clock.now, "check the weather")
    stt.flush(clock.now)
    await _advance(clock, stt, 0.8)
    await asyncio.wait_for(t1_started.wait(), timeout=3.0)
    await _advance(clock, stt, 0.75)
    await asyncio.wait_for(mid_ack.wait(), timeout=3.0)

    # 1-word partial (< barge_min_words=2): unconfirmed, does not stop ack, but updates partial_seq.
    await handle.feed_frames(const_frame(400), 1)
    await _tick(2)
    stt.schedule_partial(clock.now, "wait")
    stt.flush(clock.now)
    await _tick(2)
    assert not call.barge.is_set()

    # Reply becomes ready while ack finishes; after ack ends, reply MUST stay held for the pending partial.
    t1_release.set()
    release_mid_ack.set()
    handle.on_sent = None
    await _wait_for(lambda: not call.speaking)
    await _advance(clock, stt, 0.8)
    assert "Stale weather reply." not in synth.texts

    stt.schedule_final(clock.now + 0.1, "wait actually check Lisbon")
    await _advance(clock, stt, 1.0)
    await _wait_for(lambda: len(store.replies(rec.call_id)) >= 3 and not call.speaking)
    await handle.hangup()
    await asyncio.wait_for(run_task, timeout=5.0)
    assert "Stale weather reply." not in synth.texts
    assert "Fresh Lisbon reply." in synth.texts

    # Part B: loud VAD onset on the last frame of the ack triggers post-last-frame pause check and holds waiting reply.
    t2_started, t2_release = asyncio.Event(), asyncio.Event()
    last_ack, release_last_ack = asyncio.Event(), asyncio.Event()

    async def responder_b(kw: dict[str, Any]) -> str:
        if kw["text"] == "check the schedule":
            t2_started.set()
            await t2_release.wait()
            return "Stale schedule reply."
        return "Fresh Friday reply."

    bridge_b = ScriptedBridge(responder_b)
    ctrl_b, store_b, rec_b, handle_b, stt_b, synth_b, _, clock_b, _ = _setup_ack_call(
        tmp_path / "part_b", acks=_got_it_pack(), bridge=bridge_b
    )
    run_task_b, call_b = await _start_to_post_auth(ctrl_b, rec_b, bridge_b)
    after_opener_b = len(handle_b.sent)

    async def pause_last(count: int, frame: bytes) -> None:
        if count == after_opener_b + 6 and _is_ack_frame(frame):
            last_ack.set()
            await release_last_ack.wait()

    handle_b.on_sent = pause_last
    stt_b.schedule_final(clock_b.now, "check the schedule")
    stt_b.flush(clock_b.now)
    await _advance(clock_b, stt_b, 0.8)
    await asyncio.wait_for(t2_started.wait(), timeout=3.0)
    await _advance(clock_b, stt_b, 0.75)
    await asyncio.wait_for(last_ack.wait(), timeout=3.0)

    await handle_b.feed_frames(const_frame(8000), 20)
    assert call_b.barge_paused is True
    t2_release.set()
    release_last_ack.set()
    handle_b.on_sent = None
    await _tick(6)
    # Still paused in post-last-frame check; waiting reply has NOT started.
    assert call_b.barge_paused is True
    assert "Stale schedule reply." not in synth_b.texts

    stt_b.schedule_partial(clock_b.now + 0.1, "hold on wait")
    stt_b.schedule_final(clock_b.now + 0.2, "hold on wait check Friday")
    await _advance(clock_b, stt_b, 1.1)
    await _wait_for(lambda: len(store_b.replies(rec_b.call_id)) >= 3 and not call_b.speaking)
    await handle_b.hangup()
    await asyncio.wait_for(run_task_b, timeout=5.0)
    assert "Stale schedule reply." not in synth_b.texts
    assert "Fresh Friday reply." in synth_b.texts


async def test_render_acks_uses_elevenlabs_only_when_provider_is_elevenlabs(tmp_path):
    home = (tmp_path / "profile").resolve()
    (home / "speech" / "espeak").mkdir(parents=True)
    key = "sk_synthetic_render_key_0123456789"

    for speech_cfg, subdir in (
        ({"provider": "local", "voice_id": "VoiceId_Example123", "espeak_root": "speech/espeak"}, "speech/acks-local"),
        ({"voice_id": "VoiceId_Example123", "espeak_root": "speech/espeak"}, "speech/acks-default"),
    ):
        settings = load_settings({
            "recipients": {"owner": {"matrix_user_id": "@owner:example.org"}},
            "default_recipient": "owner",
            "transport": "loopback",
            "speech": {**speech_cfg, "acks": {"dir": subdir}},
        })
        secret_lookups: list[str] = []
        cloud_calls: list[tuple[str, str]] = []
        local_calls: list[Path] = []

        def _secret(name: str, _lookups=secret_lookups):
            _lookups.append(name)
            return key

        def _cloud(k: str, v: str, _calls=cloud_calls):
            _calls.append((k, v))
            return _FakeRenderTTS(sample_rate=16000)

        def _local(p: Path, _calls=local_calls):
            _calls.append(p)
            return _FakeRenderTTS(sample_rate=22050)

        await service.render_service_acks(
            home,
            settings,
            {},
            local_only=False,
            force=False,
            secret_getter=_secret,
            cloud_factory=_cloud,
            local_factory=_local,
        )
        assert secret_lookups == []
        assert cloud_calls == []
        assert local_calls == [home / "speech" / "espeak"]


def test_ack_loader_known_names_only_subset_and_per_clip_bad_isolation(tmp_path, caplog):
    acks_dir = tmp_path / "subset-acks"
    acks_dir.mkdir()
    valid_pcm = _sine(440, 16000, 0.3, amp=3000)
    write_wav(acks_dir / "ack_0.wav", valid_pcm, 16000)
    write_wav(acks_dir / "ack_4.wav", valid_pcm, 16000)
    (acks_dir / "ack_1.wav").write_bytes(b"corrupt wav bytes")
    write_wav(acks_dir / "stray.wav", valid_pcm, 16000)
    write_wav(acks_dir / "ack_9.wav", valid_pcm, 16000)

    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        pack = AckPack.load(acks_dir)
    assert [c.name for c in pack.clips] == ["ack_0.wav", "ack_4.wav"]
    assert [c.index for c in pack.clips] == [0, 4]
    assert [c.phrase for c in pack.clips] == ["Mm.", "Got it."]
    assert "rtc_turns ack=clip_skipped clip=1 reason=bad_clip" in caplog.text

    # A directory containing only stray WAV files disables acks cleanly.
    stray_dir = tmp_path / "stray-only"
    stray_dir.mkdir()
    write_wav(stray_dir / "stray.wav", valid_pcm, 16000)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_ack_pack(stray_dir) is None
    assert "rtc_turns ack=disabled reason=no_clips" in caplog.text


async def test_ack_loader_1_2s_cap_and_render_acks_warns_over_0_8s(tmp_path, caplog):
    assert MAX_ACK_DURATION_S == pytest.approx(1.2)
    assert WARN_ACK_DURATION_S == pytest.approx(0.8)

    cap_dir = tmp_path / "cap-acks"
    cap_dir.mkdir()
    write_wav(cap_dir / "ack_0.wav", _sine(440, 16000, 1.1, amp=3000), 16000)
    write_wav(cap_dir / "ack_1.wav", _sine(440, 16000, 1.3, amp=3000), 16000)

    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        pack = AckPack.load(cap_dir)
    assert [c.name for c in pack.clips] == ["ack_0.wav"]
    assert "rtc_turns ack=clip_skipped clip=1 reason=too_long" in caplog.text

    too_long_only = tmp_path / "too-long-only"
    too_long_only.mkdir()
    write_wav(too_long_only / "ack_0.wav", _sine(440, 16000, 1.3, amp=3000), 16000)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        assert load_ack_pack(too_long_only) is None
    assert "rtc_turns ack=disabled reason=too_long" in caplog.text

    # render_ack_clips warns (clip filename + duration only, no phrase text) for clips > 0.8 s.
    class _LongRenderTTS:
        sample_rate = 16000

        async def synthesize(self, text: str):
            yield _sine(440, 16000, 0.95, amp=3000)

    warn_dir = tmp_path / "warn-render"
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="matrix_caller.speech.acks"):
        rendered = await render_ack_clips(warn_dir, _LongRenderTTS())
    assert len(rendered) == len(ACK_PHRASES)
    for stem, phrase in ACK_PHRASES:
        assert f"clip={stem}.wav duration_s=0.95" in caplog.text
        assert phrase not in caplog.text
