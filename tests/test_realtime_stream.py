"""Realtime speech prototype, unit level — SIMULATED: fake providers, synthetic PCM, real asyncio timing.

Covers the grant-bound scope, sentence segmentation of already-guarded text, the streaming synthesizer
(first audio before the whole reply, ordering, bounded look-ahead, cancellation, fallback and truncation)
and the non-blocking recognizer feed. Not provider, network or handset evidence."""

from __future__ import annotations

import ast
import asyncio
import random
import re
import time
from pathlib import Path

import pytest
from realtime_fakes import FakeStreamTTS, SlowCloudSTT

from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy
from matrix_caller.realtime import (DecoupledRecognizer, RealtimeScope, StreamBounds, StreamingSynthesizer,
                                    split_segments)
from matrix_caller.speech.base import GuardedSynthesizer, SpeechTruncated
from matrix_caller.speech.fallback import CloudFallbackSTT
from matrix_caller.verifier import Grant

INFO = InfoPolicy(redactor=lambda t: t)
REPLY = ("Sure. We picked Lisbon for the trip, and the flights leave on Friday morning. "
         "The hotel is near the river. I also added a dinner reservation for the first night. "
         "Let me know if you want to change anything.")


async def bound(*, alive=lambda: True, not_before=0.0, timeout=0.5):
    scope = RealtimeScope(release_timeout_s=timeout)
    grant = Grant("call_1", "conn_1", 0.0)
    assert await scope.on_granted(grant, call_id="call_1", connection_id="conn_1", alive=alive,
                                  not_before=lambda: not_before)
    return scope, grant


async def drain(stream, *, limit=None):
    out = []
    async for chunk in stream:
        out.append(chunk)
        if limit is not None and len(out) >= limit:
            break
    return out


def _squash(text):
    return " ".join(text.split())


# ── scope ──────────────────────────────────────────────────────────────────────────────────────────


async def test_scope_refuses_foreign_revoked_or_dead_grants():
    scope = RealtimeScope()
    assert not scope.authorized()
    grant = Grant("call_1", "conn_1", 0.0)
    assert not await scope.on_granted(grant, call_id="call_1", connection_id="other", alive=lambda: True,
                                      not_before=lambda: 0.0)
    assert not await scope.on_granted(grant, call_id="call_1", connection_id="conn_1", alive=lambda: False,
                                      not_before=lambda: 0.0)
    grant.revoke()
    assert not await scope.on_granted(grant, call_id="call_1", connection_id="conn_1", alive=lambda: True,
                                      not_before=lambda: 0.0)
    assert not scope.bound and scope.generation == 0


async def test_scope_closes_the_instant_the_shared_grant_is_revoked_or_the_call_dies():
    alive = {"ok": True}
    scope, grant = await bound(alive=lambda: alive["ok"])
    assert scope.authorized() and scope.input_open()
    alive["ok"] = False
    assert not scope.authorized()
    alive["ok"] = True
    grant.revoke()  # no hook called: the scope holds the same object
    assert not scope.authorized() and not scope.input_open()


async def test_scope_input_gate_waits_for_the_post_auth_guard_instant():
    scope, _ = await bound(not_before=time.monotonic() + 0.05)
    assert scope.authorized() and not scope.input_open()
    await asyncio.sleep(0.06)
    assert scope.input_open()


async def test_release_is_idempotent_bounded_and_cancels_tracked_tasks():
    scope, _ = await bound(timeout=0.2)
    stop = asyncio.Event()

    async def stubborn():
        while not stop.is_set():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                continue  # ignores cancellation: release must still return in bounded time

    async def polite():
        await asyncio.sleep(10)

    t1, t2 = asyncio.create_task(stubborn()), asyncio.create_task(polite())
    late = None
    try:
        scope.track(t1)
        scope.track(t2)
        started = time.monotonic()
        await scope.on_call_closed("hangup")
        await scope.on_call_closed("hangup")
        assert time.monotonic() - started < 1.0
        await asyncio.sleep(0)
        assert t2.cancelled() and not scope.authorized() and scope.last_metrics is not None
        late = asyncio.create_task(polite())
        scope.track(late)  # a task registered after release is cancelled at once
        await asyncio.sleep(0)
        assert late.cancelled()
    finally:
        stop.set()
        for t in (t2, late):
            if t is not None:
                t.cancel()
        await asyncio.gather(*(t for t in (t1, t2, late) if t is not None), return_exceptions=True)


def test_metrics_summary_is_numbers_only():
    from matrix_caller.realtime import RealtimeMetrics

    m = RealtimeMetrics(tts_requests=3, tts_first_audio_ms=[12.5, 40.0], max_ahead_ms=200.0)
    assert re.fullmatch(r"(\w+=\d+ ?)+", m.summary())


# ── segmentation ───────────────────────────────────────────────────────────────────────────────────


def test_segments_are_sentence_sized_with_a_short_first_one_and_lose_nothing():
    b = StreamBounds()
    segs = split_segments(REPLY, b)
    assert len(segs) >= 3
    assert len(segs[0]) <= b.first_segment_chars and all(len(s) <= b.segment_chars for s in segs)
    assert " ".join(segs) == _squash(REPLY)
    assert segs[0].startswith("Sure. We picked Lisbon")  # "Sure." alone is merged up to min_segment_chars


@pytest.mark.parametrize("seed", range(40))
def test_segmentation_preserves_text_for_arbitrary_input(seed):
    rng = random.Random(seed)
    alphabet = "abc de, f.g! h?i;j:k\n\t  lmnopqrstuvwxyz0123456789"
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 900)))
    b = StreamBounds(first_segment_chars=rng.randint(10, 80), segment_chars=rng.randint(80, 200),
                     min_segment_chars=rng.randint(1, 30))
    segs = split_segments(text, b)
    assert " ".join(segs) == _squash(text)
    assert all(s and s == s.strip() for s in segs)
    assert all(len(s) <= b.segment_chars for s in segs)


def test_whole_reply_guard_is_stronger_than_a_per_sentence_guard():
    """Why the prototype does not speak Hermes deltas sentence by sentence: the guard is context-wide."""
    reply = "Your balance changed this week. It is now 4,000 dollars."
    first, second = split_segments(reply, StreamBounds(min_segment_chars=1))
    assert INFO.speakable(first).speak and INFO.speakable(second).speak  # each sentence alone passes
    assert not INFO.speakable(reply).speak                               # the whole reply is withheld


# ── streaming synthesis ────────────────────────────────────────────────────────────────────────────


async def test_first_audio_arrives_before_the_provider_finished_the_reply():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000, first_s=0.02, gap_s=0.01)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    stream = synth.synthesize(REPLY)
    started = time.monotonic()
    first = await anext(stream)
    at = time.monotonic() - started
    assert first.startswith(b"SEG:")
    assert len(tts.requests) == 1 and not tts.requests[0].finished  # one short segment, still streaming
    rest = await drain(stream)
    total = time.monotonic() - started
    assert at < total / 3, (at, total)
    assert scope.metrics.tts_first_audio_ms and scope.metrics.tts_first_audio_ms[0] < 200
    assert all(r.finished and r.closed_at for r in tts.requests)
    assert len(rest) > 5


async def test_segments_are_requested_in_order_one_at_a_time_and_audio_keeps_that_order():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    out = await drain(synth.synthesize(REPLY))
    assert tts.texts == split_segments(REPLY)
    assert tts.max_open == 1
    markers = [c[4:].rstrip(b"\x00").decode() for c in out if c.startswith(b"SEG:")]
    assert [m[:20] for m in markers] == [t[:20] for t in tts.texts]
    assert sum(len(c) for c in out) == sum(r.bytes for r in tts.requests)


async def test_look_ahead_is_bounded_when_playback_is_slower_than_the_provider():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000, ms_per_char=200)  # 40+ s of audio, produced instantly
    bounds = StreamBounds(max_ahead_ms=500, piece_ms=100)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO, bounds=bounds)
    stream = synth.synthesize(REPLY)
    await anext(stream)
    await asyncio.sleep(0.1)  # the "phone" plays slowly: the producer must park, not race ahead
    produced_ms = sum(r.bytes for r in tts.requests) / 32
    assert produced_ms <= bounds.max_ahead_ms + 2 * tts.chunk_ms
    assert scope.metrics.max_ahead_ms <= bounds.max_ahead_ms
    assert len(tts.requests) == 1
    await stream.aclose()


async def test_aclose_on_barge_in_cancels_the_provider_and_starts_nothing_new():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000, gap_s=0.05)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    stream = synth.synthesize(REPLY)
    await anext(stream)
    closing = time.monotonic()
    await stream.aclose()
    assert tts.open == 0 and tts.requests[0].closed_at is not None
    assert tts.requests[0].closed_at - closing < 0.1
    n = len(tts.requests)
    await asyncio.sleep(0.1)
    assert len(tts.requests) == n == 1
    assert scope.metrics.cancel_to_silence_ms and scope.metrics.cancel_to_silence_ms[0] < 100


async def test_hangup_mid_reply_stops_provider_and_reports_a_truncated_prefix():
    alive = {"ok": True}
    scope, grant = await bound(alive=lambda: alive["ok"])
    tts = FakeStreamTTS(rate=16_000, gap_s=0.02)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO, bounds=StreamBounds(max_ahead_ms=200))
    stream = synth.synthesize(REPLY)
    await anext(stream)
    alive["ok"] = False          # caller hung up: no hook has run yet
    released_at = time.monotonic()
    scope.on_revoked_nowait("ended")
    with pytest.raises(SpeechTruncated) as exc:
        await drain(stream)
    assert exc.value.heard_chars < len(REPLY)
    await stream.aclose()
    assert tts.open == 0
    assert not [r for r in tts.requests if r.started > released_at]


@pytest.mark.parametrize("setup", ["unbound", "revoked"])
async def test_no_provider_request_without_an_authorized_scope(setup):
    if setup == "unbound":
        scope = RealtimeScope()
    else:
        scope, grant = await bound()
        grant.revoke()
    tts = FakeStreamTTS(rate=16_000)
    out = await drain(StreamingSynthesizer(tts, scope=scope, info=INFO).synthesize(REPLY))
    assert out == [] and tts.requests == []
    assert scope.metrics.refused_unauthorized == 1


async def test_text_that_bypassed_the_guard_is_refused_but_the_redirect_line_is_spoken():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    assert await drain(synth.synthesize("The password is hunter2.")) == []
    assert tts.requests == [] and scope.metrics.guard_mismatches == 1
    guarded = GuardedSynthesizer(synth, INFO)
    verdict, chunks = await guarded.prepare("The password is hunter2.")
    assert not verdict.speak and verdict.text == REDIRECT_TEXT
    assert await drain(chunks)
    assert "hunter2" not in " ".join(tts.texts) and _squash(" ".join(tts.texts)) == REDIRECT_TEXT


@pytest.mark.parametrize("fault", ["fail_before", "odd_chunk", "first_audio_timeout"])
async def test_fault_before_any_audio_falls_back_to_local_for_the_whole_reply_and_the_call(fault):
    scope, _ = await bound()
    kw = {"fail_before": {"fail_before": True}, "odd_chunk": {"odd_chunk": True},
          "first_audio_timeout": {"first_s": 5.0}}[fault]
    primary = FakeStreamTTS(rate=16_000, **kw)
    local = FakeStreamTTS(rate=8_000, fill=b"\x20\x00")
    synth = StreamingSynthesizer(primary, scope=scope, fallback=local, info=INFO,
                                 bounds=StreamBounds(first_audio_timeout_s=0.05))
    out = await drain(synth.synthesize(REPLY))
    assert out and " ".join(local.texts) == _squash(REPLY)
    assert sum(len(c) for c in out) == sum(r.bytes for r in local.requests) * 2  # resampled 8k -> 16k
    assert scope.metrics.fallbacks == 1 and synth.degraded()
    n = len(primary.requests)
    await drain(synth.synthesize("And one more thing for you."))
    assert len(primary.requests) == n  # sticky for the rest of the call
    assert primary.open == 0


async def test_fault_after_audio_truncates_without_replay_and_degrades_the_rest_of_the_call():
    scope, _ = await bound()
    primary = FakeStreamTTS(rate=16_000, stall_request=1, stall_at=1)  # 2nd segment stalls after its 1st chunk
    local = FakeStreamTTS(rate=16_000)
    synth = StreamingSynthesizer(primary, scope=scope, fallback=local, info=INFO,
                                 bounds=StreamBounds(chunk_gap_timeout_s=0.05))
    got = []
    with pytest.raises(SpeechTruncated) as exc:
        async for chunk in synth.synthesize(REPLY):
            got.append(chunk)
    first_seg = split_segments(REPLY)[0]
    assert exc.value.heard_chars == len(first_seg)  # only fully played segments count as heard
    assert REPLY.startswith(first_seg)
    assert local.requests == []  # no replay of what was already heard
    assert scope.metrics.truncations == 1 and primary.open == 0
    await drain(synth.synthesize("Next reply here, please."))
    assert local.texts == ["Next reply here, please."]


async def test_a_whole_segment_in_one_large_chunk_is_streamed_in_bounded_pieces():
    """Local eSpeak returns each segment as one buffer (~15 s for a long sentence): accepted, then queued in
    piece_ms pieces so look-ahead stays bounded."""
    scope, _ = await bound()
    seg = "This is a deliberately long single sentence " * 5 + "that keeps going without any break at all"
    tts = FakeStreamTTS(rate=22_050, ms_per_char=70, chunk_ms=600_000)
    bounds = StreamBounds(max_ahead_ms=500, segment_chars=400, first_segment_chars=400)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO, bounds=bounds)
    out = await drain(synth.synthesize(seg))
    assert tts.requests[0].chunks == 1 and tts.requests[0].bytes > 512_000
    assert sum(len(c) for c in out) == tts.requests[0].bytes and scope.metrics.truncations == 0
    assert max(len(c) for c in out) <= 22_050 * 2 // 10 and scope.metrics.max_ahead_ms <= 500


async def test_a_flooding_provider_is_cut_at_the_reply_cap():
    scope, _ = await bound()
    tts = FakeStreamTTS(rate=16_000, flood=True)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO, bounds=StreamBounds(max_reply_ms=1000))
    got = []
    with pytest.raises(SpeechTruncated):
        async with asyncio.timeout(5):  # fail, never hang, if the cap is missing
            async for chunk in synth.synthesize("Hello there, this is a short reply."):
                got.append(chunk)
    assert sum(len(c) for c in got) <= 16_000 * 2 * 1
    assert tts.open == 0 and scope.metrics.truncations == 1


async def test_degraded_state_resets_on_the_next_call():
    scope, _ = await bound()
    primary, local = FakeStreamTTS(rate=16_000, fail_before=True), FakeStreamTTS(rate=16_000)
    synth = StreamingSynthesizer(primary, scope=scope, fallback=local, info=INFO)
    await drain(synth.synthesize("Hello there, how are you today?"))
    assert synth.degraded()
    await scope.on_call_closed()
    grant = Grant("call_2", "conn_2", 0.0)
    await scope.on_granted(grant, call_id="call_2", connection_id="conn_2", alive=lambda: True,
                           not_before=lambda: 0.0)
    assert not synth.degraded() and scope.metrics.fallbacks == 0


async def test_producer_starts_no_provider_request_once_the_call_is_gone():
    """Producer contract on its own (the consumer and release normally stop it first)."""
    alive = {"ok": True}
    scope, _ = await bound(alive=lambda: alive["ok"])
    alive["ok"] = False  # hung up, no hook has run
    tts = FakeStreamTTS(rate=16_000)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    queue = asyncio.Queue()
    with pytest.raises(asyncio.CancelledError):
        await synth._produce(["Hello there, a second segment."], queue, scope.generation)
    assert tts.requests == [] and queue.empty()


async def test_producer_enqueues_nothing_that_arrives_after_the_call_is_gone():
    alive = {"ok": True}
    scope, _ = await bound(alive=lambda: alive["ok"])
    tts = FakeStreamTTS(rate=16_000, first_s=0.05)
    synth = StreamingSynthesizer(tts, scope=scope, info=INFO)
    queue = asyncio.Queue()
    task = asyncio.create_task(synth._produce(["Hello there, this is one segment."], queue, scope.generation))
    await asyncio.sleep(0.02)
    alive["ok"] = False  # the provider's first chunk lands after this
    with pytest.raises(asyncio.CancelledError):
        await task
    assert queue.empty() and tts.requests[0].closed_at is not None


# ── decoupled recognizer ───────────────────────────────────────────────────────────────────────────


async def test_feed_never_waits_for_a_slow_uplink():
    scope, _ = await bound()
    inner = SlowCloudSTT(rate=16_000, feed_s=0.2)
    rec = DecoupledRecognizer(inner, scope=scope)
    await rec.start()
    started = time.monotonic()
    for _ in range(20):
        await rec.feed(b"\x00\x00" * 320)
    assert time.monotonic() - started < 0.05
    assert scope.metrics.max_send_backlog_ms > 0
    await rec.close()
    assert inner.closed


async def test_backlog_overflow_faults_and_the_existing_wrapper_moves_to_local():
    scope, _ = await bound()
    cloud = SlowCloudSTT(rate=16_000, block=True)
    local = SlowCloudSTT(rate=16_000)
    stt = CloudFallbackSTT(DecoupledRecognizer(cloud, scope=scope, max_backlog_ms=100), local)
    await stt.start()
    frame = b"\x00\x00" * 320  # 20 ms at 16 kHz
    for _ in range(8):
        await stt.feed(frame)
    assert scope.metrics.frames_dropped_overflow >= 1
    await stt.feed(b"TXT:hello there" + b"\x00" * 625)
    assert local.fed and local.fed[-1] == "TXT:hello there"
    assert await asyncio.wait_for(stt.next_final(), 1) == "hello there"
    await stt.close()


async def test_frames_are_forwarded_only_while_the_input_gate_is_open():
    scope, grant = await bound(not_before=time.monotonic() + 0.05)
    inner = SlowCloudSTT(rate=16_000)
    rec = DecoupledRecognizer(inner, scope=scope)
    await rec.start()
    await rec.feed(b"TXT:early" + b"\x00" * 7)
    await asyncio.sleep(0.06)
    await rec.feed(b"TXT:on time" + b"\x00" * 5)
    await asyncio.sleep(0.01)
    grant.revoke()
    await rec.feed(b"TXT:after revoke" + b"\x00" * 4)
    await asyncio.sleep(0.01)
    assert inner.fed == ["TXT:on time"]
    assert scope.metrics.frames_dropped_unauthorized == 2
    await rec.close()


async def test_queued_frames_are_not_sent_after_revocation():
    scope, grant = await bound()
    inner = SlowCloudSTT(rate=16_000, feed_s=0.05)
    rec = DecoupledRecognizer(inner, scope=scope)
    await rec.start()
    for i in range(5):
        await rec.feed(f"TXT:{i}".encode() + b"\x00" * 10)
    await asyncio.sleep(0.01)
    grant.revoke()
    await asyncio.sleep(0.3)
    assert len(inner.fed) <= 1
    await rec.close()


async def test_finals_are_bounded_oldest_dropped():
    scope, _ = await bound()
    inner = SlowCloudSTT(rate=16_000)
    rec = DecoupledRecognizer(inner, scope=scope, max_finals=3)
    await rec.start()
    for i in range(10):
        await inner.finals.put(f"utterance {i}")
    await asyncio.sleep(0.02)
    assert [await rec.next_final() for _ in range(3)] == ["utterance 7", "utterance 8", "utterance 9"]
    assert scope.metrics.finals_dropped_overflow == 7
    await rec.close()
    assert await rec.next_final() is None


async def test_inner_error_is_visible_to_the_fallback_wrapper():
    scope, _ = await bound()
    inner = SlowCloudSTT(rate=16_000)
    rec = DecoupledRecognizer(inner, scope=scope)
    await rec.start()
    inner.error = "quota_exceeded"
    assert rec.error == "quota_exceeded"
    await rec.close()


async def test_start_refuses_without_a_bound_scope():
    rec = DecoupledRecognizer(SlowCloudSTT(), scope=RealtimeScope())
    with pytest.raises(RuntimeError):
        await rec.start()


# ── hygiene ────────────────────────────────────────────────────────────────────────────────────────

REALTIME = Path(__file__).resolve().parents[1] / "matrix_caller" / "realtime"
ALLOWED = ("matrix_caller.audio", "matrix_caller.policy", "matrix_caller.speech.base", "matrix_caller.realtime")
FORBIDDEN = ("matrix_caller.bridge", "matrix_caller.store", "matrix_caller.controller", "matrix_caller.verifier",
             "matrix_caller.transport", "matrix_caller.scheduled_calls", "matrix_caller.speech.elevenlabs",
             "matrix_caller.speech.fallback", "matrix_caller_verifier", "websockets")


@pytest.mark.parametrize("path", sorted(REALTIME.glob("*.py")), ids=lambda p: p.name)
def test_realtime_imports_only_speech_contracts_policy_audio_and_stdlib(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ["matrix_caller", "realtime"][:2 - (node.level - 1)]
                names.append(".".join(base + ([node.module] if node.module else [])))
            else:
                names.append(node.module or "")
    for name in names:
        assert not name.startswith(FORBIDDEN), name
        if name.startswith("matrix_caller"):
            assert name.startswith(ALLOWED), name
