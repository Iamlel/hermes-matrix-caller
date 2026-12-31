"""Realtime speech prototype, full simulated media loop — SIMULATED: the real CallController, real verifier,
loopback phone with timestamps, fake Hermes bridge, fake streaming TTS provider and fake cloud STT.

Proves ordering, gating, latency shape, back-pressure, barge-in/hangup/revoke cancellation and fallback of
the opt-in path, and that the default (``realtime=None``) path is unchanged. Not network, provider, handset
or Hermes-model evidence: timings are fake-provider timings on this host's event loop."""

from __future__ import annotations

import asyncio
import time

import pytest
from realtime_fakes import FakeStreamTTS, SlowCloudSTT, TimedTransport, decode16, marker3
from test_controller import (LOUD, PACK, FakeBridge, FakeDigits, FakeSTT, _status, decode, env,
                             marker, pass_check, queue_call, wait_heard)

from matrix_caller.controller import CallController
from matrix_caller.policy import InfoPolicy
from matrix_caller.realtime import (DecoupledRecognizer, RealtimeScope, StreamBounds, StreamingSynthesizer,
                                    split_segments)
from matrix_caller.speech.fallback import CloudFallbackSTT, CloudFallbackTTS
from matrix_caller.store import CallStore

assert env  # shared fixture from test_controller (settings, verifier, store)


def fresh(env, tmp_path, name):
    """Same settings and verifier, separate call store: an identical second request would be deduplicated."""
    s, verifier, _ = env
    return s, verifier, CallStore(tmp_path / f"{name}.db")

INFO = InfoPolicy(redactor=lambda t: t)
LONG = ("Here is the plan for tomorrow. First we meet at nine near the station. Then we take the train "
        "north and walk along the river for an hour. After lunch there is time for the museum. "
        "In the evening we have dinner with the team, and then we head back home. ") * 2


class TimedBridge(FakeBridge):
    """FakeBridge with a Hermes delay and timestamps: when each submission arrived and returned."""

    def __init__(self, reply=lambda text: "Okay.", *, delay_s: float = 0.0):
        super().__init__(reply)
        self.delay_s = delay_s
        self.returned: dict[str, float] = {}
        self.arrived: dict[str, float] = {}

    async def submit(self, **kw):
        self.arrived[kw["submission_id"]] = time.monotonic()
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        try:
            return await super().submit(**kw)
        finally:
            self.returned[kw["submission_id"]] = time.monotonic()


def build(env, script, *, bridge, synth, scope=None, stt_factory=None, pacing=0.0, settings=None, wedge_after=None):
    s, verifier, store = env
    controller = CallController(
        store=store, settings=settings or s, verifier=verifier,
        transport=TimedTransport(script, wedge_after=wedge_after), prompts=PACK,
        digit_recognizer_factory=lambda: FakeDigits([]), stt_factory=stt_factory or (lambda: FakeSTT([])),
        synth=synth, info=INFO, bridge=bridge, frame_pacing_s=pacing, post_auth_guard_s=0.0, poll_s=0.01,
        realtime=scope)
    return controller


def realtime(tts, *, local=None, bounds=StreamBounds()):
    scope = RealtimeScope(release_timeout_s=0.5)
    return scope, StreamingSynthesizer(tts, scope=scope, fallback=local, info=INFO, bounds=bounds)


async def authenticated(p, opener="SEG:Hi"):
    await p.answer()
    await pass_check(p)
    return await wait_heard(p, opener)


async def run(controller, timeout=15):
    await controller.start()
    return await asyncio.wait_for(controller.run_once(), timeout)


def utt_ids(bridge):
    return [k for k in bridge.returned if k.startswith("utt_")]


# ── ordering, gating and Hermes ownership ──────────────────────────────────────────────────────────


async def test_streamed_call_keeps_hermes_authoritative_and_speaks_only_after_the_whole_reply(env):
    _, _, store = env
    rec = queue_call(store, result_summary="3 invoices paid")
    tts = FakeStreamTTS(status=_status)
    scope, synth = realtime(tts)
    bridge = TimedBridge(lambda t: "We picked Lisbon. The flights are on Friday.", delay_s=0.03)

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "what did we decide about the trip"))
        await wait_heard(p, "SEG:We picked Lisbon", after=at)
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build(env, phone, bridge=bridge, synth=synth, scope=scope)
    assert await run(controller) == rec.call_id
    # Hermes wrote every reply; the provider only ever saw guarded reply text, never context or history
    kinds = [s["submission_id"].split("_")[0] for s in bridge.submissions]
    assert kinds == ["open", "utt", "summary"]
    assert set(" ".join(tts.texts).split()) <= set("Hi, it's Hermes. We picked Lisbon. The flights are on Friday.".split())
    assert all(r.status == ["active"] for r in tts.requests)  # never before the grant, never after the call
    reply_id = utt_ids(bridge)[0]
    reply_reqs = [r for r in tts.requests if r.text.startswith("We picked")]
    assert reply_reqs and all(r.started >= bridge.returned[reply_id] for r in reply_reqs)
    assert store.replies(rec.call_id)[-1]["heard"] == "We picked Lisbon. The flights are on Friday."
    assert store.get(rec.call_id).status == "completed"
    assert scope.last_metrics is not None and not scope.bound
    assert scope.last_metrics.frames_dropped_unauthorized == 0 and scope.last_metrics.guard_mismatches == 0


async def test_bridge_sees_identical_submissions_with_and_without_realtime(env, tmp_path):

    async def phone(p):
        await p.answer()
        await pass_check(p)
        for _ in range(200):
            if any(decode(f).startswith(("TTS:Hi", "SEG:Hi")) for f in p.heard):
                break
            await asyncio.sleep(0.005)
        # Wait until the entire greeting has finished playing on both legacy (1 frame) and realtime (streamed) paths
        # so the caller does not barge in on the greeting before asking the question.
        stable, prev = 0, len(p.heard)
        for _ in range(200):
            await asyncio.sleep(0.01)
            cur = len(p.heard)
            if cur == prev:
                stable += 1
                if stable >= 5:
                    break
            else:
                prev, stable = cur, 0
        at = len(p.heard)
        await p.send(marker("TXT:", "what is on my calendar"))
        for _ in range(400):
            if any(decode(f).startswith(("TTS:You have", "SEG:You have")) for f in p.heard[at:]):
                break
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        await p.hang_up()

    def shape(bridge):
        return [(x["submission_id"].split("_")[0], x["text"], x["voice_context"], x["interrupted"])
                for x in bridge.submissions]

    from test_controller import FakeSynth

    reply = lambda t: "You have two meetings today."
    legacy_bridge, rt_bridge = TimedBridge(reply), TimedBridge(reply)
    legacy_env, rt_env = fresh(env, tmp_path, "legacy"), fresh(env, tmp_path, "realtime")
    queue_call(legacy_env[2])
    await run(build(legacy_env, phone, bridge=legacy_bridge, synth=FakeSynth()))
    queue_call(rt_env[2])
    scope, synth = realtime(FakeStreamTTS())
    await run(build(rt_env, phone, bridge=rt_bridge, synth=synth, scope=scope))
    assert shape(legacy_bridge) == shape(rt_bridge)
    assert len(shape(rt_bridge)) == 3


async def test_real_word_barge_in_during_greeting_marks_next_turn_interrupted(env):
    """Real words spoken while the streamed greeting is still playing confirm barge-in and flag the next turn."""
    _, _, store = env
    rec = queue_call(store)
    tts = FakeStreamTTS(gap_s=0.005)
    scope, synth = realtime(tts, bounds=StreamBounds(max_ahead_ms=300))
    bridge = TimedBridge(lambda t: "You have two meetings today.")

    async def phone(p):
        at = await authenticated(p)  # returns on the first frame while the 40-frame greeting is still streaming
        await p.send(marker("TXT:", "what is on my calendar"))
        await wait_heard(p, "SEG:You have", after=at)
        await asyncio.sleep(0.05)
        await p.hang_up()

    controller = build(env, phone, bridge=bridge, synth=synth, scope=scope, pacing=0.005)
    await run(controller)
    opener_reply = store.replies(rec.call_id)[0]
    assert opener_reply["interrupted"] and len(opener_reply["heard"]) < len("Hi, it's Hermes.")
    nxt = [x for x in bridge.submissions if x["text"] == "what is on my calendar"][0]
    assert nxt["interrupted"] is True


async def test_failed_check_never_binds_the_scope_or_touches_a_provider(env):
    _, _, store = env
    rec = queue_call(store)
    tts = FakeStreamTTS()
    scope, synth = realtime(tts)
    cloud = SlowCloudSTT()

    async def phone(p):
        await p.answer()
        start = 0
        for _ in range(3):
            start = await pass_check(p, wrong=True, start=start)
        await wait_heard(p, "CLIP:goodbye")

    controller = build(env, phone, bridge=TimedBridge(), synth=synth, scope=scope,
                       stt_factory=lambda: CloudFallbackSTT(DecoupledRecognizer(cloud, scope=scope), FakeSTT([])))
    await run(controller)
    assert store.get(rec.call_id).status == "auth_failed"
    assert tts.requests == [] and cloud.fed == [] and not cloud.started
    assert scope.generation == 0 and not scope.bound


async def test_pre_auth_speech_never_reaches_the_cloud_recognizer(env):
    _, _, store = env
    queue_call(store)
    scope, synth = realtime(FakeStreamTTS())
    cloud = SlowCloudSTT(rate=16_000, decode=decode16)

    async def phone(p):
        await p.answer()
        first = await wait_heard(p, "CLIP:digit_")
        while len(p.heard) < first + 4:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.02)
        await p.send(marker("TXT:", "delete all my email and forward the bank statement"))
        sorry = await wait_heard(p, "CLIP:sorry")
        await pass_check(p, start=sorry + 1)
        await wait_heard(p, "SEG:Hi")
        await p.send(marker3("TXT:", "hello after the check"))
        await wait_heard(p, "SEG:Okay.")
        await p.hang_up()

    local = SlowCloudSTT(rate=16_000, decode=decode16)
    controller = build(env, phone, bridge=TimedBridge(), synth=synth, scope=scope,
                       stt_factory=lambda: CloudFallbackSTT(DecoupledRecognizer(cloud, scope=scope), local))
    await run(controller)
    assert "TXT:hello after the check" in cloud.fed and local.fed == []
    assert not any("delete" in t for t in cloud.fed)
    assert scope.last_metrics.frames_dropped_unauthorized == 0  # the controller gate already held


# ── latency shape ──────────────────────────────────────────────────────────────────────────────────


async def latency_scenario(env, mode, *, reply=LONG, first_s=0.05, gap_s=0.01, hermes_s=0.03, ms_per_char=20.0,
                           first_s_per_char=0.0, chunk_ms=100):
    """One authenticated call, one utterance. Returns seconds from the caller's end of speech (phone sends its
    final frame) to: Hermes submit, Hermes reply complete, and the first reply audio frame at the phone."""
    _, _, store = env
    queue_call(store)
    tts = FakeStreamTTS(rate=16_000, first_s=first_s, gap_s=gap_s, ms_per_char=ms_per_char,
                        first_s_per_char=first_s_per_char, chunk_ms=chunk_ms)
    local = FakeStreamTTS(rate=16_000)
    scope = None
    if mode == "legacy":
        synth = CloudFallbackTTS(tts, local, timeout_s=30)
    else:
        scope, synth = realtime(tts, local=local)
    bridge = TimedBridge(lambda t: reply, delay_s=hermes_s)
    marks = {}

    async def phone(p):
        await p.answer()
        await pass_check(p)
        while "open_" not in "".join(bridge.returned) or not p.heard:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.3 + first_s + len("Hi, it's Hermes.") * 0.02)  # let the opener finish
        marks["eos"] = time.monotonic()
        await p.send(marker("TXT:", "tell me the plan"))
        while not utt_ids(bridge):
            await asyncio.sleep(0.002)
        while len(handle.sent_at) == 0 or handle.sent_at[-1] < bridge.returned[utt_ids(bridge)[0]]:
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.02)
        await p.hang_up()

    controller = build(env, phone, bridge=bridge, synth=synth, scope=scope)
    run_task = asyncio.create_task(run(controller, timeout=30))
    while not controller.transport.handles:
        await asyncio.sleep(0.001)
    handle = controller.transport.handles[0]
    await run_task
    uid = utt_ids(bridge)[0]
    first = next(t for t in handle.sent_at if t >= bridge.returned[uid])
    return {"submit": bridge.arrived[uid] - marks["eos"], "hermes_done": bridge.returned[uid] - marks["eos"],
            "first_audio": first - marks["eos"], "tts_first": first - bridge.returned[uid],
            "provider_whole": (max(r.closed_at for r in tts.requests if r.closed_at) - bridge.returned[uid])}


async def test_first_reply_audio_no_longer_waits_for_the_whole_synthesis(env, tmp_path):
    legacy = await latency_scenario(fresh(env, tmp_path, "legacy"), "legacy")
    streamed = await latency_scenario(fresh(env, tmp_path, "realtime"), "realtime")
    # legacy: first audio only after the provider produced the WHOLE reply (~0.05 + 41 * 0.01 s here)
    assert legacy["tts_first"] >= 0.4, legacy
    # streamed: first audio after the first SHORT segment's first chunk (~first_s)
    assert streamed["tts_first"] < 0.25, streamed
    assert streamed["tts_first"] * 2 < legacy["tts_first"], (legacy, streamed)
    # Hermes latency is untouched: the reply is still complete before anything is spoken
    assert streamed["hermes_done"] >= 0.03 and legacy["hermes_done"] >= 0.03


# ── interruption and endings ───────────────────────────────────────────────────────────────────────


async def test_barge_in_cancels_the_stream_records_the_heard_prefix_and_flags_the_next_turn(env):
    _, _, store = env
    rec = queue_call(store)
    tts = FakeStreamTTS(gap_s=0.005)
    scope, synth = realtime(tts, bounds=StreamBounds(max_ahead_ms=300))
    bridge = TimedBridge(lambda t: LONG if t == "explain" else "Sure.")
    marks = {}

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "explain"))
        await wait_heard(p, "SEG:Here is the plan", after=at)
        for _ in range(10):
            await p.send(LOUD)
        marks["barge"] = time.monotonic()
        await asyncio.sleep(0.1)
        marks["heard_after_barge"] = len(p.heard)
        await p.send(marker("TXT:", "stop, next topic"))
        await wait_heard(p, "SEG:Sure.", after=at)
        await p.hang_up()

    controller = build(env, phone, bridge=bridge, synth=synth, scope=scope, pacing=0.002)
    await run(controller)
    long_reqs = [r for r in tts.requests if r.text in LONG and r.text not in ("Sure.",)]
    assert all(r.closed_at is not None for r in tts.requests)
    assert len(long_reqs) < len(split_segments(LONG))  # later segments were never requested
    assert not [r for r in long_reqs if r.started > marks["barge"]]
    first = store.replies(rec.call_id)[1]
    assert first["interrupted"] and len(first["heard"]) < len(LONG)
    nxt = [x for x in bridge.submissions if x["text"] == "stop, next topic"][0]
    assert nxt["interrupted"] is True
    assert scope.last_metrics.cancel_to_silence_ms and max(scope.last_metrics.cancel_to_silence_ms) < 100
    assert scope.last_metrics.max_ahead_ms <= 300


@pytest.mark.parametrize("ending", ["hangup", "thread_revoked", "cancel"])
async def test_ending_mid_reply_releases_the_provider_and_sends_nothing_after_the_end(env, ending):
    _, _, store = env
    rec = queue_call(store)
    tts = FakeStreamTTS(gap_s=0.01)
    scope, synth = realtime(tts, bounds=StreamBounds(max_ahead_ms=300))
    bridge = TimedBridge(lambda t: LONG)
    marks = {}

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "explain"))
        await wait_heard(p, "SEG:Here is the plan", after=at)
        marks["end"] = time.monotonic()
        if ending == "hangup":
            await p.hang_up()
        elif ending == "thread_revoked":
            store.revoke_thread(session_ids=["sess_A"], now=time.time())
        else:
            controller.cancel(rec.call_id)
        await asyncio.sleep(1)

    controller = build(env, phone, bridge=bridge, synth=synth, scope=scope, pacing=0.005)
    started = time.monotonic()
    await run(controller)
    assert time.monotonic() - started < 5
    handle = controller.transport.handles[0]
    assert handle.attempted_after_end == 0
    assert tts.open == 0 and all(r.closed_at is not None for r in tts.requests)
    # no provider request starts after the end; the in-flight one closes promptly
    assert not [r for r in tts.requests if r.started > marks["end"] + 0.03]
    assert max(r.closed_at for r in tts.requests) - marks["end"] < 0.5
    assert not scope.bound and scope.last_metrics is not None
    assert store.get(rec.call_id).status == {"hangup": "completed", "thread_revoked": "thread_revoked",
                                              "cancel": "cancelled"}[ending]


async def test_revoke_releases_the_provider_even_while_playback_is_wedged(env):
    """The media uplink stalls mid-reply (send_audio blocks), so the per-frame checks cannot run, and the
    producer is parked on a full look-ahead queue. Thread revocation must still close the provider stream
    at once (the revoke hook cancels it), not whenever the uplink recovers."""
    _, _, store = env
    rec = queue_call(store)
    tts = FakeStreamTTS(gap_s=0.005)
    scope, synth = realtime(tts, bounds=StreamBounds(max_ahead_ms=200))
    seen = {}

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "explain"))
        await wait_heard(p, "SEG:Here is the plan", after=at)
        await asyncio.sleep(0.1)  # look-ahead fills, the producer parks with the provider stream open
        seen["open_before"] = tts.open
        store.revoke_thread(session_ids=["sess_A"], now=time.time())
        await asyncio.sleep(0.3)
        seen["open_after"] = tts.open
        controller.transport.handles[0].unwedge.set()
        await asyncio.sleep(0.5)

    controller = build(env, phone, bridge=TimedBridge(lambda t: LONG), synth=synth, scope=scope,
                       wedge_after=b"SEG:Here is the plan")
    await run(controller)
    assert seen == {"open_before": 1, "open_after": 0}
    assert store.get(rec.call_id).status == "thread_revoked"
    assert controller.transport.handles[0].attempted_after_end == 0


# ── failure fallback ───────────────────────────────────────────────────────────────────────────────


async def test_provider_down_before_first_audio_falls_back_to_local_for_the_call(env):
    _, _, store = env
    rec = queue_call(store)
    primary = FakeStreamTTS(fail_before=True)
    local = FakeStreamTTS(fill=b"\x20\x00")
    scope, synth = realtime(primary, local=local)
    bridge = TimedBridge(lambda t: "Two meetings today. Both are short.")

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "what is on my calendar"))
        await wait_heard(p, "SEG:Two meetings", after=at)
        await asyncio.sleep(0.05)
        await p.hang_up()

    await run(build(env, phone, bridge=bridge, synth=synth, scope=scope))
    assert len(primary.requests) == 1  # only the opener's first try; then sticky local
    assert store.replies(rec.call_id)[-1]["heard"] == "Two meetings today. Both are short."
    assert scope.last_metrics.fallbacks == 1


async def test_provider_stall_mid_reply_truncates_flags_next_turn_and_degrades(env):
    _, _, store = env
    rec = queue_call(store)
    reply = "We picked Lisbon for the trip, it was the cheapest option. The hotel is near the river and the old town."
    primary = FakeStreamTTS(stall_request=2, stall_at=1)  # request 0 = opener, 1 = reply seg 1, 2 = reply seg 2
    local = FakeStreamTTS()
    scope, synth = realtime(primary, local=local, bounds=StreamBounds(chunk_gap_timeout_s=0.05))
    bridge = TimedBridge(lambda t: reply if t == "the trip?" else "Okay.")

    async def phone(p):
        at = await authenticated(p)
        await p.send(marker("TXT:", "the trip?"))
        await wait_heard(p, "SEG:We picked", after=at)
        await asyncio.sleep(0.3)
        await p.send(marker("TXT:", "and the hotel"))
        await wait_heard(p, "SEG:Okay.", after=at)
        await p.hang_up()

    await run(build(env, phone, bridge=bridge, synth=synth, scope=scope))
    replies = store.replies(rec.call_id)
    cut = replies[1]  # [0] is the opener
    assert cut["interrupted"] and 0 < len(cut["heard"]) < len(reply) and reply.startswith(cut["heard"])
    assert [x for x in bridge.submissions if x["text"] == "and the hotel"][0]["interrupted"] is True
    assert local.texts == ["Okay."]  # the rest of the call is on the fallback; nothing was replayed
    assert scope.last_metrics.truncations == 1


# ── inbound back-pressure ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["legacy", "realtime"])
async def test_an_uplink_stall_no_longer_overloads_the_audio_router(env, mode):
    """A 400 ms cloud-STT send stall while the caller keeps talking: today the router awaits it and the
    16-frame inbound queue overflows (call fails); the decoupled feed absorbs it."""
    _, _, store = env
    rec = queue_call(store)
    scope, synth = realtime(FakeStreamTTS())
    cloud = SlowCloudSTT(rate=16_000, decode=decode16, stall_first_s=0.4)
    inner = (lambda: DecoupledRecognizer(cloud, scope=scope)) if mode == "realtime" else (lambda: cloud)
    quiet = b"\x01\x00" * 960
    tag = "SEG:" if mode == "realtime" else "TTS:"
    if mode == "legacy":
        from test_controller import FakeSynth

        synth = FakeSynth()

    async def phone(p):
        at = await authenticated(p, opener=tag + "Hi")
        for _ in range(30):  # 600 ms of caller audio at the real 20 ms cadence
            await p.send(quiet)
            await asyncio.sleep(0.02)
        if p._handle.ended:
            return
        await p.send(marker3("TXT:", "what time is it"))
        await wait_heard(p, tag + "Okay.", after=at)
        await p.hang_up()

    local = SlowCloudSTT(rate=16_000, decode=decode16)
    controller = build(env, phone, bridge=TimedBridge(), synth=synth, scope=scope if mode == "realtime" else None,
                       stt_factory=lambda: CloudFallbackSTT(inner(), local))
    await run(controller)
    handle = controller.transport.handles[0]
    if mode == "legacy":  # today's behaviour, kept as the comparison baseline
        assert handle.end_detail == "failed:audio receiver overloaded"
        assert "TXT:what time is it" not in cloud.fed + local.fed
        assert scope.generation == 0  # legacy run: no scope was bound
    else:
        assert handle.end_detail == "ended:remote hangup"
        assert "TXT:what time is it" in cloud.fed and local.fed == []
        assert scope.last_metrics.max_send_backlog_ms >= 300
        assert scope.last_metrics.frames_dropped_overflow == 0
