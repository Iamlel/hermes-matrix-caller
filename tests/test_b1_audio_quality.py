"""Focused audio-quality regressions: off-loop conversational decoding, reply pacing, bounded resampling,
and CloudFallbackSTT interaction with threaded VoskConversation."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from test_controller import FakeBridge, FakeSynth, _authenticated, build, decode, env, marker, queue_call  # noqa: F401

from matrix_caller.audio import frames, resample, resample_slices
from matrix_caller.config import load_settings
from matrix_caller.controller import _PLAYBACK_LEAD_FRAMES, CallController, _Call
from matrix_caller.speech.fallback import CloudFallbackSTT
from matrix_caller.speech.vosk_local import VoskConversation
from matrix_caller.store import CallStore, Origin
from matrix_caller.transport.base import TRANSPORT_RATE, CallHandle


class MarkerKaldi:
    """Stands in for ``vosk.KaldiRecognizer``: finalizes each ``TXT:`` marker frame, optionally slowly."""

    delay_s = 0.0
    fail_on: str | None = None
    threads: list[int] = []

    def __init__(self, model, rate) -> None:
        if model == "broken":
            raise RuntimeError("synthetic recognizer construction failure")
        self.text = ""
        MarkerKaldi.threads.append(threading.get_ident())

    def AcceptWaveform(self, pcm: bytes) -> bool:  # noqa: N802 - mirrors the Vosk API
        MarkerKaldi.threads.append(threading.get_ident())
        time.sleep(self.delay_s)
        text = decode(pcm)
        if self.fail_on is not None and text == "TXT:" + self.fail_on:
            raise RuntimeError("synthetic decode failure")
        if text.startswith("TXT:"):
            self.text = text[4:]
            return True
        return False

    def Result(self) -> str:  # noqa: N802
        return json.dumps({"text": self.text})


class MarkerConversation(VoskConversation):
    sample_rate = TRANSPORT_RATE  # the loopback harness speaks in 48 kHz marker frames


class FailingPrimarySTT:
    """Minimal cloud-STT double that fails on start() or on feed() to drive CloudFallbackSTT failover."""

    sample_rate = 16000

    def __init__(self, *, fail_on_start: bool = False, fail_on_feed: bool = False) -> None:
        self.fail_on_start = fail_on_start
        self.fail_on_feed = fail_on_feed
        self.error: str | None = None
        self.closed = 0
        self._finals: asyncio.Queue[str | None] = asyncio.Queue()

    async def start(self) -> None:
        if self.fail_on_start:
            raise RuntimeError("synthetic cloud start failure")

    async def feed(self, pcm: bytes) -> None:
        if self.fail_on_feed:
            raise RuntimeError("synthetic cloud mid-call failure")

    async def next_final(self) -> str | None:
        return await self._finals.get()

    async def close(self) -> None:
        self.closed += 1
        await self._finals.put(None)


@pytest.fixture(autouse=True)
def fake_vosk(monkeypatch):
    module = ModuleType("vosk")
    module.KaldiRecognizer = MarkerKaldi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vosk", module)
    MarkerKaldi.delay_s, MarkerKaldi.fail_on, MarkerKaldi.threads = 0.0, None, []
    yield


def _workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "vosk-conversation"]


# ── off-loop conversational decoding ───────────────────────────────────────────────────────────────

async def test_slow_decode_never_blocks_feed_and_finals_keep_order():
    MarkerKaldi.delay_s = 0.05  # 2.5 frames of decode per frame: a stall that used to block the loop
    stt = MarkerConversation("model")
    await stt.start()
    started = time.perf_counter()
    for text in ("one", "two", "three"):
        await stt.feed(marker("TXT:", text))
    assert time.perf_counter() - started < 0.02
    assert [await asyncio.wait_for(stt.next_final(), 2) for _ in range(3)] == ["one", "two", "three"]
    assert threading.get_ident() not in MarkerKaldi.threads
    await stt.close()
    assert await stt.next_final() is None
    assert not _workers()


async def test_backlog_overflow_fails_closed():
    MarkerKaldi.delay_s = 0.2
    stt = MarkerConversation("model", max_backlog_frames=2)
    await stt.start()
    with pytest.raises(RuntimeError, match="backlog full"):
        for _ in range(10):
            await stt.feed(marker("TXT:", "x"))
    with pytest.raises(RuntimeError):  # stays failed
        await stt.feed(marker("TXT:", "y"))
    await stt.close()
    assert not _workers()


async def test_decode_failure_surfaces_on_the_next_feed():
    MarkerKaldi.fail_on = "bad"
    stt = MarkerConversation("model")
    await stt.start()
    await stt.feed(marker("TXT:", "bad"))
    for _ in range(100):
        await asyncio.sleep(0.01)
        try:
            await stt.feed(marker("TXT:", "after"))
        except RuntimeError as exc:
            assert "recognizer failed" in str(exc)
            break
    else:
        pytest.fail("decode failure was never reported")
    await stt.close()
    assert not _workers()


async def test_finals_overflow_fails_closed():
    stt = MarkerConversation("model")
    await stt.start()
    for i in range(20):  # nobody takes finals: more than the 16-slot queue
        await stt.feed(marker("TXT:", f"u{i}"))
    with pytest.raises(RuntimeError, match="overflowed"):
        for _ in range(200):
            await asyncio.sleep(0.01)
            await stt.feed(bytes(1920))
    await stt.close()


async def test_start_failure_raises_and_leaves_no_worker():
    stt = MarkerConversation("broken")
    with pytest.raises(RuntimeError, match="construction failure"):
        await stt.start()
    await stt.close()
    assert not _workers()


async def test_worker_import_failure_fails_start_instead_of_hanging(monkeypatch):
    monkeypatch.setitem(sys.modules, "vosk", ModuleType("vosk"))  # no KaldiRecognizer
    stt = MarkerConversation("model")
    with pytest.raises(ImportError):
        await asyncio.wait_for(stt.start(), 2)
    await stt.close()
    assert not _workers()


async def test_close_is_idempotent_and_still_ends_stream_when_cancelled():
    MarkerKaldi.delay_s = 0.3
    stt = MarkerConversation("model")
    await stt.start()
    await stt.feed(marker("TXT:", "slow"))
    await asyncio.sleep(0.01)  # the worker is inside a slow decode
    closing = asyncio.create_task(stt.close())
    await asyncio.sleep(0.01)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert await stt.next_final() is None  # end of stream posted despite the cancellation
    await stt.close()
    for _ in range(100):
        if not _workers():
            break
        await asyncio.sleep(0.01)
    assert not _workers()


async def test_full_call_with_threaded_recognizer_hangs_up_cleanly(env):  # noqa: F811 - shared fixture
    _, _, store = env
    rec = queue_call(store)
    bridge, synth = FakeBridge(lambda t: "Noted."), FakeSynth()
    MarkerKaldi.delay_s = 0.03

    async def phone(p):
        at = await _authenticated(p)
        await p.send(marker("TXT:", "a benign question"))
        await asyncio.sleep(0.5)
        assert any(decode(f).startswith("TTS:Noted.") for f in p.heard[at:])
        await p.hang_up()

    controller, _ = build(env, phone, bridge=bridge, synth=synth)
    controller._stt = lambda: MarkerConversation("model")
    await controller.start()
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    assert store.get(rec.call_id).status == "completed"
    assert [s["text"] for s in bridge.submissions if s["submission_id"].startswith("utt_")] == ["a benign question"]
    assert not _workers()


async def test_recognizer_failure_ends_the_call_and_submits_nothing_after(env):  # noqa: F811 - shared fixture
    _, _, store = env
    rec = queue_call(store)
    bridge = FakeBridge(lambda t: "Noted.")
    MarkerKaldi.fail_on = "bad"

    async def phone(p):
        await _authenticated(p)
        await p.send(marker("TXT:", "bad"))
        for _ in range(20):
            await asyncio.sleep(0.02)
            await p.send(marker("TXT:", "after the failure"))
        await asyncio.sleep(1)

    controller, _ = build(env, phone, bridge=bridge)
    controller._stt = lambda: MarkerConversation("model")
    await controller.start()
    assert await asyncio.wait_for(controller.run_once(), 10) == rec.call_id
    assert store.get(rec.call_id).status in {"completed", "failed"}
    assert not [s for s in bridge.submissions if s["submission_id"].startswith("utt_")]
    assert not _workers()


async def test_cancelled_call_stops_the_recognizer_thread(env):  # noqa: F811 - shared fixture
    _, _, store = env
    queue_call(store)
    in_call = asyncio.Event()

    async def phone(p):
        await _authenticated(p)
        in_call.set()
        await asyncio.sleep(30)

    controller, _ = build(env, phone)
    controller._stt = lambda: MarkerConversation("model")
    await controller.start()
    runner = asyncio.create_task(controller.run_once())
    await asyncio.wait_for(in_call.wait(), 10)
    assert _workers()
    runner.cancel()
    await asyncio.gather(runner, return_exceptions=True)
    for _ in range(200):
        if not _workers():
            break
        await asyncio.sleep(0.01)
    assert not _workers()


# ── CloudFallbackSTT + threaded VoskConversation ───────────────────────────────────────────────────

@pytest.mark.parametrize("fail_stage", ["start", "feed"])
async def test_cloud_fallback_stt_fails_over_to_threaded_vosk_and_cleans_worker(fail_stage):
    MarkerKaldi.delay_s = 0.03
    primary = FailingPrimarySTT(fail_on_start=(fail_stage == "start"), fail_on_feed=(fail_stage == "feed"))
    local = VoskConversation("model")
    stt = CloudFallbackSTT(primary, local)

    await stt.start()
    if fail_stage == "start":
        assert _workers()
    else:
        assert not _workers()

    for text in ("alpha", "beta", "gamma"):
        await stt.feed(marker("TXT:", text))

    assert len(_workers()) == 1
    assert primary.closed >= 1
    assert [await asyncio.wait_for(stt.next_final(), 2) for _ in range(3)] == ["alpha", "beta", "gamma"]
    assert threading.get_ident() not in MarkerKaldi.threads

    await stt.close()
    assert await stt.next_final() is None
    assert not _workers()


async def test_cloud_fallback_stt_backlog_overflow_raises_and_joins_worker():
    MarkerKaldi.delay_s = 0.2
    primary = FailingPrimarySTT(fail_on_start=True)
    local = VoskConversation("model", max_backlog_frames=2)
    stt = CloudFallbackSTT(primary, local)

    await stt.start()
    assert len(_workers()) == 1

    with pytest.raises(RuntimeError, match="post-auth recognizer backlog full"):
        for _ in range(10):
            await stt.feed(marker("TXT:", "overflow"))
    with pytest.raises(RuntimeError, match="post-auth recognizer backlog full"):
        await stt.feed(marker("TXT:", "still failed"))

    await stt.close()
    assert await stt.next_final() is None
    assert not _workers()


# ── bounded resampling ─────────────────────────────────────────────────────────────────────────────

def _speechlike(rate: int, seconds: float) -> bytes:
    n = int(rate * seconds)
    return struct.pack(f"<{n}h", *(int(9000 * math.sin(i * 0.013) * math.sin(i * 0.0007) + 3000 * math.sin(i * 0.31))
                                   for i in range(n)))


@pytest.mark.parametrize("src", [16000, 22050, 24000, 44100])
def test_slices_match_whole_buffer_and_never_pad_mid_buffer(src):
    pcm = _speechlike(src, 1.37)
    whole = resample(pcm, src, TRANSPORT_RATE)
    pieces = list(resample_slices(pcm, src, TRANSPORT_RATE))
    assert len(pieces) > 1
    assert all(len(p) % 1920 == 0 for p in pieces[:-1])
    joined = b"".join(pieces)
    assert len(joined) == len(whole)
    a = struct.unpack(f"<{len(whole) // 2}h", whole)
    b = struct.unpack(f"<{len(joined) // 2}h", joined)
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) <= 1


def test_exact_slice_multiple_borrows_nothing_past_the_end():
    pcm = _speechlike(16000, 1.2)  # exactly six 0.2 s slices
    pieces = list(resample_slices(pcm, 16000, TRANSPORT_RATE))
    assert [len(p) for p in pieces] == [19200] * 6
    whole = resample(pcm, 16000, TRANSPORT_RATE)
    a = struct.unpack(f"<{len(whole) // 2}h", whole)
    b = struct.unpack(f"<{len(whole) // 2}h", b"".join(pieces))
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) <= 1


@pytest.mark.parametrize("src, dst", [(0, 48000), (-16000, 48000), (16000, 0)])
def test_slices_reject_invalid_rates_like_resample(src, dst):
    with pytest.raises(ValueError):
        list(resample_slices(_speechlike(16000, 0.1), src, dst))


@pytest.mark.parametrize("src, dst", [(48000, 16000), (16000, 16000), (11025, 48000)])
def test_downsampling_identity_and_odd_rates_keep_one_whole_pass(src, dst):
    pcm = _speechlike(src, 0.5)
    assert list(resample_slices(pcm, src, dst)) == [resample(pcm, src, dst)]


def test_slices_reject_odd_pcm_like_resample():
    with pytest.raises(ValueError):
        list(resample_slices(b"\x00\x01\x02", 16000, 48000))


# ── reply pacing ──────────────────────────────────────────────────────────────────────────────────

class RecordingHandle(CallHandle):
    def __init__(self) -> None:
        super().__init__("pacing")
        self.sent: list[tuple[float, bytes]] = []

    async def send_audio(self, frame: bytes) -> None:
        self.sent.append((time.monotonic(), frame))


class OneBuffer:
    sample_rate = 16000

    def __init__(self, pcm: bytes) -> None:
        self.pcm = pcm

    async def prepare(self, text: str):
        async def chunks():
            yield self.pcm
        return SimpleNamespace(speak=True, text=text), chunks()


def _pacing_controller(tmp_path, pacing: float = 0.02):
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(Origin("s", "r", "matrix"), recipient="p", reason="pacing", now=time.time())
    settings = load_settings({"recipients": {"p": {"matrix_user_id": "@p:matrix.test"}}, "default_recipient": "p",
                              "auth": {"verifier": "none"}, "transport": "loopback"})
    controller = CallController(store=store, settings=settings, verifier=Mock(demo=False, verify=Mock()),
                                transport=Mock(is_loopback=True), prompts=Mock(), digit_recognizer_factory=None,
                                stt_factory=None, synth=None, info=None, bridge=None, clock=time.time,
                                frame_pacing_s=pacing)
    call = _Call(rec, RecordingHandle())
    call.grant = Mock(valid_for=Mock(return_value=True))
    call.deadline = time.time() + 60
    return controller, call


async def test_reply_holds_real_time_with_a_bounded_lead(tmp_path):
    controller, call = _pacing_controller(tmp_path)
    pcm = _speechlike(16000, 1.0)
    controller._synth = OneBuffer(pcm)  # type: ignore[assignment]
    withheld, heard, interrupted = await controller._speak(call, "a synthetic reply")
    assert (withheld, interrupted) == (False, False) and heard == len("a synthetic reply")
    sent = call.handle.sent
    expected = frames(b"".join(resample_slices(pcm, 16000, TRANSPORT_RATE)), TRANSPORT_RATE)
    assert [f for _, f in sent] == expected  # no mid-buffer padding, nothing dropped or repeated
    t0 = sent[0][0]
    lead = _PLAYBACK_LEAD_FRAMES * 0.02
    assert _PLAYBACK_LEAD_FRAMES >= 1
    assert sent[_PLAYBACK_LEAD_FRAMES][0] - t0 < 0.01  # the lead primes the source queue at once
    assert sent[_PLAYBACK_LEAD_FRAMES + 1][0] - t0 >= 0.015  # ...and no further
    for i, (at, _) in enumerate(sent):
        assert at - t0 >= i * 0.02 - lead - 0.005  # never more than the lead ahead of real time
    span = sent[-1][0] - t0
    assert (len(sent) - 1) * 0.02 - lead - 0.005 <= span <= (len(sent) - 1) * 0.02 + 0.06  # no cumulative drift


async def test_catch_up_after_a_stall_is_bounded_by_the_lead(tmp_path):
    controller, call = _pacing_controller(tmp_path)
    controller._synth = OneBuffer(_speechlike(16000, 1.0))  # type: ignore[assignment]
    handle = call.handle
    original = handle.send_audio
    stall_end = 0.0

    async def stalling(frame: bytes) -> None:
        nonlocal stall_end
        await original(frame)
        if len(handle.sent) == 10:
            time.sleep(0.2)  # the whole loop stalls for ten frames
            stall_end = time.monotonic()

    handle.send_audio = stalling  # type: ignore[method-assign]
    await controller._speak(call, "stall")
    times = [at for at, _ in handle.sent]
    for i in range(10, len(times)):  # re-primes the 60 ms queue after the stall, never floods it
        allowed = _PLAYBACK_LEAD_FRAMES + 1 + int((times[i] - stall_end + 0.003) / 0.02)
        assert i - 9 <= allowed, (i, round((times[i] - stall_end) * 1000, 1))
    assert times[-1] - times[0] >= (len(times) - 1) * 0.02 - 0.2 - 0.05  # the stalled time is not made up


async def test_long_cloud_buffer_starts_without_a_whole_buffer_stall(tmp_path):
    controller, call = _pacing_controller(tmp_path, pacing=0.0)
    controller._synth = OneBuffer(_speechlike(16000, 20.0))  # type: ignore[assignment]
    lags: list[float] = []

    async def monitor() -> None:
        while True:
            t = time.monotonic()
            await asyncio.sleep(0.005)
            lags.append(time.monotonic() - t - 0.005)

    watcher = asyncio.create_task(monitor())
    await asyncio.sleep(0.02)
    await controller._speak(call, "long")
    watcher.cancel()
    assert len(call.handle.sent) == 1000
    assert max(lags) < 0.25  # one 0.2 s slice at a time, not the 20 s buffer (several seconds)


async def test_barge_in_mid_slice_stops_within_one_frame(tmp_path):
    controller, call = _pacing_controller(tmp_path, pacing=0.002)
    controller._synth = OneBuffer(_speechlike(16000, 2.0))  # type: ignore[assignment]

    async def barge() -> None:
        while len(call.handle.sent) < 37:
            await asyncio.sleep(0)
        call.barge.set()

    trigger = asyncio.create_task(barge())
    withheld, heard, interrupted = await controller._speak(call, "x" * 100)
    await trigger
    assert interrupted and not withheld
    assert 37 <= len(call.handle.sent) <= 38
    assert 0 < heard < 100
