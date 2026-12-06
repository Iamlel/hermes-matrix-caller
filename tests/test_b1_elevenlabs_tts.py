"""Focused offline tests for production ElevenLabs TTS and post-auth STT with fail-open local fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import types
from collections.abc import AsyncGenerator
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from matrix_caller import service
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.speech.elevenlabs import ElevenLabsError, ElevenLabsRealtimeSTT, ElevenLabsStreamTTS
from matrix_caller.speech.fallback import (
    ELEVENLABS_KEY_ENV,
    CloudFallbackSTT,
    CloudFallbackTTS,
    build_stt_factory,
    build_synthesizer,
    collect_pcm,
    valid_elevenlabs_key,
    valid_voice_id,
)

OWNER = "@owner:example.org"
BOT = "@bot:example.org"
MEDIA = "!media:example.org"
TYPED = "!typed:example.org"
TRIAL = "a" * 32
RULE_ENV = "TEST_CALLER_RULE"
RULE = "(a * 7 + 3) % 10000"
ENVIRON = {RULE_ENV: RULE}
RTC_TOKEN = "synthetic-rtc-token"
TEXT_ENV = {
    "MATRIX_ACCESS_TOKEN": "synthetic-text-token",
    "MATRIX_DEVICE_ID": "TEXTDEV",
    "MATRIX_ALLOWED_ROOMS": TYPED,
    "MATRIX_CALL_MEDIA_ROOMS": MEDIA,
    "MATRIX_E2EE_MODE": "required",
    "MATRIX_ALLOWED_USERS": OWNER,
}
RTC = {
    "server_name": "example.org",
    "origin": "https://matrix.example.org:8448",
    "sfu_url": "wss://matrix.example.org:8448/livekit/sfu",
    "assignment_file": "rtc-native/room.json",
}
VOICE_ID = "VoiceId_Example123"
SYNTHETIC_KEY = "sk_synthetic_test_key_0123456789abcd"
SYNTHETIC_HEX_KEY = "0123456789abcdef0123456789abcdef"
#: The old plugin-owned key file, no longer read: tests plant a valid key there only to prove it is ignored.
OLD_KEY_FILE = Path("speech") / "elevenlabs-key"

PROMPT = "synthetic-spoken-sentinel"
PRIMARY_CHUNKS = (b"\x01\x00", b"\x02\x00")
LOCAL_PCM = b"\x0a\x00\x0a\x00\x14\x00\x14\x00"
LOCAL_PCM_16KHZ = b"\x0a\x00\x14\x00"


class FakeSynthesizer:
    def __init__(
        self,
        chunks: tuple[bytes, ...],
        *,
        sample_rate: int = 16_000,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.chunks = chunks
        self.sample_rate = sample_rate
        self.error = error
        self.delay_s = delay_s
        self.calls: list[str] = []
        self.finished = False

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        self.calls.append(text)
        for chunk in self.chunks:
            yield chunk
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        self.finished = True


class FakeRecognizer:
    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        start_error: Exception | None = None,
        start_delay_s: float = 0.0,
        feed_error: Exception | None = None,
        emit_on_feed: str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.start_error = start_error
        self.start_delay_s = start_delay_s
        self.feed_error = feed_error
        self.emit_on_feed = emit_on_feed
        self.error: str | None = None
        self.started = 0
        self.closed = 0
        self.fed: list[bytes] = []
        self.finals: asyncio.Queue[str | None] = asyncio.Queue()

    async def start(self) -> None:
        self.started += 1
        if self.start_delay_s > 0:
            await asyncio.sleep(self.start_delay_s)
        if self.start_error is not None:
            raise self.start_error

    async def feed(self, pcm: bytes) -> None:
        self.fed.append(pcm)
        if self.feed_error is not None:
            raise self.feed_error
        if self.emit_on_feed is not None:
            await self.finals.put(self.emit_on_feed)

    async def next_final(self) -> str | None:
        return await self.finals.get()

    async def close(self) -> None:
        self.closed += 1
        await self.finals.put(None)


def _write_private(path: Path, data: str | bytes, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")
    path.chmod(mode)
    return path


def _raw_settings(*, speech_overrides: dict[str, str] | None = None) -> dict:
    speech = {
        "prompt_pack_dir": "speech/prompts",
        "vosk_model_dir": "speech/vosk",
        "espeak_root": "speech/espeak",
    }
    if speech_overrides:
        speech.update(speech_overrides)
    return {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": MEDIA, "device_id": "PHONE", "rtc_mode": "native"}},
        "default_recipient": "owner",
        "auth": {
            "verifier": "mental_math",
            "mode": "env",
            "rule_env": RULE_ENV,
            "inputs": {"a": 4},
            "answer_digits": [4, 4],
            "max_attempts": 3,
        },
        "rtc": dict(RTC),
        "speech": speech,
        "owner_trial_id": TRIAL,
    }


@pytest.fixture
def home(tmp_path: Path) -> Path:
    root = tmp_path / "profile"
    (root / "rtc-native").mkdir(parents=True)
    _write_private(
        root / "rtc-native" / "room.json",
        json.dumps({"version": 1, "room_id": MEDIA, "devices": {OWNER: "PHONE", BOT: "BOTDEV"}}),
    )
    _write_private(
        root / "rtc-native" / "bot.json",
        json.dumps({"mxid": BOT, "device": "BOTDEV", "token": RTC_TOKEN}),
    )
    for name in ("prompts", "vosk", "espeak"):
        (root / "speech" / name).mkdir(parents=True)
    return root.resolve()


@pytest.fixture(autouse=True)
def no_ambient_elevenlabs_key(monkeypatch):
    """Keys reach these tests only through the injected secret route; an operator's real key never leaks in."""
    monkeypatch.delenv(ELEVENLABS_KEY_ENV, raising=False)


def _hermes_absent(monkeypatch) -> None:
    """A strictly standalone controller: Hermes's ``agent`` package is genuinely not importable."""
    monkeypatch.setitem(sys.modules, "agent", None)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", None)


def _route(value):
    """An in-memory stand-in for Hermes's ``get_secret``: the host scope holds the caller-check rule (which, with
    Hermes present, comes only through ``get_secret``) and ``value`` for the ElevenLabs key; no other name is ever
    requested."""

    def get_secret(name: str, default=None):
        if name == RULE_ENV:
            return RULE
        assert name == ELEVENLABS_KEY_ENV, "only the rule and the ElevenLabs key are ever requested"
        if isinstance(value, BaseException):
            raise value
        return default if value is None else value

    return get_secret


@pytest.fixture
def keep_umask():
    previous = service.os.umask(0o022)
    service.os.umask(previous)
    yield
    service.os.umask(previous)


def _binding_for(home: Path) -> service.ProfileBinding:
    return service.bind_profile(
        {},
        hermes_home=lambda: home,
        data_dir=lambda: home / "plugin-data" / "matrix-caller",
    )


def _make_plan(home: Path, *, speech_overrides: dict[str, str] | None = None, key=None) -> service.ServicePlan:
    settings = load_settings(_raw_settings(speech_overrides=speech_overrides))
    return service.plan_service(_binding_for(home), settings, ENVIRON, TEXT_ENV, ring_first=False,
                                secret_getter=_route(key))


# ── 1. ElevenLabs valid TTS configuration builds CloudFallbackTTS without leaking secrets ──────────


@pytest.mark.parametrize("key_value", [SYNTHETIC_KEY, SYNTHETIC_HEX_KEY])
def test_elevenlabs_valid_key_builds_cloud_fallback_without_leaking_key(home: Path, caplog, key_value: str):
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=22_050)

    with caplog.at_level(logging.DEBUG):
        plan = _make_plan(home, speech_overrides={"provider": "elevenlabs", "voice_id": VOICE_ID}, key=key_value)
        synth = service.build_service_synthesizer(plan, local_synth)

    assert set(plan.speech) == set(service.SPEECH_DIRS)
    assert plan.speech_provider == "elevenlabs"
    assert plan.speech_stt_provider == "local"
    assert plan.speech_voice_id == VOICE_ID
    assert (plan.speech_key_status, plan.speech_key_source) == ("ok", "hermes_secret")
    assert isinstance(synth, CloudFallbackTTS)
    assert isinstance(synth._primary, ElevenLabsStreamTTS)
    assert synth._primary._key == key_value
    assert synth._local is local_synth
    assert repr(synth) == "CloudFallbackTTS()"
    assert key_value not in repr(plan)
    assert key_value not in repr(synth)
    assert key_value not in caplog.text


# ── 2. Local / omitted providers and invalid provider, stt_provider, or voice_id ───────────────────


@pytest.mark.parametrize("speech_overrides", [None, {"provider": "local"}, {"stt_provider": "local"}])
def test_local_or_omitted_providers_return_local_adapters_unchanged(home: Path, speech_overrides):
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=22_050)
    local_stt_factory = lambda: FakeRecognizer()
    plan = _make_plan(home, speech_overrides=speech_overrides)
    assert plan.speech_provider == "local"
    assert plan.speech_stt_provider == "local"
    assert plan.speech_voice_id == ""
    assert plan.speech_key_status == ""
    assert service.build_service_synthesizer(plan, local_synth) is local_synth
    assert service.build_service_stt_factory(plan, local_stt_factory) is local_stt_factory


@pytest.mark.parametrize(
    "speech_overrides",
    [
        {"provider": "elevenlabs"},
        {"provider": "elevenlabs", "voice_id": ""},
        {"provider": "elevenlabs", "voice_id": "../etc"},
        {"provider": "elevenlabs", "voice_id": "bad voice"},
        {"provider": "elevenlabs", "voice_id": "v" * 65},
        {"provider": "unknown", "voice_id": VOICE_ID},
        {"stt_provider": "unknown"},
    ],
    ids=[
        "missing-voice",
        "empty-voice",
        "path-traversal-voice",
        "space-voice",
        "long-voice",
        "bad-provider",
        "bad-stt-provider",
    ],
)
def test_invalid_speech_provider_or_voice_id_raises_config_error(home: Path, speech_overrides):
    with pytest.raises(ConfigError):
        _make_plan(home, speech_overrides=speech_overrides)


def test_builders_reject_unsupported_providers():
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=22_050)
    with pytest.raises(ValueError, match="unsupported speech provider"):
        build_synthesizer(local_synth, provider="other", voice_id=VOICE_ID, key_loader=lambda: SYNTHETIC_KEY)
    with pytest.raises(ValueError, match="unsupported speech stt_provider"):
        build_stt_factory(lambda: FakeRecognizer(), stt_provider="other", key_loader=lambda: SYNTHETIC_KEY)


def test_validators_accept_and_reject_expected_formats():
    assert valid_voice_id(VOICE_ID)
    assert not valid_voice_id("../bad")
    assert not valid_voice_id("voice\n")
    assert valid_elevenlabs_key(SYNTHETIC_KEY)
    assert valid_elevenlabs_key(SYNTHETIC_HEX_KEY)
    for bad in ("short", f" {SYNTHETIC_KEY}", f'"{SYNTHETIC_KEY}"', f"{SYNTHETIC_KEY}\n", "k" * 257, "sk_bad!key_123456"):
        assert not valid_elevenlabs_key(bad)


# ── 3. Missing, bad, or refused keys fail open to local TTS & STT with fixed reasons and no secret leaks ───


class _RefusedLookup(RuntimeError):
    pass


@pytest.mark.parametrize(
    "route_value, expected_reason",
    [
        (None, "key_missing"),
        ("", "key_missing"),
        ("sk_multiline_secret_sentinel_0123456789\nsk_second_line_0123456789", "key_malformed"),
        ("garbage with spaces & quotes 'secret-sentinel'!", "key_malformed"),
        ("sk_oversized_secret_" + "x" * 300, "key_malformed"),
        (b"sk_bytes_secret_sentinel_0123456789", "key_malformed"),
        (_RefusedLookup("refused sk_refused_secret_sentinel_0123"), "key_unavailable"),
    ],
    ids=["missing", "empty", "multiline", "garbage", "oversized", "not-a-string", "refused"],
)
def test_bad_or_missing_key_fails_open_for_tts_and_stt_with_fixed_reason_and_no_secret_leak(
    home: Path, caplog, route_value, expected_reason: str
):
    # A valid key in the old key file must never rescue a missing or bad routed key.
    _write_private(home / OLD_KEY_FILE, SYNTHETIC_KEY + "\n", mode=0o600)
    if isinstance(route_value, bytes):
        secret = route_value.decode()
    else:
        secret = str(route_value) if route_value else "sentinel-not-present"
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=22_050)
    local_stt = FakeRecognizer()

    with caplog.at_level(logging.INFO, logger="matrix_caller.speech.fallback"):
        plan = _make_plan(
            home,
            speech_overrides={"provider": "elevenlabs", "stt_provider": "elevenlabs", "voice_id": VOICE_ID},
            key=route_value,
        )
        synth = service.build_service_synthesizer(plan, local_synth)
        stt = service.build_service_stt_factory(plan, lambda: local_stt)()

    assert plan.speech_key_status == f"local_fallback:{expected_reason}"
    assert synth is local_synth
    assert stt is local_stt
    assert f"rtc_speech stage=configure outcome=local_fallback reason={expected_reason}" in caplog.text
    assert f"rtc_speech stage=stt_configure outcome=local_fallback reason={expected_reason}" in caplog.text
    assert secret not in caplog.text
    assert secret not in repr(plan)
    assert secret not in repr(synth)
    assert secret not in repr(stt)
    assert SYNTHETIC_KEY not in caplog.text and SYNTHETIC_KEY not in repr(plan)


# ── 4. Cloud TTS failures discard partial audio and fall back to resampled local audio ─────────────


async def test_cloud_fallback_tts_yields_single_cloud_buffer_on_success():
    primary = FakeSynthesizer(PRIMARY_CHUNKS)
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=32_000)
    tts = CloudFallbackTTS(primary, local_synth)

    assert await collect_pcm(primary, PROMPT) == b"".join(PRIMARY_CHUNKS)
    primary.calls.clear()
    primary.finished = False

    emitted = [(chunk, primary.finished) async for chunk in tts.synthesize(PROMPT)]
    assert tts.sample_rate == 16_000
    assert emitted == [(b"".join(PRIMARY_CHUNKS), True)]
    assert primary.calls == [PROMPT]
    assert local_synth.calls == []


@pytest.mark.parametrize(
    "error, delay_s, timeout_s, expected_reason",
    [
        (RuntimeError("synthetic-generic-detail"), 0.0, 5.0, "unavailable"),
        (ElevenLabsError("quota_exceeded: secret-billing-detail"), 0.0, 5.0, "cloud_error"),
        (ElevenLabsError("rate_limited: sk_secret_in_error_12345678"), 0.0, 5.0, "cloud_error"),
        (None, 0.2, 0.02, "timeout"),
    ],
    ids=["generic-error", "quota-exceeded", "rate-limited", "timeout"],
)
async def test_cloud_synthesis_failure_discards_partial_audio_and_logs_fixed_reason_only(
    caplog, error: Exception | None, delay_s: float, timeout_s: float, expected_reason: str
):
    primary = FakeSynthesizer(PRIMARY_CHUNKS[:1], error=error, delay_s=delay_s)
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=32_000)
    tts = CloudFallbackTTS(primary, local_synth, timeout_s=timeout_s)

    with caplog.at_level(logging.DEBUG, logger="matrix_caller.speech.fallback"):
        emitted = [chunk async for chunk in tts.synthesize(PROMPT)]

    assert b"".join(emitted) == LOCAL_PCM_16KHZ
    assert primary.calls == local_synth.calls == [PROMPT]
    assert f"rtc_speech stage=tts outcome=local_fallback reason={expected_reason}" in caplog.text
    assert PROMPT not in caplog.text
    if error is not None:
        assert str(error) not in caplog.text
    assert "sk_secret" not in caplog.text


async def test_cloud_fallback_tts_propagates_cancellation_without_speaking():
    started = asyncio.Event()
    release = asyncio.Event()
    local_synth = FakeSynthesizer((LOCAL_PCM,), sample_rate=32_000)
    emitted: list[bytes] = []

    class StalledPrimary:
        async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
            yield PRIMARY_CHUNKS[0]
            started.set()
            await release.wait()

    async def consume() -> None:
        tts = CloudFallbackTTS(StalledPrimary(), local_synth, timeout_s=5.0)
        async for chunk in tts.synthesize(PROMPT):
            emitted.append(chunk)

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert emitted == []
    assert local_synth.calls == []


# ── 5. ElevenLabs post-auth STT configuration, fail-open start, and mid-call failover ──────────────


def test_elevenlabs_stt_independent_of_tts_builds_cloud_fallback_without_leaking_key(home: Path, caplog):
    local_stt = FakeRecognizer()

    with caplog.at_level(logging.DEBUG):
        # Note: provider stays "local" and voice_id is omitted; stt_provider is independent!
        plan = _make_plan(home, speech_overrides={"stt_provider": "elevenlabs", "language_code": "en"},
                          key=SYNTHETIC_KEY)
        factory = service.build_service_stt_factory(plan, lambda: local_stt)
        stt = factory()

    assert plan.speech_provider == "local"
    assert plan.speech_stt_provider == "elevenlabs"
    assert plan.speech_language_code == "en"
    assert plan.speech_key_status == "ok"
    assert isinstance(stt, CloudFallbackSTT)
    assert isinstance(stt._primary, ElevenLabsRealtimeSTT)
    assert stt._local is local_stt
    assert parse_qs(urlsplit(stt._primary._url).query)["language_code"] == ["en"]
    assert repr(stt) == "CloudFallbackSTT()"
    assert SYNTHETIC_KEY not in repr(plan)
    assert SYNTHETIC_KEY not in repr(stt)
    assert SYNTHETIC_KEY not in caplog.text


@pytest.mark.parametrize(
    "start_error, start_delay_s, start_timeout_s, expected_reason",
    [
        (OSError("synthetic-connect-error-sentinel"), 0.0, 5.0, "unavailable"),
        (ElevenLabsError("auth_error: sk_secret_start_123456"), 0.0, 5.0, "cloud_error"),
        (None, 0.2, 0.02, "timeout"),
    ],
    ids=["connect-error", "cloud-error", "start-timeout"],
)
async def test_cloud_fallback_stt_start_failure_falls_back_to_local(
    caplog,
    start_error: Exception | None,
    start_delay_s: float,
    start_timeout_s: float,
    expected_reason: str,
):
    transcript = "local-fallback-transcript-sentinel"
    primary = FakeRecognizer(start_error=start_error, start_delay_s=start_delay_s)
    local = FakeRecognizer(emit_on_feed=transcript)
    stt = CloudFallbackSTT(primary, local, start_timeout_s=start_timeout_s)

    with caplog.at_level(logging.DEBUG, logger="matrix_caller.speech.fallback"):
        await stt.start()
        await stt.feed(b"\x01\x00" * 160)
        got = await asyncio.wait_for(stt.next_final(), timeout=2.0)
        await stt.close()

    assert got == transcript
    assert local.started == 1
    assert primary.closed >= 1
    assert local.fed == [b"\x01\x00" * 160]
    assert f"rtc_speech stage=stt_start outcome=local_fallback reason={expected_reason}" in caplog.text
    assert transcript not in caplog.text
    if start_error is not None:
        assert str(start_error) not in caplog.text
    assert "sk_secret" not in caplog.text


async def test_cloud_fallback_stt_mid_call_quota_error_fails_over_cleanly_to_local(caplog):
    primary = FakeRecognizer()
    local = FakeRecognizer(emit_on_feed="spoken after quota failover")
    stt = CloudFallbackSTT(primary, local)

    with caplog.at_level(logging.DEBUG, logger="matrix_caller.speech.fallback"):
        await stt.start()
        await primary.finals.put("first cloud phrase")
        assert await asyncio.wait_for(stt.next_final(), timeout=2.0) == "first cloud phrase"

        # Simulate mid-call ElevenLabs quota_exceeded: sets primary.error and ends stream with None.
        primary.error = "quota_exceeded"
        await primary.finals.put(None)

        next_task = asyncio.create_task(stt.next_final())
        await asyncio.sleep(0.02)
        await stt.feed(b"\x02\x00" * 160)
        got = await asyncio.wait_for(next_task, timeout=2.0)
        await stt.close()

    assert got == "spoken after quota failover"
    assert local.started == 1
    assert local.fed == [b"\x02\x00" * 160]
    assert "rtc_speech stage=stt_stream outcome=local_fallback reason=quota_exceeded" in caplog.text
    assert "spoken after quota failover" not in caplog.text
    assert "first cloud phrase" not in caplog.text


async def test_cloud_fallback_stt_mid_call_feed_exception_wakes_next_final_and_falls_back(caplog):
    primary = FakeRecognizer(feed_error=RuntimeError("synthetic-ws-send-secret-detail"))
    local = FakeRecognizer(emit_on_feed="rescued local utterance")
    stt = CloudFallbackSTT(primary, local)

    with caplog.at_level(logging.DEBUG, logger="matrix_caller.speech.fallback"):
        await stt.start()
        # next_final is already waiting on primary when feed() fails mid-call.
        waiting = asyncio.create_task(stt.next_final())
        await asyncio.sleep(0.02)
        await stt.feed(b"\x03\x00" * 160)
        got = await asyncio.wait_for(waiting, timeout=2.0)
        await stt.close()

    assert got == "rescued local utterance"
    assert local.started == 1
    assert local.fed == [b"\x03\x00" * 160]
    assert "rtc_speech stage=stt_feed outcome=local_fallback reason=unavailable" in caplog.text
    assert "synthetic-ws-send-secret-detail" not in caplog.text
    assert "rescued local utterance" not in caplog.text


# ── 6. Pre-auth invariant: digit_recognizer_factory stays VoskDigitRecognizer in run_service ───────


async def test_run_service_keeps_pre_auth_digit_recognizer_local_when_cloud_tts_and_stt_enabled(
    home: Path, monkeypatch
):
    plan = _make_plan(
        home,
        speech_overrides={
            "provider": "elevenlabs",
            "stt_provider": "elevenlabs",
            "voice_id": VOICE_ID,
            "language_code": "en",
        },
        key=SYNTHETIC_KEY,
    )

    sentinel_model = object()
    captured: dict[str, object] = {}

    class StubEspeak:
        sample_rate = 22050

        def __init__(self, root: Path) -> None:
            self.root = root

        async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
            yield b"\x00\x00"

    class StubDigitRecognizer:
        sample_rate = 16000

        def __init__(self, model, *, allow_oh: bool = False) -> None:
            self.model = model
            self.allow_oh = allow_oh

    class StubConversation:
        sample_rate = 16000

        def __init__(self, model) -> None:
            self.model = model

        async def start(self) -> None:
            pass

        async def feed(self, pcm: bytes) -> None:
            pass

        async def next_final(self) -> str | None:
            return None

        async def close(self) -> None:
            pass

    class StubMatrix:
        async def verify_account(self) -> None:
            pass

    class StubTransport:
        async def close(self) -> None:
            pass

    class StubController:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def start(self) -> None:
            pass

        async def serve_forever(self, stop: asyncio.Event) -> None:
            return

    fake_agent = types.ModuleType("agent")
    fake_redact = types.ModuleType("agent.redact")
    fake_redact.redact_sensitive_text = lambda text, *, force=False: text  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent", fake_agent)
    monkeypatch.setitem(sys.modules, "agent.redact", fake_redact)

    from matrix_caller import bridge as bridge_mod
    from matrix_caller.speech import base as base_mod
    from matrix_caller.speech import espeak_local as espeak_mod
    from matrix_caller.speech import vosk_local as vosk_mod

    monkeypatch.setattr(espeak_mod, "EspeakLocal", StubEspeak)
    monkeypatch.setattr(base_mod.PromptPack, "load", classmethod(lambda cls, directory: object()))
    monkeypatch.setattr(vosk_mod, "load_model", lambda path: sentinel_model)
    monkeypatch.setattr(vosk_mod, "VoskDigitRecognizer", StubDigitRecognizer)
    monkeypatch.setattr(vosk_mod, "VoskConversation", StubConversation)
    monkeypatch.setattr(bridge_mod, "HermesGatewayBridge", lambda *, home: object())

    async def fake_build_transport(p, store):
        return StubMatrix(), StubTransport()

    monkeypatch.setattr(service, "build_transport", fake_build_transport)
    monkeypatch.setattr(service, "ProfileCallController", StubController)

    await service.run_service(plan, store=object())  # type: ignore[arg-type]

    digit_rec = captured["digit_recognizer_factory"]()  # type: ignore[operator]
    post_stt = captured["stt_factory"]()  # type: ignore[operator]
    synth = captured["synth"]

    assert isinstance(digit_rec, StubDigitRecognizer)
    assert digit_rec.model is sentinel_model
    assert isinstance(post_stt, CloudFallbackSTT)
    assert isinstance(post_stt._primary, ElevenLabsRealtimeSTT)
    assert isinstance(post_stt._local, StubConversation)
    assert isinstance(synth, CloudFallbackTTS)
    assert isinstance(synth._primary, ElevenLabsStreamTTS)
    assert isinstance(synth._local, StubEspeak)


# ── 7. Offline service.main(["check"]) for local, TTS-only, STT-only, and combined ─────────────────


@pytest.mark.parametrize(
    "speech_overrides, key_mode, expected_status",
    [
        ({"provider": "local"}, None, None),
        ({"provider": "elevenlabs", "voice_id": VOICE_ID}, "valid", "ok"),
        ({"provider": "elevenlabs", "voice_id": VOICE_ID}, "missing", "local_fallback:key_missing"),
        ({"provider": "elevenlabs", "voice_id": VOICE_ID}, "old_file_only", "local_fallback:key_missing"),
        ({"stt_provider": "elevenlabs"}, "valid", "ok"),
        ({"stt_provider": "elevenlabs"}, "missing", "local_fallback:key_missing"),
        ({"provider": "elevenlabs", "stt_provider": "elevenlabs", "voice_id": VOICE_ID}, "valid", "ok"),
        (
            {"provider": "elevenlabs", "stt_provider": "elevenlabs", "voice_id": VOICE_ID},
            "malformed",
            "local_fallback:key_malformed",
        ),
    ],
    ids=[
        "local",
        "tts-valid-key",
        "tts-missing-key",
        "tts-old-key-file-only",
        "stt-only-valid-key",
        "stt-only-missing-key",
        "both-valid-key",
        "both-malformed-key",
    ],
)
def test_offline_service_main_check_passes_without_network(
    home: Path,
    monkeypatch,
    capsys,
    caplog,
    keep_umask,
    speech_overrides: dict[str, str],
    key_mode: str | None,
    expected_status: str | None,
):
    _hermes_absent(monkeypatch)  # standalone: the key comes only from the controller's explicit environment
    if key_mode == "valid":
        monkeypatch.setenv(ELEVENLABS_KEY_ENV, SYNTHETIC_KEY)
    elif key_mode == "old_file_only":
        _write_private(home / OLD_KEY_FILE, SYNTHETIC_KEY + "\n", mode=0o600)
    elif key_mode == "malformed":
        monkeypatch.setenv(ELEVENLABS_KEY_ENV, "bad key with spaces")

    binding = _binding_for(home)
    settings = load_settings(_raw_settings(speech_overrides=speech_overrides))
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: settings)
    monkeypatch.setattr(service, "read_text_settings", lambda environ: dict(TEXT_ENV))
    monkeypatch.setenv(RULE_ENV, RULE)

    with caplog.at_level(logging.INFO, logger="matrix_caller.service"):
        rc = service.main(["check"])

    out = capsys.readouterr().out
    assert rc == 0
    assert "CONTROLLER_CHECK_OK" in out
    assert SYNTHETIC_KEY not in out
    assert SYNTHETIC_KEY not in caplog.text
    if expected_status is not None:
        expected_provider = speech_overrides.get("provider", "local")
        expected_stt_provider = speech_overrides.get("stt_provider", "local")
        assert (
            f"rtc_speech stage=check provider={expected_provider} "
            f"stt_provider={expected_stt_provider} key_status={expected_status}"
        ) in caplog.text
