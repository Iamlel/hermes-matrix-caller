"""Opt-in wiring of the realtime speech prototype: config key, offline service plan, builders. Contacts
nothing (provider objects are constructed, never connected) and uses synthetic keys only."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import subprocess
import sys
import types
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from test_b1_elevenlabs_tts import (BOT, ENVIRON, OWNER, SYNTHETIC_KEY, TEXT_ENV, TYPED, VOICE_ID,
                                    FakeRecognizer, FakeSynthesizer, _binding_for, _make_plan,
                                    _raw_settings, _route, _write_private, home)

from matrix_caller import service
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.policy import InfoPolicy
from matrix_caller.realtime import DecoupledRecognizer, RealtimeScope, StreamingSynthesizer
from matrix_caller.speech.elevenlabs import ElevenLabsRealtimeSTT, ElevenLabsStreamTTS
from matrix_caller.speech.fallback import CloudFallbackSTT, CloudFallbackTTS

assert home  # shared fixture
INFO = InfoPolicy(redactor=lambda t: t)
ROOT = Path(__file__).resolve().parents[1]
MASTER_KEY = base64.b64encode(b"\x11" * 32).decode().rstrip("=")


@pytest.mark.parametrize("overrides", [None, {"realtime": "off"}, {"provider": "local"}])
def test_realtime_is_off_by_default_and_builds_nothing(home, overrides):
    plan = _make_plan(home, speech_overrides=overrides)
    assert plan.speech_realtime is False
    assert service.build_service_realtime(plan, FakeSynthesizer(()), lambda: FakeRecognizer(), INFO) is None


@pytest.mark.parametrize("value", ["true", "ON", "yes", "elevenlabs", ""])
def test_realtime_accepts_only_off_or_on(home, value):
    with pytest.raises(ConfigError, match="speech.realtime"):
        _make_plan(home, speech_overrides={"realtime": value})


def test_local_realtime_streams_local_tts_and_leaves_local_stt_alone(home):
    local_synth = FakeSynthesizer((b"\x01\x00",), sample_rate=22_050)
    local_factory = lambda: FakeRecognizer()
    plan = _make_plan(home, speech_overrides={"realtime": "on"})
    scope, synth, stt_factory = service.build_service_realtime(plan, local_synth, local_factory, INFO)
    assert isinstance(scope, RealtimeScope) and not scope.bound
    assert isinstance(synth, StreamingSynthesizer) and synth._primary is local_synth and synth._fallback is None
    assert synth.sample_rate == 22_050
    assert stt_factory is local_factory  # Vosk already feeds a worker thread without blocking


def test_cloud_realtime_reuses_the_configured_vendor_with_local_fallback(home, caplog):
    local_synth = FakeSynthesizer((b"\x01\x00",), sample_rate=22_050)
    plan = _make_plan(home, speech_overrides={"realtime": "on", "provider": "elevenlabs", "voice_id": VOICE_ID,
                                              "stt_provider": "elevenlabs"}, key=SYNTHETIC_KEY)
    with caplog.at_level(logging.DEBUG):
        scope, synth, stt_factory = service.build_service_realtime(plan, local_synth, lambda: FakeRecognizer(), INFO)
        stt = stt_factory()
    assert isinstance(synth._primary, ElevenLabsStreamTTS) and synth._fallback is local_synth
    assert synth.sample_rate == 16_000
    assert isinstance(stt, CloudFallbackSTT) and isinstance(stt._primary, DecoupledRecognizer)
    assert isinstance(stt._primary._inner, ElevenLabsRealtimeSTT) and stt._primary._scope is scope
    assert synth._scope is scope
    assert SYNTHETIC_KEY not in caplog.text + repr(synth) + repr(stt) + repr(scope)


def test_cloud_realtime_without_a_usable_key_streams_local_only(home):
    local_synth = FakeSynthesizer((b"\x01\x00",), sample_rate=22_050)
    plan = _make_plan(home, speech_overrides={"realtime": "on", "provider": "elevenlabs", "voice_id": VOICE_ID})
    _, synth, _ = service.build_service_realtime(plan, local_synth, lambda: FakeRecognizer(), INFO)
    assert synth._primary is local_synth and synth._fallback is None


def test_default_path_never_imports_the_realtime_package():
    code = ("import sys; import matrix_caller.service, matrix_caller.controller, matrix_caller.speech.fallback; "
            "assert not [m for m in sys.modules if m.startswith('matrix_caller.realtime')], 'imported'")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]


def _make_assignment_plan(home: Path, *, assignment_kind: str, realtime_mode: str) -> service.ServicePlan:
    speech = {
        "provider": "elevenlabs",
        "stt_provider": "elevenlabs",
        "voice_id": VOICE_ID,
        "realtime": realtime_mode,
    }
    if assignment_kind == "v1":
        return _make_plan(home, speech_overrides=speech, key=SYNTHETIC_KEY)
    raw = _raw_settings(speech_overrides=speech)
    raw.pop("owner_trial_id")
    raw["recipients"] = {
        "owner": {
            "matrix_user_id": OWNER,
            "room_id": TYPED,
            "owner_master_key": MASTER_KEY,
            "rtc_mode": "native",
        }
    }
    raw["eligible_rooms"] = [{"room_id": TYPED, "enabled": True}]
    raw["ring"] = {"enabled": True, "inbound": True}
    if assignment_kind == "v4_auto":
        raw["auto_rooms"] = True
        assignment = {
            "version": 4,
            "rooms": [TYPED],
            "auto_rooms": True,
            "bot": {"user_id": BOT, "device_id": "BOTDEV"},
            "owner": {"user_id": OWNER, "master_key": MASTER_KEY},
        }
    elif assignment_kind == "v3":
        raw["auto_rooms"] = False
        assignment = {
            "version": 3,
            "rooms": [TYPED],
            "bot": {"user_id": BOT, "device_id": "BOTDEV"},
            "owner": {"user_id": OWNER, "master_key": MASTER_KEY},
        }
    else:
        raise ValueError(f"unknown assignment_kind: {assignment_kind}")
    _write_private(home / "rtc-native" / "room.json", json.dumps(assignment))
    settings = load_settings(raw)
    return service.plan_service(_binding_for(home), settings, ENVIRON, TEXT_ENV, ring_first=False,
                                secret_getter=_route(SYNTHETIC_KEY))


@pytest.mark.parametrize("assignment_kind, expected_auto", [("v1", False), ("v3", False), ("v4_auto", True)])
@pytest.mark.parametrize("realtime_mode", ["off", "on"])
async def test_run_service_wires_auto_rooms_info_and_realtime(
    home: Path, monkeypatch, assignment_kind: str, expected_auto: bool, realtime_mode: str
):
    plan = _make_assignment_plan(home, assignment_kind=assignment_kind, realtime_mode=realtime_mode)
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

    assert captured["assignment_auto_rooms"] is expected_auto
    info = captured["info"]
    assert isinstance(info, InfoPolicy)
    synth = captured["synth"]
    stt = captured["stt_factory"]()  # type: ignore[operator]
    if realtime_mode == "on":
        scope = captured["realtime"]
        assert isinstance(scope, RealtimeScope)
        assert isinstance(synth, StreamingSynthesizer)
        assert synth._scope is scope
        assert synth._info is info
        assert isinstance(stt, CloudFallbackSTT)
        assert isinstance(stt._primary, DecoupledRecognizer)
        assert stt._primary._scope is scope
    else:
        assert captured["realtime"] is None
        assert isinstance(synth, CloudFallbackTTS)
        assert isinstance(stt, CloudFallbackSTT)
        assert isinstance(stt._primary, ElevenLabsRealtimeSTT)
