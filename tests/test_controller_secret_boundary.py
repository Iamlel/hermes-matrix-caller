"""Catalog review (rule 11): the controller never reads the Hermes profile ``.env`` or the text gateway's access
token, takes the text gateway's nonsecret settings only from its own explicit environment, and resolves the
caller-check rule and the optional ElevenLabs key through Hermes's public ``agent.secret_scope.get_secret`` (Hermes
host) or its own environment (only when Hermes is genuinely absent; see also test_rule_secret_boundary.py). No key file is ever read: the old plugin-owned key file is
planted in these tests only to prove it is never opened.

Offline only: synthetic identifiers and keys in a temporary profile home; nothing contacts a network."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
import types
from collections.abc import Mapping
from pathlib import Path

import pytest

from matrix_caller import service
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.speech import fallback
from matrix_caller.speech.fallback import CloudFallbackTTS

ROOT = Path(__file__).resolve().parents[1]
OWNER = "@owner:example.org"
BOT = "@bot:example.org"
MEDIA = "!media:example.org"
TYPED = "!typed:example.org"
RULE_ENV = "TEST_CALLER_RULE"
RULE = "(a * 7 + 3) % 10000"
RTC_TOKEN = "synthetic-rtc-token"
TEXT_TOKEN = "synthetic-text-gateway-token"
KEY_ENV = "ELEVENLABS_API_KEY"
HOST_KEY = "sk_synthetic_hermes_scope_key_0123"
ENV_KEY = "sk_synthetic_controller_env_key_0123"
FILE_KEY = "sk_synthetic_legacy_file_key_01234"
#: The old plugin-owned key file (no longer read); valid synthetic keys are planted there to prove it is never opened.
OLD_KEY_FILE = Path("speech") / "elevenlabs-key"
VOICE_ID = "VoiceId_Example123"
TEXT_SETTINGS = {"MATRIX_DEVICE_ID": "TEXTDEV", "MATRIX_ALLOWED_ROOMS": TYPED, "MATRIX_CALL_MEDIA_ROOMS": MEDIA,
                 "MATRIX_E2EE_MODE": "required", "MATRIX_ALLOWED_USERS": OWNER}
CLOUD = {"provider": "elevenlabs", "stt_provider": "elevenlabs", "voice_id": VOICE_ID}


def raw_settings(speech=None):
    return {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": MEDIA, "device_id": "PHONE", "rtc_mode": "native"}},
        "default_recipient": "owner",
        "auth": {"verifier": "mental_math", "mode": "env", "rule_env": RULE_ENV, "inputs": {"a": 4},
                 "answer_digits": [4, 4], "max_attempts": 3},
        "rtc": {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
                "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"},
        "speech": {"prompt_pack_dir": "speech/prompts", "vosk_model_dir": "speech/vosk", "espeak_root": "speech/espeak",
                   **(speech or {})},
    }


def write_private(path: Path, data: str, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    path.chmod(mode)
    return path


@pytest.fixture
def home(tmp_path):
    root = tmp_path / "profile"
    write_private(root / "rtc-native" / "room.json",
                  json.dumps({"version": 1, "room_id": MEDIA, "devices": {OWNER: "PHONE", BOT: "BOTDEV"}}))
    write_private(root / "rtc-native" / "bot.json", json.dumps({"mxid": BOT, "device": "BOTDEV", "token": RTC_TOKEN}))
    for name in ("prompts", "vosk", "espeak"):
        (root / "speech" / name).mkdir(parents=True)
    # A profile .env exactly as the text gateway keeps it. The controller must never open it: its token even equals
    # the RTC token here, and its settings differ from the controller's explicit environment.
    write_private(root / ".env", f"MATRIX_ACCESS_TOKEN={RTC_TOKEN}\nMATRIX_DEVICE_ID=BOTDEV\n"
                                 f"MATRIX_ALLOWED_ROOMS={MEDIA}\nMATRIX_E2EE_MODE=optional\n{KEY_ENV}={FILE_KEY}\n")
    return root.resolve()


@pytest.fixture(autouse=True)
def no_ambient_key(monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.delenv("MATRIX_ACCESS_TOKEN", raising=False)


def binding_for(home):
    return service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home / "plugin-data" / "matrix-caller")


class Recording(Mapping):
    """A read-only mapping that records every key looked up and refuses to be enumerated."""

    def __init__(self, data):
        self._data, self.looked_up = dict(data), []

    def __getitem__(self, key):
        self.looked_up.append(key)
        return self._data[key]

    def get(self, key, default=None):
        self.looked_up.append(key)
        return self._data.get(key, default)

    def __contains__(self, key):
        self.looked_up.append(key)
        return key in self._data

    def __iter__(self):
        raise AssertionError("the controller must not enumerate this mapping")

    def __len__(self):
        return len(self._data)


class Opens:
    """Paths opened while active, from the interpreter's ``open`` audit event (covers open, os.open, io.open)."""

    active: list | None = None
    installed = False

    @classmethod
    def hook(cls, event, args):
        if event == "open" and cls.active is not None and args and isinstance(args[0], (str, bytes, os.PathLike)):
            cls.active.append(os.fsdecode(args[0]))

    def __enter__(self):
        if not Opens.installed:
            sys.addaudithook(Opens.hook)
            Opens.installed = True
        self.paths = Opens.active = []
        return self

    def __exit__(self, *exc):
        Opens.active = None

    def touched(self, path: Path) -> bool:
        return any(Path(p).resolve() == path.resolve() for p in self.paths if os.path.isabs(p) or os.path.exists(p))


def fake_hermes(monkeypatch, values=None, error=None):
    """Install a stand-in for Hermes's public ``agent.secret_scope`` that records every requested name.

    The host scope holds the caller-check rule (with Hermes present the controller takes it only from
    ``get_secret``); ``values`` and ``error`` describe the other names (the ElevenLabs key). A refused, missing or
    broken lookup of the rule itself is covered by test_rule_secret_boundary.py: the controller refuses to start."""
    calls = []
    host = {RULE_ENV: RULE, **(values or {})}

    def get_secret(name, default=None):
        calls.append(name)
        if error is not None and name != RULE_ENV:
            raise error
        return host.get(name, default)

    package = types.ModuleType("agent")
    package.__path__ = []
    module = types.ModuleType("agent.secret_scope")
    module.get_secret = get_secret
    package.secret_scope = module
    monkeypatch.setitem(sys.modules, "agent", package)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", module)
    return calls


def standalone(monkeypatch):
    """A controller environment without the Hermes runtime: importing ``agent`` fails."""
    monkeypatch.setitem(sys.modules, "agent", None)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", None)


def plan(home, *, speech=None, text=None, environ=None):
    return service.plan_service(binding_for(home), load_settings(raw_settings(speech)),
                                {RULE_ENV: RULE} if environ is None else environ,
                                dict(TEXT_SETTINGS) if text is None else text)


# ── 1. text gateway settings: explicit controller environment, never the profile .env or the token ─────────────


def test_text_settings_come_only_from_the_explicit_controller_environment():
    environ = Recording({**TEXT_SETTINGS, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN, "UNRELATED_SECRET": "x",
                         "MATRIX_CALL_MEDIA_ROOMS": MEDIA})
    assert service.read_text_settings(environ) == TEXT_SETTINGS
    assert set(environ.looked_up) <= set(TEXT_SETTINGS), "only the five nonsecret settings are looked up"
    assert "MATRIX_ACCESS_TOKEN" not in environ.looked_up
    assert service.TEXT_ENV_KEYS == ("MATRIX_DEVICE_ID", "MATRIX_ALLOWED_ROOMS", "MATRIX_CALL_MEDIA_ROOMS",
                                     "MATRIX_ALLOWED_USERS", "MATRIX_E2EE_MODE")
    assert not hasattr(service, "read_text_env") and not hasattr(service, "TEXT_TOKEN_ENV")


def test_service_source_has_no_dotenv_parser_or_token_comparison():
    source = (ROOT / "matrix_caller" / "service.py").read_text(encoding="utf-8")
    for needle in ("dotenv", "MATRIX_ACCESS_TOKEN", '/ ".env"', "compare_digest"):
        assert needle not in source, needle


def test_main_check_never_opens_the_profile_env_nor_imports_dotenv_nor_looks_up_the_token(home, monkeypatch, capsys):
    binding = binding_for(home)
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings(CLOUD)))
    monkeypatch.setitem(sys.modules, "dotenv", None)  # any dotenv import now fails
    calls = fake_hermes(monkeypatch, {KEY_ENV: HOST_KEY})
    for key, value in {**TEXT_SETTINGS, RULE_ENV: RULE, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN}.items():
        monkeypatch.setenv(key, value)
    with Opens() as opens:
        assert service.main(["check"]) == 0
    assert "CONTROLLER_CHECK_OK" in capsys.readouterr().out
    assert not opens.touched(home / ".env")
    assert sorted(calls) == sorted([KEY_ENV, RULE_ENV]), "get_secret: the key and the rule, never the text token"


# ── 2. fail-closed text/RTC device separation ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_a_distinct_well_formed_text_device_is_accepted_and_the_token_is_never_looked_up(home, monkeypatch, mode):
    # The synthetic rule: from the Hermes host scope (fake_hermes) or, genuinely standalone, the explicit environment.
    fake_hermes(monkeypatch) if mode == "hermes" else standalone(monkeypatch)
    text = Recording({**TEXT_SETTINGS, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN})
    result = plan(home, text=text)
    assert result.record["device"] == "BOTDEV"
    assert "MATRIX_ACCESS_TOKEN" not in text.looked_up


@pytest.mark.parametrize("device", [None, "", " TEXTDEV", "TEXTDEV\n", "TEXT DEV", "TEXTDEV,OTHER", "BOT/DEV",
                                    "D" * 129, "TÉXTDEV", "BOTDEV"],
                         ids=["missing", "empty", "leading-space", "newline", "space", "list", "slash", "too-long",
                              "non-ascii", "equal-to-rtc-device"])
def test_text_device_missing_empty_malformed_or_equal_refuses_even_with_a_token_present(home, device):
    text = {**TEXT_SETTINGS, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN}
    if device is None:
        text.pop("MATRIX_DEVICE_ID")
    else:
        text["MATRIX_DEVICE_ID"] = device
    with pytest.raises(ConfigError) as refused:
        plan(home, text=text)
    assert TEXT_TOKEN not in str(refused.value) and RTC_TOKEN not in str(refused.value)
    if device:
        assert device not in str(refused.value) or device == "BOTDEV"


def test_text_settings_read_from_the_controller_environment_never_fall_back_to_the_profile_env(home):
    # The profile .env names the RTC device as MATRIX_DEVICE_ID; without the controller setting, plan refuses.
    with Opens() as opens:
        settings = service.read_text_settings({k: v for k, v in TEXT_SETTINGS.items() if k != "MATRIX_DEVICE_ID"})
        with pytest.raises(ConfigError, match="MATRIX_DEVICE_ID"):
            plan(home, text=settings)
    assert not opens.touched(home / ".env")


# ── 3. ElevenLabs key: get_secret (Hermes host) / controller environment (Hermes absent) / never a file ─────────


def test_local_mode_resolves_no_key_and_opens_no_key_file(home, monkeypatch):
    calls = fake_hermes(monkeypatch, {KEY_ENV: HOST_KEY})
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    environ = Recording({RULE_ENV: RULE, KEY_ENV: ENV_KEY})
    with Opens() as opens:
        result = plan(home, environ=environ)
    assert (result.speech_key_status, result.speech_key_source) == ("", "")
    assert calls == [RULE_ENV], "local speech never asks for the key; the rule comes only through get_secret"
    assert environ.looked_up == []
    assert not opens.touched(home / OLD_KEY_FILE) and not opens.touched(home / ".env")
    local = object()
    assert service.build_service_synthesizer(result, local) is local


def test_hermes_host_get_secret_is_the_only_route_and_no_key_file_is_opened(home, monkeypatch, caplog):
    calls = fake_hermes(monkeypatch, {KEY_ENV: HOST_KEY})
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    with Opens() as opens, caplog.at_level(logging.DEBUG):
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: ENV_KEY})
        synth = service.build_service_synthesizer(result, object())
        stt = service.build_service_stt_factory(result, object)()
    assert (result.speech_key_status, result.speech_key_source) == ("ok", "hermes_secret")
    assert isinstance(synth, CloudFallbackTTS) and synth._primary._key == HOST_KEY
    assert stt._primary._key == HOST_KEY
    assert set(calls) == {KEY_ENV, RULE_ENV}
    assert not opens.touched(home / OLD_KEY_FILE) and not opens.touched(home / ".env")
    for secret in (HOST_KEY, ENV_KEY, FILE_KEY):
        assert secret not in caplog.text and secret not in repr(result)


def test_standalone_controller_env_is_used_and_no_key_file_is_opened(home, monkeypatch):
    standalone(monkeypatch)
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: ENV_KEY})
        synth = service.build_service_synthesizer(result, object())
    assert (result.speech_key_status, result.speech_key_source) == ("ok", "controller_env")
    assert synth._primary._key == ENV_KEY
    assert not opens.touched(home / OLD_KEY_FILE)


@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_unset_named_key_stays_local_and_never_uses_the_old_key_file(home, monkeypatch, mode):
    calls = fake_hermes(monkeypatch, {}) if mode == "hermes" else standalone(monkeypatch)
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    local = object()
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: ""})
        assert service.build_service_synthesizer(result, local) is local
    assert (result.speech_key_status, result.speech_key_source) == ("local_fallback:key_missing", "")
    assert not opens.touched(home / OLD_KEY_FILE)
    if mode == "hermes":
        assert set(calls) == {KEY_ENV, RULE_ENV}


@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_set_but_invalid_named_key_falls_back_to_local_and_never_to_a_file(home, monkeypatch, caplog, mode):
    bad = "bad key with spaces 'sentinel'"
    if mode == "hermes":
        fake_hermes(monkeypatch, {KEY_ENV: bad})
    else:
        standalone(monkeypatch)
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    local = object()
    with Opens() as opens, caplog.at_level(logging.INFO):
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: bad})
        assert service.build_service_synthesizer(result, local) is local
        assert service.build_service_stt_factory(result, lambda: local)() is local
    assert result.speech_key_status == "local_fallback:key_malformed"
    assert not opens.touched(home / OLD_KEY_FILE)
    assert bad not in caplog.text and "sentinel" not in caplog.text


@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_missing_everywhere_falls_back_to_local(home, monkeypatch, mode):
    fake_hermes(monkeypatch, {}) if mode == "hermes" else standalone(monkeypatch)
    local = object()
    result = plan(home, speech=CLOUD)
    assert result.speech_key_status == "local_fallback:key_missing"
    assert service.build_service_synthesizer(result, local) is local


def test_refused_key_lookup_falls_back_to_local_without_the_file(home, monkeypatch):
    class UnscopedSecretError(RuntimeError):
        pass

    fake_hermes(monkeypatch, error=UnscopedSecretError("no scope"))
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    local = object()
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: ENV_KEY})
        assert service.build_service_synthesizer(result, local) is local
    assert result.speech_key_status == "local_fallback:key_unavailable"
    assert not opens.touched(home / OLD_KEY_FILE)


def test_the_named_key_setting_is_the_only_key_name_and_no_file_constant_remains():
    assert fallback.ELEVENLABS_KEY_ENV == KEY_ENV
    assert not hasattr(fallback, "ELEVENLABS_KEY_REL") and not hasattr(fallback, "read_private_key")


# ── 4. the real staged Hermes helper (when available) ─────────────────────────────────────────────────────────


def _real_secret_scope(monkeypatch):
    source = os.environ.get("MATRIX_CALLER_TEST_HERMES_SRC")
    if not source or not (Path(source) / "agent" / "secret_scope.py").is_file():
        pytest.skip("set MATRIX_CALLER_TEST_HERMES_SRC to a directory holding Hermes's agent/secret_scope.py")
    import importlib.util

    package = types.ModuleType("agent")
    package.__path__ = [str(Path(source) / "agent")]
    monkeypatch.setitem(sys.modules, "agent", package)
    spec = importlib.util.spec_from_file_location("agent.secret_scope", Path(source) / "agent" / "secret_scope.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", module)
    spec.loader.exec_module(module)
    package.secret_scope = module
    return module


def test_real_hermes_get_secret_single_profile_scope_and_multiplex_fail_closed(home, monkeypatch):
    scope = _real_secret_scope(monkeypatch)
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    monkeypatch.setenv(KEY_ENV, ENV_KEY)  # single profile: Hermes reads the controller's own process environment
    monkeypatch.setenv(RULE_ENV, RULE)  # ... for the caller-check rule too (through get_secret, never the mapping)
    result = plan(home, speech=CLOUD)
    assert (result.speech_key_status, result.speech_key_source) == ("ok", "hermes_secret")
    assert service.build_service_synthesizer(result, object())._primary._key == ENV_KEY

    # An installed profile scope (holding that profile's secrets) wins over the process environment.
    token = scope.set_secret_scope({KEY_ENV: HOST_KEY, RULE_ENV: RULE})
    try:
        result = plan(home, speech=CLOUD)
        assert service.build_service_synthesizer(result, object())._primary._key == HOST_KEY
    finally:
        scope.reset_secret_scope(token)

    token = scope.set_multiplex_context(True)  # multiplexed with no scope: Hermes refuses every name
    try:
        with Opens() as opens:
            # The caller-check rule is refused too, so the controller refuses to start (never the environment) ...
            with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is unavailable"):
                plan(home, speech=CLOUD)
            # ... and the ElevenLabs key route on its own still fails closed to local speech.
            with pytest.raises(fallback.SpeechKeyError) as refused:
                service.elevenlabs_key_loader({KEY_ENV: ENV_KEY})()
        assert refused.value.reason == "key_unavailable"
        assert not opens.touched(home / OLD_KEY_FILE)
    finally:
        scope.reset_multiplex_context(token)


# ── 5. clean standalone interpreter: no Hermes, no dotenv, no site-packages ─────────────────────────────────────


STANDALONE = textwrap.dedent("""
    import json, os, sys
    args = json.loads(sys.stdin.read())
    sys.path[:0] = [args["root"]]
    opened, imported = [], []
    def hook(event, hook_args):
        if event == "open" and hook_args and isinstance(hook_args[0], (str, bytes, os.PathLike)):
            opened.append(os.path.abspath(os.fsdecode(hook_args[0])))
        elif event == "import":
            imported.append(hook_args[0])
    sys.addaudithook(hook)
    from matrix_caller import service
    from matrix_caller.config import load_settings
    home = args["home"]
    binding = service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home + "/plugin-data/matrix-caller")
    environ = args["environ"]
    plan = service.plan_service(binding, load_settings(args["raw"]), environ, service.read_text_settings(environ))
    print(json.dumps({"status": plan.speech_key_status, "source": plan.speech_key_source,
                      "opened": opened, "imported": sorted(set(imported)),
                      "modules": sorted(m for m in sys.modules if m.split(".")[0] in
                                        ("agent", "hermes_cli", "hermes_constants", "gateway", "plugins", "dotenv"))}))
""")


@pytest.mark.parametrize("speech", ["cloud", "local"])
def test_clean_standalone_interpreter_needs_no_hermes_and_reads_no_secret_files(home, speech):
    write_private(home / OLD_KEY_FILE, FILE_KEY + "\n")
    args = {"root": str(ROOT), "home": str(home), "raw": raw_settings(CLOUD if speech == "cloud" else None),
            "environ": {**TEXT_SETTINGS, RULE_ENV: RULE, KEY_ENV: ENV_KEY, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN}}
    # -I: ignore PYTHONPATH and user site; -S: no site-packages (no Hermes, no dotenv, no lab deps); -B: no bytecode.
    done = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", STANDALONE], input=json.dumps(args), capture_output=True,
                          text=True, timeout=60, env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    expected = ("ok", "controller_env") if speech == "cloud" else ("", "")
    assert (report["status"], report["source"]) == expected
    assert report["modules"] == []
    attempted = [name for name in report["imported"]
                 if name.split(".")[0] in ("agent", "hermes_cli", "hermes_constants", "gateway", "plugins", "dotenv")]
    # The controller probes only for Hermes's public get_secret (for the caller-check rule, and the key with cloud
    # speech); finding it genuinely absent, it reads just those names from its explicit environment.
    assert set(attempted) <= {"agent", "agent.secret_scope"}, attempted
    for path in (home / ".env", home / OLD_KEY_FILE):
        assert str(path) not in report["opened"]
    for secret in (ENV_KEY, TEXT_TOKEN, FILE_KEY, RTC_TOKEN):
        assert secret not in done.stdout and secret not in done.stderr
