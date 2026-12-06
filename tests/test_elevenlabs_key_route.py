"""Catalog rule 11 follow-up: the ElevenLabs key comes only through Hermes's secret route, never from a file.

* With Hermes's ``agent`` package importable, the key is read only through the public
  ``agent.secret_scope.get_secret``; the controller environment is never consulted.
* Only when the ``agent`` package is genuinely absent (a strictly standalone controller, as in the pinned
  compatibility contract) is the controller's own explicitly supplied environment used.
* A present helper whose import fails (its own missing dependency, a broken module, no ``get_secret``) or whose
  lookup refuses or misses fails closed to the existing local speech, never to the environment or a file.
* No legacy key file spelling is ever opened, and the builders take only an injected in-memory key loader.

Offline only: synthetic keys in a temporary profile home; nothing contacts a network or reads a live file."""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from matrix_caller import service
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.speech import fallback
from matrix_caller.speech.fallback import CloudFallbackSTT, CloudFallbackTTS

from test_controller_secret_boundary import (  # shared offline fixtures for the same temporary profile layout
    CLOUD,
    ENV_KEY,
    HOST_KEY,
    KEY_ENV,
    ROOT,
    RTC_TOKEN,
    RULE,
    RULE_ENV,
    TEXT_SETTINGS,
    TEXT_TOKEN,
    Opens,
    Recording,
    _real_secret_scope,
    fake_hermes,
    home,  # noqa: F401  (pytest fixture)
    no_ambient_key,  # noqa: F401  (autouse fixture)
    plan,
    raw_settings,
    standalone,
    write_private,
)

#: Every spelling a released version or its docs ever used for the plugin-owned key file.
OLD_SPELLINGS = (Path("speech") / "elevenlabs-key", Path("speech") / "elevenlabs.key")
#: A valid synthetic key placed in each old file: if it is ever used, a test sees it.
FILE_KEY = "sk_synthetic_old_key_file_value_0123"
MISSING_DEP = "matrix_caller_test_helper_missing_dependency"


def plant_old_key_files(home: Path) -> list[Path]:
    return [write_private(home / rel, FILE_KEY + "\n") for rel in OLD_SPELLINGS]


def assert_local(result, *, reason: str, opens: Opens, home: Path) -> None:
    local = object()
    assert result.speech_key_status == f"local_fallback:{reason}"
    assert result.speech_key_source == ""
    assert service.build_service_synthesizer(result, local) is local
    assert service.build_service_stt_factory(result, lambda: local)() is local
    for rel in OLD_SPELLINGS:
        assert not opens.touched(home / rel), rel
    assert not opens.touched(home / ".env")


def present_helper(monkeypatch, tmp_path: Path, kind: str) -> Path:
    """A real on-disk Hermes-like ``agent`` package that is PRESENT but whose helper is broken in one way."""
    root = tmp_path / f"hermes-{kind}"
    pkg = root / "agent"
    pkg.mkdir(parents=True)
    init = ""
    scope = "def get_secret(name, default=None):\n    raise AssertionError('a broken helper is never asked')\n"
    if kind == "scope_missing_dependency":
        scope = f"import {MISSING_DEP}\n" + scope
    elif kind == "package_missing_dependency":
        init = f"import {MISSING_DEP}\n"
    elif kind == "scope_import_error":
        scope = "from os import matrix_caller_test_missing_name\n" + scope
    elif kind == "scope_raises":
        scope = "raise RuntimeError('helper failed to initialise')\n"
    elif kind == "no_get_secret":
        scope = "OTHER = 1\n"
    elif kind == "get_secret_not_callable":
        scope = "get_secret = 'not callable'\n"
    elif kind == "no_secret_scope_module":
        scope = None
    else:
        raise AssertionError(kind)
    (pkg / "__init__.py").write_text(init)
    if scope is not None:
        (pkg / "secret_scope.py").write_text(scope)
    for name in ("agent", "agent.secret_scope", "agent.redact", MISSING_DEP):
        monkeypatch.setitem(sys.modules, name, None)  # restored (removed) after the test
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()
    return root


BROKEN = ["scope_missing_dependency", "package_missing_dependency", "scope_import_error", "scope_raises",
          "no_get_secret", "get_secret_not_callable", "no_secret_scope_module"]


# ── 1. no legacy key file is read, at any old spelling, while the named key is unset ──────────────────────────


@pytest.mark.parametrize("rel", OLD_SPELLINGS, ids=["dash", "dot"])
@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_valid_old_key_file_is_never_opened_and_speech_stays_local(home, monkeypatch, caplog, rel, mode):
    calls = fake_hermes(monkeypatch, {}) if mode == "hermes" else standalone(monkeypatch)
    write_private(home / rel, FILE_KEY + "\n")
    assert not os.environ.get(KEY_ENV)
    with Opens() as opens, caplog.at_level(logging.DEBUG):
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE})
        assert_local(result, reason="key_missing", opens=opens, home=home)
    assert FILE_KEY not in caplog.text and FILE_KEY not in repr(result)
    if mode == "hermes":
        assert set(calls) == {KEY_ENV, RULE_ENV}


@pytest.mark.parametrize("mode", ["hermes", "standalone"])
def test_empty_named_key_never_reaches_an_old_key_file(home, monkeypatch, mode):
    fake_hermes(monkeypatch, {KEY_ENV: ""}) if mode == "hermes" else standalone(monkeypatch)
    plant_old_key_files(home)
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ={RULE_ENV: RULE, KEY_ENV: ""})
        assert_local(result, reason="key_missing", opens=opens, home=home)


def test_main_check_with_old_key_files_only_reports_local_and_opens_neither(home, monkeypatch, capsys, caplog):
    standalone(monkeypatch)
    plant_old_key_files(home)
    binding = service.bind_profile({}, hermes_home=lambda: home,
                                   data_dir=lambda: home / "plugin-data" / "matrix-caller")
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings(CLOUD)))
    for key, value in {**TEXT_SETTINGS, RULE_ENV: RULE}.items():
        monkeypatch.setenv(key, value)
    with Opens() as opens, caplog.at_level(logging.INFO, logger="matrix_caller.service"):
        assert service.main(["check"]) == 0
    assert "CONTROLLER_CHECK_OK" in capsys.readouterr().out
    assert "key_status=local_fallback:key_missing key_source=-" in caplog.text
    assert FILE_KEY not in caplog.text
    for rel in OLD_SPELLINGS:
        assert not opens.touched(home / rel)


def test_no_shipped_module_names_or_reads_a_key_file():
    for path in (ROOT / "matrix_caller").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for needle in ("elevenlabs-key", "elevenlabs.key", "elevenlabs_key_file", "read_private_key",
                       "legacy_key_path", "legacy_file", "KEY_REL"):
            assert needle not in source, (path.name, needle)
    source = (ROOT / "matrix_caller" / "speech" / "fallback.py").read_text(encoding="utf-8")
    for needle in ("os.open", "open(", "fdopen", "Path(", "import stat"):
        assert needle not in source, needle
    for name in ("ELEVENLABS_KEY_REL", "MAX_KEY_BYTES", "read_private_key", "check_elevenlabs_key_file"):
        assert not hasattr(fallback, name), name


# ── 2. builders: injected in-memory key loader only, no path form ───────────────────────────────────────────


def test_builders_take_an_injected_key_loader_and_no_key_path():
    local = object()
    synth = fallback.build_synthesizer(local, provider="elevenlabs", voice_id="VoiceId_Example123",
                                       key_loader=lambda: HOST_KEY)
    assert isinstance(synth, CloudFallbackTTS) and synth._primary._key == HOST_KEY
    stt = fallback.build_stt_factory(lambda: local, stt_provider="elevenlabs", key_loader=lambda: HOST_KEY)()
    assert isinstance(stt, CloudFallbackSTT) and stt._primary._key == HOST_KEY
    for rel in OLD_SPELLINGS:
        with pytest.raises(TypeError):
            fallback.build_synthesizer(local, provider="elevenlabs", voice_id="VoiceId_Example123", key_path=rel)
        with pytest.raises(TypeError):
            fallback.build_stt_factory(lambda: local, stt_provider="elevenlabs", key_path=rel)


def test_builders_without_a_loader_stay_local(caplog):
    local = object()
    with caplog.at_level(logging.INFO, logger="matrix_caller.speech.fallback"):
        assert fallback.build_synthesizer(local, provider="elevenlabs", voice_id="VoiceId_Example123") is local
        assert fallback.build_stt_factory(lambda: local, stt_provider="elevenlabs")() is local
    assert "stage=configure outcome=local_fallback reason=key_missing" in caplog.text
    assert "stage=stt_configure outcome=local_fallback reason=key_missing" in caplog.text


@pytest.mark.parametrize("error", [OSError("synthetic-os-detail"), RuntimeError("synthetic-runtime-detail")])
def test_a_failing_injected_loader_stays_local_with_a_fixed_reason(caplog, error):
    def loader():
        raise error

    local = object()
    with caplog.at_level(logging.INFO, logger="matrix_caller.speech.fallback"):
        assert fallback.build_synthesizer(local, provider="elevenlabs", voice_id="VoiceId_Example123",
                                          key_loader=loader) is local
        assert fallback.build_stt_factory(lambda: local, stt_provider="elevenlabs", key_loader=loader)() is local
    assert "reason=key_unavailable" in caplog.text and str(error) not in caplog.text


# ── 3. helper genuinely absent vs present-but-broken ─────────────────────────────────────────────────────────


def test_genuinely_absent_helper_uses_only_the_explicit_controller_environment(home, monkeypatch):
    standalone(monkeypatch)
    monkeypatch.setenv(KEY_ENV, HOST_KEY)  # process-global value: the explicit environ mapping wins, never os.environ
    plant_old_key_files(home)
    environ = Recording({RULE_ENV: RULE, KEY_ENV: ENV_KEY})
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ=environ)
        synth = service.build_service_synthesizer(result, object())
    assert (result.speech_key_status, result.speech_key_source) == ("ok", "controller_env")
    assert synth._primary._key == ENV_KEY
    for rel in OLD_SPELLINGS:
        assert not opens.touched(home / rel)


@pytest.mark.parametrize("kind", BROKEN)
def test_present_but_broken_helper_fails_closed_and_never_reads_the_environment(home, monkeypatch, tmp_path, caplog,
                                                                                kind):
    present_helper(monkeypatch, tmp_path, kind)
    monkeypatch.setenv(KEY_ENV, ENV_KEY)
    monkeypatch.setenv(RULE_ENV, RULE)
    plant_old_key_files(home)
    environ = Recording({RULE_ENV: RULE, KEY_ENV: ENV_KEY})
    with Opens() as opens, caplog.at_level(logging.DEBUG):
        # The broken helper cannot supply the caller-check rule either: the controller refuses to start ...
        with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is unavailable") as refused:
            plan(home, speech=CLOUD, environ=environ)
        # ... and the ElevenLabs key route on its own still fails closed to local speech.
        with pytest.raises(fallback.SpeechKeyError) as key_refused:
            service.elevenlabs_key_loader(environ)()
    assert key_refused.value.reason == "key_unavailable"
    assert environ.looked_up == [], "a present helper is the only route; the environment is never read"
    for rel in (*OLD_SPELLINGS, Path(".env")):
        assert not opens.touched(home / rel), rel
    for text in (caplog.text, str(refused.value)):
        assert ENV_KEY not in text and FILE_KEY not in text and MISSING_DEP not in text and RULE not in text


@pytest.mark.parametrize("shape", ["both-blocked", "package-blocked", "nothing-on-path"])
def test_helper_probe_reports_genuine_absence_as_none(monkeypatch, tmp_path, shape):
    for name in ("agent", "agent.secret_scope"):
        monkeypatch.setitem(sys.modules, name, None)
    if shape == "package-blocked":
        del sys.modules["agent.secret_scope"]
    elif shape == "nothing-on-path":
        del sys.modules["agent"], sys.modules["agent.secret_scope"]
        monkeypatch.setattr(sys, "path", [p for p in sys.path if not (Path(p or ".") / "agent").exists()])
        importlib.invalidate_caches()
    assert fallback.hermes_secret_getter() is None


@pytest.mark.parametrize("kind", [*BROKEN, "in-memory-package-without-helper"])
def test_helper_probe_reports_a_present_broken_helper_as_a_refusing_getter(monkeypatch, tmp_path, kind):
    if kind == "in-memory-package-without-helper":
        package = types.ModuleType("agent")
        package.__path__ = []
        monkeypatch.setitem(sys.modules, "agent", package)
        monkeypatch.setitem(sys.modules, "agent.secret_scope", None)
        del sys.modules["agent.secret_scope"]
    else:
        present_helper(monkeypatch, tmp_path, kind)
    getter = fallback.hermes_secret_getter()
    assert getter is not None
    with pytest.raises(fallback.SpeechKeyError) as refused:
        getter(KEY_ENV)
    assert refused.value.reason == "key_unavailable"


# ── 4. refusals and scope misses never fall back to an old file or a global value ────────────────────────────


@pytest.mark.parametrize("error", [RuntimeError("no scope"), ModuleNotFoundError("dep", name="hermes_constants")])
def test_refused_lookup_stays_local_without_env_or_old_files(home, monkeypatch, error):
    fake_hermes(monkeypatch, error=error)
    monkeypatch.setenv(KEY_ENV, ENV_KEY)
    plant_old_key_files(home)
    environ = Recording({RULE_ENV: RULE, KEY_ENV: ENV_KEY})
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ=environ)
        assert_local(result, reason="key_unavailable", opens=opens, home=home)
    assert KEY_ENV not in environ.looked_up


def test_hermes_scope_miss_stays_local_without_env_or_old_files(home, monkeypatch):
    calls = fake_hermes(monkeypatch, {})  # a scoped miss: get_secret answers None
    monkeypatch.setenv(KEY_ENV, ENV_KEY)
    plant_old_key_files(home)
    environ = Recording({RULE_ENV: RULE, KEY_ENV: ENV_KEY})
    with Opens() as opens:
        result = plan(home, speech=CLOUD, environ=environ)
        assert_local(result, reason="key_missing", opens=opens, home=home)
    assert environ.looked_up == [] and set(calls) == {KEY_ENV, RULE_ENV}


def test_real_helper_scope_miss_refusal_and_internal_dependency_failure(home, monkeypatch):
    scope = _real_secret_scope(monkeypatch)
    monkeypatch.setenv(KEY_ENV, ENV_KEY)  # a global value another profile could own
    plant_old_key_files(home)

    # Multiplexed, scope installed without the key: Hermes answers a miss (never os.environ) -> local.
    mux = scope.set_multiplex_context(True)
    bound = scope.set_secret_scope({"OTHER_SECRET": "x", RULE_ENV: RULE})
    try:
        with Opens() as opens:
            assert_local(plan(home, speech=CLOUD), reason="key_missing", opens=opens, home=home)
    finally:
        scope.reset_secret_scope(bound)
        scope.reset_multiplex_context(mux)

    # Multiplexed with no scope: Hermes refuses every name -> the controller refuses to start (rule unavailable),
    # and the key route on its own stays local; neither reads the environment or an old file.
    mux = scope.set_multiplex_context(True)
    try:
        with Opens() as opens:
            with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is unavailable"):
                plan(home, speech=CLOUD)
            with pytest.raises(fallback.SpeechKeyError) as refused:
                service.elevenlabs_key_loader({KEY_ENV: ENV_KEY})()
        assert refused.value.reason == "key_unavailable"
        for rel in OLD_SPELLINGS:
            assert not opens.touched(home / rel)
    finally:
        scope.reset_multiplex_context(mux)

    # The helper is present but its own lazy dependency is missing at lookup time -> local, not the environment.
    monkeypatch.setitem(sys.modules, "hermes_constants", None)
    bound = scope.set_secret_scope({"OTHER_SECRET": "x", RULE_ENV: RULE})
    try:
        with Opens() as opens:
            assert_local(plan(home, speech=CLOUD), reason="key_unavailable", opens=opens, home=home)
    finally:
        scope.reset_secret_scope(bound)


# ── 5. clean interpreters: genuine absence vs a present helper with a missing dependency ─────────────────────


PROBE = textwrap.dedent("""
    import json, os, sys
    args = json.loads(sys.stdin.read())
    sys.path[:0] = args["path"]
    opened = []
    def hook(event, hook_args):
        if event == "open" and hook_args and isinstance(hook_args[0], (str, bytes, os.PathLike)):
            opened.append(os.path.abspath(os.fsdecode(hook_args[0])))
    sys.addaudithook(hook)
    from matrix_caller import service
    from matrix_caller.config import load_settings
    home = args["home"]
    binding = service.bind_profile({}, hermes_home=lambda: home, data_dir=lambda: home + "/plugin-data/matrix-caller")
    environ = args["environ"]
    try:
        plan = service.plan_service(binding, load_settings(args["raw"]), environ, service.read_text_settings(environ))
    except service.ConfigError as exc:  # e.g. the caller-check rule is unavailable from a present, broken helper
        try:
            service.elevenlabs_key_loader(environ)()
            key = "ok"
        except service.SpeechKeyError as key_exc:
            key = f"local_fallback:{key_exc.reason}"
        print(json.dumps({"refused": str(exc), "status": key, "source": "", "opened": opened, "cloud": False}))
    else:
        local = object()
        print(json.dumps({"refused": "", "status": plan.speech_key_status, "source": plan.speech_key_source,
                          "opened": opened, "cloud": service.build_service_synthesizer(plan, local) is not local}))
""")


@pytest.mark.parametrize("case", ["absent-with-key", "absent-without-key", "present-missing-dependency"])
def test_clean_interpreter_absent_vs_present_broken_helper(home, tmp_path, case):
    files = plant_old_key_files(home)
    path = [str(ROOT)]
    if case == "present-missing-dependency":
        helper = tmp_path / "hermes"
        (helper / "agent").mkdir(parents=True)
        (helper / "agent" / "__init__.py").write_text("")
        (helper / "agent" / "secret_scope.py").write_text(
            f"import {MISSING_DEP}\ndef get_secret(name, default=None):\n    return 'sk_never_returned_0123456789'\n")
        path.append(str(helper))
    environ = {**TEXT_SETTINGS, RULE_ENV: RULE, "MATRIX_ACCESS_TOKEN": TEXT_TOKEN}
    if case != "absent-without-key":
        environ[KEY_ENV] = ENV_KEY
    args = {"path": path, "home": str(home), "raw": raw_settings(CLOUD), "environ": environ}
    done = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", PROBE], input=json.dumps(args), capture_output=True,
                          text=True, timeout=60, env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    expected = {"absent-with-key": ("ok", "controller_env", True),
                "absent-without-key": ("local_fallback:key_missing", "", False),
                "present-missing-dependency": ("local_fallback:key_unavailable", "", False)}[case]
    assert (report["status"], report["source"], report["cloud"]) == expected
    # A present helper that cannot be used also cannot supply the caller-check rule: refuse, never the environment.
    refused = f"auth rule secret {RULE_ENV} is unavailable (lookup refused); refusing to start"
    assert report["refused"] == (refused if case == "present-missing-dependency" else "")
    assert RULE not in done.stdout and RULE not in done.stderr
    for path_ in (*files, home / ".env"):
        assert str(path_) not in report["opened"]
    for secret in (ENV_KEY, TEXT_TOKEN, FILE_KEY, RTC_TOKEN):
        assert secret not in done.stdout and secret not in done.stderr
