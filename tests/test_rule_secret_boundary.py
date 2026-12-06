"""Catalog review, final secret boundary: the private caller-check rule named by ``auth.rule_env``.

* Hermes present: the rule is resolved only through Hermes's public ``agent.secret_scope.get_secret`` (the same
  fail-closed probe as the ElevenLabs key); the controller environment is never read for it, even when it holds a
  different value. A scoped miss, an empty value, a refusal or a broken helper refuses to start.
* Hermes genuinely absent (a strictly standalone controller): only that one name is read from the controller's
  explicitly supplied environment.
* Demo mode never asks for any secret. No error, log line or output ever contains rule material.
* The pure verifier package takes an injected lookup and needs neither Hermes nor speech/network modules.

Offline only: synthetic rules in a temporary profile home; nothing contacts a network or reads a real secret."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import types

import pytest

from matrix_caller import service
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.speech import fallback
from matrix_caller.verifier import load_verifier
from matrix_caller_verifier.config import load_auth_engine, parse_auth_settings

from test_controller_secret_boundary import (  # shared offline fixtures for the same temporary profile layout
    ROOT,
    RULE_ENV,
    TEXT_SETTINGS,
    Opens,
    Recording,
    _real_secret_scope,
    binding_for,
    home,  # noqa: F401  (pytest fixture)
    no_ambient_key,  # noqa: F401  (autouse fixture)
    raw_settings,
    standalone,
)

#: Two different synthetic rules; their answers for one input tell which source won without echoing either.
HOST_RULE = "(a * 7 + 3) % 10000"
ENV_RULE = "(a * 9 + 1) % 10000"
PROBE = {"a": 1234}
HOST_ANSWER, ENV_ANSWER = (1234 * 7 + 3) % 10000, (1234 * 9 + 1) % 10000
#: Distinctive fragments of the rules: must never appear in any error, log line, stdout or stderr.
RULE_MARKERS = ("a * 7", "a * 9", "% 10000", HOST_RULE, ENV_RULE)


def hermes_with(monkeypatch, values=None, *, error=None):
    """A stand-in for Hermes's public ``agent.secret_scope`` (``get_secret(name, default=None)``) recording names."""
    calls = []

    def get_secret(name, default=None):
        calls.append(name)
        if error is not None:
            raise error
        return (values or {}).get(name, default)

    package = types.ModuleType("agent")
    package.__path__ = []
    module = types.ModuleType("agent.secret_scope")
    module.get_secret = get_secret
    package.secret_scope = module
    monkeypatch.setitem(sys.modules, "agent", package)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", module)
    return calls


def plan(home, environ, **kwargs):
    return service.plan_service(binding_for(home), load_settings(raw_settings()), environ, dict(TEXT_SETTINGS),
                                **kwargs)


def answer(result) -> int:
    return result.verifier._engine.rule.evaluate(PROBE)


def assert_no_rule(*texts: str) -> None:
    for text in texts:
        for marker in RULE_MARKERS:
            assert marker not in text, "rule material leaked"


class UnscopedSecretError(RuntimeError):
    """Shape of Hermes's refusal when multiplexing with no profile scope bound."""


# ── 1. Hermes present: get_secret is the only route and wins over a differing controller environment ─────────


def test_present_helper_wins_over_a_differing_controller_environment(home, monkeypatch, caplog):
    calls = hermes_with(monkeypatch, {RULE_ENV: HOST_RULE})
    monkeypatch.setenv(RULE_ENV, ENV_RULE)  # a process-global value too: never consulted in place of get_secret
    environ = Recording({RULE_ENV: ENV_RULE})
    with Opens() as opens, caplog.at_level(logging.DEBUG):
        result = plan(home, environ)
    assert answer(result) == HOST_ANSWER != ENV_ANSWER
    assert calls == [RULE_ENV], "exactly the one configured name is asked for"
    assert RULE_ENV not in environ.looked_up, "with Hermes present the controller environment is never read"
    assert not opens.touched(home / ".env")
    assert_no_rule(caplog.text, repr(result), repr(result.verifier))


@pytest.mark.parametrize("value", [None, "", "   ", "\n"], ids=["scoped-miss", "empty", "blank", "newline"])
def test_present_helper_scoped_miss_or_empty_refuses_and_never_falls_back_to_the_environment(home, monkeypatch,
                                                                                               value):
    calls = hermes_with(monkeypatch, {} if value is None else {RULE_ENV: value})
    monkeypatch.setenv(RULE_ENV, ENV_RULE)
    environ = Recording({RULE_ENV: ENV_RULE})
    with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is not set") as refused:
        plan(home, environ)
    assert calls == [RULE_ENV]
    assert RULE_ENV not in environ.looked_up
    assert_no_rule(str(refused.value))


@pytest.mark.parametrize("error", [UnscopedSecretError(f"get_secret({RULE_ENV!r}) no scope; value {ENV_RULE}"),
                                   ModuleNotFoundError("dep", name="hermes_constants"), KeyError(HOST_RULE)],
                         ids=["unscoped-refusal", "internal-dependency", "key-error-with-rule-text"])
def test_present_helper_refusal_refuses_without_disclosure_or_environment_fallback(home, monkeypatch, error):
    calls = hermes_with(monkeypatch, error=error)
    monkeypatch.setenv(RULE_ENV, ENV_RULE)
    environ = Recording({RULE_ENV: ENV_RULE})
    with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is unavailable") as refused:
        plan(home, environ)
    assert calls == [RULE_ENV]
    assert RULE_ENV not in environ.looked_up
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
    assert_no_rule(str(refused.value))


@pytest.mark.parametrize("shape", ["package-without-helper", "helper-without-get_secret", "get_secret-not-callable"])
def test_present_but_broken_helper_refuses_and_never_reads_the_environment(home, monkeypatch, shape):
    package = types.ModuleType("agent")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "agent", package)
    if shape == "package-without-helper":
        monkeypatch.setitem(sys.modules, "agent.secret_scope", None)
        del sys.modules["agent.secret_scope"]
    else:
        module = types.ModuleType("agent.secret_scope")
        if shape == "get_secret-not-callable":
            module.get_secret = "not callable"
        monkeypatch.setitem(sys.modules, "agent.secret_scope", module)
    monkeypatch.setenv(RULE_ENV, ENV_RULE)
    environ = Recording({RULE_ENV: ENV_RULE})
    with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is unavailable") as refused:
        plan(home, environ)
    assert RULE_ENV not in environ.looked_up
    assert_no_rule(str(refused.value))


def test_injected_present_getter_is_used_and_the_environment_is_never_read(home):
    asked = []

    def getter(name):
        asked.append(name)
        return HOST_RULE

    environ = Recording({RULE_ENV: ENV_RULE})
    assert answer(plan(home, environ, secret_getter=getter)) == HOST_ANSWER
    assert asked == [RULE_ENV] and RULE_ENV not in environ.looked_up


def test_injected_broken_helper_getter_refuses(home):
    with pytest.raises(ConfigError, match="is unavailable"):
        plan(home, Recording({RULE_ENV: ENV_RULE}), secret_getter=fallback._helper_unavailable)


# ── 2. Hermes genuinely absent: only the one named value from the explicit controller environment ───────────


def test_genuinely_absent_helper_reads_only_the_named_rule_from_the_explicit_environment(home, monkeypatch):
    standalone(monkeypatch)
    monkeypatch.setenv(RULE_ENV, HOST_RULE)  # os.environ is never read: the explicit mapping is the only source
    environ = Recording({RULE_ENV: ENV_RULE, "OTHER_SECRET": "x"})
    result = plan(home, environ)
    assert answer(result) == ENV_ANSWER
    assert environ.looked_up.count(RULE_ENV) == 1 and "OTHER_SECRET" not in environ.looked_up


@pytest.mark.parametrize("environ", [{}, {RULE_ENV: ""}, {RULE_ENV: "  "}], ids=["unset", "empty", "blank"])
def test_genuinely_absent_helper_with_no_rule_refuses(home, monkeypatch, environ):
    standalone(monkeypatch)
    with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is not set"):
        plan(home, environ)


def test_explicit_standalone_injection_uses_the_environment(home, monkeypatch):
    hermes_with(monkeypatch, {RULE_ENV: HOST_RULE})  # installed, but the caller explicitly declares standalone
    assert answer(plan(home, {RULE_ENV: ENV_RULE}, secret_getter=None)) == ENV_ANSWER


# ── 3. demo and "none" never ask for a secret ─────────────────────────────────────────────────────────────────


def _demo_settings():
    return load_settings({"recipients": {"primary": {"matrix_user_id": "@qa:example.invalid"}},
                          "default_recipient": "primary", "transport": "loopback",
                          "auth": {"verifier": "mental_math", "mode": "demo", "inputs": {"a": 4}}})


def test_demo_mode_never_invokes_the_getter_nor_probes_hermes(monkeypatch):
    calls = hermes_with(monkeypatch, {RULE_ENV: HOST_RULE})
    probes = []
    monkeypatch.setattr(service, "hermes_secret_getter", lambda: probes.append(1) or None)
    environ = Recording({RULE_ENV: ENV_RULE})
    verifier = load_verifier(_demo_settings(), service.auth_rule_lookup(environ))
    assert verifier.demo is True
    assert calls == [] and probes == [] and environ.looked_up == []


def test_demo_mode_never_invokes_an_injected_getter():
    def refuse(name):
        raise AssertionError("demo mode must never ask for a secret")

    assert load_verifier(_demo_settings(), refuse).demo is True
    assert load_verifier(_demo_settings(), service.auth_rule_lookup({}, secret_getter=refuse)).demo is True
    engine = load_auth_engine(parse_auth_settings({"mode": "demo"}, transport="loopback"), refuse)
    assert engine.demo is True


def test_verifier_none_never_probes_hermes(monkeypatch):
    calls = hermes_with(monkeypatch, {RULE_ENV: HOST_RULE})
    raw = raw_settings()
    raw["auth"] = {"verifier": "none"}
    load_verifier(load_settings(raw), service.auth_rule_lookup(Recording({})))
    assert calls == []


# ── 4. the pure verifier seam: an injected lookup, never a controller environment mapping ────────────────────


def test_pure_verifier_takes_an_injected_lookup_for_exactly_the_configured_name():
    asked = []
    settings = parse_auth_settings({"rule_env": "CUSTOM_RULE_NAME"}, transport="loopback")
    engine = load_auth_engine(settings, lambda name: asked.append(name) or HOST_RULE)
    assert asked == ["CUSTOM_RULE_NAME"] and engine.rule.evaluate(PROBE) == HOST_ANSWER


@pytest.mark.parametrize("bad", [{RULE_ENV: HOST_RULE}, os.environ, None, HOST_RULE],
                         ids=["dict", "os.environ", "none", "string"])
def test_pure_verifier_refuses_a_mapping_or_non_callable_in_place_of_a_lookup(bad):
    settings = parse_auth_settings({}, transport="loopback")
    with pytest.raises(TypeError) as refused:
        load_auth_engine(settings, bad)
    assert_no_rule(str(refused.value))


@pytest.mark.parametrize("value", [123, b"(a * 7 + 3) % 10000", ["x"]], ids=["int", "bytes", "list"])
def test_pure_verifier_refuses_a_non_text_secret_without_echoing_it(value):
    settings = parse_auth_settings({"rule_env": RULE_ENV}, transport="loopback")
    with pytest.raises(ConfigError, match=f"auth rule secret {RULE_ENV} is not text") as refused:
        load_auth_engine(settings, lambda name: value)
    assert_no_rule(str(refused.value))


def test_verifier_package_source_reads_no_environment_and_imports_no_hermes_or_speech():
    for path in (ROOT / "matrix_caller_verifier").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        for needle in ("os.environ", "getenv", "environ.get", "environ[", "import os", "agent.secret_scope",
                       "speech.fallback", "dotenv", "websockets", "open("):
            assert needle not in source, f"{path.name}: {needle}"


# ── 5. main refuses to start without printing rule material ───────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["refusal", "scoped-miss"])
def test_main_refuses_to_start_without_disclosing_the_rule(home, monkeypatch, capsys, caplog, kind):
    binding = binding_for(home)
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings()))
    if kind == "refusal":
        hermes_with(monkeypatch, error=UnscopedSecretError(f"refused {ENV_RULE}"))
    else:
        hermes_with(monkeypatch, {})
    for key, value in {**TEXT_SETTINGS, RULE_ENV: ENV_RULE}.items():
        monkeypatch.setenv(key, value)
    with caplog.at_level(logging.DEBUG):
        assert service.main(["check"]) == 1
    out = capsys.readouterr()
    assert "CONTROLLER_CHECK_OK" not in out.out
    assert f"auth rule secret {RULE_ENV}" in caplog.text
    assert_no_rule(out.out, out.err, caplog.text)


def test_main_check_with_hermes_present_resolves_the_rule_through_get_secret(home, monkeypatch, capsys):
    binding = binding_for(home)
    monkeypatch.setattr(service, "bind_profile", lambda environ: binding)
    monkeypatch.setattr(service, "load_profile_settings", lambda: load_settings(raw_settings()))
    calls = hermes_with(monkeypatch, {RULE_ENV: HOST_RULE})
    for key, value in TEXT_SETTINGS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv(RULE_ENV, raising=False)  # nothing in the controller environment: get_secret alone suffices
    assert service.main(["check"]) == 0
    out = capsys.readouterr()
    assert "CONTROLLER_CHECK_OK" in out.out and calls == [RULE_ENV]
    assert_no_rule(out.out, out.err)


# ── 6. the real pinned Hermes helper (when staged) ────────────────────────────────────────────────────────────


def test_real_helper_scope_wins_and_multiplex_without_scope_refuses(home, monkeypatch):
    scope = _real_secret_scope(monkeypatch)
    monkeypatch.setenv(RULE_ENV, ENV_RULE)  # single profile: Hermes itself reads the process environment
    environ = Recording({RULE_ENV: ENV_RULE})
    assert answer(plan(home, environ)) == ENV_ANSWER  # via get_secret, not via the explicit mapping
    assert RULE_ENV not in environ.looked_up

    token = scope.set_secret_scope({RULE_ENV: HOST_RULE})  # an installed scope wins over the process environment
    try:
        assert answer(plan(home, environ)) == HOST_ANSWER
    finally:
        scope.reset_secret_scope(token)

    token = scope.set_multiplex_context(True)  # multiplexed with no scope bound: Hermes raises; the controller refuses
    try:
        with pytest.raises(ConfigError, match="is unavailable") as refused:
            plan(home, environ)
        assert_no_rule(str(refused.value))
    finally:
        scope.reset_multiplex_context(token)
    assert RULE_ENV not in environ.looked_up


# ── 7. clean standalone interpreter: verifier needs no Hermes and no speech/network modules ──────────────────


PURE = textwrap.dedent("""
    import json, sys
    sys.path[:0] = [sys.argv[1]]
    import matrix_caller_verifier
    from matrix_caller_verifier.config import parse_auth_settings, load_auth_engine
    engine = load_auth_engine(parse_auth_settings({}, transport="loopback"), {"MATRIX_CALLER_AUTH_RULE": sys.argv[2]}.get)
    print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] in ("agent", "hermes_cli", "hermes_constants",
                                                                         "websockets", "dotenv", "numpy", "vosk")
                            or m.startswith("matrix_caller.speech.fallback")
                            or m.startswith("matrix_caller.speech.elevenlabs"))))
""")


def test_pure_verifier_imports_neither_hermes_nor_speech_or_network_modules():
    done = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", PURE, str(ROOT), HOST_RULE], capture_output=True,
                          text=True, timeout=60, env={"PATH": os.environ.get("PATH", "")})
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


# ── 8. README, PACKAGING and the example describe the same rule route ─────────────────────────────────────────


def test_docs_describe_the_rule_route_consistently():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    packaging = (ROOT / "docs" / "PACKAGING.md").read_text(encoding="utf-8")
    example = (ROOT / "examples" / "config.example.yaml").read_text(encoding="utf-8")
    for doc in (readme, packaging):
        # One route for the rule: get_secret when Hermes is present (refusing to start on any failure), the
        # controller's explicitly supplied environment only with no Hermes at all, and never in demo mode.
        assert "**Caller-check rule" in doc, "no caller-check rule route section"
        start = doc.index("**Caller-check rule")
        end = re.compile(r"\n(\*\*ElevenLabs key|- The ElevenLabs key)").search(doc, start)
        paragraph = doc[start:end.start()]  # the rule section, up to the ElevenLabs key's section
        for needle in ("auth.rule_env", "get_secret", "refuses to start", "standalone", "explicitly supplied environment",
                       "never falls back", "demo", "MATRIX_CALLER_AUTH_RULE"):
            assert needle in paragraph, needle
    for doc in (readme, packaging, example):
        for stale in ("rule loaded from an environment variable", "rule is read from the environment variable",
                      "only when cloud speech is configured, the public `agent.secret_scope.get_secret`",
                      "imported only when cloud speech is configured"):
            assert stale not in doc, stale
    assert "get_secret" in example and "auth.rule_env" in example
