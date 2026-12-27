"""Strict validation of the ``auth`` settings section for the mental-math verifier.

Moved from core ``matrix_caller.config`` with identical validation and error messages. The real challenge
rule is the private secret named by ``auth.rule_env``; ``auth.rule`` is rejected outright so a rule cannot be pasted
into config.yaml by mistake. This package never reads an environment, a ``.env`` or any file for it: the caller
injects a ``RuleLookup`` (the controller passes Hermes's public ``get_secret`` when Hermes is present, and a
lookup over its explicitly supplied environment only when Hermes is genuinely absent), so this module needs neither
Hermes nor any speech or network library. The lookup is asked exactly once, for ``auth.rule_env``, and never in
demo mode. Errors are ``ConfigError`` (core's class, re-exported by ``matrix_caller.verifier``) and name the defect
class and the secret's name, never the rule.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from matrix_caller.verifier import ConfigError

from .auth import AuthEngine, AuthPolicy
from .challenge import ChallengeSpec, RuleValidationError, validate_rule

__all__ = ["DEMO_RULE", "AuthSettings", "RuleLookup", "load_auth_engine", "parse_auth_settings"]

#: Demonstration only. Usable exclusively with ``auth.mode: demo`` and the in-process loopback transport.
DEMO_RULE = "(a * 3 + 7) % 10000"

#: Resolves one secret by name: the rule text, or ``None`` when it is not set. May raise to refuse.
RuleLookup = Callable[[str], "str | None"]

_AUTH_KEYS = {"verifier", "skip_for_owner_calls", "mode", "rule_env", "inputs", "answer_digits", "max_attempts",
              "max_unparsed", "challenge_ttl_s", "auth_deadline_s", "allow_oh"}


@dataclass(frozen=True)
class AuthSettings:
    """The validated ``auth`` section plus the transport it will protect (for the demo-rule refusal)."""

    auth_mode: str
    rule_env: str
    spec: ChallengeSpec
    auth_policy: AuthPolicy
    transport: str


def _mapping(raw: Any, path: str) -> Mapping[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    return raw


def _number(raw: Mapping[str, Any], key: str, path: str, default: float, lo: float, hi: float) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ConfigError(f"{path}.{key} must be a number in [{lo}, {hi}]")
    return float(value)


def _only(raw: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(map(str, unknown))} (allowed: {sorted(allowed)})")


def _int(raw: Mapping[str, Any], key: str, path: str, default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}.{key} must be an integer")
    return int(value)


def _bool(raw: Mapping[str, Any], key: str, path: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{path}.{key} must be true or false (not a string)")
    return value


def parse_auth_settings(raw_auth: Any, *, transport: str) -> AuthSettings:
    auth = _mapping(raw_auth, "auth")
    mode = auth.get("mode", "env")
    if mode not in ("env", "demo"):
        raise ConfigError("auth.mode must be 'env' (real rule from a secret env var) or 'demo'")
    if "rule" in auth:
        raise ConfigError("auth.rule is not allowed in config.yaml; put the rule in the env var named by "
                          "auth.rule_env (default MATRIX_CALLER_AUTH_RULE)")
    _only(auth, _AUTH_KEYS, "auth")
    _bool(auth, "skip_for_owner_calls", "auth", False)
    rule_env = auth.get("rule_env", "MATRIX_CALLER_AUTH_RULE")
    if not isinstance(rule_env, str) or not rule_env.isidentifier():
        raise ConfigError("auth.rule_env must be an environment variable name")
    raw_inputs = _mapping(auth.get("inputs", {"a": 4}), "auth.inputs")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in raw_inputs.values()):
        raise ConfigError("auth.inputs values must be integer digit counts")
    digits = auth.get("answer_digits", [3, 6])
    if (not isinstance(digits, list) or len(digits) != 2
            or any(isinstance(d, bool) or not isinstance(d, int) for d in digits)):
        raise ConfigError("auth.answer_digits must be a list of two integers [min, max]")
    max_attempts = _int(auth, "max_attempts", "auth", 3)
    max_unparsed = _int(auth, "max_unparsed", "auth", 2)
    allow_oh = _bool(auth, "allow_oh", "auth", False)
    challenge_ttl = _number(auth, "challenge_ttl_s", "auth", 45, 5, 300)
    auth_deadline = _number(auth, "auth_deadline_s", "auth", 120, 10, 600)
    try:
        spec = ChallengeSpec(inputs={str(k): v for k, v in raw_inputs.items()}, answer_digits=(digits[0], digits[1]))
        policy = AuthPolicy(max_attempts=max_attempts, max_unparsed=max_unparsed, challenge_ttl_s=challenge_ttl,
                            auth_deadline_s=auth_deadline, allow_oh=allow_oh)
    except (RuleValidationError, ValueError, TypeError, IndexError) as exc:
        raise ConfigError(f"auth: {exc}") from None
    if mode == "demo" and transport != "loopback":
        raise ConfigError("auth.mode 'demo' is only allowed with transport 'loopback'; real calls need mode 'env'")
    return AuthSettings(auth_mode=mode, rule_env=rule_env, spec=spec, auth_policy=policy, transport=transport)


class _LabelledEngine(AuthEngine):
    demo: bool = False


def _resolve_rule(settings: AuthSettings, rule_lookup: RuleLookup) -> str:
    """The rule from the injected lookup, asked once for ``auth.rule_env``. Fails closed on a refusal, a miss or a
    non-text value; the lookup's own error (which may quote anything) is dropped, never chained or echoed."""
    try:
        source = rule_lookup(settings.rule_env)
    except Exception:
        raise ConfigError(f"auth rule secret {settings.rule_env} is unavailable (lookup refused); "
                          "refusing to start") from None
    if source is not None and not isinstance(source, str):
        raise ConfigError(f"auth rule secret {settings.rule_env} is not text")
    if not source or not source.strip():
        raise ConfigError(f"auth rule secret {settings.rule_env} is not set")
    return source


def load_auth_engine(settings: AuthSettings, rule_lookup: RuleLookup) -> _LabelledEngine:
    """Controller-side only. ``rule_lookup`` is an injected resolver, never an environment mapping; it is not
    called in demo mode. Errors name the defect class, never the rule."""
    if isinstance(rule_lookup, Mapping) or not callable(rule_lookup):
        raise TypeError("rule_lookup must be a callable secret resolver, not a mapping")
    if settings.auth_mode == "demo":
        source = DEMO_RULE
    else:
        source = _resolve_rule(settings, rule_lookup)
        if settings.transport != "loopback" and "".join(source.split()) == "".join(DEMO_RULE.split()):
            raise ConfigError("public demonstration rule cannot protect a real call")
    try:
        rule = validate_rule(source, settings.spec)
    except RuleValidationError as exc:
        raise ConfigError(f"auth rule rejected: {exc}") from None
    engine = _LabelledEngine(rule, settings.spec, settings.auth_policy)
    engine.demo = settings.auth_mode == "demo"
    return engine
