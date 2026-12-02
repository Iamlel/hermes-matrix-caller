"""Call-bound challenge-response authentication.

Trusted code alone decides: the expected answer is computed from the operator's validated rule and
compared in constant time with the deterministically normalized transcript. Grants live only in memory,
are bound to one call id and one transport connection, are issued at most once per session, and are
never reconstructed from storage.
"""

from __future__ import annotations

import hmac
import secrets
import threading
from dataclasses import dataclass
from typing import Literal

from matrix_caller.verifier import Grant

from .challenge import ChallengeSpec, format_answer
from .challenge_dsl import CompiledRule, RuleRuntimeError
from .numeric_stt import normalize_digits

__all__ = ["AuthEngine", "AuthPolicy", "AuthResult", "AuthSession", "Challenge", "Grant"]

Outcome = Literal["granted", "retry", "unparsed", "failed"]

#: Validation samples cannot prove a rule total; a challenge whose answer cannot be computed or spoken is
#: redrawn at most this many times, then authentication fails closed for the call.
MAX_CHALLENGE_DRAWS = 8


@dataclass(frozen=True)
class AuthPolicy:
    max_attempts: int = 3
    max_unparsed: int = 2
    challenge_ttl_s: float = 45.0
    auth_deadline_s: float = 120.0
    allow_oh: bool = False

    def __post_init__(self) -> None:
        if not (1 <= self.max_attempts <= 5 and 0 <= self.max_unparsed <= 5):
            raise ValueError("max_attempts must be 1-5 and max_unparsed 0-5")
        if not (5 <= self.challenge_ttl_s <= 300 and 10 <= self.auth_deadline_s <= 600):
            raise ValueError("challenge_ttl_s must be 5-300 s and auth_deadline_s 10-600 s")


@dataclass(frozen=True)
class Challenge:
    """``inputs`` are the zero-padded digit strings to speak. Public by design; the answer is not here."""

    challenge_id: str
    inputs: dict[str, str]
    expires_at: float

    def __repr__(self) -> str:
        return f"Challenge(id={self.challenge_id})"

    __str__ = __repr__


@dataclass(frozen=True)
class AuthResult:
    outcome: Outcome
    grant: Grant | None = None


class AuthSession:
    def __init__(self, engine: AuthEngine, call_id: str, connection_id: str, now: float) -> None:
        self._engine = engine
        self._call_id = call_id
        self._connection_id = connection_id
        self._deadline = now + engine.policy.auth_deadline_s
        self._lock = threading.Lock()
        self._attempts = 0
        self._unparsed = 0
        self._current: Challenge | None = None
        self._expected: str | None = None
        self._closed = False

    def __repr__(self) -> str:
        return f"AuthSession(call={self._call_id}, attempts={self._attempts}, closed={self._closed})"

    @property
    def closed(self) -> bool:
        return self._closed

    def challenge(self, *, now: float) -> Challenge:
        """The single outstanding challenge. Re-asking returns the same one until it is answered or expires;
        an expired one spends an attempt, so issuance is bounded by ``max_attempts``."""
        with self._lock:
            if self._current is not None and not self._closed:
                if now <= self._current.expires_at and now <= self._deadline:
                    return self._current
                self._spend_attempt()
            if self._closed or self._attempts >= self._engine.policy.max_attempts or now > self._deadline:
                self._close()
                raise RuntimeError("authentication is over for this call")
            spec = self._engine.spec
            expected: str | None = None
            for _ in range(MAX_CHALLENGE_DRAWS):
                values = {name: secrets.randbelow(10**digits) for name, digits in spec.inputs.items()}
                try:
                    expected = format_answer(self._engine.rule.evaluate(values), spec)
                except RuleRuntimeError:
                    expected = None
                if expected is not None:
                    break
            if expected is None:
                self._close()
                raise RuntimeError("could not issue an answerable challenge; authentication fails closed")
            self._expected = expected
            self._unparsed = 0
            self._current = Challenge(
                challenge_id="chl_" + secrets.token_hex(12),
                inputs={n: str(v).zfill(spec.inputs[n]) for n, v in values.items()},
                expires_at=min(now + self._engine.policy.challenge_ttl_s, self._deadline),
            )
            return self._current

    def submit(self, heard: str, *, call_id: str, connection_id: str, now: float) -> AuthResult:
        with self._lock:
            if self._closed or self._current is None:
                return AuthResult("failed")
            if not (hmac.compare_digest(call_id, self._call_id)
                    and hmac.compare_digest(connection_id, self._connection_id)):
                self._close()
                return AuthResult("failed")
            if now > self._deadline:
                self._close()
                return AuthResult("failed")
            if now > self._current.expires_at:
                return self._spend_attempt()
            digits = normalize_digits(heard, allow_oh=self._engine.policy.allow_oh)
            if digits is None:
                self._unparsed += 1
                if self._unparsed <= self._engine.policy.max_unparsed:
                    return AuthResult("unparsed")
                return self._spend_attempt()
            expected = self._expected
            if expected is not None and hmac.compare_digest(digits.encode(), expected.encode()):
                grant = Grant(self._call_id, self._connection_id, now)
                self._close()
                return AuthResult("granted", grant)
            return self._spend_attempt()

    def _spend_attempt(self) -> AuthResult:
        self._attempts += 1
        self._current = None
        self._expected = None
        if self._attempts >= self._engine.policy.max_attempts:
            self._close()
            return AuthResult("failed")
        return AuthResult("retry")

    def _close(self) -> None:
        self._closed = True
        self._current = None
        self._expected = None

    def abort(self) -> None:
        with self._lock:
            self._close()


class AuthEngine:
    def __init__(self, rule: CompiledRule, spec: ChallengeSpec, policy: AuthPolicy | None = None) -> None:
        self.rule = rule
        self.spec = spec
        self.policy = policy or AuthPolicy()

    def __repr__(self) -> str:
        return f"AuthEngine(inputs={list(self.spec.inputs)}, rule=<redacted>)"

    def new_session(self, call_id: str, connection_id: str, *, now: float) -> AuthSession:
        return AuthSession(self, call_id, connection_id, now)
