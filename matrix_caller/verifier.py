"""Caller-verification seam between core and the optional ``matrix_caller_verifier`` package.

Core owns the transport identity checks, audio routing, phases, playback and grant revocation. A verifier only
decides, over a per-call ``VerifyContext``, whether to issue a ``Grant``. Without a configured verifier core uses
``DenyVerifier``, which never grants: the caller hears the fixed local announcement and goodbye, and the call ends
as ``auth_failed`` before any private context opens. A configured verifier that cannot be imported or whose
config is invalid raises ``ConfigError`` at startup; nothing here can downgrade to "no auth".

This is the only core module that may import ``matrix_caller_verifier``, and only inside ``load_verifier``
(tests/test_portable_packaging.py enforces it). See docs/PORTABLE-SPLIT.md.
"""

from __future__ import annotations

import hmac
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from .config import VERIFIERS, ConfigError

if TYPE_CHECKING:
    from .config import Settings

__all__ = ["VERIFIERS", "CallerVerifier", "ConfigError", "DenyVerifier", "Grant", "RuleLookup", "VerifyContext",
           "load_verifier"]


@dataclass
class Grant:
    call_id: str
    connection_id: str
    granted_at: float
    _revoked: bool = field(default=False, repr=False)

    def __repr__(self) -> str:
        return "Grant(<redacted>)"

    def valid_for(self, call_id: str, connection_id: str) -> bool:
        return (not self._revoked and hmac.compare_digest(call_id, self.call_id)
                and hmac.compare_digest(connection_id, self.connection_id))

    @property
    def revoked(self) -> bool:
        return self._revoked

    def revoke(self) -> None:
        self._revoked = True


class VerifyContext(Protocol):
    """Implemented by the controller for one call, and valid only while ``CallerVerifier.verify`` runs."""

    call_id: str
    connection_id: str
    deadline: float  # overall call deadline, on the same scale as ``clock()``

    def clock(self) -> float: ...

    def stopped(self) -> bool:
        """True after hangup, cancel, thread revocation or the end of the call."""
        ...

    async def play_clip(self, name: str) -> None:
        """Play one clip from the fixed local prompt pack."""
        ...

    async def play_digits(self, digits: Iterable[str]) -> None:
        """Play digit groups from the local digit clips."""
        ...

    async def listen_digits(self, expires_at: float, max_digits: int,
                            normalize: Callable[[str], str | None]) -> str | None:
        """Open ``auth_listen``, collect finals from core's local digit recognizer, close it again.

        Listening stops at ``max_digits`` normalized digits, at a final that ``normalize`` rejects, after a pause,
        or at ``expires_at``/the call deadline. Returns the raw heard text (never logged), or ``None``."""
        ...


class CallerVerifier(Protocol):
    name: str
    demo: bool  # True only for published demonstration rules; core refuses those off the loopback transport

    async def verify(self, ctx: VerifyContext) -> Grant | None: ...


class DenyVerifier:
    """Core default: grants nothing, and plays nothing beyond the controller's own announcement and goodbye."""

    name = "none"
    demo = False

    def __repr__(self) -> str:
        return "DenyVerifier()"

    async def verify(self, ctx: VerifyContext) -> None:
        return None


#: Resolves one named secret (the caller-check rule named by ``auth.rule_env``): its text, or ``None`` when unset.
#: May raise to refuse. Injected by the controller (``matrix_caller.service.auth_rule_lookup``); never a mapping.
RuleLookup = Callable[[str], "str | None"]


def load_verifier(settings: Settings, rule_lookup: RuleLookup) -> CallerVerifier:
    """Select the verifier named by ``auth.verifier``. Errors name the defect class only, never a rule.

    ``rule_lookup`` is handed unchanged to the verifier package, which asks it once for ``auth.rule_env`` (never in
    demo mode); ``auth.verifier: none`` never calls it."""
    auth = settings.auth_config
    if not isinstance(auth, Mapping):
        raise ConfigError("auth must be a mapping")
    name = auth.get("verifier", "none")
    if name == "none":
        return DenyVerifier()
    if name != "mental_math":
        raise ConfigError(f"auth.verifier must be one of {list(VERIFIERS)}")
    try:
        import matrix_caller_verifier
    except ImportError:
        raise ConfigError("auth.verifier 'mental_math' needs the matrix_caller_verifier package, which is not "
                          "importable; refusing to start without it") from None
    except Exception as exc:  # a broken install fails closed too, naming only the exception type
        raise ConfigError(f"auth.verifier 'mental_math' package failed to import ({type(exc).__name__})") from None
    try:
        verifier = matrix_caller_verifier.load(auth, rule_lookup, transport=settings.transport)
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f"auth.verifier 'mental_math' could not be loaded ({type(exc).__name__})") from None
    if (getattr(verifier, "name", None) != name or not callable(getattr(verifier, "verify", None))
            or not isinstance(getattr(verifier, "demo", None), bool)):
        raise ConfigError("auth.verifier 'mental_math' did not provide a usable verifier")
    if verifier.demo and settings.transport != "loopback":
        raise ConfigError("a demonstration verifier is only allowed with transport 'loopback'")
    return verifier
