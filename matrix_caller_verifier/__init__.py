"""Optional mental-math caller verifier for matrix-caller.

Selected only by ``auth.verifier: mental_math`` through ``matrix_caller.verifier.load_verifier``. This package
imports nothing from core except ``matrix_caller.verifier`` (the interface, ``Grant`` and ``ConfigError``),
``matrix_caller.speech.base`` protocols and ``matrix_caller.transport.base`` constants (docs/PORTABLE-SPLIT.md).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import RuleLookup, load_auth_engine, parse_auth_settings
from .mental_math import MentalMathVerifier

__all__ = ["MentalMathVerifier", "RuleLookup", "load"]


def load(auth_config: Mapping[str, Any], rule_lookup: RuleLookup, *, transport: str) -> MentalMathVerifier:
    """Validate the ``auth`` section, resolve the rule through the injected ``rule_lookup`` (once, for
    ``auth.rule_env``; never in demo mode) and return a ready verifier.

    Raises ``ConfigError`` naming the defect class only; the rule never appears in an error or repr."""
    settings = parse_auth_settings(auth_config, transport=transport)
    return MentalMathVerifier(load_auth_engine(settings, rule_lookup))
