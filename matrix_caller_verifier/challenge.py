"""Challenge specification and load-time validation of the operator's rule.

Validation runs the rule over a deterministic sample (edge values plus a fixed-seed spread) and rejects
rules that are constant, the identity, low-entropy, negative, crash on some inputs, or produce answers
outside the spoken-digit bounds. Messages describe the defect class only: never the source, a sample
input, or an answer.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from .challenge_dsl import CompiledRule, RuleError, RuleRuntimeError, compile_rule

__all__ = ["ChallengeSpec", "RuleValidationError", "format_answer", "validate_rule"]

#: Minimum share of distinct answers over the sample, and the most-common-answer ceiling.
MIN_DISTINCT_RATIO = 0.25
MAX_MODE_SHARE = 0.05
_SAMPLE_SIZE = 400


class RuleValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ChallengeSpec:
    """``inputs`` maps each input name to its spoken digit count; ``answer_digits`` is (min, max)."""

    inputs: Mapping[str, int] = field(default_factory=lambda: {"a": 4})
    answer_digits: tuple[int, int] = (3, 6)

    def __post_init__(self) -> None:
        if not self.inputs or len(self.inputs) > 4:
            raise RuleValidationError("challenge needs 1-4 inputs")
        for name, digits in self.inputs.items():
            if not name.isidentifier() or not 2 <= digits <= 8:
                raise RuleValidationError("each input needs a plain name and 2-8 digits")
        lo, hi = self.answer_digits
        if not 2 <= lo <= hi <= 10:
            raise RuleValidationError("answer_digits must satisfy 2 <= min <= max <= 10")


def format_answer(value: int, spec: ChallengeSpec) -> str | None:
    """The digit string the caller must say, or ``None`` when the value is not speakable."""
    if value < 0:
        return None
    text = str(value).zfill(spec.answer_digits[0])
    return text if len(text) <= spec.answer_digits[1] else None


def _samples(spec: ChallengeSpec) -> list[dict[str, int]]:
    names = list(spec.inputs)
    edges: list[dict[str, int]] = []
    for name in names:
        top = 10 ** spec.inputs[name] - 1
        for v in (0, 1, 9, 10, top, top // 9, 10 ** (spec.inputs[name] - 1)):
            edges.append({n: (v if n == name else 0) for n in names})
    rng = random.Random(0x5EED)  # noqa: S311 - deterministic validation sample, not a secret
    spread = [{n: rng.randrange(10 ** spec.inputs[n]) for n in names} for _ in range(_SAMPLE_SIZE)]
    return edges + spread


def validate_rule(source: str, spec: ChallengeSpec) -> CompiledRule:
    try:
        rule = compile_rule(source, inputs=tuple(spec.inputs))
    except (RuleError, RecursionError):
        raise RuleValidationError("rule does not compile") from None
    samples = _samples(spec)
    outputs: list[int] = []
    failures = 0
    for values in samples:
        try:
            outputs.append(rule.evaluate(values))
        except RuleRuntimeError:
            failures += 1
    if failures:
        raise RuleValidationError(f"rule fails on {failures} of {len(samples)} sample inputs")
    counts = Counter(outputs)
    if len(counts) == 1:
        raise RuleValidationError("rule output is constant")
    if len(spec.inputs) == 1:
        (only,) = spec.inputs
        same = sum(1 for v, out in zip(samples, outputs, strict=True) if out == v[only])
        if same * 2 >= len(samples):
            raise RuleValidationError("rule output is the identity of its input")
    if len(counts) < MIN_DISTINCT_RATIO * len(outputs) or counts.most_common(1)[0][1] > MAX_MODE_SHARE * len(
        outputs
    ):
        raise RuleValidationError("rule has too few distinct answers to resist guessing")
    if any(out < 0 for out in outputs):
        raise RuleValidationError("rule produces negative answers")
    if any(format_answer(out, spec) is None for out in outputs):
        raise RuleValidationError(f"rule answers exceed {spec.answer_digits[1]} spoken digits")
    return rule
