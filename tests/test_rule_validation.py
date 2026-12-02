"""Behavior: a rule is accepted only if it is bounded, non-trivial and safe to speak."""

import pytest

from matrix_caller_verifier.challenge import ChallengeSpec, RuleValidationError, validate_rule
from matrix_caller_verifier.challenge_dsl import RuleError, RuleRuntimeError, compile_rule

SPEC = ChallengeSpec(inputs={"a": 4}, answer_digits=(3, 6))


def test_source_length_node_count_and_depth_are_bounded():
    with pytest.raises(RuleError, match="too long"):
        compile_rule("a+" * 300 + "a", inputs=("a",))
    with pytest.raises(RuleError, match="too many nodes"):
        compile_rule("+".join(["a"] * 140), inputs=("a",))
    with pytest.raises(RuleError, match="too deep"):
        compile_rule("(" * 30 + "a" + ")" * 30, inputs=("a",))


def test_intermediate_magnitude_is_bounded_at_runtime():
    rule = compile_rule("a*a*a*a*a*a*a*a*a*a*a*a", inputs=("a",))
    with pytest.raises(RuleRuntimeError):
        rule.evaluate({"a": 99999})


def test_huge_literals_and_powmod_exponents_rejected():
    with pytest.raises(RuleError):
        compile_rule("a + 10000000000000000000000", inputs=("a",))
    rule = compile_rule("powmod(a, 9999999999, 97)", inputs=("a",))
    with pytest.raises(RuleRuntimeError):
        rule.evaluate({"a": 3})


def test_error_messages_never_echo_the_rule_source():
    secret = "a * 7919 + zzsecretname"
    with pytest.raises(RuleError) as info:
        compile_rule(secret, inputs=("a",))
    assert "7919" not in str(info.value) and "zzsecretname" not in str(info.value)
    assert "7919" not in repr(compile_rule("a * 7919", inputs=("a",)))


@pytest.mark.parametrize(
    "source, reason",
    [
        ("1234", "constant"),
        ("a", "identity"),
        ("a % 2", "too few distinct"),
        ("a * 100000", "digits"),
        ("a - 20000", "negative"),
    ],
)
def test_trivial_or_unspeakable_rules_rejected(source, reason):
    with pytest.raises(RuleValidationError, match=reason):
        validate_rule(source, SPEC)


def test_validation_failure_does_not_leak_source_or_sample_answers():
    with pytest.raises(RuleValidationError) as info:
        validate_rule("a % 2 + 4711", SPEC)
    assert "4711" not in str(info.value)


def test_good_rule_validates():
    rule = validate_rule("(a * 7 + digitsum(a)) % 10000", SPEC)
    assert rule.inputs == ("a",)


def test_runtime_error_on_some_inputs_is_rejected_at_load():
    with pytest.raises(RuleValidationError, match="fails on"):
        validate_rule("1000 + 10000 // (a % 10)", SPEC)
