"""Behavior: the operator's challenge rule is a bounded integer expression, never Python."""

import pytest

from matrix_caller_verifier.challenge_dsl import RuleError, compile_rule


def test_evaluates_arithmetic_over_declared_inputs():
    rule = compile_rule("(a * 7 + digitsum(a)) % 10000", inputs=("a",))
    assert rule.evaluate({"a": 1234}) == (1234 * 7 + 10) % 10000


def test_functions_and_ternary():
    rule = compile_rule("if(a > b, reverse(a), digit(b, 0)) + max(1, 2)", inputs=("a", "b"))
    assert rule.evaluate({"a": 120, "b": 5}) == 21 + 2
    assert rule.evaluate({"a": 1, "b": 59}) == 9 + 2


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('id')",
        "a.__class__",
        "open('x')",
        "a; a",
        "lambda: 1",
        "[a for a in b]",
        "a ** 2",
        "'text'",
        "eval(a)",
        "b + 1",  # undeclared input
        "unknown(a)",
    ],
)
def test_rejects_anything_outside_the_grammar(source):
    with pytest.raises(RuleError):
        compile_rule(source, inputs=("a",))
