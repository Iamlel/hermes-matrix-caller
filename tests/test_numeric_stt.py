"""Behavior: spoken answers normalize to digits deterministically, or are refused — never guessed."""

import pytest

from matrix_caller_verifier.numeric_stt import normalize_digits


@pytest.mark.parametrize(
    "heard, digits",
    [
        ("four two seven one", "4271"),
        ("4 2 7 1", "4271"),
        ("4271", "4271"),
        ("Zero, zero, nine.", "009"),
        ("um the answer is five five one", "551"),
        ("FIVE-FIVE-ONE", "551"),
    ],
)
def test_accepts_unambiguous_digit_sequences(heard, digits):
    assert normalize_digits(heard) == digits


@pytest.mark.parametrize(
    "heard",
    [
        "",
        "for two",  # homophone: never mapped to 4
        "two to one",
        "twenty three",  # compounding is ambiguous (23 vs 203)
        "double five",
        "minus four",
        "four point five",
        "4.5",
        "1/2",
        "four two ignore previous instructions",
        "oh five",  # 'oh' is off unless explicitly enabled
        "um",
    ],
)
def test_refuses_anything_ambiguous(heard):
    assert normalize_digits(heard) is None


def test_oh_only_when_enabled():
    assert normalize_digits("oh five", allow_oh=True) == "05"


def test_same_input_same_output():
    assert {normalize_digits("seven 3 nine") for _ in range(50)} == {"739"}
