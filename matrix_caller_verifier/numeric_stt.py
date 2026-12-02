"""Deterministic, conservative normalization of a spoken numeric answer.

Only single-digit tokens and a short filler list are accepted. Homophones (``for``, ``to``, ``ate``),
compound numbers (``twenty three``), multipliers (``double``), signs and decimals make the answer
unparseable rather than guessed. No model is involved at any point.
"""

from __future__ import annotations

import re

__all__ = ["normalize_digits"]

_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_FILLERS = frozenset({"um", "uh", "uhm", "erm", "er", "the", "answer", "is", "its", "it's"})
# A separator *between* digits (4.5, 1/2, 12:30) is a decimal/fraction/time, never a digit list.
_DIGIT_SEPARATED = re.compile(r"\d\s*[.,:/]\s*\d")
_PUNCT = re.compile(r"[.,!?;:\-]+")
# A sign in front of a number ("-4", "+ four", unicode minus/dashes) is a signed value, never a digit list.
_SIGNED = re.compile(r"(?:^|[\s(])[-+\u2212\u2013\u2014]\s*(?:\d|zero|one|two|three|four|five|six|seven|eight|"
                     r"nine|oh)\b", re.IGNORECASE)
_MAX_DIGITS = 16


def normalize_digits(heard: str, *, allow_oh: bool = False) -> str | None:
    if not isinstance(heard, str) or _DIGIT_SEPARATED.search(heard) or _SIGNED.search(heard):
        return None
    tokens = _PUNCT.sub(" ", heard.lower()).split()
    digits: list[str] = []
    for token in tokens:
        if token.isascii() and token.isdigit():
            digits.append(token)
        elif token in _WORDS:
            digits.append(_WORDS[token])
        elif allow_oh and token == "oh":  # noqa: S105 - spoken word, not a credential
            digits.append("0")
        elif token in _FILLERS and not digits:
            continue  # fillers only before the answer starts
        else:
            return None
    result = "".join(digits)
    return result if 0 < len(result) <= _MAX_DIGITS else None
