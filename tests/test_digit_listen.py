"""Answer collection across recognizer finals: a caller pausing between digits must not be cut off,
and the auth log carries counts only, never digits."""

import asyncio
import functools
import logging
import time
from types import SimpleNamespace

from matrix_caller.controller import CallController
from matrix_caller_verifier.numeric_stt import normalize_digits

WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


class Recognizer:
    sample_rate = 16000

    def __init__(self, finals):
        self.finals = list(finals)

    def accept(self, pcm):
        return self.finals.pop(0) if self.finals else None


def listen(finals, frames, *, answer_digits=(4, 4), gap=0.05, ttl=30):
    controller = object.__new__(CallController)
    normalize = functools.partial(normalize_digits, allow_oh=False)
    controller.clock, controller.poll_s, controller.digit_gap_s = time.time, 0.01, gap

    async def run():
        queue = asyncio.Queue()
        for _ in range(frames):
            queue.put_nowait(bytes(1920))
        call = SimpleNamespace(handle=SimpleNamespace(ended=False), ended=asyncio.Event(), cancel=asyncio.Event(),
                               deadline=time.time() + 30, auth_frames=queue)
        return await controller._listen_digits(call, Recognizer(finals), time.time() + ttl, answer_digits[1],
                                               normalize)

    return asyncio.run(run())


def test_digits_spoken_with_pauses_are_collected_into_one_answer():
    assert listen(["one", None, "two three", None, "four"], 5) == "one two three four"


def test_complete_answer_in_one_final_returns_immediately():
    assert listen(["one two three four", "five"], 2) == "one two three four"


def test_non_digit_final_is_submitted_as_is_so_it_counts_as_unparsed():
    assert listen(["one two", "banana", "three four"], 3) == "one two banana"


def test_pause_after_a_partial_answer_submits_what_was_heard():
    assert listen(["one two"], 1) == "one two"


def test_no_speech_returns_none():
    assert listen([], 0, ttl=0.1) is None


def test_log_has_counts_only(caplog):
    with caplog.at_level(logging.INFO, logger="matrix_caller.controller"):
        listen(["seven", "eight nine", "one"], 3)
    lines = [r.getMessage() for r in caplog.records if "rtc_auth" in r.getMessage()]
    assert lines == ["rtc_auth stage=listen outcome=complete finals=3 digits=4 expected=4"]
    assert not any(word in lines[0] for word in WORDS)
