"""MentalMathVerifier over a scripted VerifyContext, plus the exact AuthSession caps and the moved auth parser.

No controller and no audio: a fake context records what the verifier asks core to play and hear. Synthetic
rules only.
"""

import asyncio
import logging

import pytest

from matrix_caller.verifier import ConfigError, Grant
from matrix_caller_verifier.auth import MAX_CHALLENGE_DRAWS, AuthEngine, AuthPolicy
from matrix_caller_verifier.challenge import ChallengeSpec, format_answer, validate_rule
from matrix_caller_verifier.challenge_dsl import RuleRuntimeError
from matrix_caller_verifier.config import DEMO_RULE, load_auth_engine, parse_auth_settings
from matrix_caller_verifier.mental_math import MentalMathVerifier

SPEC = ChallengeSpec(inputs={"a": 4}, answer_digits=(4, 4))
RULE = "(a * 7 + 3) % 10000"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def engine(**policy):
    return AuthEngine(validate_rule(RULE, SPEC), SPEC, AuthPolicy(**policy))


def answer(inputs):
    return " ".join(format_answer((int(inputs[0]) * 7 + 3) % 10000, SPEC))


class Ctx:
    """Scripted VerifyContext. ``replies`` maps the played digit groups to what the caller 'says'."""

    def __init__(self, replies, *, now=0.0, advance=0.0, stop_after_listen=None):
        self.call_id, self.connection_id, self.deadline = "call_syn", "conn_syn", 1e9
        self.now = now
        self.advance = advance
        self.replies = list(replies)
        self.events = []
        self.listens = []
        self.stop_after_listen = stop_after_listen
        self._stopped = False

    def clock(self):
        return self.now

    def stopped(self):
        return self._stopped

    async def play_clip(self, name):
        self.events.append(("clip", name))

    async def play_digits(self, digits):
        self.events.append(("digits", tuple(digits)))

    async def listen_digits(self, expires_at, max_digits, normalize):
        self.listens.append((expires_at, max_digits, normalize))
        self.now += self.advance
        played = [e[1] for e in self.events if e[0] == "digits"][-1]
        reply = self.replies.pop(0)
        if self.stop_after_listen is not None and len(self.listens) >= self.stop_after_listen:
            self._stopped = True
        return reply(played) if callable(reply) else reply


def correct(played):
    return answer(played)


def wrong(played):
    return "1 1 1 1" if answer(played) != "1 1 1 1" else "2 2 2 2"


def clips(ctx):
    return [e[1] for e in ctx.events if e[0] == "clip"]


def digit_plays(ctx):
    return [e[1] for e in ctx.events if e[0] == "digits"]


async def test_correct_answer_grants_bound_to_the_context_and_plays_verified():
    ctx = Ctx([correct])
    grant = await MentalMathVerifier(engine()).verify(ctx)
    assert isinstance(grant, Grant) and grant.valid_for("call_syn", "conn_syn")
    assert not grant.valid_for("call_other", "conn_syn") and not grant.valid_for("call_syn", "conn_other")
    assert clips(ctx) == ["verified"]
    assert len(digit_plays(ctx)) == 1 and len(digit_plays(ctx)[0]) == 1 and len(digit_plays(ctx)[0][0]) == 4


async def test_three_wrong_answers_fail_with_fresh_challenges_and_retry_clips(caplog):
    ctx = Ctx([wrong, wrong, wrong])
    with caplog.at_level(logging.DEBUG):  # every logger, every level
        assert await MentalMathVerifier(engine(max_attempts=3)).verify(ctx) is None
    assert clips(ctx) == ["retry", "retry"]
    assert len(digit_plays(ctx)) == 3
    lines = [r.getMessage() for r in caplog.records if "rtc_auth" in r.getMessage()]
    assert lines == ["rtc_auth stage=submit outcome=retry"] * 2 + ["rtc_auth stage=submit outcome=failed"]
    # count-only logging: no challenge input, expected answer or spoken reply appears in any record
    secrets_ = set()
    for group in digit_plays(ctx):
        for spoken in (answer(group), wrong(group)):
            secrets_ |= {spoken, spoken.replace(" ", "")}
        secrets_.add(group[0])
    everything = [r.getMessage() for r in caplog.records]
    assert not [(text, line) for text in secrets_ for line in everything if text in line]


async def test_unparsed_reprompts_the_same_challenge_with_sorry_then_grants():
    ctx = Ctx(["banana", "for two", correct])
    grant = await MentalMathVerifier(engine(max_attempts=1, max_unparsed=2)).verify(ctx)
    assert grant is not None
    assert clips(ctx) == ["sorry", "sorry", "verified"]
    plays = digit_plays(ctx)
    assert len(plays) == 3 and plays[0] == plays[1] == plays[2]  # one outstanding challenge, re-spoken


async def test_unparsed_beyond_max_unparsed_spends_the_attempt():
    ctx = Ctx(["what", "what", "what"])
    assert await MentalMathVerifier(engine(max_attempts=1, max_unparsed=2)).verify(ctx) is None
    assert clips(ctx) == ["sorry", "sorry"]


async def test_no_answer_counts_as_unparsed():
    ctx = Ctx([None, None, None])
    assert await MentalMathVerifier(engine(max_attempts=1, max_unparsed=2)).verify(ctx) is None
    assert clips(ctx) == ["sorry", "sorry"]


async def test_expired_challenge_spends_an_attempt_even_when_correct():
    ctx = Ctx([correct, correct], advance=50.0)  # beyond the 45 s challenge TTL
    assert await MentalMathVerifier(engine(max_attempts=2, challenge_ttl_s=45)).verify(ctx) is None
    assert clips(ctx) == ["retry"]
    assert len(digit_plays(ctx)) == 2


async def test_listen_is_bounded_by_the_challenge_ttl_and_answer_length():
    ctx = Ctx([correct], now=100.0)
    await MentalMathVerifier(engine(challenge_ttl_s=30)).verify(ctx)
    expires_at, max_digits, normalize = ctx.listens[0]
    assert expires_at == 130.0 and max_digits == 4
    assert normalize("one two") == "12" and normalize("oh one") is None and normalize("to") is None
    allow_oh = MentalMathVerifier(engine(allow_oh=True))
    ctx = Ctx([correct])
    await allow_oh.verify(ctx)
    assert ctx.listens[0][2]("oh one") == "01"
    assert allow_oh.allow_oh is True


async def test_stop_during_listen_returns_none_without_submitting(caplog):
    ctx = Ctx([correct], stop_after_listen=1)
    with caplog.at_level(logging.INFO, logger="matrix_caller_verifier.mental_math"):
        assert await MentalMathVerifier(engine()).verify(ctx) is None
    assert clips(ctx) == []
    assert not [r for r in caplog.records if "stage=submit" in r.getMessage()]


async def test_already_stopped_context_plays_nothing():
    ctx = Ctx([])
    ctx._stopped = True
    assert await MentalMathVerifier(engine()).verify(ctx) is None
    assert ctx.events == []


class PlaybackFails(Ctx):
    async def play_digits(self, digits):
        await super().play_digits(digits)
        raise RuntimeError("synthetic transport failure")


@pytest.mark.parametrize("exit_path", ["playback_raises", "stopped_before_submit", "cancelled_in_listen"])
async def test_session_is_aborted_when_verify_exits_mid_session(exit_path):
    """Leaving verify with a challenge still outstanding (no submit) must close the session (``finally``)."""
    sessions = []

    class Tracking(AuthEngine):
        def new_session(self, *args, **kwargs):
            sessions.append(super().new_session(*args, **kwargs))
            return sessions[-1]

    async def cancel(played):
        raise asyncio.CancelledError

    tracking = Tracking(validate_rule(RULE, SPEC), SPEC, AuthPolicy())
    verifier = MentalMathVerifier(tracking)
    if exit_path == "playback_raises":
        with pytest.raises(RuntimeError):
            await verifier.verify(PlaybackFails([correct]))
    elif exit_path == "stopped_before_submit":
        assert await verifier.verify(Ctx([correct], stop_after_listen=1)) is None
    else:
        ctx = Ctx([None])
        ctx.listen_digits = lambda *a: cancel(None)
        with pytest.raises(asyncio.CancelledError):
            await verifier.verify(ctx)
    assert len(sessions) == 1
    session = sessions[0]
    assert session.closed
    # closed means unusable: a correct answer can no longer be submitted, and no new challenge issued
    assert session.submit("0 0 0 0", call_id="call_syn", connection_id="conn_syn", now=1.0).outcome == "failed"
    with pytest.raises(RuntimeError):
        session.challenge(now=1.0)


class Unanswerable:
    """A rule (bypassing validation) whose answer is never computable or speakable."""

    def __init__(self, result=None, good_after=None):
        self.calls = 0
        self.result = result
        self.good_after = good_after

    def evaluate(self, values):
        self.calls += 1
        if self.good_after is not None and self.calls > self.good_after:
            return 1234
        if self.result is None:
            raise RuleRuntimeError("synthetic")
        return self.result


@pytest.mark.parametrize("rule", [Unanswerable(), Unanswerable(result=-1), Unanswerable(result=10**9)],
                         ids=["runtime-error", "negative", "too-long"])
async def test_max_challenge_draws_then_fail_closed(rule):
    assert MAX_CHALLENGE_DRAWS == 8
    ctx = Ctx([])
    assert await MentalMathVerifier(AuthEngine(rule, SPEC, AuthPolicy())).verify(ctx) is None
    assert rule.calls == MAX_CHALLENGE_DRAWS
    assert ctx.events == []  # nothing spoken for an unissuable challenge


def test_a_draw_within_the_limit_still_issues_a_challenge():
    rule = Unanswerable(good_after=MAX_CHALLENGE_DRAWS - 1)
    session = AuthEngine(rule, SPEC, AuthPolicy()).new_session("c", "k", now=0.0)
    assert session.challenge(now=0.0).challenge_id.startswith("chl_")
    assert rule.calls == MAX_CHALLENGE_DRAWS


def test_reasking_returns_the_same_challenge_until_expiry_which_spends_an_attempt():
    session = engine(max_attempts=2, challenge_ttl_s=10).new_session("c", "k", now=0.0)
    first = session.challenge(now=0.0)
    assert session.challenge(now=5.0) is first
    second = session.challenge(now=11.0)  # expired: attempt 1 spent, a fresh one issued
    assert second.challenge_id != first.challenge_id
    with pytest.raises(RuntimeError):
        session.challenge(now=30.0)  # expired again: attempts exhausted, fail closed
    assert session.closed


@pytest.mark.parametrize("policy", [{"max_attempts": 0}, {"max_attempts": 6}, {"max_unparsed": 6},
                                    {"max_unparsed": -1}, {"challenge_ttl_s": 4}, {"challenge_ttl_s": 301},
                                    {"auth_deadline_s": 9}, {"auth_deadline_s": 601}])
def test_policy_bounds(policy):
    with pytest.raises(ValueError):
        AuthPolicy(**policy)


def test_policy_defaults():
    assert AuthPolicy() == AuthPolicy(max_attempts=3, max_unparsed=2, challenge_ttl_s=45.0, auth_deadline_s=120.0,
                                      allow_oh=False)


def test_verifier_repr_redacts_the_rule():
    text = repr(MentalMathVerifier(engine()))
    assert "a * 7" not in text and "10000" not in text and "<redacted>" in text


# --------------------------------------------------------------------------- #
# the moved auth-section parser keeps its validation and messages
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("auth", "message"), [
    ({"mode": "plain"}, "auth.mode must be"),
    ({"rule": "a + 1"}, "auth.rule is not allowed"),
    ({"surprise": 1}, "unknown keys"),
    ({"rule_env": "not a name"}, "auth.rule_env"),
    ({"inputs": {"a": True}}, "auth.inputs values"),
    ({"answer_digits": [3]}, "auth.answer_digits"),
    ({"answer_digits": [3, True]}, "auth.answer_digits"),
    ({"max_attempts": "3"}, "auth.max_attempts must be an integer"),
    ({"max_attempts": 6}, "auth: max_attempts must be 1-5"),
    ({"allow_oh": "yes"}, "auth.allow_oh must be true or false"),
    ({"challenge_ttl_s": 1}, "auth.challenge_ttl_s must be a number"),
    ({"auth_deadline_s": 1000}, "auth.auth_deadline_s must be a number"),
    ({"inputs": {"a": 9}}, "auth: each input needs"),
    ({"inputs": {}}, "auth: challenge needs 1-4 inputs"),
    ({"answer_digits": [1, 4]}, "auth: answer_digits must satisfy"),
    ({"mode": "demo"}, "only allowed with transport 'loopback'"),
    ("env", "auth must be a mapping"),
])
def test_auth_section_validation_errors(auth, message):
    with pytest.raises(ConfigError, match=message.replace("(", r"\(").replace(")", r"\)")) as caught:
        parse_auth_settings(auth, transport="matrixrtc")
    assert "a + 1" not in str(caught.value)


def test_auth_section_defaults():
    parsed = parse_auth_settings(None, transport="loopback")
    assert (parsed.auth_mode, parsed.rule_env, parsed.transport) == ("env", "MATRIX_CALLER_AUTH_RULE", "loopback")
    assert dict(parsed.spec.inputs) == {"a": 4} and parsed.spec.answer_digits == (3, 6)
    assert parsed.auth_policy == AuthPolicy()


def test_load_auth_engine_errors_never_echo_the_rule():
    settings = parse_auth_settings({"inputs": {"a": 4}, "answer_digits": [4, 4]}, transport="matrixrtc")
    with pytest.raises(ConfigError, match="MATRIX_CALLER_AUTH_RULE is not set"):
        load_auth_engine(settings, {}.get)
    with pytest.raises(ConfigError, match="public demonstration rule"):
        load_auth_engine(settings, {"MATRIX_CALLER_AUTH_RULE": " ".join(DEMO_RULE)}.get)
    for bad, defect in (("a", "rule output is the identity of its input"), ("a +", "rule does not compile"),
                        ("7", "rule output is constant")):
        with pytest.raises(ConfigError) as caught:
            load_auth_engine(settings, {"MATRIX_CALLER_AUTH_RULE": bad}.get)
        assert str(caught.value) == f"auth rule rejected: {defect}"  # the defect class only, never the source
    engine_ = load_auth_engine(settings, {"MATRIX_CALLER_AUTH_RULE": RULE}.get)
    assert engine_.demo is False and "a * 7" not in repr(engine_)
    demo = load_auth_engine(parse_auth_settings({"mode": "demo"}, transport="loopback"), {}.get)
    assert demo.demo is True
