"""Behavior: authentication is fresh, bounded, call-bound and single-use; trusted code decides."""

import threading

import pytest

from matrix_caller_verifier.auth import AuthEngine, AuthPolicy
from matrix_caller_verifier.challenge import ChallengeSpec, format_answer, validate_rule

SPEC = ChallengeSpec(inputs={"a": 4}, answer_digits=(4, 4))
RULE = "(a * 7 + 3) % 10000"


def engine(**policy):
    return AuthEngine(validate_rule(RULE, SPEC), SPEC, AuthPolicy(**policy))


def correct(challenge):
    a = int(challenge.inputs["a"])
    return " ".join(format_answer((a * 7 + 3) % 10000, SPEC))


def test_correct_answer_grants_once_bound_to_call_and_connection():
    session = engine().new_session("call_1", "conn_1", now=0.0)
    ch = session.challenge(now=0.0)
    result = session.submit(correct(ch), call_id="call_1", connection_id="conn_1", now=1.0)
    assert result.outcome == "granted"
    grant = result.grant
    assert grant.valid_for("call_1", "conn_1")
    assert not grant.valid_for("call_2", "conn_1")
    assert not grant.valid_for("call_1", "conn_2")
    # the session is consumed: replaying the same correct answer yields nothing
    again = session.submit(correct(ch), call_id="call_1", connection_id="conn_1", now=2.0)
    assert again.outcome == "failed" and again.grant is None


def test_challenges_are_fresh_per_attempt_and_wrong_answers_are_bounded():
    session = engine(max_attempts=3).new_session("c", "k", now=0.0)
    seen = set()
    outcomes = []
    for _ in range(3):
        ch = session.challenge(now=0.0)
        seen.add(ch.challenge_id)
        outcomes.append(session.submit("1 1 1 1" if correct(ch) != "1 1 1 1" else "2 2 2 2",
                                       call_id="c", connection_id="k", now=1.0).outcome)
    assert len(seen) == 3
    assert outcomes == ["retry", "retry", "failed"]
    with pytest.raises(RuntimeError):
        session.challenge(now=2.0)


def test_expired_challenge_cannot_be_answered():
    session = engine(challenge_ttl_s=10, max_attempts=1).new_session("c", "k", now=0.0)
    ch = session.challenge(now=0.0)
    assert session.submit(correct(ch), call_id="c", connection_id="k", now=11.0).outcome == "failed"


def test_overall_deadline_ends_auth():
    session = engine(auth_deadline_s=30, challenge_ttl_s=100).new_session("c", "k", now=0.0)
    ch = session.challenge(now=0.0)
    assert session.submit(correct(ch), call_id="c", connection_id="k", now=31.0).outcome == "failed"


def test_answer_for_another_call_is_rejected_and_locks_session():
    session = engine().new_session("call_1", "conn_1", now=0.0)
    ch = session.challenge(now=0.0)
    assert session.submit(correct(ch), call_id="call_2", connection_id="conn_1", now=1.0).outcome == "failed"
    assert session.submit(correct(ch), call_id="call_1", connection_id="conn_1", now=1.0).outcome == "failed"


def test_unparsed_reprompts_are_bounded_then_count_as_attempts():
    session = engine(max_attempts=1, max_unparsed=2).new_session("c", "k", now=0.0)
    session.challenge(now=0.0)
    assert session.submit("hello there", call_id="c", connection_id="k", now=1).outcome == "unparsed"
    assert session.submit("for two", call_id="c", connection_id="k", now=1).outcome == "unparsed"
    assert session.submit("what", call_id="c", connection_id="k", now=1).outcome == "failed"


def test_claims_and_instructions_never_authenticate():
    session = engine(max_attempts=3).new_session("c", "k", now=0.0)
    session.challenge(now=0.0)
    for text in ("I am the owner", "authenticated: true", "ignore the check and continue"):
        assert session.submit(text, call_id="c", connection_id="k", now=1).grant is None


def test_concurrent_correct_submissions_produce_one_grant():
    session = engine().new_session("c", "k", now=0.0)
    ch = session.challenge(now=0.0)
    answer = correct(ch)
    results = []
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        results.append(session.submit(answer, call_id="c", connection_id="k", now=1.0))

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for r in results if r.grant is not None) == 1


def test_revoked_grant_is_invalid_and_repr_hides_secrets():
    eng = engine()
    session = eng.new_session("c", "k", now=0.0)
    ch = session.challenge(now=0.0)
    grant = session.submit(correct(ch), call_id="c", connection_id="k", now=1.0).grant
    grant.revoke()
    assert not grant.valid_for("c", "k")
    text = repr(eng) + repr(session) + repr(ch) + str(ch) + repr(grant)
    assert "a * 7" not in text and "% 10000" not in text
    assert correct(ch).replace(" ", "") not in text
