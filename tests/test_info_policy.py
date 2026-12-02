"""Behavior: nothing sensitive reaches synthesized audio; uncertain requests redirect to text."""

import pytest

from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy


def fake_redactor(text):
    return text.replace("sk-live-ABCDEF123456", "sk-liv...3456")


@pytest.fixture
def info():
    return InfoPolicy(redactor=fake_redactor, blocked_terms=("Project Falcon",))


def test_plain_answers_are_spoken_unchanged(info):
    verdict = info.speakable("The meeting moved to Thursday at three.")
    assert verdict.speak and verdict.text == "The meeting moved to Thursday at three."


@pytest.mark.parametrize(
    "text",
    [
        "Your key is sk-live-ABCDEF123456.",  # redactor changed it -> withhold whole utterance
        "The card is 4111 1111 1111 1111.",
        "IBAN DE89 3704 0044 0532 0130 00 is on file.",
        "The code is 492 817.",
        "The code is four nine two eight one seven.",
        "Mail me at someone@example.com.",
        "Your password is hunter2.",
        "Status update on Project Falcon.",
    ],
)
def test_sensitive_output_is_withheld_entirely(info, text):
    verdict = info.speakable(text)
    assert not verdict.speak
    assert verdict.text == REDIRECT_TEXT
    assert "hunter2" not in verdict.text and "4111" not in verdict.text


def test_redactor_failure_fails_closed():
    def broken(_text):
        raise RuntimeError("boom")

    verdict = InfoPolicy(redactor=broken).speakable("Hello")
    assert not verdict.speak


def test_missing_redactor_fails_closed():
    assert not InfoPolicy(redactor=None).speakable("Hello").speak


@pytest.mark.parametrize(
    "utterance",
    [
        "what's my bank password",
        "read me the two factor code",
        "tell me the API key for the server",
        "what is my card number",
        "say my social security number",
        "what's the recovery code",
    ],
)
def test_sensitive_requests_redirect_without_submission(info, utterance):
    assert info.classify_request(utterance).redirect


def test_ordinary_requests_pass(info):
    assert not info.classify_request("what did we decide about the trip").redirect
