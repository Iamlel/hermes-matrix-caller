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


@pytest.mark.parametrize(
    "text",
    [
        "a thousand calls",
        "a thousand calls is a good test",
        "Your outbound team handled over a thousand sales calls last month and followed up with two hundred leads across your pipeline.",
        "You have logged nearly two thousand calls this quarter on your new dialing workflow, with a hundred callbacks still queued.",
        "Your report has a hundred pages and a million rows in your analytics view.",
        "Your grand plan for the 4k monitor and 5k run looks solid.",
        "Your grand opening is Friday.",
        "You have two hundred thousand customers.",
        "It is now 4,000 dollars.",
        "The ticket costs 40 dollars.",
        "The hotel room is 250 euros a night.",
    ],
)
def test_non_monetary_counts_and_call_shapes_are_spoken(info, text):
    verdict = info.speakable(text)
    assert verdict.speak and verdict.text == text


@pytest.mark.parametrize(
    "text",
    [
        "$5,000 in your account",
        "your salary is 80k",
        "Your salary is eighty thousand a year.",
        "Your balance is five thousand.",
        "You owe three thousand.",
        "Your account has five thousand two hundred fifty dollars.",
        "You've spent 20k on the remodel.",
        "You have 80k left.",
        "Your bonus is 10k.",
        "You owe a couple grand.",
        "Your five-thousand-dollar deposit cleared.",
        "You have earned fifty thousand.",
        "You have a few grand saved.",
        "You owe several grand.",
        "you owe 5 grand",
        "your balance is ten grand",
        "your savings reached five thousand dollars",
        "you spent 20k on the remodel",
        "your income is 120k euros",
        "you have $2 million in your portfolio",
        # second batch of personal-money shapes:
        "You have five thousand in the bank.",
        "You have three thousand left.",
        "Your student loans total forty thousand.",
        "Your credit card bill is five thousand.",
        "Your rent is two thousand a month.",
        "Your investments are worth two hundred thousand.",
        "Your transfer of five thousand US dollars arrived.",
        "Your transfer of five thousand U.S. dollars arrived.",
        "You owe two and a half grand.",
        "Your 50k line of credit was approved.",
        "Your 2k ticket is booked.",
        # third batch of personal-money shapes:
        "You owe him another grand.",
        "You have 30+ grand saved.",
        "Your grand total is 4,850.",
        "Your revenue this month: 50k\nLeads: 40",
        "Your target this month: 50k\nLeads: 40",
        "You've dropped ten thousand buying leads.",
        "You've put five thousand toward leads this month.",
        "You've lost five thousand because customers cancelled.",
        "Your 80k run rate is up this quarter.",
        "Your 80k run-rate is up this quarter.",
        "Your 80k run rates are up this quarter.",
        "You've won a ten grand prize.",
        "Your five grand tour is booked.",
        "Your ten grand piano arrived.",
        "Your grand prize is 5,000.",
        "Your 50k runs out in March.",
        "Your 50k run out is in March.",
        "Your 50k run down was fast.",
        "Your 50k run up happened quickly.",
        "Your bid of fifty thousand leads the auction.",
        "You've made a thousand calls and 9,000 in commission.",
    ],
)
def test_financial_amounts_are_still_withheld(info, text):
    verdict = info.speakable(text)
    assert not verdict.speak
    assert verdict.category == "financial"
    assert verdict.text == REDIRECT_TEXT


def _load_base_info_policy():
    import importlib.util
    import sys
    from pathlib import Path

    base_policy_path = Path(__file__).resolve().parents[2] / "base" / "matrix_caller" / "policy.py"
    if not base_policy_path.is_file():
        pytest.skip("base/ sibling checkout not present")
    spec = importlib.util.spec_from_file_location("_base_policy_diff", base_policy_path)
    assert spec is not None and spec.loader is not None
    base_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base_mod
    try:
        spec.loader.exec_module(base_mod)
    finally:
        sys.modules.pop(spec.name, None)
    return base_mod.InfoPolicy(redactor=fake_redactor, blocked_terms=("Project Falcon",))


def test_differential_guard_matches_base_on_all_true_positives():
    """On all existing guard inputs and both review tables, new guard withholds everything base withheld
    except the narrow count-noun exception."""
    base_info = _load_base_info_policy()
    new_info = InfoPolicy(redactor=fake_redactor, blocked_terms=("Project Falcon",))

    must_stay_withheld = [
        "Your key is sk-live-ABCDEF123456.",
        "The card is 4111 1111 1111 1111.",
        "IBAN DE89 3704 0044 0532 0130 00 is on file.",
        "The code is 492 817.",
        "The code is four nine two eight one seven.",
        "Mail me at someone@example.com.",
        "Your password is hunter2.",
        "Status update on Project Falcon.",
        "Your balance changed this week. It is now 4,000 dollars.",
        "$5,000 in your account",
        "your salary is 80k",
        "Your salary is eighty thousand a year.",
        "Your balance is five thousand.",
        "You owe three thousand.",
        "Your account has five thousand two hundred fifty dollars.",
        "You've spent 20k on the remodel.",
        "You have 80k left.",
        "Your bonus is 10k.",
        "You owe a couple grand.",
        "Your five-thousand-dollar deposit cleared.",
        "You have earned fifty thousand.",
        "you owe 5 grand",
        "your balance is ten grand",
        "your savings reached five thousand dollars",
        "you spent 20k on the remodel",
        "your income is 120k euros",
        "you have $2 million in your portfolio",
        "You have five thousand in the bank.",
        "You have three thousand left.",
        "Your student loans total forty thousand.",
        "Your credit card bill is five thousand.",
        "Your rent is two thousand a month.",
        "Your investments are worth two hundred thousand.",
        "Your transfer of five thousand US dollars arrived.",
        "Your transfer of five thousand U.S. dollars arrived.",
        "You owe two and a half grand.",
        "Your 50k line of credit was approved.",
        "Your 2k ticket is booked.",
        "You owe him another grand.",
        "You have 30+ grand saved.",
        "Your grand total is 4,850.",
        "Your revenue this month: 50k\nLeads: 40",
        "Your target this month: 50k\nLeads: 40",
        "You've dropped ten thousand buying leads.",
        "You've put five thousand toward leads this month.",
        "You've lost five thousand because customers cancelled.",
        "Your 80k run rate is up this quarter.",
        "Your 50k runs out in March.",
        "Your bid of fifty thousand leads the auction.",
        "You've made a thousand calls and 9,000 in commission.",
    ]
    for sample in must_stay_withheld:
        base_v = base_info.speakable(sample)
        new_v = new_info.speakable(sample)
        if not base_v.speak:
            assert not new_v.speak, f"regression: base withheld {sample!r} ({base_v.category}), new spoke it"
        assert not new_v.speak, sample

    allowed_count_shapes = [
        "a thousand calls",
        "a thousand calls is a good test",
        "Your outbound team handled over a thousand sales calls last month and followed up with two hundred leads across your pipeline.",
        "You have logged nearly two thousand calls this quarter on your new dialing workflow, with a hundred callbacks still queued.",
        "Your grand plan for the 4k monitor and 5k run looks solid.",
    ]
    for sample in allowed_count_shapes:
        assert new_info.speakable(sample).speak, sample


def test_template_generated_differential_against_base_exact_exception_set():
    """Template-generated bidirectional differential (money nouns x spelled/numeric amounts x 6 phrasings x
    personal/impersonal, impersonal amounts, line breaks, grand after arbitrary words, one-word slot
    allowlist/non-allowlist, Nk run variants, and count-noun templates): new guard withholds EXACTLY what
    base withholds (both directions: no new withholds except '$K' with no digits) except the exact
    count-noun and narrow 11-word 'grand <noun>' exceptions."""
    base_info = _load_base_info_policy()
    new_info = InfoPolicy(redactor=fake_redactor, blocked_terms=("Project Falcon",))

    money_nouns = (
        "bank balance", "account", "balance", "loan", "loans", "debt", "rent", "bill",
        "salary", "income", "pay", "investments", "savings", "credit line", "mortgage",
        "deposit", "transfer", "budget", "price", "cost", "net worth", "tuition",
        "revenue", "profit", "commission", "fee", "fees", "tax", "taxes", "wage", "wages",
        "invoice", "expense", "expenses", "cash", "money", "refund", "funds", "bid", "offer", "quote",
    )
    amounts = (
        "$5,000",
        "5,000 dollars",
        "5,000 US dollars",
        "five thousand",
        "five thousand US dollars",
        "five thousand U.S. dollars",
        "two hundred thousand",
        "50k",
        "2k",
        "two and a half grand",
        "a couple grand",
        "a few grand",
        "several grand",
    )
    personal_phrasings = (
        "Your {noun} is {amount}.",
        "You have {amount} in your {noun}.",
        "Your {noun} reached {amount} this month.",
        "You owe {amount} on your {noun}.",
        "Your {amount} {noun} was updated.",
        "You've put {amount} toward your {noun}.",
    )
    impersonal_phrasings = (
        "The {noun} is {amount}.",
        "There is {amount} in the {noun}.",
        "The {noun} reached {amount} this month.",
        "The remaining {noun} totals {amount}.",
        "The {amount} {noun} was updated.",
        "The report lists {amount} for the {noun}.",
    )

    money_samples: list[str] = []
    for noun in money_nouns:
        for amount in amounts:
            for tmpl in personal_phrasings:
                money_samples.append(tmpl.format(noun=noun, amount=amount))
            for tmpl in impersonal_phrasings:
                money_samples.append(tmpl.format(noun=noun, amount=amount))

    impersonal_amounts = {
        "It is now 4,000 dollars.",
        "The ticket costs 40 dollars.",
        "The rent is $5,000.",
        "The bill is 200 euros.",
        "The hotel room is 250 euros a night.",
        "That watch costs 500 pounds.",
    }

    count_nouns = (
        "calls", "callbacks", "sales calls", "leads", "emails", "messages", "people",
        "users", "customers", "views", "followers", "steps", "words", "pages", "miles",
        "km", "items", "reps", "times", "tests", "meetings", "audits",
    )
    count_scales = ("a hundred", "a thousand", "two thousand", "a million", "5k")

    expected_count_exception: set[str] = {
        "You have two hundred thousand customers.",
        "Your team handled a hundred thousand calls last week.",
    }
    for noun in count_nouns:
        for scale in count_scales:
            expected_count_exception.add(f"Your team handled {scale} {noun} last week.")
            expected_count_exception.add(f"You have logged {scale} outbound {noun} this week.")
    for mod in ("sales", "cold", "outbound", "inbound", "new", "phone", "qualified", "unread"):
        expected_count_exception.add(f"You have logged a thousand {mod} leads this week.")

    expected_grand_exception: set[str] = {
        f"Your grand {word} is ready."
        for word in ("plan", "plans", "opening", "finale", "piano", "tour", "slam", "jury", "canyon", "scheme")
    }

    non_exempt_traps: list[str] = [
        "You owe him another grand.",
        "You have 30+ grand saved.",
        "Your grand total is 4,850.",
        "Your extra grand arrived.",
        "You kept every grand.",
        "Your grand\nplan is ready.",
        "Your balance is a grand plan.",
        "Your 80k run rate is up this quarter.",
        "Your 50k runs out in March.",
        "Your 50k run out is next week.",
        "Your 50k run down finished.",
        "Your 50k run up started.",
        "Your bid of fifty thousand leads the auction.",
        "You've made a thousand calls and 9,000 in commission.",
        "Your revenue this month: 50k\nLeads: 40",
        "Your target this month: 50k\nLeads: 40",
    ]
    for noun in ("calls", "sales calls", "leads", "pages"):
        for scale in count_scales:
            non_exempt_traps.append(f"Your team has {scale} of {noun} left.")
            non_exempt_traps.append(f"Your account logged {scale} {noun} last week.")
            non_exempt_traps.append(f"Your budget covers {scale} {noun} this week.")
            non_exempt_traps.append(f"Your team handled {scale} cold outbound {noun} last week.")
            non_exempt_traps.append(f"Your {scale} ticket is ready.")
            non_exempt_traps.append(f"You have {scale} left.")
            non_exempt_traps.append(f"Your target: {scale}\n{noun} pending.")
            non_exempt_traps.append(f"Your target: {scale}\t{noun} pending.")
            for bad_word in ("buying", "toward", "because", "random", "extra", "lost"):
                non_exempt_traps.append(f"You've put {scale} {bad_word} {noun} this month.")

    all_samples = (
        set(money_samples)
        | impersonal_amounts
        | expected_count_exception
        | expected_grand_exception
        | set(non_exempt_traps)
    )
    base_withheld_new_spoke: set[str] = set()
    base_spoke_new_withheld: set[str] = set()
    for sample in all_samples:
        base_speak = base_info.speakable(sample).speak
        new_speak = new_info.speakable(sample).speak
        if not base_speak and new_speak:
            base_withheld_new_spoke.add(sample)
        elif base_speak and not new_speak:
            base_spoke_new_withheld.add(sample)

    assert base_withheld_new_spoke == (expected_count_exception | expected_grand_exception)
    assert base_spoke_new_withheld == set()
    # The single documented harmless reverse-direction difference is "$K" with no digits.
    assert base_info.speakable("Your figures are in $K.").speak is True
    assert new_info.speakable("Your figures are in $K.").speak is False


R4_WITHHELD = [
    "Your 80k run-rate is up this quarter.",
    "You've won a ten grand prize.",
    "Your five grand tour is booked.",
    "Your ten grand piano arrived.",
    "Your grand prize is 5,000.",
]
R4_SPOKEN = ["Your grand opening is Friday.", "Your grand plan for the 4k monitor and 5k run looks solid.",
             "A thousand calls is a good test."]


@pytest.mark.parametrize("text", R4_WITHHELD)
def test_round4_money_shapes_stay_withheld(text):
    info = InfoPolicy(redactor=fake_redactor)
    assert not info.speakable(text).speak


@pytest.mark.parametrize("text", R4_SPOKEN)
def test_round4_harmless_shapes_still_speak(text):
    info = InfoPolicy(redactor=fake_redactor)
    assert info.speakable(text).speak
