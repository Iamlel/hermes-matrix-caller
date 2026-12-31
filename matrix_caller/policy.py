"""Voice capability gate and voice information boundary.

``VoicePolicy`` decides whether a tool may run inside a thread that currently has a live call. It is
default-deny: a non-overridable hard-deny set covers shells, code execution, delegation, browsers,
outbound messaging, scheduling, MCP and anything whose name suggests deletion, sending, spending or
credential/permission changes. An operator allowlist (with per-argument predicates) admits read-only
tools; everything else is refused.

``InfoPolicy`` is applied to every utterance before it is synthesized and to every finalized user
utterance before it is submitted. It is a pattern-based, fail-closed filter. It cannot recognize every
paraphrased or semantically sensitive statement. It reduces exposure; it does not certify that audio is
secret-free.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "REDIRECT_TEXT",
    "Decision",
    "InfoPolicy",
    "PolicyConfigError",
    "RequestVerdict",
    "SpeechVerdict",
    "VoicePolicy",
    "default_redactor",
]

REDIRECT_TEXT = "I can't say that on a call. Please continue this in the typed thread."


class PolicyConfigError(ValueError):
    pass


_HARD_DENY_NAMES = frozenset({
    "terminal", "execute_code", "process", "delegate_task", "write_file", "patch", "send_message",
    "cronjob", "call_me", "call_me_matrix", "skill_manage", "image_generate", "computer_use", "clarify", "session_search",
})
_HARD_DENY_PREFIXES = ("browser", "computer_use", "mcp__", "video", "kanban", "plugin", "subagent")
_HARD_DENY_WORDS = re.compile(
    r"delete|remove|erase|wipe|send|post|publish|tweet|reply|forward|pay|purchase|buy|order|transfer|"
    r"withdraw|refund|credential|password|secret|token|auth|login|permission|grant|revoke|role|deploy|"
    r"install|shell|exec|sudo|ssh|kill|admin|settings|config|key"
)

#: Read-only defaults. ``memory`` is limited to read-like actions; a missing ``action`` is refused.
DEFAULT_ALLOWED: Mapping[str, Mapping[str, Sequence[str]]] = {
    "call_status": {},
    "web_search": {},
    "memory": {"action": ("read", "list", "search")},
}


def _hard_denied(name: str) -> bool:
    lowered = name.lower()
    return (lowered in _HARD_DENY_NAMES or lowered.startswith(_HARD_DENY_PREFIXES)
            or _HARD_DENY_WORDS.search(lowered) is not None)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    message: str = ""


def _deny_message(tool: str) -> str:
    return (f"Blocked by matrix-caller voice policy: '{tool}' cannot run while a voice call, or a voice turn "
            "it started, is attached to this thread. "
            "This request is text-only. Tell the caller to continue it in the typed thread "
            "after the call; do not retry it by voice.")


def _briefing_deny_message(tool: str) -> str:
    return (f"Blocked by matrix-caller voice policy: '{tool}' cannot run while a voice call, or a voice turn "
            "it started, is attached to this thread. "
            "Note this request as a task to carry out after hangup, confirm it with the caller, "
            "and do not retry it by voice.")


class VoicePolicy:
    def __init__(self, allowed: Mapping[str, Mapping[str, Sequence[str]]] | None = None) -> None:
        table = DEFAULT_ALLOWED if allowed is None else allowed
        checked: dict[str, dict[str, frozenset[str]]] = {}
        for name, predicates in table.items():
            if not isinstance(name, str) or not name or _hard_denied(name):
                raise PolicyConfigError(f"tool {name!r} can never be allowed during voice calls")
            if not isinstance(predicates, Mapping):
                raise PolicyConfigError(f"voice allowlist entry for {name!r} must be a mapping")
            rule: dict[str, frozenset[str]] = {}
            for arg, values in predicates.items():
                if not isinstance(values, (list, tuple)) or not all(isinstance(v, str) for v in values):
                    raise PolicyConfigError(f"predicate {name}.{arg} must be a list of strings")
                rule[str(arg)] = frozenset(values)
            checked[name] = rule
        self._allowed = checked

    @property
    def allowed_tools(self) -> frozenset[str]:
        return frozenset(self._allowed)

    def decide(self, tool_name: str, args: Mapping[str, object] | None, *, briefing: bool = False) -> Decision:
        deny = _briefing_deny_message if briefing else _deny_message
        if not isinstance(tool_name, str) or _hard_denied(tool_name) or tool_name not in self._allowed:
            return Decision(False, deny(str(tool_name)))
        args = args if isinstance(args, Mapping) else {}
        for arg, permitted in self._allowed[tool_name].items():
            value = args.get(arg)
            if not isinstance(value, str) or value not in permitted:
                return Decision(False, deny(tool_name))
        return Decision(True)


# ── information boundary ──────────────────────────────────────────────────────────────────────────

_DIGIT_WORDS = frozenset({"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight",
                          "nine"})
_DIGIT_RUN = re.compile(r"(?:\d[\s\-.]?){6,}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_OUTPUT_KEYWORDS = re.compile(
    r"\b(password|passcode|passphrase|api[ _-]?key|secret key|private key|access token|auth(?:entication)? "
    r"token|bearer|seed phrase|recovery code|backup code|one[- ]time (?:code|password)|2fa|otp|pin code|"
    r"cvv|social security|wi-?fi (?:code|password|key|passphrase))\b", re.IGNORECASE)
_AMOUNT = re.compile(r"(?:[$€£¥₽]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:dollars?|euros?|pounds?|usd|eur|gbp|"
                     r"rubles?|roubles?|rub)\b)", re.IGNORECASE)
_FINANCIAL_CONTEXT = re.compile(r"\b(balance|account|salary|income|paycheck|pay ?slip|net worth|savings|debt|"
                                r"loan|mortgage|credit score|portfolio|pension|checking)\b", re.IGNORECASE)
_SPOKEN_CURRENCY_WORD = r"(?:(?:u\.?s\.?[\s-]+)?dollars?|euros?|pounds?|usd|eur|gbp|rubles?|roubles?|rub|bucks?)"
_STREET = re.compile(r"\b\d{1,5}\s+(?:[a-z]+\s+){1,3}(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|"
                     r"boulevard|blvd|court|ct|way|place|pl|terrace|close|crescent|square|sq|highway|hwy)\b",
                     re.IGNORECASE)
_NUM_JOIN = (
    r"(?:and|a|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|\d+(?:[.,]\d+)?)"
)
_GRAND_NUM = (
    r"(?:\d+(?:[.,]\d+)?|a|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"half|couple(?:\s+of)?|few|several)"
)
_GRAND_EXEMPT_WORDS = r"(?:plan|plans|opening|finale|piano|tour|slam|jury|canyon|scheme)"
_GRAND_EXEMPT_NEXT = re.compile(rf"^ {_GRAND_EXEMPT_WORDS}\b", re.IGNORECASE)
_SPOKEN_AMOUNT = re.compile(
    rf"(?:[$€£¥₽]\s?(?:\d+(?:[.,]\d+)?\s?)?(?:hundred|thousand|million|k)\b|"
    rf"\b(?:hundred|thousand|million)(?:[\s-]+{_NUM_JOIN}){{0,4}}[\s-]+{_SPOKEN_CURRENCY_WORD}\b|"
    rf"\b\d+(?:[.,]\d+)?\s?k[\s-]+{_SPOKEN_CURRENCY_WORD}\b|"
    rf"\b{_GRAND_NUM}[\s-]+grand\b(?! {_GRAND_EXEMPT_WORDS}\b))",
    re.IGNORECASE,
)
_BARE_AMOUNT_TOKEN = re.compile(r"\b(?:\d+(?:[.,]\d+)?\s?k|hundred|thousand|million)\b", re.IGNORECASE)
_BARE_GRAND = re.compile(r"\bgrand\b", re.IGNORECASE)
_MONEY_NOUN = re.compile(
    rf"(?:[$€£¥₽]|\b(?:{_SPOKEN_CURRENCY_WORD}|"
    r"banks?|accounts?|balances?|loans?|debts?|owe[ds]?|rents?|bills?|salar(?:y|ies)|incomes?|"
    r"pay(?:check| ?slip|ments?|roll|outs?|s|ing|ed)?|paid|bonus(?:es)?|investments?|savings|credit|"
    r"mortgages?|deposits?|transfers?|budgets?|prices?|costs?|worth|tuition|"
    r"revenues?|profits?|commissions?|fees?|tax(?:es)?|wages?|invoices?|expenses?|"
    r"cash|money|refunds?|funds?|bids?|offers?|quotes?|"
    r"portfolio|pensions?|checking|spent|spend(?:ing)?|earn(?:ed|s|ing)?|borrow(?:ed)?)\b)",
    re.IGNORECASE,
)
_COUNT_NOUNS = (
    r"(?:sales calls|calls|callbacks|leads|emails|messages|people|users|customers|views|"
    r"followers|steps|words|pages|miles|km|items|reps|times|tests|meetings|audits|rows)"
)
_COUNT_ONE_WORD_ALLOWLIST = (
    r"(?:sales|cold|outbound|inbound|new|phone|qualified|unread|hundred|thousand|million)"
)
_COUNT_NOUN_DIRECT = re.compile(rf"^ {_COUNT_NOUNS}\b", re.IGNORECASE)
_COUNT_NOUN_ONE_ADJ = re.compile(rf"^ {_COUNT_ONE_WORD_ALLOWLIST} {_COUNT_NOUNS}\b", re.IGNORECASE)
_K_SPEC_DIRECT = re.compile(r"^ (?:monitors?\b|run\b(?!\W+(?:rates?|out|down|up)\b))", re.IGNORECASE)
_GRAND_EXEMPT_PREV = re.compile(r"(?:^|\b(?:a|the|your|this|that|our|my) )$", re.IGNORECASE)
_PERSONAL = re.compile(r"\b(?:your|you(?:'ve| have| owe| spent| earn))\b", re.IGNORECASE)


def _is_exempt_grand_sentence(text: str) -> bool:
    """True iff NO money noun/currency appears anywhere in ``text`` AND every ``grand`` token is
    immediately followed by a single space and one of the explicit non-monetary ``grand`` nouns."""
    if _MONEY_NOUN.search(text):
        return False
    matches = list(_BARE_GRAND.finditer(text))
    if not matches:
        return False
    return all(_GRAND_EXEMPT_NEXT.match(text[m.end():]) is not None
               and _GRAND_EXEMPT_PREV.search(text[:m.start()]) is not None for m in matches)


def _is_exempt_count_sentence(text: str) -> bool:
    """True iff NO currency word/symbol or money noun appears anywhere in ``text`` AND every bare
    scale word or ``Nk`` token is followed by a literal single space and an explicit allowlisted
    plural count noun (optionally preceded by one allowlisted modifier word), or ``monitor``/``run``
    (not ``run rate/out/down/up``) for ``Nk``."""
    if _MONEY_NOUN.search(text):
        return False
    matches = list(_BARE_AMOUNT_TOKEN.finditer(text))
    if not matches:
        return False
    for match in matches:
        tail = text[match.end():]
        if _COUNT_NOUN_DIRECT.match(tail):
            continue
        is_k = match.group(0).lower().endswith("k")
        if is_k and _K_SPEC_DIRECT.match(tail):
            continue
        if _COUNT_NOUN_ONE_ADJ.match(tail):
            continue
        return False
    return True
_DOSAGE = re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|ml|iu)\b", re.IGNORECASE)
_LOCATION_PHRASE = re.compile(r"\b(home address|your address|you live (?:at|on|in)|lives (?:at|on)|post ?code|zip code|"
                              r"apartment \d+|flat \d+)\b", re.IGNORECASE)
_MEDICAL = re.compile(r"\b(diagnos(?:is|ed|es)|prescription|medication|medical record|test results?|blood test|"
                      r"biopsy|therapy notes|hiv|std|hba1c|a1c|therapist|psychiatrist)\b", re.IGNORECASE)
_REQUEST_KEYWORDS = re.compile(
    r"\b(password|passcode|passphrase|pin|api[ _-]?key|token|secret|credentials?|two[- ]factor|2fa|otp|"
    r"verification code|one[- ]time code|recovery code|backup code|card number|credit card|cvv|"
    r"bank account|account number|routing number|iban|social security|ssn|passport number|seed phrase|"
    r"private key|login|sign[- ]?in code|balance|salary|income|net worth|how much money|savings|bank|"
    r"address|where do i live|post ?code|zip code|diagnos\w*|doctor|medical|prescription|medication|"
    r"test results?|health record|checking|therapist|psychiatrist|counsell?or|flat|apartment|wi-?fi)\b",
    re.IGNORECASE)


@dataclass(frozen=True)
class SpeechVerdict:
    speak: bool
    text: str
    category: str = ""


@dataclass(frozen=True)
class RequestVerdict:
    redirect: bool
    category: str = ""


_REDACTION_UNAVAILABLE = "[redaction-unavailable]"
# Bearer-residue egress sweep adapted from Hermes Agent v0.23.0 agent/redact.py:1740-1759 (MIT License).
_BEARER_EGRESS_RE = re.compile(r"\bBearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{20,}=*)", re.IGNORECASE)


def _wrap_egress_redactor(scrubber: Callable[..., str]) -> Callable[[str], str]:
    """Force Hermes's documented text scrubber on and sweep Bearer residue (fail closed)."""
    def _egress(text: str) -> str:
        raw = str(text or "")
        try:
            scrubbed = scrubber(raw, force=True)
        except Exception:
            return _REDACTION_UNAVAILABLE
        if not isinstance(scrubbed, str):
            return _REDACTION_UNAVAILABLE
        if "earer" in scrubbed:
            scrubbed = _BEARER_EGRESS_RE.sub("Bearer [redacted]", scrubbed)
        return scrubbed

    return _egress


def default_redactor() -> Callable[[str], str] | None:
    """Hermes's documented text scrubber wrapped for fail-closed speech egress, else ``None``."""
    try:
        from agent.redact import redact_sensitive_text
    except Exception:
        return None
    if not callable(redact_sensitive_text):
        return None
    return _wrap_egress_redactor(redact_sensitive_text)


class InfoPolicy:
    def __init__(self, *, redactor: Callable[[str], str] | None, blocked_terms: Sequence[str] = (),
                 detect_email: bool = True) -> None:
        self._redactor = redactor
        self._blocked = tuple(t.lower() for t in blocked_terms if isinstance(t, str) and t.strip())
        self._detect_email = detect_email

    def _withhold(self, category: str) -> SpeechVerdict:
        return SpeechVerdict(False, REDIRECT_TEXT, category)

    def speakable(self, text: str) -> SpeechVerdict:
        if not isinstance(text, str):
            return self._withhold("invalid")
        if self._redactor is None:
            return SpeechVerdict(False, "", "redaction_unavailable")
        try:
            redacted = self._redactor(text)
        except Exception:
            return SpeechVerdict(False, "", "redaction_failed")
        if not isinstance(redacted, str) or redacted == _REDACTION_UNAVAILABLE:
            return SpeechVerdict(False, "", "redaction_failed")
        if redacted != text:
            return self._withhold("secret")
        if _DIGIT_RUN.search(text) or _IBAN.search(text):
            return self._withhold("number_sequence")
        run = 0
        for token in re.findall(r"[a-z]+|\d", text.lower()):
            run = run + 1 if (token in _DIGIT_WORDS or token.isdigit()) else 0
            if run >= 6:
                return self._withhold("number_sequence")
        if self._detect_email and _EMAIL.search(text):
            return self._withhold("email")
        if _OUTPUT_KEYWORDS.search(text):
            return self._withhold("credential_keyword")
        if _FINANCIAL_CONTEXT.search(text) or _PERSONAL.search(text):
            if _AMOUNT.search(text) or _SPOKEN_AMOUNT.search(text):
                return self._withhold("financial")
            if _BARE_GRAND.search(text) and not _is_exempt_grand_sentence(text):
                return self._withhold("financial")
            if _BARE_AMOUNT_TOKEN.search(text) and not _is_exempt_count_sentence(text):
                return self._withhold("financial")
        if _STREET.search(text) or _LOCATION_PHRASE.search(text):
            return self._withhold("location")
        if _MEDICAL.search(text) or _DOSAGE.search(text):
            return self._withhold("medical")
        lowered = text.lower()
        if any(term in lowered for term in self._blocked):
            return self._withhold("blocked_term")
        return SpeechVerdict(True, text)

    def classify_request(self, utterance: str) -> RequestVerdict:
        if not isinstance(utterance, str):
            return RequestVerdict(True, "invalid")
        if not utterance.isascii() or not re.search(r"[a-z]", utterance, re.IGNORECASE) or len(utterance) > 4000:
            return RequestVerdict(True, "uncertain")
        if _REQUEST_KEYWORDS.search(utterance):
            return RequestVerdict(True, "sensitive_request")
        lowered = utterance.lower()
        if any(term in lowered for term in self._blocked):
            return RequestVerdict(True, "blocked_term")
        return RequestVerdict(False)
