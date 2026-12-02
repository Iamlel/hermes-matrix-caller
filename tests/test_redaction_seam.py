"""RED/GREEN unit tests and differential parity harness for the public Hermes redaction seam."""

from __future__ import annotations

import ast
import asyncio
import re
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matrix_caller import policy, service
from matrix_caller.config import ConfigError
from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy, SpeechVerdict, default_redactor
from matrix_caller.speech.base import GuardedSynthesizer

# Synthetic corpus (constructed dynamically so static secret scans stay clean) including cases
# where InfoPolicy._OUTPUT_KEYWORDS is NOT a fallback.
_FAKE_SYT = "syt_" + "a" * 20
_FAKE_SK = "sk-" + "proj-" + "AbCdEf0123456789GhIjKlMnOpQrSt"
_FAKE_GHP = "ghp_" + "0123456789abcdefABCDEF0123456789ab"
_FAKE_AKIA = "AKIA" + "IOSFODNN7EXAMPLE"
_FAKE_JWT = "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "abcDEF1234567890"
_FAKE_PEM = "-----BEGIN " + "PRIVATE KEY-----\nMIIEfake\n-----END " + "PRIVATE KEY-----"
_FAKE_URL_CRED = "https://alice:" + "s3cr3tVal99" + "@db.example.org/app"

DIFFERENTIAL_CORPUS: tuple[str, ...] = (
    "",
    "The meeting moved to Thursday at three.",
    "Authorization: Bearer " + "a" * 19,
    "Authorization: Bearer " + "a" * 19 + "=",
    "Authorization: Bearer " + "a" * 20,
    "Authorization: Bearer " + "Ab0._~+/-1234567890a==",
    "Authorization: bearer " + "a" * 20,
    "Authorization: BEARER " + "a" * 20,
    "Header: Bearer [REDACTED]",
    "Header: Bearer [sk-l...3456]",
    f"Value is {_FAKE_SYT}",
    f"Value is {_FAKE_SK}",
    f"Value is {_FAKE_GHP}",
    f"Value is {_FAKE_AKIA}",
    f"Value is {_FAKE_JWT}",
    _FAKE_PEM,
    f"Connect at {_FAKE_URL_CRED}",
)


def assert_matches_reference(candidate, reference, corpus=DIFFERENTIAL_CORPUS) -> None:
    """Compare a candidate egress redactor against an injected reference on raw output and InfoPolicy."""
    cand_policy = InfoPolicy(redactor=candidate)
    ref_policy = InfoPolicy(redactor=reference)
    for sample in corpus:
        got = candidate(sample)
        want = reference(sample)
        if got != want:
            raise AssertionError(f"raw mismatch on {sample!r}: got={got!r} want={want!r}")
        got_v = cand_policy.speakable(sample)
        want_v = ref_policy.speakable(sample)
        if got_v != want_v:
            raise AssertionError(f"InfoPolicy mismatch on {sample!r}: got={got_v!r} want={want_v!r}")


class RecordingSynth:
    sample_rate = 16000

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def synthesize(self, text: str):
        self.calls.append(text)
        yield b"\x00\x00"


def _fake_agent_modules(scrubber):
    agent_pkg = types.ModuleType("agent")
    redact_mod = types.ModuleType("agent.redact")
    redact_mod.redact_sensitive_text = scrubber
    agent_pkg.redact = redact_mod
    return {"agent": agent_pkg, "agent.redact": redact_mod}


async def _run_prepare(synth: RecordingSynth, info: InfoPolicy, text: str) -> tuple[SpeechVerdict, bytes]:
    guarded = GuardedSynthesizer(synth, info)
    verdict, stream = await guarded.prepare(text)
    chunks = [chunk async for chunk in stream]
    return verdict, b"".join(chunks)


class RedactionSeamTests(unittest.TestCase):
    def test_normal_text_passes_info_policy_and_calls_synth(self):
        seen: list[tuple[str, bool]] = []

        def scrubber(text: str, *, force: bool = False) -> str:
            seen.append((text, force))
            return text

        with patch.dict(sys.modules, _fake_agent_modules(scrubber)):
            redactor = default_redactor()
        self.assertIsNotNone(redactor)
        synth = RecordingSynth()
        verdict, _ = asyncio.run(_run_prepare(synth, InfoPolicy(redactor=redactor), "The meeting moved to Thursday."))
        self.assertEqual(verdict, SpeechVerdict(True, "The meeting moved to Thursday."))
        self.assertEqual(seen, [("The meeting moved to Thursday.", True)])
        self.assertEqual(synth.calls, ["The meeting moved to Thursday."])

    def test_forced_mode_scrubs_even_when_global_redaction_disabled(self):
        global_enabled = False
        seen_force: list[bool] = []

        def scrubber(text: str, *, force: bool = False) -> str:
            seen_force.append(force)
            if not force and not global_enabled:
                return text
            return text.replace(_FAKE_SK, "[REDACTED]")

        with patch.dict(sys.modules, _fake_agent_modules(scrubber)):
            redactor = default_redactor()
        self.assertIsNotNone(redactor)
        sample = f"Value is {_FAKE_SK}"
        verdict = InfoPolicy(redactor=redactor).speakable(sample)
        self.assertEqual(seen_force, [True])
        self.assertEqual(verdict, SpeechVerdict(False, REDIRECT_TEXT, "secret"))

    def test_bearer_19_vs_20_char_boundaries_case_and_bracket_residue(self):
        def identity(text: str, *, force: bool = False) -> str:
            self.assertTrue(force)
            return text

        with patch.dict(sys.modules, _fake_agent_modules(identity)):
            redactor = default_redactor()
        self.assertIsNotNone(redactor)
        info = InfoPolicy(redactor=redactor)

        tok19 = "a" * 19
        tok20 = "a" * 20
        tok20_rfc = "Ab0._~+/-1234567890a=="

        # 19-char and 19-char + '=' are NOT rewritten by the 20-char bearer regex.
        self.assertEqual(redactor(f"Header: Bearer {tok19}"), f"Header: Bearer {tok19}")
        self.assertEqual(redactor(f"Header: Bearer {tok19}="), f"Header: Bearer {tok19}=")
        # InfoPolicy still catches the keyword "Bearer".
        self.assertEqual(info.speakable(f"Header: Bearer {tok19}"), SpeechVerdict(False, REDIRECT_TEXT, "credential_keyword"))

        # 20-char token (and URL-safe/RFC6750 + padding) IS rewritten -> withheld as "secret".
        self.assertEqual(redactor(f"Header: Bearer {tok20}"), "Header: Bearer [redacted]")
        self.assertEqual(info.speakable(f"Header: Bearer {tok20}"), SpeechVerdict(False, REDIRECT_TEXT, "secret"))
        self.assertEqual(redactor(f"Header: bearer {tok20_rfc}"), "Header: Bearer [redacted]")
        self.assertEqual(info.speakable(f"Header: bearer {tok20_rfc}"), SpeechVerdict(False, REDIRECT_TEXT, "secret"))

        # Bracket residue left by upstream scrubber is normalized to "Bearer [redacted]".
        self.assertEqual(redactor("Header: Bearer [REDACTED]"), "Header: Bearer [redacted]")
        self.assertEqual(redactor("Header: Bearer [sk-l...3456]"), "Header: Bearer [redacted]")
        self.assertEqual(info.speakable("Header: Bearer [REDACTED]"), SpeechVerdict(False, REDIRECT_TEXT, "secret"))

        # Exact upstream fast-path parity: "earer" in scrubbed is case-sensitive, while InfoPolicy still blocks.
        self.assertEqual(redactor(f"Header: BEARER {tok20}"), f"Header: BEARER {tok20}")
        self.assertEqual(info.speakable(f"Header: BEARER {tok20}"), SpeechVerdict(False, REDIRECT_TEXT, "credential_keyword"))

        # str(text or "") parity.
        self.assertEqual(redactor(""), "")
        self.assertEqual(redactor(None), "")  # type: ignore[arg-type]

    def test_scrubber_unavailable_returns_none_fails_closed_and_never_calls_synth(self):
        with patch.dict(sys.modules, {"agent": None, "agent.redact": None}):
            self.assertIsNone(default_redactor())

        empty_mod = types.ModuleType("agent.redact")
        agent_pkg = types.ModuleType("agent")
        agent_pkg.redact = empty_mod
        with patch.dict(sys.modules, {"agent": agent_pkg, "agent.redact": empty_mod}):
            self.assertIsNone(default_redactor())

        synth = RecordingSynth()
        verdict, pcm = asyncio.run(_run_prepare(synth, InfoPolicy(redactor=None), "Hello"))
        self.assertEqual(verdict, SpeechVerdict(False, "", "redaction_unavailable"))
        self.assertEqual(pcm, b"")
        self.assertEqual(synth.calls, [])

    def test_scrubber_raises_returns_marker_fails_closed_and_never_calls_synth(self):
        def broken(text: str, *, force: bool = False) -> str:
            raise RuntimeError("scrubber crash")

        with patch.dict(sys.modules, _fake_agent_modules(broken)):
            redactor = default_redactor()
        self.assertIsNotNone(redactor)
        self.assertEqual(redactor("Hello"), "[redaction-unavailable]")

        synth = RecordingSynth()
        verdict, pcm = asyncio.run(_run_prepare(synth, InfoPolicy(redactor=redactor), "Hello"))
        self.assertEqual(verdict, SpeechVerdict(False, "", "redaction_failed"))
        self.assertEqual(pcm, b"")
        self.assertEqual(synth.calls, [])

        # Even literal "[redaction-unavailable]" input must fail closed without calling synth.
        verdict2, pcm2 = asyncio.run(_run_prepare(synth, InfoPolicy(redactor=redactor), "[redaction-unavailable]"))
        self.assertEqual(verdict2, SpeechVerdict(False, "", "redaction_failed"))
        self.assertEqual(pcm2, b"")
        self.assertEqual(synth.calls, [])

    def test_run_service_refuses_startup_when_scrubber_unavailable(self):
        with patch.dict(sys.modules, {"agent": None, "agent.redact": None}):
            with self.assertRaises(ConfigError):
                asyncio.run(service.run_service(plan=object(), store=object()))  # type: ignore[arg-type]

    def test_single_consolidated_public_import_no_redact_for_egress(self):
        policy_src = (ROOT / "matrix_caller" / "policy.py").read_text(encoding="utf-8")
        service_src = (ROOT / "matrix_caller" / "service.py").read_text(encoding="utf-8")
        self.assertNotIn("redact_for_egress", policy_src)
        self.assertNotIn("redact_for_egress", service_src)

        imports = []
        for rel in ("matrix_caller/policy.py", "matrix_caller/service.py"):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "agent.redact":
                    imports.append((rel, tuple(a.name for a in node.names)))
        self.assertEqual(imports, [("matrix_caller/policy.py", ("redact_sensitive_text",))])

    def test_differential_parity_helper_against_reference_model(self):
        secret_re = re.compile(r"syt_[A-Za-z0-9_]+|sk-proj-[A-Za-z0-9]+|ghp_[A-Za-z0-9]+|AKIA[A-Z0-9]{16}|eyJ[A-Za-z0-9._-]+|-----BEGIN PRIVATE KEY-----[\s\S]+?-----END PRIVATE KEY-----|://[^/\s:@]+:[^/\s@]+@")
        bearer_re = re.compile(r"\bBearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{20,}=*)", re.IGNORECASE)

        def stub_sensitive(text: str, *, force: bool = False) -> str:
            return secret_re.sub("[REDACTED]", text) if force else text

        def reference(text: str) -> str:
            raw = str(text or "")
            try:
                out = stub_sensitive(raw, force=True)
            except Exception:
                return "[redaction-unavailable]"
            if "earer" in out:
                out = bearer_re.sub("Bearer [redacted]", out)
            return out

        with patch.dict(sys.modules, _fake_agent_modules(stub_sensitive)):
            candidate = default_redactor()
        self.assertIsNotNone(candidate)
        assert_matches_reference(candidate, reference)


if __name__ == "__main__":
    unittest.main()
