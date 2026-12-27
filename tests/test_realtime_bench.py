"""Latency table for VOICE.md — SIMULATED provider timings, opt-in: ``REALTIME_BENCH=1 pytest -s
tests/test_realtime_bench.py``. Drives the same full loop as test_realtime_media_loop (real controller, loopback
phone, fake Hermes, fake providers). Numbers describe the pipeline shape under the stated provider model; they
are not provider, network or handset measurements."""

from __future__ import annotations

import dataclasses
import os

import pytest
from test_controller import env
from test_realtime_media_loop import LONG, fresh, latency_scenario

from matrix_caller.config import Limits

assert env

pytestmark = pytest.mark.skipif(not os.environ.get("REALTIME_BENCH"), reason="set REALTIME_BENCH=1 to run")

SHORT = "Sure, the meeting moved to three o'clock tomorrow."
MEDIUM = ("We picked Lisbon for the trip. The flights leave on Friday morning, and the hotel is near the river. "
          "I also added a dinner reservation for the first night.")
REPLIES = {"short": SHORT, "medium": MEDIUM, "long": LONG}
# Provider models (assumptions, not vendor measurements):
#  cloud: 150 ms to first chunk (incl. connect), then 100 ms chunks every 25 ms (4x real time), 60 ms/char speech
#  local: whole-buffer engine like eSpeak, 2 ms of CPU per character before the single chunk, 60 ms/char speech
MODELS = {"cloud": dict(first_s=0.15, gap_s=0.025, ms_per_char=60.0),
          "local": dict(first_s=0.02, first_s_per_char=0.002, gap_s=0.0, ms_per_char=60.0, chunk_ms=600_000)}


async def test_print_latency_table(env, tmp_path):
    s, verifier, store = env
    env = (dataclasses.replace(s, limits=Limits(ring_timeout_s=1, max_call_s=60, reply_timeout_s=5)), verifier, store)
    rows = []
    for model, kw in MODELS.items():
        for size, reply in REPLIES.items():
            out = {}
            for mode in ("legacy", "realtime"):
                out[mode] = await latency_scenario(fresh(env, tmp_path, f"{model}-{size}-{mode}"), mode,
                                                   reply=reply, hermes_s=0.0, **kw)
            rows.append((model, size, len(reply), out["legacy"]["tts_first"], out["realtime"]["tts_first"],
                         out["legacy"]["first_audio"], out["realtime"]["first_audio"]))
    print("\n| provider model | reply | chars | legacy reply->first audio ms | realtime reply->first audio ms |"
          " legacy end-of-speech->first audio ms | realtime end-of-speech->first audio ms |")
    print("|---|---|---|---|---|---|---|")
    for model, size, chars, lt, rt, le, re_ in rows:
        print(f"| {model} | {size} | {chars} | {lt * 1000:.0f} | {rt * 1000:.0f} | {le * 1000:.0f} | {re_ * 1000:.0f} |")
