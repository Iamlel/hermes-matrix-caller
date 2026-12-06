"""Scheduled (cron) calls — SIMULATED: synthetic job/execution ids, injected clocks, temp SQLite, loopback phone.

No Hermes cron, real recipient, network or call is involved. This proves the opt-in, fail-closed routing,
exactly-once queueing and notice behaviour of the in-repo code only; the real Hermes cron identity and delivery
APIs are integration questions (docs/SCHEDULER.md).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import random
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from matrix_caller import plugin as plugin_mod
from matrix_caller.config import ConfigError, Limits, QuietHours, load_settings
from matrix_caller.controller import CallController
from matrix_caller.scheduled_calls import (
    MISSED_CALL_NOTICE,
    REASONS,
    ScheduledCalls,
    in_quiet_hours,
    parse_execution,
    route_fingerprint,
)
from matrix_caller.speech.base import PromptPack
from matrix_caller.store import LINEAGE_MAX_HOPS, SCHEMA_VERSION, CallRecord, CallStore, InvalidTransition, Origin
from matrix_caller.transport.loopback import LoopbackTransport
from matrix_caller_verifier.config import load_auth_engine, parse_auth_settings
from matrix_caller_verifier.mental_math import MentalMathVerifier

JOB = "job-synthetic-call"
THREAD = "sess_thread_T"
ROUTE_KEY = "agent:main:matrix:group:!thread:example.invalid"
RUNNER = "sess_cron_runner"
NY = ZoneInfo("America/New_York")
NOON = datetime(2026, 11, 23, 12, 0, tzinfo=NY).timestamp()
NIGHT = datetime(2026, 11, 24, 3, 0, tzinfo=NY).timestamp()
REASON = "synthetic scheduled report"
SUMMARY = "SYNTHETIC-RESULT-CONTENT"


class Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class RealClock:
    """Starts at ``base`` and advances with real time (the ring timeout needs time to pass)."""

    def __init__(self, base: float) -> None:
        self.base, self.t0, self.offset = base, time.time(), 0.0

    def __call__(self) -> float:
        return self.base + self.offset + (time.time() - self.t0)


class RecordingSink:
    def __init__(self, fail: bool = False) -> None:
        self.notices: list[Any] = []
        self.fail = fail

    async def deliver(self, notice: Any) -> None:
        self.notices.append(notice)
        if self.fail:
            raise ConnectionError("synthetic delivery failure")


def _raw(route: dict[str, Any] | None = None, *, limits: dict[str, Any] | None = None,
         extra_routes: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = {"session_id": THREAD, "route_key": ROUTE_KEY, "recipient": "primary", "call_enabled": True,
             "max_calls": 5, "window_s": 3600}
    entry.update(route or {})
    return {
        "recipients": {"primary": {"matrix_user_id": "@qa:matrix.test"},
                       "other": {"matrix_user_id": "@other:matrix.test"}},
        "default_recipient": "primary",
        "auth": {"mode": "env", "inputs": {"a": 4}, "answer_digits": [4, 4], "max_attempts": 1},
        "transport": "loopback",
        "cron_routes": {JOB: entry, **(extra_routes or {})},
        "limits": limits or {},
    }


def make_settings(route: dict[str, Any] | None = None, *, approve: bool = True, **kw: Any):
    raw = _raw(route, **kw)
    if approve and raw["cron_routes"][JOB].get("call_enabled"):
        first = load_settings(copy.deepcopy(raw))
        r = first.cron_routes[JOB]
        raw["cron_routes"][JOB]["approval"] = route_fingerprint(r, first.recipients[r.recipient])
    return load_settings(raw)


def execution(eid: str = "exec_0001", job: str = JOB, **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(job_id=job, execution_id=eid, **extra)


@pytest.fixture
def store(tmp_path):
    return CallStore(tmp_path / "data" / "calls.db")


@pytest.fixture
def clock():
    return Clock(NOON)


@pytest.fixture
def settings():
    return make_settings()


@pytest.fixture
def svc(store, settings, clock):
    service = ScheduledCalls(store, settings, clock=clock)
    service.approve(JOB)
    return service


def ask(svc: ScheduledCalls, eid: str = "exec_0001", args: dict[str, Any] | None = None, *,
        runner: str = RUNNER, job: str = JOB) -> dict[str, Any]:
    args = {"reason": REASON, "result_summary": SUMMARY} if args is None else args
    return svc.request(execution(eid, job), args, runner_session_id=runner, reason=REASON,
                       result_summary=args.get("result_summary"))


def rows(store: CallStore, table: str = "calls") -> list[sqlite3.Row]:
    db = sqlite3.connect(store.path)
    db.row_factory = sqlite3.Row
    try:
        return db.execute(f"SELECT * FROM {table}").fetchall()  # noqa: S608 - fixed test table names
    finally:
        db.close()


# ── success, opt-in and pinning ───────────────────────────────────────────────────────────────────────


def test_approved_route_queues_one_call_pinned_to_route_thread_and_recipient(store, svc):
    started = time.monotonic()
    result = ask(svc)
    assert time.monotonic() - started < 2.0  # one transaction, no waiting on the call
    assert re.fullmatch(r"call_[0-9a-f]{32}", result["call_id"])
    assert result["status"] == "queued" and result["duplicate"] is False
    rec = store.get(result["call_id"])
    assert rec.origin == Origin(THREAD, ROUTE_KEY, "cron-route")
    assert rec.recipient == "primary"
    assert rec.cron_job_id == JOB and rec.cron_execution_id == "exec_0001"
    assert rec.origin.session_id != RUNNER
    assert len(rows(store)) == 1


def test_compacted_thread_is_followed_to_its_tip(store, svc):
    store.record_compaction(old_session_id=THREAD, new_session_id="sess_thread_T2")
    rec = store.get(ask(svc)["call_id"])
    assert rec.origin.session_id == "sess_thread_T2"


def test_request_is_synchronous_and_never_dials():
    assert not asyncio.iscoroutinefunction(ScheduledCalls.request)


# ── refusals: every one is distinct, scrubbed and creates no call row ────────────────────────────────


@pytest.mark.parametrize("key", ["thread_id", "session_id", "recipient", "route_key", "room_id", "origin",
                                 "matrix_user_id", "job_id", "execution_id", "to"])
def test_model_supplied_target_is_refused_not_ignored(store, svc, key):
    result = ask(svc, args={"reason": REASON, key: "sess_attacker"})
    assert result["reason"] == "forbidden_argument" and "call_id" not in result
    assert rows(store) == []
    again = ask(svc)  # the same execution cannot be laundered by a clean replay
    assert again["reason"] == "forbidden_argument" and again["duplicate"] is True
    assert rows(store) == []


@pytest.mark.parametrize("raw", [
    None, SimpleNamespace(), SimpleNamespace(job_id=JOB), SimpleNamespace(execution_id="exec_1"),
    SimpleNamespace(job_id=JOB, execution_id=""), SimpleNamespace(job_id="", execution_id="exec_1"),
    SimpleNamespace(job_id=JOB, execution_id=12345), SimpleNamespace(job_id=JOB, execution_id="exec 1"),
    SimpleNamespace(job_id=JOB, execution_id="x" * 200), SimpleNamespace(job_id=JOB, execution_id="exec_1",
                                                                       session_id=7),
])
def test_incomplete_identity_is_refused(store, svc, raw):
    assert parse_execution(raw) is None
    result = svc.request(raw, {"reason": REASON}, reason=REASON)
    assert result["reason"] == "identity_incomplete"
    assert rows(store) == [] and rows(store, "cron_executions") == []


def test_identity_accepts_mapping_form():
    assert parse_execution({"job_id": JOB, "execution_id": "exec_1"}).execution_id == "exec_1"


def _denial_cases(store: CallStore, settings, clock) -> dict[str, tuple[ScheduledCalls, dict[str, Any]]]:
    """Each case builds its own denial; returns code -> (service, request kwargs)."""
    cases: dict[str, tuple[ScheduledCalls, dict[str, Any]]] = {}

    def service(s) -> ScheduledCalls:
        return ScheduledCalls(store, s, clock=clock)

    approved = service(settings)
    approved.approve(JOB)
    cases["route_missing"] = (approved, {"job": "job-unknown"})
    legacy = make_settings(extra_routes={"job-legacy": {"session_id": THREAD, "recipient": "primary"}})
    cases["route_not_call_enabled"] = (service(legacy), {"job": "job-legacy"})
    cases["route_config_unapproved"] = (service(make_settings(approve=False)), {})
    drifted = dataclasses.replace(settings, recipients={
        **settings.recipients, "primary": dataclasses.replace(settings.recipients["primary"],
                                                              matrix_user_id="@swapped:matrix.test")})
    cases["route_fingerprint_mismatch"] = (service(drifted), {})
    cases["route_recipient_not_enrolled"] = (
        service(dataclasses.replace(settings, recipients={"other": settings.recipients["other"]})), {})
    cases["route_approval_stale"] = (service(make_settings({"max_calls": 4})), {})
    cases["route_binds_cron_session"] = (approved, {"runner": THREAD})
    twin = dataclasses.replace(settings.cron_routes[JOB], job_id=JOB.upper())
    cases["route_ambiguous"] = (
        service(dataclasses.replace(settings, cron_routes={**settings.cron_routes, JOB.upper(): twin})), {})
    cases["owner_trial_active"] = (service(dataclasses.replace(settings, owner_trial_id="0" * 32)), {})
    return cases


def test_each_denial_has_a_distinct_scrubbed_code_and_never_queues(store, settings, clock):
    seen = {}
    for n, (code, (svc, kw)) in enumerate(_denial_cases(store, settings, clock).items()):
        result = ask(svc, f"exec_denial_{n}", **kw)
        assert result.get("reason") == code, (code, result)
        assert "call_id" not in result
        text = json.dumps(result)
        for private in (THREAD, ROUTE_KEY, "@qa:matrix.test", SUMMARY, REASON):
            assert private not in text
        seen[code] = result["error"]
    assert rows(store) == []
    assert len(set(seen.values())) == len(seen)  # distinct messages, not just distinct codes
    assert set(seen) == {"route_missing", "route_not_call_enabled", "route_config_unapproved",
                         "route_fingerprint_mismatch", "route_recipient_not_enrolled", "route_approval_stale",
                         "route_binds_cron_session", "route_ambiguous", "owner_trial_active"}
    assert all(seen[code] == REASONS[code] for code in seen)


def test_unapproved_store_route_is_refused(store, settings, clock):
    result = ask(ScheduledCalls(store, settings, clock=clock))  # config approval present, no store approval
    assert result["reason"] == "route_not_approved" and rows(store) == []


def test_cron_runner_session_is_never_bound_even_through_lineage(store, svc):
    store.record_compaction(old_session_id=RUNNER, new_session_id=THREAD)
    assert ask(svc, runner=RUNNER)["reason"] == "route_binds_cron_session"
    # sanity: the check is not unconditional (an unrelated runner is fine; a missing one refuses, see below)
    assert ask(svc, "exec_0002", runner="sess_unrelated_runner")["status"] == "queued"


def test_execution_session_field_counts_as_runner_session(store, svc):
    result = svc.request(execution("exec_0001", session_id=THREAD), {"reason": REASON}, reason=REASON)
    assert result["reason"] == "route_binds_cron_session"


@pytest.mark.parametrize("reset_id", [THREAD, "sess_thread_T2"])
def test_thread_reset_revokes_route_until_reapproved_on_a_new_thread(store, svc, reset_id):
    store.record_compaction(old_session_id=THREAD, new_session_id="sess_thread_T2")
    store.revoke_thread(session_ids=[reset_id], now=NOON)
    assert ask(svc)["reason"] == "route_thread_revoked"
    with pytest.raises(Exception, match="reset"):
        svc.approve(JOB)  # cannot silently re-approve the same reset thread
    repinned = make_settings({"session_id": "sess_thread_new"})
    fresh = ScheduledCalls(store, repinned, clock=svc.clock)
    fresh.approve(JOB)
    assert ask(fresh, "exec_0002")["status"] == "queued"


def test_lineage_cycle_is_ambiguous(store, svc):
    store.record_compaction(old_session_id=THREAD, new_session_id="sess_loop")
    store.record_compaction(old_session_id="sess_loop", new_session_id=THREAD)
    assert ask(svc)["reason"] == "route_ambiguous"


def test_config_rejects_ambiguous_or_unpinned_calling_routes():
    with pytest.raises(ConfigError, match="ambiguous"):
        load_settings(_raw(extra_routes={JOB.upper(): {"session_id": THREAD, "route_key": ROUTE_KEY,
                                                       "call_enabled": True}}))
    with pytest.raises(ConfigError, match="route_key"):
        load_settings(_raw({"route_key": ""}))
    with pytest.raises(ConfigError, match="true or false"):
        load_settings(_raw({"call_enabled": "yes"}))
    with pytest.raises(ConfigError, match="fingerprint"):
        load_settings(_raw({"approval": "not-a-fingerprint"}))
    with pytest.raises(ConfigError, match="timezone"):
        load_settings(_raw({"quiet_hours": {"start": "22:00", "end": "07:00", "timezone": "Mars/Base"}}))
    with pytest.raises(ConfigError, match="differ"):
        load_settings(_raw({"quiet_hours": {"start": "07:00", "end": "07:00", "timezone": "UTC"}}))
    with pytest.raises(ConfigError, match="recipient"):
        load_settings(_raw({"recipient": "nobody"}))


def test_legacy_route_still_parses_but_cannot_call():
    s = load_settings({**_raw(), "cron_routes": {"j": {"session_id": "s", "recipient": "primary"}}})
    assert s.cron_routes["j"].call_enabled is False


# ── exactly once ─────────────────────────────────────────────────────────────────────────────────────


def test_sequential_replay_returns_the_same_call(store, svc, clock):
    first = ask(svc)
    for _ in range(5):
        clock.now += 30
        again = ask(svc, args={"reason": "different text"})
        assert again["call_id"] == first["call_id"] and again["duplicate"] is True
    assert len(rows(store)) == 1 and len(rows(store, "cron_executions")) == 1


@pytest.mark.parametrize("workers", [2, 8, 16])
def test_concurrent_replay_of_one_execution_creates_one_row(store, svc, clock, workers):
    barrier = Barrier(workers, timeout=10)

    def submit(_: int) -> dict[str, Any]:
        own = ScheduledCalls(CallStore(store.path), svc.settings, clock=clock)  # separate connection per worker
        barrier.wait()
        return ask(own, "exec_concurrent")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(submit, range(workers)))
    assert len({r["call_id"] for r in results}) == 1
    assert sum(not r["duplicate"] for r in results) == 1
    assert len(rows(store)) == 1 and len(rows(store, "cron_executions")) == 1


@pytest.mark.parametrize("seed", range(6))
def test_property_mixed_concurrent_replays_reach_one_decision(store, svc, clock, seed):
    """Random mixes of clean and target-steering submits of one execution: at most one row, one decision."""
    rng = random.Random(seed)
    workers = rng.randint(3, 12)
    plans = [rng.choice([None, {"reason": REASON, "recipient": "other"}]) for _ in range(workers)]
    barrier = Barrier(workers, timeout=10)

    def submit(plan: dict[str, Any] | None) -> dict[str, Any]:
        own = ScheduledCalls(CallStore(store.path), svc.settings, clock=clock)
        barrier.wait()
        return ask(own, "exec_property", plan)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(submit, plans))
    calls = rows(store)
    decisions = rows(store, "cron_executions")
    assert len(calls) <= 1 and len(decisions) == 1
    clean = [r for r, p in zip(results, plans, strict=True) if p is None]
    assert len({r.get("call_id") or r.get("reason") for r in clean}) <= 1
    assert all(r["reason"] == "forbidden_argument" for r, p in zip(results, plans, strict=True) if p)
    if decisions[0]["outcome"] == "queued":
        assert calls[0]["call_id"] == decisions[0]["call_id"]
    else:
        assert calls == []


async def test_crash_between_insert_and_claim_then_restart_aborts_without_late_dial(store, svc, clock):
    first = ask(svc)  # committed; pretend the tool result was lost and the gateway + controller restarted
    interactive = store.create_call(Origin("sess_other", "", "matrix"), recipient="primary", reason="interactive",
                                    now=clock.now)
    reopened = CallStore(store.path)
    # Strict restart: a queued scheduled call is aborted (no late dial); a young interactive one is kept as before.
    assert reopened.recover_after_restart(now=clock.now + 5) == [first["call_id"]]
    assert reopened.get(first["call_id"]).status == "aborted_restart"
    replay = ask(ScheduledCalls(reopened, svc.settings, clock=clock))
    assert replay["call_id"] == first["call_id"] and replay["duplicate"] and replay["status"] == "aborted_restart"
    assert reopened.claim_next(now=clock.now + 6).call_id == interactive.call_id
    assert reopened.claim_next(now=clock.now + 7) is None
    sink = RecordingSink()
    assert await ScheduledCalls(reopened, svc.settings, clock=clock).deliver_notices(sink) == 1
    assert await ScheduledCalls(reopened, svc.settings, clock=clock).deliver_notices(sink) == 0
    assert len(rows(store)) == 2 and len(sink.notices) == 1


async def test_restart_after_claim_aborts_without_redial_and_notices_once(store, svc, clock):
    first = ask(svc)
    assert store.claim_next(now=clock.now + 1).status == "dialing"
    reopened = CallStore(store.path)  # controller crashed after claim, before or while dialing
    assert reopened.recover_after_restart(now=clock.now + 2) == [first["call_id"]]
    assert reopened.get(first["call_id"]).status == "aborted_restart"
    replay = ask(ScheduledCalls(reopened, svc.settings, clock=clock))
    assert replay["call_id"] == first["call_id"] and replay["status"] == "aborted_restart"
    assert reopened.claim_next(now=clock.now + 3) is None
    sink = RecordingSink()
    again = ScheduledCalls(reopened, svc.settings, clock=clock)
    assert await again.deliver_notices(sink) == 1
    assert await again.deliver_notices(sink) == 0
    assert await ScheduledCalls(CallStore(store.path), svc.settings, clock=clock).deliver_notices(sink) == 0
    assert len(sink.notices) == 1 and len(rows(store)) == 1


# ── bounds and quiet hours ───────────────────────────────────────────────────────────────────────────


def test_route_window_limits_calls_and_suppresses_notice_spam(store, clock):
    s = make_settings({"max_calls": 1, "window_s": 3600})
    svc = ScheduledCalls(store, s, clock=clock)
    svc.approve(JOB)
    assert ask(svc, "exec_a")["status"] == "queued"
    clock.now += 60
    limited = ask(svc, "exec_b")
    assert limited["reason"] == "route_rate_limited"
    assert ask(svc, "exec_b")["reason"] == "route_rate_limited"  # replay keeps the same decision
    assert store.scheduled_execution("exec_b").notice_state == "suppressed"
    clock.now += 3600
    assert ask(svc, "exec_c")["status"] == "queued"
    assert len(rows(store)) == 2


async def test_queue_depth_bound_refuses_with_one_notice(store, clock):
    s = make_settings(limits={"max_scheduled_queue_depth": 1})
    svc = ScheduledCalls(store, s, clock=clock)
    svc.approve(JOB)
    store.create_call(Origin("sess_other", "", "matrix"), recipient="primary", reason="interactive", now=clock.now)
    assert ask(svc)["reason"] == "queue_full"
    assert [r["cron_execution_id"] for r in rows(store)] == [None]
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1 and await svc.deliver_notices(sink) == 0


QUIET = {"quiet_hours": {"start": "22:00", "end": "07:00", "timezone": "America/New_York"}}


async def test_quiet_hours_do_not_dial_and_fall_back_to_one_generic_notice(store):
    clock = Clock(NIGHT)
    svc = ScheduledCalls(store, make_settings(QUIET), clock=clock)
    svc.approve(JOB)
    result = ask(svc)
    assert result["reason"] == "quiet_hours" and "delivered normally" in result["note"]
    assert rows(store) == []
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    notice = sink.notices[0]
    assert notice.text == MISSED_CALL_NOTICE
    assert (notice.session_id, notice.route_key, notice.recipient) == (THREAD, ROUTE_KEY, "primary")
    for private in (SUMMARY, REASON, JOB, "exec_0001"):
        assert private not in notice.text and private not in notice.notice_id
    clock.now = NOON
    assert ask(svc, "exec_0002")["status"] == "queued"


@pytest.mark.parametrize(("hhmm", "quiet"), [
    ("21:59", False), ("22:00", True), ("23:59", True), ("00:00", True), ("06:59", True), ("07:00", False),
    ("12:00", False),
])
def test_quiet_hours_wrap_midnight_in_route_timezone(hhmm, quiet):
    hours = QuietHours(22 * 60, 7 * 60, "America/New_York")
    h, m = map(int, hhmm.split(":"))
    stamp = datetime(2026, 7, 4, h, m, tzinfo=NY).timestamp()  # summer (EDT)
    assert in_quiet_hours(hours, stamp) is quiet
    winter = datetime(2026, 1, 4, h, m, tzinfo=NY).timestamp()  # winter (EST): same wall clock decides
    assert in_quiet_hours(hours, winter) is quiet


def test_daytime_quiet_window_and_utc_offset():
    hours = QuietHours(9 * 60, 17 * 60, "UTC")
    assert in_quiet_hours(hours, datetime(2026, 1, 1, 9, 0, tzinfo=ZoneInfo("UTC")).timestamp())
    assert not in_quiet_hours(hours, datetime(2026, 1, 1, 17, 0, tzinfo=ZoneInfo("UTC")).timestamp())
    assert not in_quiet_hours(None, 0.0)


# ── notices ──────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", ["missed", "declined", "auth_failed", "failed"])
async def test_each_failed_outcome_earns_exactly_one_notice(store, svc, clock, status):
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock.now)
    if status == "auth_failed":
        store.transition(call_id, "ringing", now=clock.now)
        store.transition(call_id, "authenticating", now=clock.now)
    store.transition(call_id, status, now=clock.now)
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    assert store.get(call_id).fallback_sent is True


@pytest.mark.parametrize("status", ["completed", "max_duration", "cancelled", "thread_revoked", None])
async def test_no_notice_for_answered_cancelled_revoked_or_pending_calls(store, svc, clock, status):
    call_id = ask(svc)["call_id"]
    if status == "thread_revoked":
        store.revoke_thread(session_ids=[THREAD], now=clock.now)
    elif status is not None:
        store.claim_next(now=clock.now)
        if status != "cancelled":
            for step in ("ringing", "authenticating", "active"):
                store.transition(call_id, step, now=clock.now)
        store.transition(call_id, status, now=clock.now)
    assert await svc.deliver_notices(RecordingSink()) == 0


async def test_failed_notice_send_is_not_retried(store, svc, clock):
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock.now)
    store.transition(call_id, "declined", now=clock.now)
    failing = RecordingSink(fail=True)
    assert await svc.deliver_notices(failing) == 0
    assert await svc.deliver_notices(RecordingSink()) == 0
    assert len(failing.notices) == 1
    assert store.scheduled_execution("exec_0001").notice_state == "failed"


async def test_notice_claimed_before_a_crash_is_never_resent(store, svc, clock):
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock.now)
    store.transition(call_id, "missed", now=clock.now)
    assert store.claim_cron_notice("exec_0001", now=clock.now)  # claimed, then the process died mid-send
    assert await ScheduledCalls(CallStore(store.path), svc.settings, clock=clock).deliver_notices(RecordingSink()) == 0


async def test_notice_is_dropped_when_route_became_stale(store, svc, clock):
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock.now)
    store.transition(call_id, "missed", now=clock.now)
    store.revoke_thread(session_ids=["sess_unrelated", THREAD], now=clock.now)
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 0 and sink.notices == []
    assert store.scheduled_execution("exec_0001").notice_state == "suppressed"
    assert store.get(call_id).fallback_sent is False  # a dropped notice is not a sent fallback


async def test_denied_routes_never_notice(store, settings, clock):
    sink = RecordingSink()
    for n, (svc, kw) in enumerate(_denial_cases(store, settings, clock).values()):
        ask(svc, f"exec_quiet_denial_{n}", **kw)
        assert await svc.deliver_notices(sink) == 0
    assert sink.notices == []


# ── plugin integration ───────────────────────────────────────────────────────────────────────────────


def _plugin(store, settings, clock, *, cron=None, surface="matrix"):
    lookup = cron if callable(cron) else (lambda: cron)
    ctx = SimpleNamespace(session_surface=lambda: surface, current_cron_execution=lookup)
    caller = plugin_mod.CallerPlugin(ctx, settings, None, lambda: store)
    caller.clock = clock
    return caller


def test_plugin_cron_mode_uses_route_and_refuses_steering(store, svc, settings, clock):
    caller = _plugin(store, settings, clock, cron=execution("exec_plugin"))
    queued = json.loads(caller.call_me({"reason": REASON}, session_id=RUNNER))
    assert store.get(queued["call_id"]).origin.session_id == THREAD
    steered = json.loads(caller.call_me({"reason": REASON, "thread_id": "sess_x"}, session_id=RUNNER))
    assert steered["reason"] == "forbidden_argument"
    assert len(rows(store)) == 1


def test_plugin_identity_failure_never_falls_back_to_interactive(store, svc, settings, clock):
    def broken():
        raise RuntimeError("synthetic identity failure")

    caller = _plugin(store, settings, clock, cron=broken)
    assert json.loads(caller.call_me({"reason": REASON}, session_id="sess_interactive"))["reason"] == \
        "identity_lookup_failed"
    cron_surface = _plugin(store, settings, clock, cron=None, surface="cron")
    assert json.loads(cron_surface.call_me({"reason": REASON}, session_id="sess_interactive"))["reason"] == \
        "identity_missing"
    assert rows(store) == []


def test_plugin_interactive_calls_are_unchanged_and_write_no_cron_decision(store, settings, clock):
    caller = _plugin(store, settings, clock, cron=None)
    result = json.loads(caller.call_me({"reason": REASON}, session_id="sess_interactive"))
    assert store.get(result["call_id"]).cron_execution_id is None
    assert rows(store, "cron_executions") == []


def test_unrouted_job_does_not_create_calls(store, settings, clock):
    """Ordinary reminders/notifications stay separate: an unrouted job creates no call row."""
    caller = _plugin(store, settings, clock, cron=execution("exec_reminder", job="job-daily-reminder"))
    assert json.loads(caller.call_me({"reason": REASON}, session_id=RUNNER))["reason"] == "route_missing"
    assert rows(store) == []


# ── controller integration (loopback phone) ──────────────────────────────────────────────────────────

FRAME = 1920


def _clip(name: str) -> bytes:
    raw = f"CLIP:{name}".encode()
    return raw + b"\x00" * (FRAME - len(raw))


PACK = PromptPack({name: _clip(name) for name in PromptPack.REQUIRED}, rate=48000)


class NoBridge:
    def __init__(self) -> None:
        self.submissions: list[dict[str, Any]] = []

    async def submit(self, **kw: Any) -> Any:
        self.submissions.append(kw)
        raise AssertionError("no owner submission is expected in these scenarios")


def _controller(store, settings, clock, script, sink, *, transport=None):
    short = dataclasses.replace(settings, limits=Limits(ring_timeout_s=0.3, max_call_s=5, reply_timeout_s=2))
    verifier = MentalMathVerifier(load_auth_engine(parse_auth_settings(short.auth_config, transport=short.transport),
                                                   {"MATRIX_CALLER_AUTH_RULE": "(a * 7 + 3) % 10000"}.get))
    bridge = NoBridge()
    controller = CallController(
        store=store, settings=short, verifier=verifier, transport=transport or LoopbackTransport(script), prompts=PACK,
        digit_recognizer_factory=None, stt_factory=None, synth=None, info=None, bridge=bridge, clock=clock,
        frame_pacing_s=0.0, post_auth_guard_s=0.0, poll_s=0.01, notice_sink=sink)
    return controller, bridge


async def _answer(p):
    await p.answer()
    await asyncio.sleep(1)


async def _decline(p):
    await p.decline()


async def _ignore(p):
    await asyncio.sleep(5)


@pytest.mark.parametrize(("script", "status"), [(_decline, "declined"), (_ignore, "missed"),
                                                (_answer, "auth_failed")])
async def test_controller_outcome_gives_one_notice_no_owner_turn_no_redial(store, settings, script, status):
    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    sink = RecordingSink()
    controller, bridge = _controller(store, settings, clock, script, sink)
    await controller.start()  # before queueing: a restart aborts scheduled calls queued earlier
    call_id = ask(svc)["call_id"]
    assert await asyncio.wait_for(controller.run_once(), 10) == call_id
    assert store.get(call_id).status == status
    assert bridge.submissions == []  # no model turn, no cron result passed to the owner
    assert len(sink.notices) == 1 and sink.notices[0].text == MISSED_CALL_NOTICE
    assert await controller.run_once() is None  # no redial or second notice
    assert len(controller.transport.placed) == 1 and len(sink.notices) == 1


async def test_controller_error_gives_one_notice(store, settings):
    class Broken:
        is_loopback = True
        placed: list[str] = []

        async def place_call(self, user_id):
            raise ConnectionError("synthetic transport failure")

    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    sink = RecordingSink()
    controller, _ = _controller(store, settings, clock, None, sink, transport=Broken())
    await controller.start()
    call_id = ask(svc)["call_id"]
    await controller.run_once()
    assert store.get(call_id).status == "failed" and len(sink.notices) == 1


async def test_controller_rechecks_quiet_hours_at_dial_time(store):
    clock = RealClock(datetime(2026, 11, 23, 21, 59, 30, tzinfo=NY).timestamp())
    s = make_settings(QUIET)
    svc = ScheduledCalls(store, s, clock=clock)
    svc.approve(JOB)
    sink = RecordingSink()
    controller, bridge = _controller(store, s, clock, _answer, sink)
    await controller.start()
    call_id = ask(svc)["call_id"]
    clock.offset = 60.0  # the controller was busy until quiet hours began
    assert await controller.run_once() == call_id
    rec = store.get(call_id)
    assert rec.status == "cancelled" and rec.detail == "scheduled:quiet_hours"
    assert controller.transport.placed == [] and bridge.submissions == []
    assert len(sink.notices) == 1
    await controller.run_once()
    assert len(sink.notices) == 1


async def test_controller_refuses_route_that_changed_after_queueing(store, settings):
    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    changed = dataclasses.replace(settings, cron_routes={JOB: dataclasses.replace(
        settings.cron_routes[JOB], recipient="other")})
    sink = RecordingSink()
    controller, _ = _controller(store, changed, clock, _answer, sink)
    await controller.start()
    call_id = ask(svc)["call_id"]
    await controller.run_once()
    rec = store.get(call_id)
    assert rec.status == "cancelled" and rec.detail == "scheduled:route_fingerprint_mismatch"
    assert controller.transport.placed == [] and sink.notices == []


async def test_controller_restart_aborts_scheduled_call_and_notices_once(store, settings):
    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock())
    store.transition(call_id, "ringing", now=clock())  # first controller died mid-ring
    sink = RecordingSink()
    controller, _ = _controller(CallStore(store.path), settings, clock, _answer, sink)
    assert await controller.start() == [call_id]
    assert store.get(call_id).status == "aborted_restart" and len(sink.notices) == 1
    assert await controller.run_once() is None
    assert controller.transport.placed == [] and len(sink.notices) == 1


# ── review fixes: notice volume, revocation, kill switch, timeouts, identity, schema upgrade ────────────────


async def test_notice_volume_is_one_per_route_window_across_executions(store):
    clock = Clock(NIGHT)
    svc = ScheduledCalls(store, make_settings(QUIET), clock=clock)  # window_s 3600; 03:00-04:00 is all quiet
    svc.approve(JOB)
    for n in range(5):
        assert ask(svc, f"exec_quiet_{n}")["reason"] == "quiet_hours"
        clock.now += 60
    states = [store.scheduled_execution(f"exec_quiet_{n}").notice_state for n in range(5)]
    assert states == ["pending", "none", "none", "none", "none"]
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    # The notice was claimed at NIGHT + 300 and the window runs from that claim (notice_at), so a new window opens
    # after NIGHT + 300 + 3600 (still quiet hours): exactly one more.
    clock.now = NIGHT + 300 + 3600 + 60
    assert ask(svc, "exec_quiet_next")["reason"] == "quiet_hours"
    assert ask(svc, "exec_quiet_next_2")["reason"] == "quiet_hours"
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    assert len(sink.notices) == 2 and rows(store) == []


async def test_call_outcome_notice_obeys_the_route_window_too(store, svc, clock):
    first = ask(svc, "exec_a")["call_id"]
    store.claim_next(now=clock.now)
    store.transition(first, "declined", now=clock.now)
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    clock.now += 60
    second = ask(svc, "exec_b")["call_id"]
    store.claim_next(now=clock.now)
    store.transition(second, "declined", now=clock.now)
    assert await svc.deliver_notices(sink) == 0  # same route, same window: no second notice
    assert store.scheduled_execution("exec_b").notice_state == "none"
    assert store.get(second).fallback_sent is False and len(sink.notices) == 1


def test_rate_limit_is_reported_before_quiet_hours(store):
    clock = Clock(NOON)
    svc = ScheduledCalls(store, make_settings({**QUIET, "max_calls": 1, "window_s": 86400}), clock=clock)
    svc.approve(JOB)
    assert ask(svc, "exec_day")["status"] == "queued"
    clock.now = NIGHT  # 15 h later: inside quiet hours and inside the same 24 h window
    assert ask(svc, "exec_night")["reason"] == "route_rate_limited"
    assert store.scheduled_execution("exec_night").notice_state == "suppressed"


def test_reset_compaction_tip_cannot_be_repinned_and_reapproved(store, svc):
    store.record_compaction(old_session_id=THREAD, new_session_id="sess_thread_T2")
    store.revoke_thread(session_ids=["sess_thread_T2"], now=NOON)
    repinned = ScheduledCalls(store, make_settings({"session_id": "sess_thread_T2"}), clock=svc.clock)
    with pytest.raises(InvalidTransition, match="reset"):
        repinned.approve(JOB)
    assert ask(repinned)["reason"] == "route_thread_revoked"
    assert rows(store) == []


def test_reset_thread_cannot_be_reapproved_after_moving_away_and_back(store, svc):
    store.revoke_thread(session_ids=[THREAD], now=NOON)
    moved = ScheduledCalls(store, make_settings({"session_id": "sess_thread_B"}), clock=svc.clock)
    moved.approve(JOB)
    assert ask(moved, "exec_on_b")["status"] == "queued"
    back = ScheduledCalls(store, make_settings(), clock=svc.clock)  # pinned to the reset thread T again
    with pytest.raises(InvalidTransition, match="reset"):
        back.approve(JOB)
    assert store.cron_route_approval(JOB)["session_id"] == "sess_thread_B"  # the refused approval wrote nothing
    assert ask(back, "exec_on_t")["reason"] == "route_thread_revoked"
    assert len(rows(store)) == 1


def test_operator_revoke_is_an_immediate_kill_switch(store, svc, clock):
    queued = ask(svc, "exec_before")["call_id"]
    assert svc.revoke(JOB) is True
    assert svc.revoke(JOB) is False  # nothing live left to revoke
    assert ask(svc, "exec_after")["reason"] == "route_approval_revoked"
    assert svc.dial_gate(store.get(queued)) == ("route_approval_revoked", False)
    svc.approve(JOB)  # an operator revoke (unlike a thread reset) can be undone by approving again
    assert ask(svc, "exec_reapproved")["status"] == "queued"


async def test_operator_revoke_cancels_an_already_queued_call_at_dial_time(store, settings):
    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    sink = RecordingSink()
    controller, bridge = _controller(store, settings, clock, _answer, sink)
    await controller.start()
    call_id = ask(svc)["call_id"]
    svc.revoke(JOB)
    assert await controller.run_once() == call_id
    rec = store.get(call_id)
    assert rec.status == "cancelled" and rec.detail == "scheduled:route_approval_revoked"
    assert controller.transport.placed == [] and sink.notices == [] and bridge.submissions == []


class HangingSink:
    def __init__(self) -> None:
        self.calls = 0

    async def deliver(self, notice: Any) -> None:
        self.calls += 1
        await asyncio.Event().wait()  # never returns


async def test_hanging_notice_sink_times_out_and_is_never_retried(store, settings, clock):
    svc = ScheduledCalls(store, settings, clock=clock, notice_timeout_s=0.05)
    svc.approve(JOB)
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock.now)
    store.transition(call_id, "missed", now=clock.now)
    sink = HangingSink()
    assert await asyncio.wait_for(svc.deliver_notices(sink), 5) == 0
    assert store.scheduled_execution("exec_0001").notice_state == "failed"
    assert await asyncio.wait_for(svc.deliver_notices(sink), 5) == 0
    assert sink.calls == 1
    assert ScheduledCalls(store, settings).notice_timeout_s == 10.0  # bounded by default


async def test_hanging_notice_sink_does_not_stall_the_call_queue(store, settings):
    clock = RealClock(NOON)
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    call_id = ask(svc)["call_id"]
    store.claim_next(now=clock())
    store.transition(call_id, "declined", now=clock())  # its one notice is due when the controller starts
    interactive = store.create_call(Origin("sess_other", "", "matrix"), recipient="primary", reason="interactive",
                                    now=clock())
    sink = HangingSink()
    controller, _ = _controller(store, settings, clock, _decline, sink)
    controller.scheduled.notice_timeout_s = 0.05
    await asyncio.wait_for(controller.start(), 5)
    assert sink.calls == 1 and store.scheduled_execution("exec_0001").notice_state == "failed"
    assert await asyncio.wait_for(controller.run_once(), 10) == interactive.call_id
    assert controller.transport.placed == ["@qa:matrix.test"] and sink.calls == 1


def test_missing_runner_identity_refuses(store, svc, settings, clock):
    result = svc.request(execution("exec_no_runner"), {"reason": REASON}, reason=REASON)
    assert result["reason"] == "identity_runner_missing" and "call_id" not in result
    again = ask(svc, "exec_no_runner")  # a later replay with a runner keeps the first decision
    assert again["reason"] == "identity_runner_missing" and again["duplicate"] is True
    caller = _plugin(store, settings, clock, cron=execution("exec_plugin_no_runner"))
    assert json.loads(caller.call_me({"reason": REASON}))["reason"] == "identity_runner_missing"
    assert rows(store) == []


def test_unknown_stored_decision_maps_to_decision_unknown(store, svc):
    db = sqlite3.connect(store.path)
    try:
        db.execute("INSERT INTO cron_executions (execution_id, job_id, outcome, reason_code, call_id, notice_state,"
                   " created_at, updated_at) VALUES ('exec_odd', ?, 'refused', 'from_a_future_version', NULL,"
                   " 'none', 0, 0)", (JOB,))
        db.commit()
    finally:
        db.close()
    result = ask(svc, "exec_odd")
    assert result["reason"] == "decision_unknown" and result["duplicate"] is True
    assert rows(store) == []


@pytest.mark.parametrize("legacy_first", [True, False])
def test_config_case_fold_collision_is_order_independent(legacy_first):
    raw = _raw()
    calling = raw["cron_routes"][JOB]
    legacy = {"session_id": THREAD, "recipient": "primary"}
    raw["cron_routes"] = {JOB.upper(): legacy, JOB: calling} if legacy_first else {JOB: calling, JOB.upper(): legacy}
    with pytest.raises(ConfigError, match="ambiguous"):
        load_settings(raw)


def test_config_allows_colliding_entries_that_never_call():
    raw = _raw()
    raw["cron_routes"] = {"job-x": {"session_id": "s", "recipient": "primary"},
                          "JOB-X": {"session_id": "s", "recipient": "primary"}}
    assert set(load_settings(raw).cron_routes) == {"job-x", "JOB-X"}


@pytest.mark.parametrize("change", [
    {"origin": Origin("sess_elsewhere", ROUTE_KEY, "cron-route")},
    {"origin": Origin(THREAD, "agent:main:matrix:group:!other:example.invalid", "cron-route")},
    {"recipient": "other"},
])
def test_dial_gate_refuses_call_that_no_longer_matches_the_route(store, svc, clock, change):
    queued = store.get(ask(svc)["call_id"])
    moved = dataclasses.replace(queued, **change)  # route + approval still match; the call itself does not
    assert not isinstance(svc.check_route(JOB), str)
    assert svc.dial_gate(moved) == ("route_approval_stale", False)
    assert svc.cancel_at_dial(moved, "route_approval_stale", False)
    assert store.get(queued.call_id).status == "cancelled"
    assert store.scheduled_execution("exec_0001").notice_state == "suppressed"


def test_dial_gate_ignores_interactive_calls(store, svc, clock):
    rec = CallRecord(call_id="call_interactive", status="dialing", recipient="primary", reason=REASON,
                     origin=Origin("sess_other", "", "matrix"))
    assert svc.dial_gate(rec) is None


def test_execution_conflict_with_a_legacy_call_row(store, svc, clock):
    legacy = store.create_call(Origin(THREAD, "", "cron-route"), recipient="primary", reason=REASON, now=clock.now,
                               cron_job_id=JOB, cron_execution_id="exec_legacy")
    result = ask(svc, "exec_legacy")
    assert result["reason"] == "execution_conflict" and "call_id" not in result
    assert store.scheduled_execution("exec_legacy").notice_state == "none"
    assert [r["call_id"] for r in rows(store)] == [legacy.call_id]


#: DDL of the base commit (77e8474) before scheduled calls existed.
_OLD_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  call_id TEXT PRIMARY KEY, status TEXT NOT NULL, recipient TEXT NOT NULL, reason TEXT NOT NULL,
  reason_hash TEXT NOT NULL, origin_session_id TEXT NOT NULL, origin_route_key TEXT NOT NULL,
  origin_platform TEXT NOT NULL, cron_job_id TEXT, cron_execution_id TEXT UNIQUE,
  result_summary TEXT, opening_message TEXT, detail TEXT, fallback_sent INTEGER NOT NULL DEFAULT 0,
  owner_session_id TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL, ended_at REAL);
CREATE INDEX IF NOT EXISTS calls_status ON calls(status);
CREATE TABLE IF NOT EXISTS owner_trial_approvals (
  trial_id TEXT PRIMARY KEY, recipient TEXT NOT NULL, approved_at REAL NOT NULL,
  expires_at REAL NOT NULL, call_id TEXT UNIQUE, claimed_at REAL);
CREATE TABLE IF NOT EXISTS lineage (old_session_id TEXT PRIMARY KEY, new_session_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS lease (id INTEGER PRIMARY KEY CHECK (id = 1), heartbeat_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS utterances (
  utterance_id TEXT PRIMARY KEY, call_id TEXT NOT NULL, seq INTEGER NOT NULL, text TEXT NOT NULL,
  state TEXT NOT NULL, created_at REAL NOT NULL, UNIQUE(call_id, seq));
CREATE TABLE IF NOT EXISTS voice_admissions (
  submission_id TEXT PRIMARY KEY, call_id TEXT NOT NULL, session_id TEXT NOT NULL, route_key TEXT NOT NULL,
  state TEXT NOT NULL, created_at REAL NOT NULL, parent TEXT, admission_id TEXT, owner_session_id TEXT);
CREATE INDEX IF NOT EXISTS voice_admissions_pending ON voice_admissions(state);
CREATE TABLE IF NOT EXISTS replies (
  id INTEGER PRIMARY KEY AUTOINCREMENT, call_id TEXT NOT NULL, utterance_id TEXT NOT NULL,
  generated TEXT NOT NULL, heard TEXT NOT NULL, interrupted INTEGER NOT NULL, withheld INTEGER NOT NULL,
  created_at REAL NOT NULL);
"""


def test_old_schema_database_upgrades_and_schedules(tmp_path, settings, clock):
    path = tmp_path / "data" / "calls.db"
    path.parent.mkdir(mode=0o700)
    db = sqlite3.connect(path)
    try:
        db.executescript(_OLD_SCHEMA)
        db.execute("INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
                   " origin_route_key, origin_platform, created_at, updated_at, ended_at) VALUES"
                   " ('call_old', 'completed', 'primary', 'r', 'h', 'sess_old', '', 'matrix', 1, 1, 1)")
        db.commit()
    finally:
        db.close()
    store = CallStore(path)
    tables = {r["name"] for r in rows(store, "sqlite_master") if r["type"] == "table"}
    assert {"cron_executions", "cron_route_approvals", "revoked_sessions"} <= tables
    svc = ScheduledCalls(store, settings, clock=clock)
    svc.approve(JOB)
    call_id = ask(svc)["call_id"]
    assert store.get(call_id).origin.session_id == THREAD and store.get("call_old").status == "completed"
    assert store.revoke_thread(session_ids=[THREAD], now=clock.now) == [call_id]
    assert ask(svc, "exec_0002")["reason"] == "route_thread_revoked"


@pytest.mark.parametrize(("surface", "queued"), [("matrix", True), ("cli", False), ("", False)])
def test_plugin_none_identity_on_non_cron_surface_takes_the_interactive_path(store, settings, clock, surface,
                                                                             queued):
    """Documents the integration hazard in docs/SCHEDULER.md: only the ``cron`` surface refuses a None identity."""
    caller = _plugin(store, settings, clock, cron=None, surface=surface)
    result = json.loads(caller.call_me({"reason": REASON}, session_id="sess_interactive"))
    assert ("call_id" in result) is queued
    if queued:
        assert store.get(result["call_id"]).origin.platform == "matrix"
    else:
        assert "approved conversation platform" in result["error"]
    assert rows(store, "cron_executions") == []


# ── round-2 review fixes: notice window from notice time, lineage-wide revocation, upgrade, bounded pass ──────


async def test_two_restart_aborted_calls_far_apart_in_creation_get_one_notice(store, svc, clock):
    """Reviewer reproduction (a): queued at t=0 and t=3700 (window 3600), controller down, both aborted at
    t=8000. Creation times are a window apart, but both notices would be sent now, so only one is."""
    first = ask(svc, "exec_t0")["call_id"]
    clock.now = NOON + 3700
    second = ask(svc, "exec_t3700")["call_id"]
    assert sorted(store.recover_after_restart(now=NOON + 8000)) == sorted([first, second])
    clock.now = NOON + 8000
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    assert [store.scheduled_execution(e).notice_state for e in ("exec_t0", "exec_t3700")] == ["sent", "none"]
    assert len(sink.notices) == 1 and store.get(second).fallback_sent is False


async def test_refusal_right_after_a_sent_notice_waits_for_notice_at_plus_window(store):
    """Reviewer reproduction (b): restart-aborted call, notice sent at t=3500; a quiet-hours refusal at t=3601 gets
    no second notice; only after notice_at + window_s does a refusal earn one again."""
    t0 = datetime(2026, 11, 23, 21, 0, tzinfo=NY).timestamp()  # 21:00, just before quiet hours (22:00-07:00)
    clock = Clock(t0)
    svc = ScheduledCalls(store, make_settings(QUIET), clock=clock)  # window_s 3600
    svc.approve(JOB)
    call_id = ask(svc, "exec_call")["call_id"]
    assert store.recover_after_restart(now=t0 + 3500) == [call_id]
    clock.now = t0 + 3500
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    for n, offset in enumerate((3601, 3500 + 3600 - 1)):  # 22:00:01 and just before notice_at + window
        clock.now = t0 + offset
        assert ask(svc, f"exec_quiet_{n}")["reason"] == "quiet_hours"
        assert store.scheduled_execution(f"exec_quiet_{n}").notice_state == "none"
        assert await svc.deliver_notices(sink) == 0
    clock.now = t0 + 3500 + 3600 + 1
    assert ask(svc, "exec_quiet_later")["reason"] == "quiet_hours"
    assert store.scheduled_execution("exec_quiet_later").notice_state == "pending"
    assert await svc.deliver_notices(sink) == 1
    assert len(sink.notices) == 2


async def test_burst_of_due_notices_without_a_sink_yields_one_notice_when_a_sink_appears(store):
    """(c) While no sink exists notices stay due; a pending row holds the route's notice across windows, and when
    several rows are pending (e.g. left by an older version) the oldest is claimed and the rest settle as none."""
    clock = Clock(NIGHT)
    svc = ScheduledCalls(store, make_settings(QUIET), clock=clock)
    svc.approve(JOB)
    for n, offset in enumerate((0, 1800, 3700, 7400)):  # spans more than two windows, all in quiet hours
        clock.now = NIGHT + offset
        assert ask(svc, f"exec_burst_{n}")["reason"] == "quiet_hours"
        assert await svc.deliver_notices(None) == 0
    assert [store.scheduled_execution(f"exec_burst_{n}").notice_state for n in range(4)] == \
        ["pending", "none", "none", "none"]
    db = sqlite3.connect(store.path)
    try:  # the pre-fix decision rule could leave several pending rows for one route
        db.execute("UPDATE cron_executions SET notice_state = 'pending' WHERE job_id = ?", (JOB,))
        db.commit()
    finally:
        db.close()
    clock.now = NIGHT + 7500
    sink = RecordingSink()
    assert await svc.deliver_notices(sink) == 1
    assert await svc.deliver_notices(sink) == 0
    assert [store.scheduled_execution(f"exec_burst_{n}").notice_state for n in range(4)] == \
        ["sent", "none", "none", "none"]
    assert len(sink.notices) == 1


def test_revocation_covers_every_session_in_the_lineage_chain(store, clock):
    """Reviewer reproduction: reset S, then lineage X->S and S->N; approving onto X is refused."""
    store.revoke_thread(session_ids=["sess_S"], now=clock.now)
    store.record_compaction(old_session_id="sess_X", new_session_id="sess_S")
    store.record_compaction(old_session_id="sess_S", new_session_id="sess_N")
    assert store.sessions_revoked("sess_N")  # revocation carried forward to the successor of a revoked session
    assert not store.sessions_revoked("sess_X")  # a predecessor is not revoked itself, only its chain is checked
    svc = ScheduledCalls(store, make_settings({"session_id": "sess_X"}), clock=clock)
    with pytest.raises(InvalidTransition, match="reset"):
        svc.approve(JOB)
    assert store.cron_route_approval(JOB) is None
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"
    assert ask(svc)["reason"] == "route_thread_revoked" and rows(store) == []


def test_revoked_session_in_the_middle_of_the_chain_is_refused(store, clock):
    """Only the middle of X->S->N is revoked (lineage written directly, so no carry-forward): still refused."""
    db = sqlite3.connect(store.path)
    try:
        db.execute("INSERT INTO revoked_sessions (session_id, revoked_at) VALUES ('sess_S', 0)")
        db.executemany("INSERT INTO lineage (old_session_id, new_session_id) VALUES (?, ?)",
                       [("sess_X", "sess_S"), ("sess_S", "sess_N")])
        db.commit()
    finally:
        db.close()
    assert not store.sessions_revoked("sess_X", "sess_N")  # the endpoints alone would pass
    svc = ScheduledCalls(store, make_settings({"session_id": "sess_X"}), clock=clock)
    with pytest.raises(InvalidTransition, match="reset"):
        svc.approve(JOB)
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"


#: DDL of 36b66ef/7a8aff3-era cron tables: cron_executions without notice_at, and no revoked_sessions yet.
_R1_SCHEMA = _OLD_SCHEMA + """
CREATE TABLE IF NOT EXISTS cron_executions (
  execution_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, outcome TEXT NOT NULL, reason_code TEXT NOT NULL,
  call_id TEXT UNIQUE, notice_state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS cron_executions_notice ON cron_executions(notice_state);
CREATE TABLE IF NOT EXISTS cron_route_approvals (
  job_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, session_id TEXT NOT NULL, approved_at REAL NOT NULL,
  revoked_at REAL, revoked_reason TEXT);
"""


def test_upgrade_backfills_revoked_sessions_and_notice_at(tmp_path, clock):
    path = tmp_path / "data" / "calls.db"
    path.parent.mkdir(mode=0o700)
    db = sqlite3.connect(path)
    try:
        db.executescript(_R1_SCHEMA)
        db.executemany("INSERT INTO cron_route_approvals (job_id, fingerprint, session_id, approved_at, revoked_at,"
                       " revoked_reason) VALUES (?, ?, ?, 1, 2, ?)",
                       [("job-old", "0" * 64, THREAD, "thread_reset"),
                        ("job-op", "0" * 64, "sess_operator_revoked", "operator")])
        db.execute("INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
                   " origin_route_key, origin_platform, created_at, updated_at, ended_at) VALUES"
                   " ('call_old', 'thread_revoked', 'primary', 'r', 'h', 'sess_thread_C', '', 'matrix', 1, 3, 3)")
        db.execute("INSERT INTO cron_executions (execution_id, job_id, outcome, reason_code, call_id, notice_state,"
                   " created_at, updated_at) VALUES ('exec_old', 'job-old', 'refused', 'quiet_hours', NULL, 'sent',"
                   " 1, 5)")
        db.commit()
    finally:
        db.close()
    store = CallStore(path)
    CallStore(path)  # a second start is a no-op
    # Only reset route approvals are backfilled. A thread_revoked call's origin is not: the call may have been
    # revoked because only its owner session was reset (round 3).
    assert [r["session_id"] for r in rows(store, "revoked_sessions")] == [THREAD]
    assert [r["notice_at"] for r in rows(store, "cron_executions")] == [5]
    svc = ScheduledCalls(store, make_settings({"session_id": THREAD}), clock=clock)
    with pytest.raises(InvalidTransition, match="reset"):
        svc.approve(JOB)
    assert ask(svc, f"exec_{THREAD}")["reason"] == "route_thread_revoked"
    assert [r["call_id"] for r in rows(store)] == ["call_old"]
    assert rows(store, "pragma_user_version")[0][0] == SCHEMA_VERSION


class SlowSink(RecordingSink):
    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self.delay_s = delay_s

    async def deliver(self, notice: Any) -> None:
        await asyncio.sleep(self.delay_s)
        self.notices.append(notice)


def _multi_route_settings(jobs: list[str]):
    entry = {"session_id": THREAD, "route_key": ROUTE_KEY, "recipient": "primary", "call_enabled": True,
             "max_calls": 5, "window_s": 3600, **QUIET}
    raw = _raw(QUIET, extra_routes={job: dict(entry) for job in jobs})
    first = load_settings(copy.deepcopy(raw))
    for job, route in first.cron_routes.items():
        raw["cron_routes"][job]["approval"] = route_fingerprint(route, first.recipients[route.recipient])
    return load_settings(raw)


async def test_notice_pass_is_bounded_by_its_budget_and_leaves_the_rest_due(store):
    import inspect

    clock = Clock(NIGHT)
    jobs = [f"job-multi-{i}" for i in range(6)]  # separate routes, so each has its own due notice
    s = _multi_route_settings(jobs)
    svc = ScheduledCalls(store, s, clock=clock, notice_pass_budget_s=0.45)
    for i, job in enumerate(jobs):
        svc.approve(job)
        assert ask(svc, f"exec_multi_{i}", job=job)["reason"] == "quiet_hours"
    sink = SlowSink(0.3)
    first = await asyncio.wait_for(svc.deliver_notices(sink, limit=10), 5)
    assert 1 <= first <= 2  # claims start at ~0 s and ~0.3 s; none after the 0.45 s budget is spent
    states = [store.scheduled_execution(f"exec_multi_{i}").notice_state for i in range(6)]
    assert states.count("sent") == first and states.count("pending") == 6 - first  # not dropped
    total = first
    for _ in range(6):
        total += await asyncio.wait_for(svc.deliver_notices(sink, limit=10), 5)
    assert total == 6 and len({n.notice_id for n in sink.notices}) == 6
    assert ScheduledCalls(store, s).notice_pass_budget_s == 15.0
    assert inspect.signature(ScheduledCalls.deliver_notices).parameters["limit"].default == 5


def test_route_whose_job_id_differs_from_its_key_is_ambiguous(store, settings, clock):
    """Defense in depth: load_settings keys routes by their job_id, but code-built Settings might not."""
    odd = dataclasses.replace(settings, cron_routes={
        JOB: dataclasses.replace(settings.cron_routes[JOB], job_id="job-elsewhere")})
    svc = ScheduledCalls(store, odd, clock=clock)
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_ambiguous"
    assert ask(svc)["reason"] == "route_ambiguous" and rows(store) == []


# ── round-3 review fixes: order-independent revocation, one-time backfill, NULL notice_at, fail-closed lineage ──

_OUT_OF_ORDER_STEPS = {
    "lineage_z_w": lambda s: s.record_compaction(old_session_id="sess_Z", new_session_id="sess_W"),
    "reset_y": lambda s: s.revoke_thread(session_ids=["sess_Y"], now=NOON),
    "lineage_y_z": lambda s: s.record_compaction(old_session_id="sess_Y", new_session_id="sess_Z"),
}


@pytest.mark.parametrize("order", [
    ("lineage_z_w", "reset_y", "lineage_y_z"),  # the reviewer's exact sequence
    ("lineage_y_z", "reset_y", "lineage_z_w"),  # reverse order
    ("reset_y", "lineage_y_z", "lineage_z_w"),
    ("reset_y", "lineage_z_w", "lineage_y_z"),
    ("lineage_z_w", "lineage_y_z", "reset_y"),
    ("lineage_y_z", "lineage_z_w", "reset_y"),
])
def test_revocation_is_independent_of_lineage_write_order(store, clock, order):
    for step in order:
        _OUT_OF_ORDER_STEPS[step](store)
    assert store.sessions_revoked("sess_Z") and store.sessions_revoked("sess_W")  # carry-forward reaches heirs
    for pinned in ("sess_W", "sess_Z"):
        svc = ScheduledCalls(store, make_settings({"session_id": pinned}), clock=clock)
        with pytest.raises(InvalidTransition, match="reset"):
            svc.approve(JOB)
        assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"
    assert store.cron_route_approval(JOB) is None and rows(store) == []


def test_alias_closure_is_checked_in_both_directions_without_carry_forward(store, clock):
    """Lineage Y->Z->W written directly (no carry-forward) and only W revoked: a route pinned to the predecessor Y is
    refused through the two-way closure; an unconnected session is not."""
    db = sqlite3.connect(store.path)
    try:
        db.execute("INSERT INTO revoked_sessions (session_id, revoked_at) VALUES ('sess_W', 0)")
        db.executemany("INSERT INTO lineage (old_session_id, new_session_id) VALUES (?, ?)",
                       [("sess_Y", "sess_Z"), ("sess_Z", "sess_W")])
        db.commit()
    finally:
        db.close()
    assert store.aliases_revoked("sess_Y") and not store.aliases_revoked("sess_unconnected")
    svc = ScheduledCalls(store, make_settings({"session_id": "sess_Y"}), clock=clock)
    with pytest.raises(InvalidTransition, match="reset"):
        svc.approve(JOB)
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"
    fine = ScheduledCalls(store, make_settings({"session_id": "sess_unconnected"}), clock=clock)
    fine.approve(JOB)
    assert ask(fine)["status"] == "queued"


def test_rewriting_a_lineage_edge_does_not_lift_a_revocation(store, clock):
    """Final-gate review: route approved on X, then Y reset, X->Y recorded, then X->V replaces the X->Y edge. The
    replaced edge must not drop Y's revocation out of X's closure; nothing queues for the route."""
    svc = ScheduledCalls(store, make_settings({"session_id": "sess_X"}), clock=clock)
    svc.approve(JOB)
    store.revoke_thread(session_ids=["sess_Y"], now=clock())
    store.record_compaction(old_session_id="sess_X", new_session_id="sess_Y")
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"
    store.record_compaction(old_session_id="sess_X", new_session_id="sess_V")  # INSERT OR REPLACE of X's edge
    # Refused through the closure over current + replaced edges; the predecessor X is not revoked itself, and
    # nothing is carried forward from an unrevoked X.
    assert store.aliases_revoked("sess_X") and store.aliases_revoked("sess_V")
    assert not store.sessions_revoked("sess_X") and not store.sessions_revoked("sess_V")
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_thread_revoked"
    on_v = ScheduledCalls(store, make_settings({"session_id": "sess_V"}), clock=clock)
    with pytest.raises(InvalidTransition, match="reset"):
        on_v.approve(JOB)
    assert ask(svc)["reason"] == "route_thread_revoked"
    assert rows(store) == []
    # An unrelated edge rewrite with no revoked alias revokes nothing.
    store.record_compaction(old_session_id="sess_A", new_session_id="sess_B")
    store.record_compaction(old_session_id="sess_A", new_session_id="sess_C")
    assert not any(store.aliases_revoked(s) for s in ("sess_A", "sess_B", "sess_C"))


def test_rewriting_an_edge_keeps_the_old_successor_side_revoked(store):
    """Review of 220f3aa: raw/legacy lineage W->X2->Y2 with only W revoked; rewriting X2's edge to V2 must keep the
    old successor Y2 refused too. The replaced raw edge X2->Y2 is archived in lineage_history before the REPLACE,
    so Y2's closure still reaches W. Nothing is revoked durably backwards (operator run, 2026-11-27)."""
    db = sqlite3.connect(store.path)
    try:
        db.execute("INSERT INTO revoked_sessions (session_id, revoked_at) VALUES ('sess_W', 0)")
        db.executemany("INSERT INTO lineage (old_session_id, new_session_id) VALUES (?, ?)",
                       [("sess_W", "sess_X2"), ("sess_X2", "sess_Y2")])
        db.commit()
    finally:
        db.close()
    store.record_compaction(old_session_id="sess_X2", new_session_id="sess_V2")
    assert all(store.aliases_revoked(s) for s in ("sess_X2", "sess_V2", "sess_Y2"))
    assert not store.sessions_revoked("sess_X2", "sess_V2", "sess_Y2")  # only W is revoked durably


def test_edge_rewrite_never_revokes_a_predecessor_durably(store):
    """Operator run 2026-11-27 (9d70da7 regression): revocation propagates forward to successors only. Reset S,
    then X->S and S->N: N is revoked durably (carry-forward), X is only refused through the closure."""
    store.revoke_thread(session_ids=["sess_S"], now=1.0)
    store.record_compaction(old_session_id="sess_X", new_session_id="sess_S")
    store.record_compaction(old_session_id="sess_S", new_session_id="sess_N")
    store.record_compaction(old_session_id="sess_N", new_session_id="sess_N2")  # further forward: also durable
    assert store.sessions_revoked("sess_N") and store.sessions_revoked("sess_N2")
    assert not store.sessions_revoked("sess_X")
    assert store.aliases_revoked("sess_X")
    store.record_compaction(old_session_id="sess_X", new_session_id="sess_X_alt")  # rewrite X's edge
    assert not store.sessions_revoked("sess_X") and not store.sessions_revoked("sess_X_alt")
    assert store.aliases_revoked("sess_X") and store.aliases_revoked("sess_X_alt")  # still refused


def test_store_refuses_to_open_below_the_sqlite_floor(tmp_path, monkeypatch):
    """Below 3.34 the lineage CTEs fail and hooks would silently drop lineage/revocations: refuse to open instead."""
    import matrix_caller.store as store_mod

    monkeypatch.setattr(store_mod.sqlite3, "sqlite_version_info", (3, 33, 0))
    with pytest.raises(RuntimeError, match="3.34"):
        CallStore(tmp_path / "old-sqlite.db")
    assert not (tmp_path / "old-sqlite.db").exists()


def test_edge_rewrite_pre_step_uses_no_having_without_group_by():
    """Review of 220f3aa: HAVING without GROUP BY needs SQLite >= 3.39, above the documented 3.34 floor."""
    import re
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "matrix_caller" / "store.py").read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in source.splitlines())
    assert not re.search(r"\bHAVING\b", code)


def test_backfill_runs_once_and_ignores_owner_only_revocations(store, clock):
    call = store.create_call(Origin("sess_origin_O", "", "matrix"), recipient="primary", reason="interactive",
                             now=clock.now)
    db = sqlite3.connect(store.path)
    try:  # the call is attached to an owner session; only that owner session is reset
        db.execute("UPDATE calls SET owner_session_id = 'sess_owner_P' WHERE call_id = ?", (call.call_id,))
        db.commit()
    finally:
        db.close()
    assert store.revoke_thread(session_ids=["sess_owner_P"], now=clock.now) == [call.call_id]
    assert store.get(call.call_id).status == "thread_revoked"
    db = sqlite3.connect(store.path)
    try:  # a reset-revoked approval row with no revoked_sessions entry: a later start must not re-scan for it
        db.execute("INSERT INTO cron_route_approvals (job_id, fingerprint, session_id, approved_at, revoked_at,"
                   " revoked_reason) VALUES ('job-late', ?, 'sess_late', 1, 2, 'thread_reset')", ("0" * 64,))
        db.commit()
    finally:
        db.close()
    CallStore(store.path)
    CallStore(store.path)
    assert [r["session_id"] for r in rows(store, "revoked_sessions")] == ["sess_owner_P"]
    assert rows(store, "pragma_user_version")[0][0] == SCHEMA_VERSION
    svc = ScheduledCalls(store, make_settings({"session_id": "sess_origin_O"}), clock=clock)
    svc.approve(JOB)  # the call origin was never reset itself
    assert ask(svc)["status"] == "queued"


async def test_claimed_notice_with_null_notice_at_counts_from_updated_at(store):
    clock = Clock(NIGHT)
    svc = ScheduledCalls(store, make_settings(QUIET), clock=clock)  # window_s 3600
    svc.approve(JOB)
    db = sqlite3.connect(store.path)
    try:  # claimed by an older controller that does not stamp notice_at
        db.execute("INSERT INTO cron_executions (execution_id, job_id, outcome, reason_code, call_id, notice_state,"
                   " created_at, updated_at, notice_at) VALUES ('exec_old_controller', ?, 'refused', 'quiet_hours',"
                   " NULL, 'claimed', ?, ?, NULL)", (JOB, NIGHT - 100, NIGHT - 60))
        db.commit()
    finally:
        db.close()
    sink = RecordingSink()
    assert ask(svc, "exec_q1")["reason"] == "quiet_hours"
    assert store.scheduled_execution("exec_q1").notice_state == "none"
    assert await svc.deliver_notices(sink) == 0
    clock.now = NIGHT - 60 + 3600 + 1
    assert ask(svc, "exec_q2")["reason"] == "quiet_hours"
    assert store.scheduled_execution("exec_q2").notice_state == "pending"
    assert await svc.deliver_notices(sink) == 1


def _bad_lineage(store: CallStore, start: str, shape: str) -> None:
    if shape == "loop":
        store.record_compaction(old_session_id=start, new_session_id=f"{start}_next")
        store.record_compaction(old_session_id=f"{start}_next", new_session_id=start)
    else:  # exactly the hop limit: no tip within LINEAGE_MAX_HOPS
        names = [start] + [f"{start}_{i}" for i in range(1, LINEAGE_MAX_HOPS + 1)]
        for old, new in zip(names, names[1:], strict=False):
            store.record_compaction(old_session_id=old, new_session_id=new)


@pytest.mark.parametrize("shape", ["loop", "too_long"])
def test_runner_with_unresolvable_lineage_fails_closed(store, svc, shape):
    _bad_lineage(store, RUNNER, shape)
    assert store.resolve_session_strict(RUNNER) is None
    assert svc.check_route(JOB, runner_sessions={RUNNER}) == "route_binds_cron_session"
    assert ask(svc)["reason"] == "route_binds_cron_session" and rows(store) == []
    assert ask(svc, "exec_0002", runner="sess_unrelated_runner")["status"] == "queued"  # not unconditional


@pytest.mark.parametrize("shape", ["loop", "too_long"])
def test_approve_refuses_a_looping_or_over_limit_lineage(store, settings, clock, shape):
    _bad_lineage(store, THREAD, shape)
    svc = ScheduledCalls(store, settings, clock=clock)
    with pytest.raises(InvalidTransition, match="lineage"):
        svc.approve(JOB)
    assert store.cron_route_approval(JOB) is None
    assert ask(svc)["reason"] == "route_not_approved" and rows(store) == []


async def test_empty_budget_still_processes_one_notice_per_pass(store):
    clock = Clock(NIGHT)
    jobs = [f"job-multi-{i}" for i in range(3)]
    s = _multi_route_settings(jobs)
    svc = ScheduledCalls(store, s, clock=clock, notice_pass_budget_s=0.0)
    for i, job in enumerate(jobs):
        svc.approve(job)
        assert ask(svc, f"exec_multi_{i}", job=job)["reason"] == "quiet_hours"
    sink = RecordingSink()
    assert [await svc.deliver_notices(sink) for _ in range(4)] == [1, 1, 1, 0]
    assert len({n.notice_id for n in sink.notices}) == 3
