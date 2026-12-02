"""Scheduled (cron-originated) calls: explicit per-job opt-in on top of Hermes cron and the durable call queue.

There is no scheduler here. Hermes cron runs the job; if the job's agent calls ``call_me_matrix``, the plugin
asks :class:`ScheduledCalls` to turn that one *execution* into at most one queued call. The controller's existing
queue loop dials it and, through :meth:`ScheduledCalls.dial_gate` / :meth:`ScheduledCalls.deliver_notices`,
re-checks the route before dialing and sends at most one generic missed-call notice. No timers, sleeps or
polling of our own.

Fail-closed rules, each with a distinct scrubbed reason code (``REASONS``):
  * the cron identity is unknown, incomplete or its lookup raised -> refuse (never treated as interactive);
  * the model may not steer the call: any tool argument outside ``CRON_ARGS`` (thread/session/recipient...)
    refuses the execution instead of being ignored;
  * the route must exist for that exact job id, be ``call_enabled``, carry the operator fingerprint matching the
    current route + enrolled recipient, have a live (not reset/revoked) store approval for the same fingerprint
    and thread, resolve unambiguously, and never be the cron runner's own session;
  * bounds: calls per route per window, then optional per-route quiet hours (injected clock), then global queue
    depth; at most one generic missed-call notice per route per window across executions.
The first decision for an ``execution_id`` is durable (SQLite PK + unique call column); replays return it.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from .config import CronRoute, QuietHours, Recipient, Settings
from .eligible import bound_origin, recipient_identity
from .origin import OriginError
from .store import CallRecord, CallStore, Origin, ScheduledOutcome

logger = logging.getLogger(__name__)

__all__ = ["CRON_ARGS", "CRON_PLATFORM", "CRON_SURFACES", "MISSED_CALL_NOTICE", "REASONS", "CronExecution",
           "NoticeSink", "ScheduledCalls", "ScheduledNotice", "in_quiet_hours", "parse_execution",
           "route_fingerprint"]

#: The only tool arguments a cron-mode call may carry. Everything else (thread, session, recipient...) refuses.
CRON_ARGS = frozenset({"reason", "opening_message", "result_summary"})
#: Session surfaces that mean "this is a cron run" even if the execution lookup returns nothing.
CRON_SURFACES = frozenset({"cron"})
CRON_PLATFORM = "cron-route"
FINGERPRINT_VERSION = 2
#: Fixed text. It names no job, subject, result or recipient detail.
MISSED_CALL_NOTICE = ("Hermes tried to reach you by voice call for a scheduled job and the call did not take "
                      "place. The job's result is delivered here as usual.")

_RESULT_NOTE = "No call was placed for this run. The job result is delivered normally; do not retry the call."
#: reason code -> generic, scrubbed message for the model. No route, thread, recipient or job details.
REASONS: dict[str, str] = {
    "identity_lookup_failed": "could not determine whether this is a scheduled job; no call was queued",
    "identity_missing": "this scheduled run has no verifiable job identity; no call was queued",
    "identity_incomplete": "this scheduled job has no verifiable execution ID; no call was queued",
    "identity_runner_missing": "this scheduled run has no verifiable runner session; no call was queued",
    "forbidden_argument": "scheduled calls take no thread, session or recipient arguments; no call was queued",
    "owner_trial_active": "scheduled calls are disabled while an owner trial is installed",
    "route_missing": "this scheduled job is not approved to place calls; the operator must add it to cron_routes",
    "route_ambiguous": "this scheduled job's call route is ambiguous; no call was queued",
    "route_not_call_enabled": "this scheduled job's route is not enabled for calls",
    "route_recipient_not_enrolled": "this scheduled job's recipient is no longer enrolled; no call was queued",
    "route_config_unapproved": "this scheduled job's call route has no operator approval in its configuration",
    "route_fingerprint_mismatch": "this scheduled job's call route changed since it was approved",
    "route_not_approved": "this scheduled job's call route has not been approved by the operator",
    "route_approval_revoked": "this scheduled job's call route approval was withdrawn by the operator",
    "route_approval_stale": "this scheduled job's call route approval no longer matches its configuration",
    "route_thread_revoked": "the conversation pinned for this scheduled job was reset; the route must be re-approved",
    "route_ring_required": "this scheduled job's route must set ring: true to call from a direct message",
    "route_origin_invalid": "this scheduled job's route is not pinned to one enabled direct-message room",
    "route_binds_cron_session": "a scheduled call cannot be attached to the cron run's own session",
    "execution_conflict": "this scheduled run already has a call record; no second call was queued",
    "quiet_hours": "it is within this route's quiet hours; no call was placed",
    "route_rate_limited": "this route already placed its allowed scheduled calls for now",
    "queue_full": "too many calls are already waiting; no call was queued",
    "decision_unknown": "this scheduled run has an unrecognized earlier decision; no call was queued",
}
#: Refusals that still earn the single generic notice (the route itself is valid and trusted).
NOTICE_REFUSALS = frozenset({"quiet_hours", "queue_full"})

_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@/+=-]{0,127}", re.ASCII)


@dataclass(frozen=True)
class CronExecution:
    job_id: str
    execution_id: str
    session_id: str = ""


@dataclass(frozen=True)
class ScheduledNotice:
    """One generic missed-call notice for the route's pinned thread. ``notice_id`` is stable per execution."""

    notice_id: str
    recipient: str
    session_id: str
    route_key: str
    text: str = MISSED_CALL_NOTICE


class NoticeSink(Protocol):
    """Plain delivery of fixed text into the pinned thread. Must NOT start a model turn on the owner session
    (REVIEW.md: no owner submit after a miss/auth failure). The real Hermes API is an integration question."""

    async def deliver(self, notice: ScheduledNotice) -> None: ...


def _field(raw: Any, name: str) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name)
    return getattr(raw, name, None)


def parse_execution(raw: Any) -> CronExecution | None:
    """Strictly read the injected cron identity; ``None`` when anything required is missing or malformed."""
    job_id, execution_id, session_id = (_field(raw, n) for n in ("job_id", "execution_id", "session_id"))
    if not all(isinstance(v, str) and _IDENT.fullmatch(v) for v in (job_id, execution_id)):
        return None
    if session_id is not None and not isinstance(session_id, str):
        return None
    return CronExecution(job_id, execution_id, session_id or "")


def route_fingerprint(route: CronRoute, recipient: Recipient, *, target_room_id: str | None = None,
                      room_policy_fingerprint: str | None = None) -> str:
    """Operator approval token over everything that decides who is called and where the call attaches.

    Same-DM fields (``target_room_id``, ``room_policy_fingerprint``, the ``ring`` flag, and the owner master key in
    place of the pinned device) are part of the body only when present, so a legacy route differs from a ring route
    and from a route whose room policy or owner identity drifted."""
    quiet = route.quiet_hours
    body: dict[str, Any] = {
        "v": FINGERPRINT_VERSION, "job_id": route.job_id, "session_id": route.session_id,
        "route_key": route.route_key, "recipient": route.recipient,
        "recipient_identity": [recipient.matrix_user_id, recipient.room_id, recipient_identity(recipient),
                               recipient.rtc_mode],
        "max_calls": route.max_calls, "window_s": route.window_s,
        "quiet_hours": None if quiet is None else [quiet.start_minute, quiet.end_minute, quiet.timezone],
    }
    if target_room_id is not None:
        body["target_room_id"] = target_room_id
    if room_policy_fingerprint is not None:
        body["room_policy_fingerprint"] = room_policy_fingerprint
    if route.ring:
        body["ring"] = True
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def in_quiet_hours(quiet: QuietHours | None, now: float) -> bool:
    if quiet is None:
        return False
    local = datetime.fromtimestamp(now, ZoneInfo(quiet.timezone))
    minute = local.hour * 60 + local.minute
    if quiet.start_minute < quiet.end_minute:
        return quiet.start_minute <= minute < quiet.end_minute
    return minute >= quiet.start_minute or minute < quiet.end_minute  # wraps past midnight


def _tag(execution_id: str) -> str:
    return hashlib.sha256(execution_id.encode()).hexdigest()[:12]


def refusal(code: str, *, duplicate: bool = False) -> dict[str, Any]:
    return {"error": REASONS[code], "reason": code, "duplicate": duplicate, "note": _RESULT_NOTE}


@dataclass(frozen=True)
class _Resolved:
    route: CronRoute
    origin: Origin
    target_room_id: str | None = None
    room_policy_fingerprint: str | None = None


class ScheduledCalls:
    def __init__(self, store: CallStore, settings: Settings, *, clock: Callable[[], float] = time.time,
                 notice_timeout_s: float = 10.0, notice_pass_budget_s: float = 15.0) -> None:
        self.store = store
        self.settings = settings
        self.clock = clock
        self.notice_timeout_s = notice_timeout_s
        self.notice_pass_budget_s = notice_pass_budget_s

    # ── plugin side: one execution -> at most one queued call ────────────────────────────────────────

    def request(self, execution: Any, args: Mapping[str, Any], *, runner_session_id: str = "",
                reason: str, opening_message: str | None = None,
                result_summary: str | None = None) -> dict[str, Any]:
        """Never blocks on the call: one transaction, then return an opaque id or a refusal."""
        ident = parse_execution(execution)
        if ident is None:
            logger.warning("matrix-caller: scheduled call refused (identity_incomplete)")
            return refusal("identity_incomplete")
        now = self.clock()
        if set(args) - CRON_ARGS:
            # The model tried to choose a target. Refuse, and make that this execution's decision if none exists.
            self._refuse(ident, "forbidden_argument", now)
            return refusal("forbidden_argument")
        existing = self.store.scheduled_execution(ident.execution_id)
        if existing is not None:
            return self._result(existing)
        runner = {s for s in (runner_session_id, ident.session_id) if s}
        if not runner:
            # Without the runner session the "never bind the cron run's own session" check cannot be proven.
            return self._result(self._refuse(ident, "identity_runner_missing", now))
        resolved = self.check_route(ident.job_id, runner_sessions=runner)
        if isinstance(resolved, str):
            return self._result(self._refuse(ident, resolved, now))
        # Rate limit is checked before quiet hours, inside the store's one transaction.
        outcome = self.store.create_scheduled_call(
            execution_id=ident.execution_id, job_id=ident.job_id, origin=resolved.origin,
            recipient=resolved.route.recipient, reason=reason, now=now, max_calls=resolved.route.max_calls,
            window_s=resolved.route.window_s, max_queue_depth=self.settings.limits.max_scheduled_queue_depth,
            quiet=in_quiet_hours(resolved.route.quiet_hours, now), result_summary=result_summary,
            opening_message=opening_message, target_room_id=resolved.target_room_id,
            origin_room_id=resolved.target_room_id, room_policy_fingerprint=resolved.room_policy_fingerprint,
            direction="ring" if resolved.target_room_id is not None else "rendezvous",
            ring_settings=self.settings.ring if resolved.target_room_id is not None else None)
        logger.info("matrix-caller: scheduled execution %s -> %s", _tag(ident.execution_id), outcome.reason_code)
        return self._result(outcome)

    def _refuse(self, ident: CronExecution, code: str, now: float) -> ScheduledOutcome:
        route = self.settings.cron_routes.get(ident.job_id)
        outcome = self.store.record_scheduled_refusal(execution_id=ident.execution_id, job_id=ident.job_id,
                                                      reason_code=code, notice=code in NOTICE_REFUSALS, now=now,
                                                      window_s=route.window_s if route is not None else 0.0)
        logger.info("matrix-caller: scheduled execution %s refused (%s)", _tag(ident.execution_id), code)
        return outcome

    @staticmethod
    def _result(outcome: ScheduledOutcome) -> dict[str, Any]:
        if outcome.outcome == "queued" and outcome.call_id is not None:
            return {"call_id": outcome.call_id, "status": outcome.call_status, "duplicate": outcome.duplicate,
                    "note": "The call runs in the background; do not wait for it. The job result is still "
                            "delivered normally."}
        return refusal(outcome.reason_code if outcome.reason_code in REASONS else "decision_unknown",
                       duplicate=outcome.duplicate)

    # ── route validation (plugin and controller) ─────────────────────────────────────────────────────

    def check_route(self, job_id: str, *, runner_sessions: set[str] | frozenset[str] = frozenset()) -> _Resolved | str:
        settings = self.settings
        if settings.owner_trial_id is not None:
            return "owner_trial_active"
        route = settings.cron_routes.get(job_id)  # exact job id only
        if route is None:
            return "route_missing"
        if not route.call_enabled:
            return "route_not_call_enabled"  # legacy/notification-only entries need no pin; they never call
        # True ambiguity: this calling entry matches any other entry after case/whitespace folding (config.py
        # rejects this too), or it is not pinned to exactly one thread.
        folded = job_id.strip().casefold()
        if sum(1 for key in settings.cron_routes if key.strip().casefold() == folded) > 1:
            return "route_ambiguous"
        if route.job_id != job_id:
            # load_settings always sets these equal; code-built Settings (dataclasses.replace...) might not.
            return "route_ambiguous"
        if not route.route_key or not route.session_id:
            return "route_ambiguous"
        recipient = settings.recipients.get(route.recipient)
        if recipient is None:
            return "route_recipient_not_enrolled"
        bound: tuple[str, str] | None = None
        if self.settings.eligible_rooms:
            # Same-DM mode: a scheduled call is a durable ring into the one DM the route is pinned to.
            if not route.ring or not self.settings.ring.enabled:
                return "route_ring_required"
            try:
                bound = bound_origin(self.settings, route.route_key, "matrix", recipient)
            except OriginError:
                return "route_origin_invalid"
        elif route.ring:
            return "route_ring_required"
        if not route.approval:
            return "route_config_unapproved"
        fingerprint = route_fingerprint(route, recipient, target_room_id=bound[0] if bound else None,
                                        room_policy_fingerprint=bound[1] if bound else None)
        if not hmac.compare_digest(route.approval, fingerprint):
            return "route_fingerprint_mismatch"
        if self.store.aliases_revoked(route.session_id):
            # The pinned session or any session in its two-way lineage alias closure was reset/deleted (checked
            # whatever order the reset and the lineage were recorded in): nothing revives it.
            return "route_thread_revoked"
        session = self.store.resolve_session_strict(route.session_id)
        approval = self.store.cron_route_approval(job_id)
        if approval is None:
            return "route_not_approved"
        if approval["revoked_at"] is not None:
            return "route_approval_revoked" if approval["revoked_reason"] == "operator" else "route_thread_revoked"
        if not hmac.compare_digest(approval["fingerprint"], fingerprint) or approval["session_id"] != route.session_id:
            return "route_approval_stale"
        if session is None:
            return "route_ambiguous"
        for runner in runner_sessions:
            runner_tip = self.store.resolve_session_strict(runner)
            # Fail closed: a runner whose lineage loops or is too long cannot be proven distinct from the route.
            if runner_tip is None or runner in (route.session_id, session) or runner_tip == session:
                return "route_binds_cron_session"
        return _Resolved(route, Origin(session, route.route_key, CRON_PLATFORM),
                         bound[0] if bound else None, bound[1] if bound else None)

    def approve(self, job_id: str) -> str:
        """Operator action (CLI wiring is the lead's): record the store approval for a configured route."""
        route = self.settings.cron_routes.get(job_id)
        recipient = self.settings.recipients.get(route.recipient) if route is not None else None
        if route is None or recipient is None or not route.call_enabled:
            raise ValueError("route is not a configured calling route")
        bound: tuple[str, str] | None = None
        if self.settings.eligible_rooms:
            if not route.ring:
                raise ValueError("route is not a configured calling route")
            try:
                bound = bound_origin(self.settings, route.route_key, "matrix", recipient)
            except OriginError:
                raise ValueError("route is not a configured calling route") from None
        fingerprint = route_fingerprint(route, recipient, target_room_id=bound[0] if bound else None,
                                        room_policy_fingerprint=bound[1] if bound else None)
        if not route.approval or not hmac.compare_digest(route.approval, fingerprint):
            raise ValueError("configured approval does not match the route fingerprint")
        self.store.approve_cron_route(job_id, fingerprint=fingerprint, session_id=route.session_id, now=self.clock())
        return fingerprint

    def revoke(self, job_id: str) -> bool:
        """Operator kill switch (CLI wiring is the lead's): withdraw the store approval now. Later requests get
        ``route_approval_revoked`` and an already-queued call is cancelled at ``dial_gate``."""
        return self.store.revoke_cron_route(job_id, now=self.clock())

    # ── controller side ───────────────────────────────────────────────────────────────────────────────

    def dial_gate(self, rec: CallRecord) -> tuple[str, bool] | None:
        """Re-check a claimed scheduled call just before dialing: ``(reason_code, notice)`` refuses it."""
        if rec.cron_execution_id is None:
            return None
        resolved = self.check_route(rec.cron_job_id or "")
        if isinstance(resolved, str):
            return resolved, False
        if rec.origin != resolved.origin or rec.recipient != resolved.route.recipient:
            return "route_approval_stale", False
        if resolved.target_room_id is not None and (
                rec.target_room_id != resolved.target_room_id or rec.origin_room_id != resolved.target_room_id
                or rec.room_policy_fingerprint != resolved.room_policy_fingerprint):
            return "route_approval_stale", False
        if in_quiet_hours(resolved.route.quiet_hours, self.clock()):
            return "quiet_hours", True
        return None

    def cancel_at_dial(self, rec: CallRecord, code: str, notice: bool) -> bool:
        """Apply a ``dial_gate`` refusal: terminal ``cancelled``; a notice still obeys the route-window bound."""
        route = self.settings.cron_routes.get(rec.cron_job_id or "")
        return self.store.cancel_scheduled_call(rec.call_id, reason_code=code, notice=notice, now=self.clock(),
                                                window_s=route.window_s if route is not None else 0.0)

    async def deliver_notices(self, sink: NoticeSink | None, *, limit: int = 5) -> int:
        """Send each due notice at most once. The claim is durable before the send; a failed or interrupted send
        is never retried (no ringing or messaging loop). A send is bounded by ``notice_timeout_s``; a timeout
        counts as failed. Stale routes drop their notice; a route that already had its notice this window gets
        none. The whole pass is bounded too: the first due notice is always processed, and once
        ``notice_pass_budget_s`` (monotonic) is spent no further notice is claimed; the rest stay due for a later
        pass. A pass therefore lasts at most the budget plus one send timeout, plus any SQLite lock waits (each
        store transaction may wait up to the store's busy timeout)."""
        if sink is None:
            return 0
        sent = 0
        deadline = time.monotonic() + self.notice_pass_budget_s
        for n, (execution_id, job_id, _call_id) in enumerate(self.store.pending_cron_notices(limit=limit)):
            if n and time.monotonic() >= deadline:  # at least one notice per pass, even with an empty budget
                logger.info("matrix-caller: notice pass budget spent; remaining notices stay due")
                break
            resolved = self.check_route(job_id)
            if isinstance(resolved, str):
                self.store.claim_cron_notice(execution_id, now=self.clock(), settle="suppressed")
                logger.info("matrix-caller: notice %s suppressed (%s)", _tag(execution_id), resolved)
                continue
            if not self.store.claim_cron_notice(execution_id, now=self.clock(), window_s=resolved.route.window_s):
                continue  # already taken, or the route already had its one notice in this window
            notice = ScheduledNotice(notice_id="notice_" + hashlib.sha256(execution_id.encode()).hexdigest()[:32],
                                     recipient=resolved.route.recipient, session_id=resolved.origin.session_id,
                                     route_key=resolved.origin.route_key)
            try:
                await asyncio.wait_for(sink.deliver(notice), self.notice_timeout_s)
            except Exception as exc:  # includes TimeoutError: counted as failed, never retried
                self.store.finish_cron_notice(execution_id, sent=False, now=self.clock())
                logger.warning("matrix-caller: notice %s not delivered (%s)", _tag(execution_id), type(exc).__name__)
                continue
            self.store.finish_cron_notice(execution_id, sent=True, now=self.clock())
            sent += 1
        return sent
