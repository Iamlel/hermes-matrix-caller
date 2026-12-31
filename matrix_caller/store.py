"""Durable, transactional call state shared by the plugin (gateway process) and the controller.

SQLite in WAL mode under the profile's plugin-data directory (``0700`` dir, ``0600`` files). Every write
is one ``BEGIN IMMEDIATE`` transaction, so concurrent writers in different processes serialize safely.

Authentication is *never* persisted as something that can be trusted later: the ``authenticating`` and
``active`` states describe what happened for status and policy. A controller start moves every
non-terminal call to ``aborted_restart`` before doing anything else, and no state can move out of a
terminal state.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import RingSettings

__all__ = [
    "LEASE_TTL_S",
    "LINEAGE_MAX_HOPS",
    "LIVE_STATES",
    "NOTICE_CALL_STATES",
    "SCHEMA_VERSION",
    "TERMINAL_STATES",
    "CallRecord",
    "CallStore",
    "InvalidTransition",
    "Origin",
    "ScheduledOutcome",
    "TrialApprovalError",
    "UtteranceRecord",
]

LIVE_STATES = ("dialing", "ringing", "authenticating", "active", "ending")
TERMINAL_STATES = ("completed", "missed", "declined", "auth_failed", "failed", "cancelled",
                   "aborted_restart", "thread_revoked", "max_duration")
LEASE_TTL_S = 60.0
OWNER_TRIAL_APPROVAL_S = 180.0
RING_APPROVAL_S = 180.0
RING_OUTCOMES = ("declined", "answered", "missed", "refused", "failed")

_STOP = {"failed", "cancelled", "thread_revoked"}
_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"dialing"} | _STOP,
    "dialing": {"ringing", "missed", "declined"} | _STOP,
    "ringing": {"authenticating", "missed", "declined"} | _STOP,
    "authenticating": {"active", "auth_failed", "ending"} | _STOP,
    "active": {"ending", "completed", "max_duration"} | _STOP,
    "ending": {"completed", "max_duration", "auth_failed"} | _STOP,
}

_SCHEMA = """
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
CREATE TABLE IF NOT EXISTS ring_approvals (
  trial_id TEXT PRIMARY KEY, approved_at REAL NOT NULL, expires_at REAL NOT NULL, claimed_at REAL,
  outcome TEXT, finished_at REAL);
CREATE TABLE IF NOT EXISTS call_rings (
  call_id TEXT PRIMARY KEY, approved_at REAL NOT NULL, expires_at REAL NOT NULL, claimed_at REAL,
  outcome TEXT, finished_at REAL);
CREATE TABLE IF NOT EXISTS lineage (old_session_id TEXT PRIMARY KEY, new_session_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS lineage_history (
  old_session_id TEXT NOT NULL, new_session_id TEXT NOT NULL, PRIMARY KEY (old_session_id, new_session_id));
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
CREATE TABLE IF NOT EXISTS cron_executions (
  execution_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, outcome TEXT NOT NULL, reason_code TEXT NOT NULL,
  call_id TEXT UNIQUE, notice_state TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
  notice_at REAL);
CREATE INDEX IF NOT EXISTS cron_executions_notice ON cron_executions(notice_state);
CREATE TABLE IF NOT EXISTS cron_route_approvals (
  job_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, session_id TEXT NOT NULL, approved_at REAL NOT NULL,
  revoked_at REAL, revoked_reason TEXT);
CREATE TABLE IF NOT EXISTS revoked_sessions (session_id TEXT PRIMARY KEY, revoked_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS owner_skip_state (
  id INTEGER PRIMARY KEY CHECK (id = 1), require_verify INTEGER NOT NULL DEFAULT 0,
  reason TEXT NOT NULL DEFAULT '', updated_at REAL NOT NULL DEFAULT 0);
"""
#: ``PRAGMA user_version`` after ``CallStore._upgrade``. 0: any older file; 2: notice_at + one-time backfill done;
#: 3: additive same-DM binding columns on ``calls`` and the durable ``call_rings`` table.
SCHEMA_VERSION = 3
#: New call columns (all nullable except ``direction``, ``auth_skipped``, ``greeting_played``): added in place by ``_upgrade``.
_CALL_COLUMNS_V3 = (("target_room_id", "TEXT"), ("origin_room_id", "TEXT"), ("room_policy_fingerprint", "TEXT"),
                    ("direction", "TEXT NOT NULL DEFAULT 'rendezvous'"),
                    ("auth_skipped", "INTEGER NOT NULL DEFAULT 0"),
                    ("greeting_played", "INTEGER NOT NULL DEFAULT 0"))
DIRECTIONS = ("rendezvous", "ring", "inbound")
#: Bound on lineage walks (hops); a longer or looping chain is treated as ambiguous.
LINEAGE_MAX_HOPS = 64
#: Two-way lineage alias closure of the roots in ``VALUES {roots}`` (bounded by depth, so loops terminate). It walks
#: the current edges plus every edge ``record_compaction`` ever replaced (``lineage_history``, append-only), so
#: rewriting an edge can never drop a revoked session out of a closure, without revoking predecessors themselves.
_ALIAS_CLOSURE = """
WITH RECURSIVE edges(old_session_id, new_session_id) AS (
  SELECT old_session_id, new_session_id FROM lineage
  UNION SELECT old_session_id, new_session_id FROM lineage_history
),
aliases(session_id, depth) AS (
  VALUES {roots}
  UNION SELECT l.new_session_id, a.depth + 1 FROM edges l JOIN aliases a ON l.old_session_id = a.session_id
    WHERE a.depth < {hops}
  UNION SELECT l.old_session_id, a.depth + 1 FROM edges l JOIN aliases a ON l.new_session_id = a.session_id
    WHERE a.depth < {hops}
)
"""
#: Call outcomes of a scheduled call that earn the single generic missed-call notice.
NOTICE_CALL_STATES = ("missed", "declined", "auth_failed", "failed", "aborted_restart")


class InvalidTransition(RuntimeError):
    pass


class TrialApprovalError(RuntimeError):
    pass


@dataclass(frozen=True)
class Origin:
    """Trusted origin of a call: physical session id, logical route key, and platform."""

    session_id: str
    route_key: str
    platform: str


@dataclass(frozen=True)
class CallRecord:
    call_id: str
    status: str
    recipient: str
    reason: str
    origin: Origin
    cron_job_id: str | None = None
    cron_execution_id: str | None = None
    result_summary: str | None = None
    opening_message: str | None = None
    detail: str | None = None
    fallback_sent: bool = False
    created_at: float = 0.0
    updated_at: float = 0.0
    duplicate: bool = False
    #: Same-DM binding (``None`` on a legacy row, which the controller refuses to dial in eligible-room mode).
    target_room_id: str | None = None
    origin_room_id: str | None = None
    room_policy_fingerprint: str | None = None
    direction: str = "rendezvous"


@dataclass(frozen=True)
class ScheduledOutcome:
    """The single durable decision for one cron execution: ``queued`` (with a call) or ``refused``."""

    execution_id: str
    job_id: str
    outcome: str
    reason_code: str
    call_id: str | None
    call_status: str | None
    notice_state: str
    duplicate: bool = False


@dataclass(frozen=True)
class UtteranceRecord:
    utterance_id: str
    call_id: str
    seq: int
    state: str
    duplicate: bool = False


def _row_to_call(row: sqlite3.Row, duplicate: bool = False) -> CallRecord:
    return CallRecord(
        call_id=row["call_id"], status=row["status"], recipient=row["recipient"], reason=row["reason"],
        origin=Origin(row["origin_session_id"], row["origin_route_key"], row["origin_platform"]),
        cron_job_id=row["cron_job_id"], cron_execution_id=row["cron_execution_id"],
        result_summary=row["result_summary"], opening_message=row["opening_message"],
        detail=row["detail"], fallback_sent=bool(row["fallback_sent"]), created_at=row["created_at"],
        updated_at=row["updated_at"], duplicate=duplicate,
        target_room_id=row["target_room_id"], origin_room_id=row["origin_room_id"],
        room_policy_fingerprint=row["room_policy_fingerprint"], direction=row["direction"])


#: Oldest SQLite library the lineage CTEs (two recursive SELECTs) run on. Below it every compaction would fail and
#: drop lineage, which would let a route on a reset thread resolve again, so the store refuses to open instead.
MIN_SQLITE_VERSION = (3, 34, 0)


class CallStore:
    def __init__(self, path: Path | str) -> None:
        if sqlite3.sqlite_version_info < MIN_SQLITE_VERSION:
            raise RuntimeError("matrix-caller needs SQLite >= 3.34 for its lineage queries; refusing to open the store")
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.path.parent, 0o700)
        if not self.path.exists():
            # Pre-create 0600: SQLite gives the -wal/-shm files the database file's permissions.
            os.close(os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600))
        os.chmod(self.path, 0o600)
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)  # idempotent DDL; executescript manages its own transaction
        finally:
            db.close()
        self._upgrade()

    def _upgrade(self) -> None:
        """Idempotent in-place upgrade of an older database, in one ``BEGIN IMMEDIATE`` transaction (so two
        processes opening the same old file serialize and only the first one alters it). One-time data steps are
        gated by ``PRAGMA user_version``, which is set to ``SCHEMA_VERSION`` in the same transaction."""
        with self._tx() as db:
            call_columns = {r["name"] for r in db.execute("PRAGMA table_info(calls)").fetchall()}
            for name, kind in _CALL_COLUMNS_V3:
                if name not in call_columns:
                    db.execute(f"ALTER TABLE calls ADD COLUMN {name} {kind}")
            columns = {r["name"] for r in db.execute("PRAGMA table_info(cron_executions)").fetchall()}
            if "notice_at" not in columns:
                db.execute("ALTER TABLE cron_executions ADD COLUMN notice_at REAL")
                # A notice taken before the column existed counts from its last update (never before its claim).
                db.execute("UPDATE cron_executions SET notice_at = updated_at"
                           " WHERE notice_state IN ('claimed', 'sent', 'failed')")
            if db.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
                # Once only: sessions a thread reset revoked before revoked_sessions existed, i.e. the pinned
                # session of every route approval revoked by a reset. (Call origins are NOT used: a call is also
                # thread_revoked when only its owner session was reset, and its origin was never reset itself.)
                db.execute("INSERT OR IGNORE INTO revoked_sessions (session_id, revoked_at)"
                           " SELECT session_id, COALESCE(revoked_at, approved_at) FROM cron_route_approvals"
                           " WHERE revoked_reason = 'thread_reset' AND session_id != ''")
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION:d}")

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=10000")
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
        finally:
            db.close()

    # ── creation and queue ────────────────────────────────────────────────────────────────────────

    def approve_owner_trial(self, trial_id: str, *, recipient: str, now: float | Callable[[], float]) -> float:
        """Open one window for the installed bundle, with no existing calls or unresolved receipts."""
        marks = ",".join("?" * len(TERMINAL_STATES))
        with self._tx() as db:
            if (db.execute(f"SELECT 1 FROM calls WHERE status NOT IN ({marks}) LIMIT 1", TERMINAL_STATES).fetchone()
                    or db.execute("SELECT 1 FROM voice_admissions WHERE state = 'pending' LIMIT 1").fetchone()):
                raise TrialApprovalError("Calls and admission receipts must settle before owner clearance.")
            stamp = now() if callable(now) else now
            expiry = stamp + OWNER_TRIAL_APPROVAL_S
            inserted = db.execute(
                "INSERT INTO owner_trial_approvals (trial_id, recipient, approved_at, expires_at) VALUES (?,?,?,?)"
                " ON CONFLICT(trial_id) DO NOTHING", (trial_id, recipient, stamp, expiry))
            if inserted.rowcount != 1:
                raise TrialApprovalError("An approval window was already issued for this owner bundle.")
        return expiry

    # ── one-shot bot-first ring approval (owner trial only) ──────────────────────────────────────────
    # Separate from, and in addition to, the owner-call approval above: a ring is never sent merely because a
    # call was approved or a profile allows ringing. ``claim_ring`` consumes it before any Matrix write.

    def approve_ring(self, trial_id: str, *, now: float) -> float:
        """One ring window per installed owner bundle, ever; only with no call or receipt pending."""
        marks = ",".join("?" * len(TERMINAL_STATES))
        with self._tx() as db:
            if (db.execute(f"SELECT 1 FROM calls WHERE status NOT IN ({marks}) LIMIT 1", TERMINAL_STATES).fetchone()
                    or db.execute("SELECT 1 FROM voice_admissions WHERE state = 'pending' LIMIT 1").fetchone()):
                raise TrialApprovalError("Calls and admission receipts must settle before a ring.")
            inserted = db.execute("INSERT INTO ring_approvals (trial_id, approved_at, expires_at) VALUES (?,?,?)"
                                  " ON CONFLICT(trial_id) DO NOTHING", (trial_id, now, now + RING_APPROVAL_S))
            if inserted.rowcount != 1:
                raise TrialApprovalError("A ring was already approved for this owner bundle; stage a fresh one.")
        return now + RING_APPROVAL_S

    def claim_ring(self, trial_id: str, *, now: float) -> None:
        """Consume the approval before anything is written to Matrix. Raises unless unclaimed and in its window."""
        with self._tx() as db:
            claimed = db.execute("UPDATE ring_approvals SET claimed_at = ? WHERE trial_id = ? AND claimed_at IS NULL"
                                 " AND approved_at <= ? AND expires_at > ?", (now, trial_id, now, now))
            if claimed.rowcount != 1:
                raise TrialApprovalError("No unused ring approval is active for this owner bundle; nothing was sent.")
            self._require_owner_verify(db, "recent_ring", now)

    def finish_ring(self, trial_id: str, outcome: str, *, now: float) -> None:
        if outcome not in RING_OUTCOMES:
            raise ValueError("unknown ring outcome")
        with self._tx() as db:
            db.execute("UPDATE ring_approvals SET outcome = ?, finished_at = ? WHERE trial_id = ?"
                       " AND claimed_at IS NOT NULL AND outcome IS NULL", (outcome, now, trial_id))

    def ring_approval(self, trial_id: str) -> dict[str, Any] | None:
        """Read-only view for status and tests."""
        with self._tx() as db:
            row = db.execute("SELECT * FROM ring_approvals WHERE trial_id = ?", (trial_id,)).fetchone()
        return None if row is None else dict(row)

    # ── durable (non-trial) rings and inbound calls ─────────────────────────────────────────────────
    # A ring request is written with its call, in one transaction, after the live-call, rate, cooldown and
    # dedupe checks. It is consumed once by ``claim_call_ring`` before the first Matrix write. No installed
    # owner bundle (``owner_trial_id``) is involved.

    @staticmethod
    def _has_nonterminal_call(db: sqlite3.Connection) -> bool:
        """True when any call is non-terminal (``queued`` or live). Caller holds the tx."""
        marks = ",".join("?" * len(TERMINAL_STATES))
        return db.execute(f"SELECT 1 FROM calls WHERE status NOT IN ({marks}) LIMIT 1", TERMINAL_STATES).fetchone() is not None  # noqa: S608

    @staticmethod
    def _ring_budget(db: sqlite3.Connection, ring: RingSettings, stamp: float, *,
                     check_decline_cooldown: bool = True) -> str | None:
        """Why a new bot ring is refused right now (fixed code), or ``None``. Caller holds the tx."""
        if CallStore._has_nonterminal_call(db):
            return "ring_live_call"
        for window, limit, code in ((3600.0, ring.max_per_hour, "ring_hourly_limit"),
                                    (86400.0, ring.max_per_day, "ring_daily_limit")):
            used = db.execute(
                "SELECT COUNT(*) FROM call_rings"
                " WHERE claimed_at IS NOT NULL AND claimed_at > ?"
                " AND (outcome IS NULL OR outcome != 'refused')",
                (stamp - window,)).fetchone()[0]
            if used >= limit:
                return code
        if check_decline_cooldown and ring.decline_cooldown_s > 0 and db.execute(
                "SELECT 1 FROM call_rings WHERE outcome = 'declined' AND finished_at > ?",
                (stamp - ring.decline_cooldown_s,)).fetchone():
            return "ring_declined_cooldown"
        return None

    def create_call(self, origin: Origin, *, recipient: str, reason: str, now: float | Callable[[], float],
                    dedupe_window_s: float = 120.0, cron_job_id: str | None = None,
                    cron_execution_id: str | None = None, result_summary: str | None = None,
                    opening_message: str | None = None, owner_trial_id: str | None = None,
                    target_room_id: str | None = None, origin_room_id: str | None = None,
                    room_policy_fingerprint: str | None = None, direction: str = "rendezvous",
                    ring_settings: RingSettings | None = None) -> CallRecord:
        if direction not in ("rendezvous", "ring"):
            raise ValueError("unknown call direction")
        reason_hash = hashlib.sha256(reason.strip().lower().encode()).hexdigest()
        durable_ring = direction == "ring" and ring_settings is not None
        if direction == "ring" and (ring_settings is None or owner_trial_id is not None or not target_room_id):
            raise TrialApprovalError("ring_not_configured")
        with self._tx() as db:
            stamp = now() if callable(now) else now
            if durable_ring:
                assert ring_settings is not None
                refused = self._ring_budget(db, ring_settings, stamp)
                if refused is not None:
                    raise TrialApprovalError(refused)
                if db.execute(
                        "SELECT 1 FROM calls WHERE origin_route_key = ? AND origin_session_id = ? AND reason_hash = ?"
                        " AND created_at >= ? AND status NOT IN ('aborted_restart', 'failed', 'cancelled',"
                        " 'thread_revoked') LIMIT 1",
                        (origin.route_key, origin.session_id, reason_hash, stamp - dedupe_window_s)).fetchone():
                    raise TrialApprovalError("ring_duplicate")
            if owner_trial_id is not None and (
                origin.platform != "matrix" or cron_job_id is not None or cron_execution_id is not None
                or not db.execute(
                    "SELECT 1 FROM owner_trial_approvals WHERE trial_id = ? AND recipient = ?"
                    " AND approved_at <= ? AND expires_at > ? AND call_id IS NULL AND claimed_at IS NULL",
                    (owner_trial_id, recipient, stamp, stamp)).fetchone()
            ):
                raise TrialApprovalError("No unused owner-call approval is active; nothing was queued.")
            if cron_execution_id is not None:
                row = db.execute("SELECT * FROM calls WHERE cron_execution_id = ?",
                                 (cron_execution_id,)).fetchone()
                if row is not None:
                    return _row_to_call(row, duplicate=True)
            if owner_trial_id is None:
                row = db.execute(
                    # Coalesce with recent live/answered/missed/declined calls (no re-ringing loops), but never
                    # with calls that ended without the user deciding anything or belonged to an owner trial.
                    "SELECT * FROM calls WHERE origin_route_key = ? AND origin_session_id = ? AND reason_hash = ?"
                    " AND created_at >= ? AND status NOT IN ('aborted_restart', 'failed', 'cancelled',"
                    " 'thread_revoked') AND NOT EXISTS"
                    " (SELECT 1 FROM owner_trial_approvals WHERE call_id = calls.call_id)"
                    " ORDER BY created_at DESC LIMIT 1",
                    (origin.route_key, origin.session_id, reason_hash, stamp - dedupe_window_s)).fetchone()
                if row is not None:
                    return _row_to_call(row, duplicate=True)
            call_id = "call_" + secrets.token_hex(16)
            db.execute(
                "INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
                " origin_route_key, origin_platform, cron_job_id, cron_execution_id, result_summary,"
                " opening_message, created_at, updated_at, target_room_id, origin_room_id,"
                " room_policy_fingerprint, direction) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (call_id, "queued", recipient, reason, reason_hash, origin.session_id, origin.route_key,
                 origin.platform, cron_job_id, cron_execution_id, result_summary, opening_message, stamp, stamp,
                 target_room_id, origin_room_id, room_policy_fingerprint, direction))
            if durable_ring:
                assert ring_settings is not None
                db.execute("INSERT INTO call_rings (call_id, approved_at, expires_at) VALUES (?,?,?)",
                           (call_id, stamp, stamp + ring_settings.request_ttl_s))
            if direction == "rendezvous":
                self._require_owner_verify(db, "recent_ring", stamp)
            if owner_trial_id is not None:
                db.execute("UPDATE owner_trial_approvals SET call_id = ? WHERE trial_id = ?", (call_id, owner_trial_id))
            created = db.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return _row_to_call(created)

    def create_inbound_call(self, origin: Origin, *, recipient: str, target_room_id: str, origin_room_id: str,
                            room_policy_fingerprint: str, now: float | Callable[[], float],
                            ring_settings: RingSettings) -> CallRecord:
        """The owner started the room call themselves: record it unless another non-terminal call exists. The row
        starts ``dialing``, already claimed by the watcher that saw the join, so ``claim_next`` never picks it."""
        del ring_settings  # owner-initiated inbound calls are never subject to the bot ring budget
        if not (target_room_id and origin_room_id and room_policy_fingerprint):
            raise TrialApprovalError("inbound_not_bound")
        reason = "owner started a call"
        with self._tx() as db:
            stamp = now() if callable(now) else now
            if self._has_nonterminal_call(db):
                raise TrialApprovalError("ring_live_call")
            call_id = "call_" + secrets.token_hex(16)
            db.execute(
                "INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
                " origin_route_key, origin_platform, created_at, updated_at, target_room_id, origin_room_id,"
                " room_policy_fingerprint, direction) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'inbound')",
                (call_id, "dialing", recipient, reason, hashlib.sha256(reason.encode()).hexdigest(),
                 origin.session_id, origin.route_key, origin.platform, stamp, stamp, target_room_id,
                 origin_room_id, room_policy_fingerprint))
            created = db.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return _row_to_call(created)

    def claim_call_ring(self, call_id: str, *, now: float) -> None:
        """Consume the call's ring request before anything is written to Matrix. Raises unless unclaimed and
        inside its window (``ring_expired``)."""
        with self._tx() as db:
            claimed = db.execute("UPDATE call_rings SET claimed_at = ? WHERE call_id = ? AND claimed_at IS NULL"
                                 " AND approved_at <= ? AND expires_at > ?", (now, call_id, now, now))
            if claimed.rowcount != 1:
                raise TrialApprovalError("ring_expired")
            self._require_owner_verify(db, "recent_ring", now)

    def finish_call_ring(self, call_id: str, outcome: str, *, now: float) -> None:
        if outcome not in RING_OUTCOMES:
            raise ValueError("unknown ring outcome")
        with self._tx() as db:
            db.execute("UPDATE call_rings SET outcome = ?, finished_at = ? WHERE call_id = ?"
                       " AND claimed_at IS NOT NULL AND outcome IS NULL", (outcome, now, call_id))

    def call_ring(self, call_id: str) -> dict[str, Any] | None:
        """Read-only view for status and tests."""
        with self._tx() as db:
            row = db.execute("SELECT * FROM call_rings WHERE call_id = ?", (call_id,)).fetchone()
        return None if row is None else dict(row)

    @staticmethod
    def _require_owner_verify(db: sqlite3.Connection, reason: str, now: float) -> None:
        """Persistently keep the verifier on for owner-started calls until a later call passes it."""
        db.execute(
            "INSERT INTO owner_skip_state (id, require_verify, reason, updated_at) VALUES (1, 1, ?, ?)"
            " ON CONFLICT(id) DO UPDATE SET require_verify = 1, reason = excluded.reason,"
            " updated_at = excluded.updated_at",
            (reason, now))

    def owner_skip_block_reason(self) -> str | None:
        """Read-only check of durable owner-skip state. Returns ``"recent_ring"`` or ``"recent_auth_failure"``
        when a prior claimed bot ring, rendezvous call, or ``auth_failed`` call requires the verifier to stay
        on until a call passes it, or ``None`` when clear. Raises on storage errors so the controller fails
        closed."""
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        db.row_factory = sqlite3.Row
        try:
            row = db.execute("SELECT require_verify, reason FROM owner_skip_state WHERE id = 1").fetchone()
        finally:
            db.close()
        if row is None or row["require_verify"] == 0:
            return None
        reason = row["reason"]
        return reason if reason in ("recent_ring", "recent_auth_failure") else "recent_ring"

    def clear_owner_verify_requirement(self, *, now: float) -> None:
        """Clear the durable verify requirement after a call genuinely passes the caller verifier."""
        with self._tx() as db:
            db.execute(
                "INSERT INTO owner_skip_state (id, require_verify, reason, updated_at) VALUES (1, 0, '', ?)"
                " ON CONFLICT(id) DO UPDATE SET require_verify = 0, reason = '', updated_at = excluded.updated_at",
                (now,))

    def mark_auth_skipped(self, call_id: str) -> None:
        """Record metadata that this call skipped the spoken check (for honest gateway turn context only)."""
        with self._tx() as db:
            db.execute("UPDATE calls SET auth_skipped = 1 WHERE call_id = ?", (call_id,))

    def is_fence_auth_skipped(self, fence: str) -> bool:
        """Read-only check whether the call behind a ``voice_fence`` token skipped the spoken caller check."""
        if not isinstance(fence, str):
            return False
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        try:
            if fence.startswith("live_call:"):
                row = db.execute("SELECT auth_skipped FROM calls WHERE call_id = ?",
                                 (fence.removeprefix("live_call:"),)).fetchone()
            elif fence.startswith("pending_admission:"):
                row = db.execute(
                    "SELECT c.auth_skipped FROM voice_admissions a JOIN calls c ON c.call_id = a.call_id"
                    " WHERE a.submission_id = ?",
                    (fence.removeprefix("pending_admission:"),)).fetchone()
            else:
                return False
        finally:
            db.close()
        return bool(row and row[0])

    def mark_greeting_played(self, call_id: str) -> None:
        """Record that a local instant greeting clip actually played on ``call_id``."""
        with self._tx() as db:
            db.execute("UPDATE calls SET greeting_played = 1 WHERE call_id = ?", (call_id,))

    def is_fence_greeting_played(self, fence: str) -> bool:
        """Read-only check whether a local instant greeting clip actually played on the live call behind
        ``fence``. Returns ``False`` for post-call summary admissions and non-greeting / fallback calls."""
        if not isinstance(fence, str):
            return False
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        try:
            if fence.startswith("live_call:"):
                row = db.execute(
                    "SELECT greeting_played FROM calls WHERE call_id = ?",
                    (fence.removeprefix("live_call:"),),
                ).fetchone()
            elif fence.startswith("pending_admission:"):
                sub_id = fence.removeprefix("pending_admission:")
                if not sub_id.startswith("utt_"):
                    return False
                row = db.execute(
                    "SELECT c.greeting_played FROM voice_admissions a JOIN calls c ON c.call_id = a.call_id"
                    " WHERE a.submission_id = ?",
                    (sub_id,),
                ).fetchone()
            else:
                return False
        finally:
            db.close()
        return bool(row and row[0])

    def get(self, call_id: str) -> CallRecord | None:
        with self._tx() as db:
            row = db.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return None if row is None else _row_to_call(row)

    def claim_next(self, *, now: float | Callable[[], float], owner_trial_id: str | None = None,
                   max_trial_queue_age_s: float = 45.0) -> CallRecord | None:
        """Move the oldest queued call to ``dialing`` unless a call is already live."""
        marks = ",".join("?" * len(LIVE_STATES))
        with self._tx() as db:
            if db.execute(f"SELECT 1 FROM calls WHERE status IN ({marks})", LIVE_STATES).fetchone():  # noqa: S608
                return None
            stamp = now() if callable(now) else now
            if owner_trial_id is None:
                row = db.execute(
                    "SELECT * FROM calls WHERE status = 'queued' AND NOT EXISTS"
                    " (SELECT 1 FROM owner_trial_approvals WHERE call_id = calls.call_id)"
                    " ORDER BY created_at LIMIT 1").fetchone()
            else:
                row = db.execute(
                    "SELECT calls.* FROM owner_trial_approvals AS approval JOIN calls"
                    " ON calls.call_id = approval.call_id AND calls.recipient = approval.recipient"
                    " WHERE approval.trial_id = ? AND approval.claimed_at IS NULL AND approval.expires_at > ?"
                    " AND calls.status = 'queued' AND calls.origin_platform = 'matrix'"
                    " AND calls.created_at >= approval.approved_at AND calls.created_at <= ?"
                    " AND calls.created_at > ?",
                    (owner_trial_id, stamp, stamp, stamp - max_trial_queue_age_s)).fetchone()
                db.execute(
                    "UPDATE calls SET status = 'cancelled', updated_at = ?, ended_at = ?,"
                    " detail = 'no current owner-call approval' WHERE status = 'queued' AND call_id IS NOT ?",
                    (stamp, stamp, row["call_id"] if row else None))
            if row is None:
                return None
            if owner_trial_id is not None:
                db.execute("UPDATE owner_trial_approvals SET claimed_at = ? WHERE trial_id = ?", (stamp, owner_trial_id))
            db.execute("UPDATE calls SET status = 'dialing', updated_at = ? WHERE call_id = ?",
                       (stamp, row["call_id"]))
            claimed = db.execute("SELECT * FROM calls WHERE call_id = ?", (row["call_id"],)).fetchone()
        return _row_to_call(claimed)

    def transition(self, call_id: str, new_status: str, *, now: float, detail: str | None = None) -> CallRecord:
        with self._tx() as db:
            row = db.execute("SELECT status, direction FROM calls WHERE call_id = ?", (call_id,)).fetchone()
            if row is None:
                raise InvalidTransition("unknown call")
            if new_status not in _TRANSITIONS.get(row["status"], set()):
                raise InvalidTransition(f"{row['status']} -> {new_status} is not allowed")
            ended = now if new_status in TERMINAL_STATES else None
            db.execute("UPDATE calls SET status = ?, updated_at = ?, ended_at = COALESCE(?, ended_at),"
                       " detail = COALESCE(?, detail) WHERE call_id = ?",
                       (new_status, now, ended, detail, call_id))
            if new_status == "auth_failed":
                self._require_owner_verify(db, "recent_auth_failure", now)
            elif row["direction"] in ("ring", "rendezvous") and new_status in ("ringing", "missed", "declined",
                                                                                "authenticating"):
                self._require_owner_verify(db, "recent_ring", now)
            updated = db.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return _row_to_call(updated)

    def mark_fallback_sent(self, call_id: str) -> bool:
        """Atomically claim the single fallback notice for a call; ``False`` if already claimed."""
        with self._tx() as db:
            cur = db.execute("UPDATE calls SET fallback_sent = 1 WHERE call_id = ? AND fallback_sent = 0",
                             (call_id,))
            return cur.rowcount == 1

    # ── controller lease and restart ──────────────────────────────────────────────────────────────

    def heartbeat(self, *, now: float) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO lease (id, heartbeat_at) VALUES (1, ?)"
                       " ON CONFLICT(id) DO UPDATE SET heartbeat_at = excluded.heartbeat_at", (now,))

    def recover_after_restart(self, *, now: float, max_queued_age_s: float = 600.0,
                              keep_queued: bool = True) -> list[str]:
        """Called once at controller start, before any dialing. Every call that had started (dialing ..
        ending) is failed closed as ``aborted_restart``: no authentication or live state survives a restart.
        Still-``queued`` interactive requests never rang and are kept if younger than ``max_queued_age_s``; older
        ones are aborted too. Queued *scheduled* (cron) calls are always aborted (no late dial; they earn the
        route's single notice). An owner trial instead fails closed on every queued request."""
        marks = ",".join("?" * len(TERMINAL_STATES))
        with self._tx() as db:
            rows = db.execute(f"SELECT call_id FROM calls WHERE status NOT IN ({marks}) AND"  # noqa: S608
                              " (NOT ? OR status != 'queued' OR created_at < ? OR cron_execution_id IS NOT NULL)",
                              (*TERMINAL_STATES, keep_queued, now - max_queued_age_s)).fetchall()
            ids = [r["call_id"] for r in rows]
            db.executemany("UPDATE calls SET status = 'aborted_restart', updated_at = ?, ended_at = ?"
                           " WHERE call_id = ?", [(now, now, i) for i in ids])
            if not keep_queued:
                db.execute("UPDATE owner_trial_approvals SET expires_at = MIN(expires_at, ?)"
                           " WHERE claimed_at IS NULL", (now,))
            # A ring claimed by a run that died before recording its outcome fails closed (never re-claimable).
            db.execute("UPDATE ring_approvals SET outcome = 'failed', finished_at = ? WHERE claimed_at IS NOT NULL"
                       " AND outcome IS NULL", (now,))
            # Durable rings: a claimed ring without an outcome fails closed; an unclaimed one can no longer be used.
            db.execute("UPDATE call_rings SET outcome = 'failed', finished_at = ? WHERE claimed_at IS NOT NULL"
                       " AND outcome IS NULL", (now,))
            db.execute("UPDATE call_rings SET expires_at = MIN(expires_at, ?) WHERE claimed_at IS NULL", (now,))
            self._sync_owner_skip_state(db, now)
            db.execute("DELETE FROM lease")
        return ids

    def _sync_owner_skip_state(self, db: sqlite3.Connection, now: float) -> None:
        """Reconcile ``owner_skip_state`` on controller start (covers upgrades from older DBs and rollbacks)."""
        state = db.execute("SELECT require_verify, updated_at FROM owner_skip_state WHERE id = 1").fetchone()
        if state is not None and state["require_verify"] != 0:
            return
        if state is None:
            if db.execute("SELECT 1 FROM calls WHERE status = 'auth_failed' LIMIT 1").fetchone():
                self._require_owner_verify(db, "recent_auth_failure", now)
                return
            if (db.execute("SELECT 1 FROM call_rings WHERE claimed_at IS NOT NULL LIMIT 1").fetchone()
                    or db.execute("SELECT 1 FROM ring_approvals WHERE claimed_at IS NOT NULL LIMIT 1").fetchone()
                    or db.execute("SELECT 1 FROM calls WHERE direction IN ('ring', 'rendezvous') LIMIT 1").fetchone()):
                self._require_owner_verify(db, "recent_ring", now)
            return
        since = state["updated_at"]
        if db.execute(
                "SELECT 1 FROM calls WHERE status = 'auth_failed'"
                " AND (created_at > ? OR updated_at > ? OR (ended_at IS NOT NULL AND ended_at > ?)) LIMIT 1",
                (since, since, since)).fetchone():
            self._require_owner_verify(db, "recent_auth_failure", now)
            return
        if (db.execute(
                "SELECT 1 FROM call_rings WHERE (claimed_at IS NOT NULL AND claimed_at > ?)"
                " OR (finished_at IS NOT NULL AND finished_at > ?) LIMIT 1",
                (since, since)).fetchone()
                or db.execute(
                    "SELECT 1 FROM ring_approvals WHERE (claimed_at IS NOT NULL AND claimed_at > ?)"
                    " OR (finished_at IS NOT NULL AND finished_at > ?) LIMIT 1",
                    (since, since)).fetchone()
                or db.execute(
                    "SELECT 1 FROM calls WHERE direction IN ('ring', 'rendezvous')"
                    " AND (created_at > ? OR updated_at > ? OR (ended_at IS NOT NULL AND ended_at > ?)) LIMIT 1",
                    (since, since, since)).fetchone()):
            self._require_owner_verify(db, "recent_ring", now)

    # ── policy lookups (gateway process) ──────────────────────────────────────────────────────────

    def live_binding(self, *, session_id: str, route_key: str, now: float) -> CallRecord | None:
        """Hot path (every tool call): one read-only statement, no write lock. Raises on storage errors
        so the gate fails closed."""
        if not session_id and not route_key:
            return None
        marks = ",".join("?" * len(LIVE_STATES))
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        db.row_factory = sqlite3.Row
        try:
            row = db.execute(
                f"SELECT calls.* FROM calls JOIN lease ON lease.id = 1 AND lease.heartbeat_at >= ?"  # noqa: S608
                f" WHERE calls.status IN ({marks}) AND ((? != '' AND origin_session_id = ?)"
                " OR (? != '' AND origin_route_key = ?)) LIMIT 1",
                (now - LEASE_TTL_S, *LIVE_STATES, session_id, session_id, route_key, route_key)).fetchone()
        finally:
            db.close()
        return None if row is None else _row_to_call(row)

    def voice_fence(self, *, session_id: str, route_key: str, now: float) -> str | None:
        """Why this thread's tool calls are voice-restricted right now, or ``None``.

        Restricted while a call is live (fresh lease) OR while any voice-origin admission for the thread is not
        proven terminal. The second condition has no wall-clock expiry: hangup, lease expiry, restart or a lost
        completion event keep it closed until the owner's completion is observed or an operator releases it.
        Raises on storage errors so the pre_tool_call gate fails closed."""
        if not session_id and not route_key:
            return None
        marks = ",".join("?" * len(LIVE_STATES))
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        try:
            # A started call fences its thread regardless of the controller lease: a lost lease is uncertainty,
            # not proof that nothing is running. Only a terminal status (set by the controller or by restart
            # recovery) lifts this part of the fence.
            live = db.execute(
                f"SELECT call_id FROM calls WHERE status IN ({marks}) AND ((? != '' AND origin_session_id = ?)"  # noqa: S608
                " OR (? != '' AND owner_session_id = ?) OR (? != '' AND origin_route_key = ?)) LIMIT 1",
                (*LIVE_STATES, session_id, session_id, session_id, session_id, route_key, route_key)).fetchone()
            if live is not None:
                return f"live_call:{live[0]}"
            row = db.execute(
                "SELECT submission_id FROM voice_admissions WHERE state = 'pending' AND"
                " ((? != '' AND session_id = ?) OR (? != '' AND route_key = ?)) LIMIT 1",
                (session_id, session_id, route_key, route_key)).fetchone()
        finally:
            db.close()
        return None if row is None else f"pending_admission:{row[0]}"

    def call_handoff_fence(self, call_id: str, *, now: float) -> str | None:
        """Why a post-call handoff for ``call_id`` is still fenced, or ``None`` when safe to lift.

        Returns ``None`` only when ``call_id`` is terminal (and not ``thread_revoked``), no session in its
        lineage closure is revoked, every voice admission for ``call_id`` is closed, and neither a live call
        nor a pending voice admission exists on any of the call's origin session, resolved tip, owner session
        or route key. Read-only; raises on storage errors so callers fail closed."""
        del now  # parity with voice_fence: started calls and pending admissions have no wall-clock expiry
        marks = ",".join("?" * len(LIVE_STATES))
        db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)
        db.row_factory = sqlite3.Row
        try:
            row = db.execute(
                "SELECT status, origin_session_id, owner_session_id, origin_route_key FROM calls WHERE call_id = ?",
                (call_id,)).fetchone()
            if row is None:
                return "call_missing"
            status = row["status"]
            if status == "thread_revoked":
                return "thread_revoked"
            if status not in TERMINAL_STATES:
                return f"live_call:{call_id}"
            origin_sid = row["origin_session_id"] or ""
            owner_sid = row["owner_session_id"] or ""
            route_key = row["origin_route_key"] or ""
            session_ids: set[str] = set()
            for sid in (origin_sid, owner_sid):
                if sid:
                    session_ids.add(sid)
                    chain, tip = self._walk(db, sid)
                    session_ids.update(chain)
                    if tip:
                        session_ids.add(tip)
                    if self._aliases_revoked(db, sid):
                        return "thread_revoked"
            pending_call = db.execute(
                "SELECT submission_id FROM voice_admissions WHERE call_id = ? AND state = 'pending' LIMIT 1",
                (call_id,)).fetchone()
            if pending_call is not None:
                return f"pending_admission:{pending_call[0]}"
            for sid in sorted(session_ids):
                live = db.execute(
                    f"SELECT call_id FROM calls WHERE status IN ({marks})"  # noqa: S608
                    " AND (origin_session_id = ? OR owner_session_id = ?) LIMIT 1",
                    (*LIVE_STATES, sid, sid)).fetchone()
                if live is not None:
                    return f"live_call:{live[0]}"
                pending = db.execute(
                    "SELECT submission_id FROM voice_admissions WHERE state = 'pending' AND session_id = ? LIMIT 1",
                    (sid,)).fetchone()
                if pending is not None:
                    return f"pending_admission:{pending[0]}"
            if route_key:
                live = db.execute(
                    f"SELECT call_id FROM calls WHERE status IN ({marks}) AND origin_route_key = ? LIMIT 1",  # noqa: S608
                    (*LIVE_STATES, route_key)).fetchone()
                if live is not None:
                    return f"live_call:{live[0]}"
                pending = db.execute(
                    "SELECT submission_id FROM voice_admissions WHERE state = 'pending' AND route_key = ? LIMIT 1",
                    (route_key,)).fetchone()
                if pending is not None:
                    return f"pending_admission:{pending[0]}"
        finally:
            db.close()
        return None

    def open_admission(self, call_id: str, submission_id: str, *, session_id: str, route_key: str,
                       now: float) -> bool:
        """Record a voice-origin submission BEFORE it is sent, so the fence is up even if we crash mid-send."""
        with self._tx() as db:
            return db.execute("INSERT OR IGNORE INTO voice_admissions (submission_id, call_id, session_id, route_key,"
                       " state, created_at) VALUES (?,?,?,?,'pending',?)",
                       (submission_id, call_id, session_id, route_key, now)).rowcount == 1

    def pending_admissions(self, call_id: str) -> list[str]:
        with self._tx() as db:
            rows = db.execute("SELECT submission_id FROM voice_admissions WHERE call_id = ? AND state = 'pending'"
                              " AND parent IS NULL", (call_id,)).fetchall()
        return [r["submission_id"] for r in rows]

    def bind_admission_target(self, submission_id: str, *, requested_session_id: str,
                              owner_session_id: str, require_active: bool) -> None:
        """Commit the transport origin, resolved tip and attached owner ID before sending the prompt."""
        with self._tx() as db:
            parent = db.execute(
                "SELECT a.call_id, a.route_key, a.session_id, a.created_at, c.status "
                "FROM voice_admissions a JOIN calls c ON c.call_id = a.call_id "
                "WHERE a.submission_id = ? AND a.state = 'pending' AND a.parent IS NULL", (submission_id,)
            ).fetchone()
            if (parent is None or parent["status"] == "thread_revoked"
                    or (require_active and parent["status"] != "active")):
                raise InvalidTransition("call may not admit another voice turn")
            for alias in {requested_session_id, owner_session_id} - {parent["session_id"]}:
                if not alias:
                    raise InvalidTransition("owner attachment returned no session ID")
                db.execute("INSERT INTO voice_admissions (submission_id, call_id, session_id, route_key,"
                           " state, created_at, parent) VALUES (?,?,?,?,'pending',?,?)",
                           (f"{submission_id}@{alias}", parent["call_id"], alias, parent["route_key"],
                            parent["created_at"], submission_id))
            db.execute("UPDATE calls SET owner_session_id = ? WHERE call_id = ?",
                       (owner_session_id, parent["call_id"]))

    def record_admission_receipt(self, submission_id: str, *, admission_id: str, owner_session_id: str) -> None:
        """Persist the owner's admission identity so a later start can ask the owner for terminal proof."""
        with self._tx() as db:
            db.execute("UPDATE voice_admissions SET admission_id = ?, owner_session_id = ? WHERE submission_id = ?",
                       (admission_id, owner_session_id, submission_id))

    def pending_receipts(self) -> list[tuple[str, str, str]]:
        """(submission_id, admission_id, owner_session_id) of pending admissions whose receipt was saved."""
        with self._tx() as db:
            rows = db.execute("SELECT submission_id, admission_id, owner_session_id FROM voice_admissions WHERE"
                              " state = 'pending' AND parent IS NULL AND admission_id IS NOT NULL").fetchall()
        return [(r["submission_id"], r["admission_id"], r["owner_session_id"] or "") for r in rows]

    def close_admission(self, submission_id: str) -> None:
        """Only on proof: the owner's completion/terminal receipt for this admission, or a refusal before
        commit. Closes the admission and every owner-id alias of it."""
        with self._tx() as db:
            db.execute("UPDATE voice_admissions SET state = 'terminal' WHERE submission_id = ? OR parent = ?",
                       (submission_id, submission_id))

    def release_fence(self, *, session_id: str) -> int:
        """Operator override after checking the thread: marks every pending admission there terminal."""
        with self._tx() as db:
            groups = [r[0] for r in db.execute(
                "SELECT COALESCE(parent, submission_id) FROM voice_admissions WHERE state = 'pending' AND"
                " session_id = ?", (session_id,)).fetchall()]
            released = 0
            for group in set(groups):
                cur = db.execute("UPDATE voice_admissions SET state = 'released' WHERE state = 'pending' AND"
                                 " (submission_id = ? OR parent = ?)", (group, group))
                released += cur.rowcount
            return released

    def record_compaction(self, *, old_session_id: str, new_session_id: str) -> None:
        if not old_session_id or not new_session_id or old_session_id == new_session_id:
            return
        with self._tx() as db:
            # Rewriting an edge (same old session, new successor) must not drop a revoked session out of any alias
            # closure. The edge being replaced (including raw/legacy lineage) and the new one are kept in the
            # append-only lineage_history that the closure walks, so closure-based refusals survive the REPLACE on
            # both sides. Nothing is revoked durably here: revocation is carried FORWARD to successors only (below);
            # predecessors are refused through the closure, never revoked themselves.
            db.execute("INSERT OR IGNORE INTO lineage_history (old_session_id, new_session_id)"
                       " SELECT old_session_id, new_session_id FROM lineage WHERE old_session_id = ?",
                       (old_session_id,))
            db.execute("INSERT OR IGNORE INTO lineage_history (old_session_id, new_session_id) VALUES (?, ?)",
                       (old_session_id, new_session_id))
            db.execute("INSERT OR REPLACE INTO lineage (old_session_id, new_session_id) VALUES (?, ?)",
                       (old_session_id, new_session_id))
            # A successor of a reset/deleted session is revoked too (lineage recorded after the reset), and so is
            # every descendant of that successor already in lineage (lineage written out of order).
            db.execute(f"""
                WITH RECURSIVE heirs(session_id, depth) AS (
                  VALUES (?, 0)
                  UNION SELECT l.new_session_id, h.depth + 1 FROM lineage l JOIN heirs h
                    ON l.old_session_id = h.session_id WHERE h.depth < {LINEAGE_MAX_HOPS:d}
                )
                INSERT OR IGNORE INTO revoked_sessions (session_id, revoked_at)
                SELECT DISTINCT h.session_id, r.revoked_at FROM heirs h JOIN revoked_sessions r ON r.session_id = ?
                """, (new_session_id, old_session_id))  # noqa: S608
            marks = ",".join("?" * len(TERMINAL_STATES))
            db.execute("UPDATE voice_admissions SET session_id = ? WHERE session_id = ? AND state = 'pending'",
                       (new_session_id, old_session_id))
            db.execute("UPDATE calls SET owner_session_id = ? WHERE owner_session_id = ?",
                       (new_session_id, old_session_id))
            db.execute(f"UPDATE calls SET origin_session_id = ? WHERE origin_session_id = ?"  # noqa: S608
                       f" AND status NOT IN ({marks})", (new_session_id, old_session_id, *TERMINAL_STATES))

    def resolve_session(self, session_id: str) -> str:
        current = session_id
        with self._tx() as db:
            for _ in range(64):
                row = db.execute("SELECT new_session_id FROM lineage WHERE old_session_id = ?",
                                 (current,)).fetchone()
                if row is None:
                    break
                current = row["new_session_id"]
        return current

    def revoke_thread(self, *, session_ids: Iterable[str], now: float) -> list[str]:
        ids = [s for s in session_ids if s]
        if not ids:
            return []
        roots = ",".join("(?)" for _ in ids)
        terminal = ",".join("?" * len(TERMINAL_STATES))
        with self._tx() as db:
            aliases = [r[0] for r in db.execute(f"""
                WITH RECURSIVE aliases(session_id) AS (
                  VALUES {roots}
                  UNION SELECT l.new_session_id FROM lineage l JOIN aliases a ON l.old_session_id = a.session_id
                  UNION SELECT l.old_session_id FROM lineage l JOIN aliases a ON l.new_session_id = a.session_id
                )
                SELECT session_id FROM aliases
                """, ids).fetchall()]  # noqa: S608
            marks = ",".join("?" * len(aliases))
            rows = db.execute(f"SELECT call_id FROM calls WHERE status NOT IN ({terminal})"  # noqa: S608
                              f" AND (origin_session_id IN ({marks}) OR owner_session_id IN ({marks}))",
                              (*TERMINAL_STATES, *aliases, *aliases)).fetchall()
            revoked = [r["call_id"] for r in rows]
            db.executemany("UPDATE calls SET status = 'thread_revoked', updated_at = ?, ended_at = ?"
                           " WHERE call_id = ?", [(now, now, c) for c in revoked])
            # A reset/deleted thread also invalidates every scheduled-call route pinned to it (or to any lineage
            # alias of it). There is no silent rebinding: the operator must re-pin and re-approve the route, and
            # the durable revoked_sessions list stops any later approval onto one of these sessions.
            db.executemany("INSERT OR IGNORE INTO revoked_sessions (session_id, revoked_at) VALUES (?, ?)",
                           [(s, now) for s in aliases])
            db.execute(f"UPDATE cron_route_approvals SET revoked_at = ?, revoked_reason = 'thread_reset'"  # noqa: S608
                       f" WHERE revoked_at IS NULL AND session_id IN ({marks})", (now, *aliases))
        return revoked

    def sessions_revoked(self, *session_ids: str | None) -> bool:
        """``True`` if any given session was ever revoked by a thread reset/delete (or a lineage alias of one)."""
        ids = [s for s in session_ids if s]
        if not ids:
            return False
        marks = ",".join("?" * len(ids))
        with self._tx() as db:
            return db.execute(f"SELECT 1 FROM revoked_sessions WHERE session_id IN ({marks}) LIMIT 1",  # noqa: S608
                              ids).fetchone() is not None

    @staticmethod
    def _aliases_revoked(db: sqlite3.Connection, session_id: str) -> bool:
        sql = _ALIAS_CLOSURE.format(roots="(?, 0)", hops=LINEAGE_MAX_HOPS)
        return db.execute(sql + "SELECT 1 FROM revoked_sessions WHERE session_id IN"  # noqa: S608
                          " (SELECT session_id FROM aliases) LIMIT 1", (session_id,)).fetchone() is not None

    def aliases_revoked(self, session_id: str) -> bool:
        """``True`` if the session or ANY session in its two-way lineage alias closure (predecessors, successors and
        their aliases, bounded by ``LINEAGE_MAX_HOPS``) is in ``revoked_sessions``. Independent of the order in
        which resets and lineage were recorded."""
        if not session_id:
            return False
        with self._tx() as db:
            return self._aliases_revoked(db, session_id)

    def status_for(self, call_id: str, origin: Origin) -> dict[str, Any] | None:
        rec = self.get(call_id) if isinstance(call_id, str) else None
        if rec is None:
            return None
        same_session = bool(origin.session_id) and (
            self.resolve_session(origin.session_id) == rec.origin.session_id
            or origin.session_id == rec.origin.session_id)
        same_route = bool(origin.route_key) and origin.route_key == rec.origin.route_key
        if not (same_session or same_route):
            return None
        return {"call_id": rec.call_id, "status": rec.status, "detail": rec.detail,
                "created_at": rec.created_at, "updated_at": rec.updated_at}

    # ── scheduled (cron) calls ────────────────────────────────────────────────────────────────────
    # One durable decision per execution_id (cron_executions PK) plus calls.cron_execution_id UNIQUE. Every
    # decision is made inside one BEGIN IMMEDIATE transaction, so replays, concurrent submits and restarts can
    # only ever observe the first decision. Notice states: awaiting (call outcome pending) | pending | claimed |
    # sent | failed | suppressed | none (no notice for this decision). At most one notice per job_id per route
    # window across executions, the window measured from ``notice_at`` (when a notice was claimed), not from when
    # an execution was created: a notice-eligible decision only becomes ``pending`` if the job has no other
    # ``pending`` row and nothing claimed/sent/failed within the window, and a claim re-checks that.

    @staticmethod
    def _notice_taken(db: sqlite3.Connection, job_id: str, execution_id: str, *, now: float, window_s: float,
                      claiming: bool) -> bool:
        """Whether the route (``job_id``) already used, or is holding, its one notice for this window.

        Taken when another execution of the job claimed, sent or failed a notice with ``notice_at`` (or, when NULL,
        ``updated_at``) inside the window. At decision time (``claiming=False``) any other ``pending`` row of the job also takes it. At claim
        time only an OLDER due row does (``pending``, or ``awaiting`` with a noticeable call outcome; ordered by
        ``created_at`` then ``execution_id``), so the oldest due notice wins and the rest settle as ``none``."""
        # COALESCE: a row claimed by an older controller that does not stamp notice_at counts from its last update.
        if db.execute("SELECT 1 FROM cron_executions WHERE job_id = ? AND execution_id != ?"
                      " AND COALESCE(notice_at, updated_at) > ? AND notice_state IN ('claimed', 'sent', 'failed')"
                      " LIMIT 1",
                      (job_id, execution_id, now - window_s)).fetchone():
            return True
        if not claiming:
            return db.execute("SELECT 1 FROM cron_executions WHERE job_id = ? AND execution_id != ?"
                              " AND notice_state = 'pending' LIMIT 1", (job_id, execution_id)).fetchone() is not None
        marks = ",".join("?" * len(NOTICE_CALL_STATES))
        return db.execute(
            f"SELECT 1 FROM cron_executions me JOIN cron_executions o ON o.job_id = me.job_id"  # noqa: S608
            f" AND o.execution_id != me.execution_id LEFT JOIN calls c ON c.call_id = o.call_id"
            f" WHERE me.execution_id = ? AND (o.notice_state = 'pending' OR (o.notice_state = 'awaiting'"
            f" AND c.status IN ({marks}))) AND (o.created_at < me.created_at OR (o.created_at = me.created_at"
            f" AND o.execution_id < me.execution_id)) LIMIT 1",
            (execution_id, *NOTICE_CALL_STATES)).fetchone() is not None

    def _notice_state(self, db: sqlite3.Connection, job_id: str, execution_id: str, *, now: float,
                      window_s: float) -> str:
        taken = self._notice_taken(db, job_id, execution_id, now=now, window_s=window_s, claiming=False)
        return "none" if taken else "pending"

    @staticmethod
    def _execution(db: sqlite3.Connection, execution_id: str, duplicate: bool) -> ScheduledOutcome | None:
        row = db.execute("SELECT e.*, c.status AS call_status FROM cron_executions e LEFT JOIN calls c"
                         " ON c.call_id = e.call_id WHERE e.execution_id = ?", (execution_id,)).fetchone()
        if row is None:
            return None
        return ScheduledOutcome(row["execution_id"], row["job_id"], row["outcome"], row["reason_code"],
                                row["call_id"], row["call_status"], row["notice_state"], duplicate)

    def scheduled_execution(self, execution_id: str) -> ScheduledOutcome | None:
        with self._tx() as db:
            return self._execution(db, execution_id, True)

    def record_scheduled_refusal(self, *, execution_id: str, job_id: str, reason_code: str, notice: bool,
                                 now: float, window_s: float = 0.0) -> ScheduledOutcome:
        """Persist a refusal as this execution's only decision; a replay returns the first decision instead."""
        with self._tx() as db:
            state = self._notice_state(db, job_id, execution_id, now=now, window_s=window_s) if notice else "none"
            inserted = db.execute(
                "INSERT INTO cron_executions (execution_id, job_id, outcome, reason_code, call_id, notice_state,"
                " created_at, updated_at) VALUES (?,?,'refused',?,NULL,?,?,?) ON CONFLICT(execution_id) DO NOTHING",
                (execution_id, job_id, reason_code, state, now, now)).rowcount == 1
            outcome = self._execution(db, execution_id, not inserted)
        assert outcome is not None
        return outcome

    def create_scheduled_call(self, *, execution_id: str, job_id: str, origin: Origin, recipient: str, reason: str,
                              now: float, max_calls: int, window_s: float, max_queue_depth: int,
                              quiet: bool = False, result_summary: str | None = None,
                              opening_message: str | None = None, target_room_id: str | None = None,
                              origin_room_id: str | None = None, room_policy_fingerprint: str | None = None,
                              direction: str = "rendezvous",
                              ring_settings: RingSettings | None = None) -> ScheduledOutcome:
        """Atomically: return the existing decision, or refuse on bounds, or insert exactly one queued call.

        Precedence: execution_conflict, route_rate_limited, quiet_hours (``quiet``), queue_full."""
        if direction not in ("rendezvous", "ring"):
            raise ValueError("unknown call direction")
        reason_hash = hashlib.sha256(reason.strip().lower().encode()).hexdigest()
        with self._tx() as db:
            existing = self._execution(db, execution_id, True)
            if existing is not None:
                return existing
            code, notice = "", "awaiting"
            if db.execute("SELECT 1 FROM calls WHERE cron_execution_id = ?", (execution_id,)).fetchone():
                code, notice = "execution_conflict", "none"  # a legacy row exists; never add a second one
            elif db.execute("SELECT COUNT(*) FROM calls WHERE cron_job_id = ? AND created_at > ?",
                            (job_id, now - window_s)).fetchone()[0] >= max_calls:
                code, notice = "route_rate_limited", "suppressed"  # the window already had its call
            elif quiet:
                code = "quiet_hours"
                notice = self._notice_state(db, job_id, execution_id, now=now, window_s=window_s)
            elif db.execute("SELECT COUNT(*) FROM calls WHERE status = 'queued'").fetchone()[0] >= max_queue_depth:
                code = "queue_full"
                notice = self._notice_state(db, job_id, execution_id, now=now, window_s=window_s)
            if not code and direction == "ring" and ring_settings is not None:
                budget = self._ring_budget(db, ring_settings, now)
                if budget is not None:
                    code, notice = "route_rate_limited", "suppressed"
            call_id = None
            if not code:
                call_id = "call_" + secrets.token_hex(16)
                db.execute(
                    "INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
                    " origin_route_key, origin_platform, cron_job_id, cron_execution_id, result_summary,"
                    " opening_message, created_at, updated_at, target_room_id, origin_room_id,"
                    " room_policy_fingerprint, direction) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (call_id, "queued", recipient, reason, reason_hash, origin.session_id, origin.route_key,
                     origin.platform, job_id, execution_id, result_summary, opening_message, now, now,
                     target_room_id, origin_room_id, room_policy_fingerprint, direction))
                if direction == "ring" and ring_settings is not None:
                    db.execute("INSERT INTO call_rings (call_id, approved_at, expires_at) VALUES (?,?,?)",
                               (call_id, now, now + ring_settings.request_ttl_s))
                elif direction == "rendezvous":
                    self._require_owner_verify(db, "recent_ring", now)
            db.execute(
                "INSERT INTO cron_executions (execution_id, job_id, outcome, reason_code, call_id, notice_state,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
                (execution_id, job_id, "refused" if code else "queued", code or "queued", call_id, notice, now, now))
            outcome = self._execution(db, execution_id, False)
        assert outcome is not None
        return outcome

    def cancel_scheduled_call(self, call_id: str, *, reason_code: str, notice: bool, now: float,
                              window_s: float = 0.0) -> bool:
        """Dial-time refusal of a scheduled call that has not rung: terminal ``cancelled``, never re-queued."""
        with self._tx() as db:
            cur = db.execute("UPDATE calls SET status = 'cancelled', updated_at = ?, ended_at = ?, detail = ?"
                             " WHERE call_id = ? AND status IN ('queued', 'dialing') AND cron_execution_id IS NOT NULL",
                             (now, now, f"scheduled:{reason_code}", call_id))
            if cur.rowcount != 1:
                return False
            row = db.execute("SELECT execution_id, job_id FROM cron_executions WHERE call_id = ?",
                             (call_id,)).fetchone()
            state = "suppressed"
            if notice and row is not None:
                state = self._notice_state(db, row["job_id"], row["execution_id"], now=now, window_s=window_s)
            db.execute("UPDATE cron_executions SET reason_code = ?, notice_state = ?, updated_at = ?"
                       " WHERE call_id = ? AND notice_state = 'awaiting'", (reason_code, state, now, call_id))
            return True

    def pending_cron_notices(self, *, limit: int = 5) -> list[tuple[str, str, str | None]]:
        """(execution_id, job_id, call_id) whose single notice is due and not yet claimed, oldest first."""
        marks = ",".join("?" * len(NOTICE_CALL_STATES))
        with self._tx() as db:
            rows = db.execute(
                f"SELECT e.execution_id, e.job_id, e.call_id FROM cron_executions e LEFT JOIN calls c"  # noqa: S608
                f" ON c.call_id = e.call_id WHERE e.notice_state = 'pending' OR (e.notice_state = 'awaiting'"
                f" AND c.status IN ({marks})) ORDER BY e.created_at, e.execution_id LIMIT ?",
                (*NOTICE_CALL_STATES, limit)).fetchall()
        return [(r["execution_id"], r["job_id"], r["call_id"]) for r in rows]

    def claim_cron_notice(self, execution_id: str, *, now: float, settle: str = "claimed",
                          window_s: float = 0.0) -> bool:
        """Atomically take the one notice of an execution (``settle='suppressed'`` drops it instead).

        At most once: after a successful claim the notice is never offered again, even if sending then fails.
        A claim also settles the notice as ``none`` (returning ``False``) when another execution of the same job
        claimed, sent or failed a notice whose ``notice_at`` is within ``window_s`` of ``now``, or holds an older
        due notice; this is where call *outcomes* (``awaiting`` rows) are held to the one-notice-per-route-window
        bound. A successful claim stamps ``notice_at = now``."""
        if settle not in ("claimed", "suppressed"):
            raise ValueError("unknown notice settlement")
        marks = ",".join("?" * len(NOTICE_CALL_STATES))
        with self._tx() as db:
            row = db.execute("SELECT job_id FROM cron_executions WHERE execution_id = ?", (execution_id,)).fetchone()
            if settle == "claimed" and row is not None and self._notice_taken(
                    db, row["job_id"], execution_id, now=now, window_s=window_s, claiming=True):
                settle = "none"
            cur = db.execute(
                f"UPDATE cron_executions SET notice_state = ?, updated_at = ?, notice_at = COALESCE(?, notice_at)"  # noqa: S608
                f" WHERE execution_id = ? AND (notice_state = 'pending' OR (notice_state = 'awaiting' AND EXISTS"
                f" (SELECT 1 FROM calls WHERE calls.call_id = cron_executions.call_id AND calls.status IN ({marks}))))",
                (settle, now, now if settle == "claimed" else None, execution_id, *NOTICE_CALL_STATES))
            if cur.rowcount != 1 or settle != "claimed":
                return False
            db.execute("UPDATE calls SET fallback_sent = 1 WHERE call_id ="
                       " (SELECT call_id FROM cron_executions WHERE execution_id = ?)", (execution_id,))
            return True

    def finish_cron_notice(self, execution_id: str, *, sent: bool, now: float) -> None:
        with self._tx() as db:
            db.execute("UPDATE cron_executions SET notice_state = ?, updated_at = ? WHERE execution_id = ?"
                       " AND notice_state = 'claimed'", ("sent" if sent else "failed", now, execution_id))

    def approve_cron_route(self, job_id: str, *, fingerprint: str, session_id: str, now: float) -> None:
        """Operator action: record the approved fingerprint of a calling route. A route can never be approved onto
        a session whose two-way lineage alias closure (the session itself included) contains a session that a
        thread reset/delete revoked, nor onto one whose lineage loops or exceeds ``LINEAGE_MAX_HOPS`` (which
        ``check_route`` reports as ``route_ambiguous``)."""
        with self._tx() as db:
            row = db.execute("SELECT session_id, revoked_at, revoked_reason FROM cron_route_approvals WHERE job_id = ?",
                             (job_id,)).fetchone()
            if (row is not None and row["revoked_at"] is not None and row["revoked_reason"] != "operator"
                    and row["session_id"] == session_id):
                raise InvalidTransition("route thread was reset; pin the current thread and approve again")
            if self._aliases_revoked(db, session_id):
                raise InvalidTransition("route thread was reset; pin the current thread and approve again")
            if self._walk(db, session_id)[1] is None:
                raise InvalidTransition("route thread lineage loops or is too long; pin the current thread")
            db.execute("INSERT INTO cron_route_approvals (job_id, fingerprint, session_id, approved_at) VALUES"
                       " (?,?,?,?) ON CONFLICT(job_id) DO UPDATE SET fingerprint = excluded.fingerprint,"
                       " session_id = excluded.session_id, approved_at = excluded.approved_at, revoked_at = NULL,"
                       " revoked_reason = NULL", (job_id, fingerprint, session_id, now))

    def revoke_cron_route(self, job_id: str, *, now: float) -> bool:
        """Operator kill switch: withdraw a route's store approval at once. ``False`` if nothing live to revoke.
        A thread-reset revocation keeps its reason; re-approving later needs ``approve_cron_route`` again."""
        with self._tx() as db:
            return db.execute("UPDATE cron_route_approvals SET revoked_at = ?, revoked_reason = 'operator'"
                              " WHERE job_id = ? AND revoked_at IS NULL", (now, job_id)).rowcount == 1

    def cron_route_approval(self, job_id: str) -> dict[str, Any] | None:
        with self._tx() as db:
            row = db.execute("SELECT * FROM cron_route_approvals WHERE job_id = ?", (job_id,)).fetchone()
        return None if row is None else dict(row)

    def resolve_session_strict(self, session_id: str) -> str | None:
        """Follow compaction lineage to the tip, or ``None`` if the chain loops or is implausibly long."""
        return self.session_chain(session_id)[1]

    def session_chain(self, session_id: str) -> tuple[list[str], str | None]:
        """Every session walked from ``session_id`` along compaction lineage (itself first), and the tip, or
        ``None`` as the tip if the chain loops or is implausibly long (the walked sessions are still returned)."""
        with self._tx() as db:
            return self._walk(db, session_id)

    @staticmethod
    def _walk(db: sqlite3.Connection, session_id: str) -> tuple[list[str], str | None]:
        chain = [session_id]
        for _ in range(LINEAGE_MAX_HOPS):
            row = db.execute("SELECT new_session_id FROM lineage WHERE old_session_id = ?", (chain[-1],)).fetchone()
            if row is None:
                return chain, chain[-1]
            if row["new_session_id"] in chain:
                return chain, None
            chain.append(row["new_session_id"])
        return chain, None

    # ── utterance / reply ledger ──────────────────────────────────────────────────────────────────

    def add_utterance(self, call_id: str, *, seq: int, text: str, now: float) -> UtteranceRecord:
        utterance_id = f"utt_{call_id.removeprefix('call_')}_{seq}"
        with self._tx() as db:
            cur = db.execute("INSERT OR IGNORE INTO utterances (utterance_id, call_id, seq, text, state,"
                             " created_at) VALUES (?,?,?,?,?,?)",
                             (utterance_id, call_id, seq, text, "recorded", now))
            row = db.execute("SELECT * FROM utterances WHERE utterance_id = ?", (utterance_id,)).fetchone()
        return UtteranceRecord(utterance_id, call_id, seq, row["state"], duplicate=cur.rowcount == 0)

    def mark_utterance(self, utterance_id: str, state: str) -> None:
        if state not in ("submitted", "answered", "unconfirmed", "redirected", "dropped", "failed"):
            raise ValueError("unknown utterance state")
        with self._tx() as db:
            db.execute("UPDATE utterances SET state = ? WHERE utterance_id = ?", (state, utterance_id))

    def utterance(self, utterance_id: str) -> UtteranceRecord | None:
        with self._tx() as db:
            row = db.execute("SELECT * FROM utterances WHERE utterance_id = ?", (utterance_id,)).fetchone()
        return None if row is None else UtteranceRecord(row["utterance_id"], row["call_id"], row["seq"],
                                                        row["state"])

    def record_reply(self, call_id: str, utterance_id: str, *, generated: str, spoken_chars: int,
                     interrupted: bool, withheld: bool, now: float = 0.0) -> None:
        heard = "" if withheld else generated[: max(0, spoken_chars)]
        with self._tx() as db:
            db.execute("INSERT INTO replies (call_id, utterance_id, generated, heard, interrupted, withheld,"
                       " created_at) VALUES (?,?,?,?,?,?,?)",
                       (call_id, utterance_id, generated, heard, int(interrupted), int(withheld), now))

    def mark_reply_completed(self, call_id: str, utterance_id: str) -> None:
        """Mark a reply cut by an unconfirmed partial as completed once its resumed remainder finishes."""
        with self._tx() as db:
            db.execute(
                "UPDATE replies SET heard = generated, interrupted = 0"
                " WHERE id = (SELECT MAX(id) FROM replies WHERE call_id = ? AND utterance_id = ?)",
                (call_id, utterance_id),
            )

    def replies(self, call_id: str) -> list[dict[str, Any]]:
        with self._tx() as db:
            rows = db.execute("SELECT * FROM replies WHERE call_id = ? ORDER BY id", (call_id,)).fetchall()
        return [{"utterance_id": r["utterance_id"], "heard": r["heard"], "interrupted": bool(r["interrupted"]),
                 "withheld": bool(r["withheld"])} for r in rows]

    def utterances(self, call_id: str) -> list[dict[str, Any]]:
        with self._tx() as db:
            rows = db.execute("SELECT * FROM utterances WHERE call_id = ? ORDER BY seq", (call_id,)).fetchall()
        return [{"utterance_id": r["utterance_id"], "text": r["text"], "state": r["state"]} for r in rows]
