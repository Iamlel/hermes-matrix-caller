"""Offline regressions for the one-shot owner-call queue and tool gate."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, patch

from matrix_caller import plugin
from matrix_caller.config import ConfigError, load_settings
from matrix_caller.controller import CallController, _Call
from matrix_caller.store import CallRecord, CallStore, Origin, TrialApprovalError
from matrix_caller.transport.base import CallHandle

TRIAL_ID = "0123456789abcdef" * 2
RECIPIENT = "test-owner"
ORIGIN = Origin("test-session", "agent:main:matrix:group:!thread:example.invalid", "matrix")
APPROVED_AT = 1_000.0
REASON = "synthetic call request"


def _owner_settings() -> dict[str, Any]:
    return {
        "owner_trial_id": TRIAL_ID,
        "transport": "matrixrtc",
        "auth": {"mode": "env"},
        "allowed_origin_platforms": ["matrix"],
        "default_recipient": RECIPIENT,
        "recipients": {RECIPIENT: {
            "matrix_user_id": "@test-owner:example.invalid",
            "room_id": "!call:example.invalid",
            "device_id": "TEST_DEVICE",
            "rtc_mode": "native",
        }},
    }


class TestOwnerCallClearance(TestCase):
    def setUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.store = CallStore(directory / "data" / "calls.db")

    def _approve(self, *, now: float = APPROVED_AT) -> float:
        return self.store.approve_owner_trial(TRIAL_ID, recipient=RECIPIENT, now=now)

    def _reserve(self, *, now: float, trial_id: str = TRIAL_ID, recipient: str = RECIPIENT,
                 reason: str = REASON) -> CallRecord:
        return self.store.create_call(ORIGIN, recipient=recipient, reason=reason, now=now,
                                      owner_trial_id=trial_id)

    def _claim(self, *, now: float) -> CallRecord | None:
        return self.store.claim_next(now=now, owner_trial_id=TRIAL_ID, max_trial_queue_age_s=45.0)

    def _assert_status(self, call_id: str, status: str) -> None:
        record = self.store.get(call_id)
        assert record is not None
        self.assertEqual(record.status, status)

    def test_reservation_requires_matching_approval(self) -> None:
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT)

        self.assertEqual(self._approve(), APPROVED_AT + 180.0)
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 1, trial_id="f" * 32)
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 1, recipient="wrong-recipient")
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT - 1)

        self.assertEqual(self._reserve(now=APPROVED_AT + 1).status, "queued")

    def test_only_owner_claim_can_use_reservation_and_cannot_reuse_it(self) -> None:
        self._approve()
        queued = self._reserve(now=APPROVED_AT + 1)
        self.assertIsNone(self.store.claim_next(now=APPROVED_AT + 2))
        self._assert_status(queued.call_id, "queued")
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 2)

        claimed = self._claim(now=APPROVED_AT + 3)
        assert claimed is not None
        self.assertEqual((claimed.call_id, claimed.status), (queued.call_id, "dialing"))
        self.store.transition(queued.call_id, "missed", now=APPROVED_AT + 4)

        self.assertIsNone(self._claim(now=APPROVED_AT + 5))
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 5, reason="a different request")
        with self.assertRaises(TrialApprovalError):
            self._approve(now=APPROVED_AT + 5)

    def test_approval_is_not_renewable_even_after_expiry(self) -> None:
        expires_at = self._approve()
        with self.assertRaises(TrialApprovalError):
            self._approve(now=APPROVED_AT + 1)
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=expires_at)
        with self.assertRaises(TrialApprovalError):
            self._approve(now=expires_at + 1)

    def test_stale_reservation_is_cancelled_while_approval_is_still_fresh(self) -> None:
        self._approve()
        queued = self._reserve(now=APPROVED_AT + 1)

        self.assertIsNone(self._claim(now=APPROVED_AT + 47))
        self._assert_status(queued.call_id, "cancelled")
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 48)

    def test_recent_reservation_is_cancelled_when_approval_expires(self) -> None:
        expires_at = self._approve()
        queued = self._reserve(now=expires_at - 1)

        self.assertIsNone(self._claim(now=expires_at))
        self._assert_status(queued.call_id, "cancelled")

    def test_owner_claim_cancels_unbound_rows_and_selects_only_the_reservation(self) -> None:
        legacy = self.store.create_call(ORIGIN, recipient=RECIPIENT, reason="legacy request", now=APPROVED_AT - 1)
        with self.assertRaises(TrialApprovalError):
            self._approve()
        self.assertIsNone(self._claim(now=APPROVED_AT))
        self._assert_status(legacy.call_id, "cancelled")

        self._approve(now=APPROVED_AT + 1)
        unbound = self.store.create_call(ORIGIN, recipient=RECIPIENT, reason="unbound request", now=APPROVED_AT + 2)
        queued = self._reserve(now=APPROVED_AT + 3)
        claimed = self._claim(now=APPROVED_AT + 4)
        assert claimed is not None
        self.assertEqual(claimed.call_id, queued.call_id)
        self._assert_status(unbound.call_id, "cancelled")

    def test_live_call_then_pending_admission_on_terminal_call_blocks_approval(self) -> None:
        earlier_origin = Origin("other-session", "agent:main:matrix:group:!other:example.invalid", "matrix")
        earlier = self.store.create_call(earlier_origin, recipient="other-recipient", reason=REASON, now=1)
        self.store.claim_next(now=2)
        self._assert_status(earlier.call_id, "dialing")
        with self.assertRaises(TrialApprovalError):
            self._approve(now=3)

        self.assertTrue(self.store.open_admission(earlier.call_id, "test-admission",
                                                  session_id=earlier_origin.session_id,
                                                  route_key=earlier_origin.route_key, now=4))
        self.store.transition(earlier.call_id, "cancelled", now=5)
        with self.assertRaises(TrialApprovalError):
            self._approve()

        self.store.close_admission("test-admission")
        self.assertEqual(self._approve(), APPROVED_AT + 180.0)

    def test_reservation_does_not_coalesce_with_an_old_unbound_call(self) -> None:
        earlier = self.store.create_call(ORIGIN, recipient=RECIPIENT, reason=REASON, now=APPROVED_AT - 10)
        self.store.claim_next(now=APPROVED_AT - 2)
        self.store.transition(earlier.call_id, "missed", now=APPROVED_AT - 1)

        self._approve()
        queued = self._reserve(now=APPROVED_AT + 1)
        self.assertNotEqual(queued.call_id, earlier.call_id)
        self.assertFalse(queued.duplicate)
        self.assertEqual(queued.status, "queued")

    def test_owner_restart_aborts_queued_calls_without_reopening_clearance(self) -> None:
        self._approve()
        queued = self._reserve(now=APPROVED_AT + 1)
        unbound = self.store.create_call(ORIGIN, recipient=RECIPIENT, reason="unbound request", now=APPROVED_AT + 2)

        self.store = CallStore(self.store.path)
        aborted = self.store.recover_after_restart(now=APPROVED_AT + 3, keep_queued=False)
        self.assertCountEqual(aborted, [queued.call_id, unbound.call_id])
        self._assert_status(queued.call_id, "aborted_restart")
        self._assert_status(unbound.call_id, "aborted_restart")
        self.assertIsNone(self._claim(now=APPROVED_AT + 4))
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=APPROVED_AT + 4)
        with self.assertRaises(TrialApprovalError):
            self._approve(now=APPROVED_AT + 4)

    def test_owner_restart_seals_unreserved_approval(self) -> None:
        expires_at = self._approve()
        restarted = CallStore(self.store.path)
        self.assertEqual(restarted.recover_after_restart(now=APPROVED_AT + 1, keep_queued=False), [])

        retry_at = APPROVED_AT + 2
        self.assertLess(retry_at, expires_at)
        with self.assertRaises(TrialApprovalError):
            self._reserve(now=retry_at)
        with self.assertRaises(TrialApprovalError):
            self._approve(now=retry_at)

    def test_concurrent_reservations_have_one_winner(self) -> None:
        self._approve()
        other_store = CallStore(self.store.path)
        start_together = Barrier(2, timeout=5.0)

        def reserve(store: CallStore, reason: str) -> CallRecord | None:
            start_together.wait()
            try:
                return store.create_call(ORIGIN, recipient=RECIPIENT, reason=reason, now=APPROVED_AT + 1,
                                         owner_trial_id=TRIAL_ID)
            except TrialApprovalError:
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            attempts = (workers.submit(reserve, self.store, "first request"),
                        workers.submit(reserve, other_store, "second request"))
            outcomes = [attempt.result(timeout=15.0) for attempt in attempts]

        self.assertEqual(outcomes.count(None), 1)
        winner, = [outcome for outcome in outcomes if outcome is not None]
        claimed = self._claim(now=APPROVED_AT + 2)
        assert claimed is not None
        self.assertEqual(claimed.call_id, winner.call_id)

    def test_plugin_passes_trial_id_and_reports_gate_refusal(self) -> None:
        context = SimpleNamespace(session_surface=lambda: "matrix", current_cron_execution=lambda: None)
        caller = plugin.CallerPlugin(context, load_settings(_owner_settings()), None, lambda: self.store)
        refusal = TrialApprovalError("test owner clearance refusal")

        with (
            patch.object(plugin, "_route_key", return_value=ORIGIN.route_key),
            patch.object(self.store, "create_call", side_effect=refusal) as create_call,
        ):
            result = json.loads(caller.call_me({"reason": REASON}, session_id=ORIGIN.session_id))

        create_call.assert_called_once()
        self.assertEqual(create_call.call_args.kwargs["owner_trial_id"], TRIAL_ID)
        self.assertEqual(result, {"error": str(refusal)})


class TestOwnerRendezvous(TestCase):
    def test_only_owner_rendezvous_deadline_counts_time_in_queue(self) -> None:
        record = CallRecord(
            "test-call", "dialing", RECIPIENT, REASON, ORIGIN,
            created_at=APPROVED_AT + 1, updated_at=APPROVED_AT + 31,
        )
        for trial_id, expected in ((TRIAL_ID, "missed"), (None, "answered")):
            with self.subTest(owner_trial=trial_id is not None):
                settings = load_settings({**_owner_settings(), "owner_trial_id": trial_id})
                now = record.created_at + settings.limits.ring_timeout_s + 1
                store = Mock(spec=CallStore)
                store.get.return_value = record
                controller = CallController(
                    store=store, settings=settings, verifier=Mock(demo=False), transport=Mock(),
                    prompts=Mock(), digit_recognizer_factory=None, stt_factory=None, synth=None,
                    info=None, bridge=None, clock=Mock(return_value=now),
                )
                handle = CallHandle("test-connection")
                handle.emit("answered")
                call = _Call(record, handle)

                outcome = asyncio.run(asyncio.wait_for(controller._await_answer(call), timeout=2.0))

                self.assertEqual(outcome, expected)
                self.assertEqual(handle.events.empty(), trial_id is None)


class TestOwnerTrialSettings(TestCase):
    def test_trial_id_is_optional_and_accepted_for_native_matrix(self) -> None:
        settings = _owner_settings()
        self.assertEqual(load_settings(settings).owner_trial_id, TRIAL_ID)
        del settings["owner_trial_id"]
        self.assertIsNone(load_settings(settings).owner_trial_id)

    def test_owner_settings_reject_invalid_ids_or_broader_scope(self) -> None:
        settings = _owner_settings()
        native = settings["recipients"][RECIPIENT]
        invalid = {
            "uppercase": {"owner_trial_id": TRIAL_ID.upper()},
            "short": {"owner_trial_id": TRIAL_ID[:-1]},
            "non-hex": {"owner_trial_id": "g" * 32},
            "sticky": {"recipients": {RECIPIENT: {**native, "rtc_mode": "sticky"}}},
            "second-recipient": {"recipients": {
                RECIPIENT: native,
                "second": {**native, "matrix_user_id": "@second:example.invalid"},
            }},
            "demo-auth": {"auth": {"mode": "demo"}},
            "extra-origin": {"allowed_origin_platforms": ["matrix", "telegram"]},
            "cron": {"cron_routes": {"test-job": {"session_id": ORIGIN.session_id, "recipient": RECIPIENT}}},
        }
        for case, override in invalid.items():
            with self.subTest(case=case), self.assertRaises(ConfigError):
                load_settings({**settings, **override})
