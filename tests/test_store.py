"""Behavior: call state is durable, transactional, origin-scoped and never resurrects authentication."""

import os
import re
import stat

import pytest

from matrix_caller.store import LIVE_STATES, CallStore, InvalidTransition, Origin

ORIGIN = Origin(session_id="sess_A", route_key="agent:main:telegram:dm:1:10", platform="matrix")
OTHER = Origin(session_id="sess_B", route_key="agent:main:telegram:dm:1:11", platform="matrix")


@pytest.fixture
def store(tmp_path):
    return CallStore(tmp_path / "data" / "calls.db")


def test_create_returns_opaque_id_and_queued_status(store):
    rec = store.create_call(ORIGIN, recipient="primary", reason="job done", now=100.0)
    assert re.fullmatch(r"call_[0-9a-f]{32}", rec.call_id)
    assert rec.status == "queued" and not rec.duplicate
    assert store.get(rec.call_id).origin == ORIGIN


def test_duplicate_requests_within_window_coalesce(store):
    a = store.create_call(ORIGIN, recipient="primary", reason="job done", now=100.0, dedupe_window_s=120)
    b = store.create_call(ORIGIN, recipient="primary", reason="job done", now=150.0, dedupe_window_s=120)
    c = store.create_call(ORIGIN, recipient="primary", reason="job done", now=400.0, dedupe_window_s=120)
    assert b.call_id == a.call_id and b.duplicate
    assert c.call_id != a.call_id


def test_dedupe_does_not_swallow_requests_after_aborted_or_failed_calls(store):
    a = store.create_call(ORIGIN, recipient="d", reason="r", now=1)
    store.claim_next(now=2)
    store.recover_after_restart(now=3)
    b = store.create_call(ORIGIN, recipient="d", reason="r", now=4)
    assert b.call_id != a.call_id and not b.duplicate
    store.claim_next(now=5)
    store.transition(b.call_id, "missed", now=6)
    c = store.create_call(ORIGIN, recipient="d", reason="r", now=7)
    assert c.call_id == b.call_id and c.duplicate  # no re-ringing right after a missed call


def test_one_cron_execution_yields_one_call(store):
    a = store.create_call(ORIGIN, recipient="d", reason="r1", now=1, cron_execution_id="exec_9")
    b = store.create_call(ORIGIN, recipient="d", reason="other text", now=500, cron_execution_id="exec_9")
    assert a.call_id == b.call_id and b.duplicate


def test_claim_respects_single_active_call(store):
    a = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.create_call(OTHER, recipient="d", reason="2", now=2)
    first = store.claim_next(now=3)
    assert first.call_id == a.call_id and first.status == "dialing"
    assert store.claim_next(now=4) is None  # one live call at a time
    store.transition(a.call_id, "missed", now=5)
    assert store.claim_next(now=6) is not None


def test_live_binding_lookup_by_session_or_route_and_lease(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    assert store.live_binding(session_id="sess_A", route_key="", now=1) is None  # queued is not live
    store.claim_next(now=2)
    store.heartbeat(now=2)
    assert store.live_binding(session_id="sess_A", route_key="", now=3).call_id == rec.call_id
    assert store.live_binding(session_id="", route_key=ORIGIN.route_key, now=3).call_id == rec.call_id
    assert store.live_binding(session_id="sess_B", route_key=OTHER.route_key, now=3) is None
    assert store.live_binding(session_id="sess_A", route_key="", now=2 + 120) is None  # lease expired


def test_compaction_lineage_moves_binding_to_new_session(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    store.heartbeat(now=2)
    store.record_compaction(old_session_id="sess_A", new_session_id="sess_A2")
    assert store.get(rec.call_id).origin.session_id == "sess_A2"
    assert store.live_binding(session_id="sess_A2", route_key="", now=3).call_id == rec.call_id
    assert store.resolve_session("sess_A") == "sess_A2"


def test_reset_or_delete_revokes_live_and_queued_calls(store):
    live = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    queued = store.create_call(ORIGIN, recipient="d", reason="2", now=3)
    revoked = store.revoke_thread(session_ids=["sess_A"], now=4)
    assert set(revoked) == {live.call_id, queued.call_id}
    assert store.get(live.call_id).status == "thread_revoked"
    assert store.get(queued.call_id).status == "thread_revoked"


def test_restart_recovery_aborts_every_nonterminal_call(store, tmp_path):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    store.transition(rec.call_id, "ringing", now=3)
    store.transition(rec.call_id, "authenticating", now=4)
    store.transition(rec.call_id, "active", now=5)
    reopened = CallStore(tmp_path / "data" / "calls.db")
    assert reopened.recover_after_restart(now=6) == [rec.call_id]
    assert reopened.get(rec.call_id).status == "aborted_restart"
    assert reopened.live_binding(session_id="sess_A", route_key="", now=6) is None
    with pytest.raises(InvalidTransition):
        reopened.transition(rec.call_id, "active", now=7)


def test_invalid_transitions_are_refused(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    with pytest.raises(InvalidTransition):
        store.transition(rec.call_id, "active", now=2)  # cannot skip dialing/ringing/auth


def test_status_is_origin_scoped(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    assert store.status_for(rec.call_id, ORIGIN)["status"] == "queued"
    assert store.status_for(rec.call_id, OTHER) is None
    assert store.status_for("call_" + "0" * 32, ORIGIN) is None


def test_utterance_ledger_is_idempotent(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    first = store.add_utterance(rec.call_id, seq=1, text="hello", now=2)
    again = store.add_utterance(rec.call_id, seq=1, text="hello", now=3)
    assert first.utterance_id == again.utterance_id and again.duplicate
    store.mark_utterance(first.utterance_id, "unconfirmed")
    assert store.utterance(first.utterance_id).state == "unconfirmed"
    store.record_reply(rec.call_id, first.utterance_id, generated="Long answer here.", spoken_chars=4,
                       interrupted=True, withheld=False)
    reply = store.replies(rec.call_id)[0]
    assert reply["heard"] == "Long" and reply["interrupted"]


def test_database_files_are_private(store, tmp_path):
    store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    db = tmp_path / "data" / "calls.db"
    assert stat.S_IMODE(os.stat(db).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(db.parent).st_mode) == 0o700


def test_live_states_constant():
    assert set(LIVE_STATES) == {"dialing", "ringing", "authenticating", "active", "ending"}


def test_pending_voice_admission_fences_thread_after_hangup_and_lease_expiry(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    store.heartbeat(now=2)
    store.open_admission(rec.call_id, "utt_x_1", session_id="sess_A", route_key=ORIGIN.route_key, now=3)
    store.transition(rec.call_id, "ringing", now=4)
    store.transition(rec.call_id, "missed", now=5)  # call over
    far_future = 10_000.0  # controller lease long expired
    assert store.voice_fence(session_id="sess_A", route_key="", now=far_future) is not None
    assert store.voice_fence(session_id="", route_key=ORIGIN.route_key, now=far_future) is not None
    assert store.voice_fence(session_id="sess_B", route_key=OTHER.route_key, now=far_future) is None
    store.close_admission("utt_x_1")  # proven terminal (owner message.complete)
    assert store.voice_fence(session_id="sess_A", route_key="", now=far_future) is None


def test_fence_follows_compaction_and_operator_release(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.open_admission(rec.call_id, "utt_y_1", session_id="sess_A", route_key="", now=2)
    store.record_compaction(old_session_id="sess_A", new_session_id="sess_A2")
    assert store.voice_fence(session_id="sess_A2", route_key="", now=3) is not None
    assert store.release_fence(session_id="sess_A2") == 1
    assert store.voice_fence(session_id="sess_A2", route_key="", now=3) is None


def test_live_call_still_fences_via_voice_fence(store):
    store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    store.heartbeat(now=2)
    assert store.voice_fence(session_id="sess_A", route_key="", now=3).startswith("live_call:")



def test_target_alias_fence_closes_with_its_admission(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.open_admission(rec.call_id, "utt_q_1", session_id="sess_A", route_key="", now=2)
    store.bind_admission_target("utt_q_1", requested_session_id="S_tip", owner_session_id="S_root",
                                require_active=False)
    assert store.voice_fence(session_id="S_root", route_key="", now=3) is not None
    assert store.voice_fence(session_id="S_tip", route_key="", now=3) is not None
    assert store.pending_admissions(rec.call_id) == ["utt_q_1"]
    store.close_admission("utt_q_1")
    assert store.voice_fence(session_id="S_root", route_key="", now=3) is None
    assert store.voice_fence(session_id="S_tip", route_key="", now=3) is None
    assert store.voice_fence(session_id="sess_A", route_key="", now=3) is None


def test_live_call_fences_owner_session_alias(store):
    rec = store.create_call(ORIGIN, recipient="d", reason="1", now=1)
    store.claim_next(now=2)
    store.open_admission(rec.call_id, "open_a", session_id="sess_A", route_key="", now=2)
    store.bind_admission_target("open_a", requested_session_id="sess_A", owner_session_id="S_root",
                                require_active=False)
    store.close_admission("open_a")
    assert store.voice_fence(session_id="S_root", route_key="", now=3).startswith("live_call:")


def test_reset_revokes_queued_compaction_ancestor_and_active_owner_alias(store):
    queued = store.create_call(ORIGIN, recipient="d", reason="queued", now=1)
    store.record_compaction(old_session_id="sess_A", new_session_id="S_tip")
    assert store.revoke_thread(session_ids=["S_tip"], now=2) == [queued.call_id]
    active = store.create_call(ORIGIN, recipient="d", reason="active", now=3)
    store.claim_next(now=4)
    store.open_admission(active.call_id, "owner_alias", session_id="sess_A", route_key="", now=5)
    store.bind_admission_target("owner_alias", requested_session_id="S_tip", owner_session_id="S_owner",
                                require_active=False)
    assert store.revoke_thread(session_ids=["S_owner"], now=6) == [active.call_id]
    assert store.pending_admissions(active.call_id) == ["owner_alias"]
