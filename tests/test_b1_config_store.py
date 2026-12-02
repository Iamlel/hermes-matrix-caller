"""Config blocks, schema v3 migration, durable rings, inbound calls, restart recovery and cron fingerprints."""

import dataclasses
import sqlite3
import time

import pytest

from b1_support import BOT, BOT_DEVICE, OWNER, ROOM_CLASSIC, ROOM_V12, ROOM_V12_DASH_UNDER, b64key, dm_key
from matrix_caller import scheduled_calls
from matrix_caller.config import ConfigError, EligibleRoom, RingSettings, load_settings
from matrix_caller.eligible import bound_origin, policy_fingerprint
from matrix_caller.plugin import SETTINGS_KEYS
from matrix_caller.scheduled_calls import ScheduledCalls, route_fingerprint
from matrix_caller.store import SCHEMA_VERSION, CallStore, Origin, TrialApprovalError

KEY = b64key()
RTC = {"server_name": "example.org", "origin": "https://matrix.example.org:8448",
       "sfu_url": "wss://matrix.example.org:8448/livekit/sfu", "assignment_file": "rtc-native/room.json"}
ROUTE = dm_key(ROOM_V12)


def raw(**over):
    base = {"recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12, "device_id": "PHONE",
                                     "rtc_mode": "native"}},
            "default_recipient": "owner", "rtc": dict(RTC),
            "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True}],
            "ring": {"enabled": True, "inbound": True}}
    base.update(over)
    return base


# ── config ────────────────────────────────────────────────────────────────────────────────────────────────


def test_new_top_level_keys_are_known_to_the_plugin_and_loader():
    assert {"eligible_rooms", "ring"} <= set(SETTINGS_KEYS)
    settings = load_settings(raw())
    assert settings.eligible_rooms == (EligibleRoom(ROOM_V12, True),)
    assert settings.ring == RingSettings(enabled=True, inbound=True)
    legacy = load_settings({k: v for k, v in raw().items() if k not in ("eligible_rooms", "ring")})
    assert legacy.eligible_rooms == () and legacy.ring == RingSettings() and not legacy.ring.enabled


def test_ring_defaults_and_bounds():
    ring = RingSettings()
    assert (ring.enabled, ring.request_ttl_s, ring.max_per_hour, ring.max_per_day, ring.decline_cooldown_s,
            ring.inbound) == (False, 90.0, 3, 10, 600.0, False)
    for key, bad in (("request_ttl_s", 29), ("request_ttl_s", 121), ("max_per_hour", 0), ("max_per_hour", 7),
                     ("max_per_day", 0), ("max_per_day", 25), ("decline_cooldown_s", -1),
                     ("decline_cooldown_s", 86401), ("enabled", "yes"), ("inbound", 1), ("max_per_day", True)):
        with pytest.raises(ConfigError):
            load_settings(raw(ring={"enabled": True, key: bad}))
    with pytest.raises(ConfigError):
        load_settings(raw(ring={"enabled": True, "surprise": 1}))
    ok = load_settings(raw(ring={"enabled": True, "request_ttl_s": 30, "max_per_hour": 6, "max_per_day": 24,
                                 "decline_cooldown_s": 0}))
    assert (ok.ring.request_ttl_s, ok.ring.max_per_hour, ok.ring.decline_cooldown_s) == (30.0, 6, 0.0)


def test_eligible_room_flags_can_only_be_true_and_policy_values_are_fixed():
    for flag in ("require_e2ee", "require_invite_only", "require_non_federating"):
        for bad in (False, "true", 1, None):
            with pytest.raises(ConfigError):
                load_settings(raw(eligible_rooms=[{"room_id": ROOM_V12, "enabled": True, flag: bad}]))
        assert load_settings(raw(eligible_rooms=[{"room_id": ROOM_V12, "enabled": True, flag: True}]))
    for key, bad in (("participant_policy", "group"), ("context_scope", "any"), ("enabled", "true"),
                     ("room_id", "not-a-room"), ("surprise", 1)):
        entry = {"room_id": ROOM_V12, "enabled": True}
        entry[key] = bad
        with pytest.raises(ConfigError):
            load_settings(raw(eligible_rooms=[entry]))
    with pytest.raises(ConfigError):
        load_settings(raw(eligible_rooms={"room_id": ROOM_V12}))


def test_duplicate_and_prefix_ambiguous_rooms_are_refused():
    with pytest.raises(ConfigError, match="duplicate"):
        load_settings(raw(eligible_rooms=[{"room_id": ROOM_V12}, {"room_id": ROOM_V12}]))
    with pytest.raises(ConfigError, match="ambiguous"):
        load_settings(raw(eligible_rooms=[{"room_id": "!a:example.org"}, {"room_id": "!a:example.org:b"}]))
    two = load_settings(raw(eligible_rooms=[{"room_id": ROOM_V12, "enabled": True}, {"room_id": ROOM_CLASSIC}]))
    assert len(two.eligible_rooms) == 2


def test_ring_needs_an_enabled_eligible_room():
    with pytest.raises(ConfigError):
        load_settings(raw(eligible_rooms=[{"room_id": ROOM_V12, "enabled": False}]))
    base = {k: v for k, v in raw().items() if k not in ("eligible_rooms", "ring")}
    with pytest.raises(ConfigError):
        load_settings({**base, "ring": {"enabled": True}})


def test_recipient_master_key_is_validated_and_excludes_a_pinned_device():
    def recipient(**fields):
        entry = {"matrix_user_id": OWNER, "room_id": ROOM_V12, "rtc_mode": "native", **fields}
        return {"recipients": {"owner": entry}, "default_recipient": "owner", "rtc": dict(RTC)}

    ok = load_settings(recipient(owner_master_key=KEY)).recipients["owner"]
    assert ok.owner_master_key == KEY and ok.device_id == ""
    with pytest.raises(ConfigError, match="mutually exclusive"):
        load_settings(recipient(owner_master_key=KEY, device_id="PHONE"))
    for bad in ("short", KEY + "=", "A" * 44, 5, "A" * 42 + "-"):
        with pytest.raises(ConfigError):
            load_settings(recipient(owner_master_key=bad))
    with pytest.raises(ConfigError):
        load_settings(recipient())  # native needs a device or a master key
    legacy = load_settings(recipient(device_id="PHONE")).recipients["owner"]
    assert legacy.owner_master_key == "" and legacy.device_id == "PHONE"


def test_cron_route_ring_flag_defaults_false_and_is_boolean():
    base = raw()
    route = {"session_id": "s1", "route_key": ROUTE, "call_enabled": True}
    assert load_settings({**base, "cron_routes": {"job": route}}).cron_routes["job"].ring is False
    assert load_settings({**base, "cron_routes": {"job": {**route, "ring": True}}}).cron_routes["job"].ring is True
    with pytest.raises(ConfigError):
        load_settings({**base, "cron_routes": {"job": {**route, "ring": "yes"}}})
    legacy = {k: v for k, v in base.items() if k not in ("eligible_rooms", "ring")}
    with pytest.raises(ConfigError):
        load_settings({**legacy, "cron_routes": {"job": {**route, "ring": True}}})


# ── schema v3 ─────────────────────────────────────────────────────────────────────────────────────────────


def make_v2_db(path):
    """A database as the shipped schema-2 store wrote it: no binding columns, no call_rings."""
    CallStore(path)
    db = sqlite3.connect(path)
    db.executescript("""
        DROP TABLE call_rings;
        ALTER TABLE calls DROP COLUMN target_room_id;
        ALTER TABLE calls DROP COLUMN origin_room_id;
        ALTER TABLE calls DROP COLUMN room_policy_fingerprint;
        ALTER TABLE calls DROP COLUMN direction;
        PRAGMA user_version = 2;""")
    db.execute("INSERT INTO calls (call_id, status, recipient, reason, reason_hash, origin_session_id,"
               " origin_route_key, origin_platform, created_at, updated_at) VALUES"
               " ('old', 'queued', 'owner', 'r', 'h', 'sess', ?, 'matrix', 1.0, 1.0)", (ROUTE,))
    db.commit()
    db.close()


def test_v2_database_upgrades_in_place_and_old_rows_are_unbound(tmp_path):
    path = tmp_path / "calls.db"
    make_v2_db(path)
    assert SCHEMA_VERSION == 3
    store = CallStore(path)
    columns = {r[1]: r for r in sqlite3.connect(path).execute("PRAGMA table_info(calls)")}
    assert {"target_room_id", "origin_room_id", "room_policy_fingerprint", "direction"} <= set(columns)
    assert all(columns[c][3] == 0 for c in ("target_room_id", "origin_room_id", "room_policy_fingerprint"))
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == 3
    assert sqlite3.connect(path).execute("SELECT name FROM sqlite_master WHERE name = 'call_rings'").fetchone()
    old = store.get("old")
    assert (old.target_room_id, old.origin_room_id, old.room_policy_fingerprint, old.direction) == (
        None, None, None, "rendezvous")
    CallStore(path)  # idempotent second open
    from matrix_caller.service import origin_refusal

    settings = load_settings(raw())
    assert origin_refusal(old, settings, ROOM_V12) == "room_binding_missing"  # never dialed in eligible-room mode


def test_callrecord_keeps_every_existing_positional_and_keyword_caller():
    from matrix_caller.store import CallRecord

    rec = CallRecord("c", "queued", "owner", "r", Origin("s", "k", "matrix"))
    assert (rec.target_room_id, rec.origin_room_id, rec.room_policy_fingerprint, rec.direction) == (
        None, None, None, "rendezvous")
    full = CallRecord("c", "queued", "owner", "r", Origin("s", "k", "matrix"), None, None, None, None, None, False,
                      1.0, 2.0, False, "!room", "!room", "fp", "ring")
    assert (full.target_room_id, full.direction) == ("!room", "ring")


# ── durable rings ────────────────────────────────────────────────────────────────────────────────────────

RING = RingSettings(enabled=True, inbound=True)
FP = "f" * 64


def ring_call(store, now, reason="r", ring=RING, route=ROUTE, session="sess", **over):
    return store.create_call(Origin(session, route, "matrix"), recipient="owner", reason=reason, now=now,
                             target_room_id=ROOM_V12, origin_room_id=ROOM_V12, room_policy_fingerprint=FP,
                             direction="ring", ring_settings=ring, **over)


def settle(store, call_id, status="completed", now=0.0):
    # walk a call through legal states to a terminal one
    for step in ("dialing", "ringing", "authenticating", "active", status):
        if status in ("failed", "cancelled"):
            store.transition(call_id, status, now=now)
            return
        store.transition(call_id, step, now=now)
        if step == status:
            return


def test_ring_call_writes_binding_and_one_unclaimed_request(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = ring_call(store, 100.0)
    assert (rec.direction, rec.target_room_id, rec.origin_room_id, rec.room_policy_fingerprint) == (
        "ring", ROOM_V12, ROOM_V12, FP)
    ring = store.call_ring(rec.call_id)
    assert (ring["approved_at"], ring["expires_at"], ring["claimed_at"], ring["outcome"]) == (100.0, 190.0, None, None)
    assert store.get(rec.call_id).status == "queued"


def test_ring_needs_settings_target_and_never_an_owner_trial(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    origin = Origin("sess", ROUTE, "matrix")
    for kwargs in (dict(direction="ring"), dict(direction="ring", ring_settings=RING),
                   dict(direction="ring", ring_settings=RING, target_room_id=ROOM_V12, owner_trial_id="a" * 32)):
        with pytest.raises(TrialApprovalError):
            store.create_call(origin, recipient="owner", reason="r", now=1.0, **kwargs)
    with pytest.raises(ValueError):
        store.create_call(origin, recipient="owner", reason="r", now=1.0, direction="sideways")


def test_a_rendezvous_call_is_unchanged_and_has_no_ring_row(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=1.0,
                            target_room_id=ROOM_V12, origin_room_id=ROOM_V12, room_policy_fingerprint=FP)
    assert rec.direction == "rendezvous" and store.call_ring(rec.call_id) is None
    again = store.create_call(Origin("sess", ROUTE, "matrix"), recipient="owner", reason="r", now=2.0)
    assert again.duplicate and again.call_id == rec.call_id  # the legacy dedupe still coalesces


def test_live_or_queued_call_blocks_a_new_ring(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    first = ring_call(store, 100.0)
    with pytest.raises(TrialApprovalError, match="ring_live_call"):
        ring_call(store, 101.0, reason="another")
    store.transition(first.call_id, "cancelled", now=102.0)
    assert ring_call(store, 103.0, reason="another")


def claimed_ring(store, now, outcome):
    rec = ring_call(store, now, reason=f"r{now}", ring=dataclasses.replace(RING, max_per_hour=6, max_per_day=24))
    store.claim_call_ring(rec.call_id, now=now + 1)
    store.finish_call_ring(rec.call_id, outcome, now=now + 2)
    store.transition(rec.call_id, "failed", now=now + 3)
    return rec


def test_hourly_and_daily_limits_count_claimed_rings(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    for n in range(3):
        claimed_ring(store, 1000.0 + n * 10, "missed")
    with pytest.raises(TrialApprovalError, match="ring_hourly_limit"):
        ring_call(store, 1100.0, reason="x")
    assert ring_call(store, 1000.0 + 3700.0, reason="x")  # the hour passed; 3 of 10 daily used
    day = CallStore(tmp_path / "day.db")
    wide = dataclasses.replace(RING, max_per_hour=6, max_per_day=4, decline_cooldown_s=0)
    for n in range(4):
        rec = ring_call(day, 10_000.0 + n * 4000, reason=f"d{n}", ring=wide)
        day.claim_call_ring(rec.call_id, now=10_000.0 + n * 4000 + 1)
        day.finish_call_ring(rec.call_id, "missed", now=10_000.0 + n * 4000 + 2)
        day.transition(rec.call_id, "failed", now=10_000.0 + n * 4000 + 3)
    with pytest.raises(TrialApprovalError, match="ring_daily_limit"):
        ring_call(day, 10_000.0 + 4 * 4000, reason="x", ring=wide)
    assert ring_call(day, 10_000.0 + 87_000, reason="x", ring=wide)


def test_unclaimed_requests_do_not_count_towards_the_limits(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    for n in range(5):
        rec = ring_call(store, 100.0 + n, reason=f"u{n}")
        store.transition(rec.call_id, "cancelled", now=101.0 + n)
    assert ring_call(store, 200.0, reason="after")


def test_declined_ring_starts_a_cooldown(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    claimed_ring(store, 1000.0, "declined")
    with pytest.raises(TrialApprovalError, match="ring_declined_cooldown"):
        ring_call(store, 1000.0 + 599.0, reason="x")
    assert ring_call(store, 1000.0 + 2 + 601.0, reason="x")
    other = CallStore(tmp_path / "other.db")
    claimed_ring(other, 1000.0, "missed")  # only a decline cools down
    assert ring_call(other, 1010.0, reason="x")
    zero = CallStore(tmp_path / "zero.db")
    claimed_ring(zero, 1000.0, "declined")
    assert ring_call(zero, 1010.0, reason="x", ring=dataclasses.replace(RING, decline_cooldown_s=0))


def test_dedupe_window_refuses_a_repeat_request_without_a_second_ring(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    done = ring_call(store, 100.0)
    settle(store, done.call_id, "completed", 101.0)
    with pytest.raises(TrialApprovalError, match="ring_duplicate"):
        ring_call(store, 102.0)  # same thread and reason inside the dedupe window
    assert ring_call(store, 102.0, reason="a different reason")
    far = CallStore(tmp_path / "far.db")
    old = ring_call(far, 100.0)
    settle(far, old.call_id, "completed", 101.0)
    assert ring_call(far, 100.0 + 121.0)  # the window has passed
    gone = CallStore(tmp_path / "gone.db")
    first = ring_call(gone, 100.0)
    gone.transition(first.call_id, "cancelled", now=101.0)
    assert ring_call(gone, 102.0)  # a call that ended without a decision never coalesces


def test_claim_is_atomic_one_shot_and_expires(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = ring_call(store, 100.0)
    store.claim_call_ring(rec.call_id, now=150.0)
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        store.claim_call_ring(rec.call_id, now=151.0)  # consumed
    store.transition(rec.call_id, "cancelled", now=152.0)
    fresh = ring_call(store, 1000.0, reason="fresh")
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        store.claim_call_ring(fresh.call_id, now=1000.0 + 90.0)  # expires_at is exclusive
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        store.claim_call_ring(fresh.call_id, now=1000.0 - 1.0)  # not yet approved
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        store.claim_call_ring("call_unknown", now=1.0)
    store.claim_call_ring(fresh.call_id, now=1000.0 + 89.9)


def test_finish_records_the_outcome_exactly_once(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = ring_call(store, 100.0)
    store.finish_call_ring(rec.call_id, "answered", now=105.0)  # never claimed: nothing to finish
    assert store.call_ring(rec.call_id)["outcome"] is None
    store.claim_call_ring(rec.call_id, now=110.0)
    with pytest.raises(ValueError):
        store.finish_call_ring(rec.call_id, "retry", now=111.0)
    store.finish_call_ring(rec.call_id, "declined", now=112.0)
    store.finish_call_ring(rec.call_id, "answered", now=113.0)
    ring = store.call_ring(rec.call_id)
    assert (ring["outcome"], ring["finished_at"]) == ("declined", 112.0)


def test_restart_fails_claimed_unfinished_rings_and_expires_unclaimed_ones(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    claimed = ring_call(store, 100.0)
    store.claim_call_ring(claimed.call_id, now=101.0)
    assert store.recover_after_restart(now=110.0) == []  # a queued request that never dialed is kept
    ring = store.call_ring(claimed.call_id)
    assert (ring["outcome"], ring["finished_at"]) == ("failed", 110.0)
    with pytest.raises(TrialApprovalError):
        store.claim_call_ring(claimed.call_id, now=111.0)
    store.finish_call_ring(claimed.call_id, "answered", now=112.0)  # a late finish never rewrites it
    assert store.call_ring(claimed.call_id)["outcome"] == "failed"
    store.transition(claimed.call_id, "failed", now=113.0)
    waiting = ring_call(store, 200.0, reason="w")
    store.recover_after_restart(now=205.0, keep_queued=True)
    assert store.call_ring(waiting.call_id)["expires_at"] == 205.0
    with pytest.raises(TrialApprovalError, match="ring_expired"):
        store.claim_call_ring(waiting.call_id, now=206.0)


def test_legacy_owner_trial_rings_are_untouched(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    store.approve_ring("0" * 32, now=10.0)
    store.claim_ring("0" * 32, now=11.0)
    store.recover_after_restart(now=12.0)
    assert store.ring_approval("0" * 32)["outcome"] == "failed"


# ── inbound calls ─────────────────────────────────────────────────────────────────────────────────────────


def inbound(store, now, ring=RING):
    return store.create_inbound_call(Origin("sess", ROUTE, "matrix"), recipient="owner", target_room_id=ROOM_V12,
                                     origin_room_id=ROOM_V12, room_policy_fingerprint=FP, now=now, ring_settings=ring)


def test_inbound_call_is_recorded_claimed_and_never_picked_by_the_queue(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = inbound(store, 100.0)
    assert (rec.direction, rec.status, rec.target_room_id) == ("inbound", "dialing", ROOM_V12)
    assert store.claim_next(now=101.0) is None
    with pytest.raises(TrialApprovalError, match="ring_live_call"):
        inbound(store, 102.0)
    store.transition(rec.call_id, "failed", now=103.0)
    assert inbound(store, 104.0)


def test_inbound_obeys_the_hourly_limit_and_requires_a_binding(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    ring = dataclasses.replace(RING, max_per_hour=2, max_per_day=3, decline_cooldown_s=0)
    # Inbound calls still require a binding and never overlap a live call.
    with pytest.raises(TrialApprovalError, match="inbound_not_bound"):
        store.create_inbound_call(Origin("sess", ROUTE, "matrix"), recipient="owner", target_room_id="",
                                  origin_room_id=ROOM_V12, room_policy_fingerprint=FP, now=1.0, ring_settings=ring)
    live = inbound(store, 50.0, ring)
    with pytest.raises(TrialApprovalError, match="ring_live_call"):
        inbound(store, 51.0, ring)
    store.transition(live.call_id, "failed", now=52.0)

    # Many owner inbound calls never consume the bot ring budget.
    for n in range(5):
        rec = inbound(store, 100.0 + n * 10, ring)
        if n % 2 == 0:
            for st in ("ringing", "authenticating", "active", "completed"):
                store.transition(rec.call_id, st, now=101.0 + n * 10)
        else:
            store.transition(rec.call_id, "failed", now=101.0 + n * 10)
    for n in range(2):
        rec = ring_call(store, 200.0 + n * 10, reason=f"bot-after-inbound-{n}", ring=ring)
        store.claim_call_ring(rec.call_id, now=201.0 + n * 10)
        store.finish_call_ring(rec.call_id, "missed", now=202.0 + n * 10)
        store.transition(rec.call_id, "failed", now=203.0 + n * 10)
    with pytest.raises(TrialApprovalError, match="ring_hourly_limit"):
        ring_call(store, 250.0, reason="bot-hourly-blocked", ring=ring)

    # Exhausted bot hourly budget does NOT block owner inbound calls.
    over_hour = inbound(store, 260.0, ring)
    assert (over_hour.direction, over_hour.status) == ("inbound", "dialing")
    store.transition(over_hour.call_id, "failed", now=261.0)

    # Exhaust bot daily budget too (3rd claimed bot ring after an hour): a queued call blocks inbound with
    # ring_live_call, and once it transitions to a terminal state owner inbound succeeds despite exhausted budget.
    rec3 = ring_call(store, 4000.0, reason="bot-third-daily", ring=ring)
    assert rec3.status == "queued"
    store.claim_call_ring(rec3.call_id, now=4001.0)
    store.finish_call_ring(rec3.call_id, "failed", now=4002.0)
    with pytest.raises(TrialApprovalError, match="ring_live_call"):
        inbound(store, 4002.5, ring)
    store.transition(rec3.call_id, "failed", now=4003.0)
    with pytest.raises(TrialApprovalError, match="ring_daily_limit"):
        ring_call(store, 4010.0, reason="bot-daily-blocked", ring=ring)
    over_day = inbound(store, 4020.0, ring)
    assert (over_day.direction, over_day.status) == ("inbound", "dialing")
    store.transition(over_day.call_id, "failed", now=4021.0)

    # Refused bot rings do not consume hourly/daily budget, while missed/declined/answered/failed do.
    ref = CallStore(tmp_path / "refused.db")
    cap = dataclasses.replace(RING, max_per_hour=4, max_per_day=4, decline_cooldown_s=0)
    for n in range(5):
        rec = ring_call(ref, 100.0 + n * 10, reason=f"refused-{n}", ring=cap)
        ref.claim_call_ring(rec.call_id, now=101.0 + n * 10)
        ref.finish_call_ring(rec.call_id, "refused", now=102.0 + n * 10)
        ref.transition(rec.call_id, "failed", now=103.0 + n * 10)
    for idx, outcome in enumerate(("missed", "declined", "answered", "failed")):
        rec = ring_call(ref, 200.0 + idx * 10, reason=f"counted-{outcome}", ring=cap)
        ref.claim_call_ring(rec.call_id, now=201.0 + idx * 10)
        ref.finish_call_ring(rec.call_id, outcome, now=202.0 + idx * 10)
        ref.transition(rec.call_id, "failed", now=203.0 + idx * 10)
    with pytest.raises(TrialApprovalError, match="ring_hourly_limit"):
        ring_call(ref, 300.0, reason="over-cap", ring=cap)


def test_declined_bot_ring_cooldown_blocks_bot_rings_but_allows_owner_inbound_call(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    claimed_ring(store, 1000.0, "declined")
    with pytest.raises(TrialApprovalError, match="ring_declined_cooldown"):
        ring_call(store, 1030.0, reason="bot retry")
    rec = inbound(store, 1030.0)
    assert (rec.direction, rec.status) == ("inbound", "dialing")
    store.transition(rec.call_id, "failed", now=1040.0)
    with pytest.raises(TrialApprovalError, match="ring_declined_cooldown"):
        ring_call(store, 1050.0, reason="still cooling down")


def test_restart_aborts_an_inbound_call_that_was_in_progress(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = inbound(store, 100.0)
    assert store.recover_after_restart(now=101.0) == [rec.call_id]
    assert store.get(rec.call_id).status == "aborted_restart"


# ── scheduled calls: ring flag, binding and fingerprint ───────────────────────────────────────────────────

SESSION = "cron-pinned-session"


def cron_settings(ring_route=True, **extra):
    base = raw(cron_routes={"job": {"session_id": SESSION, "route_key": ROUTE, "call_enabled": True,
                                    "ring": ring_route}}, **extra)
    return load_settings(base)


def approve(store, settings, now=1.0):
    route, recipient = settings.cron_routes["job"], settings.recipients["owner"]
    room_id, policy = bound_origin(settings, route.route_key, "matrix", recipient)
    fingerprint = route_fingerprint(route, recipient, target_room_id=room_id, room_policy_fingerprint=policy)
    settings = dataclasses.replace(settings, cron_routes={"job": dataclasses.replace(route, approval=fingerprint)})
    calls = ScheduledCalls(store, settings, clock=lambda: now)
    calls.approve("job")
    return settings, calls


def test_legacy_fingerprint_inputs_stay_stable_and_new_fields_change_it():
    legacy = load_settings({k: v for k, v in raw().items() if k not in ("eligible_rooms", "ring")})
    base = load_settings(raw(cron_routes={"job": {"session_id": "s", "route_key": ROUTE, "call_enabled": True}}))
    route, recipient = base.cron_routes["job"], base.recipients["owner"]
    plain = route_fingerprint(route, recipient)
    assert plain == route_fingerprint(route, recipient) and scheduled_calls.FINGERPRINT_VERSION == 2
    assert plain != route_fingerprint(route, recipient, target_room_id=ROOM_V12)
    assert plain != route_fingerprint(route, recipient, room_policy_fingerprint=FP)
    assert plain != route_fingerprint(dataclasses.replace(route, ring=True), recipient)
    master = dataclasses.replace(recipient, device_id="", owner_master_key=KEY)
    assert plain != route_fingerprint(route, master)
    assert route_fingerprint(route, master) != route_fingerprint(route, dataclasses.replace(master, owner_master_key=b64key()))
    assert legacy.recipients["owner"].device_id == "PHONE"


def test_cron_route_without_ring_true_is_refused_in_eligible_mode(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings = cron_settings(ring_route=False)
    calls = ScheduledCalls(store, settings, clock=lambda: 1.0)
    assert calls.check_route("job") == "route_ring_required"
    with pytest.raises(ValueError):
        calls.approve("job")
    result = calls.request({"job_id": "job", "execution_id": "exec-1", "session_id": "runner"}, {}, reason="r")
    assert result["reason"] == "route_ring_required"


def test_cron_ring_route_queues_a_bound_durable_ring(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings, calls = approve(store, cron_settings())
    store.record_compaction(old_session_id="x", new_session_id="y")  # unrelated lineage rows are harmless
    result = calls.request({"job_id": "job", "execution_id": "exec-1", "session_id": "runner"}, {}, reason="r")
    assert result["status"] == "queued", result
    rec = store.get(result["call_id"])
    assert (rec.direction, rec.target_room_id, rec.origin_room_id) == ("ring", ROOM_V12, ROOM_V12)
    assert rec.room_policy_fingerprint and store.call_ring(rec.call_id)["expires_at"] == 1.0 + 90.0
    assert calls.dial_gate(rec) is None
    drifted = dataclasses.replace(rec, room_policy_fingerprint="0" * 64)
    assert calls.dial_gate(drifted) == ("route_approval_stale", False)
    assert calls.dial_gate(dataclasses.replace(rec, target_room_id="!elsewhere:example.org")) == (
        "route_approval_stale", False)


def test_cron_route_drift_of_room_policy_or_owner_identity_is_a_fingerprint_mismatch(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    settings, calls = approve(store, cron_settings())
    assert calls.check_route("job") != "route_fingerprint_mismatch"
    recipient = settings.recipients["owner"]
    swapped = dataclasses.replace(settings, recipients={"owner": dataclasses.replace(recipient, device_id="OTHER")})
    assert ScheduledCalls(store, swapped).check_route("job") == "route_fingerprint_mismatch"
    moved = dataclasses.replace(settings, eligible_rooms=(EligibleRoom(ROOM_CLASSIC, True),))
    assert ScheduledCalls(store, moved).check_route("job") == "route_origin_invalid"
    unringed = dataclasses.replace(settings, ring=RingSettings())
    assert ScheduledCalls(store, unringed).check_route("job") == "route_ring_required"


def test_bound_origin_requires_the_recipient_room_to_be_the_enabled_dm():
    settings = load_settings(raw())
    recipient = settings.recipients["owner"]
    assert bound_origin(settings, ROUTE, "matrix", recipient)[0] == ROOM_V12
    from matrix_caller.origin import OriginError

    other = dataclasses.replace(recipient, room_id="!else:example.org")
    with pytest.raises(OriginError):
        bound_origin(settings, ROUTE, "matrix", other)
    with pytest.raises(OriginError):
        bound_origin(settings, dm_key(ROOM_CLASSIC), "matrix", recipient)
    assert policy_fingerprint(settings, settings.eligible_rooms[0], recipient) == bound_origin(
        settings, ROUTE, "matrix", recipient)[1]


def test_room_v12_with_dash_and_underscore_passes_config_origin_and_fingerprint():
    assert "-" in ROOM_V12_DASH_UNDER and "_" in ROOM_V12_DASH_UNDER and ":" not in ROOM_V12_DASH_UNDER
    route_key = dm_key(ROOM_V12_DASH_UNDER)
    cfg = load_settings(raw(
        recipients={"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12_DASH_UNDER, "owner_master_key": KEY,
                              "rtc_mode": "native"}},
        eligible_rooms=[{"room_id": ROOM_V12_DASH_UNDER, "enabled": True}],
        cron_routes={"job": {"session_id": SESSION, "route_key": route_key, "call_enabled": True, "ring": True}},
    ))
    rcpt = cfg.recipients["owner"]
    room_id, fp = bound_origin(cfg, route_key, "matrix", rcpt)
    assert room_id == ROOM_V12_DASH_UNDER and len(fp) == 64
    assert len(route_fingerprint(cfg.cron_routes["job"], rcpt, target_room_id=room_id, room_policy_fingerprint=fp)) == 64
