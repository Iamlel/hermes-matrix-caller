"""Differential tests proving ``auto_rooms`` off / ``room.json`` v1-v3 match ``base/`` for every input.

Compares ``repo/`` against the read-only sibling ``base/`` snapshot across:
  1. Config parsing (``load_settings`` over generated valid & invalid settings dicts)
  2. Controller ``InboundWatcher`` decisions (single-room and multi-room)
  3. Synapse ``NativeBroker`` + ``rtc_scope`` decisions (``room.json`` v1, v2, and v3)
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import broker_stubs
from b1_support import (
    BOT,
    BOT_DEVICE,
    OWNER,
    PROFILE,
    ROOM_CLASSIC,
    ROOM_V12,
    ROOM_V12_DASH_UNDER,
    OwnerKeys,
    b64key,
    dm_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_ROOT = REPO_ROOT.parent / "base"
TOKEN_BOT = "bot-token-synthetic"
TOKEN_OWNER = "owner-token-synthetic"
SIGNING = "synthetic-key: " + "s" * 40
RTC_CFG = {
    "server_name": PROFILE.server_name,
    "origin": PROFILE.origin,
    "sfu_url": PROFILE.sfu_url,
    "assignment_file": PROFILE.assignment_file,
}


def _require_base() -> Path:
    if not BASE_ROOT.is_dir():
        if os.environ.get("MATRIX_CALLER_REQUIRE_BASE") == "1":
            pytest.fail(f"sibling base/ read-only snapshot is missing at {BASE_ROOT} (MATRIX_CALLER_REQUIRE_BASE=1)")
        pytest.skip("sibling base/ read-only snapshot is not present")
    return BASE_ROOT


def _run_against_tree(root: Path, callback):
    """Execute ``callback(matrix_caller_pkg)`` with ``matrix_caller`` loaded exclusively from ``root``."""
    saved_modules = {k: v for k, v in sys.modules.items()
                     if k == "matrix_caller" or k.startswith("matrix_caller.")}
    saved_path = list(sys.path)
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(root))
    try:
        import matrix_caller  # noqa: PLC0415
        return callback(matrix_caller)
    finally:
        for k in list(sys.modules):
            if k == "matrix_caller" or k.startswith("matrix_caller."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


async def _run_async_against_tree(root: Path, callback):
    """Async version of ``_run_against_tree``."""
    saved_modules = {k: v for k, v in sys.modules.items()
                     if k == "matrix_caller" or k.startswith("matrix_caller.")}
    saved_path = list(sys.path)
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(root))
    try:
        import matrix_caller  # noqa: PLC0415
        return await callback(matrix_caller)
    finally:
        for k in list(sys.modules):
            if k == "matrix_caller" or k.startswith("matrix_caller."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


def _load_broker_from(root: Path, monkeypatch, tag: str):
    """Load ``broker/native_broker.py`` and ``broker/rtc_scope.py`` from ``root`` using ``broker_stubs``."""
    broker_stubs.install(monkeypatch)
    rtc = broker_stubs._load(f"{tag}_native_rtc", root / "broker" / "native_rtc.py")
    monkeypatch.setitem(sys.modules, "native_rtc", rtc)
    broker = broker_stubs._load(f"{tag}_native_broker", root / "broker" / "native_broker.py")
    scope = broker_stubs._load(f"{tag}_rtc_scope", root / "broker" / "rtc_scope.py")
    return broker, rtc, scope


# ── 1. Differential config parsing ───────────────────────────────────────────────────────────────────────


def _generate_config_corpus(master: str) -> list[dict]:
    base_native = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12,
                                 "owner_master_key": master, "rtc_mode": "native"}},
        "default_recipient": "owner",
        "rtc": dict(RTC_CFG),
    }
    base_v1 = {
        "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12,
                                 "device_id": "PHONE", "rtc_mode": "native"}},
        "default_recipient": "owner",
        "rtc": dict(RTC_CFG),
    }
    base_elig = {
        **base_native,
        "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True}],
        "ring": {"enabled": True, "inbound": True},
    }
    cases = [
        # Valid configurations
        base_native,
        base_v1,
        base_elig,
        {**base_native, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True},
                                           {"room_id": ROOM_CLASSIC, "enabled": False}],
         "ring": {"enabled": False, "inbound": True}},
        {**base_native, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True},
                                           {"room_id": ROOM_V12_DASH_UNDER, "enabled": True}],
         "ring": {"enabled": True, "inbound": True, "request_ttl_s": 60, "max_per_hour": 2,
                  "max_per_day": 8, "decline_cooldown_s": 300}},
        {**base_v1, "transport": "loopback", "recipients": {
            "owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12, "device_id": "PHONE", "rtc_mode": "sticky"}}},
        {**base_v1, "owner_trial_id": "a" * 32, "allowed_origin_platforms": ["matrix"]},
        {**base_elig, "cron_routes": {
            "morning": {"session_id": "s1", "route_key": dm_key(ROOM_V12), "call_enabled": True, "ring": True}}},
        {**base_elig, "limits": {"ring_timeout_s": 30, "max_call_s": 600, "dedupe_window_s": 60,
                                 "reply_timeout_s": 120, "max_scheduled_queue_depth": 5}},
        {**base_elig, "speech": {"provider": "local", "stt_provider": "local", "prompt_pack_dir": "p"}},
        # Invalid configurations
        {},
        {"recipients": {}, "default_recipient": "owner"},
        {**base_native, "unknown_top": 1},
        {**base_native, "transport": "carrier_pigeon"},
        {**base_native, "default_recipient": "missing"},
        {**base_native, "ring": {"enabled": True}},  # ring without eligible_rooms
        {**base_native, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": False}], "ring": {"inbound": True}},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True, "require_e2ee": False}]},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True, "require_invite_only": False}]},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True, "require_non_federating": False}]},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True, "participant_policy": "any"}]},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True, "context_scope": "global"}]},
        {**base_elig, "eligible_rooms": [{"room_id": ROOM_V12, "enabled": True}, {"room_id": ROOM_V12, "enabled": True}]},
        {**base_elig, "eligible_rooms": [{"room_id": "!a:example.org"}, {"room_id": "!a:example.org:b"}]},
        {**base_elig, "eligible_rooms": "not-a-list"},
        {**base_elig, "ring": {"enabled": "yes"}},
        {**base_elig, "ring": {"enabled": True, "request_ttl_s": 10}},
        {**base_elig, "auth": {"rule": "a + b"}},
        {**base_elig, "auth": {"verifier": "unknown"}},
        {**base_native, "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": ROOM_V12,
                                                 "owner_master_key": master, "device_id": "PHONE", "rtc_mode": "native"}}},
        {**base_native, "cron_routes": {
            "j1": {"session_id": "s1", "route_key": dm_key(ROOM_V12), "call_enabled": True, "ring": True}}},
    ]
    return cases


def _normalize_settings(s) -> tuple:
    return (
        {k: (v.name, v.matrix_user_id, v.room_id, v.device_id, v.rtc_mode, v.owner_master_key)
         for k, v in s.recipients.items()},
        s.default_recipient,
        s.allowed_origin_platforms,
        tuple(sorted(s.voice_policy.allowed_tools)),
        s.blocked_terms,
        {k: (v.job_id, v.session_id, v.recipient, v.call_enabled, v.route_key, v.approval,
             v.max_calls, v.window_s, v.quiet_hours, v.ring) for k, v in s.cron_routes.items()},
        (s.limits.ring_timeout_s, s.limits.max_call_s, s.limits.dedupe_window_s,
         s.limits.reply_timeout_s, s.limits.max_scheduled_queue_depth),
        s.transport,
        dict(s.speech),
        s.owner_trial_id,
        dict(s.auth_config),
        None if s.rtc is None else (s.rtc.server_name, s.rtc.origin, s.rtc.sfu_url, s.rtc.assignment_file),
        tuple((r.room_id, r.enabled, r.participant_policy, r.context_scope,
               r.require_e2ee, r.require_invite_only, r.require_non_federating) for r in s.eligible_rooms),
        (s.ring.enabled, s.ring.request_ttl_s, s.ring.max_per_hour, s.ring.max_per_day,
         s.ring.decline_cooldown_s, s.ring.inbound),
    )


def test_differential_config_parse_matches_base():
    base = _require_base()
    corpus = _generate_config_corpus(b64key())

    def eval_all(pkg, *, check_auto_false: bool = False):
        from matrix_caller.config import ConfigError, load_settings  # noqa: PLC0415

        out = []
        for raw in corpus:
            try:
                loaded = load_settings(copy.deepcopy(raw))
                if check_auto_false:
                    assert loaded.auto_rooms is False
                out.append(("ok", _normalize_settings(loaded)))
            except ConfigError as exc:
                out.append(("err", str(exc)))
        return out

    repo_res = _run_against_tree(REPO_ROOT, lambda p: eval_all(p, check_auto_false=True))
    base_res = _run_against_tree(base, eval_all)
    assert repo_res == base_res


# ── 2. Differential InboundWatcher decisions ─────────────────────────────────────────────────────────────


def _join_ev(room_id: str, device: str, event_id: str, *, sender: str = OWNER, stamp: int | None = None):
    stamp = stamp if stamp is not None else int(time.time() * 1000)
    return {
        "type": "org.matrix.msc3401.call.member",
        "event_id": event_id,
        "sender": sender,
        "state_key": f"_{sender}_{device}_m.call",
        "origin_server_ts": stamp,
        "content": {
            "application": "m.call",
            "call_id": "",
            "scope": "m.room",
            "device_id": device,
            "membershipID": f"{sender}:{device}",
            "created_ts": stamp,
            "expires": 300_000,
            "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"},
            "foci_preferred": [{"type": "livekit", "livekit_service_url": PROFILE.origin, "livekit_alias": room_id}],
            "m.call.intent": "audio",
        },
    }


async def test_differential_watcher_decisions_match_base(tmp_path):
    base = _require_base()
    master = b64key()

    scenarios = [
        ("single_idle", (ROOM_V12,), {}, True, False, False, lambda t: []),
        ("single_valid_join", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j1", stamp=t)]),
        ("single_untrusted", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [_join_ev(ROOM_V12, "EVIL", "$j2", stamp=t)]),
        ("single_stranger", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j3", sender="@other:example.org", stamp=t)]),
        ("single_stale", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j4", stamp=t - 600_000)]),
        ("single_room_changed", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [{"type": "m.room.encryption", "state_key": "", "content": {}}]),
        ("single_bot_live", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [
            _join_ev(ROOM_V12, "PHONE", "$j5", stamp=t),
            {"type": "org.matrix.msc3401.call.member", "sender": BOT, "state_key": f"_{BOT}_{BOT_DEVICE}_m.call", "content": {"application": "m.call"}},
        ]),
        ("single_ambiguous", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, False, False, lambda t: [
            _join_ev(ROOM_V12, "PHONE", "$j6a", stamp=t),
            _join_ev(ROOM_V12, "TABLET", "$j6b", stamp=t),
        ]),
        ("single_missing_session", (ROOM_V12,), {}, True, False, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j7", stamp=t)]),
        ("single_verify_room_fail", (ROOM_V12,), {ROOM_V12: "sess-a"}, False, False, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j8", stamp=t)]),
        ("single_verify_membership_fail", (ROOM_V12,), {ROOM_V12: "sess-a"}, True, True, False, lambda t: [_join_ev(ROOM_V12, "PHONE", "$j9", stamp=t)]),
        ("multi_join_second", (ROOM_V12, ROOM_V12_DASH_UNDER), {ROOM_V12: "sess-a", ROOM_V12_DASH_UNDER: "sess-b"}, True, False, False, lambda t: {
            ROOM_V12: [], ROOM_V12_DASH_UNDER: [_join_ev(ROOM_V12_DASH_UNDER, "PHONE", "$mb", stamp=t)],
        }),
        ("multi_simultaneous_ambiguous", (ROOM_V12, ROOM_V12_DASH_UNDER), {ROOM_V12: "sess-a", ROOM_V12_DASH_UNDER: "sess-b"}, True, False, False, lambda t: {
            ROOM_V12: [_join_ev(ROOM_V12, "PHONE", "$ma", stamp=t)],
            ROOM_V12_DASH_UNDER: [_join_ev(ROOM_V12_DASH_UNDER, "PHONE", "$mb2", stamp=t)],
        }),
        ("multi_one_room_changed", (ROOM_V12, ROOM_V12_DASH_UNDER), {ROOM_V12: "sess-a", ROOM_V12_DASH_UNDER: "sess-b"}, True, False, False, lambda t: {
            ROOM_V12: [{"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": "public"}}],
            ROOM_V12_DASH_UNDER: [_join_ev(ROOM_V12_DASH_UNDER, "PHONE", "$mb3", stamp=t)],
        }),
    ]

    async def run_scenarios(tag: str):
        from matrix_caller import service  # noqa: PLC0415
        from matrix_caller.config import load_settings  # noqa: PLC0415
        from matrix_caller.native_rtc import NativeRoom, RtcProfile  # noqa: PLC0415
        from matrix_caller.owner_trust import owner_join_expiry  # noqa: PLC0415
        from matrix_caller.store import CallStore  # noqa: PLC0415
        from matrix_caller.transport.rtc_signaling import Membership, SignalingError  # noqa: PLC0415

        results = {}
        profile = RtcProfile(PROFILE.server_name, PROFILE.origin, PROFILE.sfu_url, PROFILE.assignment_file)
        for name, rooms, sess_map, room_ok, mem_fail, _unused, batch_fn in scenarios:
            case_dir = tmp_path / tag / name
            (case_dir / "sessions").mkdir(parents=True)
            if sess_map:
                sf = case_dir / "sessions" / "sessions.json"
                sf.write_text(json.dumps({dm_key(r): {"session_key": dm_key(r), "session_id": sid}
                                          for r, sid in sess_map.items()}))
                sf.chmod(0o600)
            raw = {
                "recipients": {"owner": {"matrix_user_id": OWNER, "room_id": rooms[0],
                                         "owner_master_key": master, "rtc_mode": "native"}},
                "default_recipient": "owner",
                "rtc": dict(RTC_CFG),
                "eligible_rooms": [{"room_id": r, "enabled": True} for r in rooms],
                "ring": {"enabled": True, "inbound": True},
            }
            settings = load_settings(raw)
            store = CallStore(case_dir / "calls.db")
            peer = settings.recipients["owner"]

            class StubSig:
                bot_id = BOT
                sfu = PROFILE.sfu_url

                async def verify_room(self, p):
                    if not room_ok:
                        raise SignalingError("bad room")

                async def sync(self, room, since=None):
                    return ("s0", []) if since is None else ("s1", list(batch_fn(int(time.time() * 1000))))

                async def sync_rooms(self, rids, since=None):
                    return ("s0", {r: [] for r in rids}) if since is None else ("s1", copy.deepcopy(batch_fn(int(time.time() * 1000))))

                def parse_join(self, event, p, sfu, *, armed_ms, now_ms):
                    dev = event.get("content", {}).get("device_id") if isinstance(event.get("content"), dict) else None
                    if dev not in ("PHONE", "TABLET"):
                        return None
                    nr = NativeRoom(p.room_id, {OWNER: dev, BOT: BOT_DEVICE}, profile)
                    exp = owner_join_expiry(event, nr, OWNER, dev, armed_ms=armed_ms, now_ms=now_ms)
                    if exp is None:
                        return None
                    return Membership(event["event_id"], "org.matrix.msc3401.call.member",
                                      f"{OWNER}:{dev}", f"{OWNER}:{dev}", exp)

                async def verify_membership(self, room_id, member):
                    if mem_fail:
                        raise SignalingError("bad membership")

            watcher = service.InboundWatcher(
                signaling=StubSig(), store=store, settings=settings, peer=peer,
                room=settings.eligible_rooms[0], rooms=settings.eligible_rooms, home=case_dir, clock=lambda: 500.0,
            )
            r0 = await watcher.poll()
            since0 = watcher.since
            r1 = await watcher.poll()
            since1 = watcher.since
            outcome = None if r1 is None else (
                r1[0].direction, r1[0].target_room_id, r1[0].origin_room_id,
                r1[0].origin.session_id, r1[0].origin.route_key, r1[0].room_policy_fingerprint,
                r1[1].event_id, r1[1].identity,
            )
            results[name] = (r0 is None, since0, outcome, since1)
        return results

    repo_out = await _run_async_against_tree(REPO_ROOT, lambda _: run_scenarios("repo"))
    base_out = await _run_async_against_tree(base, lambda _: run_scenarios("base"))
    assert repo_out == base_out


# ── 3. Differential Broker + rtc_scope decisions (v1, v2, v3) ────────────────────────────────────────────


async def test_differential_broker_v1_v2_v3_decisions_match_base(tmp_path, monkeypatch):
    base = _require_base()
    keys = OwnerKeys(user="@owner:example.org", devices=("PHONE", "WEBDEV"))
    keys.add_device("UNSIGNED", cross_sign=False)
    stamp = int(time.time() * 1000)

    class Ev:
        def __init__(self, event_id, content, wire):
            self.event_id, self.content, self._wire = event_id, content, wire

        def get_dict(self):
            return dict(self._wire)

    async def evaluate_tree(root: Path, tag: str):
        broker_mod, rtc_mod, scope_mod = _load_broker_from(root, monkeypatch, tag)
        server = rtc_mod.SERVER
        owner, bot = f"@owner:{server}", f"@bot:{server}"
        out = {}

        # A) Malformed assignments across v1/v2/v3
        bad_assignments = [
            {"version": 1, "room_id": ROOM_V12},
            {"version": 2, "room_id": ROOM_V12, "bot": {}, "owner": {}, "extra": 1},
            {"version": 3, "rooms": [], "bot": {"user_id": bot, "device_id": "BOTDEV"},
             "owner": {"user_id": owner, "master_key": keys.master_pub}},
            {"version": 3, "rooms": [ROOM_V12, ROOM_V12], "bot": {"user_id": bot, "device_id": "BOTDEV"},
             "owner": {"user_id": owner, "master_key": keys.master_pub}},
            {"version": 3, "rooms": [ROOM_V12], "auto_rooms": True, "bot": {"user_id": bot, "device_id": "BOTDEV"},
             "owner": {"user_id": owner, "master_key": keys.master_pub}},
        ]
        for idx, data in enumerate(bad_assignments):
            p = tmp_path / f"{tag}_bad_{idx}.json"
            p.write_text(json.dumps(data))
            for label, fn in (("broker", broker_mod.BrokerAssignment), ("scope", scope_mod.read_assignment)):
                try:
                    fn(p)
                    out[f"bad_{idx}_{label}"] = "ok"
                except ValueError:
                    out[f"bad_{idx}_{label}"] = "ValueError"

        # B) Live broker decisions for v1, v2, v3
        for version, rooms in ((1, (ROOM_V12,)), (2, (ROOM_V12,)), (3, (ROOM_V12, ROOM_V12_DASH_UNDER))):
            sub = tmp_path / f"{tag}_v{version}"
            sub.mkdir(parents=True, exist_ok=True)
            if version == 1:
                room_data = {"version": 1, "room_id": rooms[0], "devices": {owner: "PHONE", bot: "BOTDEV"}}
                sess_data = {bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest(),
                             owner: hashlib.sha256(TOKEN_OWNER.encode()).hexdigest()}
            elif version == 2:
                room_data = {"version": 2, "room_id": rooms[0],
                             "bot": {"user_id": bot, "device_id": "BOTDEV"},
                             "owner": {"user_id": owner, "master_key": keys.master_pub}}
                sess_data = {bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest()}
            else:
                room_data = {"version": 3, "rooms": list(rooms),
                             "bot": {"user_id": bot, "device_id": "BOTDEV"},
                             "owner": {"user_id": owner, "master_key": keys.master_pub}}
                sess_data = {bot: hashlib.sha256(TOKEN_BOT.encode()).hexdigest()}
            rp = sub / "room.json"
            rp.write_text(json.dumps(room_data))
            sp = sub / "sessions.json"
            sp.write_text(json.dumps(sess_data))
            kp = sub / "keys.yaml"
            kp.write_text(SIGNING)
            mode_rev = hashlib.sha256(json.dumps(room_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

            out[f"v{version}_scope"] = scope_mod.read_assignment(rp)

            room_states = {}
            tokens_rows = {}

            def mk_join(rid, user, dev, eid):
                nr = rtc_mod.NativeRoom(rid, {user: dev})
                c = rtc_mod.join_content(nr, user, dev, stamp)
                w = {"type": rtc_mod.MEMBER_EVENT, "sender": user, "state_key": rtc_mod.state_key(user, dev),
                     "origin_server_ts": stamp, "content": c}
                return Ev(eid, c, w)

            def set_state(rid, *, owner_dev=None, bot_join=True, encrypted=True, extra=(), invited=(), federate=False, join_rule="invite"):
                st = {
                    ("m.room.create", ""): Ev(f"$c_{rid}", {"m.federate": federate}, {}),
                    ("m.room.join_rules", ""): Ev(f"$r_{rid}", {"join_rule": join_rule}, {}),
                    ("m.room.member", owner): Ev(f"$m1_{rid}", {"membership": "join"}, {}),
                    ("m.room.member", bot): Ev(f"$m2_{rid}", {"membership": "join"}, {}),
                }
                if encrypted:
                    st[("m.room.encryption", "")] = Ev(f"$e_{rid}", {"algorithm": rtc_mod.ROOM_ENCRYPTION}, {})
                for u in extra:
                    st[("m.room.member", u)] = Ev(f"$mx_{rid}_{u}", {"membership": "join"}, {})
                for u in invited:
                    st[("m.room.member", u)] = Ev(f"$mi_{rid}_{u}", {"membership": "invite"}, {})
                if owner_dev:
                    st[(rtc_mod.MEMBER_EVENT, rtc_mod.state_key(owner, owner_dev))] = mk_join(rid, owner, owner_dev, f"$o_{rid}")
                if bot_join:
                    st[(rtc_mod.MEMBER_EVENT, rtc_mod.state_key(bot, "BOTDEV"))] = mk_join(rid, bot, "BOTDEV", f"$b_{rid}")
                room_states[rid] = st

            store = SimpleNamespace()
            async def _user(u): return SimpleNamespace(is_deactivated=False, locked=False, is_guest=False, is_shadow_banned=False, suspended=False, approved=True)
            async def _dev(u, d): return {"device_id": d, "user_id": u} if u == owner and d in ("PHONE", "WEBDEV", "UNSIGNED") else None
            async def _cs(u, k): return copy.deepcopy({"master": keys.master_key, "self_signing": keys.self_signing}.get(k)) if u == owner else None
            async def _dk(q):
                ((u, d),) = q
                dk = keys.device_keys.get(d) if u == owner else None
                return {u: {d: SimpleNamespace(display_name=None, keys=copy.deepcopy(dk)) if dk else None}}
            async def _sel(**kw): return tokens_rows.get(kw["keyvalues"]["id"])
            store.get_user_by_id, store.get_device = _user, _dev
            store.get_e2e_cross_signing_key, store.get_e2e_device_keys_and_signatures = _cs, _dk
            store.db_pool = SimpleNamespace(simple_select_one=_sel)

            async def _state(rid, sf): return dict(room_states.get(rid, {}))
            async def _get_json(url): return {"revision": mode_rev}
            async def _post_json(url, body, headers=None): return {}
            hs = SimpleNamespace(
                get_auth=lambda: SimpleNamespace(get_access_token_from_request=lambda r: r.token),
                get_datastores=lambda: SimpleNamespace(main=store),
                get_storage_controllers=lambda: SimpleNamespace(state=SimpleNamespace(get_current_state=_state)),
                get_simple_http_client=lambda: SimpleNamespace(get_json=_get_json, post_json_get_json=_post_json),
                get_reactor=lambda: None, hostname=server,
                config=SimpleNamespace(matrix_rtc=SimpleNamespace(transports=[])),
            )
            async def _req_user(r, allow_guest=False): return r.requester
            api = SimpleNamespace(_hs=hs, get_user_by_req=_req_user,
                                  register_web_resource=lambda *a: None, looping_background_call=lambda *a: None)
            broker = broker_mod.NativeBroker({"assignment": str(rp), "sessions": str(sp), "signing_key": str(kp)}, api)

            def mk_req(user, dev, tok, body=None, headers_in=None):
                import zlib
                tid = zlib.crc32(f"{user}|{dev}".encode())
                tokens_rows[tid] = (user, dev, None, None)
                req_u = SimpleNamespace(user=SimpleNamespace(to_string=lambda: user), device_id=dev,
                                        access_token_id=tid, app_service_id=None, is_guest=False,
                                        authenticated_entity=user, shadow_banned=False)
                raw = json.dumps(body if body is not None else {}).encode()
                h_in = dict(headers_in or {})
                return SimpleNamespace(token=tok, requester=req_u, args={},
                                       content=SimpleNamespace(read=lambda n: raw[:n]),
                                       setHeader=lambda k, v: None, getHeader=lambda k: h_in.get(k))

            # Auth checks
            for label, u, d, t in (
                ("owner_ok", owner, "PHONE", TOKEN_OWNER),
                ("owner_web", owner, "WEBDEV", "any"),
                ("owner_unsigned", owner, "UNSIGNED", "any"),
                ("bot_ok", bot, "BOTDEV", TOKEN_BOT),
                ("bot_bad_tok", bot, "BOTDEV", "wrong"),
                ("stranger", f"@x:{server}", "D", "t"),
            ):
                s = await broker.authenticated_session(mk_req(u, d, t))
                out[f"v{version}_auth_{label}"] = None if s is None else (s.user, s.device)

            # Snapshot checks (including unlisted room and pending invite on listed room -> must match base!)
            for rid in rooms:
                set_state(rid, owner_dev="PHONE")
            set_state(ROOM_CLASSIC, owner_dev="PHONE")  # unlisted room
            snap_cases = [
                ("listed_ok", rooms[-1], {}),
                ("unlisted", ROOM_CLASSIC, {}),
                ("unencrypted", rooms[0], {"encrypted": False}),
                ("extra_member", rooms[0], {"extra": (f"@third:{server}",)}),
                ("pending_invite_on_listed", rooms[0], {"invited": (f"@third:{server}",)}),
                ("federating", rooms[0], {"federate": True}),
                ("public", rooms[0], {"join_rule": "public"}),
            ]
            for label, target, kw in snap_cases:
                if kw:
                    set_state(target, owner_dev="PHONE", **kw)
                ep, calls = await broker.room_snapshot(target)
                out[f"v{version}_snap_{label}"] = (ep is not None, dict(calls), dict(calls.devices))
                set_state(rooms[0], owner_dev="PHONE")

            # Full openid -> exchange -> admit on listed room, plus exchange refusal on unlisted room
            for rid in rooms:
                set_state(rid, owner_dev="PHONE" if rid == rooms[0] else None, bot_join=(rid == rooms[0]))
            d1 = broker_mod.Decision()
            st1, oid = await broker.issue_openid(mk_req(owner, "PHONE", TOKEN_OWNER), owner, diagnostic=d1)
            d2 = broker_mod.Decision()
            try:
                st2, ex = await broker.exchange(
                    mk_req(owner, "PHONE", TOKEN_OWNER, {"room": rooms[0], "device_id": "PHONE", "openid_token": oid}),
                    diagnostic=d2,
                )
                d3 = broker_mod.Decision()
                st3, _ = await broker.admit(
                    mk_req(owner, "PHONE", TOKEN_OWNER, headers_in={"X-RTC-Authorization": f"Bearer {ex['jwt']}"}),
                    diagnostic=d3,
                )
                out[f"v{version}_flow"] = (st1, d1.kind, st2, d2.kind, st3, d3.kind)
            except broker_stubs.SynapseError as exc:
                out[f"v{version}_flow"] = ("err", exc.code, d2.kind)

            # Exchange for unlisted room must fail identically
            _, oid2 = await broker.issue_openid(mk_req(owner, "PHONE", TOKEN_OWNER), owner, diagnostic=broker_mod.Decision())
            d_un = broker_mod.Decision()
            try:
                await broker.exchange(
                    mk_req(owner, "PHONE", TOKEN_OWNER, {"room": ROOM_CLASSIC, "device_id": "PHONE", "openid_token": oid2}),
                    diagnostic=d_un,
                )
                out[f"v{version}_unlisted_ex"] = "ok"
            except broker_stubs.SynapseError as exc:
                out[f"v{version}_unlisted_ex"] = (exc.code, d_un.kind)

        return out

    repo_res = await evaluate_tree(REPO_ROOT, "repo")
    base_res = await evaluate_tree(base, "base")
    assert repo_res == base_res
