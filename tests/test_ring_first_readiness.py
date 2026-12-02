"""Bot-first ring readiness. Fake-only: no homeserver, SFU, LiveKit room or Olm store is ever contacted.

``token`` is the first SFU contact in every fake and it stops there, so "token not in log" proves the SFU was never
reached. Every identifier and token here is synthetic.
"""

import asyncio
import time
from types import SimpleNamespace

import pytest

import matrix_caller.ring_once as ring_once_module
import matrix_caller.transport.matrixrtc as matrixrtc
from matrix_caller.config import Recipient
from matrix_caller.native_rtc import MEMBER_EVENT, NativeRoom, RtcProfile, join_content, state_key
from matrix_caller.ring_once import DECLINE_EVENT
from matrix_caller.ringing import RING_EVENT
from matrix_caller.store import CallStore
from matrix_caller.transport.matrixrtc import MatrixCall, MatrixRTCTransport, RingGate, RingingMatrixCall
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_ring import CallRingPort, RingSignaling
from matrix_caller.transport.rtc_signaling import MatrixSignaling, Membership, SignalingError, now_ms

PROFILE = RtcProfile("example.org", "https://matrix.example.org:8448", "wss://matrix.example.org:8448/livekit/sfu",
                     "rtc-native/room.json")
OWNER = "@owner:example.org"
BOT = "@bot:example.org"
ROOM = NativeRoom("!media:example.org", {OWNER: "PHONE", BOT: "BOTDEV"}, PROFILE)
PEER = Recipient("owner", OWNER, ROOM.room_id, "PHONE", "native")
TRIAL = "a" * 32


class FakeCrypto:
    def __init__(self, log, *, encrypt_error=None):
        self.log, self.encrypt_error = log, encrypt_error

    async def get_device(self, user, device):
        self.log.append(("get_device", user, device))
        return SimpleNamespace(user_id=user, device_id=device, signing_key="ed-" + device, identity_key="cv-" + device)

    async def is_cross_signed(self, user, device, signing_key):
        return (user, device) == (OWNER, "PHONE")

    async def encrypt_for_pinned_device(self, room, event_type, content, user, device):
        self.log.append(("encrypt", room, event_type, user, device))
        if self.encrypt_error is not None:
            raise self.encrypt_error
        return {"algorithm": "m.megolm.v1.aes-sha2", "ciphertext": "opaque", "m.relates_to": content["m.relates_to"]}

    async def close(self):
        pass


class FakeState:
    def __init__(self, state):
        self.state = state

    async def get(self, path):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.state)


class FakeRing(RingSignaling):
    """The real ``RingSignaling`` (so the transport's isinstance gate and the native join parser are the production
    ones) with every network method replaced by a recorder."""

    def __init__(self, log, batches=(), *, state=(), encrypt_error=None, leave_failures=0, slow_room=0.0):
        super().__init__(PROFILE.origin, "synthetic", PROFILE.sfu_url, BOT, ROOM,
                         crypto=FakeCrypto(log, encrypt_error=encrypt_error))
        self.log, self.batches = log, list(batches)
        self._http, self.client = self.client, FakeState(list(state))
        self.leave_failures, self.slow_room = leave_failures, slow_room

    async def verify_room(self, peer):
        self.check_room(peer.room_id)
        if self.slow_room:
            await asyncio.sleep(self.slow_room)
        self.log.append("verify_room")

    async def verify_slot(self, room, member_type):
        self.log.append("verify_slot")

    async def prepare_media(self, peer):
        self.log.append("prepare_media")
        await super().prepare_media(peer)

    async def sync(self, room, since=None):
        if since is None:
            return "s0", []
        if self.batches:
            return "s1", [event() if callable(event) else event for event in self.batches.pop(0)]
        await asyncio.sleep(0.01)
        return "s1", []

    async def member_event(self, room, event_type, member_id, membership):
        self.check_room(room)
        self.log.append(("member_event", membership))
        if membership == "leave" and self.leave_failures:
            self.leave_failures -= 1
            raise SignalingError("Matrix did not confirm the native state write")
        return "$join" if membership == "join" else "$leave"

    async def request(self, method, path, *, query=None, body=None):
        self.log.append(("request", method, path))
        if method == "PUT" and "/send/m.room.encrypted/" in path:
            return {"event_id": "$ring"}
        raise SignalingError("unexpected request in a fake-only test")

    async def verify_membership(self, room, member, *, own_event_id=""):
        self.log.append(("verify_membership", member.event_id, own_event_id))

    async def token(self, room, member_id):
        self.log.append("token")
        raise SignalingError("fake SFU stops here")

    async def close(self):
        self.client = self._http
        await super().close()


def pinned_join(event_id="$answer", device="PHONE"):
    stamp = now_ms()
    return {"event_id": event_id, "type": MEMBER_EVENT, "sender": OWNER, "state_key": state_key(OWNER, device),
            "origin_server_ts": stamp, "content": join_content(ROOM, OWNER, device, stamp)}


def decline():
    return {"event_id": "$decline", "type": DECLINE_EVENT, "sender": OWNER,
            "content": {"m.relates_to": {"rel_type": "m.reference", "event_id": "$ring"}}}


def logged_gate(log):
    return RingGate(claim=lambda: log.append("claim"), finish=lambda outcome: log.append(("finish", outcome)))


def finishes(log):
    return [e for e in log if isinstance(e, tuple) and e[0] == "finish"]


def writes(log):
    return [e for e in log if isinstance(e, tuple) and e[0] in ("member_event", "request", "encrypt")]


def room_sends(log):
    return [e for e in log if isinstance(e, tuple) and e[0] == "request" and e[1] == "PUT"]


def kinds(call):
    out = []
    while not call.events.empty():
        out.append(call.events.get_nowait().kind)
    return out


async def settle(call):
    async with asyncio.timeout(10):
        while not call.ended or not call._worker.done():
            await asyncio.sleep(0.01)


async def until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


async def place(matrix, gate):
    transport = MatrixRTCTransport(matrix, [PEER], ring_gate=gate)
    call = await transport.place_call(OWNER)
    assert isinstance(call, RingingMatrixCall)
    return transport, call


# ── NativeSignaling.verify_membership ───────────────────────────────────────────────────────────────────


def member_state(event_id, sender=OWNER, device="PHONE", content=None):
    return {"type": MEMBER_EVENT, "event_id": event_id, "sender": sender, "state_key": state_key(sender, device),
            "content": {"application": "m.call"} if content is None else content}


PEER_JOIN = member_state("$peer")
OWN_JOIN = member_state("$own", BOT, "BOTDEV")


async def verify_membership(state, *, own_event_id=None, valid_for=60.0):
    matrix = NativeSignaling(PROFILE.origin, "synthetic", PROFILE.sfu_url, BOT, ROOM)
    slots = []

    async def verify_slot(room, member_type):
        slots.append((room, member_type))

    http = matrix.client
    matrix.verify_slot, matrix.client = verify_slot, FakeState(state)
    member = Membership("$peer", MEMBER_EVENT, "member", "member", time.time() + valid_for)
    try:
        if own_event_id is None:
            await matrix.verify_membership(ROOM.room_id, member)  # the phone-first call's exact old call shape
        else:
            await matrix.verify_membership(ROOM.room_id, member, own_event_id=own_event_id)
    finally:
        matrix.client = http
        await matrix.close()
    assert slots == [(ROOM.room_id, MEMBER_EVENT)]


@pytest.mark.parametrize("state, own", [
    ([PEER_JOIN], None),
    ([PEER_JOIN, member_state("$left", content={})], None),  # a left membership (empty content) is not live
    ([PEER_JOIN, OWN_JOIN], "$own"),
    ([OWN_JOIN, PEER_JOIN, member_state("$gone", BOT, "BOTDEV", content={})], "$own"),
], ids=["default-peer-only", "default-ignores-left", "own-and-peer", "own-peer-and-left"])
async def test_verify_membership_accepts_exactly_the_pinned_peer_and_the_own_join_when_given(state, own):
    await verify_membership(state, own_event_id=own)


@pytest.mark.parametrize("state, own, valid_for", [
    ([PEER_JOIN, OWN_JOIN], None, 60.0),       # default arg is the old behavior: any other live member refuses
    ([], None, 60.0),
    ([PEER_JOIN], "$own", 60.0),                # own join missing
    ([OWN_JOIN], "$own", 60.0),                 # peer missing
    ([PEER_JOIN, OWN_JOIN, member_state("$extra", "@other:example.org", "X")], "$own", 60.0),  # extra member
    ([member_state("$peer2"), OWN_JOIN], "$own", 60.0),  # peer replaced
    ([PEER_JOIN, member_state("$own2", BOT, "BOTDEV")], "$own", 60.0),  # own join replaced
    ([PEER_JOIN], None, -1.0),                  # peer membership expired
], ids=["default-refuses-own", "empty", "own-missing", "peer-missing", "extra-member", "peer-replaced",
        "own-replaced", "expired"])
async def test_verify_membership_refuses_missing_extra_or_replaced_members(state, own, valid_for):
    with pytest.raises(SignalingError, match="replaced or an unexpected membership"):
        await verify_membership(state, own_event_id=own, valid_for=valid_for)


async def test_verify_membership_refuses_a_state_snapshot_that_is_not_a_list_of_events():
    for state in ({"events": [PEER_JOIN]}, [PEER_JOIN, "junk"]):
        with pytest.raises(SignalingError, match="state unavailable"):
            await verify_membership(state)


# ── RingingMatrixCall outcomes and the one-shot gate ────────────────────────────────────────────────────


async def test_missed_ring_finishes_missed_once_leaves_and_never_reaches_the_sfu(monkeypatch):
    real = ring_once_module.ring_once

    def fast(port, **kwargs):  # the reviewed ring_once, on a clock that runs one second per reading
        stamp = [time.time()]

        def clock():
            stamp[0] += 1.0
            return stamp[0]

        return real(port, clock=clock, poll_s=0.0, **kwargs)

    monkeypatch.setattr(ring_once_module, "ring_once", fast)
    log = []
    transport, call = await place(FakeRing(log), logged_gate(log))
    try:
        await settle(call)
        events = kinds(call)
        assert "ringing" in events and events[-1] == "missed" and call.ring_outcome == "missed"
        assert log.count("claim") == 1 and finishes(log) == [("finish", "missed")]
        assert log.count(("member_event", "leave")) == 1 and len(room_sends(log)) == 1
        assert "token" not in log and not any(e[0] == "verify_membership" for e in log if isinstance(e, tuple))
    finally:
        await transport.close()
    assert finishes(log) == [("finish", "missed")] and log.count(("member_event", "leave")) == 1


async def test_refused_ring_into_a_live_call_consumes_the_claim_and_writes_nothing():
    log = []
    stale = member_state("$stale")
    transport, call = await place(FakeRing(log, state=[stale]), logged_gate(log))
    try:
        await settle(call)
        assert kinds(call)[-1] == "failed" and call.ring_outcome == "refused"
        assert log.count("claim") == 1 and finishes(log) == [("finish", "refused")]
        assert writes(log) == [] and "token" not in log
    finally:
        await transport.close()


async def test_ring_key_failure_never_reaches_the_room_and_leaves():
    log = []
    matrix = FakeRing(log, encrypt_error=SignalingError("pinned recipient device does not match"))
    transport, call = await place(matrix, logged_gate(log))
    try:
        await settle(call)
        assert kinds(call)[-1] == "failed" and call.ring_outcome == "failed"
        assert log.count("claim") == 1 and finishes(log) == [("finish", "failed")]
        assert room_sends(log) == [] and ("member_event", "leave") in log and "token" not in log
    finally:
        await transport.close()


async def test_answered_ring_finishes_once_and_the_call_owns_exactly_one_leave():
    log = []
    transport, call = await place(FakeRing(log, [[pinned_join]]), logged_gate(log))
    try:
        await settle(call)
        assert call.ring_outcome == "answered" and finishes(log) == [("finish", "answered")]
        assert log.index(("verify_membership", "$answer", "$join")) < log.index("token")
    finally:
        await transport.close()
    assert log.count("claim") == 1 and finishes(log) == [("finish", "answered")]
    assert log.count(("member_event", "leave")) == 1


async def test_hangup_during_the_ring_finishes_failed_exactly_once_and_leaves():
    log = []
    transport, call = await place(FakeRing(log), logged_gate(log))
    try:
        await until(lambda: room_sends(log))  # the ring is out; the call is watching for an answer
        await call.hangup()
        assert call.ring_outcome == "failed" and finishes(log) == [("finish", "failed")]
        assert log.count("claim") == 1 and log.count(("member_event", "leave")) == 1 and "token" not in log
    finally:
        await transport.close()
    assert finishes(log) == [("finish", "failed")] and log.count(("member_event", "leave")) == 1


async def test_unanswered_ring_whose_leave_was_lost_is_left_again_on_hangup():
    log = []
    transport, call = await place(FakeRing(log, [[decline]], leave_failures=1), logged_gate(log))
    try:
        await settle(call)
        assert finishes(log) == [("finish", "failed")]  # a lost leave makes the ring an honest failure
        await call.hangup()
        assert log.count(("member_event", "leave")) == 2 and "token" not in log
    finally:
        await transport.close()
    assert log.count(("member_event", "leave")) == 2 and finishes(log) == [("finish", "failed")]


async def test_slow_preflight_fails_before_the_claim_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(matrixrtc, "RING_PREFLIGHT_BUDGET_S", 0.05)
    log = []
    transport, call = await place(FakeRing(log, slow_room=0.2), logged_gate(log))
    try:
        await settle(call)
        assert kinds(call)[-1] == "failed" and call.ring_outcome == ""
        assert "claim" not in log and finishes(log) == [] and writes(log) == [] and "token" not in log
    finally:
        await transport.close()


async def test_gate_refusal_writes_nothing_and_records_no_outcome():
    log = []

    def refuse():
        log.append("claim")
        raise RuntimeError("no ring approval")

    gate = RingGate(claim=refuse, finish=lambda outcome: log.append(("finish", outcome)))
    transport, call = await place(FakeRing(log, [[decline]]), gate)
    try:
        await settle(call)
        assert kinds(call)[-1] == "failed" and finishes(log) == [] and writes(log) == []
    finally:
        await transport.close()


async def test_ring_answer_deadline_is_bounded_and_only_tightened_once_sent():
    log = []
    started = time.time()
    transport, call = await place(FakeRing(log), logged_gate(log))
    try:
        window = (ring_once_module.RING_LIFETIME_MS / 1000 + ring_once_module.WATCH_GRACE_S
                  + matrixrtc.MEDIA_SETUP_BUDGET_S)
        initial = call.answer_deadline
        created = initial - matrixrtc.RING_PREFLIGHT_BUDGET_S - window
        assert started - 0.01 <= created <= time.time() + 0.01
        await until(lambda: room_sends(log))
        assert time.time() < call.answer_deadline <= initial
    finally:
        await transport.close()


async def test_service_ring_gate_consumes_one_store_approval_per_ring(tmp_path):
    from matrix_caller import service

    store = CallStore(tmp_path / "calls.db")
    log = []
    matrix = FakeRing(log, [[decline]])
    transport = MatrixRTCTransport(matrix, [PEER], ring_gate=service.ring_gate(store, TRIAL))
    try:
        call = await transport.place_call(OWNER)  # ring-first is configured, but nothing was approved
        await settle(call)
        assert kinds(call)[-1] == "failed" and writes(log) == [] and store.ring_approval(TRIAL) is None
        store.approve_ring(TRIAL, now=time.time())  # the operator's explicit approval: exactly one ring
        call = await transport.place_call(OWNER)
        await settle(call)
        assert store.ring_approval(TRIAL)["outcome"] == "declined"
        sent = len(writes(log))
        matrix.batches.append([decline])
        call = await transport.place_call(OWNER)
        await settle(call)
        assert kinds(call)[-1] == "failed" and len(writes(log)) == sent  # consumed: no second ring
    finally:
        await transport.close()


# ── transport selection: phone-first stays the default ──────────────────────────────────────────────────


async def test_phone_first_call_has_no_ring_bound_claims_nothing_and_writes_nothing():
    log = []
    matrix = FakeRing(log)  # even on the ring signaling, no gate means the old phone-first call
    transport = MatrixRTCTransport(matrix, [PEER])
    try:
        call = await transport.place_call(OWNER)
        assert type(call) is MatrixCall and call.answer_deadline is None and not hasattr(call, "ring_outcome")
        await asyncio.sleep(0.05)
        await call.hangup()
        assert writes(log) == [] and "claim" not in log and "token" not in log
    finally:
        await transport.close()


async def test_ring_gate_needs_the_ring_signaling_and_exactly_one_recipient():
    gate = RingGate(lambda: None, lambda outcome: None)
    for matrix in (MatrixSignaling(PROFILE.origin, "synthetic", PROFILE.sfu_url, BOT),
                   NativeSignaling(PROFILE.origin, "synthetic", PROFILE.sfu_url, BOT, ROOM)):
        try:
            with pytest.raises(SignalingError, match="ring signaling"):
                MatrixRTCTransport(matrix, [PEER], ring_gate=gate)
        finally:
            await matrix.close()
    matrix = FakeRing([])
    try:
        with pytest.raises(SignalingError, match="ring signaling"):
            MatrixRTCTransport(matrix, [], ring_gate=gate)
        other = Recipient("other", "@other:example.org", ROOM.room_id, "X", "native")
        with pytest.raises(SignalingError, match="ring signaling"):
            MatrixRTCTransport(matrix, [PEER, other], ring_gate=gate)
    finally:
        await matrix.close()


# ── the ring is encrypted for, and mentions, exactly the pinned owner device ─────────────────────────────


async def test_ring_port_refuses_any_mention_but_exactly_the_pinned_owner():
    log = []
    matrix = FakeRing(log)
    port = CallRingPort(matrix, PEER, claim=lambda: None, on_sent=lambda: None)
    base = {"m.relates_to": {"rel_type": "m.reference", "event_id": "$join"}, "sender_ts": now_ms()}
    try:
        for mentions in (None, {"user_ids": []}, {"user_ids": [OWNER, "@other:example.org"]},
                         {"user_ids": ["@other:example.org"]}, {"room": True, "user_ids": [OWNER]}):
            content = dict(base) if mentions is None else {**base, "m.mentions": mentions}
            with pytest.raises(SignalingError, match="pinned owner"):
                await port.prepare_ring(content)
        assert not [e for e in log if isinstance(e, tuple) and e[0] == "encrypt"]
        await port.prepare_ring({**base, "m.mentions": {"user_ids": [OWNER]}})
        assert [e for e in log if isinstance(e, tuple) and e[0] == "encrypt"] == [
            ("encrypt", ROOM.room_id, RING_EVENT, OWNER, "PHONE")]
    finally:
        await matrix.close()


RING_CONTENT = {"notification_type": "ring", "m.relates_to": {"rel_type": "m.reference", "event_id": "$join"},
                "m.mentions": {"user_ids": [OWNER]}}


def pinned_crypto(tmp_path, device, *, send_error=None):
    pytest.importorskip("olm")
    pytest.importorskip("mautrix.crypto.sessions")
    from matrix_caller.transport.rtc_native_crypto import NativeCryptoDevice

    crypto = NativeCryptoDevice({"mxid": BOT, "device": "BOTDEV", "token": "synthetic"}, tmp_path, profile=PROFILE)
    sent = []

    async def get_device(user, device_id):
        if isinstance(device, Exception):
            raise device
        return device

    async def is_cross_signed(user, device_id, key):
        return True

    async def send(target, event_type, content):
        if send_error is not None:
            raise send_error
        sent.append((target, event_type, content))

    crypto.get_device, crypto.is_cross_signed = get_device, is_cross_signed
    # No ``crypto_store`` on the fake machine: any attempt to persist the one-event session would raise.
    crypto.machine = SimpleNamespace(send_encrypted_to_device=send, account=SimpleNamespace(identity_key="cv-bot"),
                                     client=SimpleNamespace(device_id="BOTDEV"))
    return crypto, sent


def device(user=OWNER, device_id="PHONE"):
    return SimpleNamespace(user_id=user, device_id=device_id, signing_key="ed-" + device_id,
                           identity_key="cv-" + device_id)


@pytest.mark.parametrize("returned, error", [
    (device(device_id="OTHER"), SignalingError),          # a different device of the owner
    (device(user="@other:example.org"), SignalingError),  # the right device id under another account
    (KeyError("no device keys"), KeyError),               # the pinned device has no published keys
], ids=["wrong-device", "wrong-user", "missing-keys"])
async def test_pinned_encryption_fails_closed_before_any_room_key_leaves(tmp_path, returned, error):
    crypto, sent = pinned_crypto(tmp_path, returned)
    with pytest.raises(error):
        await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, RING_CONTENT, OWNER, "PHONE")
    assert sent == []


async def test_pinned_encryption_failure_returns_no_event(tmp_path):
    crypto, sent = pinned_crypto(tmp_path, device(), send_error=RuntimeError("olm failure"))
    with pytest.raises(RuntimeError):
        await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, RING_CONTENT, OWNER, "PHONE")
    assert sent == []


async def test_pinned_encryption_shares_one_room_key_with_exactly_the_pinned_device(tmp_path):
    pinned = device()
    crypto, sent = pinned_crypto(tmp_path, pinned)  # skips unless python-olm and mautrix are installed
    from mautrix.types import EventType

    event = await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, RING_CONTENT, OWNER, "PHONE")
    ((target, event_type, share),) = sent
    assert target is pinned and event_type == EventType.ROOM_KEY and share.room_id == ROOM.room_id
    assert share.session_id == event["session_id"] and event["m.relates_to"] == RING_CONTENT["m.relates_to"]
    assert set(event) == {"algorithm", "sender_key", "device_id", "session_id", "ciphertext", "m.relates_to"}
    assert "m.mentions" not in event and "notification_type" not in event["ciphertext"]
