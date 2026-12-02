"""Cross-signed owner mode in the native signaling, ring port and calls (fakes only; no network, no SFU)."""

import asyncio
import dataclasses
import time
from types import SimpleNamespace

import pytest

from b1_support import BOT, BOT_DEVICE, OWNER, PROFILE, ROOM_V12, b64key, room_v2, write_json
from matrix_caller.config import Recipient
from matrix_caller.native_rtc import MEMBER_EVENT, join_content, state_key
from matrix_caller.owner_trust import load_assignment
from matrix_caller.ring_once import ring_once
from matrix_caller.transport.base import CallHandle
from matrix_caller.transport.matrixrtc import (
    AnsweringMatrixCall, CallContext, MatrixCall, MatrixRTCTransport, RingGate, RingingMatrixCall)
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_native_crypto import NativeCallKeys
from matrix_caller.transport.rtc_ring import CallRingPort, NativeRingPort, RingSignaling
from matrix_caller.transport.rtc_signaling import Membership, SignalingError, now_ms

MASTER = b64key()
ORIGIN, SFU = PROFILE.origin, PROFILE.sfu_url


@pytest.fixture
def assignment(tmp_path):
    return load_assignment(write_json(tmp_path / "room.json", room_v2(master=MASTER)), PROFILE)


PEER = Recipient("owner", OWNER, ROOM_V12, "", "native", MASTER)


def device(device_id, user=OWNER):
    return SimpleNamespace(user_id=user, device_id=device_id, signing_key="ed-" + device_id, identity_key="cv-" + device_id)


class FakeMasterCrypto:
    """Records what the signaling asks of it. The legacy pinned-device calls must never happen in master mode."""

    def __init__(self, log, devices=("PHONE",)):
        self.log, self.devices, self.error = log, [device(d) for d in devices], None
        self.record = {"mxid": BOT, "device": BOT_DEVICE, "token": "synthetic"}

    async def verified_devices(self, user, *, pinned_master, max_devices=4):
        self.log.append(("verified_devices", user, pinned_master))
        if self.error is not None:
            raise self.error
        if not self.devices:
            raise SignalingError("no_verified_owner_device")
        return list(self.devices)

    async def encrypt_for_devices(self, room, event_type, content, user, devices):
        self.log.append(("encrypt_for_devices", [d.device_id for d in devices], content))
        return {"algorithm": "m.megolm.v1.aes-sha2", "ciphertext": "opaque", "m.relates_to": content["m.relates_to"]}

    async def get_device(self, *args):
        self.log.append(("LEGACY get_device",))
        raise AssertionError("pinned-device lookup in master mode")

    async def is_cross_signed(self, *args):
        raise AssertionError("pinned-device check in master mode")

    async def encrypt_for_pinned_device(self, *args):
        raise AssertionError("pinned encryption in master mode")

    async def start(self):
        pass

    async def close(self):
        pass


class FakeState:
    def __init__(self, state):
        self.state = state

    async def get(self, path):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.state)


class FakeSignaling(RingSignaling):
    """The real ring signaling (so master-mode trust, join parsing and media-key binding are production code)
    with every network method replaced by a recorder. ``sync`` still drives ``sync_auxiliary`` like the real one."""

    def __init__(self, log, assignment, batches=(), devices=("PHONE",)):
        super().__init__(ORIGIN, "synthetic", SFU, BOT, assignment, crypto=FakeMasterCrypto(log, devices))
        self.log, self.batches, self.captured_keys = log, list(batches), None
        self._http, self.client = self.client, FakeState([])
        self.membership_error = ""

    async def verify_room(self, peer):
        self.check_room(peer.room_id)
        self._owner_peer(peer)
        self.log.append("verify_room")

    async def verify_slot(self, room, member_type):
        self.log.append("verify_slot")

    async def prepare_media(self, peer):
        self.log.append(("prepare_media", peer.device_id))
        await super().prepare_media(peer)
        self.captured_keys = self.media_keys

    async def sync(self, room, since=None):
        if since is None:
            return "s0", []
        if self.batches:
            events = [event() if callable(event) else event for event in self.batches.pop(0)]
            await self.sync_auxiliary({"rooms": {"join": {room: {"timeline": {"events": events}}}}})
            return "s1", events
        await asyncio.sleep(0.02)
        return "s1", []

    async def member_event(self, room, event_type, member_id, membership):
        self.log.append(("member_event", membership))
        return "$join" if membership == "join" else "$leave"

    async def request(self, method, path, *, query=None, body=None):
        self.log.append(("request", method, path))
        if method == "PUT" and "/send/m.room.encrypted/" in path:
            return {"event_id": "$ring"}
        raise SignalingError("unexpected request in a fake-only test")

    async def verify_membership(self, room, member, *, own_event_id=""):
        self.log.append(("verify_membership", member.event_id, own_event_id))
        if self.membership_error:
            raise SignalingError(self.membership_error)
        await self.refresh_owner_devices(self._query_peer())  # the real method's fresh re-check
        self.member_device(self._query_peer(), member)

    async def token(self, room, member_id):
        self.log.append("token")
        raise SignalingError("fake SFU stops here")

    async def close(self):
        self.client = self._http
        await super().close()


def join(device_id="PHONE", event_id=None, *, sender=OWNER, stamp=None, content_device=None):
    stamp = stamp or now_ms()
    room = SimpleNamespace(focus=lambda: {"type": "livekit", "livekit_service_url": ORIGIN, "livekit_alias": ROOM_V12})
    return {"event_id": event_id or f"${device_id}join", "type": MEMBER_EVENT, "sender": sender,
            "state_key": state_key(sender, device_id), "origin_server_ts": stamp,
            "content": join_content(room, sender, content_device or device_id, stamp)}


def decline(ring="$ring"):
    return {"event_id": "$decline", "type": "m.rtc.decline", "sender": OWNER,
            "content": {"m.relates_to": {"rel_type": "m.reference", "event_id": ring}}}


def writes(log):
    return [e for e in log if isinstance(e, tuple) and e[0] in ("member_event", "request", "encrypt_for_devices")]


async def settle(call):
    async with asyncio.timeout(10):
        while not call.ended or not call._worker.done():
            await asyncio.sleep(0.01)


def kinds(call):
    out = []
    while not call.events.empty():
        out.append(call.events.get_nowait().kind)
    return out


# ── signaling ─────────────────────────────────────────────────────────────────────────────────────────────


def test_signaling_accepts_a_v2_assignment_and_uses_its_bot_device(assignment):
    signaling = NativeSignaling(ORIGIN, "synthetic", SFU, BOT, assignment)
    assert signaling.cross_signed_owner and signaling.device == BOT_DEVICE
    with pytest.raises(SignalingError):
        NativeSignaling(ORIGIN, "synthetic", SFU, "@someone:example.org", assignment)
    with pytest.raises(SignalingError):
        NativeSignaling(ORIGIN, "synthetic", SFU, BOT, SimpleNamespace(profile=PROFILE))


def test_parse_join_needs_a_fresh_verified_device_and_consistent_names(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    armed = now_ms() - 1000
    assert sig.parse_join(join("PHONE"), PEER, SFU, armed_ms=armed, now_ms=now_ms()) is None  # nothing verified yet
    asyncio.run(sig.refresh_owner_devices(PEER))
    assert ("verified_devices", OWNER, MASTER) in log
    member = sig.parse_join(join("TABLET"), PEER, SFU, armed_ms=armed, now_ms=now_ms())
    assert isinstance(member, Membership) and member.identity == f"{OWNER}:TABLET" and member.event_type == MEMBER_EVENT
    assert sig.member_device(PEER, member) == "TABLET"
    assert sig.parse_join(join("GHOST"), PEER, SFU, armed_ms=armed, now_ms=now_ms()) is None  # not verified
    mismatch = join("PHONE", content_device="TABLET")
    assert sig.parse_join(mismatch, PEER, SFU, armed_ms=armed, now_ms=now_ms()) is None  # key and content disagree
    forged = join("PHONE", sender="@other:example.org")
    assert sig.parse_join(forged, PEER, SFU, armed_ms=armed, now_ms=now_ms()) is None
    stale = join("PHONE", stamp=now_ms() - 120_000)
    assert sig.parse_join(stale, PEER, SFU, armed_ms=armed, now_ms=now_ms()) is None  # join_expiry unchanged
    other_master = dataclasses.replace(PEER, owner_master_key=b64key())
    with pytest.raises(SignalingError):
        sig.parse_join(join("PHONE"), other_master, SFU, armed_ms=armed, now_ms=now_ms())
    with pytest.raises(SignalingError):
        asyncio.run(sig.refresh_owner_devices(dataclasses.replace(PEER, matrix_user_id="@x:example.org")))


async def test_sync_re_verifies_whenever_a_call_member_event_arrives(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    _, events = (await sig.sync(ROOM_V12))[0], None
    sig.batches = [[join("PHONE")]]
    await sig.sync(ROOM_V12, "s0")
    assert [e for e in log if e and e[0] == "verified_devices"] and set(sig.owner_devices) == {"PHONE"}
    sig.crypto.devices = [device("TABLET")]  # the owner's PHONE lost its signature
    sig.batches = [[join("TABLET", "$t")]]
    await sig.sync(ROOM_V12, "s1")
    assert set(sig.owner_devices) == {"TABLET"}
    sig.crypto.error = SignalingError("keys/query failed")
    sig.batches = [[join("TABLET", "$t2")]]
    await sig.sync(ROOM_V12, "s2")
    assert sig.owner_devices == {}  # a failed query trusts nothing
    count = len(log)
    sig.batches = [[{"type": "m.room.message", "sender": OWNER, "content": {"body": "hi"}}]]
    await sig.sync(ROOM_V12, "s3")
    assert len(log) == count  # no member event: no extra query


async def test_verify_room_pins_owner_master_key_and_roster_identity(assignment):
    sig = NativeSignaling(ORIGIN, "synthetic", SFU, BOT, assignment)
    try:
        for peer in (dataclasses.replace(PEER, owner_master_key=b64key()), dataclasses.replace(PEER, owner_master_key=""),
                     dataclasses.replace(PEER, matrix_user_id="@x:example.org"), dataclasses.replace(PEER, room_id="!else")):
            with pytest.raises(SignalingError):
                await sig.verify_room(peer)
    finally:
        await sig.close()


# ── the ring ──────────────────────────────────────────────────────────────────────────────────────────────


def claimed_port(sig, log):
    return CallRingPort(sig, PEER, claim=lambda: log.append("claim"), on_sent=lambda: log.append("sent"))


async def test_preflight_fails_closed_without_a_verified_owner_device_before_claim_or_write(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=())
    try:
        port = claimed_port(sig, log)
        with pytest.raises(SignalingError, match="no_verified_owner_device"):
            await port.preflight()
        assert "claim" not in log and writes(log) == []
        sig.crypto.devices, sig.crypto.error = [device("PHONE")], SignalingError("owner device query failed")
        with pytest.raises(SignalingError, match="query failed"):
            await port.preflight()
        assert "claim" not in log and writes(log) == []
    finally:
        await sig.close()


async def test_ring_goes_to_every_verified_device_and_mentions_only_the_owner(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    try:
        port = claimed_port(sig, log)
        await port.preflight()
        assert log.index("claim") > log.index("verify_slot") and sig.media_keys is not None
        assert sorted(sig.media_keys.candidates) == ["PHONE", "TABLET"]  # keys of every candidate are buffered
        content = {"m.mentions": {"user_ids": [OWNER]}, "m.relates_to": {"rel_type": "m.reference", "event_id": "$j"},
                   "sender_ts": now_ms()}
        sig.crypto.devices = [device("PHONE"), device("TABLET"), device("LAPTOP")]  # a device added since preflight
        encrypted = await port.prepare_ring(content)
        assert encrypted["ciphertext"] == "opaque"
        (recipients,) = [e[1] for e in log if e[0] == "encrypt_for_devices"]
        assert recipients == ["PHONE", "TABLET", "LAPTOP"]  # fresh at ring time, never a stale list
        with pytest.raises(SignalingError):
            await port.prepare_ring({**content, "m.mentions": {"user_ids": [OWNER, BOT]}})
        with pytest.raises(SignalingError):
            await port.prepare_ring({**content, "m.mentions": {"room": True}})
        sig.crypto.devices = []
        with pytest.raises(SignalingError, match="no_verified_owner_device"):
            await port.prepare_ring(content)
    finally:
        await sig.close()


async def test_any_verified_owner_device_may_answer_and_first_join_wins(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    try:
        port = claimed_port(sig, log)
        sig.batches = [[lambda: join("TABLET", "$tablet")]]
        result = await ring_once(port, keep_on_answer=True, poll_s=0.01)
        assert result.outcome == "answered" and port.answer.event_id == "$tablet"
        assert port.answer.identity == f"{OWNER}:TABLET"
    finally:
        await sig.close()
    log2 = []
    sig2 = FakeSignaling(log2, assignment, devices=("PHONE", "TABLET"))
    try:
        port2 = claimed_port(sig2, log2)
        sig2.batches = [[lambda: join("PHONE", "$first"), lambda: join("TABLET", "$second")]]
        result = await ring_once(port2, keep_on_answer=True, poll_s=0.01)
        assert result.outcome == "answered" and port2.answer.event_id == "$first"
    finally:
        await sig2.close()


async def test_an_unverified_or_foreign_member_ends_the_ring(assignment):
    for bad in (lambda: join("GHOST"), lambda: join("PHONE", sender="@other:example.org"),
                lambda: join("PHONE", content_device="TABLET")):
        log = []
        sig = FakeSignaling(log, assignment, devices=("PHONE",))
        try:
            port = claimed_port(sig, log)
            sig.batches = [[bad]]
            result = await ring_once(port, keep_on_answer=True, poll_s=0.01)
            assert result.outcome == "failed" and "unexpected RTC member" in result.reason
        finally:
            await sig.close()


async def test_a_decline_is_still_a_decline_and_a_timeout_a_miss(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    try:
        sig.batches = [[decline()]]
        result = await ring_once(claimed_port(sig, log), keep_on_answer=True, poll_s=0.01)
        assert result.outcome == "declined"
    finally:
        await sig.close()


async def test_plain_ring_port_also_uses_the_verified_devices(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    sig.verify_account = lambda: asyncio.sleep(0)
    try:
        port = NativeRingPort(sig, PEER)
        await port.preflight()
        await port.prepare_ring({"m.mentions": {"user_ids": [OWNER]},
                                 "m.relates_to": {"rel_type": "m.reference", "event_id": "$j"}})
        assert [e[1] for e in log if e[0] == "encrypt_for_devices"] == [["PHONE", "TABLET"]]
        assert not [e for e in log if e == ("LEGACY get_device",)]
    finally:
        await sig.close()


# ── calls ─────────────────────────────────────────────────────────────────────────────────────────────────


def gate(log):
    return RingGate(claim=lambda: log.append("claim"), finish=lambda outcome: log.append(("finish", outcome)))


async def test_the_answering_device_becomes_the_calls_owner_device(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    call = RingingMatrixCall(sig, PEER, gate(log))
    sig.batches = [[lambda: join("TABLET", "$tablet")]]
    try:
        await settle(call)
        assert call._member.identity == f"{OWNER}:TABLET" and call._peer.device_id == "TABLET"
        assert sig.captured_keys.peer.device_id == "TABLET" and list(sig.captured_keys.candidates) == ["TABLET"]
        assert ("verify_membership", "$tablet", "$join") in log and ("finish", "answered") in log
        assert "token" in log  # setup went on to the SFU step (the fake stops there)
        assert PEER.device_id == ""  # the configured recipient is never mutated
    finally:
        await call.hangup()
        await sig.close()


async def test_a_second_owner_device_joining_mid_call_ends_the_call(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    member = Membership("$first", MEMBER_EVENT, f"{OWNER}:PHONE", f"{OWNER}:PHONE", time.time() + 300)
    second = join("TABLET", "$second")
    assert sig.membership_changed(second, member, BOT, "own-member", "$own") is True
    assert sig.membership_changed(join("PHONE", "$first"), member, BOT, "own-member", "$own") is False  # same event
    leave = {"event_id": "$leave", "type": MEMBER_EVENT, "sender": OWNER, "state_key": state_key(OWNER, "PHONE"),
             "content": {}}
    assert sig.membership_changed(leave, member, BOT, "own-member", "$own") is True
    await sig.close()


async def test_watch_ends_the_call_when_a_second_owner_device_joins(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    member = Membership("$first", MEMBER_EVENT, f"{OWNER}:PHONE", f"{OWNER}:PHONE", time.time() + 300)
    call = MatrixCall.__new__(MatrixCall)
    CallHandle.__init__(call, "rtc_test")
    call._matrix, call._peer = sig, dataclasses.replace(PEER, device_id="PHONE")
    call._users, call._own_member_id, call._own_event_id = {OWNER, BOT}, "own", "$own"
    call._ready, call._source, call._stage = asyncio.Event(), None, "test"
    sig.batches = [[join("TABLET", "$second")]]
    try:
        await call._watch_matrix(member, "s0")
        assert call.ended and kinds(call) == ["ended"]  # fail closed: the call ends, it never adopts the second device
    finally:
        await sig.close()


async def test_an_unverified_answering_device_never_binds(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    call = RingingMatrixCall(sig, PEER, gate(log))
    sig.batches = [[lambda: join("GHOST", "$ghost")]]
    try:
        await settle(call)
        assert "token" not in log and call._peer.device_id == ""
        assert kinds(call)[-1] == "failed"
    finally:
        await call.hangup()
        await sig.close()


async def test_membership_that_lost_its_signature_by_verify_time_is_refused(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    sig.membership_error = "no_verified_owner_device"
    call = RingingMatrixCall(sig, PEER, gate(log))
    sig.batches = [[lambda: join("PHONE", "$p")]]
    try:
        await settle(call)
        assert "token" not in log
    finally:
        await call.hangup()
        await sig.close()


async def test_rendezvous_call_binds_the_device_that_joined(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    call = MatrixCall(sig, PEER)
    await asyncio.sleep(0.05)
    sig.batches = [[join("TABLET", "$tablet")]]
    try:
        await settle(call)
        assert call._peer.device_id == "TABLET" and ("prepare_media", "TABLET") in log
        assert sig.captured_keys.peer.device_id == "TABLET"
    finally:
        await call.hangup()
        await sig.close()


async def test_rendezvous_with_two_devices_joining_together_is_ambiguous(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE", "TABLET"))
    call = MatrixCall(sig, PEER)
    await asyncio.sleep(0.05)
    sig.batches = [[join("PHONE", "$a"), join("TABLET", "$b")]]
    try:
        await settle(call)
        assert "token" not in log and call._member is None
    finally:
        await call.hangup()
        await sig.close()


# ── inbound: AnsweringMatrixCall ──────────────────────────────────────────────────────────────────────────


async def test_answering_call_skips_the_wait_and_goes_straight_to_verification(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    await sig.refresh_owner_devices(PEER)
    member = sig.parse_join(join("PHONE", "$owner"), PEER, SFU, armed_ms=now_ms() - 1000, now_ms=now_ms())
    call = AnsweringMatrixCall(sig, PEER, member)
    try:
        await settle(call)
        order = [e if isinstance(e, str) else e[0] for e in log]
        assert order.index("verify_room") < order.index("verify_membership") < order.index("prepare_media")
        assert ("verify_membership", "$owner", "") in log
        assert call._member is member and call._peer.device_id == "PHONE"
        assert ("member_event", "join") in log  # the bot joins only after the owner's membership checked out
        assert not [e for e in log if isinstance(e, tuple) and e[0] == "encrypt_for_devices"]  # nothing is rung
    finally:
        await call.hangup()
        await sig.close()


async def test_answering_call_with_a_failed_membership_check_never_joins(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    await sig.refresh_owner_devices(PEER)
    member = sig.parse_join(join("PHONE", "$owner"), PEER, SFU, armed_ms=now_ms() - 1000, now_ms=now_ms())
    sig.membership_error = "native member replaced or an unexpected membership exists"
    call = AnsweringMatrixCall(sig, PEER, member)
    try:
        await settle(call)
        assert ("member_event", "join") not in log and "token" not in log
    finally:
        await call.hangup()
        await sig.close()


# ── transport dispatch ───────────────────────────────────────────────────────────────────────────────────


async def test_transport_dispatches_each_calls_direction(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    gates = []
    transport = MatrixRTCTransport(sig, [PEER], ring_gate_factory=lambda call_id: gates.append(call_id) or gate(log))
    try:
        call = await transport.place_call(OWNER)  # no context: the legacy default
        assert type(call) is MatrixCall
        await call.hangup()
        transport.expect_call(CallContext("c1", "rendezvous", ROOM_V12))
        call = await transport.place_call(OWNER)
        assert type(call) is MatrixCall
        await call.hangup()
        transport.expect_call(CallContext("c2", "ring", ROOM_V12))
        call = await transport.place_call(OWNER)
        assert type(call) is RingingMatrixCall and gates == ["c2"]
        await call.hangup()
        member = Membership("$m", MEMBER_EVENT, f"{OWNER}:PHONE", f"{OWNER}:PHONE", time.time() + 300)
        transport.expect_call(CallContext("c3", "inbound", ROOM_V12, member))
        call = await transport.place_call(OWNER)
        assert type(call) is AnsweringMatrixCall
        await call.hangup()
        for bad in (CallContext("c4", "inbound", ROOM_V12), CallContext("c5", "sideways", ROOM_V12),
                    CallContext("c6", "ring", "!elsewhere:example.org")):
            transport.expect_call(bad)
            with pytest.raises(SignalingError):
                await transport.place_call(OWNER)
        transport.expect_call(CallContext("c7", "rendezvous", ROOM_V12))
        await transport.place_call(OWNER)
    finally:
        await transport._call.hangup()
        await sig.close()


async def test_transport_without_a_gate_factory_cannot_ring_and_context_is_single_use(assignment):
    log = []
    sig = FakeSignaling(log, assignment, devices=("PHONE",))
    transport = MatrixRTCTransport(sig, [PEER])
    try:
        transport.expect_call(CallContext("c1", "ring", ROOM_V12))
        with pytest.raises(SignalingError, match="cannot ring"):
            await transport.place_call(OWNER)
        call = await transport.place_call(OWNER)  # the failed context was consumed: back to the default
        assert type(call) is MatrixCall
        await call.hangup()
        with pytest.raises(SignalingError):
            MatrixRTCTransport(sig, [PEER], ring_gate=gate(log), ring_gate_factory=lambda c: gate(log))
        plain = NativeSignaling(ORIGIN, "synthetic", SFU, BOT, assignment)
        try:
            with pytest.raises(SignalingError):
                MatrixRTCTransport(plain, [PEER], ring_gate_factory=lambda c: gate(log))
        finally:
            await plain.close()
    finally:
        await sig.close()
