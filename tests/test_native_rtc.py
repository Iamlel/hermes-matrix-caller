import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from matrix_caller.config import Recipient
from matrix_caller.native_rtc import MEMBER_EVENT, NativeRoom, RtcProfile, join_content, join_expiry, state_key
from matrix_caller.ring_once import DECLINE_EVENT
from matrix_caller.ringing import RING_EVENT
from matrix_caller.store import RING_APPROVAL_S, CallStore, Origin, TrialApprovalError
from matrix_caller.transport.base import CallHandle
from matrix_caller.transport.matrixrtc import MatrixCall, MatrixRTCTransport, RingGate, RingingMatrixCall
from matrix_caller.transport.rtc_native import NativeSignaling
from matrix_caller.transport.rtc_native_crypto import media_key_message, parse_key_message
from matrix_caller.transport.rtc_ring import RingSignaling
from matrix_caller.transport.rtc_signaling import SignalingError, now_ms

PROFILE = RtcProfile("example.org", "https://matrix.example.org:8448", "wss://matrix.example.org:8448/livekit/sfu",
                     "rtc-native/room.json")
ORIGIN, SFU = PROFILE.origin, PROFILE.sfu_url
CALLER = "@caller:example.org"
BOT = "@bot:example.org"
ROOM = NativeRoom("!test", {CALLER: "IPHONE", BOT: "BOT"}, PROFILE)
STAMP = 1_700_000_000_000


def app_event():
    return {"event_id": "$native", "type": "org.matrix.msc3401.call.member", "sender": CALLER,
            "state_key": f"_{CALLER}_IPHONE_m.call", "origin_server_ts": STAMP,
            "content": {"application": "m.call", "call_id": "", "scope": "m.room", "device_id": "IPHONE",
                        "membershipID": f"{CALLER}:IPHONE", "created_ts": STAMP - 20, "expires": 300_000,
                        "foci_preferred": [{"type": "livekit", "livekit_alias": "!test", "livekit_service_url": ORIGIN}],
                        "focus_active": {"type": "livekit", "focus_selection": "multi_sfu"}, "m.call.intent": "audio"}}


def expiry(event):
    return join_expiry(event, ROOM, CALLER, "IPHONE", armed_ms=STAMP - 100, now_ms=STAMP + 100)


def test_pinned_emitter_and_bounded_native_expiry():
    assert join_content(ROOM, CALLER, "IPHONE", STAMP - 20) == app_event()["content"]
    assert expiry(app_event()) == (STAMP - 20 + 300_000) / 1000


def test_native_olm_key_wire_shape_and_bounds():
    key = bytes(range(32))
    content = media_key_message(ROOM.room_id, CALLER, "IPHONE", key, STAMP)
    assert content["session"] == {"application": "m.call", "call_id": "", "scope": "m.room"}
    assert content["keys"]["key"] == "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8="
    assert parse_key_message(content, ROOM.room_id, CALLER, "IPHONE", STAMP, STAMP + 20) == (STAMP, 0, key)
    assert parse_key_message(content, "!other", CALLER, "IPHONE", STAMP, STAMP + 20) is None
    assert parse_key_message(content, ROOM.room_id, BOT, "IPHONE", STAMP, STAMP + 20) is None
    assert parse_key_message(content, ROOM.room_id, CALLER, "OTHER", STAMP, STAMP + 20) is None
    assert parse_key_message(content, ROOM.room_id, CALLER, "IPHONE", STAMP + 3000, STAMP + 3020) is None
    content["keys"]["index"] = 255
    assert parse_key_message(content, ROOM.room_id, CALLER, "IPHONE", STAMP, STAMP + 20) is None


@pytest.mark.parametrize("change", [
    {"type": "m.rtc.member"}, {"sender": BOT}, {"state_key": f"_{CALLER}_OTHER_m.call"},
    {"origin_server_ts": STAMP - 101}, {"unsigned": {"redacted_because": {}}}, {"content": {}},
])
def test_refuses_non_current_or_wrong_native_event(change):
    assert expiry({**app_event(), **change}) is None


@pytest.mark.parametrize("change", [
    {"call_id": "room"}, {"scope": "room"}, {"device_id": "OTHER"}, {"membershipID": f"{CALLER}:OTHER"},
    {"expires": True}, {"expires": 100}, {"expires": 4 * 60 * 60 * 1000}, {"created_ts": STAMP - 60_000},
    {"focus_active": {"type": "livekit", "focus_selection": "oldest_membership"}}, {"foci_preferred": []},
    {"slot_id": "m.call#room"}, {"sticky_key": "alias"},
])
def test_refuses_other_room_state_dialects_or_fields(change):
    event = app_event()
    event["content"].update(change)
    assert expiry(event) is None


@pytest.mark.asyncio
async def test_watch_revokes_on_same_key_leave_or_replacement_and_alias():
    matrix = NativeSignaling(ORIGIN, "synthetic", SFU, BOT, ROOM)
    peer = Recipient("qa", CALLER, ROOM.room_id, "IPHONE", "native")
    try:
        event = app_event()
        member = matrix.parse_join(event, peer, SFU, armed_ms=STAMP - 100, now_ms=STAMP + 100)
        assert member.identity == f"{CALLER}:IPHONE"
        assert not matrix.membership_changed(event, member, BOT, "unused")
        for replacement in ({**event, "event_id": "$leave", "content": {}},
                            {**event, "event_id": "$next"}, {**event, "type": "m.call.member", "event_id": "$alias"}):
            assert matrix.membership_changed(replacement, member, BOT, "unused")
        own = {"sender": BOT, "type": MEMBER_EVENT, "state_key": state_key(BOT, "BOT"), "event_id": "$bot"}
        assert not matrix.membership_changed(own, member, BOT, "unused", "$bot")
        assert matrix.membership_changed({**own, "event_id": "$bot-leave", "content": {}}, member, BOT, "unused", "$bot")
        assert MEMBER_EVENT in json.loads(matrix.sync_filter(ROOM.room_id))["room"]["state"]["types"]
    finally:
        await matrix.close()


def test_native_room_read_binds_users_to_the_profile_server(tmp_path):
    file = tmp_path / "room.json"
    file.write_text(json.dumps({"version": 1, "room_id": "!test", "devices": {CALLER: "IPHONE", BOT: "BOT"}}))
    room = NativeRoom.read(file, PROFILE)
    assert room == ROOM and room.focus()["livekit_service_url"] == ORIGIN
    other = RtcProfile("other.example.net", ORIGIN, SFU, "rtc-native/room.json")
    with pytest.raises(ValueError, match="device assignment"):
        NativeRoom.read(file, other)
    with pytest.raises(TypeError):
        NativeRoom.read(file, None)
    with pytest.raises(TypeError):
        NativeRoom("!test", {CALLER: "IPHONE", BOT: "BOT"}, {"server_name": "example.org"})


def test_native_room_read_keeps_exactly_two_pinned_devices(tmp_path):
    file = tmp_path / "room.json"
    for devices in ({CALLER: "IPHONE"}, {CALLER: "IPHONE", BOT: "BOT", "@third:example.org": "X"},
                    {CALLER: "bad device", BOT: "BOT"}, {CALLER: "IPHONE", "@Upper:example.org": "BOT"}):
        file.write_text(json.dumps({"version": 1, "room_id": "!test", "devices": devices}))
        with pytest.raises(ValueError):
            NativeRoom.read(file, PROFILE)
    file.write_text('{"version": 1, "room_id": "!a", "room_id": "!b", "devices": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        NativeRoom.read(file, PROFILE)


@pytest.mark.asyncio
async def test_native_signaling_refuses_origin_or_sfu_outside_the_profile():
    from matrix_caller.transport.rtc_signaling import SignalingError

    for base, sfu, bot in (("https://matrix.example.net:8448", SFU, BOT),
                           (ORIGIN, "wss://matrix.example.org:8448/other", BOT),
                           (ORIGIN, SFU, "@stranger:example.org")):
        with pytest.raises(SignalingError):
            NativeSignaling(base, "synthetic", sfu, bot, ROOM)
    matrix = NativeSignaling(ORIGIN + "/", "synthetic", SFU, BOT, ROOM)
    try:
        assert matrix.origin == ORIGIN and str(matrix.exchange.base_url).rstrip("/") == ORIGIN
    finally:
        await matrix.close()


def test_native_crypto_device_requires_a_validated_profile(tmp_path):
    from matrix_caller.transport.rtc_native_crypto import NativeCryptoDevice
    from matrix_caller.transport.rtc_signaling import SignalingError

    record = {"mxid": BOT, "device": "BOT", "token": "synthetic"}
    with pytest.raises(TypeError):
        NativeCryptoDevice(record, tmp_path)
    with pytest.raises(SignalingError):
        NativeCryptoDevice(record, tmp_path, profile={"origin": ORIGIN})
    assert NativeCryptoDevice(record, tmp_path, profile=PROFILE).origin == ORIGIN


# ── bot-first ring (G3) ─────────────────────────────────────────────────────────────────────────────────
# Fake-only: no homeserver, no SFU, no LiveKit room, no Olm store. ``token`` is the first SFU contact and the
# fake stops there, so "token not in log" means the SFU was never reached.

PEER = Recipient("owner", CALLER, ROOM.room_id, "IPHONE", "native")
TRIAL = "0" * 32


class FakeRingCrypto:
    def __init__(self, log):
        self.log = log

    async def get_device(self, user, device):
        self.log.append(("get_device", user, device))
        return SimpleNamespace(user_id=user, device_id=device, signing_key="ed-" + device, identity_key="cv-" + device)

    async def is_cross_signed(self, user, device, signing_key):
        return True

    async def encrypt_for_pinned_device(self, room, event_type, content, user, device):
        self.log.append(("encrypt", room, event_type, user, device, content))
        return {"algorithm": "m.megolm.v1.aes-sha2", "ciphertext": "opaque", "m.relates_to": content["m.relates_to"]}

    async def close(self):
        pass


class FakeState:
    def __init__(self, state):
        self.state = state

    async def get(self, path):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.state)


class FakeRingSignaling(RingSignaling):
    """The real ``RingSignaling`` class (so the transport's isinstance gate and the native join parser are the
    production ones) with every network method replaced by a recorder."""

    def __init__(self, log, batches=()):
        super().__init__(ORIGIN, "synthetic", SFU, BOT, ROOM, crypto=FakeRingCrypto(log))
        self.log, self.batches = log, list(batches)
        self._http, self.client = self.client, FakeState([])  # other_live_members reads /state through client
        self.membership_error = ""

    async def verify_room(self, peer):
        self.check_room(peer.room_id)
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
        await asyncio.sleep(0.02)
        return "s1", []

    async def member_event(self, room, event_type, member_id, membership):
        self.check_room(room)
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

    async def token(self, room, member_id):
        self.log.append("token")
        raise SignalingError("fake SFU stops here")

    async def close(self):
        self.client = self._http
        await super().close()


def pinned_join(event_id="$answer", device="IPHONE"):
    stamp = now_ms()
    return {"event_id": event_id, "type": MEMBER_EVENT, "sender": CALLER, "state_key": state_key(CALLER, device),
            "origin_server_ts": stamp, "content": join_content(ROOM, CALLER, device, stamp)}


def decline():
    return {"event_id": "$decline", "type": DECLINE_EVENT, "sender": CALLER,
            "content": {"m.relates_to": {"rel_type": "m.reference", "event_id": "$ring"}}}


def logged_gate(log):
    return RingGate(claim=lambda: log.append("claim"), finish=lambda outcome: log.append(("finish", outcome)))


def store_gate(store):
    return RingGate(claim=lambda: store.claim_ring(TRIAL, now=time.time()),
                    finish=lambda outcome: store.finish_ring(TRIAL, outcome, now=time.time()))


def writes(log):
    return [e for e in log if isinstance(e, tuple) and e[0] in ("member_event", "request", "encrypt")]


def kinds(call):
    out = []
    while not call.events.empty():
        out.append(call.events.get_nowait().kind)
    return out


async def settle(call):
    async with asyncio.timeout(10):
        while not call.ended or not call._worker.done():
            await asyncio.sleep(0.01)


def test_ring_approval_is_explicit_one_shot_and_a_crashed_claim_is_failed_on_restart(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    with pytest.raises(TrialApprovalError):
        store.claim_ring(TRIAL, now=100.0)  # nothing approved: nothing may ring
    assert store.approve_ring(TRIAL, now=100.0) == 100.0 + RING_APPROVAL_S
    with pytest.raises(TrialApprovalError):
        store.approve_ring(TRIAL, now=101.0)  # one window per bundle, ever
    with pytest.raises(TrialApprovalError):
        store.claim_ring(TRIAL, now=100.0 + RING_APPROVAL_S)  # expired window
    store.claim_ring(TRIAL, now=150.0)
    with pytest.raises(TrialApprovalError):
        store.claim_ring(TRIAL, now=151.0)  # consumed
    with pytest.raises(ValueError):
        store.finish_ring(TRIAL, "retry", now=152.0)
    store.recover_after_restart(now=200.0)  # the run died between claim and finish
    assert store.ring_approval(TRIAL)["outcome"] == "failed"
    store.finish_ring(TRIAL, "answered", now=201.0)  # a late finish never rewrites the recovered outcome
    assert store.ring_approval(TRIAL)["outcome"] == "failed"
    with pytest.raises(TrialApprovalError):
        store.claim_ring(TRIAL, now=202.0)


def test_ring_approval_needs_settled_calls_and_recovery_keeps_an_unclaimed_window(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    rec = store.create_call(Origin("sess", "route", "matrix"), recipient="owner", reason="r", now=10.0)
    with pytest.raises(TrialApprovalError, match="settle"):
        store.approve_ring(TRIAL, now=11.0)
    store.transition(rec.call_id, "cancelled", now=12.0)
    store.approve_ring(TRIAL, now=13.0)
    store.recover_after_restart(now=14.0)
    assert store.ring_approval(TRIAL)["outcome"] is None
    store.claim_ring(TRIAL, now=15.0)


@pytest.mark.asyncio
async def test_transport_refuses_ring_gate_without_ring_signaling_or_with_two_peers_and_defaults_phone_first():
    gate = RingGate(lambda: None, lambda outcome: None)
    native = NativeSignaling(ORIGIN, "synthetic", SFU, BOT, ROOM)
    try:
        with pytest.raises(SignalingError):
            MatrixRTCTransport(native, [PEER], ring_gate=gate)
    finally:
        await native.close()
    log = []
    ring = FakeRingSignaling(log)
    try:
        other = Recipient("other", "@other:example.org", ROOM.room_id, "X", "native")
        with pytest.raises(SignalingError):
            MatrixRTCTransport(ring, [PEER, other], ring_gate=gate)
        call = await MatrixRTCTransport(ring, [PEER]).place_call(CALLER)  # no gate: never rings
        assert type(call) is MatrixCall
        await asyncio.sleep(0.1)
        await call.hangup()
        assert writes(log) == [] and "claim" not in log and "token" not in log
    finally:
        await ring.close()


@pytest.mark.asyncio
async def test_declined_ring_claims_once_finishes_once_leaves_and_never_reaches_the_sfu():
    log = []
    transport = MatrixRTCTransport(FakeRingSignaling(log, [[decline]]), [PEER], ring_gate=logged_gate(log))
    try:
        call = await transport.place_call(CALLER)
        assert isinstance(call, RingingMatrixCall)
        await settle(call)
        assert kinds(call)[-1] == "declined" and call.ring_outcome == "declined"
        # read-only checks, then the claim, then the first write
        assert log.index("prepare_media") < log.index("claim") < log.index(("member_event", "join"))
        assert log.count("claim") == 1 and [e for e in log if e[0] == "finish"] == [("finish", "declined")]
        assert ("member_event", "leave") in log
        assert "token" not in log and not any(e[0] == "verify_membership" for e in log if isinstance(e, tuple))
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_answer_is_pinned_and_verified_with_the_own_join_before_the_first_sfu_contact():
    log = []
    matrix = FakeRingSignaling(log, [[pinned_join]])
    transport = MatrixRTCTransport(matrix, [PEER], ring_gate=logged_gate(log))
    try:
        call = await transport.place_call(CALLER)
        await settle(call)
        assert ("finish", "answered") in log and call.ring_outcome == "answered"
        assert log.index(("verify_membership", "$answer", "$join")) < log.index("token")
        (encrypt,) = [e for e in log if isinstance(e, tuple) and e[0] == "encrypt"]
        assert encrypt[1:5] == (ROOM.room_id, RING_EVENT, CALLER, "IPHONE")  # exact room, account, device
        assert encrypt[5]["m.mentions"] == {"user_ids": [CALLER]}
        assert encrypt[5]["m.relates_to"] == {"rel_type": "m.reference", "event_id": "$join"}
        (put,) = [e for e in log if isinstance(e, tuple) and e[0] == "request"]
        assert put[1] == "PUT" and put[2].startswith(matrix.room_path(ROOM.room_id) + "/send/m.room.encrypted/")
        assert ("member_event", "leave") not in log  # the answered call owns its membership until hangup
    finally:
        await transport.close()
    assert log.count(("member_event", "leave")) == 1


@pytest.mark.asyncio
async def test_answer_whose_membership_does_not_verify_never_contacts_the_sfu():
    log = []
    matrix = FakeRingSignaling(log, [[pinned_join]])
    matrix.membership_error = "native member replaced or an unexpected membership exists"
    transport = MatrixRTCTransport(matrix, [PEER], ring_gate=logged_gate(log))
    try:
        call = await transport.place_call(CALLER)
        await settle(call)
        assert kinds(call)[-1] == "failed" and "token" not in log
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_join_from_another_device_fails_the_ring_before_any_sfu_contact():
    log = []
    other = lambda: pinned_join("$other", device="OTHER")  # noqa: E731
    transport = MatrixRTCTransport(FakeRingSignaling(log, [[other]]), [PEER], ring_gate=logged_gate(log))
    try:
        call = await transport.place_call(CALLER)
        await settle(call)
        assert kinds(call)[-1] == "failed" and ("finish", "failed") in log
        assert ("member_event", "leave") in log and "token" not in log
        assert not any(e[0] == "verify_membership" for e in log if isinstance(e, tuple))
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_ring_enabled_transport_sends_nothing_without_an_individual_store_approval(tmp_path):
    store = CallStore(tmp_path / "calls.db")
    log = []
    matrix = FakeRingSignaling(log, [[decline]])
    transport = MatrixRTCTransport(matrix, [PEER], ring_gate=store_gate(store))
    try:
        call = await transport.place_call(CALLER)  # ring-first is configured, but nothing was approved
        await settle(call)
        assert kinds(call)[-1] == "failed" and writes(log) == [] and "token" not in log
        assert store.ring_approval(TRIAL) is None
        store.approve_ring(TRIAL, now=time.time())  # one explicit approval: exactly one ring
        call = await transport.place_call(CALLER)
        await settle(call)
        assert store.ring_approval(TRIAL)["outcome"] == "declined"
        sent = len(writes(log))
        matrix.batches.append([decline])
        call = await transport.place_call(CALLER)
        await settle(call)
        assert kinds(call)[-1] == "failed" and len(writes(log)) == sent  # consumed: no second ring
    finally:
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound, expected", [(None, "missed"), (60.0, "answered")])
async def test_controller_extends_its_answer_window_only_to_a_transport_ring_bound(bound, expected):
    from matrix_caller.controller import CallController

    clock = [1000.0]
    controller = object.__new__(CallController)  # only _await_answer is exercised
    controller.settings = SimpleNamespace(owner_trial_id=None, limits=SimpleNamespace(ring_timeout_s=10.0))
    controller.clock, controller.poll_s = (lambda: clock[0]), 0.01
    controller._advance = lambda *args, **kwargs: None
    controller._revoked = lambda call: False
    handle = CallHandle("fake")
    handle.answer_deadline = None if bound is None else clock[0] + bound
    call = SimpleNamespace(rec=SimpleNamespace(call_id="c", created_at=clock[0]), handle=handle,
                           cancel=asyncio.Event())

    async def later():
        await asyncio.sleep(0.05)
        clock[0] += 30.0  # past ring_timeout_s, still inside the ring's own bound
        await asyncio.sleep(0.05)
        handle.emit("answered")

    task = asyncio.create_task(later())
    try:
        assert await asyncio.wait_for(controller._await_answer(call), 5) == expected
    finally:
        task.cancel()


@pytest.mark.asyncio
async def test_pinned_ring_room_key_goes_only_to_the_pinned_cross_signed_device(tmp_path):
    pytest.importorskip("olm")
    pytest.importorskip("mautrix.crypto.sessions")
    from mautrix.types import EventType

    from matrix_caller.transport.rtc_native_crypto import NativeCryptoDevice

    crypto = NativeCryptoDevice({"mxid": BOT, "device": "BOT", "token": "synthetic"}, tmp_path, profile=PROFILE)
    pinned = SimpleNamespace(user_id=CALLER, device_id="IPHONE", signing_key="ed-pinned", identity_key="cv-pinned")
    asked, sent, signed = [], [], [False]

    async def get_device(user, device_id):
        asked.append((user, device_id))
        return pinned

    async def is_cross_signed(user, device_id, key):
        return signed[0] and (user, device_id, key) == (CALLER, "IPHONE", "ed-pinned")

    async def send(target, event_type, content):
        sent.append((target, event_type, content))

    crypto.get_device, crypto.is_cross_signed = get_device, is_cross_signed
    crypto.machine = SimpleNamespace(send_encrypted_to_device=send, account=SimpleNamespace(identity_key="cv-bot"),
                                     client=SimpleNamespace(device_id="BOT"))
    content = {"notification_type": "ring", "m.relates_to": {"rel_type": "m.reference", "event_id": "$join"},
               "m.mentions": {"user_ids": [CALLER]}}
    with pytest.raises(SignalingError, match="relation"):
        await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, {"body": "x"}, CALLER, "IPHONE")
    assert asked == [] and sent == []
    with pytest.raises(SignalingError, match="cross-signed"):
        await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, content, CALLER, "IPHONE")
    assert sent == []  # no room key leaves for an unsigned device
    signed[0] = True
    event = await crypto.encrypt_for_pinned_device(ROOM.room_id, RING_EVENT, content, CALLER, "IPHONE")
    assert asked[-1] == (CALLER, "IPHONE")
    ((target, event_type, share),) = sent  # exactly one room-key share, to exactly the pinned device
    assert target is pinned and event_type == EventType.ROOM_KEY
    assert share.session_id == event["session_id"] and share.room_id == ROOM.room_id
    assert event["algorithm"] == "m.megolm.v1.aes-sha2" and event["m.relates_to"] == content["m.relates_to"]
    assert event["sender_key"] == "cv-bot" and event["device_id"] == "BOT"
    assert "notification_type" not in event["ciphertext"]
