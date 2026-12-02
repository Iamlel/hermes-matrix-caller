import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from livekit import rtc
from livekit.rtc._proto import e2ee_pb2

from matrix_caller.config import Recipient
from matrix_caller.transport.base import CallHandle
from matrix_caller.transport.matrixrtc import MatrixCall
from matrix_caller.transport.rtc_native_crypto import NativeCallKeys
from matrix_caller.transport.rtc_signaling import (LEGACY_STICKY_MEMBER, MAX_TTL_MS, MEMBER, SLOT, STICKY_PARAM,
                                                   MatrixSignaling, SignalingError, membership_changed, parse_join,
                                                   room_changed, rtc_hash)

PEER = Recipient("qa", "@qa:matrix.test", "!rtc:matrix.test")
BOT = "@bot:matrix.test"
SFU = "wss://matrix.test:8446/livekit/sfu"
OWN_ID = "fedcba9876543210"
PEER_ID = "0123456789abcdef"
JOIN_AT = 1_002_000


@pytest.fixture
def joined():
    return {"type": MEMBER, "sender": PEER.matrix_user_id, "event_id": "$authenticated_event",
            "origin_server_ts": JOIN_AT, "msc4354_sticky": {"duration_ms": 120_000}, "content": {
                "slot_id": SLOT, "member": {"id": PEER_ID, "membership": "join"}, "sticky_key": PEER_ID,
                "application": {"type": "m.call"},
                "transports": {"published": [{"type": "m.livekit", "url": SFU}], "can_subscribe": ["m.livekit"]},
            }}


def parse(event, peer=PEER):
    return parse_join(event, peer, SFU, armed_ms=JOIN_AT - 1000, now_ms=JOIN_AT + 10)


def test_sticky_member_identity_is_derived_from_authenticated_sender(joined):
    member = parse(joined)
    assert member is not None
    assert member.identity == rtc_hash(PEER.matrix_user_id, PEER_ID)
    assert member.valid_until == (JOIN_AT + 120_000) / 1000


@pytest.mark.parametrize("outer", [
    {"sender": "@stranger:matrix.test"}, {"state_key": "state-replay"}, {"origin_server_ts": JOIN_AT - 1001},
    {"origin_server_ts": JOIN_AT + 2000}, {"msc4354_sticky": None}, {"msc4354_sticky": {"duration_ms": True}},
    {"msc4354_sticky": {"duration_ms": 1}}, {"event_id": "wrong"}, {"unsigned": {"redacted_because": {}}},
    {"type": "org.matrix.msc3401.call.member"},
])
def test_refuses_untrusted_old_redacted_nonsticky_or_expired_event(joined, outer):
    assert parse(joined | outer) is None


@pytest.mark.parametrize("content", [
    {"slot_id": "m.call#ROOM"}, {"sticky_key": "bad"}, {"msc4354_sticky_key": PEER_ID},
    {"member": {"id": PEER_ID, "membership": "leave"}},
    {"member": {"id": PEER_ID, "membership": "join", "user_id": BOT}},
    {"application": None}, {"transports": {"published": [{"type": "m.livekit", "url": "wss://other.invalid"}]}},
])
def test_refuses_caller_supplied_route_or_malformed_contents(joined, content):
    assert parse(joined | {"content": joined["content"] | content}) is None


def test_unstable_sticky_dialect_with_optional_claimed_device_filter(joined):
    joined["type"] = LEGACY_STICKY_MEMBER
    joined["content"]["member"] |= {"device_id": "QA1", "user_id": PEER.matrix_user_id}
    joined["content"]["transports"] = {"published": [{"type": "livekit", "url": SFU}], "can_subscribe": ["livekit"]}
    assert not parse(joined)
    joined["content"]["msc4354_sticky_key"] = joined["content"].pop("sticky_key")
    assert parse(joined, Recipient("qa", PEER.matrix_user_id, PEER.room_id, "QA1"))
    assert not parse(joined, Recipient("qa", PEER.matrix_user_id, PEER.room_id, "QA2"))


def test_member_refresh_conflict_foreign_room_member_and_redaction_revoke(joined):
    member = parse(joined)

    def changed(event):
        return membership_changed(event, member, BOT, OWN_ID, "$own_event")

    assert not changed(joined)
    assert changed(joined | {"event_id": "$other"})
    assert changed({"type": "m.room.redaction", "content": {"redacts": "$own_event"}})
    assert changed({"type": "m.room.redaction", "redacts": member.event_id})
    replacement = copy.deepcopy(joined) | {"event_id": "$again"}
    replacement["content"]["member"]["id"] = OWN_ID
    assert changed(replacement)
    assert not changed(replacement | {"sender": BOT})
    assert room_changed({"type": "m.room.member", "state_key": "@foreign:matrix.test",
                         "content": {"membership": "join"}}, {BOT, PEER.matrix_user_id})
    assert room_changed({"type": "m.rtc.slot", "state_key": SLOT, "content": {"status": "closed"}}, {BOT})


@pytest.mark.parametrize("event_type,sticky_key", [(MEMBER, "sticky_key"), (LEGACY_STICKY_MEMBER, "msc4354_sticky_key")])
async def test_leave_preserves_the_sticky_key_and_lifetime(event_type, sticky_key):
    matrix = MatrixSignaling("https://matrix.test:8446", "fake", SFU, BOT)
    await matrix.close()
    sent = []

    def response(request):
        assert request.method == "PUT"
        assert request.url.path.startswith(f"/_matrix/client/v3/rooms/{PEER.room_id}/send/{event_type}/")
        sent.append((int(request.url.params[STICKY_PARAM]), json.loads(request.content)))
        return httpx.Response(200, json={"event_id": f"$event_{len(sent)}"})

    matrix.client = httpx.AsyncClient(base_url="https://matrix.test:8446", transport=httpx.MockTransport(response))
    try:
        await matrix.member_event(PEER.room_id, event_type, OWN_ID, "join")
        await matrix.member_event(PEER.room_id, event_type, OWN_ID, "leave")
    finally:
        await matrix.close()

    (join_ttl, join), (leave_ttl, leave) = sent
    assert leave_ttl == join_ttl == MAX_TTL_MS
    assert join["member"] == {"id": OWN_ID, "membership": "join"}
    assert leave == {"slot_id": SLOT, sticky_key: join[sticky_key],
                     "member": {"id": OWN_ID, "membership": "leave"}}


async def test_sync_baseline_does_not_offer_history_and_gap_fails_closed(joined):
    matrix = MatrixSignaling("https://matrix.test:8446", "fake", SFU, BOT)
    await matrix.client.aclose()

    def response(request):
        assert "m.room.message" not in request.url.params["filter"]
        return httpx.Response(200, json={"next_batch": "new", "rooms": {"join": {PEER.room_id: {
            "timeline": {"events": [joined], "limited": True}}}}})

    matrix.client = httpx.AsyncClient(base_url="https://matrix.test:8446", transport=httpx.MockTransport(response))
    try:
        assert await matrix.sync(PEER.room_id) == ("new", [])
        with pytest.raises(SignalingError, match="incomplete"):
            await matrix.sync(PEER.room_id, "cursor")
    finally:
        await matrix.close()


@pytest.mark.parametrize("native", [False, True])
def test_expected_peer_pins_one_mic_and_does_not_adopt_replacement(joined, native):
    call = MatrixCall.__new__(MatrixCall)
    CallHandle.__init__(call, "call")
    call._member = parse(joined)
    call._matrix = SimpleNamespace(media_keys=NativeCallKeys(None, PEER.room_id, None) if native else None)
    call._peer_sid = call._track_sid = ""
    failures = []
    call._end = lambda *args: failures.append(args)
    peer = SimpleNamespace(identity=call._member.identity, sid="PA_expected")
    subscriptions = []
    microphone = SimpleNamespace(sid="TR_expected", kind=rtc.TrackKind.KIND_AUDIO,
                                 source=rtc.TrackSource.SOURCE_MICROPHONE, set_subscribed=subscriptions.append,
                                 encryption_type=e2ee_pb2.GCM)
    if native:
        call._published(SimpleNamespace(**(vars(microphone) | {"encryption_type": e2ee_pb2.NONE})), peer)
        assert len(failures) == 1 and subscriptions == []
        failures.clear()
    call._published(microphone, peer)
    call._published(microphone, peer)
    assert subscriptions == [True]
    call._published(SimpleNamespace(**(vars(microphone) | {"sid": "TR_new"})), peer)
    assert not call._participant(SimpleNamespace(identity=peer.identity, sid="PA_reconnect"))
    assert len(failures) == 2
