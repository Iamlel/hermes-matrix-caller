import pytest

from broker.rtc_scope import exact_slot


@pytest.mark.parametrize("body", [
    b'{"slot_id":"m.call#ROOM"}', b'{"slot_id":"m.call#standup"}', b'{"slot_id":["m.call#room"]}', b'{}',
    b'{"slot_id":"m.call#ROOM","slot_id":"m.call#room"}', b'{"slot_id":"m.call#room","slot_id":"m.call#ROOM"}',
    b'[{"slot_id":"m.call#room"}]', b'{"slot_id":"m.call#room\xff"}',
])
def test_rejects_other_slots_and_ambiguous_payloads(body):
    assert not exact_slot(body)


def test_accepts_exact_slot():
    assert exact_slot(b'{"slot_id":"m.call#room","room_id":"!synthetic:example.test"}')


def test_rejects_native_room_on_scoped_route():
    assert not exact_slot(b'{"slot_id":"m.call#room","room_id":"!native"}', "!native")
    assert exact_slot(b'{"slot_id":"m.call#room","room_id":"!sticky"}', "!native")
