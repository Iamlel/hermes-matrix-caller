"""``owner_trust``: master-key shape, room.json v1/v2 loading, per-device room, policy fingerprint."""

import dataclasses
import json

import pytest

from b1_support import (
    BOT, BOT_DEVICE, OWNER, PROFILE, ROOM_CLASSIC, ROOM_V12, ROOM_V12_DASH_UNDER, b64key, room_v1, room_v2, write_json)
from matrix_caller.config import EligibleRoom
from matrix_caller.native_rtc import NativeRoom, join_expiry
from matrix_caller.owner_trust import MASTER_KEY_RE, load_assignment, master_key_valid, room_policy_fingerprint

KEY = b64key()


@pytest.mark.parametrize("key, ok", [
    (KEY, True), ("A" * 43, True), ("A" * 42, False), ("A" * 44, False), (KEY + "=", False),
    ("A" * 42 + "-", False), ("A" * 42 + "_", False), ("A" * 42 + " ", False), ("", False), (None, False),
    (b"A" * 43, False),
])
def test_master_key_shape(key, ok):
    assert master_key_valid(key) is ok
    if ok:
        assert MASTER_KEY_RE.match(key)


def test_master_key_must_decode_to_32_bytes():
    # 43 base64 characters (unpadded) are exactly 32 bytes.
    assert master_key_valid("A" * 42 + "B")


def test_v1_assignment_loads_through_the_legacy_reader(tmp_path):
    path = write_json(tmp_path / "room.json", room_v1())
    loaded = load_assignment(path, PROFILE)
    legacy = NativeRoom.read(path, PROFILE)
    assert (loaded.version, loaded.room_id, dict(loaded.devices), loaded.revision) == (
        1, ROOM_V12, dict(legacy.devices), legacy.revision)
    assert loaded.owner_master_key is None and loaded.owner_device_id is None
    resolved = load_assignment(path, PROFILE, owner_user_id=OWNER)
    assert (resolved.owner_user_id, resolved.owner_device_id, resolved.bot_user_id, resolved.bot_device_id) == (
        OWNER, "PHONE", BOT, BOT_DEVICE)
    with pytest.raises(ValueError):
        load_assignment(path, PROFILE, owner_user_id="@x:example.org")


def test_v2_assignment_exposes_the_pinned_identities(tmp_path):
    path = write_json(tmp_path / "room.json", room_v2(master=KEY))
    loaded = load_assignment(path, PROFILE)
    assert (loaded.version, loaded.room_id, loaded.bot_user_id, loaded.bot_device_id) == (2, ROOM_V12, BOT, BOT_DEVICE)
    assert (loaded.owner_user_id, loaded.owner_master_key, loaded.owner_device_id) == (OWNER, KEY, None)
    again = load_assignment(path, PROFILE)
    assert again.revision == loaded.revision and len(loaded.revision) == 64
    other = write_json(tmp_path / "other.json", room_v2(master=b64key()))
    assert load_assignment(other, PROFILE).revision != loaded.revision


def test_v2_revision_is_the_sha256_of_canonical_json(tmp_path):
    import hashlib

    data = room_v2(master=KEY)
    path = write_json(tmp_path / "room.json", data)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    assert load_assignment(path, PROFILE).revision == hashlib.sha256(canonical).hexdigest()


def mutated(tmp_path, change):
    data = room_v2(master=KEY)
    change(data)
    return write_json(tmp_path / "bad.json", data)


@pytest.mark.parametrize("change", [
    lambda d: d.update(extra=1),
    lambda d: d.pop("owner"),
    lambda d: d.update(version=3),
    lambda d: d.update(version=True),
    lambda d: d.update(room_id="no-bang"),
    lambda d: d.update(room_id="!" + "a" * 300),
    lambda d: d["bot"].update(extra=1),
    lambda d: d["bot"].update(user_id="@bot:other.org"),
    lambda d: d["bot"].update(user_id="bot"),
    lambda d: d["bot"].update(device_id=""),
    lambda d: d["bot"].update(device_id="bad device"),
    lambda d: d["owner"].update(user_id="@owner:other.org"),
    lambda d: d["owner"].update(master_key="short"),
    lambda d: d["owner"].update(master_key=KEY + "="),
    lambda d: d["owner"].update(master_key=None),
    lambda d: d["owner"].update(device_id="PHONE"),
    lambda d: d["owner"].update(user_id=BOT),
], ids=lambda f: "case")
def test_v2_validation_is_strict(tmp_path, change):
    with pytest.raises((ValueError, TypeError)):
        load_assignment(mutated(tmp_path, change), PROFILE)


def test_duplicate_json_keys_and_wrong_profile_are_refused(tmp_path):
    path = tmp_path / "room.json"
    path.write_text('{"version": 2, "version": 2, "room_id": "!r", "bot": {}, "owner": {}}')
    with pytest.raises(ValueError):
        load_assignment(path, PROFILE)
    with pytest.raises(TypeError):
        load_assignment(write_json(tmp_path / "ok.json", room_v2(master=KEY)), {"server_name": "example.org"})
    other = dataclasses.replace(PROFILE, server_name="example.net")
    with pytest.raises(ValueError):
        load_assignment(write_json(tmp_path / "ok.json", room_v2(master=KEY)), other)


def test_for_owner_device_builds_the_unchanged_two_device_room(tmp_path):
    loaded = load_assignment(write_json(tmp_path / "room.json", room_v2(master=KEY)), PROFILE)
    room = loaded.for_owner_device("PHONE2", PROFILE)
    assert isinstance(room, NativeRoom) and room.room_id == ROOM_V12
    assert dict(room.devices) == {OWNER: "PHONE2", BOT: BOT_DEVICE}
    with pytest.raises(ValueError):
        loaded.for_owner_device("bad device", PROFILE)
    # join_expiry itself is untouched: the per-device room accepts only that device's join.
    from matrix_caller.native_rtc import join_content, state_key

    stamp = 1_700_000_000_000
    event = {"event_id": "$e", "type": "org.matrix.msc3401.call.member", "sender": OWNER,
             "state_key": state_key(OWNER, "PHONE2"), "origin_server_ts": stamp,
             "content": join_content(room, OWNER, "PHONE2", stamp - 5)}
    assert join_expiry(event, room, OWNER, "PHONE2", armed_ms=stamp - 10, now_ms=stamp + 10) is not None
    assert join_expiry(event, room, OWNER, "PHONE3", armed_ms=stamp - 10, now_ms=stamp + 10) is None
    legacy = load_assignment(write_json(tmp_path / "v1.json", room_v1()), PROFILE)
    with pytest.raises(ValueError):
        legacy.for_owner_device("PHONE", PROFILE)  # a v1 file names no owner: resolve it first


def test_room_policy_fingerprint_binds_every_field():
    room = EligibleRoom(ROOM_V12, True)
    base = dict(owner_user_id=OWNER, owner_identity=KEY, bot_user_id=BOT, bot_device_id=BOT_DEVICE)
    fp = room_policy_fingerprint(room, **base)
    assert len(fp) == 64 and fp == room_policy_fingerprint(room, **base)
    assert fp != room_policy_fingerprint(EligibleRoom(ROOM_CLASSIC, True), **base)
    for key, value in (("owner_user_id", "@x:example.org"), ("owner_identity", b64key()),
                       ("bot_user_id", "@y:example.org"), ("bot_device_id", "OTHER")):
        assert fp != room_policy_fingerprint(room, **{**base, key: value}), key
    # ``enabled`` is not part of the policy; the fixed flags and scope are.
    assert fp == room_policy_fingerprint(EligibleRoom(ROOM_V12, False), **base)
    flipped = dataclasses.replace(room, require_e2ee=False)
    assert fp != room_policy_fingerprint(flipped, **base)


def test_room_v12_with_dash_and_underscore_loads_in_v1_and_v2(tmp_path):
    assert "-" in ROOM_V12_DASH_UNDER and "_" in ROOM_V12_DASH_UNDER and ":" not in ROOM_V12_DASH_UNDER
    v2_path = write_json(tmp_path / "v2.json", room_v2(room=ROOM_V12_DASH_UNDER, master=KEY))
    v2 = load_assignment(v2_path, PROFILE)
    assert v2.room_id == ROOM_V12_DASH_UNDER and v2.for_owner_device("PHONE", PROFILE).room_id == ROOM_V12_DASH_UNDER
    v1_path = write_json(tmp_path / "v1.json", room_v1(room=ROOM_V12_DASH_UNDER))
    v1 = load_assignment(v1_path, PROFILE, owner_user_id=OWNER)
    assert v1.room_id == ROOM_V12_DASH_UNDER
    fp = room_policy_fingerprint(EligibleRoom(ROOM_V12_DASH_UNDER, True), owner_user_id=OWNER, owner_identity=KEY,
                                 bot_user_id=BOT, bot_device_id=BOT_DEVICE)
    assert len(fp) == 64
