"""MSC4153 owner trust in the transport: pinned master, fresh verified devices, multi-device ring and keys."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from b1_support import BOT, BOT_DEVICE, OWNER, PROFILE, ROOM_V12, OwnerKeys, b64key, keypair, canonical, room_v2, write_json
from matrix_caller.transport import rtc_native_crypto as mod
from matrix_caller.transport.rtc_native_crypto import (
    KEY_EVENT, NativeCallKeys, NativeCryptoDevice, SignalingError, cross_signed_by_owner, media_key_message)

RECORD = {"mxid": BOT, "device": BOT_DEVICE, "token": "synthetic"}


# ── cross_signed_by_owner with a pinned master ───────────────────────────────────────────────────────────


def signing_key(keys, device):
    return keys.device_keys[device]["keys"][f"ed25519:{device}"]


def check(keys, device="PHONE", **kw):
    return cross_signed_by_owner(keys.query(), OWNER, device, signing_key(keys, device), **kw)


def test_pinned_master_accepts_only_exactly_that_master():
    keys = OwnerKeys()
    assert check(keys) is True  # no pin: behavior unchanged
    assert check(keys, pinned_master=keys.master_pub) is True
    assert check(keys, pinned_master=b64key()) is False
    assert check(keys, pinned_master="") is False
    assert check(keys, pinned_master=None) is True


def test_an_attacker_with_a_complete_chain_under_another_master_is_refused():
    pinned, attacker = OwnerKeys(), OwnerKeys()
    assert cross_signed_by_owner(attacker.query(), OWNER, "PHONE", signing_key(attacker, "PHONE"),
                                 pinned_master=pinned.master_pub) is False


@pytest.mark.parametrize("mutate", [
    lambda q: q["master_keys"].pop(OWNER),
    lambda q: q.pop("master_keys"),
    lambda q: q["master_keys"][OWNER]["keys"].update({"ed25519:extra": "x" * 43}),
    lambda q: q["master_keys"][OWNER].update(usage=["self_signing"]),
    lambda q: q["master_keys"][OWNER].update(usage=["master", "self_signing"]),
    lambda q: q["master_keys"][OWNER].update(user_id="@other:example.org"),
    lambda q: q["self_signing_keys"][OWNER]["keys"].update({"ed25519:extra": "x" * 43}),
    lambda q: q["self_signing_keys"][OWNER].update(usage=["master"]),
    lambda q: q["self_signing_keys"][OWNER].update(signatures={}),
    lambda q: q["device_keys"][OWNER]["PHONE"]["signatures"][OWNER].clear(),
    lambda q: q["device_keys"][OWNER]["PHONE"].update(user_id="@other:example.org"),
    lambda q: q["device_keys"][OWNER]["PHONE"]["keys"].update({"curve25519:PHONE": "y" * 43}),
    lambda q: q["device_keys"][OWNER].pop("PHONE"),
], ids=range(13))
def test_shape_and_signature_failures_fail_closed_with_a_pin(mutate):
    keys = OwnerKeys()
    query = keys.query()
    query = copy.deepcopy(query)
    mutate(query)
    assert cross_signed_by_owner(query, OWNER, "PHONE", signing_key(keys, "PHONE"),
                                 pinned_master=keys.master_pub) is False


def test_bad_signature_by_a_stranger_key_is_refused():
    keys = OwnerKeys()
    rogue, _ = keypair()
    query = copy.deepcopy(keys.query())
    device = query["device_keys"][OWNER]["PHONE"]
    device["signatures"][OWNER][f"ed25519:{keys.ssk_pub}"] = rogue.sign(canonical(device))
    assert cross_signed_by_owner(query, OWNER, "PHONE", signing_key(keys, "PHONE"), pinned_master=keys.master_pub) is False


# ── verified_devices ─────────────────────────────────────────────────────────────────────────────────────


class FakeAPI:
    def __init__(self, keys):
        self.keys, self.calls, self.error = keys, [], None

    async def request(self, method, path, body):
        self.calls.append((method, path, body))
        if self.error is not None:
            raise self.error
        return self.keys.query() if hasattr(self.keys, "query") else self.keys


class FakeStore:
    def __init__(self):
        self.seen, self.put = {}, []

    async def get_device(self, user, device):
        return self.seen.get((user, device))

    async def put_devices(self, user, mapping):
        self.put.append((user, mapping))


def crypto_for(keys, tmp_path, store=None):
    from mautrix.crypto import OlmMachine

    crypto = NativeCryptoDevice(RECORD, tmp_path, profile=PROFILE)
    api = FakeAPI(keys)
    crypto.machine = SimpleNamespace(client=SimpleNamespace(api=api), crypto_store=store or FakeStore(),
                                     _validate_device=OlmMachine._validate_device)
    return crypto, api


async def ids(crypto, keys, **kw):
    devices = await crypto.verified_devices(OWNER, pinned_master=keys.master_pub, **kw)
    return sorted(device.device_id for device in devices)


async def test_every_cross_signed_device_is_returned_from_a_fresh_query(tmp_path):
    keys = OwnerKeys(devices=("PHONE", "TABLET"))
    crypto, api = crypto_for(keys, tmp_path)
    assert await ids(crypto, keys) == ["PHONE", "TABLET"]
    assert api.calls[0][2] == {"device_keys": {OWNER: []}}
    keys.add_device("LAPTOP")
    assert await ids(crypto, keys) == ["LAPTOP", "PHONE", "TABLET"]  # no cache: the new device is seen at once
    keys.delete_device("TABLET")
    assert await ids(crypto, keys) == ["LAPTOP", "PHONE"]  # a deleted device is gone at once
    assert len(api.calls) == 3
    devices = await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)
    assert all(d.user_id == OWNER and d.identity_key and d.signing_key for d in devices)


async def test_wrong_master_trusts_nothing(tmp_path):
    keys = OwnerKeys(devices=("PHONE",))
    crypto, api = crypto_for(keys, tmp_path)
    with pytest.raises(SignalingError, match="no_verified_owner_device"):
        await crypto.verified_devices(OWNER, pinned_master=b64key())
    before = len(api.calls)
    for bad in (None, "", "short", keys.master_pub + "=", "A" * 42 + "-"):
        with pytest.raises(SignalingError, match="no_verified_owner_device"):
            await crypto.verified_devices(OWNER, pinned_master=bad)
    assert len(api.calls) == before  # malformed or missing pin fails closed before querying the homeserver


async def test_unsigned_devices_are_not_trusted_but_do_not_hide_signed_ones(tmp_path):
    keys = OwnerKeys(devices=("PHONE",))
    keys.add_device("STRANGER", cross_sign=False)
    crypto, _ = crypto_for(keys, tmp_path)
    assert await ids(crypto, keys) == ["PHONE"]
    only = OwnerKeys(devices=())
    only.add_device("STRANGER", cross_sign=False)
    crypto, _ = crypto_for(only, tmp_path)
    with pytest.raises(SignalingError, match="no_verified_owner_device"):
        await crypto.verified_devices(OWNER, pinned_master=only.master_pub)


async def test_tampered_or_badly_self_signed_device_is_not_trusted(tmp_path):
    keys = OwnerKeys(devices=("PHONE", "EVIL"))
    keys.device_keys["EVIL"]["keys"]["curve25519:EVIL"] = "z" * 43  # changed after both signatures
    crypto, _ = crypto_for(keys, tmp_path)
    assert await ids(crypto, keys) == ["PHONE"]


async def test_a_changed_identity_key_for_a_known_device_is_not_trusted(tmp_path):
    keys = OwnerKeys(devices=("PHONE",))
    store = FakeStore()
    store.seen[(OWNER, "PHONE")] = SimpleNamespace(identity_key="previous-curve", signing_key=signing_key(keys, "PHONE"))
    crypto, _ = crypto_for(keys, tmp_path, store)
    with pytest.raises(SignalingError, match="no_verified_owner_device"):
        await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)


async def test_query_failures_fail_closed(tmp_path):
    keys = OwnerKeys()
    crypto, api = crypto_for(keys, tmp_path)
    api.error = RuntimeError("homeserver unreachable")
    with pytest.raises(SignalingError, match="query failed"):
        await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)
    api.error = None
    for response in ({}, {"device_keys": {}}, {"device_keys": {OWNER: "nope"}}, {"device_keys": {OWNER: {}}},
                     {"master_keys": {}, "self_signing_keys": {}, "device_keys": {OWNER: {"PHONE": {"user_id": OWNER}}}}):
        crypto, _ = crypto_for(response, tmp_path)
        with pytest.raises(SignalingError):
            await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)


async def test_more_than_the_maximum_of_trusted_devices_is_refused(tmp_path):
    keys = OwnerKeys(devices=("D1", "D2", "D3", "D4"))
    crypto, _ = crypto_for(keys, tmp_path)
    assert await ids(crypto, keys) == ["D1", "D2", "D3", "D4"]
    keys.add_device("D5")
    with pytest.raises(SignalingError, match="too many"):
        await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)
    assert len(await crypto.verified_devices(OWNER, pinned_master=keys.master_pub, max_devices=5)) == 5
    with pytest.raises(SignalingError, match="too many"):
        await crypto.verified_devices(OWNER, pinned_master=keys.master_pub, max_devices=2)


async def test_an_absurd_device_list_is_refused_before_any_work(tmp_path):
    keys = OwnerKeys(devices=())
    for n in range(mod.MAX_LISTED_DEVICES + 1):
        keys.add_device(f"D{n}", cross_sign=False)
    crypto, _ = crypto_for(keys, tmp_path)
    with pytest.raises(SignalingError):
        await crypto.verified_devices(OWNER, pinned_master=keys.master_pub)


# ── encrypt_for_devices ──────────────────────────────────────────────────────────────────────────────────


def fake_device(device_id, user=OWNER):
    return SimpleNamespace(user_id=user, device_id=device_id, signing_key="ed-" + device_id, identity_key="cv-" + device_id)


def sending_crypto(tmp_path, error=None):
    crypto = NativeCryptoDevice(RECORD, tmp_path, profile=PROFILE)
    sent = []

    async def send(target, event_type, content):
        if error is not None:
            raise error
        sent.append((target, event_type, content))

    crypto.machine = SimpleNamespace(send_encrypted_to_device=send, account=SimpleNamespace(identity_key="cv-bot"),
                                     client=SimpleNamespace(device_id=BOT_DEVICE))
    return crypto, sent


RELATION = {"m.relates_to": {"rel_type": "m.reference", "event_id": "$member"},
            "m.mentions": {"user_ids": [OWNER]}, "notification_type": "ring"}


async def test_one_room_key_goes_to_every_verified_device_and_to_nobody_else(tmp_path):
    from mautrix.types import EventType

    crypto, sent = sending_crypto(tmp_path)
    devices = [fake_device("PHONE"), fake_device("TABLET")]
    event = await crypto.encrypt_for_devices(ROOM_V12, "m.rtc.notification", RELATION, OWNER, devices)
    assert [target for target, _, _ in sent] == devices
    assert {kind for _, kind, _ in sent} == {EventType.ROOM_KEY}
    assert len({share.session_id for _, _, share in sent}) == 1 and sent[0][2].session_id == event["session_id"]
    assert set(event) == {"algorithm", "sender_key", "device_id", "session_id", "ciphertext", "m.relates_to"}
    assert "m.mentions" not in event and "ring" not in event["ciphertext"]
    again = await crypto.encrypt_for_devices(ROOM_V12, "m.rtc.notification", RELATION, OWNER, devices)
    assert again["session_id"] != event["session_id"]  # a throwaway session per ring


@pytest.mark.parametrize("devices, content", [
    ([], RELATION),
    ([fake_device("PHONE", user="@other:example.org")], RELATION),
    ([fake_device("PHONE"), fake_device("PHONE")], RELATION),
    ([fake_device("PHONE")], {"body": "no relation"}),
    ([fake_device("PHONE")], None),
], ids=["none", "other-user", "duplicate", "no-relation", "no-content"])
async def test_encrypt_for_devices_refuses_before_any_key_leaves(tmp_path, devices, content):
    crypto, sent = sending_crypto(tmp_path)
    with pytest.raises(SignalingError):
        await crypto.encrypt_for_devices(ROOM_V12, "m.rtc.notification", content, OWNER, devices)
    assert sent == []


async def test_a_failed_send_returns_no_event(tmp_path):
    crypto, sent = sending_crypto(tmp_path, error=RuntimeError("olm failure"))
    with pytest.raises(RuntimeError):
        await crypto.encrypt_for_devices(ROOM_V12, "m.rtc.notification", RELATION, OWNER, [fake_device("PHONE")])
    assert sent == []


async def test_pinned_device_encryption_is_still_there_and_unchanged_in_shape(tmp_path):
    crypto, _ = sending_crypto(tmp_path)
    assert callable(crypto.encrypt_for_pinned_device) and callable(crypto.encrypt_for_devices)


# ── NativeCallKeys with several candidate devices ────────────────────────────────────────────────────────


class FakeKeyProvider:
    def __init__(self):
        self.keys = []

    def set_key(self, identity, key, index):
        self.keys.append((identity, key, index))


def candidate(device_id, curve=None):
    return SimpleNamespace(user_id=OWNER, device_id=device_id, signing_key="ed-" + device_id,
                           identity_key=curve or "cv-" + device_id)


class KeyCrypto:
    """Stands in for the Olm machine: the encrypted event's ``ciphertext`` carries the plaintext message."""

    def __init__(self):
        self.record = RECORD
        self.sent = []
        self.machine = SimpleNamespace(_decrypt_olm_event=self.decrypt, send_encrypted_to_device=self.send)

    async def decrypt(self, event):
        message = json.loads(event["content"]["ciphertext"])
        return SimpleNamespace(type=KEY_EVENT, keys=SimpleNamespace(ed25519=message["ed"]),
                               content=SimpleNamespace(serialize=lambda: message["content"]))

    async def send(self, device, event_type, content):
        self.sent.append(device.device_id)


@pytest.fixture(autouse=True)
def raw_to_device_events(monkeypatch):
    """The fake Olm machine reads the raw event dict; the real deserializer needs a real Olm ciphertext."""
    from mautrix.types import ToDeviceEvent

    monkeypatch.setattr(ToDeviceEvent, "deserialize", classmethod(lambda cls, data: data))


def key_event(device, key, stamp, index=0, *, sender=OWNER, curve=None, member_device=None):
    import time

    sent = stamp if stamp is not None else time.time_ns() // 1_000_000
    message = media_key_message(ROOM_V12, OWNER, member_device or device.device_id, key, sent)
    message["keys"]["index"] = index
    return {"type": "m.room.encrypted", "sender": sender, "content": {
        "algorithm": "m.olm.v1.curve25519-aes-sha2", "sender_key": curve or device.identity_key,
        "ciphertext": json.dumps({"ed": device.signing_key, "content": message})}}


def stamp_now():
    import time

    return time.time_ns() // 1_000_000


async def test_candidate_keys_are_buffered_per_device_and_bind_drops_the_others():
    phone, tablet = candidate("PHONE"), candidate("TABLET")
    crypto = KeyCrypto()
    keys = NativeCallKeys(crypto, ROOM_V12, candidate_devices=[phone, tablet])
    k_phone, k_tablet = b"p" * 32, b"t" * 32
    await keys.ingest([key_event(phone, k_phone, stamp_now()), key_event(tablet, k_tablet, stamp_now())])
    assert not keys.ready.is_set() and keys.remote == {}  # nothing is used before an answer
    assert set(keys.buffered) == {("PHONE", 0), ("TABLET", 0)}
    keys.bind("TABLET")
    assert keys.ready.is_set() and keys.remote[0][1] == k_tablet and keys.buffered == {}
    assert keys.peer is tablet and list(keys.candidates) == ["TABLET"]
    keys.bind("TABLET")  # idempotent
    with pytest.raises(SignalingError):
        keys.bind("PHONE")  # a different device after binding is refused
    provider = FakeKeyProvider()
    room = SimpleNamespace(e2ee_manager=SimpleNamespace(key_provider=provider))
    await keys.connect(room)
    installed = {(identity, key) for identity, key, _ in provider.keys}
    assert (f"{OWNER}:TABLET", k_tablet) in installed and all(key != k_phone for _, key in installed)
    assert crypto.sent == ["TABLET"]  # our frame key goes to the answering device only


async def test_connect_refuses_without_a_bound_device_and_unknown_devices_cannot_bind():
    keys = NativeCallKeys(KeyCrypto(), ROOM_V12, candidate_devices=[candidate("PHONE")])
    with pytest.raises(SignalingError):
        await keys.connect(SimpleNamespace(e2ee_manager=SimpleNamespace(key_provider=FakeKeyProvider())))
    with pytest.raises(SignalingError):
        keys.bind("GHOST")
    with pytest.raises(SignalingError):
        NativeCallKeys(KeyCrypto(), ROOM_V12, candidate(" X"), candidate_devices=[candidate("X")])
    with pytest.raises(SignalingError):
        NativeCallKeys(KeyCrypto(), ROOM_V12, candidate_devices=[])
    with pytest.raises(SignalingError):
        NativeCallKeys(KeyCrypto(), ROOM_V12, candidate_devices=[candidate("A"), candidate("A")])


async def test_a_key_from_the_wrong_sender_key_or_device_label_is_not_buffered():
    phone, tablet = candidate("PHONE"), candidate("TABLET")
    keys = NativeCallKeys(KeyCrypto(), ROOM_V12, candidate_devices=[phone, tablet])
    await keys.ingest([
        key_event(phone, b"a" * 32, stamp_now(), curve="cv-unknown"),            # unknown Olm sender key
        key_event(phone, b"b" * 32, stamp_now(), sender="@other:example.org"),   # another account
        key_event(phone, b"c" * 32, stamp_now(), member_device="TABLET"),        # PHONE's key claiming TABLET's id
        key_event(tablet, b"d" * 32, stamp_now() - 60_000),                      # older than the call
        key_event(tablet, b"e" * 32, stamp_now(), index=255),                    # outside the key ring
    ])
    assert keys.buffered == {}
    with pytest.raises(SignalingError):
        await keys.ingest("not a list")


async def test_the_newest_key_per_device_and_index_wins_and_after_bind_only_that_device_installs():
    phone, tablet = candidate("PHONE"), candidate("TABLET")
    keys = NativeCallKeys(KeyCrypto(), ROOM_V12, candidate_devices=[phone, tablet])
    now = stamp_now()
    await keys.ingest([key_event(phone, b"1" * 32, now), key_event(phone, b"2" * 32, now + 5),
                       key_event(phone, b"0" * 32, now + 1)])
    assert keys.buffered[("PHONE", 0)][1] == b"2" * 32
    keys.bind("PHONE")
    await keys.ingest([key_event(tablet, b"x" * 32, now + 9),          # a different device after the answer
                       key_event(phone, b"3" * 32, now + 10)])
    assert keys.remote[0][1] == b"3" * 32


async def test_single_device_mode_is_the_legacy_behavior():
    phone = candidate("PHONE")
    keys = NativeCallKeys(KeyCrypto(), ROOM_V12, phone)
    await keys.ingest([key_event(phone, b"k" * 32, stamp_now())])
    assert keys.ready.is_set() and keys.remote[0][1] == b"k" * 32
    keys.bind("PHONE")
    with pytest.raises(SignalingError):
        keys.bind("TABLET")
