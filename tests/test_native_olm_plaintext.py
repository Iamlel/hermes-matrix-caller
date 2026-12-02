"""Pinned-client regression: the Rust SDK's Olm plaintext has no `sender_device`.

Field set from matrix-rust-sdk 3ff03638 `types/events/olm_v1.rs` (DecryptedEventSerializationHelper):
sender, recipient, keys, recipient_keys, optional sender_device_keys, content, type.
"""

import asyncio
import json
from types import SimpleNamespace

from mautrix.types import DecryptedOlmEvent

from matrix_caller.transport.rtc_native_crypto import KEY_EVENT, olm_sender_matches, rust_shaped_olm_encrypt

PHONE, BOT = "@qa:example.org", "@bot:example.org"
PEER = SimpleNamespace(user_id=PHONE, device_id="MEKQELEMVF", signing_key="PHONE_ED25519", identity_key="PHONE_CURVE")


def rust_plaintext(**extra):
    return {"sender": PHONE, "recipient": BOT, "keys": {"ed25519": "PHONE_ED25519"},
            "recipient_keys": {"ed25519": "BOT_ED25519"}, "content": {"keys": {"index": 0, "key": "k"}},
            "type": KEY_EVENT, **extra}


def parse(plaintext):
    return DecryptedOlmEvent.parse_json(json.dumps(plaintext))


def test_rust_shaped_plaintext_has_no_sender_device_and_is_accepted():
    decrypted = parse(rust_plaintext())
    assert getattr(decrypted, "sender_device", None) is None
    assert olm_sender_matches(decrypted, PEER)


def test_mautrix_shaped_plaintext_with_matching_device_is_accepted():
    assert olm_sender_matches(parse(rust_plaintext(sender_device="MEKQELEMVF")), PEER)


def test_conflicting_sender_device_is_refused():
    assert not olm_sender_matches(parse(rust_plaintext(sender_device="OTHER")), PEER)


def test_wrong_signing_key_is_refused_even_without_sender_device():
    assert not olm_sender_matches(parse(rust_plaintext(keys={"ed25519": "OTHER_ED25519"})), PEER)


def test_the_previous_strict_check_dropped_every_real_phone_key():
    # The pre-fix predicate compared sender_device to the pinned device; a Rust plaintext yields None.
    assert parse(rust_plaintext()).sender_device != PEER.device_id


def test_synthetic_peer_rust_mode_omits_sender_device():
    sent = {}

    class Session:
        def encrypt(self, text):
            sent["plaintext"] = json.loads(text)
            return {"type": 1, "body": "x"}

    async def update_session(*_):
        pass

    machine = SimpleNamespace(client=SimpleNamespace(mxid=PHONE), account=SimpleNamespace(signing_key="PHONE_ED25519", identity_key="PHONE_CURVE"),
                              crypto_store=SimpleNamespace(update_session=update_session))
    rust_shaped_olm_encrypt(machine)
    recipient = SimpleNamespace(user_id=BOT, signing_key="BOT_ED25519", identity_key="BOT_CURVE")
    asyncio.run(machine._encrypt_olm_event(Session(), recipient, KEY_EVENT, {"keys": {}}))
    assert set(sent["plaintext"]) == {"sender", "recipient", "keys", "recipient_keys", "content", "type"}
    assert olm_sender_matches(parse(sent["plaintext"]), PEER)
