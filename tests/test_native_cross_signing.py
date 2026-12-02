"""MSC4153 cross-signing check the pinned Element X applies to native media keys."""

import json
import os

import olm
import pytest

from matrix_caller.transport.rtc_native_crypto import cross_signed_by_owner

USER = "@bot:example.org"
DEVICE = "DEV1"


def _canonical(obj):
    stripped = {k: v for k, v in obj.items() if k not in ("signatures", "unsigned")}
    return json.dumps(stripped, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _keypair():
    signing = olm.PkSigning(os.urandom(32))
    return signing, signing.public_key


def make_query(user=USER, device=DEVICE):
    master_sign, master_pub = _keypair()
    ssk_sign, ssk_pub = _keypair()
    dev_sign, dev_pub = _keypair()

    master = {
        "user_id": user,
        "usage": ["master"],
        "keys": {f"ed25519:{master_pub}": master_pub},
    }

    self_signing = {
        "user_id": user,
        "usage": ["self_signing"],
        "keys": {f"ed25519:{ssk_pub}": ssk_pub},
    }
    self_signing["signatures"] = {
        user: {f"ed25519:{master_pub}": master_sign.sign(_canonical(self_signing))}
    }

    device_keys = {
        "user_id": user,
        "device_id": device,
        "algorithms": ["m.olm.v1.curve25519-aes-sha2"],
        "keys": {
            f"ed25519:{device}": dev_pub,
            f"curve25519:{device}": "x" * 43,
        },
        "unsigned": {"device_display_name": "x"},
    }
    device_keys["signatures"] = {
        user: {
            f"ed25519:{device}": dev_sign.sign(_canonical(device_keys)),
            f"ed25519:{ssk_pub}": ssk_sign.sign(_canonical(device_keys)),
        }
    }

    query = {
        "master_keys": {user: master},
        "self_signing_keys": {user: self_signing},
        "device_keys": {user: {device: device_keys}},
    }
    return query, dev_pub


def _ssk_key_id(query, user=USER):
    return next(iter(query["self_signing_keys"][user]["keys"]))


def _master_key_id(query, user=USER):
    return next(iter(query["master_keys"][user]["keys"]))


def test_valid_query_is_cross_signed():
    query, dev_pub = make_query()
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is True


def test_missing_master_keys():
    query, dev_pub = make_query()
    del query["master_keys"]
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_missing_master_keys_for_other_user():
    query, dev_pub = make_query()
    query["master_keys"] = {"@someone:elsewhere.org": query["master_keys"][USER]}
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_missing_self_signing_keys():
    query, dev_pub = make_query()
    del query["self_signing_keys"]
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_device_only_self_signed_is_rejected():
    """The production bug: device carries only its own self-signature, no SSK signature."""
    query, dev_pub = make_query()
    signatures = query["device_keys"][USER][DEVICE]["signatures"][USER]
    del signatures[_ssk_key_id(query)]
    assert f"ed25519:{DEVICE}" in signatures
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_device_ssk_signature_from_other_key():
    query, dev_pub = make_query()
    rogue, _rogue_pub = _keypair()
    device_keys = query["device_keys"][USER][DEVICE]
    device_keys["signatures"][USER][_ssk_key_id(query)] = rogue.sign(_canonical(device_keys))
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_self_signing_key_not_signed_by_master():
    query, dev_pub = make_query()
    rogue, _rogue_pub = _keypair()
    self_signing = query["self_signing_keys"][USER]
    self_signing["signatures"][USER][_master_key_id(query)] = rogue.sign(_canonical(self_signing))
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_self_signing_key_signature_removed():
    query, dev_pub = make_query()
    query["self_signing_keys"][USER]["signatures"] = {}
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("curve25519", "y" * 43),
        ("algorithms", ["m.olm.v1.curve25519-aes-sha2", "m.megolm.v1.aes-sha2"]),
        ("ed25519", None),
    ],
)
def test_device_tampered_after_signing(field, value):
    query, dev_pub = make_query()
    device_keys = query["device_keys"][USER][DEVICE]
    if field == "curve25519":
        device_keys["keys"][f"curve25519:{DEVICE}"] = value
    elif field == "algorithms":
        device_keys["algorithms"] = value
    else:
        other, other_pub = _keypair()
        device_keys["keys"][f"ed25519:{DEVICE}"] = other_pub
        device_keys["signatures"][USER][f"ed25519:{DEVICE}"] = other.sign(_canonical(device_keys))
        dev_pub = other_pub
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_wrong_expected_signing_key():
    query, _dev_pub = make_query()
    _other, other_pub = _keypair()
    assert cross_signed_by_owner(query, USER, DEVICE, other_pub) is False


@pytest.mark.parametrize(
    "field,value",
    [("device_id", "OTHERDEV"), ("user_id", "@evil:example.org")],
)
def test_wrong_identity_in_device_object(field, value):
    query, dev_pub = make_query()
    query["device_keys"][USER][DEVICE][field] = value
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_wrong_device_argument():
    query, dev_pub = make_query()
    assert cross_signed_by_owner(query, USER, "OTHERDEV", dev_pub) is False


def test_wrong_user_argument():
    query, dev_pub = make_query()
    assert cross_signed_by_owner(query, "@evil:example.org", DEVICE, dev_pub) is False


def test_master_usage_wrong():
    query, dev_pub = make_query()
    query["master_keys"][USER]["usage"] = ["self_signing"]
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_master_has_two_keys():
    query, dev_pub = make_query()
    _other, other_pub = _keypair()
    query["master_keys"][USER]["keys"][f"ed25519:{other_pub}"] = other_pub
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


def test_self_signing_usage_wrong():
    query, dev_pub = make_query()
    query["self_signing_keys"][USER]["usage"] = ["master"]
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False


@pytest.mark.parametrize(
    "unsigned",
    [
        {"device_display_name": "totally different"},
        {"device_display_name": "x", "extra": [1, 2, 3]},
        {},
        None,
    ],
)
def test_unsigned_changes_do_not_matter(unsigned):
    query, dev_pub = make_query()
    device_keys = query["device_keys"][USER][DEVICE]
    if unsigned is None:
        del device_keys["unsigned"]
    else:
        device_keys["unsigned"] = unsigned
    query["self_signing_keys"][USER]["unsigned"] = {"whatever": True}
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is True


@pytest.mark.parametrize(
    "kind",
    [
        "empty_dict",
        "none",
        "list",
        "string",
        "master_keys_not_dict",
        "master_keys_not_a_mapping_at_all",
        "self_signing_keys_missing",
        "device_keys_missing",
        "device_missing",
        "device_keys_not_dict",
        "signatures_not_dict",
    ],
)
def test_malformed_inputs_never_raise(kind):
    query, dev_pub = make_query()
    if kind == "empty_dict":
        query = {}
    elif kind == "none":
        query = None
    elif kind == "list":
        query = [1, 2, 3]
    elif kind == "string":
        query = "nope"
    elif kind == "master_keys_not_dict":
        query["master_keys"][USER]["keys"] = "ed25519:not-a-dict"
    elif kind == "master_keys_not_a_mapping_at_all":
        query["master_keys"] = None
    elif kind == "self_signing_keys_missing":
        del query["self_signing_keys"]
    elif kind == "device_keys_missing":
        del query["device_keys"]
    elif kind == "device_missing":
        del query["device_keys"][USER][DEVICE]
    elif kind == "device_keys_not_dict":
        query["device_keys"][USER][DEVICE] = 42
    elif kind == "signatures_not_dict":
        query["device_keys"][USER][DEVICE]["signatures"] = ["bad"]
    assert cross_signed_by_owner(query, USER, DEVICE, dev_pub) is False
