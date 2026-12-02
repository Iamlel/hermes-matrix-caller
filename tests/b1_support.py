"""Shared synthetic fixtures for the Stage 2A (B1) tests: identifiers on example.org, real Ed25519 cross-signing
chains made with python-olm, no network and no secrets."""

import base64
import hashlib
import json
import os

import olm

from matrix_caller.native_rtc import RtcProfile

PROFILE = RtcProfile("example.org", "https://matrix.example.org:8448", "wss://matrix.example.org:8448/livekit/sfu",
                     "rtc-native/room.json")
OWNER = "@owner:example.org"
BOT = "@bot:example.org"
BOT_DEVICE = "BOTDEV"
# Room v12: no ``:server`` part at all (including ``-`` and ``_``). Classic: ``!id:server``.
ROOM_V12 = "!a1b2c3OzGfAkeRoomV12IdWithoutAnyColonXyZ0123456789"
ROOM_V12_DASH_UNDER = "!aBcDeFgH0iJkLm-N12oPqRsT3u4VWXY_5zAbCdEf6gH"
ROOM_CLASSIC = "!abcdefghijkl:example.org"
EVENT_V3 = "$" + "Ab-_09xyz" * 4 + "ABCDEFG"  # 43 url-safe base64 characters
assert len(EVENT_V3) == 44


def dm_key(room, thread=None):
    return f"agent:main:matrix:dm:{room}" + (f":{thread}" if thread else "")


def canonical(obj):
    stripped = {k: v for k, v in obj.items() if k not in ("signatures", "unsigned")}
    return json.dumps(stripped, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def keypair():
    signing = olm.PkSigning(os.urandom(32))
    return signing, signing.public_key


class OwnerKeys:
    """An owner account's master -> self-signing -> device chain, with any number of devices."""

    def __init__(self, user=OWNER, devices=("PHONE",)):
        self.user = user
        self.master, self.master_pub = keypair()
        self.ssk, self.ssk_pub = keypair()
        self.dev_signers = {}
        self.device_keys = {}
        self.master_key = {"user_id": user, "usage": ["master"], "keys": {f"ed25519:{self.master_pub}": self.master_pub}}
        self.self_signing = {"user_id": user, "usage": ["self_signing"],
                             "keys": {f"ed25519:{self.ssk_pub}": self.ssk_pub}}
        self.self_signing["signatures"] = {
            user: {f"ed25519:{self.master_pub}": self.master.sign(canonical(self.self_signing))}}
        for device in devices:
            self.add_device(device)

    def add_device(self, device, *, cross_sign=True, curve=None):
        signer, pub = keypair()
        olm_account = olm.Account()
        curve = curve or olm_account.identity_keys["curve25519"]
        keys = {"user_id": self.user, "device_id": device, "algorithms": ["m.olm.v1.curve25519-aes-sha2",
                                                                          "m.megolm.v1.aes-sha2"],
                "keys": {f"ed25519:{device}": pub, f"curve25519:{device}": curve}}
        signatures = {f"ed25519:{device}": signer.sign(canonical(keys))}
        if cross_sign:
            signatures[f"ed25519:{self.ssk_pub}"] = self.ssk.sign(canonical(keys))
        keys["signatures"] = {self.user: signatures}
        self.dev_signers[device] = signer
        self.device_keys[device] = keys
        return keys

    def delete_device(self, device):
        self.device_keys.pop(device)

    def query(self):
        return {"master_keys": {self.user: self.master_key}, "self_signing_keys": {self.user: self.self_signing},
                "device_keys": {self.user: dict(self.device_keys)}}


def room_v2(room=ROOM_V12, master=None, owner=OWNER, bot=BOT, bot_device=BOT_DEVICE):
    return {"version": 2, "room_id": room, "bot": {"user_id": bot, "device_id": bot_device},
            "owner": {"user_id": owner, "master_key": master}}


def room_v1(room=ROOM_V12, owner=OWNER, owner_device="PHONE", bot=BOT, bot_device=BOT_DEVICE):
    return {"version": 1, "room_id": room, "devices": {owner: owner_device, bot: bot_device}}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    path.chmod(0o600)
    return path


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def b64key():
    return base64.b64encode(os.urandom(32)).decode().rstrip("=")
