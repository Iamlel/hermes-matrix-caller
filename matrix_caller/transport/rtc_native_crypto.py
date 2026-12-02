"""Olm transport and per-participant HKDF frame keys for the stock native app."""

import asyncio
import base64
import binascii
import logging
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

from livekit import rtc
from livekit.rtc._proto import e2ee_pb2

from ..native_rtc import RtcProfile, identity
from .rtc_signaling import SignalingError

KEY_EVENT = "io.element.call.encryption_keys"
KEY_RING = 255
KEY_SESSION = {"application": "m.call", "call_id": "", "scope": "m.room"}
MAX_LISTED_DEVICES = 64
LOGGER = logging.getLogger(__name__)
_JS_KEY_TOP_KEYS = frozenset({"room_id", "member_id", "media_key", "keys", "member", "sent_ts"})
_JS_KEY_B64 = re.compile(r"(?:[A-Za-z0-9+/]{22}(?:==)?|[A-Za-z0-9+/]{43}=?)", re.ASCII)


def media_key_message(room, user, device, key, sent_ms):
    return {"keys": {"index": 0, "key": base64.b64encode(key).decode("ascii")},
            "member": {"id": identity(user, device), "claimed_device_id": device},
            "device_id": device, "room_id": room, "call_id": "", "sent_ts": sent_ms, "session": KEY_SESSION}


def parse_key_message_reason(content, room, user, device, after_ms, now_ms):
    """Parse an inbound ``io.element.call.encryption_keys`` payload with a fixed metadata-only rejection code."""
    try:
        if not isinstance(content, dict):
            return None, "bad_keys_shape"
        if content.get("room_id") != room:
            return None, "bad_room"
        if content.get("device_id") != device:
            return None, "bad_device"
        if content.get("session") != KEY_SESSION:
            return None, "bad_session"
        if content.get("call_id") != "":
            return None, "bad_call_id"
        if content.get("member") != {"id": identity(user, device), "claimed_device_id": device}:
            return None, "bad_member"
        keys = content.get("keys")
        if (not isinstance(keys, dict) or "index" not in keys or "key" not in keys
                or "sent_ts" not in content):
            return None, "bad_keys_shape"
        stamp, index, encoded = content["sent_ts"], keys["index"], keys["key"]
        if type(stamp) is not int or not after_ms - 2000 <= stamp <= now_ms + 15_000:
            return None, "bad_sent_ts_window"
        if type(index) is not int or not 0 <= index < KEY_RING:
            return None, "bad_index"
        if not isinstance(encoded, str) or len(encoded) != 44:
            return None, "bad_key_len"
        try:
            material = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return None, "bad_key_len"
        if len(material) != 32:
            return None, "bad_key_len"
        return (stamp, index, material), "none"
    except (AttributeError, KeyError, TypeError, ValueError, binascii.Error):
        return None, "bad_keys_shape"


def parse_key_message(content, room, user, device, after_ms, now_ms):
    return parse_key_message_reason(content, room, user, device, after_ms, now_ms)[0]


def _has_js_key_markers(content):
    if not isinstance(content, dict):
        return False
    member = content.get("member")
    return (isinstance(member, dict) and "claimed_device_id" in member
            and (isinstance(content.get("media_key"), dict) or isinstance(content.get("keys"), dict)))


def parse_key_message_js_reason(content, room, user, device, after_ms, now_ms):
    """Parse an inbound ``matrix-js-sdk`` legacy ``io.element.call.encryption_keys`` payload.

    Additive to ``parse_key_message_reason`` (which stays unchanged for Rust/Element X). Returns
    ``((now_ms, index, material), "none")`` or ``(None, fixed_reason_code)``.
    """
    try:
        if not isinstance(content, dict):
            return None, "bad_keys_shape"
        if not (set(content) <= _JS_KEY_TOP_KEYS):
            return None, "bad_extra_keys"
        if content.get("room_id") != room:
            return None, "bad_room"
        member = content.get("member")
        if (not isinstance(member, dict)
                or not ({"claimed_device_id"} <= set(member) <= {"claimed_device_id", "id"})):
            return None, "bad_member"
        if member.get("claimed_device_id") != device:
            return None, "bad_device"
        expected_id = identity(user, device)
        has_top_id = "member_id" in content
        has_nested_id = "id" in member
        if not has_top_id and not has_nested_id:
            return None, "bad_member"
        if has_top_id and has_nested_id and content["member_id"] != member["id"]:
            return None, "bad_member"
        member_id = content["member_id"] if has_top_id else member["id"]
        if member_id != expected_id:
            return None, "bad_member"
        if "media_key" in content:
            key_obj = content["media_key"]
            if not isinstance(key_obj, dict) or set(key_obj) != {"index", "key"}:
                return None, "bad_keys_shape"
            if "keys" in content and (not isinstance(content["keys"], dict) or content["keys"] != key_obj):
                return None, "bad_keys_shape"
        elif "keys" in content:
            key_obj = content["keys"]
            if not isinstance(key_obj, dict) or set(key_obj) != {"index", "key"}:
                return None, "bad_keys_shape"
        else:
            return None, "bad_keys_shape"
        index = key_obj["index"]
        if type(index) is not int or not 0 <= index < KEY_RING:
            return None, "bad_index"
        encoded = key_obj["key"]
        if not isinstance(encoded, str) or _JS_KEY_B64.fullmatch(encoded) is None:
            return None, "bad_key_len"
        padded = encoded + ("=" * (-len(encoded) % 4))
        try:
            material = base64.b64decode(padded, validate=True)
        except (binascii.Error, ValueError):
            return None, "bad_key_len"
        if len(material) not in (16, 32) or base64.b64encode(material).decode("ascii") != padded:
            return None, "bad_key_len"
        if type(now_ms) is not int or type(after_ms) is not int or now_ms < after_ms - 2000:
            return None, "bad_sent_ts_window"
        if "sent_ts" in content:
            stamp = content["sent_ts"]
            if type(stamp) is not int or not after_ms - 2000 <= stamp <= now_ms + 15_000:
                return None, "bad_sent_ts_window"
        return (now_ms, index, material), "none"
    except (AttributeError, KeyError, TypeError, ValueError, binascii.Error):
        return None, "bad_keys_shape"


def cross_signed_by_owner(query, user, device, signing_key, pinned_master=None):
    """MSC4153 as the pinned Rust SDK applies it to media keys in both directions:
    the owner's master key signs its self-signing key, which signs this exact device.
    With ``pinned_master`` the master key must also be exactly that operator-pinned key."""
    from mautrix.crypto.signature import verify_signature_json

    def single(name, usage):
        part = query[name][user]
        (key_id, key), = part["keys"].items()
        if part["user_id"] != user or part["usage"] != [usage] or key_id != f"ed25519:{key}":
            raise ValueError
        return key, part

    try:
        master, _ = single("master_keys", "master")
        if pinned_master is not None and (not isinstance(pinned_master, str) or master != pinned_master):
            return False
        ssk, self_signing = single("self_signing_keys", "self_signing")
        keys = query["device_keys"][user][device]
        if (keys["user_id"] != user or keys["device_id"] != device
                or keys["keys"][f"ed25519:{device}"] != signing_key):
            return False
        return (verify_signature_json({"signatures": {}, **self_signing}, user, master, master)
                and verify_signature_json({"signatures": {}, **keys}, user, ssk, ssk))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def olm_sender_matches(decrypted, peer):
    """The pinned Rust SDK's Olm plaintext has no `sender_device` (mautrix adds one). The device is
    already bound by the pre-checked sender curve25519 key and the signed ed25519 key, so a missing
    label is accepted and only a conflicting one is refused."""
    device = getattr(decrypted, "sender_device", None)
    return device in (None, peer.device_id) and decrypted.keys.ed25519 == peer.signing_key


def rust_shaped_olm_encrypt(machine):
    """Make a synthetic peer emit the pinned Rust plaintext shape (no `sender_device`)."""
    import json
    from mautrix.types import EncryptedOlmEventContent

    async def encrypt(session, recipient, event_type, content):
        body = content.serialize() if hasattr(content, "serialize") else content
        plaintext = {"sender": machine.client.mxid, "recipient": recipient.user_id,
                     "keys": {"ed25519": machine.account.signing_key},
                     "recipient_keys": {"ed25519": recipient.signing_key},
                     "content": body, "type": str(event_type)}
        ciphertext = session.encrypt(json.dumps(plaintext))
        await machine.crypto_store.update_session(recipient.identity_key, session)
        return EncryptedOlmEventContent(ciphertext={recipient.identity_key: ciphertext},
                                        sender_key=machine.account.identity_key)

    machine._encrypt_olm_event = encrypt


class SinglePrivateRoom:
    async def find_shared_rooms(self, user):
        return []


class NativeCryptoDevice:
    """`cross_signed_self` fails closed when the stock app would withhold our keys;
    `cross_signed_peer` makes a synthetic peer refuse an unsigned peer as the app does."""

    def __init__(self, record, directory, *, profile, cross_signed_self=False, cross_signed_peer=False,
                 rust_plaintext=False):
        if not isinstance(profile, RtcProfile):
            raise SignalingError("native crypto requires a validated RTC profile")
        self.origin = profile.origin
        self.record = record
        self.directory = Path(directory)
        self.cross_signed_self, self.cross_signed_peer = cross_signed_self, cross_signed_peer
        self.rust_plaintext = rust_plaintext
        self.http = self.db = self.machine = None

    async def start(self):
        from aiohttp import ClientSession, ClientTimeout
        from mautrix.api import HTTPAPI
        from mautrix.client import Client
        from mautrix.crypto import OlmMachine
        from mautrix.crypto.store.asyncpg import PgCryptoStore
        from mautrix.util.async_db import Database

        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.directory.is_symlink() or self.directory.stat().st_mode & 0o077:
            raise SignalingError("native crypto directory is not private")
        self.http = ClientSession(timeout=ClientTimeout(total=5), trust_env=False)
        try:
            self.db = Database.create(f"sqlite:///{self.directory / 'olm.db'}", upgrade_table=PgCryptoStore.upgrade_table)
            await self.db.start()
            store = PgCryptoStore(account_id=self.record["device"], pickle_key=self.record["token"], db=self.db)
            await store.open()
            client = Client(mxid=self.record["mxid"], device_id=self.record["device"],
                            api=HTTPAPI(self.origin, self.record["token"], client_session=self.http, default_retry_count=0))
            self.machine = OlmMachine(client, store, SinglePrivateRoom())
            await self.machine.load()
            if self.rust_plaintext:
                rust_shaped_olm_encrypt(self.machine)
            if self.machine.account.shared:
                device = await self.fetch_device(self.record["mxid"], self.record["device"])
                if (device.identity_key != self.machine.account.identity_key or
                        device.signing_key != self.machine.account.signing_key):
                    raise SignalingError("native Olm identity does not match its Matrix device")
            await self.machine.share_keys()
            signed = not self.cross_signed_self or await self.is_cross_signed(
                self.record["mxid"], self.record["device"], self.machine.account.signing_key)
        except Exception:
            await self.close()
            raise SignalingError("native Olm provisioning failed") from None
        if not signed:
            await self.close()
            raise SignalingError("native device is not cross-signed; the stock app would withhold media keys")

    async def is_cross_signed(self, user, device, signing_key):
        from mautrix.api import Method, Path as ApiPath

        query = await self.machine.client.api.request(
            Method.POST, ApiPath.v3.keys.query, {"device_keys": {user: [device]}})
        return cross_signed_by_owner(query, user, device, signing_key)

    async def fetch_device(self, user, device):
        machine = self.machine
        response = await machine.client.query_keys({user: [device]})
        keys = response.device_keys[user][device]
        seen = await machine.crypto_store.get_device(user, device)
        verified = await machine._validate_device(user, device, keys, seen)
        if seen is not None and seen.identity_key != verified.identity_key:
            raise SignalingError("native peer Olm identity changed")
        await machine.crypto_store.put_devices(user, {device: verified})
        return verified

    async def verified_devices(self, user_id, *, pinned_master, max_devices=4):
        """Every device of ``user_id`` that is validly cross-signed under the pinned master key, queried fresh on
        each call (no cache). A device that fails its own signature or the MSC4153 chain is not trusted and is
        left out; a failed query, an empty result or more than ``max_devices`` trusted devices refuses."""
        from mautrix.api import Method, Path as ApiPath
        from mautrix.types import DeviceKeys

        from ..owner_trust import master_key_valid

        if not master_key_valid(pinned_master):
            raise SignalingError("no_verified_owner_device")
        try:
            query = await self.machine.client.api.request(
                Method.POST, ApiPath.v3.keys.query, {"device_keys": {user_id: []}})
            listed = query["device_keys"][user_id]
        except Exception:
            raise SignalingError("owner device query failed") from None
        if not isinstance(listed, dict) or len(listed) > MAX_LISTED_DEVICES:
            raise SignalingError("owner device list is not usable")
        trusted = []
        for device_id, keys in listed.items():
            try:
                seen = await self.machine.crypto_store.get_device(user_id, device_id)
                identity = await self.machine._validate_device(user_id, device_id, DeviceKeys.deserialize(keys), seen)
                if not cross_signed_by_owner(query, user_id, device_id, identity.signing_key,
                                             pinned_master=pinned_master):
                    continue
                if seen is not None and seen.identity_key != identity.identity_key:
                    continue
            except Exception:
                continue
            trusted.append(identity)
        if not trusted:
            raise SignalingError("no_verified_owner_device")
        if len(trusted) > max_devices:
            raise SignalingError("too many verified owner devices")
        await self.machine.crypto_store.put_devices(user_id, {item.device_id: item for item in trusted})
        return trusted

    async def get_device(self, user, device):
        verified = await self.fetch_device(user, device)
        if self.cross_signed_peer and not await self.is_cross_signed(user, device, verified.signing_key):
            raise SignalingError("native peer device is not cross-signed; the stock app would refuse its keys")
        return verified

    async def encrypt_for_pinned_device(self, room_id, event_type, content, user, device_id):
        """One Megolm room event readable only by one pinned device (the bot-first ring).

        A fresh outbound group session is created for this one event. Its room key goes as ``m.room_key``
        over Olm to the pinned device only, through the same ``send_encrypted_to_device`` path that delivers
        the call media keys. The session never enters the crypto store, so it cannot be reused or shared with
        anyone else. ``m.relates_to`` stays in clear, as Megolm relations do."""
        from mautrix.crypto.sessions import OutboundGroupSession
        from mautrix.types import EventType

        if not isinstance(content, dict) or not isinstance(content.get("m.relates_to"), dict):
            raise SignalingError("pinned room event needs a relation")
        device = await self.get_device(user, device_id)
        if getattr(device, "user_id", None) != user or getattr(device, "device_id", None) != device_id:
            # Defence in depth: the room key may only ever go to the exact pinned (user, device) pair.
            raise SignalingError("pinned recipient device does not match")
        if not await self.is_cross_signed(user, device_id, device.signing_key):
            raise SignalingError("pinned recipient device is not cross-signed")
        session = OutboundGroupSession(room_id)
        await self.machine.send_encrypted_to_device(device, EventType.ROOM_KEY, session.share_content)
        session.shared = True  # only once the room key has gone to the pinned device
        import json

        ciphertext = session.encrypt(json.dumps({"room_id": room_id, "type": event_type, "content": content}))
        return {"algorithm": "m.megolm.v1.aes-sha2", "sender_key": self.machine.account.identity_key,
                "device_id": self.machine.client.device_id, "session_id": session.id, "ciphertext": ciphertext,
                "m.relates_to": content["m.relates_to"]}

    async def encrypt_for_devices(self, room_id, event_type, content, user_id, devices):
        """One throwaway Megolm session whose room key goes over Olm only to ``devices`` (already verified by
        :meth:`verified_devices`): the ring that every cross-signed owner device can read and nobody else."""
        import json

        from mautrix.crypto.sessions import OutboundGroupSession
        from mautrix.types import EventType

        if not isinstance(content, dict) or not isinstance(content.get("m.relates_to"), dict):
            raise SignalingError("ring event needs a relation")
        devices = list(devices)
        if (not devices or len(devices) > MAX_LISTED_DEVICES
                or any(getattr(item, "user_id", None) != user_id for item in devices)
                or len({item.device_id for item in devices}) != len(devices)):
            raise SignalingError("ring recipients do not match the verified owner devices")
        session = OutboundGroupSession(room_id)
        for device in devices:
            await self.machine.send_encrypted_to_device(device, EventType.ROOM_KEY, session.share_content)
        session.shared = True
        ciphertext = session.encrypt(json.dumps({"room_id": room_id, "type": event_type, "content": content}))
        return {"algorithm": "m.megolm.v1.aes-sha2", "sender_key": self.machine.account.identity_key,
                "device_id": self.machine.client.device_id, "session_id": session.id, "ciphertext": ciphertext,
                "m.relates_to": content["m.relates_to"]}

    async def close(self):
        if self.http is not None:
            await self.http.close()
        if self.db is not None:
            await self.db.stop()
        self.http = self.db = self.machine = None


@dataclass
class KeyDiagnostics:
    """Metadata-only counters for to-device media-key exchange. Never holds keys, IDs, or tokens."""

    to_device_events: int = 0
    encrypted_events: int = 0
    sender_key_matched: int = 0
    olm_decrypted: int = 0
    decrypted_type_class: str = "none"
    first_parse_reject: str = "none"
    js_attempted: int = 0
    js_accepted: int = 0
    first_js_reject: str = "none"
    expected_candidates: int = 0
    peer_in_candidates: bool = False
    sync_next_batch_moved: bool = False


class NativeCallKeys:
    """Frame keys of the one answering device.

    With one device (the legacy pinned device, or a device the call already bound) keys install at once. With
    ``candidate_devices`` (every verified owner device, before anyone has answered) keys are buffered per
    ``(device_id, index)``, each only from the Olm sender key of its own device, and ``bind(device_id)`` keeps the
    answering device's keys and drops every other device's before ``connect``."""

    def __init__(self, crypto, room, device=None, *, candidate_devices=None, peer_in_candidates=None, clock_ms=None):
        if device is not None and candidate_devices is not None:
            raise SignalingError("native media keys need one device or a list of candidates")
        self.crypto, self.room = crypto, room
        self.candidates = {} if candidate_devices is None else {item.device_id: item for item in candidate_devices}
        if candidate_devices is not None and (not self.candidates or len(self.candidates) != len(list(candidate_devices))):
            raise SignalingError("native media key candidates are not usable")
        self.peer = device
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self.after = self._clock_ms()
        self.own = secrets.token_bytes(32)
        self.remote = {}
        self.buffered = {}
        self.key_provider = None
        self.ready = asyncio.Event()
        expected = len(self.candidates) if candidate_devices is not None else (1 if device is not None else 0)
        in_candidates = (device is not None) if peer_in_candidates is None else bool(peer_in_candidates)
        self.diag = KeyDiagnostics(expected_candidates=expected, peer_in_candidates=in_candidates)
        self._last_next_batch = None
        self._logged_call_end = False

    def options(self):
        return rtc.E2EEOptions(key_provider_options=rtc.KeyProviderOptions(
            key_ring_size=KEY_RING, key_derivation_function=e2ee_pb2.HKDF))

    def accepts_track(self, publication):
        return publication.encryption_type == e2ee_pb2.GCM

    def bind(self, device_id):
        """The device that answered: keep only its keys. Idempotent for the same device; any other device after
        binding is refused."""
        if self.peer is not None:
            if self.peer.device_id != device_id:
                raise SignalingError("native media keys are bound to another device")
            return
        self.diag.peer_in_candidates = device_id in self.candidates
        device = self.candidates.get(device_id)
        if device is None:
            raise SignalingError("answering device is not a verified candidate")
        self.peer = device
        self.remote = {index: value for (dev, index), value in self.buffered.items() if dev == device_id}
        self.buffered.clear()
        self.candidates = {device_id: device}
        if self.remote:
            self.ready.set()

    def record_sync_batch(self, next_batch):
        """Track whether ``/sync`` advanced ``next_batch`` (boolean only; never logs the token)."""
        if isinstance(next_batch, str) and next_batch:
            if self._last_next_batch is not None and next_batch != self._last_next_batch:
                self.diag.sync_next_batch_moved = True
            self._last_next_batch = next_batch

    def log_diagnostics(self, *, trigger):
        """Log one metadata-only summary of to-device media-key exchange (fixed codes, ints, booleans only)."""
        if trigger == "call_end":
            if self._logged_call_end:
                return
            self._logged_call_end = True
        LOGGER.info(
            "rtc_media_keys trigger=%s to_device=%d encrypted=%d sender_matched=%d olm_decrypted=%d "
            "decrypted_type=%s first_reject=%s js_attempted=%d js_accepted=%d first_js_reject=%s "
            "candidates=%d peer_in_candidates=%s sync_moved=%s",
            trigger, self.diag.to_device_events, self.diag.encrypted_events,
            self.diag.sender_key_matched, self.diag.olm_decrypted,
            self.diag.decrypted_type_class, self.diag.first_parse_reject,
            self.diag.js_attempted, self.diag.js_accepted, self.diag.first_js_reject,
            self.diag.expected_candidates, self.diag.peer_in_candidates,
            self.diag.sync_next_batch_moved,
        )

    async def ingest(self, events):
        from mautrix.types import ToDeviceEvent

        if not isinstance(events, list):
            raise SignalingError("native sync to-device extension was incomplete")
        for event in events:
            self.diag.to_device_events += 1
            if not isinstance(event, dict) or event.get("type") != "m.room.encrypted" or not isinstance(
                    event.get("content"), dict):
                continue
            self.diag.encrypted_events += 1
            pool = [self.peer] if self.peer is not None else list(self.candidates.values())
            sender_key = event["content"].get("sender_key")
            source = next((item for item in pool if item.identity_key == sender_key
                           and event.get("sender") == item.user_id), None)
            if source is None:
                continue
            self.diag.sender_key_matched += 1
            try:
                decrypted = await self.crypto.machine._decrypt_olm_event(ToDeviceEvent.deserialize(event))
                self.diag.olm_decrypted += 1
                if str(decrypted.type) == KEY_EVENT:
                    self.diag.decrypted_type_class = "key_event"
                elif self.diag.decrypted_type_class == "none":
                    self.diag.decrypted_type_class = "other"
                if (str(decrypted.type) != KEY_EVENT or not olm_sender_matches(decrypted, source)
                        or not hasattr(decrypted.content, "serialize")):
                    continue
                receipt_ms = self._clock_ms()
                payload = decrypted.content.serialize()
                parsed, reason = parse_key_message_reason(
                    payload, self.room, source.user_id, source.device_id, self.after, receipt_ms)
                if parsed is None and _has_js_key_markers(payload):
                    self.diag.js_attempted += 1
                    if self.peer is None:
                        if self.diag.first_js_reject == "none":
                            self.diag.first_js_reject = "peer_unbound"
                    else:
                        parsed, js_reason = parse_key_message_js_reason(
                            payload, self.room, source.user_id, source.device_id, self.after, receipt_ms)
                        if parsed is not None:
                            self.diag.js_accepted += 1
                        elif self.diag.first_js_reject == "none":
                            self.diag.first_js_reject = js_reason
                if parsed is None and self.diag.first_parse_reject == "none":
                    self.diag.first_parse_reject = reason
            except Exception as exc:
                # Nothing from an undecryptable message is used; a stale or replayed Olm message (e.g. left
                # over from an aborted call) must not end a call whose real key may still arrive.
                LOGGER.warning("Native Olm message was ignored (%s)", type(exc).__name__)
                continue
            if parsed is None:
                continue
            stamp, index, key = parsed
            if self.peer is None:
                held = self.buffered.get((source.device_id, index))
                if held is None or stamp > held[0]:
                    self.buffered[(source.device_id, index)] = (stamp, key)
                continue
            if index in self.remote and stamp <= self.remote[index][0]:
                continue
            self.remote[index] = (stamp, key)
            self.install_remote(index, key)
            self.ready.set()

    def install_remote(self, index, key):
        if self.key_provider is not None:
            self.key_provider.set_key(identity(self.peer.user_id, self.peer.device_id), key, index)

    async def connect(self, room):
        if self.peer is None:
            raise SignalingError("native media keys are not bound to the answering device")
        self.key_provider = room.e2ee_manager.key_provider
        record = self.crypto.record
        self.key_provider.set_key(identity(record["mxid"], record["device"]), self.own, 0)
        for index, (_, key) in self.remote.items():
            self.install_remote(index, key)
        await self.distribute()

    async def distribute(self):
        from mautrix.types import EventType
        from mautrix.types.util import Obj

        record = self.crypto.record
        message = media_key_message(self.room, record["mxid"], record["device"], self.own, time.time_ns() // 1_000_000)
        await self.crypto.machine.send_encrypted_to_device(self.peer, EventType.find(KEY_EVENT, EventType.Class.TO_DEVICE), Obj(**message))
