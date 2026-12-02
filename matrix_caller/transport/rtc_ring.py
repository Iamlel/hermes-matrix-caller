"""Live ``RingPort`` for the bot-first owner call (``matrix_caller.ring_once``).

It reuses the native signaling unchanged: the exact two-member Megolm room, the pinned bot RTC device,
cross-signing and the pinned peer's join parser. It adds only:
- a sync filter that also lets encrypted events and ``m.rtc.decline`` through, so a decline can be seen;
- the one encrypted ring, readable only by the pinned owner device and mentioning only the pinned owner.
``CallRingPort`` is that ring inside a bot-first controller call. The call, not the port, connects media
after the pinned device answers. The lab's non-sending readiness diagnostic is not part of the package.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from ..config import Recipient
from ..native_rtc import MEMBER_EVENT, MEMBER_EVENTS
from ..ring_once import DECLINE_EVENT
from ..ringing import RING_EVENT
from .rtc_native import NativeSignaling
from .rtc_signaling import Membership, SignalingError, room_changed

__all__ = ["CallRingPort", "NativeRingPort", "RingSignaling"]


class RingSignaling(NativeSignaling):
    # A longer tuple than the base's inferred fixed-length type; the base only ever iterates it.
    timeline_types = (*NativeSignaling.timeline_types, "m.room.encrypted", DECLINE_EVENT)  # type: ignore[assignment]


class NativeRingPort:
    def __init__(self, signaling: RingSignaling, peer: Recipient) -> None:
        self.signaling = signaling
        self.peer = peer
        self.member_id = secrets.token_hex(16)

    @property
    def peer_user(self) -> str:
        return self.peer.matrix_user_id

    @property
    def cross_signed_owner(self) -> bool:
        return getattr(self.signaling, "cross_signed_owner", False) is True and bool(self.peer.owner_master_key)

    async def verified_owner_devices(self) -> list[Any]:
        """Cross-signed mode: a fresh query, every time; nothing verified is ever reused for a second decision."""
        return list(await self.signaling.refresh_owner_devices(self.peer))

    async def preflight(self) -> None:
        await self.signaling.verify_account()  # pinned bot device, Olm identity, own cross-signing (fails closed)
        await self.signaling.verify_room(self.peer)  # exact private Megolm room, exactly owner + bot, assignment
        crypto = self.signaling.crypto
        if self.cross_signed_owner:
            await self.verified_owner_devices()  # raises no_verified_owner_device when none is cross-signed
            return
        device = await crypto.get_device(self.peer.matrix_user_id, self.peer.device_id)
        if not await crypto.is_cross_signed(self.peer.matrix_user_id, self.peer.device_id, device.signing_key):
            raise SignalingError("pinned owner device is not cross-signed")

    async def other_live_members(self) -> int:
        # /state is a JSON list; ``request`` accepts objects only. Read it the way ``verify_membership`` does,
        # and fail closed on anything but a list of events.
        try:
            result = await self.signaling.client.get(f"{self.signaling.room_path(self.peer.room_id)}/state")
            result.raise_for_status()
            state = result.json()
        except (httpx.HTTPError, ValueError):
            raise SignalingError("room state unavailable") from None
        if not isinstance(state, list) or not all(isinstance(event, dict) for event in state):
            raise SignalingError("room state unavailable")
        return sum(1 for e in state if e.get("type") in MEMBER_EVENTS and e.get("content"))

    async def join(self) -> str:
        return await self.signaling.member_event(self.peer.room_id, MEMBER_EVENT, self.member_id, "join")

    async def prepare_ring(self, content: dict[str, Any]) -> dict[str, Any]:
        # Exactly the enrolled owner: the mention makes the decrypted ring notify (``RING_PUSH_RULE``), and it
        # must never widen to another user or the room.
        if content.get("m.mentions") != {"user_ids": [self.peer.matrix_user_id]}:
            raise SignalingError("ring must mention exactly the pinned owner")
        if self.cross_signed_owner:
            devices = await self.verified_owner_devices()  # every verified owner device rings, none other
            return await self.signaling.crypto.encrypt_for_devices(
                self.peer.room_id, RING_EVENT, content, self.peer.matrix_user_id, devices)
        return await self.signaling.crypto.encrypt_for_pinned_device(
            self.peer.room_id, RING_EVENT, content, self.peer.matrix_user_id, self.peer.device_id)

    async def send_ring(self, encrypted: dict[str, Any]) -> str:
        txn = quote(secrets.token_hex(16), safe="")
        response = await self.signaling.request(
            "PUT", f"{self.signaling.room_path(self.peer.room_id)}/send/m.room.encrypted/{txn}", body=encrypted)
        event_id = response.get("event_id")
        if not isinstance(event_id, str) or not event_id.startswith("$"):
            raise SignalingError("Matrix did not confirm the ring")
        return event_id

    async def events(self, since: str | None) -> tuple[str, list[dict[str, Any]]]:
        return await self.signaling.sync(self.peer.room_id, since)

    def is_pinned_peer_join(self, event: dict[str, Any], armed_ms: int, now: int) -> bool:
        return self.signaling.parse_join(event, self.peer, self.signaling.sfu, armed_ms=armed_ms,
                                         now_ms=now) is not None

    async def leave(self) -> None:
        await self.signaling.member_event(self.peer.room_id, MEMBER_EVENT, self.member_id, "leave")


class CallRingPort(NativeRingPort):
    """The ring of a bot-first controller call, on the controller's already started crypto.

    It differs from the base port in four ways:
    - it sets up the media-key context before anything is written. The phone sends its frame key as soon as
      it joins a call the bot is already in; a sync without that context would acknowledge and drop the key;
    - it consumes the ring approval (``claim``) after the read-only checks (room, pinned device, focus) and
      before the first Matrix write;
    - it fails fast on any other call member or room change anywhere in a sync batch, so a wrong device ends
      the ring even next to a valid answer;
    - it keeps the answering membership and the sync position for the call.
    """

    def __init__(self, signaling: RingSignaling, peer: Recipient, *, claim: Callable[[], None],
                 on_sent: Callable[[], None]) -> None:
        super().__init__(signaling, peer)
        self.claim, self.on_sent = claim, on_sent
        self.answer: Membership | None = None
        self.since = ""
        self.armed_ms: int | None = None
        self.join_attempted = self.left = False

    async def preflight(self) -> None:
        crypto = self.signaling.crypto
        if crypto is None:
            raise SignalingError("native calling requires Olm media-key support")
        await self.signaling.verify_room(self.peer)
        if self.cross_signed_owner:
            await self.verified_owner_devices()  # fails closed with no_verified_owner_device when none
        else:
            device = await crypto.get_device(self.peer.matrix_user_id, self.peer.device_id)
            if not await crypto.is_cross_signed(self.peer.matrix_user_id, self.peer.device_id, device.signing_key):
                raise SignalingError("pinned owner device is not cross-signed")
        await self.signaling.verify_slot(self.peer.room_id, MEMBER_EVENT)
        await self.signaling.prepare_media(self.peer)
        self.claim()

    async def join(self) -> str:
        self.join_attempted = True
        return await super().join()

    async def leave(self) -> None:
        await super().leave()
        self.left = True

    async def prepare_ring(self, content: dict[str, Any]) -> dict[str, Any]:
        self.armed_ms = content.get("sender_ts")  # what ring_once arms the pinned-join check with
        return await super().prepare_ring(content)

    async def send_ring(self, encrypted: dict[str, Any]) -> str:
        event_id = await super().send_ring(encrypted)
        self.on_sent()
        return event_id

    async def events(self, since: str | None) -> tuple[str, list[dict[str, Any]]]:
        self.since, events = await super().events(since)
        for event in events:
            if room_changed(event, {self.signaling.bot_id, self.peer.matrix_user_id}):
                raise SignalingError("call room changed during the ring")
            if (event.get("type") in MEMBER_EVENTS and event.get("sender") != self.signaling.bot_id
                    and event.get("content") and (self.armed_ms is None or self.signaling.parse_join(
                        event, self.peer, self.signaling.sfu, armed_ms=self.armed_ms,
                        now_ms=int(time.time() * 1000)) is None)):
                raise SignalingError("unexpected RTC member during the ring")  # checked for the whole batch
        return self.since, events

    def is_pinned_peer_join(self, event: dict[str, Any], armed_ms: int, now: int) -> bool:
        member = self.signaling.parse_join(event, self.peer, self.signaling.sfu, armed_ms=armed_ms, now_ms=now)
        if member is not None:
            self.answer = member
            return True
        if (event.get("type") in MEMBER_EVENTS and event.get("sender") != self.signaling.bot_id
                and event.get("content")):
            raise SignalingError("unexpected RTC member during the ring")  # wrong device, stale or foreign join
        return False
