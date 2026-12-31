"""Reviewable adaptation of the pinned Hermes MatrixRTC PR's LiveKit PCM path."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from livekit import rtc

from ..config import _ROOM, Recipient
from .base import TRANSPORT_RATE, CallHandle
from .rtc_signaling import MatrixSignaling, Membership, SignalingError, now_ms, room_changed

if TYPE_CHECKING:
    from .rtc_ring import CallRingPort

logger = logging.getLogger(__name__)
FRAME_SAMPLES = TRANSPORT_RATE // 50
# After an answer: token (openid + exchange), SFU connect (9 s), pinned microphone (9 s), media keys (12 s), publish,
# and the bot-first wait for the phone's subscription (5 s).
MEDIA_SETUP_BUDGET_S = 48.0
MEDIA_STATS_TIMEOUT_S = 1.5  # all hangup stats together; evidence must never hold up the teardown
RING_PREFLIGHT_BUDGET_S = 10.0  # room, device and focus checks before the ring is sent
MAX_E2EE_EVENTS = 16


def _enum_name(value: object, enum: object = None) -> str:
    """A LiveKit enum value as its name only (protobuf wrapper or Python enum); never anything else."""
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    try:
        return str(enum.Name(value))  # type: ignore[attr-defined]
    except Exception:
        return "unknown"


@dataclass
class MediaCounters:
    """Metadata-only media evidence for one call: counts, times relative to the SFU connect, and enum names.
    No audio, content or ids. Logged once at hangup as ``rtc_media``."""

    pre_answer_frames: int = 0   # pinned-microphone frames received before "answered" (dropped, never buffered)
    out_frames: int = 0          # bot frames handed to the SFU source
    first_in_ms: int = -1        # first pinned-microphone frame
    subscribed_ms: int = -1      # the phone subscribed to the bot's track
    key_resends: int = 0         # bot frame-key re-sends to the pinned device (bot-first)
    peer_muted: bool | None = None
    peer_quality: str = "unknown"
    e2ee: list[str] = field(default_factory=list)  # "<who>:<EncryptionState name>", bounded
    stats: dict[str, float] = field(default_factory=dict)


class MatrixCall(CallHandle):
    # Bot-first calls (G3) override these; the phone-first path keeps neither.
    KEY_RESEND_S: tuple[float, ...] = ()  # re-send the same frame key this long after the media-key connect
    SUBSCRIBE_WAIT_S = 0.0  # wait up to this long for the phone to subscribe before "answered"

    def __init__(self, matrix: MatrixSignaling, peer: Recipient) -> None:
        super().__init__("rtc_" + secrets.token_hex(16))
        self._matrix = matrix
        self._peer = peer
        self._users = {matrix.bot_id, peer.matrix_user_id}
        self._own_member_id = secrets.token_hex(16)
        self._own_event_id = ""
        self._member: Membership | None = None
        self._peer_sid = ""
        self._track_sid = ""
        self._source: rtc.AudioSource | None = None
        self._ready = asyncio.Event()
        self._monitor: asyncio.Task | None = None
        self._reader: asyncio.Task | None = None
        self._room: rtc.Room | None = None
        self._announced = False
        self._accept_audio = False
        self._stage = "rendezvous"
        self.media = MediaCounters()
        self._media_t0 = 0.0
        self._media_logged = False
        self._remote_track: rtc.Track | None = None
        self._local_track: rtc.LocalAudioTrack | None = None
        self._resender: asyncio.Task | None = None
        self._worker = asyncio.create_task(self._run(), name="matrixrtc-call")

    async def _wait_for_member(self) -> tuple[Membership, str]:
        await self._matrix.verify_room(self._peer)
        since, _ = await self._matrix.sync(self._peer.room_id)
        armed_ms = now_ms()
        self.emit("ringing")
        while not self.ended:
            since, events = await self._matrix.sync(self._peer.room_id, since)
            if any(room_changed(event, self._users) for event in events):
                raise SignalingError("call room changed during rendezvous")
            joins = [parsed for event in events if (parsed := self._matrix.parse_join(
                event, self._peer, self._matrix.sfu, armed_ms=armed_ms, now_ms=now_ms())) is not None]
            joins = list({member.event_id: member for member in joins}.values())
            if not joins:
                continue
            member = joins[0]
            if len(joins) != 1 or any(self._matrix.membership_changed(
                    event, member, self._matrix.bot_id, self._own_member_id) for event in events):
                raise SignalingError("ambiguous or departed RTC member")
            return member, since
        raise SignalingError("call ended before peer joined")

    async def _bind_member_device(self, member: Membership) -> None:
        """Cross-signed owner mode: the device that joined becomes the call's one owner device. It must be in a
        fresh verified list; the peer then names it and the media keys keep only its keys. Legacy pinned-device
        mode has nothing to bind."""
        matrix: Any = self._matrix
        if getattr(matrix, "cross_signed_owner", False) is not True or self._peer.device_id:
            return
        await matrix.refresh_owner_devices(self._peer)
        device = matrix.bind_answer(self._peer, member)
        self._peer = replace(self._peer, device_id=device)

    async def _watch_matrix(self, member: Membership, since: str) -> None:
        is_enabled = getattr(self._matrix, "is_enabled_listed_room", None)
        if is_enabled is None:
            is_enabled = getattr(self._matrix, "is_listed_room", None)
        reject_invites = bool(getattr(self._matrix, "auto_rooms", False)
                              and is_enabled is not None
                              and not is_enabled(self._peer.room_id))
        try:
            while not self.ended:
                remaining = member.valid_until - time.time()
                if remaining <= 0:
                    self.membership_end_reason = "membership_expired"
                    break
                async with asyncio.timeout(remaining):
                    since, events = await self._matrix.sync(self._peer.room_id, since)
                if any(room_changed(event, self._users, reject_invites=reject_invites) for event in events):
                    self.room_changed = True
                    break
                changed = [
                    event for event in events
                    if self._matrix.membership_changed(
                        event, member, self._matrix.bot_id, self._own_member_id, self._own_event_id)
                ]
                if changed:
                    is_owner_leave = getattr(self._matrix, "is_pinned_owner_leave", None)
                    if not callable(is_owner_leave) or not all(
                            is_owner_leave(event, member, self._peer) for event in changed):
                        self.membership_end_reason = "membership_abnormal"
                    break
            self._end("ended", "MatrixRTC membership ended")
        except Exception:
            self._end("failed", "MatrixRTC sync lost")

    def _participant(self, peer: rtc.RemoteParticipant) -> bool:
        if self.ended:
            return False
        if (self._member is None or peer.identity != self._member.identity or not peer.sid
                or (self._peer_sid and peer.sid != self._peer_sid)):
            self._end("failed", "unexpected SFU participant")
            return False
        self._peer_sid = peer.sid
        return True

    def _published(self, publication: rtc.RemoteTrackPublication, peer: rtc.RemoteParticipant) -> None:
        if not self._participant(peer) or publication.kind != rtc.TrackKind.KIND_AUDIO:
            return
        if (not publication.sid or publication.source != rtc.TrackSource.SOURCE_MICROPHONE
                or (self._matrix.media_keys is not None and not self._matrix.media_keys.accepts_track(publication))
                or (self._track_sid and publication.sid != self._track_sid)):
            self._end("failed", "unexpected SFU audio publication")
            return
        if not self._track_sid:
            self._track_sid = publication.sid
            publication.set_subscribed(True)

    def _subscribed(self, track: rtc.Track, publication: rtc.RemoteTrackPublication,
                    peer: rtc.RemoteParticipant) -> None:
        if not self._participant(peer):
            return
        if (not self._track_sid or publication.sid != self._track_sid or track.kind != rtc.TrackKind.KIND_AUDIO
                or self._reader is not None):
            self._end("failed", "unexpected SFU subscription")
            return
        self._remote_track = track
        self._reader = asyncio.create_task(self._receive(track), name="matrixrtc-pinned-microphone")
        self._ready.set()

    async def _receive(self, track: rtc.Track) -> None:
        try:
            stream = rtc.AudioStream(track, sample_rate=TRANSPORT_RATE, num_channels=1, frame_size_ms=20, capacity=8)
            try:
                async for event in stream:
                    if self.ended:
                        return
                    pcm = bytes(event.frame.data)
                    if len(pcm) != FRAME_SAMPLES * 2:
                        self._end("failed", "unexpected SFU audio frame")
                        return
                    if self.media.first_in_ms < 0:
                        self.media.first_in_ms = self._since_media()
                    if self._accept_audio:
                        self.ingest(pcm)
                    else:
                        self.media.pre_answer_frames += 1
            finally:
                await stream.aclose()
            self._end("ended", "pinned microphone closed")
        except Exception:
            self._end("failed", "pinned microphone failed")

    def emit(self, kind: str, detail: str = "") -> None:
        if not self.ended:
            if kind == "answered":
                self._accept_audio = True
            elif kind in ("ended", "failed"):
                logger.info("rtc_client actor=bot stage=%s outcome=%s decision=%s", self._stage, kind, detail)
        super().emit(kind, detail)

    def _end(self, kind: str, detail: str) -> None:
        self.emit(kind, detail)
        self._ready.set()
        if self._source is not None:
            with contextlib.suppress(Exception):
                self._source.clear_queue()

    def _departed(self, peer: rtc.RemoteParticipant) -> None:
        if peer.sid == self._peer_sid:
            self._end("ended", "pinned participant disconnected")

    def _unpublished(self, publication: rtc.RemoteTrackPublication, peer: rtc.RemoteParticipant) -> None:
        if publication.sid == self._track_sid:
            self._end("ended", "pinned microphone was unpublished")

    def _unsubscribed(self, track: rtc.Track, publication: rtc.RemoteTrackPublication,
                      peer: rtc.RemoteParticipant) -> None:
        self._unpublished(publication, peer)

    async def _connect(self, member: Membership) -> None:
        self._stage = "sfu_token"
        identity, token = await self._matrix.token(self._peer.room_id, self._own_member_id)
        logger.info("rtc_client actor=bot stage=sfu_token outcome=verified")
        self._stage = "sfu_connect"
        room = self._room = rtc.Room()
        self._media_t0 = time.monotonic()
        self._watch_media(room, identity, member.identity)
        room.on("participant_connected", self._participant)
        room.on("participant_disconnected", self._departed)
        room.on("track_published", self._published)
        room.on("track_subscribed", self._subscribed)
        room.on("track_unpublished", self._unpublished)
        room.on("track_unsubscribed", self._unsubscribed)
        room.on("reconnecting", lambda: self._end("ended", "SFU reconnect is not authorized"))
        room.on("disconnected", lambda _: self._end("ended", "SFU disconnected"))
        keys = self._matrix.media_keys
        await room.connect(self._matrix.sfu, token, rtc.RoomOptions(auto_subscribe=False, connect_timeout=9,
                                                                  encryption=keys.options() if keys else None))
        self._stage = "sfu_identity"
        if self.ended or room.local_participant.identity != identity:
            raise SignalingError("SFU local identity or connection changed")
        logger.info("rtc_client actor=bot stage=sfu_connect outcome=connected")
        if keys is not None:
            self._stage = "media_key_exchange"
            await keys.connect(room)
            if self.KEY_RESEND_S:
                self._resender = asyncio.create_task(self._resend_key(keys), name="matrixrtc-key-resend")
        self._stage = "peer_microphone"
        for peer in list(room.remote_participants.values()):
            if self._participant(peer):
                for publication in list(peer.track_publications.values()):
                    self._published(publication, peer)
        await asyncio.wait_for(self._ready.wait(), 9)
        if keys is not None and not self.ended:
            self._stage = "media_key_ready"
            try:
                await asyncio.wait_for(keys.ready.wait(), 12)
            except TimeoutError:
                if hasattr(keys, "log_diagnostics"):
                    keys.log_diagnostics(trigger="timeout")
                raise
        if self.ended:
            return
        self._stage = "bot_microphone"
        room.local_participant.set_track_subscription_permissions(
            allow_all_participants=False,
            participant_permissions=[rtc.ParticipantTrackPermission(participant_identity=member.identity, allow_all=True)],
        )
        self._source = rtc.AudioSource(TRANSPORT_RATE, 1, queue_size_ms=60)
        track = self._local_track = rtc.LocalAudioTrack.create_audio_track("matrix-caller-microphone", self._source)
        publication = await room.local_participant.publish_track(track, rtc.TrackPublishOptions(
            source=rtc.TrackSource.SOURCE_MICROPHONE, dtx=False))
        if self.SUBSCRIBE_WAIT_S and not self.ended:
            # Bot-first: the prompt starts on "answered"; frames sent before the phone subscribes are lost.
            self._stage = "peer_subscription"
            try:
                await asyncio.wait_for(publication.wait_for_subscription(), self.SUBSCRIBE_WAIT_S)
            except TimeoutError:
                logger.info("rtc_client actor=bot stage=peer_subscription outcome=timeout")
        if not self.ended:
            self._stage = "media_ready"
            logger.info("rtc_client actor=bot stage=media_ready outcome=answered")
            self.emit("answered")

    async def _run(self) -> None:
        try:
            self._member, since = await self._wait_for_member()
            await self._bind_member_device(self._member)
            self._monitor = asyncio.create_task(self._watch_matrix(self._member, since), name="matrixrtc-membership")
            self._stage = "matrix_membership"
            await self._matrix.verify_room(self._peer)
            await self._matrix.verify_membership(self._peer.room_id, self._member)
            self._stage = "matrix_device_keys"
            await self._matrix.prepare_media(self._peer)
            if self.ended:
                return
            self._announced = True
            self._stage = "matrix_join"
            self._own_event_id = await self._matrix.member_event(
                self._peer.room_id, self._member.event_type, self._own_member_id, "join")
            if not self.ended:
                await self._connect(self._member)
        except Exception as exc:
            # Status only: SignalingError messages are fixed strings; other errors log their class.
            reason = str(exc) if isinstance(exc, SignalingError) else type(exc).__name__
            logger.info("rtc_client actor=bot stage=%s outcome=error reason=%s", self._stage, reason)
            self._end("failed", "MatrixRTC setup failed")

    async def send_audio(self, frame: bytes) -> None:
        if self.ended or self._source is None:
            return
        if len(frame) != FRAME_SAMPLES * 2:
            raise ValueError("RTC playback requires 20 ms mono PCM frames")
        await self._source.capture_frame(rtc.AudioFrame(frame, TRANSPORT_RATE, 1, FRAME_SAMPLES))
        self.media.out_frames += 1

    # ── metadata-only media evidence ────────────────────────────────────────────────────────────────

    def _since_media(self) -> int:
        return int((time.monotonic() - self._media_t0) * 1000) if self._media_t0 else -1

    def _watch_media(self, room: rtc.Room, own: str, peer: str) -> None:
        def who(participant: object) -> str:
            identity = getattr(participant, "identity", None)
            return "bot" if identity == own else "peer" if identity == peer else "other"

        def e2ee(participant: object, state: object) -> None:
            if len(self.media.e2ee) < MAX_E2EE_EVENTS:
                self.media.e2ee.append(f"{who(participant)}:{_enum_name(state, rtc.EncryptionState)}")

        def muted(value: bool) -> Callable[[object, object], None]:
            def handler(participant: object, publication: object) -> None:
                if getattr(publication, "sid", None) == self._track_sid and self._track_sid:
                    self.media.peer_muted = value
            return handler

        def subscribed(track: object) -> None:
            if self.media.subscribed_ms < 0:
                self.media.subscribed_ms = self._since_media()

        def quality(participant: object, value: object) -> None:
            if who(participant) == "peer":
                self.media.peer_quality = _enum_name(value)

        room.on("e2ee_state_changed", e2ee)
        room.on("track_muted", muted(True))
        room.on("track_unmuted", muted(False))
        room.on("local_track_subscribed", subscribed)
        room.on("connection_quality_changed", quality)

    async def _resend_key(self, keys: Any) -> None:
        """Bot-first: re-send the SAME frame key (same index) to the pinned device on a short fixed schedule.
        The pinned client ignores a copy it already holds and applies a late one at once; its notification
        extension can consume the first to-device copy before the app's call sees it (G3 retry)."""
        started = time.monotonic()
        for at in self.KEY_RESEND_S:
            await asyncio.sleep(max(0.0, started + at - time.monotonic()))
            current: Any = self._matrix.media_keys  # typed None on the base signaling
            if self.ended or current is not keys:
                return
            try:
                await keys.distribute()
                self.media.key_resends += 1
            except Exception as exc:
                logger.info("rtc_client actor=bot stage=key_resend outcome=error class=%s", type(exc).__name__)

    async def _media_stats(self) -> None:
        for track, kind in ((self._remote_track, "inbound_rtp"), (self._local_track, "outbound_rtp")):
            if track is None:
                continue
            try:
                stats = await track.get_stats()
            except Exception:
                continue
            for item in stats:
                try:
                    if item.WhichOneof("stats") != kind:
                        continue
                    if kind == "inbound_rtp":
                        received, inbound = item.inbound_rtp.received, item.inbound_rtp.inbound
                        self.media.stats.update(
                            pkts_in=received.packets_received, lost_in=received.packets_lost,
                            jitter=round(received.jitter, 4), level_in=round(inbound.audio_level, 4),
                            concealed=inbound.concealed_samples, samples_in=inbound.total_samples_received)
                    else:
                        self.media.stats["pkts_out"] = item.outbound_rtp.sent.packets_sent
                except Exception:
                    continue

    async def _log_media(self) -> None:
        if self._media_logged or not self._media_t0:
            return
        self._media_logged = True
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._media_stats(), MEDIA_STATS_TIMEOUT_S)
        m = self.media
        logger.info("rtc_media pre_answer=%d out=%d first_in_ms=%d subscribed_ms=%d key_resends=%d peer_muted=%s "
                    "peer_quality=%s e2ee=%s stats=%s", m.pre_answer_frames, m.out_frames, m.first_in_ms,
                    m.subscribed_ms, m.key_resends, m.peer_muted, m.peer_quality, ",".join(m.e2ee) or "-",
                    ",".join(f"{k}={v}" for k, v in sorted(m.stats.items())) or "-")

    async def verify_room(self) -> None:
        """Pre-handoff room check: exact {owner, bot}, room policy, and no pending invites in every room."""
        await self._matrix.verify_room_for_handoff(self._peer)

    async def hangup(self) -> None:
        self._end("ended", "local hangup")
        with contextlib.suppress(Exception):
            await self._log_media()  # before the room goes: stats need the live tracks
        keys = self._matrix.media_keys
        if keys is not None and hasattr(keys, "log_diagnostics"):
            keys.log_diagnostics(trigger="call_end")
        tasks = [task for task in (self._worker, self._monitor, self._reader, self._resender) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        room, self._room = self._room, None
        source, self._source = self._source, None
        if room is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(room.disconnect(), 5)
        if source is not None:
            with contextlib.suppress(Exception):
                await source.aclose()
            await asyncio.sleep(0.1)
        if self._announced and self._member is not None:
            self._announced = False
            with contextlib.suppress(Exception):
                await self._matrix.member_event(self._peer.room_id, self._member.event_type, self._own_member_id, "leave")
        self._matrix.end_media()


@dataclass(frozen=True)
class RingGate:
    """The one-shot ring approval of a bot-first call: ``claim`` before the first Matrix write (raises when no
    window is open), ``finish`` with the ring outcome exactly once after a claim."""

    claim: Callable[[], None]
    finish: Callable[[str], None]


class RingingMatrixCall(MatrixCall):
    """A bot-first call (G3). The bot joins and sends one ring that mentions exactly the pinned owner, through
    the reviewed one-shot ring path (``ring_once``). It waits for the pinned device's answer, then takes the
    phone-first path from membership verification onwards: SFU token, media keys, pinned microphone,
    ``answered``. A decline, timeout, refusal or failure ends the call before any SFU contact, and the ring
    path leaves. After an answer the call owns the live membership and ``hangup`` leaves it."""

    KEY_RESEND_S = (2.0, 6.0, 12.0, 20.0)  # the phone's NSE may consume the first to-device copy (G3 retry)
    SUBSCRIBE_WAIT_S = 5.0

    def __init__(self, matrix: MatrixSignaling, peer: Recipient, gate: RingGate) -> None:
        from ..ring_once import RING_LIFETIME_MS, WATCH_GRACE_S

        self._gate = gate
        self._claimed = self._finished = False
        self._port: CallRingPort | None = None
        self.ring_outcome = ""
        self._ring_window_s = RING_LIFETIME_MS / 1000 + WATCH_GRACE_S + MEDIA_SETUP_BUDGET_S
        super().__init__(matrix, peer)
        self._created = time.time()
        # The controller waits for "answered" until this bound; it is tightened once the ring is sent and
        # never extended: a slow preflight fails before the claim instead (``_claim``).
        self.answer_deadline = self._created + RING_PREFLIGHT_BUDGET_S + self._ring_window_s

    def _sent(self) -> None:
        self.answer_deadline = min(self.answer_deadline or 0.0, time.time() + self._ring_window_s)
        self.emit("ringing")

    def _claim(self) -> None:
        if time.time() > self._created + RING_PREFLIGHT_BUDGET_S:
            # The phone must ring promptly after the claimed request, inside the bound the controller was given.
            raise SignalingError("ring preflight exceeded its time budget")
        self._gate.claim()
        self._claimed = True

    def _finish_ring(self, outcome: str) -> None:
        if self._claimed and not self._finished:
            self._gate.finish(outcome)
            self._finished = True
            self.ring_outcome = outcome

    async def _run(self) -> None:
        from ..ring_once import ring_once
        from .rtc_ring import CallRingPort, RingSignaling

        try:
            if not isinstance(self._matrix, RingSignaling):
                raise SignalingError("bot-first calls need the native ring signaling")
            port = self._port = CallRingPort(self._matrix, self._peer, claim=self._claim, on_sent=self._sent)
            self._stage = "ring"
            result = await ring_once(port, keep_on_answer=True)
            if result.outcome == "answered" and port.answer is not None:
                # No await between the answer and this: a hangup from here on leaves the kept membership.
                self._member, self._own_event_id, self._announced = port.answer, result.membership_id, True
            self._finish_ring(result.outcome)
            if self._member is None:
                logger.info("rtc_client actor=bot stage=ring outcome=%s reason=%s", result.outcome,
                            result.reason or "-")
                kind = result.outcome if result.outcome in ("declined", "missed") else "failed"
                self._end(kind, f"ring {result.outcome}")
                return
            await self._bind_member_device(self._member)  # first verified owner device to join wins
            self._monitor = asyncio.create_task(self._watch_matrix(self._member, port.since),
                                                name="matrixrtc-membership")
            self._stage = "matrix_membership"
            await self._matrix.verify_room(self._peer)
            await self._matrix.verify_membership(self._peer.room_id, self._member, own_event_id=self._own_event_id)
            if not self.ended:
                await self._connect(self._member)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, SignalingError) else type(exc).__name__
            logger.info("rtc_client actor=bot stage=%s outcome=error reason=%s", self._stage, reason)
            self._end("failed", "MatrixRTC setup failed")
        finally:
            try:  # a claimed ring always gets an outcome, including on cancellation; restart recovery covers a crash
                self._finish_ring("failed")
            except Exception as exc:
                logger.info("rtc_client actor=bot stage=ring_outcome outcome=error class=%s", type(exc).__name__)

    async def hangup(self) -> None:
        await super().hangup()
        port = self._port
        if port is not None and port.join_attempted and not port.left and self._member is None:
            # Never answered (after an answer the call owns the leave, written above), and the ring path's own
            # leave failed or was cancelled: one more attempt, so no membership lingers.
            with contextlib.suppress(Exception):
                await port.leave()


class AnsweringMatrixCall(MatrixCall):
    """An owner-started (inbound) call: the owner's call membership is already live and was verified by the
    inbound watcher, so there is nothing to wait for. The call goes straight to room and membership verification,
    media setup and controller authorization (the caller check by default, or a direct core grant when
    ``auth.skip_for_owner_calls`` is enabled and no prior ring, rendezvous, or ``auth_failed`` call is awaiting
    a verified pass); no private context is opened before the grant."""

    SUBSCRIBE_WAIT_S = 0.0

    def __init__(self, matrix: MatrixSignaling, peer: Recipient, pre_accepted_member: Membership) -> None:
        self._pre_accepted = pre_accepted_member
        super().__init__(matrix, peer)
        self.answer_deadline = time.time() + MEDIA_SETUP_BUDGET_S + RING_PREFLIGHT_BUDGET_S

    async def _wait_for_member(self) -> tuple[Membership, str]:
        await self._matrix.verify_room(self._peer)
        since, _ = await self._matrix.sync(self._peer.room_id)
        self.emit("ringing")
        return self._pre_accepted, since


@dataclass(frozen=True)
class CallContext:
    """What the controller knows about the one call it is about to place (set just before ``place_call``)."""

    call_id: str
    direction: str = "rendezvous"
    target_room_id: str | None = None
    member: Membership | None = None


class MatrixRTCTransport:
    is_loopback = False

    def __init__(self, matrix: MatrixSignaling, recipients: Iterable[Recipient], *,
                 ring_gate: RingGate | None = None,
                 ring_gate_factory: Callable[[str], RingGate] | None = None,
                 allowed_rooms: Iterable[str] | None = None,
                 disabled_rooms: Iterable[str] | None = None,
                 auto_rooms: bool = False) -> None:
        self._matrix = matrix
        self._peers: dict[str, Recipient] = {}
        self._call: MatrixCall | None = None
        self._ring_gate = ring_gate
        self._ring_gate_factory = ring_gate_factory
        self._allowed_rooms: frozenset[str] | None = frozenset(allowed_rooms) if allowed_rooms is not None else None
        self._disabled_rooms: frozenset[str] = frozenset(disabled_rooms) if disabled_rooms is not None else frozenset()
        self._auto_rooms = bool(auto_rooms)
        self._context: CallContext | None = None
        if ring_gate is not None and ring_gate_factory is not None:
            raise SignalingError("a transport has one kind of ring gate")
        for peer in recipients:
            if peer.matrix_user_id == matrix.bot_id or peer.matrix_user_id in self._peers:
                raise SignalingError("each RTC recipient must be a unique non-bot Matrix account")
            self._peers[peer.matrix_user_id] = peer
        if ring_gate is not None or ring_gate_factory is not None:
            from .rtc_ring import RingSignaling

            if not isinstance(matrix, RingSignaling) or len(self._peers) != 1:
                raise SignalingError("bot-first calls need the native ring signaling and one pinned recipient")

    def expect_call(self, context: CallContext) -> None:
        """Name the direction, call id and (inbound) verified member of the next ``place_call``; used once."""
        self._context = context

    async def place_call(self, user_id: str) -> CallHandle:
        if self._call is not None:
            if not self._call.ended:
                raise SignalingError("an RTC rendezvous is already active")
            await self._call.hangup()
        if user_id not in self._peers:
            raise SignalingError("RTC callee is not configured")
        peer = self._peers[user_id]
        context, self._context = self._context, None
        if context is None:
            self._call = (RingingMatrixCall(self._matrix, peer, self._ring_gate) if self._ring_gate is not None
                          else MatrixCall(self._matrix, peer))
            return self._call
        if context.target_room_id is not None:
            if self._allowed_rooms is not None:
                if context.target_room_id not in self._allowed_rooms:
                    is_assigned = (hasattr(self._matrix, "is_listed_room")
                                   and self._matrix.is_listed_room(context.target_room_id))
                    if not (self._auto_rooms and context.direction == "inbound"
                            and context.target_room_id not in self._disabled_rooms
                            and not is_assigned
                            and isinstance(context.target_room_id, str)
                            and _ROOM.fullmatch(context.target_room_id) is not None):
                        raise SignalingError("the call's room is not an allowed room")
            elif context.target_room_id != peer.room_id:
                raise SignalingError("the call's room is not the recipient's room")
            peer = replace(peer, room_id=context.target_room_id)
        if context.direction == "ring":
            if self._ring_gate_factory is None:
                raise SignalingError("this transport cannot ring")
            self._call = RingingMatrixCall(self._matrix, peer, self._ring_gate_factory(context.call_id))
        elif context.direction == "inbound":
            if context.member is None:
                raise SignalingError("an inbound call needs the verified owner membership")
            self._call = AnsweringMatrixCall(self._matrix, peer, context.member)
        elif context.direction == "rendezvous":
            self._call = MatrixCall(self._matrix, peer)
        else:
            raise SignalingError("unknown call direction")
        return self._call

    async def close(self) -> None:
        if self._call is not None:
            await self._call.hangup()
        await self._matrix.close()
