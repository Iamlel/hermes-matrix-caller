"""Production controller entrypoint for the Hermes default profile. Portable: no lab module is imported.

The gateway-side plugin (``plugin.py``) only writes durable call requests into its profile's plugin-data store.
This module is the separate controller process that serves them, bound to exactly that same profile:

* One profile home, resolved the way Hermes resolves it (an explicit ``HERMES_HOME`` must agree), gives the call
  store (the plugin's own data directory, which must lie inside that home), the owner bridge
  (``HermesGatewayBridge`` refuses a discovered gateway of any other profile) and the RTC room assignment
  (``rtc.assignment_file``). Calls therefore continue the conversation that requested them, in that profile.
* Every claimed call is re-checked against its trusted conversation origin before it is dialed
  (``ProfileCallController``): an interactive call needs its origin session on an allowed platform and the
  default recipient; a scheduled call needs the cron-route origin, and ``ScheduledCalls.dial_gate`` then
  re-checks the approved route as before.
* Only the existing enrolled owner, the owner's existing pinned device and the existing two-member native room
  are used. Nothing here creates rooms, devices, tokens or approvals while running.
* The RTC bot uses its own device session record and Olm store next to the room assignment, never the text
  gateway's device or store. The controller never reads the profile ``.env`` or the text gateway's access token:
  the text gateway's nonsecret settings (``TEXT_ENV_KEYS``) come only from the controller's own explicit
  environment, and its ``MATRIX_DEVICE_ID`` must be a well-formed device ID different from the RTC device. One
  exclusive lock per plugin data directory and one per RTC device keep a single writer for each.
* Bot-first ringing (``run --ring-first``) is only for an installed owner bundle and consumes that bundle's
  one-shot ring approval through the store (``RingGate``). Restart recovery (``CallController.start``) fails a
  claimed but unfinished ring closed, so it can never be claimed again.

Approvals are only ever opened by the explicit operator subcommands ``authorize-owner-call`` and
``authorize-ring`` (each needs ``--owner-approved``), never by ``run``, ``check`` or anything implicit.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import re
import signal
import stat
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import ConfigError, EligibleRoom, Recipient, Settings, load_settings
from .controller import CallController
from .eligible import auto_eligible_room, enabled_room_ids, find_room, policy_fingerprint
from .native_rtc import NativeRoom
from .origin import DM_PREFIX, OriginError, origin_room
from .owner_trust import RoomAssignmentV2, load_assignment
from .scheduled_calls import CRON_PLATFORM
from .speech.acks import RENDER_PHRASES, AckPackError, load_ack_pack, load_greeting_pack, render_ack_clips
from .speech.fallback import (
    ELEVENLABS_KEY_ENV,
    SecretGetter,
    SpeechKeyError,
    build_cloud_synthesizer,
    build_stt_factory,
    build_synthesizer,
    hermes_secret_getter,
    resolve_elevenlabs_key,
    valid_voice_id,
)
from .store import TERMINAL_STATES, CallRecord, CallStore, Origin, TrialApprovalError
from .verifier import CallerVerifier, load_verifier

logger = logging.getLogger(__name__)

__all__ = ["InboundWatcher", "ProfileBinding", "ProfileCallController", "ServicePlan", "call_ring_gate",
           "read_session_id", "bind_profile", "build_parser", "build_service_realtime", "build_service_stt_factory",
           "build_service_synthesizer",
           "auth_rule_lookup", "build_transport", "check_text_separation", "elevenlabs_key_loader", "exclusive_lock",
           "load_profile_settings", "main",
           "native_bot", "origin_refusal", "plan_service", "read_text_settings", "render_service_acks",
           "resolve_acks_dir", "resolve_home", "ring_gate", "run_service", "speech_paths"]

PLUGIN_NAME = "matrix-caller"
#: The text gateway's nonsecret settings this controller needs, only to prove it stays separate from them. They are
#: copied by the operator into the controller's own environment; the controller never reads the profile ``.env``
#: and never reads or compares the text gateway's access token.
TEXT_DEVICE_ENV = "MATRIX_DEVICE_ID"
TYPED_ROOMS_ENV = "MATRIX_ALLOWED_ROOMS"
MEDIA_ROOMS_ENV = "MATRIX_CALL_MEDIA_ROOMS"
ALLOWED_USERS_ENV = "MATRIX_ALLOWED_USERS"
E2EE_ENV = "MATRIX_E2EE_MODE"
TEXT_ENV_KEYS = (TEXT_DEVICE_ENV, TYPED_ROOMS_ENV, MEDIA_ROOMS_ENV, ALLOWED_USERS_ENV, E2EE_ENV)
#: A Matrix device ID as recipients accept it (``config._DEVICE``); anything else is refused, never normalised.
_TEXT_DEVICE = re.compile(r"[A-Za-z0-9._-]{1,128}", re.ASCII)
#: The RTC bot's own device session record, next to the room assignment (as the reviewed lab layout).
BOT_RECORD = "bot.json"
CONTROLLER_LOCK = "controller.lock"
SPEECH_DIRS = ("prompt_pack_dir", "vosk_model_dir", "espeak_root")
_MAX_FILE = 1 << 20
_MAX_SESSIONS_FILE = 64 << 20


# ── private files and locks ─────────────────────────────────────────────────────────────────────────


def _read_owned(path: Path, label: str, *, private: bool) -> bytes:
    """Bytes of a regular file owned by this user, opened without following a symlink. ``private`` needs mode
    0600; otherwise the file must at least not be group/other writable. Errors name ``label`` only."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise ConfigError(f"{label} is missing or is a symlink") from None
    try:
        info = os.fstat(fd)
        mode = stat.S_IMODE(info.st_mode)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or (mode != 0o600 if private else mode & 0o022)):
            wanted = "mode 0600" if private else "not group/other writable"
            raise ConfigError(f"{label} must be a regular file owned by this user ({wanted})")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            data = handle.read(_MAX_FILE + 1)
    finally:
        os.close(fd)
    if len(data) > _MAX_FILE:
        raise ConfigError(f"{label} is implausibly large")
    return data


@contextlib.contextmanager
def exclusive_lock(path: Path, what: str) -> Iterator[None]:
    """Non-blocking exclusive ``flock`` held for the block; a second holder is refused, never waited for."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError:
        raise ConfigError(f"the {what} lock cannot be opened") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigError(f"another process already holds the {what} lock") from None
        yield
    finally:
        os.close(fd)


# ── profile binding (the default-profile conversation origin) ──────────────────────────────────────


def resolve_home(environ: Mapping[str, str], *, hermes_home: Callable[[], Any] | None = None) -> Path:
    """The profile home exactly as Hermes resolves it. An explicit ``HERMES_HOME`` that names anything else is a
    split binding (store of one profile, gateway of another) and is refused."""
    if hermes_home is None:
        from hermes_constants import get_hermes_home as hermes_home
    try:
        home = Path(hermes_home())
    except Exception:
        raise ConfigError("the Hermes profile home could not be resolved") from None
    if not home.is_absolute() or not home.is_dir():
        raise ConfigError("the Hermes profile home must be an existing absolute directory")
    explicit = environ.get("HERMES_HOME")
    if explicit and Path(explicit).resolve() != home.resolve():
        raise ConfigError("HERMES_HOME does not name the profile Hermes resolves; refusing a split binding")
    return home.resolve()


@dataclass(frozen=True)
class ProfileBinding:
    home: Path
    data_dir: Path

    @property
    def store_path(self) -> Path:
        return self.data_dir / "calls.db"  # the plugin's own ``_data_dir() / "calls.db"``

    @property
    def lock_path(self) -> Path:
        return self.data_dir / CONTROLLER_LOCK


def bind_profile(environ: Mapping[str, str], *, hermes_home: Callable[[], Any] | None = None,
                 data_dir: Callable[[], Any] | None = None) -> ProfileBinding:
    """Bind the controller to the same store the profile's plugin writes. The data directory comes from the
    plugin's own resolver (so the two can never drift apart) and must lie inside the resolved home."""
    home = resolve_home(environ, hermes_home=hermes_home)
    if data_dir is None:
        from .plugin import _data_dir as data_dir
    try:
        directory = Path(data_dir())
    except Exception:
        raise ConfigError("the plugin data directory could not be resolved") from None
    if not directory.is_absolute() or not directory.resolve().is_relative_to(home):
        raise ConfigError("the plugin's call store is outside the bound profile home")
    return ProfileBinding(home, directory.resolve())


def load_profile_settings(*, config_loader: Callable[[], Any] | None = None) -> Settings:
    """The profile's ``plugins.entries.matrix-caller.settings``; the plugin gate must be enabled there."""
    if config_loader is None:
        from hermes_cli.config import load_config_readonly as config_loader
    try:
        config = config_loader()
    except Exception:
        raise ConfigError("the profile configuration could not be read") from None
    plugins = config.get("plugins") if isinstance(config, Mapping) else None
    enabled = plugins.get("enabled") if isinstance(plugins, Mapping) else None
    if not isinstance(enabled, (list, tuple)) or PLUGIN_NAME not in enabled:
        raise ConfigError("the profile must enable the matrix-caller policy gate")
    try:
        raw = plugins["entries"][PLUGIN_NAME]["settings"]
    except (KeyError, TypeError):
        raise ConfigError("the profile has no matrix-caller settings") from None
    return load_settings(raw)


def read_text_settings(environ: Mapping[str, str]) -> dict[str, str]:
    """The text gateway's nonsecret room/user/device settings from the controller's own explicit environment.

    Only the five ``TEXT_ENV_KEYS`` are looked up (never enumerated, never the access token), and no file is read:
    the operator gives the controller exactly these values (see README, "Controller environment")."""
    return {key: value for key in TEXT_ENV_KEYS if isinstance(value := environ.get(key), str) and value}


# ── existing owner, pinned device, existing room; separation from the text gateway ────────────────


def _names(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def check_text_separation(peer: Recipient, text_env: Mapping[str, str], *, exact_owner: bool,
                          same_dm: bool = False, eligible_rooms: Collection[str] = ()) -> None:
    """The call room is the media room and never a typed chat room; text is E2EE-required; the enrolled owner is
    the text gateway's allowed user (the only one when ``exact_owner``).

    ``same_dm`` (eligible-room mode) is the deliberate exception: the call happens in the very DM the owner types
    in, so the call room(s) must BE among the typed rooms and no separate media room is configured. Everything else
    (a non-empty typed list, required E2EE, the owner as allowed user) still applies."""
    typed = _names(text_env.get(TYPED_ROOMS_ENV))
    if not typed:
        raise ConfigError("the text gateway must be pinned to its typed room before calls are served")
    if same_dm:
        required_rooms = tuple(eligible_rooms) if eligible_rooms else (peer.room_id,)
        if any(room_id not in typed for room_id in required_rooms):
            raise ConfigError("the eligible call room must be one of the text gateway's typed rooms")
    else:
        if peer.room_id in typed:
            raise ConfigError("the call room must be the media room, never a typed chat room")
        media = _names(text_env.get(MEDIA_ROOMS_ENV))
        if media and peer.room_id not in media:
            raise ConfigError("the call room is not the configured call media room")
    if text_env.get(E2EE_ENV) != "required":
        raise ConfigError("encrypted text (MATRIX_E2EE_MODE=required) must be configured before calls")
    users = _names(text_env.get(ALLOWED_USERS_ENV))
    if peer.matrix_user_id not in users or (exact_owner and users != [peer.matrix_user_id]):
        raise ConfigError("the enrolled owner must be the text gateway's allowed Matrix user")


def native_bot(home: Path, settings: Settings, peer: Recipient,
               text_env: Mapping[str, str], *,
               eligible_rooms: Collection[str] = ()) -> tuple[NativeRoom | RoomAssignmentV2, dict[str, str], Path]:
    """The existing room assignment, the RTC bot's own device session record and its Olm store directory.

    Fails closed unless the enrolled owner, pinned device and room(s) match the assignment, the record's device is
    the assignment's bot device, and the text gateway's ``MATRIX_DEVICE_ID`` is a well-formed device ID that differs
    from it. The text gateway's token is never looked up: ``run`` later proves with ``whoami`` that the RTC token
    belongs to exactly the assignment's bot device, so a distinct device also means a distinct session."""
    profile = settings.rtc
    if profile is None:
        raise ConfigError("native calling needs the profile's rtc section; there is no default")
    path = profile.assignment_path(home)
    if not path.resolve().is_relative_to(home):
        raise ConfigError("the room assignment resolves outside the profile home")
    _read_owned(path, "the room assignment", private=False)
    assignment: NativeRoom | RoomAssignmentV2
    try:
        loaded = load_assignment(path, profile)
        assignment = NativeRoom.read(path, profile) if loaded.version == 1 else loaded
    except (OSError, ValueError, TypeError):
        raise ConfigError("the room assignment is invalid") from None
    if isinstance(assignment, RoomAssignmentV2):
        # Version 2/3: the owner is identified by the master key; no device is pinned for the owner.
        if (peer.room_id not in assignment.room_ids or not peer.owner_master_key or peer.device_id
                or peer.owner_master_key != assignment.owner_master_key
                or peer.matrix_user_id != assignment.owner_user_id
                or (eligible_rooms and not set(eligible_rooms) <= set(assignment.room_ids))):
            raise ConfigError("the enrolled owner, master key and room do not match the existing room assignment")
    elif (peer.owner_master_key or peer.room_id != assignment.room_id
            or assignment.devices.get(peer.matrix_user_id) != peer.device_id
            or (eligible_rooms and not set(eligible_rooms) <= {assignment.room_id})):
        raise ConfigError("the enrolled owner, pinned device and room do not match the existing room assignment")
    try:
        record = json.loads(_read_owned(path.with_name(BOT_RECORD), "the RTC bot session record", private=True))
    except ValueError:
        raise ConfigError("the RTC bot session record is not valid JSON") from None
    values = [record.get(key) if isinstance(record, dict) else None for key in ("mxid", "device", "token")]
    if not all(isinstance(value, str) and value for value in values):
        raise ConfigError("the RTC bot session record is incomplete")
    bot, device, token = values
    if isinstance(assignment, RoomAssignmentV2):
        if bot == peer.matrix_user_id or bot != assignment.bot_user_id or device != assignment.bot_device_id:
            raise ConfigError("the RTC bot device does not match the room assignment")
    elif bot == peer.matrix_user_id or assignment.devices.get(bot) != device:
        raise ConfigError("the RTC bot device does not match the room assignment")
    text_device = text_env.get(TEXT_DEVICE_ENV)
    if not isinstance(text_device, str) or not text_device:
        raise ConfigError("cannot prove the RTC device is separate from the text gateway device: set "
                          "MATRIX_DEVICE_ID in the controller environment")
    if not _TEXT_DEVICE.fullmatch(text_device):
        raise ConfigError("cannot prove the RTC device is separate from the text gateway device: "
                          "MATRIX_DEVICE_ID is not a Matrix device ID")
    if text_device == device:
        raise ConfigError("the RTC bot must use its own device session, never the text gateway's")
    return assignment, {"mxid": bot, "device": device, "token": token}, path.parent / "crypto" / f"bot-{device}"


def speech_paths(home: Path, settings: Settings) -> Mapping[str, Path]:
    """Local speech runtime directories inside the profile home, plus speech provider validation."""
    provider = settings.speech.get("provider", "local")
    if provider not in ("local", "elevenlabs"):
        raise ConfigError("speech.provider must be 'local' or 'elevenlabs'")
    stt_provider = settings.speech.get("stt_provider", "local")
    if stt_provider not in ("local", "elevenlabs"):
        raise ConfigError("speech.stt_provider must be 'local' or 'elevenlabs'")
    if provider == "elevenlabs" and not valid_voice_id(settings.speech.get("voice_id", "")):
        raise ConfigError("speech.voice_id must be a plain ElevenLabs voice id")
    if settings.speech.get("realtime", "off") not in ("off", "on"):
        raise ConfigError("speech.realtime must be 'off' or 'on'")
    paths: dict[str, Path] = {}
    for key in SPEECH_DIRS:
        value = settings.speech.get(key, "")
        path = (home / value).resolve() if isinstance(value, str) and value and not value.startswith("/") else None
        if path is None or not path.is_relative_to(home) or path == home or not path.is_dir():
            raise ConfigError(f"speech.{key} must name an existing directory inside the profile home")
        paths[key] = path
    return MappingProxyType(paths)


def resolve_acks_dir(home: Path, settings: Settings) -> Path:
    """Resolve ``settings.acks.dir`` strictly inside ``home`` (no absolute paths, traversal, or symlinks)."""
    rel = settings.acks.dir
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "~")) or ".." in Path(rel).parts:
        raise ConfigError("speech.acks.dir must be a relative directory path inside the profile home")
    home_resolved = home.resolve()
    cur = home_resolved
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ConfigError("speech.acks.dir must not be or traverse a symlink")
    resolved = (home_resolved / rel).resolve()
    if not resolved.is_relative_to(home_resolved) or resolved == home_resolved:
        raise ConfigError("speech.acks.dir must stay inside the profile home")
    return resolved


@dataclass(frozen=True)
class ServicePlan:
    """Everything the controller needs, validated offline (no network, no store writes)."""

    binding: ProfileBinding
    settings: Settings
    peer: Recipient
    assignment: NativeRoom | RoomAssignmentV2
    record: Mapping[str, str] = field(repr=False)
    crypto_dir: Path
    verifier: CallerVerifier
    speech: Mapping[str, Path]
    ring_first: bool = False
    #: Same-DM mode: the primary enabled eligible room matching ``peer.room_id`` (``None`` in legacy mode).
    eligible: EligibleRoom | None = None
    #: Same-DM mode: all enabled eligible rooms (empty in legacy mode).
    eligible_rooms: tuple[EligibleRoom, ...] = ()
    speech_provider: str = "local"
    speech_stt_provider: str = "local"
    speech_voice_id: str = ""
    speech_language_code: str = ""
    speech_key_status: str = ""
    #: Where the ElevenLabs key was found (``hermes_secret`` or ``controller_env``); never the key.
    speech_key_source: str = ""
    #: Resolves the key again when a cloud adapter is built (``None`` for local speech). Never in ``repr``.
    speech_key_loader: Callable[[], str] | None = field(default=None, repr=False, compare=False)
    #: Opt-in streaming post-auth speech (``speech.realtime: "on"``); default off keeps the legacy path.
    speech_realtime: bool = False

    @property
    def durable_ring(self) -> bool:
        """Durable (non-trial) ring and/or inbound serving, from ``settings.ring``."""
        return self.eligible is not None and (self.settings.ring.enabled or self.settings.ring.inbound)

    @property
    def device_lock(self) -> Path:
        return self.crypto_dir.parent / f"{self.crypto_dir.name}.lock"


_HERMES_GETTER: Any = object()  # sentinel: detect Hermes's get_secret only when cloud speech is configured


def elevenlabs_key_loader(environ: Mapping[str, str], *,
                          secret_getter: SecretGetter | None | Any = _HERMES_GETTER) -> Callable[[], tuple[str, str]]:
    """A resolver for the opt-in ElevenLabs key (see ``resolve_elevenlabs_key``). When Hermes is present, only its
    public ``get_secret`` is asked and ``environ`` is never read; only when Hermes is genuinely absent is
    ``ELEVENLABS_API_KEY`` (and nothing else) taken from ``environ``. No file is ever read."""
    getter = hermes_secret_getter() if secret_getter is _HERMES_GETTER else secret_getter
    if getter is not None:
        return lambda: resolve_elevenlabs_key(environ={}, secret_getter=getter)
    value = environ.get(ELEVENLABS_KEY_ENV)
    scoped = {ELEVENLABS_KEY_ENV: value} if isinstance(value, str) else {}
    return lambda: resolve_elevenlabs_key(environ=scoped, secret_getter=None)


async def render_service_acks(
    home: Path,
    settings: Settings,
    environ: Mapping[str, str],
    *,
    local_only: bool = False,
    force: bool = False,
    secret_getter: SecretGetter | None | Any = _HERMES_GETTER,
    cloud_factory: Callable[[str, str], Any] | None = None,
    local_factory: Callable[[Path], Any] | None = None,
    failures_out: list[tuple[str, str]] | None = None,
) -> list[tuple[str, float]]:
    """Render fixed local acknowledgement, greeting, and hold clips to ``speech.acks.dir``.

    By default (``force=False``) only missing clips are rendered; ``force=True`` re-renders all clips.
    Uses ElevenLabs (``speech.voice_id``, the same streaming TTS client and secret route the controller
    already uses) only when ``speech.provider`` is ``elevenlabs`` and a key is available, falling back to
    local eSpeak otherwise; ``local_only=True`` (``--local``) forces eSpeak without looking up any secret."""
    acks_dir = resolve_acks_dir(home, settings)
    synth: Any = None
    if not local_only and settings.speech.get("provider", "local") == "elevenlabs":
        voice_id = settings.speech.get("voice_id", "")
        if voice_id:
            if not valid_voice_id(voice_id):
                raise ConfigError("speech.voice_id must be a plain ElevenLabs voice id")
            resolve_key = elevenlabs_key_loader(environ, secret_getter=secret_getter)
            try:
                key, _source = resolve_key()
            except SpeechKeyError as exc:
                logger.info("rtc_speech stage=render_acks outcome=local_fallback reason=%s", exc.reason)
            else:
                if cloud_factory is not None:
                    synth = cloud_factory(key, voice_id)
                else:
                    from .speech.elevenlabs import ElevenLabsStreamTTS

                    synth = ElevenLabsStreamTTS(key, voice_id)
    if synth is None:
        espeak_val = settings.speech.get("espeak_root", "")
        home_resolved = home.resolve()
        espeak_path = (
            (home_resolved / espeak_val).resolve()
            if isinstance(espeak_val, str) and espeak_val and not espeak_val.startswith("/")
            else None
        )
        if (espeak_path is None or not espeak_path.is_relative_to(home_resolved)
                or espeak_path == home_resolved or not espeak_path.is_dir()):
            raise ConfigError("speech.espeak_root must name an existing directory inside the profile home")
        if local_factory is not None:
            synth = local_factory(espeak_path)
        else:
            from .speech.espeak_local import EspeakLocal

            synth = EspeakLocal(espeak_path)
    try:
        return await render_ack_clips(
            acks_dir, synth, phrases=RENDER_PHRASES, force=force, failures_out=failures_out
        )
    except AckPackError as exc:
        raise ConfigError(str(exc)) from None


def auth_rule_lookup(environ: Mapping[str, str], *,
                     secret_getter: SecretGetter | None | Any = _HERMES_GETTER) -> Callable[[str], str | None]:
    """The resolver for the private caller-check rule named by ``auth.rule_env``, handed to ``load_verifier``.

    Same route as the ElevenLabs key (``hermes_secret_getter``), probed lazily on the first lookup so that demo mode
    and ``auth.verifier: none`` never touch Hermes or any secret. When Hermes is present, only its public
    ``get_secret`` is asked and ``environ`` is never read: a refusal, a broken helper, a scoped miss or an empty value
    makes the verifier refuse to start. Only when Hermes is genuinely absent (``hermes_secret_getter()`` is ``None``,
    or a standalone caller passes ``secret_getter=None`` explicitly) is the one requested name read from ``environ``,
    the controller's explicitly supplied environment. No file is ever read and nothing here logs the value."""

    def lookup(name: str) -> str | None:
        getter = hermes_secret_getter() if secret_getter is _HERMES_GETTER else secret_getter
        if getter is not None:
            return getter(name)
        value = environ.get(name)
        return value if isinstance(value, str) else None

    return lookup


def plan_service(binding: ProfileBinding, settings: Settings, environ: Mapping[str, str],
                 text_env: Mapping[str, str], *, ring_first: bool = False,
                 secret_getter: SecretGetter | None | Any = _HERMES_GETTER) -> ServicePlan:
    """Validate the whole production configuration without touching the network or the call store.

    ``environ`` is the controller's own explicit environment; ``text_env`` its ``read_text_settings``. Secrets (the
    caller-check rule and the optional ElevenLabs key) come through Hermes's ``get_secret`` when Hermes is present
    and from ``environ`` only when it is genuinely absent; ``secret_getter`` overrides that probe for both."""
    if settings.transport != "matrixrtc":
        raise ConfigError("the production controller only drives real MatrixRTC calls")
    peers = list(settings.recipients.values())
    if len(peers) != 1 or peers[0].name != settings.default_recipient:
        raise ConfigError("the production controller serves exactly one enrolled owner, the default recipient")
    peer = peers[0]
    if peer.rtc_mode != "native" or not (peer.device_id or peer.owner_master_key) or not peer.room_id:
        raise ConfigError("the enrolled owner needs a pinned native device or master key and an existing call room")
    if ring_first and settings.owner_trial_id is None:
        raise ConfigError("bot-first ringing needs an installed owner bundle and its one-shot ring approval")
    eligible: EligibleRoom | None = None
    eligible_rooms: tuple[EligibleRoom, ...] = ()
    enabled_ids: tuple[str, ...] = ()
    if settings.eligible_rooms:
        enabled = [room for room in settings.eligible_rooms if room.enabled]
        if not enabled:
            raise ConfigError("at least one eligible room must be enabled")
        if ring_first or settings.owner_trial_id is not None:
            raise ConfigError("an owner bundle and --ring-first are not used with eligible rooms")
        enabled_ids = tuple(room.room_id for room in enabled)
        if peer.room_id not in enabled_ids:
            raise ConfigError("the enrolled owner's room must be an enabled eligible room")
        eligible = next(room for room in enabled if room.room_id == peer.room_id)
        eligible_rooms = tuple(enabled)
    elif settings.ring.enabled or settings.ring.inbound:
        raise ConfigError("ring settings need an enabled eligible room")
    if settings.auto_rooms and not eligible_rooms:
        raise ConfigError("auto_rooms needs at least one enabled eligible room")
    check_text_separation(peer, text_env, exact_owner=ring_first or settings.owner_trial_id is not None,
                          same_dm=eligible is not None, eligible_rooms=enabled_ids)
    assignment, record, crypto_dir = native_bot(binding.home, settings, peer, text_env, eligible_rooms=enabled_ids)
    if settings.auto_rooms and not (isinstance(assignment, RoomAssignmentV2) and assignment.auto_rooms):
        raise ConfigError("auto_rooms needs a version 4 room assignment with auto_rooms: true")
    speech = speech_paths(binding.home, settings)
    speech_provider = settings.speech.get("provider", "local")
    speech_stt_provider = settings.speech.get("stt_provider", "local")
    speech_voice_id = settings.speech.get("voice_id", "") if speech_provider == "elevenlabs" else ""
    speech_language_code = settings.speech.get("language_code", "") if speech_stt_provider == "elevenlabs" else ""
    speech_key_status = speech_key_source = ""
    key_loader: Callable[[], str] | None = None
    if speech_provider == "elevenlabs" or speech_stt_provider == "elevenlabs":
        resolve = elevenlabs_key_loader(environ, secret_getter=secret_getter)
        try:
            _, speech_key_source = resolve()
            speech_key_status = "ok"
        except SpeechKeyError as exc:
            speech_key_status = f"local_fallback:{exc.reason}"

        def load_key() -> str:  # resolved again each time a cloud adapter is built
            return resolve()[0]

        key_loader = load_key
    verifier = load_verifier(settings, auth_rule_lookup(environ, secret_getter=secret_getter))
    if getattr(verifier, "name", "none") == "none" or getattr(verifier, "demo", True) is not False:
        raise ConfigError("real calls need a configured, non-demonstration caller verifier")
    if eligible_rooms:
        assigned = set(assignment.room_ids) if isinstance(assignment, RoomAssignmentV2) else {assignment.room_id}
        if not set(enabled_ids) <= assigned:
            raise ConfigError("the room assignment does not cover all enabled eligible rooms")
    return ServicePlan(binding, settings, peer, assignment, MappingProxyType(record), crypto_dir, verifier, speech,
                       ring_first, eligible, eligible_rooms=eligible_rooms, speech_provider=speech_provider,
                       speech_stt_provider=speech_stt_provider, speech_voice_id=speech_voice_id,
                       speech_language_code=speech_language_code, speech_key_status=speech_key_status,
                       speech_key_source=speech_key_source, speech_key_loader=key_loader,
                       speech_realtime=settings.speech.get("realtime", "off") == "on")



# ── one-shot ring approval and the origin-bound controller ────────────────────────────────────────


def ring_gate(store: CallStore, trial_id: str | None, *, clock: Callable[[], float] = time.time) -> Any:
    """The bundle's persistent one-shot ring approval as a ``RingGate``: ``claim`` consumes it (raising when none
    is open, expired or already used) and ``finish`` records the outcome once. A claim left without an outcome by
    a crash is failed closed by ``CallStore.recover_after_restart``."""
    from .transport.matrixrtc import RingGate

    if not isinstance(trial_id, str) or not trial_id:
        raise ConfigError("a ring gate needs the installed owner bundle")
    return RingGate(claim=lambda: store.claim_ring(trial_id, now=clock()),
                    finish=lambda outcome: store.finish_ring(trial_id, outcome, now=clock()))


def call_ring_gate(store: CallStore, call_id: str, *, clock: Callable[[], float] = time.time) -> Any:
    """One call's durable ring request as a ``RingGate``: ``claim`` consumes it (``ring_expired`` when past its TTL
    or already used) before the first Matrix write; ``finish`` records the outcome once."""
    from .transport.matrixrtc import RingGate

    return RingGate(claim=lambda: store.claim_call_ring(call_id, now=clock()),
                    finish=lambda outcome: store.finish_call_ring(call_id, outcome, now=clock()))


def origin_refusal(rec: CallRecord, settings: Settings,
                   assignment_room: str | Collection[str] | None = None, *,
                   assignment_auto_rooms: bool | None = None) -> str | None:
    """Why a claimed call may not be dialed from its recorded origin, or ``None``."""
    origin = rec.origin
    if not origin.session_id:
        return "origin_missing"
    if settings.eligible_rooms:
        return _eligible_refusal(rec, settings, assignment_room, assignment_auto_rooms=assignment_auto_rooms)
    if rec.cron_execution_id is not None or rec.cron_job_id is not None:
        if origin.platform != CRON_PLATFORM or not rec.cron_job_id or not rec.cron_execution_id:
            return "origin_mismatch"
        return None  # the approved route is re-checked by ScheduledCalls.dial_gate
    if origin.platform == CRON_PLATFORM or origin.platform not in settings.allowed_origin_platforms:
        return "origin_platform_not_allowed"
    if rec.recipient != settings.default_recipient:
        return "origin_recipient_mismatch"
    return None


def _eligible_refusal(rec: CallRecord, settings: Settings,
                      assignment_room: str | Collection[str] | None, *,
                      assignment_auto_rooms: bool | None = None) -> str | None:
    """Same-DM mode: the stored binding must still match an enabled room, an assigned room, and the
    current room policy. A row written before the binding existed (null columns) is never dialed.

    When ``settings.auto_rooms`` is true, owner-initiated ``inbound`` calls may also attach to an unlisted
    Matrix DM room (context scope stays ``origin_room``). Scheduled calls, bot-first ``ring`` calls, and
    ``rendezvous`` calls remain strictly limited to ``eligible_rooms``."""
    origin = rec.origin
    scheduled = rec.cron_execution_id is not None or rec.cron_job_id is not None
    if scheduled:
        if origin.platform != CRON_PLATFORM or not rec.cron_job_id or not rec.cron_execution_id:
            return "origin_mismatch"
    elif origin.platform not in settings.allowed_origin_platforms or origin.platform == CRON_PLATFORM:
        return "origin_platform_not_allowed"
    if rec.recipient != settings.default_recipient:
        return "origin_recipient_mismatch"
    if rec.direction not in ("rendezvous", "ring", "inbound") or (scheduled and rec.direction != "ring"):
        return "origin_direction_invalid"
    if rec.direction == "ring" and not settings.ring.enabled:
        return "ring_disabled"
    if rec.direction == "inbound" and not settings.ring.inbound:
        return "inbound_disabled"
    if not rec.target_room_id or not rec.origin_room_id or not rec.room_policy_fingerprint:
        return "room_binding_missing"
    enabled = enabled_room_ids(settings)
    configured = {room.room_id for room in settings.eligible_rooms}
    if isinstance(assignment_room, str):
        allowed_assigned = {assignment_room} if assignment_room else set()
    elif assignment_room is not None:
        allowed_assigned = {room_id for room_id in assignment_room if isinstance(room_id, str) and room_id}
    else:
        allowed_assigned = set()
    if (settings.auto_rooms and rec.direction == "inbound" and not scheduled
            and rec.target_room_id not in configured
            and rec.target_room_id not in allowed_assigned):
        try:
            room = auto_eligible_room(rec.target_room_id)
            parsed = origin_room(origin.route_key, "matrix", [rec.target_room_id])
        except OriginError:
            return "origin_room_invalid"
        if (not allowed_assigned or assignment_auto_rooms is False
                or not (parsed == rec.origin_room_id == rec.target_room_id)):
            return "origin_room_mismatch"
        recipient = settings.recipients.get(rec.recipient)
        if recipient is None or recipient.room_id not in enabled:
            return "origin_room_disabled"
        if rec.room_policy_fingerprint != policy_fingerprint(settings, room, recipient):
            return "room_policy_drift"
        return None
    try:
        # The route key is re-parsed, never trusted from a stored room column alone.
        parsed = origin_room(origin.route_key, "matrix", enabled)
    except OriginError:
        return "origin_room_invalid"
    if not allowed_assigned or not (parsed == rec.origin_room_id == rec.target_room_id) or parsed not in allowed_assigned:
        return "origin_room_mismatch"
    room, recipient = find_room(settings, parsed), settings.recipients.get(rec.recipient)
    if room is None or recipient is None or recipient.room_id not in enabled:
        return "origin_room_disabled"
    if rec.room_policy_fingerprint != policy_fingerprint(settings, room, recipient):
        return "room_policy_drift"
    return None


def read_session_id(home: Path, route_key: str) -> str | None:
    """The DM's current session id from ``<home>/sessions/sessions.json`` (Hermes' routing-index mirror: a mapping
    of session key to an entry with ``session_id``). Read-only; ``None`` on anything missing or malformed."""
    path = home / "sessions" / "sessions.json"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or (stat.S_IMODE(info.st_mode) & 0o022) or info.st_size > _MAX_SESSIONS_FILE):
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(_MAX_SESSIONS_FILE + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(raw) > _MAX_SESSIONS_FILE:
        return None
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return None
        entry = data.get(route_key)
        if not isinstance(entry, dict) or entry.get("session_key", route_key) != route_key:
            return None
        session_id = entry.get("session_id")
    except (ValueError, TypeError):
        return None
    return session_id if isinstance(session_id, str) and 0 < len(session_id) <= 256 else None


_AUTO_SKIP_SIGNALS = {
    "call room must contain exactly the two approved accounts": "room_members",
    "pending_invite_or_extra_member": "room_pending_invite",
    "RTC requires a non-federating invite-only room with the mode's room encryption": "room_policy",
    "no_verified_owner_device": "device_untrusted",
    "native recipient does not match the broker assignment": "recipient_mismatch",
    "native focus is not the single configured classic focus": "focus_mismatch",
    "native member replaced or an unexpected membership exists": "membership_invalid",
    "native room state unavailable": "room_state_unavailable",
    "Matrix request failed": "matrix_request_failed",
    "invalid Matrix response": "matrix_request_failed",
    "wrong native room": "room_invalid",
}
_AUTO_SKIP_TRIAL = frozenset({
    "inbound_session_unavailable",
    "inbound_session_revoked",
    "inbound_not_bound",
    "ring_live_call",
})


_MAX_AUTO_CANDIDATES_PER_POLL = 8
_AUTO_CANDIDATE_TIMEOUT_S = 6.0


def _auto_skip_reason(exc: Exception) -> str:
    """Map an auto-room candidate refusal to a fixed, metadata-only reason code (no room names, IDs, or users)."""
    if isinstance(exc, TrialApprovalError):
        code = str(exc)
        return code if code in _AUTO_SKIP_TRIAL else "inbound_refused"
    if isinstance(exc, OriginError):
        return "room_invalid"
    if isinstance(exc, TimeoutError):
        return "room_state_timeout"
    return _AUTO_SKIP_SIGNALS.get(str(exc), "room_not_qualified")


class InboundWatcher:
    """The owner starts the room call in an opted-in DM: watch enabled room(s) for a fresh, cross-signed owner join
    while the bot is idle (no live bot membership), then record an ``inbound`` call.

    Nothing is opened before the call is granted: the DM's current session id is only read (never written) from
    ``sessions.json`` and goes into the call record; by default the call then runs the configured verifier before
    any context is attached (when ``auth.skip_for_owner_calls`` is enabled and no prior ring, rendezvous, or
    ``auth_failed`` call is awaiting a verified pass, the controller skips the spoken verifier and mints the
    grant directly). Every failure here is closed and silent toward the owner."""

    def __init__(self, *, signaling: Any, store: CallStore, settings: Settings, peer: Recipient,
                 room: EligibleRoom | None = None, rooms: Collection[EligibleRoom] = (),
                 home: Path, clock: Callable[[], float] = time.time) -> None:
        watched = tuple(rooms) if rooms else ((room,) if room is not None else ())
        if not watched:
            raise ValueError("InboundWatcher requires at least one eligible room")
        self.signaling, self.store, self.settings, self.peer = signaling, store, settings, peer
        self.rooms: tuple[EligibleRoom, ...] = watched
        self.room: EligibleRoom = room if room is not None else watched[0]
        self.home, self.clock = home, clock
        self.route_key = DM_PREFIX + self.room.room_id
        self.since: str | None = None
        self.armed_ms = 0

    def reset(self) -> None:
        """Forget the sync position (after any call): events from before now never count as an owner call."""
        self.since = None

    def _peer_for(self, room: EligibleRoom) -> Recipient:
        return self.peer if room.room_id == self.peer.room_id else replace(self.peer, room_id=room.room_id)

    async def _poll_auto(self) -> tuple[CallRecord, Any] | None:
        from .transport.rtc_signaling import SignalingError, now_ms, room_changed

        room_ids = [r.room_id for r in self.rooms]
        listed_ids = set(room_ids)
        excluded_auto_ids = {r.room_id for r in self.settings.eligible_rooms if not r.enabled}
        assignment = getattr(self.signaling, "assignment", None)
        if assignment is not None and hasattr(assignment, "room_ids"):
            excluded_auto_ids |= set(assignment.room_ids) - listed_ids
        if self.since is None:
            for watched_room in self.rooms:
                await self.signaling.verify_room(self._peer_for(watched_room))
            self.since, _ = await self.signaling.sync_all_rooms(room_ids)
            self.armed_ms = now_ms()
            return None
        self.since, by_room = await self.signaling.sync_all_rooms(room_ids, self.since)
        users = {self.signaling.bot_id, self.peer.matrix_user_id}
        member_types = self._member_types()

        # Listed rooms keep the exact strict behavior: any bad listed room refuses and re-arms.
        matched_listed: list[tuple[EligibleRoom, Any]] = []
        for watched_room in self.rooms:
            events = by_room.get(watched_room.room_id, [])
            if any(room_changed(event, users) for event in events):
                raise SignalingError("room changed")
            if any(event.get("type") in member_types and event.get("sender") == self.signaling.bot_id
                   and event.get("content") for event in events):
                raise SignalingError("bot membership is live")
            room_peer = self._peer_for(watched_room)
            room_joins = {}
            for event in events:
                member = self.signaling.parse_join(event, room_peer, self.signaling.sfu, armed_ms=self.armed_ms,
                                                   now_ms=now_ms())
                if member is not None:
                    room_joins[member.event_id] = member
            for member in room_joins.values():
                matched_listed.append((watched_room, member))

        # Unlisted candidate rooms are checked independently: a non-qualifying room is skipped without
        # blocking other rooms or resetting the sync cursor. Disabled eligible rooms and non-enabled
        # room.json entries are never admitted as auto rooms.
        qualified_auto: list[tuple[EligibleRoom, Any]] = []
        checked_auto = 0
        for cand_id, events in by_room.items():
            if cand_id in listed_ids or not events:
                continue
            if (cand_id in excluded_auto_ids
                    or (hasattr(self.signaling, "is_listed_room") and self.signaling.is_listed_room(cand_id))):
                if any(event.get("type") in member_types and event.get("sender") == self.peer.matrix_user_id
                       and event.get("content") for event in events):
                    logger.info("matrix-caller: auto room candidate skipped (reason=room_disabled)")
                continue
            if not any(event.get("type") in member_types and event.get("sender") == self.peer.matrix_user_id
                       and event.get("content") for event in events):
                continue
            if checked_auto >= _MAX_AUTO_CANDIDATES_PER_POLL:
                logger.info("matrix-caller: auto room candidate skipped (reason=candidate_limit)")
                break
            checked_auto += 1
            try:
                if any(room_changed(event, users, reject_invites=True) for event in events):
                    logger.info("matrix-caller: auto room candidate skipped (reason=room_changed)")
                    continue
                if any(event.get("type") in member_types and event.get("sender") == self.signaling.bot_id
                       and event.get("content") for event in events):
                    logger.info("matrix-caller: auto room candidate skipped (reason=bot_membership_live)")
                    continue
                cand_room = auto_eligible_room(cand_id)
                cand_peer = self._peer_for(cand_room)
                room_joins = {}
                for event in events:
                    member = self.signaling.parse_join(event, cand_peer, self.signaling.sfu, armed_ms=self.armed_ms,
                                                       now_ms=now_ms())
                    if member is not None:
                        room_joins[member.event_id] = member
                if not room_joins:
                    logger.debug("matrix-caller: auto room candidate skipped (reason=join_not_valid)")
                    continue
                if len(room_joins) != 1:
                    logger.info("matrix-caller: auto room candidate skipped (reason=ambiguous_owner_join)")
                    continue
                (member,) = room_joins.values()
                async with asyncio.timeout(_AUTO_CANDIDATE_TIMEOUT_S):
                    await self.signaling.verify_room(cand_peer)
                    await self.signaling.verify_membership(cand_id, member)
                qualified_auto.append((cand_room, member))
            except Exception as exc:
                logger.info("matrix-caller: auto room candidate skipped (reason=%s)", _auto_skip_reason(exc))

        total = len(matched_listed) + len(qualified_auto)
        if total == 0:
            return None
        if total != 1:
            raise SignalingError("ambiguous owner join")
        if matched_listed:
            (target_room, member), = matched_listed
            target_peer = self._peer_for(target_room)
            await self.signaling.verify_room(target_peer)
            await self.signaling.verify_membership(target_room.room_id, member)
            return self._record(member, target_room)
        (target_room, member), = qualified_auto
        try:
            return self._record(member, target_room)
        except TrialApprovalError as exc:
            logger.info("matrix-caller: auto room candidate skipped (reason=%s)", _auto_skip_reason(exc))
            return None

    async def poll(self) -> tuple[CallRecord, Any] | None:
        from .transport.rtc_signaling import SignalingError, now_ms, room_changed

        try:
            if self.settings.auto_rooms:
                return await self._poll_auto()
            if len(self.rooms) == 1:
                only = self.rooms[0]
                peer = self._peer_for(only)
                if self.since is None:
                    await self.signaling.verify_room(peer)
                    self.since, _ = await self.signaling.sync(only.room_id)
                    self.armed_ms = now_ms()
                    return None
                self.since, events = await self.signaling.sync(only.room_id, self.since)
                users = {self.signaling.bot_id, self.peer.matrix_user_id}
                if any(room_changed(event, users) for event in events):
                    raise SignalingError("room changed")
                joins = {}
                for event in events:
                    member = self.signaling.parse_join(event, peer, self.signaling.sfu, armed_ms=self.armed_ms,
                                                       now_ms=now_ms())
                    if member is not None:
                        joins[member.event_id] = member
                if any(event.get("type") in self._member_types() and event.get("sender") == self.signaling.bot_id
                       and event.get("content") for event in events):
                    raise SignalingError("bot membership is live")
                if not joins:
                    return None
                if len(joins) != 1:
                    raise SignalingError("ambiguous owner join")
                (member,) = joins.values()
                await self.signaling.verify_room(peer)
                await self.signaling.verify_membership(only.room_id, member)  # exactly the owner's membership
                return self._record(member, only)

            room_ids = [r.room_id for r in self.rooms]
            if self.since is None:
                for watched_room in self.rooms:
                    await self.signaling.verify_room(self._peer_for(watched_room))
                self.since, _ = await self.signaling.sync_rooms(room_ids)
                self.armed_ms = now_ms()
                return None
            self.since, by_room = await self.signaling.sync_rooms(room_ids, self.since)
            users = {self.signaling.bot_id, self.peer.matrix_user_id}
            matched: list[tuple[EligibleRoom, Any]] = []
            for watched_room in self.rooms:
                events = by_room.get(watched_room.room_id, [])
                if any(room_changed(event, users) for event in events):
                    raise SignalingError("room changed")
                if any(event.get("type") in self._member_types() and event.get("sender") == self.signaling.bot_id
                       and event.get("content") for event in events):
                    raise SignalingError("bot membership is live")
                room_peer = self._peer_for(watched_room)
                room_joins = {}
                for event in events:
                    member = self.signaling.parse_join(event, room_peer, self.signaling.sfu, armed_ms=self.armed_ms,
                                                       now_ms=now_ms())
                    if member is not None:
                        room_joins[member.event_id] = member
                for member in room_joins.values():
                    matched.append((watched_room, member))
            if not matched:
                return None
            if len(matched) != 1:
                raise SignalingError("ambiguous owner join")
            (target_room, member), = matched
            target_peer = self._peer_for(target_room)
            await self.signaling.verify_room(target_peer)
            await self.signaling.verify_membership(target_room.room_id, member)
            return self._record(member, target_room)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, (SignalingError, TrialApprovalError)) else type(exc).__name__
            logger.info("matrix-caller: inbound watch refused (%s)", reason)
            self.since = None  # re-arm from a fresh position; a bad batch never leaves a half-trusted state
            return None

    @staticmethod
    def _member_types() -> tuple[str, ...]:
        from .native_rtc import MEMBER_EVENTS

        return MEMBER_EVENTS

    def _record(self, member: Any, room: EligibleRoom | None = None) -> tuple[CallRecord, Any]:
        target = self.room if room is None else room
        route_key = DM_PREFIX + target.room_id
        session_id = read_session_id(self.home, route_key)
        if session_id is None:
            raise TrialApprovalError("inbound_session_unavailable")
        if self.store.aliases_revoked(session_id):
            raise TrialApprovalError("inbound_session_revoked")
        rec = self.store.create_inbound_call(
            Origin(session_id, route_key, "matrix"), recipient=self.settings.default_recipient,
            target_room_id=target.room_id, origin_room_id=target.room_id,
            room_policy_fingerprint=policy_fingerprint(self.settings, target, self.peer),
            now=self.clock(), ring_settings=self.settings.ring)
        return rec, member


class ProfileCallController(CallController):
    """``CallController`` with the origin re-check before dialing and metadata-only ring outcome logging. A
    handle without ``answer_deadline`` or ``ring_outcome`` (phone-first ``MatrixCall``) works unchanged.

    In eligible-room mode it also tells the transport each call's direction (``ring``, ``rendezvous`` or
    ``inbound``) and serves the inbound watcher whenever it is idle."""

    assignment_room: str | Collection[str] | None = None
    assignment_auto_rooms: bool | None = None
    inbound: InboundWatcher | None = None

    def __init__(self, *args: Any, assignment_room: str | Collection[str] | None = None,
                 assignment_auto_rooms: bool | None = None,
                 inbound: InboundWatcher | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.assignment_room = assignment_room
        self.assignment_auto_rooms = assignment_auto_rooms
        self.inbound = inbound
        self._inbound_members: dict[str, Any] = {}

    async def _run_call(self, rec: CallRecord) -> None:
        refusal = origin_refusal(rec, self.settings, self.assignment_room,
                                 assignment_auto_rooms=self.assignment_auto_rooms)
        if refusal is not None:
            logger.warning("matrix-caller: call %s not dialed (%s)", rec.call_id, refusal)
            self._finish(rec.call_id, "failed", detail=f"origin refused: {refusal}")
            return
        expect = getattr(self.transport, "expect_call", None)
        if self.settings.eligible_rooms and expect is not None:
            from .transport.matrixrtc import CallContext

            expect(CallContext(rec.call_id, rec.direction, rec.target_room_id,
                               self._inbound_members.pop(rec.call_id, None)))
        try:
            await super()._run_call(rec)
        finally:
            if expect is not None:
                expect(None)
            live = self._live.get(rec.call_id)
            outcome = getattr(live.handle, "ring_outcome", "") if live is not None else ""
            if isinstance(outcome, str) and outcome:
                logger.info("matrix-caller: call %s ring_outcome=%s", rec.call_id, outcome)

    async def run_once(self) -> str | None:
        done = await super().run_once()
        if self.inbound is None:
            return done
        if done is not None:
            self.inbound.reset()
            return done
        found = await self.inbound.poll()
        if found is None:
            return None
        rec, member = found
        self._inbound_members[rec.call_id] = member
        try:
            await self._run_call(rec)
        except Exception:
            logger.error("matrix-caller: call %s failed inside controller", rec.call_id)
            self._finish(rec.call_id, "failed", detail="controller error")
        finally:
            self.active_grant = None
            self._live.pop(rec.call_id, None)
            self._inbound_members.pop(rec.call_id, None)
            self.inbound.reset()
        await self._scheduled_notices()
        return rec.call_id


async def build_transport(plan: ServicePlan, store: CallStore) -> tuple[Any, Any]:
    """The RTC signaling on the bot's own device and Olm store, and the transport. Bot-first swaps only the
    signaling class (wider sync filter) and adds the store-backed gate; it never adds a second client or store.
    Nothing is contacted here."""
    from .transport.matrixrtc import MatrixRTCTransport
    from .transport.rtc_native import NativeSignaling
    from .transport.rtc_native_crypto import NativeCryptoDevice
    from .transport.rtc_ring import RingSignaling

    profile = plan.settings.rtc
    assert profile is not None  # plan_service refused this
    crypto = NativeCryptoDevice(dict(plan.record), plan.crypto_dir, profile=profile, cross_signed_self=True)
    allowed = tuple(room.room_id for room in plan.eligible_rooms) if plan.eligible_rooms else None
    disabled = tuple(room.room_id for room in plan.settings.eligible_rooms if not room.enabled)
    signaling = RingSignaling if plan.ring_first or plan.eligible is not None else NativeSignaling
    matrix = signaling(profile.origin, plan.record["token"], profile.sfu_url, plan.record["mxid"], plan.assignment,
                       crypto=crypto, auto_rooms=plan.settings.auto_rooms, enabled_rooms=allowed)
    try:
        gate = ring_gate(store, plan.settings.owner_trial_id) if plan.ring_first else None
        factory = (lambda call_id: call_ring_gate(store, call_id)) if plan.eligible is not None else None
        transport = MatrixRTCTransport(matrix, [plan.peer], ring_gate=gate, ring_gate_factory=factory,
                                       allowed_rooms=allowed, disabled_rooms=disabled,
                                       auto_rooms=plan.settings.auto_rooms)
    except BaseException:
        await matrix.close()
        raise
    return matrix, transport


def _no_key() -> str:
    raise SpeechKeyError("key_missing")


def build_service_synthesizer(plan: ServicePlan, local_synth: Any) -> Any:
    """Select local or ElevenLabs-with-local-fallback TTS for ``plan`` without touching the network."""
    return build_synthesizer(
        local_synth,
        provider=plan.speech_provider,
        voice_id=plan.speech_voice_id,
        key_loader=plan.speech_key_loader or _no_key,
    )


def build_service_stt_factory(plan: ServicePlan, local_factory: Callable[[], Any]) -> Callable[[], Any]:
    """Select local or ElevenLabs-with-local-fallback post-auth STT for ``plan`` without touching the network."""
    return build_stt_factory(
        local_factory,
        stt_provider=plan.speech_stt_provider,
        key_loader=plan.speech_key_loader or _no_key,
        language_code=plan.speech_language_code or None,
        vad_silence_threshold_secs=plan.settings.turns.vad_silence_threshold_secs,
    )


def build_service_realtime(plan: ServicePlan, local_synth: Any, local_stt_factory: Callable[[], Any],
                           info: Any) -> tuple[Any, Any, Callable[[], Any]] | None:
    """Opt-in streaming speech for ``plan``: ``(scope, synthesizer, stt_factory)``, or ``None`` when
    ``speech.realtime`` is off (then nothing from ``realtime`` is imported). Contacts nothing.

    Same providers and keys as the legacy path, no new vendor: ElevenLabs stream-input (when configured, with
    local eSpeak as the before-first-audio fallback) or local eSpeak alone, both sentence-pipelined; a cloud
    recognizer gets the non-blocking bounded feed inside the existing local-fallback wrapper."""
    if not plan.speech_realtime:
        return None
    from .realtime import DecoupledRecognizer, RealtimeScope, StreamingSynthesizer

    scope = RealtimeScope()
    cloud = (build_cloud_synthesizer(voice_id=plan.speech_voice_id, key_loader=plan.speech_key_loader or _no_key)
             if plan.speech_provider == "elevenlabs" else None)
    synth = (StreamingSynthesizer(cloud, scope=scope, fallback=local_synth, info=info) if cloud is not None
             else StreamingSynthesizer(local_synth, scope=scope, info=info))
    stt_factory = build_stt_factory(
        local_stt_factory, stt_provider=plan.speech_stt_provider, key_loader=plan.speech_key_loader or _no_key,
        language_code=plan.speech_language_code or None,
        vad_silence_threshold_secs=plan.settings.turns.vad_silence_threshold_secs,
        wrap_primary=lambda primary: DecoupledRecognizer(primary, scope=scope))
    return scope, synth, stt_factory


async def run_service(plan: ServicePlan, store: CallStore) -> None:
    from .bridge import HermesGatewayBridge
    from .policy import InfoPolicy, default_redactor
    from .speech.base import PromptPack
    from .speech.espeak_local import EspeakLocal
    from .speech.vosk_local import VoskConversation, VoskDigitRecognizer, load_model

    redactor = default_redactor()
    if redactor is None:
        raise ConfigError("Hermes host redaction is unavailable; refusing unscrubbed speech")

    settings = plan.settings
    info = InfoPolicy(redactor=redactor, blocked_terms=settings.blocked_terms)
    local_synth = EspeakLocal(plan.speech["espeak_root"])
    synth = build_service_synthesizer(plan, local_synth)
    prompts = PromptPack.load(plan.speech["prompt_pack_dir"])
    model = load_model(plan.speech["vosk_model_dir"])
    stt_factory = build_service_stt_factory(plan, lambda: VoskConversation(model))
    realtime = build_service_realtime(plan, local_synth, lambda: VoskConversation(model), info)
    scope = None
    if realtime is not None:
        scope, synth, stt_factory = realtime
    acks = None
    if settings.acks.enabled:
        try:
            acks_dir = resolve_acks_dir(plan.binding.home, settings)
        except ConfigError:
            logger.warning("rtc_turns ack=disabled reason=bad_dir")
        else:
            acks = load_ack_pack(acks_dir)
    greetings = None
    if settings.greetings.enabled:
        try:
            greetings_dir = resolve_acks_dir(plan.binding.home, settings)
        except ConfigError:
            logger.warning("rtc_turns greeting=disabled reason=bad_dir")
        else:
            greetings = load_greeting_pack(greetings_dir)
    allow_oh = getattr(plan.verifier, "allow_oh", False) is True
    matrix, transport = await build_transport(plan, store)
    try:
        # whoami must return the assignment's RTC bot device: the token cannot be the text gateway's session.
        await matrix.verify_account()
        watcher = (InboundWatcher(signaling=matrix, store=store, settings=settings, peer=plan.peer,
                                  room=plan.eligible, rooms=plan.eligible_rooms, home=plan.binding.home)
                   if plan.eligible is not None and settings.ring.inbound else None)
        assigned_rooms = ((plan.assignment.room_ids if isinstance(plan.assignment, RoomAssignmentV2)
                           else plan.assignment.room_id) if plan.eligible is not None else None)
        assigned_auto = bool(isinstance(plan.assignment, RoomAssignmentV2) and plan.assignment.auto_rooms)
        controller = ProfileCallController(
            assignment_room=assigned_rooms, assignment_auto_rooms=assigned_auto, inbound=watcher,
            store=store, settings=settings, verifier=plan.verifier, transport=transport, prompts=prompts,
            digit_recognizer_factory=lambda: VoskDigitRecognizer(model, allow_oh=allow_oh),
            stt_factory=stt_factory, synth=synth, info=info,
            bridge=HermesGatewayBridge(home=plan.binding.home), realtime=scope, acks=acks, greetings=greetings)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(signum, stop.set)
        await controller.start()  # restart recovery first: no live state or claimed ring survives a restart
        logger.info("matrix-caller: controller ready (bot_first=%s, same_dm=%s, ring=%s, inbound=%s, auto_rooms=%s, "
                    "skip_for_owner_calls=%s, realtime=%s, acks=%s, greetings=%s)", plan.ring_first,
                    plan.eligible is not None, settings.ring.enabled, watcher is not None, settings.auto_rooms,
                    settings.skip_for_owner_calls, scope is not None, acks is not None, greetings is not None)
        await controller.serve_forever(stop)
    finally:
        await transport.close()


# ── command line ──────────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="matrix-caller-controller",
                                     description="matrix-caller controller for the Hermes default profile")
    actions = parser.add_subparsers(dest="action", required=True)
    for name, text in (("run", "serve queued calls for this profile"),
                       ("check", "offline configuration check; contacts nothing and writes nothing")):
        action = actions.add_parser(name, help=text)
        action.add_argument("--ring-first", action="store_true",
                            help="bot-first ringing; installed owner bundle only, consumes its one-shot ring approval")
    for name, text in (("authorize-owner-call", "open the bundle's one owner-call window"),
                       ("authorize-ring", "open the bundle's one-shot ring window")):
        action = actions.add_parser(name, help=text)
        action.add_argument("--owner-approved", action="store_true", required=True,
                            help="only after the owner's explicit approval for exactly this step")
    release = actions.add_parser("release-fence", help="operator override after checking the typed thread")
    release.add_argument("--session-id", required=True)
    render_acks = actions.add_parser("render-acks",
                                     help="render local acknowledgement, greeting, and hold clips once to speech.acks.dir")
    render_acks.add_argument("--local", action="store_true", help="force local eSpeak NG instead of ElevenLabs")
    render_acks.add_argument("--force", action="store_true", help="overwrite existing local WAV clip files")
    return parser


def _authorize(action: str, plan: ServicePlan, *, now: Callable[[], float] = time.time) -> float:
    trial = plan.settings.owner_trial_id
    if trial is None:
        raise ConfigError("there is no installed owner bundle to approve")
    store = CallStore(plan.binding.store_path)
    if action == "authorize-owner-call":
        return store.approve_owner_trial(trial, recipient=plan.settings.default_recipient, now=now)
    if action == "authorize-ring":
        return store.approve_ring(trial, now=now())
    raise ConfigError("unknown approval")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("livekit").disabled = True
    try:
        # Snapshot of the controller's own explicit environment, taken before any Hermes module is imported.
        environ = dict(os.environ)
        binding = bind_profile(environ)
        settings = load_profile_settings()
        if args.action == "release-fence":
            with exclusive_lock(binding.lock_path, "controller"):
                released = CallStore(binding.store_path).release_fence(session_id=args.session_id)
            print(f"Released {released} admission fence entries")
            return 0
        if args.action == "render-acks":
            failures: list[tuple[str, str]] = []
            results = asyncio.run(
                render_service_acks(
                    binding.home, settings, environ,
                    local_only=bool(args.local), force=bool(args.force),
                    failures_out=failures,
                )
            )
            for filename, duration_s in results:
                print(f"{filename} {duration_s:.2f}s")
            for filename, reason in failures:
                print(f"{filename} FAILED ({reason})")
            return 1 if failures else 0
        ring_first = bool(getattr(args, "ring_first", False)) or args.action == "authorize-ring"
        plan = plan_service(binding, settings, environ, read_text_settings(environ), ring_first=ring_first)
        if args.action == "check":
            if plan.speech_provider == "elevenlabs" or plan.speech_stt_provider == "elevenlabs":
                logger.info(
                    "rtc_speech stage=check provider=%s stt_provider=%s key_status=%s key_source=%s",
                    plan.speech_provider,
                    plan.speech_stt_provider,
                    plan.speech_key_status,
                    plan.speech_key_source or "-",
                )
            print("CONTROLLER_CHECK_OK (offline: configuration, files and separation only; nothing was contacted)")
            return 0
        if args.action in ("authorize-owner-call", "authorize-ring"):
            expiry = _authorize(args.action, plan)
            what = "One owner call request" if args.action == "authorize-owner-call" else "One bot-first ring"
            print(f"{what} is permitted until {datetime.fromtimestamp(expiry, UTC):%H:%M:%S} UTC.")
            return 0
        with exclusive_lock(binding.lock_path, "controller"), exclusive_lock(plan.device_lock, "RTC device"):
            asyncio.run(run_service(plan, CallStore(binding.store_path)))
        return 0
    except (ConfigError, TrialApprovalError) as exc:
        logger.error("matrix-caller controller refused: %s", exc)
        return 1
    except Exception as exc:
        logger.error("matrix-caller controller refused (%s)", type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
