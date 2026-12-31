"""Strict validation of ``plugins.entries.matrix-caller.settings``.

Only non-secret behavior lives in config.yaml. Core keeps the ``auth`` section as a raw mapping and reads only
``auth.verifier`` and ``auth.skip_for_owner_calls``; the optional verifier package parses the rest when
``matrix_caller.verifier.load_verifier`` selects it. A real challenge rule is the private secret named by ``auth.rule_env``, resolved by the controller
through Hermes's ``get_secret`` (its explicitly supplied environment only when Hermes is genuinely absent; see
``matrix_caller.service.auth_rule_lookup``); the gateway-side plugin never loads it. ``auth.rule`` is rejected outright so a rule cannot be
pasted into config.yaml by mistake.
"""

from __future__ import annotations

import copy
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .native_rtc import RtcProfile, RtcProfileError
from .origin import OriginError, check_unambiguous_rooms
from .owner_trust import MASTER_KEY_RE
from .policy import PolicyConfigError, VoicePolicy

logger = logging.getLogger(__name__)

__all__ = ["CORE_AUTH_KEYS", "VERIFIERS", "VERIFIER_AUTH_KEYS", "AckSettings", "ConfigError", "CronRoute",
           "EligibleRoom", "GreetingSettings", "HandoffSettings", "Limits", "QuietHours", "Recipient",
           "RingSettings", "Settings", "TurnSettings", "load_settings"]

TRANSPORTS = ("matrixrtc", "loopback")
#: ``auth.verifier`` values. "none" (the default) selects ``DenyVerifier``, which never grants.
VERIFIERS = ("none", "mental_math")
#: The ``auth`` keys read directly by core (valid with any verifier, including ``none``).
CORE_AUTH_KEYS: frozenset[str] = frozenset({"verifier", "skip_for_owner_calls"})
#: The ``auth`` keys each known verifier reads, kept here as plain data so core can reject typos (``verifer:``)
#: without importing the optional package. The verifier still validates the values of its own keys.
VERIFIER_AUTH_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({
    "none": frozenset(),
    "mental_math": frozenset({"mode", "rule_env", "inputs", "answer_digits", "max_attempts", "max_unparsed",
                              "challenge_ttl_s", "auth_deadline_s", "allow_oh"}),
})
_AUTH_KEYS = CORE_AUTH_KEYS.union(*VERIFIER_AUTH_KEYS.values())
_TOP_KEYS = {"recipients", "default_recipient", "allowed_origin_platforms", "auth", "voice_policy",
             "cron_routes", "limits", "transport", "speech", "owner_trial_id", "rtc", "eligible_rooms", "ring",
             "auto_rooms", "handoff"}
_MXID = re.compile(r"@[a-z0-9._=/+-]+:[a-z0-9.-]+(?::[0-9]{1,5})?", re.ASCII)
_ROOM = re.compile(r"![!-~]{1,254}", re.ASCII)
_DEVICE = re.compile(r"[A-Za-z0-9._-]{1,128}", re.ASCII)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Recipient:
    name: str
    matrix_user_id: str
    room_id: str = ""
    device_id: str = ""
    rtc_mode: str = "sticky"
    #: MSC4153 mode: the owner's cross-signing master key (43-char unpadded base64). Mutually exclusive with
    #: ``device_id``; every cross-signed owner device is then trusted instead of one pinned device.
    owner_master_key: str = ""


@dataclass(frozen=True)
class QuietHours:
    """Local wall-clock window ``[start, end)`` in an IANA timezone; may wrap past midnight."""

    start_minute: int
    end_minute: int
    timezone: str


@dataclass(frozen=True)
class CronRoute:
    """Operator-approved mapping from one Hermes cron job id to a pinned thread and enrolled recipient.

    Only ``call_enabled`` routes can ever place a call; legacy entries (``session_id``/``recipient`` only) parse
    but are refused by ``matrix_caller.scheduled_calls``. ``approval`` must equal the route fingerprint."""

    job_id: str
    session_id: str
    recipient: str
    call_enabled: bool = False
    route_key: str = ""
    approval: str = ""
    max_calls: int = 1
    window_s: float = 86400.0
    quiet_hours: QuietHours | None = None
    #: Ring the owner (bot-first) instead of waiting for them to start the room call. Needs ``eligible_rooms``.
    ring: bool = False


@dataclass(frozen=True)
class EligibleRoom:
    """One direct-message room where same-DM calling is allowed. The three ``require_*`` flags can only be true."""

    room_id: str
    enabled: bool = False
    participant_policy: str = "owner_and_bot"
    context_scope: str = "origin_room"
    require_e2ee: bool = True
    require_invite_only: bool = True
    require_non_federating: bool = True


@dataclass(frozen=True)
class RingSettings:
    """Durable bot-first ringing and owner-initiated (inbound) calls. Everything is off by default."""

    enabled: bool = False
    request_ttl_s: float = 90.0
    max_per_hour: int = 3
    max_per_day: int = 10
    decline_cooldown_s: float = 600.0
    inbound: bool = False


@dataclass(frozen=True)
class Limits:
    ring_timeout_s: float = 45.0
    max_call_s: float = 900.0
    dedupe_window_s: float = 120.0
    reply_timeout_s: float = 180.0
    max_scheduled_queue_depth: int = 3


@dataclass(frozen=True)
class TurnSettings:
    """Natural turn-taking, adaptive barge-in, and endpointing settings under ``speech.turns``."""

    barge_abs_min_rms: float = 700.0
    barge_floor_ratio: float = 2.5
    barge_floor_alpha: float = 0.02
    barge_min_speech_ms: int = 400
    barge_confirm_s: float = 1.2
    barge_min_words: int = 2
    vad_silence_threshold_secs: float = 0.8
    turn_grace_s: float = 0.7
    turn_grace_hesitant_s: float = 1.4
    turn_max_wait_s: float = 4.0


@dataclass(frozen=True)
class AckSettings:
    """Local spoken acknowledgement clip settings under ``speech.acks``."""

    enabled: bool = False
    dir: str = "speech/acks"
    delay_ms: int = 700
    min_gap_turns: int = 1


@dataclass(frozen=True)
class GreetingSettings:
    """Local instant greeting and hold clip settings under ``speech.greetings``."""

    enabled: bool = False


@dataclass(frozen=True)
class HandoffSettings:
    """Post-call briefing handoff settings under ``handoff``."""

    enabled: bool = False


@dataclass(frozen=True)
class Settings:
    recipients: Mapping[str, Recipient]
    default_recipient: str
    allowed_origin_platforms: tuple[str, ...]
    voice_policy: VoicePolicy
    blocked_terms: tuple[str, ...]
    cron_routes: Mapping[str, CronRoute]
    limits: Limits
    transport: str
    speech: Mapping[str, Any] = field(default_factory=dict)
    owner_trial_id: str | None = None
    #: Raw ``auth`` section (a read-only copy). Core reads only ``verifier`` and ``skip_for_owner_calls``;
    #: see ``matrix_caller.verifier``.
    auth_config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    #: Native room-state deployment profile, when configured.
    rtc: RtcProfile | None = None
    #: Same-DM calling: the DM rooms calls may attach to. Empty keeps the legacy dedicated-media-room behavior.
    eligible_rooms: tuple[EligibleRoom, ...] = ()
    ring: RingSettings = field(default_factory=RingSettings)
    #: Optional automatic call rooms: allow owner-initiated inbound calls in any unlisted room that passes the full
    #: 1:1 private Megolm checks live at call time. Cron routes and bot-first rings stay limited to ``eligible_rooms``.
    auto_rooms: bool = False
    #: Turn-taking and barge-in parameters parsed from ``speech.turns``.
    turns: TurnSettings = field(default_factory=TurnSettings)
    #: Spoken acknowledgement clip parameters parsed from ``speech.acks``.
    acks: AckSettings = field(default_factory=AckSettings)
    #: Instant greeting and hold clip parameters parsed from ``speech.greetings``.
    greetings: GreetingSettings = field(default_factory=GreetingSettings)
    #: Post-call briefing handoff parameters parsed from ``handoff``.
    handoff: HandoffSettings = field(default_factory=HandoffSettings)

    @property
    def skip_for_owner_calls(self) -> bool:
        """Whether owner-initiated ``inbound`` calls skip the spoken caller check (default ``False``)."""
        return isinstance(self.auth_config, Mapping) and self.auth_config.get("skip_for_owner_calls") is True


def _mapping(raw: Any, path: str) -> Mapping[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path} must be a mapping")
    return raw


def _number(raw: Mapping[str, Any], key: str, path: str, default: float, lo: float, hi: float) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ConfigError(f"{path}.{key} must be a number in [{lo}, {hi}]")
    return float(value)


def _only(raw: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(map(str, unknown))} (allowed: {sorted(allowed)})")


def _int(raw: Mapping[str, Any], key: str, path: str, default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}.{key} must be an integer")
    return int(value)


def _bool(raw: Mapping[str, Any], key: str, path: str, default: bool) -> bool:
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{path}.{key} must be true or false (not a string)")
    return value


def _bounded_int(raw: Mapping[str, Any], key: str, path: str, default: int, lo: int, hi: int) -> int:
    value = _int(raw, key, path, default)
    if not lo <= value <= hi:
        raise ConfigError(f"{path}.{key} must be an integer in [{lo}, {hi}]")
    return value


_HHMM = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])", re.ASCII)
_ROUTE_KEYS = {"session_id", "recipient", "call_enabled", "route_key", "approval", "max_calls", "window_s",
               "quiet_hours", "ring"}


def _quiet_hours(raw: Any, path: str) -> QuietHours | None:
    if raw is None:
        return None
    entry = _mapping(raw, path)
    _only(entry, {"start", "end", "timezone"}, path)
    minutes = []
    for key in ("start", "end"):
        value = entry.get(key)
        match = _HHMM.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            raise ConfigError(f"{path}.{key} must be HH:MM (24-hour)")
        minutes.append(int(match[1]) * 60 + int(match[2]))
    if minutes[0] == minutes[1]:
        raise ConfigError(f"{path} start and end must differ")
    zone = entry.get("timezone")
    if not isinstance(zone, str) or not zone:
        raise ConfigError(f"{path}.timezone must be an IANA timezone name")
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(zone)
    except Exception:
        raise ConfigError(f"{path}.timezone is not a known IANA timezone") from None
    return QuietHours(minutes[0], minutes[1], zone)


def _cron_route(job_id: str, entry: Mapping[str, Any], default: Any, recipients: Mapping[str, Recipient]) -> CronRoute:
    path = f"cron_routes.{job_id}"
    _only(entry, _ROUTE_KEYS, path)
    sid = entry.get("session_id")
    if not isinstance(sid, str) or not sid:
        raise ConfigError(f"{path}.session_id must name the approved thread's session id")
    rcpt = entry.get("recipient", default)
    if rcpt not in recipients:
        raise ConfigError(f"{path}.recipient must name an entry in recipients")
    enabled = _bool(entry, "call_enabled", path, False)
    route_key = entry.get("route_key", "")
    approval = entry.get("approval", "")
    if not isinstance(route_key, str) or not isinstance(approval, str):
        raise ConfigError(f"{path}.route_key and approval must be strings")
    if enabled:
        if not route_key:
            raise ConfigError(f"{path}.route_key must pin the logical originating thread for a calling route")
        if not job_id or job_id != job_id.strip():
            raise ConfigError(f"{path}: a calling route needs an exact job id without surrounding whitespace")
        if approval and not re.fullmatch(r"[0-9a-f]{64}", approval):
            raise ConfigError(f"{path}.approval must be the 64-hex route fingerprint")
    return CronRoute(
        job_id=job_id, session_id=sid, recipient=str(rcpt), call_enabled=enabled, route_key=route_key,
        approval=approval, max_calls=_bounded_int(entry, "max_calls", path, 1, 1, 24),
        window_s=_number(entry, "window_s", path, 86400, 60, 7 * 86400),
        quiet_hours=_quiet_hours(entry.get("quiet_hours"), f"{path}.quiet_hours"),
        ring=_bool(entry, "ring", path, False))


_ROOM_KEYS = {"room_id", "enabled", "participant_policy", "context_scope", "require_e2ee", "require_invite_only",
              "require_non_federating"}
_RING_KEYS = {"enabled", "request_ttl_s", "max_per_hour", "max_per_day", "decline_cooldown_s", "inbound"}


def _eligible_rooms(raw: Any) -> tuple[EligibleRoom, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError("eligible_rooms must be a list")
    rooms: list[EligibleRoom] = []
    for index, entry in enumerate(raw):
        path = f"eligible_rooms[{index}]"
        entry = _mapping(entry, path)
        _only(entry, _ROOM_KEYS, path)
        room_id = entry.get("room_id")
        if not isinstance(room_id, str) or not _ROOM.fullmatch(room_id):
            raise ConfigError(f"{path}.room_id must be an explicit Matrix room ID")
        if entry.get("participant_policy", "owner_and_bot") != "owner_and_bot":
            raise ConfigError(f"{path}.participant_policy must be owner_and_bot")
        if entry.get("context_scope", "origin_room") != "origin_room":
            raise ConfigError(f"{path}.context_scope must be origin_room")
        for flag in ("require_e2ee", "require_invite_only", "require_non_federating"):
            if entry.get(flag, True) is not True:
                raise ConfigError(f"{path}.{flag} must be true")
        rooms.append(EligibleRoom(room_id, _bool(entry, "enabled", path, False)))
    try:
        check_unambiguous_rooms([room.room_id for room in rooms])
    except OriginError as exc:
        raise ConfigError(f"eligible_rooms: {exc.code}") from None
    return tuple(rooms)


def _ring_settings(raw: Any) -> RingSettings:
    entry = _mapping(raw, "ring")
    _only(entry, _RING_KEYS, "ring")
    return RingSettings(
        enabled=_bool(entry, "enabled", "ring", False),
        request_ttl_s=_number(entry, "request_ttl_s", "ring", 90, 30, 120),
        max_per_hour=_bounded_int(entry, "max_per_hour", "ring", 3, 1, 6),
        max_per_day=_bounded_int(entry, "max_per_day", "ring", 10, 1, 24),
        decline_cooldown_s=_number(entry, "decline_cooldown_s", "ring", 600, 0, 86400),
        inbound=_bool(entry, "inbound", "ring", False))


_SPEECH_KEYS = {"provider", "stt_provider", "voice_id", "language_code", "prompt_pack_dir", "vosk_model_dir",
                "espeak_root", "realtime", "turns", "acks", "greetings"}
_TURN_KEYS = {
    "barge_abs_min_rms",
    "barge_floor_ratio",
    "barge_floor_alpha",
    "barge_min_speech_ms",
    "barge_confirm_s",
    "barge_min_words",
    "vad_silence_threshold_secs",
    "turn_grace_s",
    "turn_grace_hesitant_s",
    "turn_max_wait_s",
}
_ACK_KEYS = {"enabled", "dir", "delay_ms", "min_gap_turns"}
_GREETING_KEYS = {"enabled"}
_HANDOFF_KEYS = {"enabled"}


def _turn_settings(raw: Any) -> TurnSettings:
    entry = _mapping(raw, "speech.turns")
    _only(entry, _TURN_KEYS, "speech.turns")
    grace = _number(entry, "turn_grace_s", "speech.turns", 0.7, 0.0, 5.0)
    hesitant = _number(entry, "turn_grace_hesitant_s", "speech.turns", 1.4, 0.0, 10.0)
    max_wait = _number(entry, "turn_max_wait_s", "speech.turns", 4.0, 0.0, 20.0)
    if hesitant < grace:
        raise ConfigError("speech.turns.turn_grace_hesitant_s must be >= turn_grace_s")
    if max_wait < hesitant:
        raise ConfigError("speech.turns.turn_max_wait_s must be >= turn_grace_hesitant_s")
    return TurnSettings(
        barge_abs_min_rms=_number(entry, "barge_abs_min_rms", "speech.turns", 700.0, 50.0, 20000.0),
        barge_floor_ratio=_number(entry, "barge_floor_ratio", "speech.turns", 2.5, 1.1, 20.0),
        barge_floor_alpha=_number(entry, "barge_floor_alpha", "speech.turns", 0.02, 0.001, 0.5),
        barge_min_speech_ms=_bounded_int(entry, "barge_min_speech_ms", "speech.turns", 400, 40, 3000),
        barge_confirm_s=_number(entry, "barge_confirm_s", "speech.turns", 1.2, 0.1, 5.0),
        barge_min_words=_bounded_int(entry, "barge_min_words", "speech.turns", 2, 1, 10),
        vad_silence_threshold_secs=_number(entry, "vad_silence_threshold_secs", "speech.turns", 0.8, 0.3, 3.0),
        turn_grace_s=grace,
        turn_grace_hesitant_s=hesitant,
        turn_max_wait_s=max_wait,
    )


def _ack_settings(raw: Any) -> AckSettings:
    entry = _mapping(raw, "speech.acks")
    _only(entry, _ACK_KEYS, "speech.acks")
    enabled = _bool(entry, "enabled", "speech.acks", False)
    dir_val = entry.get("dir", "speech/acks")
    if (not isinstance(dir_val, str) or not dir_val or dir_val != dir_val.strip()
            or dir_val.startswith(("/", "~")) or "\\" in dir_val or "\x00" in dir_val
            or any(part in ("", ".", "..") for part in dir_val.split("/"))):
        raise ConfigError("speech.acks.dir must be a relative directory path inside the profile home")
    return AckSettings(
        enabled=enabled,
        dir=dir_val,
        delay_ms=_bounded_int(entry, "delay_ms", "speech.acks", 700, 200, 3000),
        min_gap_turns=_bounded_int(entry, "min_gap_turns", "speech.acks", 1, 0, 5),
    )


def _greeting_settings(raw: Any) -> GreetingSettings:
    entry = _mapping(raw, "speech.greetings")
    _only(entry, _GREETING_KEYS, "speech.greetings")
    return GreetingSettings(enabled=_bool(entry, "enabled", "speech.greetings", False))


def _handoff_settings(raw: Any) -> HandoffSettings:
    entry = _mapping(raw, "handoff")
    _only(entry, _HANDOFF_KEYS, "handoff")
    return HandoffSettings(enabled=_bool(entry, "enabled", "handoff", False))


def load_settings(raw: Mapping[str, Any]) -> Settings:
    raw = _mapping(raw, "settings")
    unknown = set(raw) - _TOP_KEYS
    if unknown:
        raise ConfigError(f"unknown settings keys: {sorted(unknown)}")

    transport = raw.get("transport", "matrixrtc")
    if transport not in TRANSPORTS:
        raise ConfigError(f"transport must be one of {TRANSPORTS}")
    recipients: dict[str, Recipient] = {}
    for name, entry in _mapping(raw.get("recipients"), "recipients").items():
        entry = _mapping(entry, f"recipients.{name}")
        _only(entry, {"matrix_user_id", "room_id", "device_id", "rtc_mode", "owner_master_key"}, f"recipients.{name}")
        user_id = entry.get("matrix_user_id", "")
        room_id = entry.get("room_id", "")
        device_id = entry.get("device_id", "")
        if not isinstance(user_id, str) or not _MXID.fullmatch(user_id):
            raise ConfigError(f"recipients.{name}.matrix_user_id must be a Matrix user ID")
        if (transport == "matrixrtc" or room_id) and (not isinstance(room_id, str) or not _ROOM.fullmatch(room_id)):
            raise ConfigError(f"recipients.{name}.room_id must be an explicit Matrix room ID")
        if not isinstance(device_id, str) or (device_id and not _DEVICE.fullmatch(device_id)):
            raise ConfigError(f"recipients.{name}.device_id must be a Matrix device ID when set")
        master_key = entry.get("owner_master_key", "")
        if not isinstance(master_key, str) or (master_key and not MASTER_KEY_RE.fullmatch(master_key)):
            raise ConfigError(f"recipients.{name}.owner_master_key must be a 43-character unpadded base64 key")
        if master_key and device_id:
            raise ConfigError(f"recipients.{name}: owner_master_key and device_id are mutually exclusive")
        rtc_mode = entry.get("rtc_mode", "sticky")
        if rtc_mode not in ("sticky", "native") or (
                rtc_mode == "native" and ((not device_id and not master_key) or transport != "matrixrtc")):
            raise ConfigError(f"recipients.{name} requires an explicit native Matrix device or sticky mode")
        if master_key and rtc_mode != "native":
            raise ConfigError(f"recipients.{name}: owner_master_key needs rtc_mode native")
        recipients[str(name)] = Recipient(str(name), user_id, room_id, device_id, rtc_mode, master_key)
    if not recipients:
        raise ConfigError("recipients must list at least one allowed callee")
    default = raw.get("default_recipient")
    if default not in recipients:
        raise ConfigError("default_recipient must name an entry in recipients")

    platforms = raw.get("allowed_origin_platforms", ["matrix"])
    if not isinstance(platforms, list) or not platforms or not all(isinstance(p, str) and p for p in platforms):
        raise ConfigError("allowed_origin_platforms must be a non-empty list of platform names")

    auth = _mapping(raw.get("auth"), "auth")
    if "rule" in auth:
        raise ConfigError("auth.rule is not allowed in config.yaml; put the rule in the env var named by "
                          "auth.rule_env (default MATRIX_CALLER_AUTH_RULE)")
    verifier_name = auth.get("verifier", "none")
    if verifier_name not in VERIFIERS:
        raise ConfigError(f"auth.verifier must be one of {list(VERIFIERS)}")
    _only(auth, set(_AUTH_KEYS), "auth")
    skip_for_owner_calls = _bool(auth, "skip_for_owner_calls", "auth", False)
    if verifier_name == "none" and skip_for_owner_calls:
        raise ConfigError("auth.skip_for_owner_calls requires a configured caller verifier (not 'none')")
    if "verifier" not in auth and set(auth) & VERIFIER_AUTH_KEYS["mental_math"]:
        logger.warning("matrix-caller: auth has mental_math settings but no auth.verifier; the default 'none' "
                       "applies and every call ends as auth_failed (set auth.verifier: mental_math to verify)")
    mode = auth.get("mode", "env")  # cross-section checks only; the verifier package validates the auth section

    vp = _mapping(raw.get("voice_policy"), "voice_policy")
    _only(vp, {"allowed_tools", "blocked_terms"}, "voice_policy")
    try:
        voice_policy = VoicePolicy(allowed=vp["allowed_tools"]) if "allowed_tools" in vp else VoicePolicy()
    except PolicyConfigError as exc:
        raise ConfigError(f"voice_policy: {exc}") from None
    blocked = vp.get("blocked_terms", [])
    if not isinstance(blocked, list) or not all(isinstance(t, str) for t in blocked):
        raise ConfigError("voice_policy.blocked_terms must be a list of strings")

    routes: dict[str, CronRoute] = {}
    for job_id, entry in _mapping(raw.get("cron_routes"), "cron_routes").items():
        routes[str(job_id)] = _cron_route(str(job_id), _mapping(entry, f"cron_routes.{job_id}"), default, recipients)
    folded: dict[str, list[str]] = {}
    for job_id in routes:
        folded.setdefault(job_id.strip().casefold(), []).append(job_id)
    for group in folded.values():  # order-independent: a calling entry may collide with no other entry
        calling = [j for j in group if routes[j].call_enabled]
        if len(group) > 1 and calling:
            other = next(j for j in group if j != calling[0])
            raise ConfigError(f"cron_routes.{calling[0]} is ambiguous with cron_routes.{other}")

    lim = _mapping(raw.get("limits"), "limits")
    _only(lim, {"ring_timeout_s", "max_call_s", "dedupe_window_s", "reply_timeout_s", "max_scheduled_queue_depth"},
          "limits")
    limits = Limits(
        ring_timeout_s=_number(lim, "ring_timeout_s", "limits", 45, 10, 120),
        max_call_s=_number(lim, "max_call_s", "limits", 900, 30, 3600),
        dedupe_window_s=_number(lim, "dedupe_window_s", "limits", 120, 0, 86400),
        reply_timeout_s=_number(lim, "reply_timeout_s", "limits", 180, 10, 900),
        max_scheduled_queue_depth=_bounded_int(lim, "max_scheduled_queue_depth", "limits", 3, 1, 20))

    if mode == "demo" and transport != "loopback":
        raise ConfigError("auth.mode 'demo' is only allowed with transport 'loopback'; real calls need mode 'env'")

    owner_trial_id = raw.get("owner_trial_id")
    if owner_trial_id is not None and (
        not isinstance(owner_trial_id, str) or not re.fullmatch(r"[0-9a-f]{32}", owner_trial_id)
        or len(recipients) != 1 or recipients[str(default)].rtc_mode != "native"
        or mode != "env" or platforms != ["matrix"] or routes
    ):
        raise ConfigError("owner trial requires a bundle ID, one native Matrix recipient and no cron routes")

    speech = _mapping(raw.get("speech"), "speech")
    _only(speech, _SPEECH_KEYS, "speech")
    if any(k not in ("turns", "acks", "greetings") and not isinstance(v, str) for k, v in speech.items()):
        raise ConfigError("speech values must be strings")
    turns = _turn_settings(speech.get("turns"))
    acks = _ack_settings(speech.get("acks"))
    greetings = _greeting_settings(speech.get("greetings"))
    speech_strings = {k: v for k, v in speech.items() if k not in ("turns", "acks", "greetings")}

    rtc: RtcProfile | None = None
    if raw.get("rtc") is not None:
        try:
            rtc = RtcProfile.from_mapping(raw["rtc"])
        except RtcProfileError as exc:
            raise ConfigError(f"rtc: {exc}") from None
    eligible = _eligible_rooms(raw.get("eligible_rooms"))
    ring = _ring_settings(raw.get("ring"))
    handoff = _handoff_settings(raw.get("handoff"))
    auto_rooms = _bool(raw, "auto_rooms", "settings", False)
    if (ring.enabled or ring.inbound) and not any(room.enabled for room in eligible):
        raise ConfigError("ring needs at least one enabled eligible room")
    if auto_rooms and not ring.inbound:
        raise ConfigError("auto_rooms requires ring.inbound: true")
    if any(route.ring for route in routes.values()) and not (ring.enabled and eligible):
        raise ConfigError("a cron route with ring: true needs ring.enabled and eligible_rooms")
    return Settings(
        recipients=recipients, default_recipient=str(default), allowed_origin_platforms=tuple(platforms),
        voice_policy=voice_policy, blocked_terms=tuple(blocked), cron_routes=routes, limits=limits,
        transport=transport, speech=speech_strings, owner_trial_id=owner_trial_id,
        auth_config=MappingProxyType(copy.deepcopy(dict(auth))), rtc=rtc, eligible_rooms=eligible, ring=ring,
        auto_rooms=auto_rooms, turns=turns, acks=acks, greetings=greetings, handoff=handoff)
