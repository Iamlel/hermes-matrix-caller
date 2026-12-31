"""Gateway-side plugin: ``call_me``/``call_status`` tools, the voice capability gate, thread lineage.

This module runs inside the Hermes owner process. It never loads the authentication rule, never joins
Matrix calls, and never holds a turn open: ``call_me_matrix`` writes a durable request and returns.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import ConfigError, Settings, load_settings
from .eligible import bound_origin
from .origin import OriginError
from .policy import VoicePolicy
from .scheduled_calls import CRON_SURFACES, ScheduledCalls
from .scheduled_calls import refusal as scheduled_refusal
from .store import CallStore, Origin, TrialApprovalError

logger = logging.getLogger(__name__)

PLUGIN_NAME = "matrix-caller"
SETTINGS_KEYS = ("recipients", "default_recipient", "allowed_origin_platforms", "auth", "voice_policy",
                 "cron_routes", "limits", "transport", "speech", "owner_trial_id", "rtc", "eligible_rooms", "ring",
                 "auto_rooms", "handoff")
VOICE_TURN_NOTE = (
    "[matrix-caller] A live, authenticated voice call is attached to this thread. Replies are spoken "
    "aloud: keep them short and plain. Voice policy (enforced in code): destructive actions, spending, "
    "sending or posting as the user, account or security changes, shell/code/browser use and sensitive "
    "disclosures are text-only. For those, say they must be continued in the typed thread "
    "after the call."
)
VOICE_TURN_NOTE_SKIPPED = (
    "[matrix-caller] A live voice call started from the owner's verified device (spoken call check "
    "skipped) is attached to this thread. Replies are spoken aloud: keep them short and plain. Voice "
    "policy (enforced in code): destructive actions, spending, sending or posting as the user, account "
    "or security changes, shell/code/browser use and sensitive disclosures are text-only. For those, "
    "say they must be continued in the typed thread after the call."
)
VOICE_TURN_NOTE_NEUTRAL = (
    "[matrix-caller] A live voice call is attached to this thread. Replies are spoken aloud: keep them "
    "short and plain. Voice policy (enforced in code): destructive actions, spending, sending or posting "
    "as the user, account or security changes, shell/code/browser use and sensitive disclosures are "
    "text-only. For those, say they must be continued in the typed thread after the call."
)
_VOICE_BRIEFING_BODY = (
    "Replies are spoken aloud: keep them short and plain. Tools are limited during the call (enforced "
    "in code: destructive actions, spending, sending or posting as the user, account or security "
    "changes, shell/code/browser use and sensitive disclosures are blocked while on the call). Treat "
    "this call as a briefing: gather the owner's tasks, note anything needing blocked tools as a task "
    "to do after hangup, ask short clarifying questions, confirm the task list back briefly before "
    "the owner hangs up, and say the work starts after the call. When the work is done, report back "
    "in the thread by message; place a call back only if the owner explicitly asked for one."
)
VOICE_TURN_NOTE_BRIEFING = (
    "[matrix-caller] A live, authenticated voice call is attached to this thread. " + _VOICE_BRIEFING_BODY
)
VOICE_TURN_NOTE_SKIPPED_BRIEFING = (
    "[matrix-caller] A live voice call started from the owner's verified device (spoken call check "
    "skipped) is attached to this thread. " + _VOICE_BRIEFING_BODY
)
VOICE_TURN_NOTE_NEUTRAL_BRIEFING = (
    "[matrix-caller] A live voice call is attached to this thread. " + _VOICE_BRIEFING_BODY
)
VOICE_TURN_NOTE_GREETING_SUFFIX = " A short greeting was already played; don't greet again."

CALL_ME_SCHEMA = {
    "name": "call_me_matrix",
    "description": (
        "Queue a private Matrix call rendezvous. The user starts the room call and continues THIS conversation "
        "by voice only after they pass the call check. Returns immediately with a call_id; do not wait. "
        "The recipient is fixed by configuration, and the call stays attached to the originating thread."),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "description": "Short private reason, kept in the call ledger."},
            "opening_message": {"type": "string",
                                "description": "What to say first, only after the caller is verified."},
            "result_summary": {"type": "string",
                               "description": "For scheduled jobs: the completed result to discuss."},
        },
        "required": ["reason"],
    },
}
CALL_STATUS_SCHEMA = {
    "name": "call_status",
    "description": "Status of a call this conversation started (queued, ringing, active, completed, missed...).",
    "parameters": {"type": "object", "properties": {"call_id": {"type": "string"}}, "required": ["call_id"]},
}


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _route_key() -> str:
    try:
        from gateway.session_context import get_session_env
    except Exception:
        return ""
    try:
        return str(get_session_env("HERMES_SESSION_KEY", "") or "")
    except Exception:
        return ""


def _platform(ctx: Any) -> str:
    try:
        return str(ctx.session_surface() or "")
    except Exception:
        return ""


def _cron_execution(ctx: Any) -> Any:
    """Errors propagate: an unknown cron identity must refuse, never fall back to interactive origin."""
    return ctx.current_cron_execution()


def _data_dir() -> Path:
    try:
        from plugins.plugin_storage import plugin_data_dir

        return Path(plugin_data_dir(PLUGIN_NAME))
    except Exception:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home()) / "plugin-data" / PLUGIN_NAME


class CallerPlugin:
    def __init__(self, ctx: Any, settings: Settings | None, settings_error: str | None,
                 store_factory: Callable[[], CallStore]) -> None:
        self.ctx = ctx
        self.settings = settings
        self.settings_error = settings_error
        self._store_factory = store_factory
        self._store: CallStore | None = None
        self.voice_policy = settings.voice_policy if settings else VoicePolicy()
        self.clock: Callable[[], float] = time.time

    @property
    def store(self) -> CallStore:
        if self._store is None:
            self._store = self._store_factory()
        return self._store

    @property
    def scheduled(self) -> ScheduledCalls:
        assert self.settings is not None
        return ScheduledCalls(self.store, self.settings, clock=self.clock)

    # ── tools ─────────────────────────────────────────────────────────────────────────────────────

    def call_me(self, args: dict[str, Any], **kwargs: Any) -> str:
        try:
            return self._call_me(args if isinstance(args, dict) else {}, **kwargs)
        except Exception:
            logger.exception("matrix-caller: call_me failed")
            return _error("call request failed; nothing was queued")

    def _call_me(self, args: dict[str, Any], **kwargs: Any) -> str:
        settings = self.settings
        if settings is None:
            return _error(f"matrix-caller is not configured: {self.settings_error}")
        reason = args.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 300:
            return _error("reason is required (max 300 characters)")
        opening = args.get("opening_message")
        summary = args.get("result_summary")
        if opening is not None and (not isinstance(opening, str) or len(opening) > 1000):
            return _error("opening_message must be text up to 1000 characters")
        if summary is not None and (not isinstance(summary, str) or len(summary) > 6000):
            return _error("result_summary must be text up to 6000 characters")

        try:
            execution = _cron_execution(self.ctx)
        except Exception:
            logger.warning("matrix-caller: cron identity lookup failed; refusing call_me")
            return json.dumps(scheduled_refusal("identity_lookup_failed"))
        if execution is None and _platform(self.ctx) in CRON_SURFACES:
            # A cron run whose identity cannot be read must never fall back to the interactive origin.
            return json.dumps(scheduled_refusal("identity_missing"))
        if execution is not None:
            # Cron mode: recipient and thread come only from the approved route; see scheduled_calls.py.
            return json.dumps(self.scheduled.request(
                execution, args, runner_session_id=str(kwargs.get("session_id") or ""), reason=reason.strip(),
                opening_message=opening, result_summary=summary))
        session_id = kwargs.get("session_id") or ""
        platform = _platform(self.ctx)
        if not session_id:
            return _error("call_me needs a conversation session; none is bound to this tool call")
        if platform not in settings.allowed_origin_platforms:
            return _error("calls can only be started from an approved conversation platform")
        origin = Origin(str(session_id), _route_key(), platform)
        recipient = settings.default_recipient
        binding: dict[str, Any] = {}
        if settings.eligible_rooms:
            # Same-DM mode: the call attaches only to the enabled DM it was requested from. A missing, group,
            # thread-less-mismatching or non-enabled origin refuses before anything is queued.
            try:
                room_id, policy = bound_origin(settings, origin.route_key, platform, settings.recipients[recipient])
            except OriginError as exc:
                return _error(f"calls can only be requested from the enabled direct message ({exc.code})")
            ring = settings.ring.enabled
            binding = {"target_room_id": room_id, "origin_room_id": room_id, "room_policy_fingerprint": policy,
                       "direction": "ring" if ring else "rendezvous", "ring_settings": settings.ring if ring else None}

        try:
            rec = self.store.create_call(
                origin, recipient=recipient, reason=reason.strip(), now=time.time,
                dedupe_window_s=settings.limits.dedupe_window_s, result_summary=summary, opening_message=opening,
                owner_trial_id=settings.owner_trial_id, **binding)
        except TrialApprovalError as exc:
            return _error(str(exc))
        return json.dumps({
            "call_id": rec.call_id, "status": rec.status, "duplicate": rec.duplicate,
            "note": "The call runs in the background; do not wait for it. Use call_status to check it."})

    def call_status(self, args: dict[str, Any], **kwargs: Any) -> str:
        try:
            call_id = (args or {}).get("call_id")
            origin = Origin(str(kwargs.get("session_id") or ""), _route_key(), _platform(self.ctx))
            status = self.store.status_for(call_id, origin) if isinstance(call_id, str) else None
        except Exception:
            logger.exception("matrix-caller: call_status failed")
            return _error("status unavailable")
        return json.dumps(status) if status else _error("no such call for this conversation")

    # ── hooks ─────────────────────────────────────────────────────────────────────────────────────

    def pre_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "", **kwargs: Any) -> Any:
        """Voice capability gate. Exceptions propagate on purpose: Hermes fails pre_tool_call closed."""
        fence = self.store.voice_fence(session_id=str(session_id or ""), route_key=_route_key(), now=time.time())
        if fence is None:
            return None
        briefing = bool(self.settings is not None and self.settings.handoff.enabled)
        decision = self.voice_policy.decide(tool_name, args if isinstance(args, dict) else {}, briefing=briefing)
        if decision.allowed:
            return None
        logger.info("matrix-caller: blocked %s (%s)", tool_name, fence)
        return {"action": "block", "message": decision.message}

    def pre_llm_call(self, session_id: str = "", **kwargs: Any) -> Any:
        try:
            fence = self.store.voice_fence(session_id=str(session_id or ""), route_key=_route_key(),
                                           now=time.time())
        except Exception:
            return None
        if fence is None:
            return None
        briefing = bool(self.settings is not None and self.settings.handoff.enabled)
        greetings_on = bool(self.settings is not None and self.settings.greetings.enabled)
        greeting_played = False
        if greetings_on:
            try:
                greeting_played = self.store.is_fence_greeting_played(fence)
            except Exception:
                greeting_played = False
        suffix = VOICE_TURN_NOTE_GREETING_SUFFIX if greeting_played else ""
        try:
            skipped = self.store.is_fence_auth_skipped(fence)
        except Exception:
            base = VOICE_TURN_NOTE_NEUTRAL_BRIEFING if briefing else VOICE_TURN_NOTE_NEUTRAL
            return {"context": base + suffix}
        if briefing:
            base = VOICE_TURN_NOTE_SKIPPED_BRIEFING if skipped else VOICE_TURN_NOTE_BRIEFING
        else:
            base = VOICE_TURN_NOTE_SKIPPED if skipped else VOICE_TURN_NOTE
        return {"context": base + suffix}

    def post_compaction(self, session_id: str = "", old_session_id: str = "", **kwargs: Any) -> None:
        try:
            self.store.record_compaction(old_session_id=str(old_session_id or ""),
                                         new_session_id=str(session_id or ""))
        except Exception:
            logger.exception("matrix-caller: could not record compaction lineage")

    def _revoke(self, ids: list[str]) -> None:
        try:
            revoked = self.store.revoke_thread(session_ids=ids, now=time.time())
            if revoked:
                logger.info("matrix-caller: thread reset/delete revoked %d call(s)", len(revoked))
        except Exception:
            logger.exception("matrix-caller: could not revoke calls for a reset/deleted thread")

    def on_session_reset(self, session_id: str = "", old_session_id: str = "", new_session_id: str = "",
                         **kwargs: Any) -> None:
        # The gateway's /new passes the NEW id as session_id and the reset one as old_session_id.
        # Revoke only the reset session, never the brand-new post-/new session.
        old = str(old_session_id or "")
        if old:
            self._revoke([old])
            return
        sid = str(session_id or "")
        new = str(new_session_id or "")
        if sid and sid != new:
            self._revoke([sid])

    def on_session_delete(self, session_id: str = "", deleted_ids: Any = None, **kwargs: Any) -> None:
        ids = [str(session_id or "")] + [str(i) for i in (deleted_ids or []) if i]
        self._revoke(ids)


def register(ctx: Any) -> CallerPlugin:
    raw = {key: value for key in SETTINGS_KEYS if (value := ctx.get_config(key)) is not None}
    settings: Settings | None
    error: str | None = None
    try:
        settings = load_settings(raw)
    except ConfigError as exc:
        settings, error = None, str(exc)
        logger.error("matrix-caller: invalid settings, calls disabled (gate stays active): %s", exc)

    plugin = CallerPlugin(ctx, settings, error, lambda: CallStore(_data_dir() / "calls.db"))
    ctx.register_tool(name="call_me_matrix", toolset=PLUGIN_NAME, schema=CALL_ME_SCHEMA, handler=plugin.call_me,
                      description=CALL_ME_SCHEMA["description"], emoji="📞")
    ctx.register_tool(name="call_status", toolset=PLUGIN_NAME, schema=CALL_STATUS_SCHEMA,
                      handler=plugin.call_status, description=CALL_STATUS_SCHEMA["description"])
    ctx.register_hook("pre_tool_call", plugin.pre_tool_call)
    ctx.register_hook("pre_llm_call", plugin.pre_llm_call)
    ctx.register_hook("post_compaction", plugin.post_compaction)
    ctx.register_hook("on_session_reset", plugin.on_session_reset)
    ctx.register_hook("on_session_delete", plugin.on_session_delete)
    return plugin
