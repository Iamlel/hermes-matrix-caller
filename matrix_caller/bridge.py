"""Same-session bridge to the Hermes owner (gateway) over its supported authenticated WebSocket.

Uses only what ``tui_gateway/owner_forward.py`` itself uses: ``discover_gateway_endpoint`` (discovery only,
never starts a gateway) and ``connect_gateway(endpoint=...)`` (a ticket minted over the profile's private,
peer-UID-gated control socket), then ``session.resume`` + ``prompt.submit`` on the bound stored session.
``voice_turn`` is never sent: it would move the turn to ``auxiliary.voice_chat`` (a different model with
reasoning off). After the request reaches the socket, any failure is *unconfirmed* and is never resent.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

__all__ = [
    "REFUSED_BEFORE_COMMIT",
    "BridgeError",
    "BridgeRefused",
    "BridgeReply",
    "BridgeUnconfirmed",
    "HermesGatewayBridge",
    "OwnerBridge",
]

#: Owner refusals that prove nothing was admitted (mirrors owner_forward._REFUSED_BEFORE_COMMIT).
REFUSED_BEFORE_COMMIT = frozenset({
    "invalid_params", "runtime_draining", "runtime_retired", "profile_mismatch", "permission_denied",
    "not_found", "session_superseded", "stale_epoch", "admission_conflict", "queue_full"})


#: Bound on one ``prompt.receipt`` read (GatewayClient's per-call ``_timeout``; never sent on the wire).
RECEIPT_TIMEOUT_S = 5.0


class BridgeError(RuntimeError):
    pass


class BridgeRefused(BridgeError):
    """The owner refused before committing: nothing will run."""


class BridgeUnconfirmed(BridgeError):
    """The prompt may or may not have been admitted. Never resend it."""


@dataclass(frozen=True)
class BridgeReply:
    text: str
    admission_id: str = ""
    #: The owner reported this admission terminal (replayed receipt, or a lost completion confirmed via
    #: ``prompt.receipt``): owner-terminal proof, but there is no reply text to speak.
    settled_without_text: bool = False


TargetCallback = Callable[[str], None]
ReceiptCallback = Callable[[str, str], None]


class OwnerBridge(Protocol):
    async def submit(self, *, session_id: str, text: str, submission_id: str, voice_context: str = "",
                     interrupted: bool = False, timeout: float = 180.0, on_target: TargetCallback | None = None,
                     on_receipt: ReceiptCallback | None = None) -> BridgeReply: ...

    async def submit_thread_message(self, *, session_id: str, text: str, submission_id: str,
                                    on_target: TargetCallback | None = None) -> BridgeReply: ...

    async def receipt(self, *, session_id: str, admission_id: str) -> str: ...


Connector = Callable[[], contextlib.AbstractAsyncContextManager[Any]]


async def require_owner_gate(client: Any) -> None:
    try:
        result = await client.rpc("plugins.list", _timeout=5)
        candidates = [row for row in result["plugins"] if row.get("name") == "matrix-caller"]
        if len(candidates) == 1:
            gate = candidates[0]
            if gate.get("enabled") is True and not gate.get("error") and gate.get("hooks") == 5 and gate.get("tools") == 2:
                return
    except Exception:
        pass
    raise BridgeRefused("the owner has not loaded the matrix-caller policy gate")


def _default_connector(home: Path) -> Connector:
    @contextlib.asynccontextmanager
    async def connect() -> AsyncIterator[Any]:
        from hermes_cli.gateway_client import connect_gateway
        from hermes_cli.gateway_runtime import discover_gateway_endpoint

        discovery = await asyncio.to_thread(discover_gateway_endpoint, home, timeout=5)
        if discovery.state != "ready" or discovery.endpoint is None:
            raise BridgeRefused(f"no ready Hermes gateway for this profile ({discovery.state})")
        if Path(discovery.endpoint.profile_id).resolve() != home.resolve():
            raise BridgeRefused("discovered owner does not match the isolated profile")
        async with connect_gateway(endpoint=discovery.endpoint) as client:
            yield client

    return connect


class HermesGatewayBridge:
    """One short-lived owner connection per submission (simple, survives gateway restarts between turns)."""

    def __init__(self, *, home: Path | None = None, connector: Connector | None = None) -> None:
        self._require_gate = connector is None
        if connector is None:
            if home is None:
                raise ValueError("HermesGatewayBridge needs a profile home or a connector")
            connector = _default_connector(home)
        self._connect = connector

    async def submit(self, *, session_id: str, text: str, submission_id: str, voice_context: str = "",
                     interrupted: bool = False, timeout: float = 180.0, on_target: TargetCallback | None = None,
                     on_receipt: ReceiptCallback | None = None) -> BridgeReply:
        try:
            async with self._connect() as client:
                if self._require_gate:
                    await require_owner_gate(client)
                return await self._submit(client, session_id, text, submission_id, voice_context, interrupted,
                                          timeout, on_target, on_receipt)
        except BridgeError:
            raise
        except Exception as exc:
            raise BridgeUnconfirmed(f"owner connection failed: {type(exc).__name__}") from None

    async def submit_thread_message(self, *, session_id: str, text: str, submission_id: str,
                                    on_target: TargetCallback | None = None) -> BridgeReply:
        """Submit a normal (non-voice, non-finite) message to the bound owner thread and return once the
        owner commits its receipt. Never passes ``surface='voice-live'``, ``finite=True``, ``voice_turn``
        or ``unattended``; the bound thread keeps its normal tools and interactive approval flow.

        Failures before ``prompt.submit`` is sent (discovery, ticket, connect) raise ``BridgeRefused`` so
        callers can retry safely; anything after ``prompt.submit`` is attempted stays ``BridgeUnconfirmed``."""
        sent = False

        def mark_sent() -> None:
            nonlocal sent
            sent = True

        try:
            async with self._connect() as client:
                if self._require_gate:
                    await require_owner_gate(client)
                return await self._submit_thread_message(
                    client, session_id, text, submission_id, on_target, on_send=mark_sent
                )
        except BridgeError:
            raise
        except Exception as exc:
            if not sent:
                raise BridgeRefused(f"owner connection failed before submit: {type(exc).__name__}") from None
            raise BridgeUnconfirmed(f"owner connection failed: {type(exc).__name__}") from None

    async def receipt(self, *, session_id: str, admission_id: str) -> str:
        """The owner's current status for one admission (``queued|started|unknown|terminal``), via the
        supported ``prompt.receipt`` verb. Raises ``BridgeUnconfirmed`` when it cannot be read."""
        try:
            async with self._connect() as client:
                return await self._receipt_status(client, session_id, admission_id)
        except BridgeError:
            raise
        except Exception as exc:
            raise BridgeUnconfirmed(f"receipt unavailable: {type(exc).__name__}") from None

    async def _receipt_status(self, client: Any, session_id: str, admission_id: str) -> str:
        result = await client.rpc("prompt.receipt", session_id=session_id, admission_id=admission_id,
                                  _timeout=RECEIPT_TIMEOUT_S)
        status = (result or {}).get("status")
        if (result or {}).get("admission_id") != admission_id or not isinstance(status, str):
            raise BridgeUnconfirmed("malformed receipt")
        return status

    async def _submit(self, client: Any, session_id: str, text: str, submission_id: str, voice_context: str,
                      interrupted: bool, timeout: float, on_target: TargetCallback | None,
                      on_receipt: ReceiptCallback | None) -> BridgeReply:
        try:
            attached = await client.rpc("session.resume", session_id=session_id)
        except Exception as exc:
            raise BridgeRefused(f"could not attach to the bound thread: {_reason(exc)}") from None
        target = (attached or {}).get("session_id")
        if not isinstance(target, str) or not target:
            raise BridgeRefused("owner did not confirm the attached session")
        if target != session_id and on_target is None:
            raise BridgeRefused("owner resumed a different session than the bound thread; refusing (compaction)")
        if on_target is not None:
            try:
                on_target(target)
            except Exception as exc:
                raise BridgeRefused(f"could not fence the owner's session id ({type(exc).__name__}); "
                                    "nothing submitted") from None
        # Never `unattended`: the host auto-approves unattended turns (session_finite.py) and refuses them from
        # non-CLI submitters. `finite` only means "nobody can answer clarify/approval prompts": fail closed.
        params: dict[str, Any] = {"session_id": target, "text": text, "submission_id": submission_id,
                                  "surface": "voice-live", "finite": True}
        if voice_context:
            params["voice_context"] = voice_context[:6000]
        if interrupted:
            params["interrupted"] = True
        try:
            receipt = await client.rpc("prompt.submit", **params)
        except Exception as exc:
            reason = _reason(exc)
            if reason in REFUSED_BEFORE_COMMIT:
                raise BridgeRefused(reason) from None
            raise BridgeUnconfirmed(f"owner did not confirm: {reason}") from None
        if (receipt or {}).get("voice_stopped") is True:
            raise BridgeRefused("voice_stopped: the owner admitted nothing")
        admission_id = (receipt or {}).get("admission_id")
        if not isinstance(admission_id, str) or not admission_id:
            raise BridgeUnconfirmed("owner receipt had no admission id")
        if on_receipt is not None:
            try:
                on_receipt(admission_id, target)
            except Exception:
                logger.warning("matrix-caller: could not persist admission receipt; fence stays manual")
        if (receipt or {}).get("status") == "terminal":
            return BridgeReply("", admission_id, settled_without_text=True)  # replayed, already settled
        try:
            return await self._collect(client, admission_id, timeout)
        except BridgeUnconfirmed:
            # Completion frame lost or late: only the owner's own terminal receipt proves the turn ended.
            try:
                status = await self._receipt_status(client, target, admission_id)
            except Exception:
                raise BridgeUnconfirmed("completion lost and receipt unavailable") from None
            if status == "terminal":
                return BridgeReply("", admission_id, settled_without_text=True)
            raise BridgeUnconfirmed(f"completion not observed (owner status {status})") from None

    async def _submit_thread_message(self, client: Any, session_id: str, text: str, submission_id: str,
                                     on_target: TargetCallback | None,
                                     on_send: Callable[[], None] | None = None) -> BridgeReply:
        try:
            attached = await client.rpc("session.resume", session_id=session_id)
        except Exception as exc:
            raise BridgeRefused(f"could not attach to the bound thread: {_reason(exc)}") from None
        target = (attached or {}).get("session_id")
        if not isinstance(target, str) or not target:
            raise BridgeRefused("owner did not confirm the attached session")
        if target != session_id and on_target is None:
            raise BridgeRefused("owner resumed a different session than the bound thread; refusing (compaction)")
        if on_target is not None:
            try:
                on_target(target)
            except BridgeRefused:
                raise
            except Exception as exc:
                raise BridgeRefused(f"handoff target check failed ({type(exc).__name__}); "
                                    "nothing submitted") from None
        # Normal owner-thread submission: no `surface='voice-live'`, no `finite=True` (so Hermes's normal
        # approval flow works in the thread), never `voice_turn`, never `unattended`.
        params: dict[str, Any] = {"session_id": target, "text": text, "submission_id": submission_id}
        if on_send is not None:
            on_send()
        try:
            receipt = await client.rpc("prompt.submit", **params)
        except Exception as exc:
            reason = _reason(exc)
            if reason in REFUSED_BEFORE_COMMIT:
                raise BridgeRefused(reason) from None
            raise BridgeUnconfirmed(f"owner did not confirm: {reason}") from None
        if (receipt or {}).get("voice_stopped") is True:
            raise BridgeRefused("voice_stopped: the owner admitted nothing")
        admission_id = (receipt or {}).get("admission_id")
        if not isinstance(admission_id, str) or not admission_id:
            raise BridgeUnconfirmed("owner receipt had no admission id")
        return BridgeReply("", admission_id, settled_without_text=(receipt or {}).get("status") == "terminal")

    async def _collect(self, client: Any, admission_id: str, timeout: float) -> BridgeReply:
        deltas: list[str] = []
        try:
            async with asyncio.timeout(timeout):
                while True:
                    frame = await client.events.get()
                    if isinstance(frame, BaseException):
                        raise BridgeUnconfirmed("owner connection lost mid-turn")
                    params = frame.get("params") if isinstance(frame, dict) else None
                    if not isinstance(params, dict) or params.get("admission_id") != admission_id:
                        continue  # another admission's frames (e.g. a typed turn in the same thread)
                    raw_payload = params.get("payload")
                    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
                    if params.get("type") == "message.delta" and isinstance(payload.get("text"), str):
                        deltas.append(payload["text"])
                    elif params.get("type") == "message.complete":
                        final = payload.get("text")
                        return BridgeReply(final if isinstance(final, str) and final else "".join(deltas),
                                           admission_id)
        except TimeoutError:
            raise BridgeUnconfirmed("owner turn did not complete in time") from None


def _reason(exc: BaseException) -> str:
    """A definitive owner reason only for a received ``GatewayRPCError`` (as owner_forward.py trusts);
    anything else is an ambiguous transport failure and yields no refusal reason."""
    try:
        from hermes_cli.gateway_client import GatewayRPCError
    except Exception:
        return ""
    if not isinstance(exc, GatewayRPCError):
        return ""
    data = getattr(exc, "data", None)
    reason = data.get("reason", "") if isinstance(data, dict) else ""
    if isinstance(reason, str) and reason in REFUSED_BEFORE_COMMIT:
        return reason
    return str(exc) if str(exc) in REFUSED_BEFORE_COMMIT else ""
