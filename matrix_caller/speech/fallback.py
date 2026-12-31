"""Post-auth ElevenLabs TTS and realtime STT with fail-open local fallback.

Portable shipped module: stdlib and package-relative imports only, no lab modules, and no secrets in logs,
exceptions, or ``repr``. It never opens a file: the API key arrives only through Hermes's secret route (or, for a
strictly standalone controller without Hermes, its explicitly supplied environment) via an in-memory key loader.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import logging
import re
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any, Protocol

from ..audio import resample
from .base import StreamingRecognizer, Synthesizer
from .elevenlabs import ElevenLabsError, ElevenLabsRealtimeSTT, ElevenLabsStreamTTS

logger = logging.getLogger(__name__)

__all__ = [
    "CLOUD_TIMEOUT_S",
    "ELEVENLABS_KEY_ENV",
    "MAX_PCM",
    "MAX_TEXT",
    "STT_START_TIMEOUT_S",
    "BufferedProvider",
    "CloudFallbackSTT",
    "CloudFallbackTTS",
    "SpeechKeyError",
    "build_cloud_synthesizer",
    "build_stt_factory",
    "build_synthesizer",
    "collect_pcm",
    "hermes_secret_getter",
    "resolve_elevenlabs_key",
    "valid_elevenlabs_key",
    "valid_voice_id",
]

#: The named credential, resolved through Hermes's public ``agent.secret_scope.get_secret`` when Hermes's ``agent``
#: package is present, and from the controller's explicitly supplied environment only when it is genuinely absent.
ELEVENLABS_KEY_ENV = "ELEVENLABS_API_KEY"
MAX_PCM = 16_000 * 2 * 50
MAX_TEXT = 1200
CLOUD_TIMEOUT_S = 12.0
STT_START_TIMEOUT_S = 10.0

_VOICE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}", re.ASCII)
_KEY_RE = re.compile(r"[A-Za-z0-9_-]{16,256}", re.ASCII)
_STT_CLOUD_ERRORS = frozenset({
    "error", "auth_error", "quota_exceeded", "commit_throttled", "unaccepted_terms", "rate_limited",
    "queue_overflow", "resource_exhausted", "session_time_limit_exceeded", "input_error", "invalid_request",
    "chunk_size_exceeded", "insufficient_audio_activity", "transcriber_error",
})


class BufferedProvider(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...


class SpeechKeyError(ValueError):
    """The cloud speech key is unavailable; ``reason`` is a fixed metadata-only code (``key_missing``,
    ``key_malformed`` or ``key_unavailable``). Never includes the key or any lookup detail.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def valid_voice_id(voice_id: str) -> bool:
    """Return True iff ``voice_id`` is a plain ASCII ElevenLabs voice identifier."""
    return isinstance(voice_id, str) and _VOICE_ID_RE.fullmatch(voice_id) is not None


def valid_elevenlabs_key(key: str) -> bool:
    """Return True iff ``key`` is a well-formed ASCII ElevenLabs API key token."""
    return isinstance(key, str) and _KEY_RE.fullmatch(key) is not None


SecretGetter = Callable[[str], "str | None"]

#: The Hermes package that owns the public secret helper. Only this top-level package being unimportable (not found,
#: or blocked as ``None`` in ``sys.modules``) counts as "Hermes is genuinely absent": a strictly standalone controller,
#: as in the pinned compatibility contract.
_HERMES_PACKAGE = "agent"


def _helper_unavailable(name: str) -> str | None:
    """The getter for a Hermes helper that is present but cannot be used: every lookup refuses (fails closed)."""
    raise SpeechKeyError("key_unavailable")


def _hermes_package_absent() -> bool:
    """True only when no ``agent`` package can be imported at all: blocked (``None`` in ``sys.modules``) or found by
    no import finder. ``find_spec`` on a top-level name locates the package without running any of its code."""
    if _HERMES_PACKAGE in sys.modules:
        return sys.modules[_HERMES_PACKAGE] is None
    try:
        return importlib.util.find_spec(_HERMES_PACKAGE) is None
    except (ImportError, ValueError):
        return False


def hermes_secret_getter() -> SecretGetter | None:
    """Hermes's public ``agent.secret_scope.get_secret``, or ``None`` only when Hermes is genuinely absent.

    ``None`` means the ``agent`` package itself is not importable (a strictly standalone controller), so the caller may
    use the controller's explicitly supplied environment. Any other failure means Hermes is present but its helper is
    unusable (the helper or its package is missing a dependency of its own, raises while importing, lacks
    ``secret_scope`` or a callable ``get_secret``): the returned getter then refuses every lookup, so speech stays local
    and the environment is never read in its place. Called only when cloud speech is configured, so a local-speech
    controller never imports Hermes.
    """
    try:
        from agent.secret_scope import get_secret
    except ModuleNotFoundError as exc:
        absent = exc.name in (_HERMES_PACKAGE, f"{_HERMES_PACKAGE}.secret_scope") and _hermes_package_absent()
        return None if absent else _helper_unavailable
    except Exception:
        return _helper_unavailable
    return get_secret if callable(get_secret) else _helper_unavailable


def resolve_elevenlabs_key(*, environ: Mapping[str, str], secret_getter: SecretGetter | None) -> tuple[str, str]:
    """The ElevenLabs API key and where it came from, or ``SpeechKeyError`` with a fixed reason.

    * ``secret_getter`` given (Hermes is present): ``ELEVENLABS_API_KEY`` only through it (source ``hermes_secret``);
      ``environ`` is never consulted. A refused or failing lookup is ``key_unavailable``; a scope miss is
      ``key_missing``. Both keep speech local.
    * ``secret_getter`` is ``None`` (Hermes genuinely absent): ``ELEVENLABS_API_KEY`` from ``environ``, the
      controller's explicitly supplied environment (source ``controller_env``).

    A set but malformed value is ``key_malformed``. Never opens a file and never includes a key in an error."""
    try:
        if secret_getter is not None:
            value, source = secret_getter(ELEVENLABS_KEY_ENV), "hermes_secret"
        else:
            value, source = environ.get(ELEVENLABS_KEY_ENV), "controller_env"
    except Exception:
        raise SpeechKeyError("key_unavailable") from None
    if value is not None and not isinstance(value, str):
        raise SpeechKeyError("key_malformed")
    if not value:
        raise SpeechKeyError("key_missing")
    if not valid_elevenlabs_key(value):
        raise SpeechKeyError("key_malformed")
    return value, source


def _missing_key() -> str:
    raise SpeechKeyError("key_missing")


def _load_key(key_loader: Callable[[], str] | None) -> str:
    """The key from the injected in-memory loader as a ``str``, or ``SpeechKeyError`` with a fixed reason."""
    try:
        key = (key_loader or _missing_key)()
    except SpeechKeyError:
        raise
    except Exception:
        raise SpeechKeyError("key_unavailable") from None
    if not isinstance(key, str):
        raise SpeechKeyError("key_malformed")
    return key


async def collect_pcm(primary: BufferedProvider, text: str, *, timeout_s: float = CLOUD_TIMEOUT_S) -> bytes:
    """Buffer the complete 16-bit PCM response from ``primary`` within time and size limits."""
    if not isinstance(text, str) or not 0 < len(text) <= MAX_TEXT:
        raise ElevenLabsError("text outside cloud buffer limit")
    stream = primary.synthesize(text)
    pcm = bytearray()
    try:
        async with asyncio.timeout(timeout_s):
            async for chunk in stream:
                if len(pcm) + len(chunk) > MAX_PCM:
                    raise ElevenLabsError("cloud audio outside buffer limit")
                pcm.extend(chunk)
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()
    if not pcm or len(pcm) % 2:
        raise ElevenLabsError("missing or invalid cloud audio")
    return bytes(pcm)


def _tts_fallback_reason(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ElevenLabsError):
        return "cloud_error"
    return "unavailable"


class CloudFallbackTTS:
    """Synthesizes via a buffered cloud provider and fails open to local TTS on any non-cancellation error."""

    sample_rate = 16000

    def __init__(self, primary: BufferedProvider, local: Synthesizer, *, timeout_s: float = CLOUD_TIMEOUT_S) -> None:
        self._primary = primary
        self._local = local
        self._timeout_s = timeout_s

    def __repr__(self) -> str:
        return "CloudFallbackTTS()"

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        try:
            pcm = await collect_pcm(self._primary, text, timeout_s=self._timeout_s)
        except Exception as exc:
            logger.info("rtc_speech stage=tts outcome=local_fallback reason=%s", _tts_fallback_reason(exc))
        else:
            yield pcm
            return
        async for chunk in self._local.synthesize(text):
            yield resample(chunk, self._local.sample_rate, self.sample_rate)


def build_cloud_synthesizer(*, voice_id: str,
                            key_loader: Callable[[], str] | None = None) -> ElevenLabsStreamTTS | None:
    """Configure streaming post-auth TTS using the same scoped resolver as buffered TTS."""
    try:
        key = _load_key(key_loader)
        return ElevenLabsStreamTTS(key, voice_id)
    except SpeechKeyError as exc:
        logger.info("rtc_speech stage=configure outcome=local_fallback reason=%s", exc.reason)
        return None
    except (ValueError, ElevenLabsError):
        logger.info("rtc_speech stage=configure outcome=local_fallback reason=%s", "invalid_config")
        return None


def build_synthesizer(local: Synthesizer, *, provider: str, voice_id: str,
                      key_loader: Callable[[], str] | None = None) -> Synthesizer:
    """Build the configured post-auth synthesizer, failing open to ``local`` when ElevenLabs cannot be configured.

    ``key_loader`` is the injected in-memory resolver (the controller's Hermes-route loader); without one, speech
    stays local."""
    if provider == "local":
        return local
    if provider != "elevenlabs":
        raise ValueError("unsupported speech provider")
    primary = build_cloud_synthesizer(voice_id=voice_id, key_loader=key_loader)
    return CloudFallbackTTS(primary, local) if primary is not None else local


def _stt_fallback_reason(primary: Any, exc: Exception | None = None) -> str:
    if isinstance(exc, TimeoutError):
        return "timeout"
    err = getattr(primary, "error", None)
    if isinstance(err, str) and err:
        return err if err in _STT_CLOUD_ERRORS else "cloud_error"
    if isinstance(exc, ElevenLabsError):
        return "cloud_error"
    if exc is not None:
        return "unavailable"
    return "stream_ended"


class CloudFallbackSTT:
    """Post-auth cloud streaming recognizer with seamless fail-open fallback to a local recognizer."""

    sample_rate = 16000

    def __init__(
        self,
        primary: StreamingRecognizer,
        local: StreamingRecognizer,
        *,
        start_timeout_s: float = STT_START_TIMEOUT_S,
    ) -> None:
        self._primary = primary
        self._local = local
        self._start_timeout_s = start_timeout_s
        self._using_local = False
        self._local_started = False
        self._closed = False
        self.switched_mid_call = False
        self._switch_lock = asyncio.Lock()
        self._switched = asyncio.Event()
        self._on_partial: Callable[[str], None] | None = None

    def set_partial_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_partial = callback
        primary_cb = getattr(self._primary, "set_partial_callback", None)
        if callable(primary_cb):
            primary_cb(self._emit_primary_partial if callback is not None else None)
        local_cb = getattr(self._local, "set_partial_callback", None)
        if callable(local_cb):
            local_cb(self._emit_local_partial if callback is not None else None)

    def _emit_primary_partial(self, text: str) -> None:
        if not self._closed and not self._using_local and self._on_partial is not None:
            with contextlib.suppress(Exception):
                self._on_partial(text)

    def _emit_local_partial(self, text: str) -> None:
        if not self._closed and self._using_local and self._on_partial is not None:
            with contextlib.suppress(Exception):
                self._on_partial(text)

    def __repr__(self) -> str:
        return "CloudFallbackSTT()"

    async def _failover_to_local(self, stage: str, reason: str) -> None:
        async with self._switch_lock:
            if self._closed or self._using_local:
                return
            logger.info("rtc_speech stage=%s outcome=local_fallback reason=%s", stage, reason)
            with contextlib.suppress(Exception):
                await self._primary.close()
            if not self._local_started and not self._closed:
                await self._local.start()
                self._local_started = True
                if self._closed:
                    with contextlib.suppress(Exception):
                        await self._local.close()
            if stage != "stt_start":
                self.switched_mid_call = True
            self._using_local = True
            self._switched.set()

    async def _feed_local(self, pcm: bytes) -> None:
        if self._closed:
            return
        local_pcm = (
            pcm
            if self._local.sample_rate == self.sample_rate
            else resample(pcm, self.sample_rate, self._local.sample_rate)
        )
        await self._local.feed(local_pcm)

    async def start(self) -> None:
        if self._closed:
            return
        try:
            await asyncio.wait_for(self._primary.start(), timeout=self._start_timeout_s)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._failover_to_local("stt_start", _stt_fallback_reason(self._primary, exc))

    async def feed(self, pcm: bytes) -> None:
        if self._closed:
            return
        if self._using_local:
            await self._feed_local(pcm)
            return
        if getattr(self._primary, "error", None):
            await self._failover_to_local("stt_feed", _stt_fallback_reason(self._primary))
            await self._feed_local(pcm)
            return
        try:
            await self._primary.feed(pcm)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await self._failover_to_local("stt_feed", _stt_fallback_reason(self._primary, exc))
            await self._feed_local(pcm)

    async def next_final(self) -> str | None:
        while not self._closed:
            if self._using_local:
                return await self._local.next_final()
            primary_task = asyncio.create_task(self._primary.next_final())
            switch_task = asyncio.create_task(self._switched.wait())
            try:
                done, pending = await asyncio.wait(
                    {primary_task, switch_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except asyncio.CancelledError:
                primary_task.cancel()
                switch_task.cancel()
                await asyncio.gather(primary_task, switch_task, return_exceptions=True)
                raise
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if primary_task in done:
                try:
                    text = primary_task.result()
                except asyncio.CancelledError:
                    if self._closed:
                        return None
                    if self._using_local:
                        continue
                    raise
                except Exception as exc:
                    if self._closed:
                        return None
                    await self._failover_to_local("stt_stream", _stt_fallback_reason(self._primary, exc))
                    continue
                if text is not None:
                    return text
                if self._closed:
                    return None
                await self._failover_to_local("stt_stream", _stt_fallback_reason(self._primary))
                continue
            if self._closed:
                return None
        return None

    async def close(self) -> None:
        self._closed = True
        self._switched.set()
        with contextlib.suppress(Exception):
            await self._primary.close()
        with contextlib.suppress(Exception):
            await self._local.close()


def build_stt_factory(
    local_factory: Callable[[], StreamingRecognizer],
    *,
    stt_provider: str,
    language_code: str | None = None,
    vad_silence_threshold_secs: float = 0.8,
    key_loader: Callable[[], str] | None = None,
    wrap_primary: Callable[[StreamingRecognizer], StreamingRecognizer] | None = None,
) -> Callable[[], StreamingRecognizer]:
    """Build the post-auth STT factory, failing open to ``local_factory`` when ElevenLabs cannot be configured.

    ``key_loader`` is the injected in-memory resolver, called each time a recognizer is built; without one, STT
    stays local."""
    if stt_provider == "local":
        return local_factory
    if stt_provider != "elevenlabs":
        raise ValueError("unsupported speech stt_provider")

    lang = language_code or None

    def _factory() -> StreamingRecognizer:
        local = local_factory()
        try:
            key = _load_key(key_loader)
            primary = ElevenLabsRealtimeSTT(
                key,
                language_code=lang,
                vad_silence_threshold_secs=vad_silence_threshold_secs,
            )
        except SpeechKeyError as exc:
            logger.info("rtc_speech stage=stt_configure outcome=local_fallback reason=%s", exc.reason)
            return local
        except (ValueError, ElevenLabsError):
            logger.info("rtc_speech stage=stt_configure outcome=local_fallback reason=%s", "invalid_config")
            return local
        if wrap_primary is not None:
            primary = wrap_primary(primary)
        return CloudFallbackSTT(primary, local)

    return _factory
