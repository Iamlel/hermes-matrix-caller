"""Post-auth ElevenLabs TTS and realtime STT with fail-open local fallback.

Portable shipped module: stdlib and package-relative imports only, no lab modules, and no secrets in logs,
exceptions, or ``repr``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import stat
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Protocol

from ..audio import resample
from .base import StreamingRecognizer, Synthesizer
from .elevenlabs import ElevenLabsError, ElevenLabsRealtimeSTT, ElevenLabsStreamTTS

logger = logging.getLogger(__name__)

__all__ = [
    "CLOUD_TIMEOUT_S",
    "ELEVENLABS_KEY_REL",
    "MAX_KEY_BYTES",
    "MAX_PCM",
    "MAX_TEXT",
    "STT_START_TIMEOUT_S",
    "BufferedProvider",
    "CloudFallbackSTT",
    "CloudFallbackTTS",
    "KeyFileError",
    "build_stt_factory",
    "build_synthesizer",
    "check_elevenlabs_key_file",
    "collect_pcm",
    "read_private_key",
    "valid_elevenlabs_key",
    "valid_voice_id",
]

ELEVENLABS_KEY_REL = Path("speech") / "elevenlabs-key"
MAX_KEY_BYTES = 512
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


class KeyFileError(ValueError):
    """Raised when a private key file is missing, unsafe, oversized, or malformed.

    Never includes the key or file content.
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


def read_private_key(path: Path, *, max_bytes: int = MAX_KEY_BYTES) -> str:
    """Read and validate a single-line, mode-0600 regular key file without following symlinks."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise KeyFileError("key_missing_or_symlink") from None
    try:
        try:
            info = os.fstat(fd)
        except OSError:
            raise KeyFileError("key_missing_or_symlink") from None
        if not stat.S_ISREG(info.st_mode):
            raise KeyFileError("key_not_regular")
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise KeyFileError("key_permissions")
        if info.st_size > max_bytes:
            raise KeyFileError("key_too_large")
        if info.st_size <= 0:
            raise KeyFileError("key_malformed")
        try:
            with os.fdopen(fd, "rb", closefd=False) as handle:
                raw = handle.read(max_bytes + 1)
        except OSError:
            raise KeyFileError("key_missing_or_symlink") from None
    finally:
        os.close(fd)

    if len(raw) > max_bytes:
        raise KeyFileError("key_too_large")
    if not raw:
        raise KeyFileError("key_malformed")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise KeyFileError("key_malformed") from None

    if text.endswith("\r\n"):
        key = text[:-2]
    elif text.endswith("\n"):
        key = text[:-1]
    else:
        key = text
    if not key or "\n" in key or "\r" in key or not valid_elevenlabs_key(key):
        raise KeyFileError("key_malformed")
    return key


def check_elevenlabs_key_file(path: Path) -> tuple[bool, str]:
    """Offline check of the ElevenLabs key file: returns ``(True, 'ok')`` or ``(False, fixed_reason)``."""
    try:
        read_private_key(path)
    except KeyFileError as exc:
        return False, exc.reason
    except OSError:
        return False, "key_missing_or_symlink"
    return True, "ok"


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


def build_synthesizer(local: Synthesizer, *, provider: str, voice_id: str, key_path: Path) -> Synthesizer:
    """Build the configured post-auth synthesizer, failing open to ``local`` when ElevenLabs cannot be configured."""
    if provider == "local":
        return local
    if provider != "elevenlabs":
        raise ValueError("unsupported speech provider")
    try:
        key = read_private_key(key_path)
        primary = ElevenLabsStreamTTS(key, voice_id)
    except KeyFileError as exc:
        logger.info("rtc_speech stage=configure outcome=local_fallback reason=%s", exc.reason)
        return local
    except OSError:
        logger.info("rtc_speech stage=configure outcome=local_fallback reason=%s", "key_missing_or_symlink")
        return local
    except (ValueError, ElevenLabsError):
        logger.info("rtc_speech stage=configure outcome=local_fallback reason=%s", "invalid_config")
        return local
    return CloudFallbackTTS(primary, local)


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
        self._switch_lock = asyncio.Lock()
        self._switched = asyncio.Event()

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
    key_path: Path,
    language_code: str | None = None,
) -> Callable[[], StreamingRecognizer]:
    """Build the post-auth STT factory, failing open to ``local_factory`` when ElevenLabs cannot be configured."""
    if stt_provider == "local":
        return local_factory
    if stt_provider != "elevenlabs":
        raise ValueError("unsupported speech stt_provider")

    lang = language_code or None

    def _factory() -> StreamingRecognizer:
        local = local_factory()
        try:
            key = read_private_key(key_path)
            primary = ElevenLabsRealtimeSTT(key, language_code=lang)
        except KeyFileError as exc:
            logger.info("rtc_speech stage=stt_configure outcome=local_fallback reason=%s", exc.reason)
            return local
        except OSError:
            logger.info("rtc_speech stage=stt_configure outcome=local_fallback reason=%s", "key_missing_or_symlink")
            return local
        except (ValueError, ElevenLabsError):
            logger.info("rtc_speech stage=stt_configure outcome=local_fallback reason=%s", "invalid_config")
            return local
        return CloudFallbackSTT(primary, local)

    return _factory
