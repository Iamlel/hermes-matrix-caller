"""ElevenLabs post-auth speech: realtime STT and TTS stream-input, outbound WebSockets only.

Never used before the caller is authenticated (the controller creates these only after the grant). The API
key travels only in the ``xi-api-key`` header, never in a URL or log line. Message shapes follow the
ElevenLabs API reference (checked 2026-10-31): ``/v1/speech-to-text/realtime`` (``input_audio_chunk`` /
``committed_transcript``) and ``/v1/text-to-speech/{voice_id}/stream-input`` (``text``/``flush``,
``audio``/``isFinal``). Live behavior, latency and billing are unverified until an approved paid test.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
from collections.abc import AsyncGenerator, Callable
from typing import Any
from urllib.parse import urlencode

__all__ = ["ElevenLabsError", "ElevenLabsRealtimeSTT", "ElevenLabsStreamTTS"]

_ERROR_TYPES = frozenset({
    "error", "auth_error", "quota_exceeded", "commit_throttled", "unaccepted_terms", "rate_limited",
    "queue_overflow", "resource_exhausted", "session_time_limit_exceeded", "input_error", "invalid_request",
    "chunk_size_exceeded", "insufficient_audio_activity", "transcriber_error"})
_VOICE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ElevenLabsError(RuntimeError):
    pass


def _connect(url: str, key: str) -> Any:
    import websockets

    return websockets.connect(url, additional_headers={"xi-api-key": key}, max_size=2**22, open_timeout=10)


class ElevenLabsRealtimeSTT:
    sample_rate = 16000

    def __init__(self, api_key: str, *, url: str = "wss://api.elevenlabs.io/v1/speech-to-text/realtime",
                 model_id: str = "scribe_v2_realtime", language_code: str | None = None,
                 vad_silence_threshold_secs: float = 0.8,
                 on_partial: Callable[[str], None] | None = None) -> None:
        if not api_key:
            raise ElevenLabsError("ELEVENLABS_API_KEY is not set")
        self._key = api_key
        self.vad_silence_threshold_secs = float(vad_silence_threshold_secs)
        query = {"model_id": model_id, "audio_format": "pcm_16000", "commit_strategy": "vad",
                 "vad_silence_threshold_secs": str(self.vad_silence_threshold_secs), "enable_logging": "false"}
        if language_code:
            query["language_code"] = language_code
        self._url = f"{url}?{urlencode(query)}"
        self._ws: Any = None
        self._reader: asyncio.Task[None] | None = None
        self._finals: asyncio.Queue[str | None] = asyncio.Queue()
        self._on_partial: Callable[[str], None] | None = on_partial
        self.latest_partial: str = ""
        self.error: str | None = None

    def set_partial_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_partial = callback

    def __repr__(self) -> str:
        return f"ElevenLabsRealtimeSTT(error={self.error!r})"

    async def start(self) -> None:
        self._ws = await _connect(self._url, self._key)
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                kind = msg.get("message_type")
                if kind in ("committed_transcript", "committed_transcript_with_timestamps"):
                    self.latest_partial = ""
                    text = msg.get("text")
                    if isinstance(text, str) and text.strip():
                        await self._finals.put(text.strip())
                elif kind == "partial_transcript":
                    text = msg.get("text")
                    if isinstance(text, str):
                        cleaned = text.strip()
                        self.latest_partial = cleaned
                        if cleaned and self._on_partial is not None:
                            with contextlib.suppress(Exception):
                                self._on_partial(cleaned)
                elif kind in _ERROR_TYPES:
                    self.error = str(kind)
                    break
        except Exception as exc:
            self.error = self.error or type(exc).__name__
        finally:
            await self._finals.put(None)

    async def feed(self, pcm: bytes) -> None:
        if self._ws is None or self.error:
            return
        await self._ws.send(json.dumps({"message_type": "input_audio_chunk",
                                        "audio_base_64": base64.b64encode(pcm).decode(),
                                        "commit": False, "sample_rate": self.sample_rate}))

    async def next_final(self) -> str | None:
        return await self._finals.get()

    async def close(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader


class ElevenLabsStreamTTS:
    sample_rate = 16000

    def __init__(self, api_key: str, voice_id: str, *, base_url: str = "wss://api.elevenlabs.io",
                 model_id: str = "eleven_flash_v2_5") -> None:
        if not api_key:
            raise ElevenLabsError("ELEVENLABS_API_KEY is not set")
        if not _VOICE_ID.match(voice_id or ""):
            raise ElevenLabsError("speech.voice_id must be a plain ElevenLabs voice id")
        self._key = api_key
        query = urlencode({"model_id": model_id, "output_format": "pcm_16000", "enable_logging": "false",
                           "inactivity_timeout": "20"})
        self._url = f"{base_url}/v1/text-to-speech/{voice_id}/stream-input?{query}"

    def __repr__(self) -> str:
        return "ElevenLabsStreamTTS()"

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        async with _connect(self._url, self._key) as ws:
            await ws.send(json.dumps({"text": " "}))
            await ws.send(json.dumps({"text": text.strip() + " ", "flush": True}))
            await ws.send(json.dumps({"text": ""}))
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("error"):
                    raise ElevenLabsError("TTS stream reported an error")
                audio = msg.get("audio")
                if isinstance(audio, str) and audio:
                    yield base64.b64decode(audio, validate=True)
                if msg.get("isFinal") is True or msg.get("is_final") is True:
                    return
        raise ElevenLabsError("TTS stream ended without a final marker")
