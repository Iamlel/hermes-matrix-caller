"""PROTOCOL-MOCK: ElevenLabs adapters against a local fake server speaking the documented WS message shapes
(verified 2026-10-31 from elevenlabs.io API reference). No API key, no network, no billing.
"""

import base64
import json
from urllib.parse import parse_qs, urlsplit

import pytest
import websockets

from matrix_caller.speech.elevenlabs import ElevenLabsError, ElevenLabsRealtimeSTT, ElevenLabsStreamTTS

KEY = "test-key-not-real"


async def test_realtime_stt_sends_pcm_chunks_and_yields_committed_transcripts():
    seen = {}

    async def server(ws):
        seen["path"] = ws.request.path
        seen["key"] = ws.request.headers.get("xi-api-key")
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "s", "config": {}}))
        msg = json.loads(await ws.recv())
        seen["chunk"] = msg
        await ws.send(json.dumps({"message_type": "partial_transcript", "text": "what did"}))
        await ws.send(json.dumps({"message_type": "committed_transcript", "text": "what did we decide"}))
        await ws.wait_closed()

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        stt = ElevenLabsRealtimeSTT(KEY, url=f"ws://127.0.0.1:{port}/v1/speech-to-text/realtime", language_code="en")
        await stt.start()
        await stt.feed(b"\x01\x00" * 320)
        assert await stt.next_final() == "what did we decide"
        await stt.close()
    q = parse_qs(urlsplit(seen["path"]).query)
    assert q["model_id"] == ["scribe_v2_realtime"] and q["audio_format"] == ["pcm_16000"]
    assert q["commit_strategy"] == ["vad"] and q["language_code"] == ["en"]
    assert q["vad_silence_threshold_secs"] == ["0.8"]
    assert KEY not in seen["path"] and seen["key"] == KEY  # key only in the header
    assert seen["chunk"]["message_type"] == "input_audio_chunk" and seen["chunk"]["commit"] is False
    assert seen["chunk"]["sample_rate"] == 16000
    assert base64.b64decode(seen["chunk"]["audio_base_64"]) == b"\x01\x00" * 320


async def test_realtime_stt_emits_partials_and_honours_vad_silence_threshold():
    seen = {}
    partials = []

    async def server(ws):
        seen["path"] = ws.request.path
        await ws.send(json.dumps({"message_type": "session_started", "session_id": "s", "config": {}}))
        await ws.send(json.dumps({"message_type": "partial_transcript", "text": "hold on"}))
        await ws.send(json.dumps({"message_type": "partial_transcript", "text": "hold on a second"}))
        await ws.send(json.dumps({"message_type": "committed_transcript", "text": "hold on a second"}))
        await ws.wait_closed()

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        stt = ElevenLabsRealtimeSTT(
            KEY,
            url=f"ws://127.0.0.1:{port}/v1/speech-to-text/realtime",
            vad_silence_threshold_secs=1.6,
        )
        stt.set_partial_callback(partials.append)
        await stt.start()
        assert await stt.next_final() == "hold on a second"
        assert stt.latest_partial == ""
        await stt.close()
    q = parse_qs(urlsplit(seen["path"]).query)
    assert q["vad_silence_threshold_secs"] == ["1.6"]
    assert partials == ["hold on", "hold on a second"]


async def test_realtime_stt_error_ends_stream_without_leaking_key():
    async def server(ws):
        await ws.send(json.dumps({"message_type": "auth_error", "error": "bad key"}))
        await ws.wait_closed()

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        stt = ElevenLabsRealtimeSTT(KEY, url=f"ws://127.0.0.1:{port}/x")
        await stt.start()
        assert await stt.next_final() is None
        assert stt.error == "auth_error" and KEY not in repr(stt)
        await stt.close()


async def test_stream_tts_protocol_and_pcm_output():
    seen = {"msgs": []}

    async def server(ws):
        seen["path"] = ws.request.path
        seen["key"] = ws.request.headers.get("xi-api-key")
        for _ in range(3):
            seen["msgs"].append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"audio": base64.b64encode(b"\x02\x00" * 100).decode(), "isFinal": False}))
        await ws.send(json.dumps({"audio": base64.b64encode(b"\x03\x00" * 50).decode()}))
        await ws.send(json.dumps({"audio": None, "isFinal": True}))
        await ws.wait_closed()

    async with websockets.serve(server, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        tts = ElevenLabsStreamTTS(KEY, "voice123", base_url=f"ws://127.0.0.1:{port}")
        pcm = b"".join([c async for c in tts.synthesize("See you at six.")])
    assert pcm == b"\x02\x00" * 100 + b"\x03\x00" * 50
    assert urlsplit(seen["path"]).path == "/v1/text-to-speech/voice123/stream-input"
    q = parse_qs(urlsplit(seen["path"]).query)
    assert q["output_format"] == ["pcm_16000"] and KEY not in seen["path"] and seen["key"] == KEY
    init, text, close = seen["msgs"]
    assert init["text"] == " " and text == {"text": "See you at six. ", "flush": True} and close == {"text": ""}


def test_adapters_refuse_missing_key_and_bad_voice():
    with pytest.raises(ElevenLabsError):
        ElevenLabsRealtimeSTT("")
    with pytest.raises(ElevenLabsError):
        ElevenLabsStreamTTS("k", "../etc")
