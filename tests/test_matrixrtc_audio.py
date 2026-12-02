import asyncio
from types import SimpleNamespace

import pytest

from matrix_caller.config import Recipient
from matrix_caller.transport import matrixrtc


@pytest.mark.asyncio
async def test_continuous_native_mic_cannot_fill_queue_before_answer(monkeypatch, caplog):
    early_drained = asyncio.Event()
    answer_complete = asyncio.Event()
    late_drained = asyncio.Event()
    overflow = asyncio.Event()
    early = bytes(1920)
    late = b"\x01\x00" * 960

    async def rendezvous(call):
        await answer_complete.wait()

    class Stream:
        async def __aiter__(self):
            for _ in range(20):
                yield SimpleNamespace(frame=SimpleNamespace(data=early))
            early_drained.set()
            await answer_complete.wait()
            yield SimpleNamespace(frame=SimpleNamespace(data=late))
            late_drained.set()
            await overflow.wait()
            for _ in range(17):
                yield SimpleNamespace(frame=SimpleNamespace(data=late))

        async def aclose(self):
            return None

    monkeypatch.setattr(matrixrtc.MatrixCall, "_run", rendezvous)
    monkeypatch.setattr(matrixrtc.rtc, "AudioStream", lambda *args, **kwargs: Stream())
    call = matrixrtc.MatrixCall(SimpleNamespace(bot_id="@bot:lab"), Recipient("qa", "@qa:lab", "!room", "IOS", "native"))
    reader = asyncio.create_task(call._receive(object()))
    startup = asyncio.create_task(early_drained.wait())
    try:
        finished, _ = await asyncio.wait((startup, reader), timeout=2, return_when=asyncio.FIRST_COMPLETED)
        assert finished
        assert not call.ended, call.events.get_nowait().detail
        assert call.audio_in.empty()
        assert call.events.empty()
        call.emit("answered")
        answer_complete.set()
        await asyncio.wait_for(late_drained.wait(), 2)
        assert call.events.get_nowait().kind == "answered"
        assert call.audio_in.get_nowait().pcm == late
        assert call.audio_in.empty()
        with caplog.at_level("INFO", logger=matrixrtc.logger.name):
            overflow.set()
            await asyncio.wait_for(reader, 2)
        failure = call.events.get_nowait()
        assert failure.kind == "failed" and failure.detail == "audio receiver overloaded"
        assert "outcome=failed decision=audio receiver overloaded" in caplog.text
    finally:
        reader.cancel()
        startup.cancel()
        call._worker.cancel()
        await asyncio.gather(reader, startup, call._worker, return_exceptions=True)
