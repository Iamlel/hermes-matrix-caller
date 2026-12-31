"""CPU-only Vosk: restricted digit decoding for auth, independent post-auth recognizer."""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
from collections.abc import Callable
from pathlib import Path

__all__ = ["DIGIT_GRAMMAR", "VoskDigitRecognizer", "VoskConversation", "load_model"]

DIGIT_GRAMMAR = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "[unk]"]


def load_model(path: Path):
    from vosk import Model, SetLogLevel

    if not path.is_dir():
        raise FileNotFoundError("configured Vosk model directory not found")
    SetLogLevel(-1)
    return Model(str(path))


class VoskDigitRecognizer:
    sample_rate = 16000

    def __init__(self, model, *, allow_oh: bool = False) -> None:
        self._model = model
        self._grammar = json.dumps([*DIGIT_GRAMMAR, "oh"] if allow_oh else DIGIT_GRAMMAR)
        self.reset()

    def accept(self, pcm: bytes) -> str | None:
        if self._rec.AcceptWaveform(pcm):
            text = json.loads(self._rec.Result()).get("text", "")
            return text.replace("[unk]", "unknown").strip() or None
        return None

    def reset(self) -> None:
        from vosk import KaldiRecognizer

        self._rec = KaldiRecognizer(self._model, self.sample_rate, self._grammar)


class VoskConversation:
    """Open-vocabulary decoding on one worker thread that owns the recognizer, so a slow frame or endpoint
    never stalls the media loop. ``feed`` only enqueues; a full backlog or failed decode raises from ``feed``
    so the caller fails closed, as an overloaded recognizer did before."""

    sample_rate = 16000

    def __init__(self, model, *, max_backlog_frames: int = 100,
                 on_partial: Callable[[str], None] | None = None) -> None:  # 2 s of 20 ms frames
        self._model = model
        self._finals: asyncio.Queue[str | None] = asyncio.Queue(maxsize=16)
        self._input: queue.Queue[bytes | None] = queue.Queue(maxsize=max_backlog_frames)
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_partial: Callable[[str], None] | None = on_partial
        self.latest_partial: str = ""
        self._error: str | None = None
        self._closed = False

    def set_partial_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_partial = callback

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        ready: asyncio.Future[None] = self._loop.create_future()
        self._thread = threading.Thread(target=self._work, args=(ready,), name="vosk-conversation", daemon=True)
        self._thread.start()
        await ready

    def _post(self, callback, *args) -> None:
        assert self._loop is not None
        with contextlib.suppress(RuntimeError):  # loop already closed: nothing is waiting any more
            self._loop.call_soon_threadsafe(callback, *args)

    def _work(self, ready: asyncio.Future[None]) -> None:
        def settle(error: BaseException | None) -> None:
            if ready.done():
                return
            if error is not None:
                ready.set_exception(error)
            else:
                ready.set_result(None)

        try:  # any failure before the loop settles start(), so a call never waits on a dead worker
            from vosk import KaldiRecognizer

            rec = KaldiRecognizer(self._model, self.sample_rate)
        except BaseException as exc:
            self._post(settle, exc if isinstance(exc, Exception) else RuntimeError("recognizer worker stopped"))
            return
        self._post(settle, None)
        last_partial = ""
        while (pcm := self._input.get()) is not None:
            try:
                if rec.AcceptWaveform(pcm):
                    last_partial = ""
                    text = json.loads(rec.Result()).get("text", "").strip()
                    if text:
                        self._post(self._final, text)
                elif hasattr(rec, "PartialResult"):
                    partial = json.loads(rec.PartialResult()).get("partial", "").strip()
                    if partial != last_partial:
                        last_partial = partial
                        if partial:
                            self._post(self._partial, partial)
            except Exception:
                self._error = "post-auth recognizer failed"
                return

    def _partial(self, text: str) -> None:
        if self._closed:
            return
        self.latest_partial = text
        if self._on_partial is not None:
            with contextlib.suppress(Exception):
                self._on_partial(text)

    def _final(self, text: str) -> None:
        if self._closed:
            return
        self.latest_partial = ""
        try:
            self._finals.put_nowait(text)
        except asyncio.QueueFull:
            self._error = "post-auth recognizer finals overflowed"

    async def feed(self, pcm: bytes) -> None:
        if self._error is not None:
            raise RuntimeError(self._error)
        if self._thread is None or self._closed:
            return
        try:
            self._input.put_nowait(pcm)
        except queue.Full:
            self._error = "post-auth recognizer backlog full"
            raise RuntimeError(self._error) from None

    async def next_final(self) -> str | None:
        return await self._finals.get()

    async def close(self) -> None:
        try:
            if not self._closed:
                self._closed = True
                if self._thread is not None:
                    while True:  # drop the backlog so the stop marker always fits
                        try:
                            self._input.get_nowait()
                        except queue.Empty:
                            break
                    self._input.put_nowait(None)
                    await asyncio.to_thread(self._thread.join, 2.0)
        finally:
            while not self._finals.empty():
                self._finals.get_nowait()
            self._finals.put_nowait(None)
