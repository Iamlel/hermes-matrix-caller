"""Rootlessly provisioned local TTS and fixed non-sensitive pre-auth prompts."""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterator
from pathlib import Path

from ..audio import write_wav

DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
PROMPTS = {
    "announce": "This is a private voice check. Apply your rule to the digits you hear next. Then say your answer, one digit at a time.",
    "retry": "That did not match. Listen to the new digits.",
    "sorry": "I could not understand those digits. Listen again.",
    "goodbye": "I could not verify this call. Goodbye.",
    "verified": "Thank you. The voice check passed.",
    **{f"digit_{digit}": word for digit, word in enumerate(DIGITS)},
}


class EspeakLocal:
    sample_rate = 22050

    def __init__(self, root: Path) -> None:
        self._binary = root / "usr/bin/espeak-ng"
        self._library = root / "usr/lib/x86_64-linux-gnu"
        if not self._binary.is_file() or not (self._library / "espeak-ng-data").is_dir():
            raise FileNotFoundError("configured local eSpeak NG installation not found")

    async def pcm(self, text: str, *, rate: int = 145) -> bytes:
        process = await asyncio.create_subprocess_exec(
            str(self._binary), "--stdin", "--stdout", f"--path={self._library}", "-v", "en-us", "-s", str(rate),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            env={"LD_LIBRARY_PATH": str(self._library), "LANG": "C.UTF-8"},
        )
        try:
            out, _ = await asyncio.wait_for(process.communicate(text.encode("utf-8")), 8)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if process.returncode != 0:
            raise RuntimeError("local synthesis failed")
        with wave.open(io.BytesIO(out), "rb") as audio:
            if (audio.getframerate(), audio.getsampwidth(), audio.getnchannels()) != (self.sample_rate, 2, 1):
                raise RuntimeError("unexpected output format from local synthesis")
            return audio.readframes(audio.getnframes())

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        if text:
            yield await self.pcm(text[:4000])


async def prepare_prompts(synth: EspeakLocal, directory: Path) -> None:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, text in PROMPTS.items():
        pcm = await synth.pcm(text, rate=165 if name.startswith("digit_") else 145)
        if name == "announce":
            pcm += bytes(synth.sample_rate * 2)
        write_wav(directory / f"{name}.wav", pcm, synth.sample_rate)
