"""Speech adapter contracts, the local pre-auth prompt pack, and the guarded synthesis choke point."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Protocol

from ..audio import AudioFormatError, read_wav
from ..policy import InfoPolicy, SpeechVerdict

__all__ = ["DigitRecognizer", "GuardedSynthesizer", "PromptPack", "PromptPackError", "SpeechTruncated",
           "StreamingRecognizer", "Synthesizer"]


class SpeechTruncated(Exception):
    """Raised by a streaming synthesizer when a reply stopped after audio had already played (provider fault
    or stall mid-reply). ``heard_chars`` is a lower bound on the characters the caller heard. The controller
    records the reply as interrupted with that prefix; it never replays. Legacy synthesizers never raise it."""

    def __init__(self, heard_chars: int = 0) -> None:
        super().__init__("speech truncated")
        self.heard_chars = max(0, int(heard_chars))


class Synthesizer(Protocol):
    """Post-auth TTS. Yields PCM16 mono chunks at ``sample_rate``."""

    sample_rate: int

    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...


class StreamingRecognizer(Protocol):
    """Post-auth conversational STT. ``feed`` takes PCM16 mono at ``sample_rate``; ``next_final`` returns
    the next finalized utterance (``None`` when the stream ended)."""

    sample_rate: int

    async def start(self) -> None: ...
    async def feed(self, pcm: bytes) -> None: ...
    async def next_final(self) -> str | None: ...
    async def close(self) -> None: ...


class DigitRecognizer(Protocol):
    """Pre-auth, LOCAL recognizer for the spoken answer. ``accept`` returns final text at utterance end."""

    sample_rate: int

    def accept(self, pcm: bytes) -> str | None: ...
    def reset(self) -> None: ...


class PromptPackError(ValueError):
    pass


class PromptPack:
    """Locally stored clips for everything said before authentication: a generic announcement, retry and
    goodbye lines, and digits 0-9 to read the fresh challenge. Rendered once at setup; per-call challenges
    are assembled locally, so no third party sees them and nothing private is spoken pre-auth."""

    REQUIRED = ("announce", "retry", "sorry", "goodbye", "verified", *(f"digit_{d}" for d in range(10)))
    INPUT_GAP_MS = 650

    def __init__(self, clips: dict[str, bytes], rate: int) -> None:
        self._clips = clips
        self.rate = rate

    @classmethod
    def load(cls, directory: Path | str) -> PromptPack:
        directory = Path(directory)
        missing = [n for n in cls.REQUIRED if not (directory / f"{n}.wav").is_file()]
        if missing:
            raise PromptPackError(f"prompt pack is missing clips: {missing}")
        clips: dict[str, bytes] = {}
        rates = set()
        for name in cls.REQUIRED:
            try:
                pcm, rate = read_wav(directory / f"{name}.wav")
            except (AudioFormatError, OSError, EOFError) as exc:
                raise PromptPackError(f"bad clip {name}: {exc}") from None
            clips[name] = pcm
            rates.add(rate)
        if len(rates) != 1:
            raise PromptPackError("all prompt clips must share one sample rate")
        return cls(clips, rates.pop())

    def clip(self, name: str) -> bytes:
        if name not in self._clips:
            raise PromptPackError(f"unknown clip {name}")
        return self._clips[name]

    def digits(self, digits: str) -> bytes:
        if not digits.isascii() or not digits.isdigit():
            raise PromptPackError("only digits can be spoken from the prompt pack")
        return b"".join(self._clips[f"digit_{d}"] for d in digits)

    def challenge(self, inputs: Iterable[str]) -> bytes:
        pause = bytes(2 * (self.rate * self.INPUT_GAP_MS // 1000))
        return pause.join(self.digits(group) for group in inputs)


class GuardedSynthesizer:
    """The only post-auth path to a TTS provider: every text passes ``InfoPolicy.speakable`` first, and a
    withheld text is replaced by the redirect line before the provider ever sees it."""

    def __init__(self, synth: Synthesizer, info: InfoPolicy) -> None:
        self._synth = synth
        self._info = info

    @property
    def sample_rate(self) -> int:
        return self._synth.sample_rate

    async def prepare(self, text: str) -> tuple[SpeechVerdict, AsyncIterator[bytes]]:
        verdict = self._info.speakable(text)
        return verdict, self._synth.synthesize(verdict.text) if verdict.text else _silent()


async def _silent() -> AsyncIterator[bytes]:
    yield b""
