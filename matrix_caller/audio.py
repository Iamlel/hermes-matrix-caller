"""PCM helpers: signed 16-bit little-endian mono only. No provider's sample rate is assumed here."""

from __future__ import annotations

import math
import struct
import wave
from collections.abc import Iterator
from pathlib import Path

__all__ = ["AudioFormatError", "EnergyVAD", "frames", "read_wav", "resample", "resample_slices", "rms", "write_wav"]


class AudioFormatError(ValueError):
    pass


def _samples(pcm: bytes) -> tuple[int, ...]:
    if len(pcm) % 2:
        raise AudioFormatError("PCM16 data must have an even byte length")
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


def _pack(samples: list[int]) -> bytes:
    return struct.pack(f"<{len(samples)}h", *(max(-32768, min(32767, s)) for s in samples))


def resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Integer-ratio downsampling uses a box filter then decimation; everything else linear interpolation."""
    s = _samples(pcm)
    if src_rate <= 0 or dst_rate <= 0:
        raise AudioFormatError("sample rates must be positive")
    if src_rate == dst_rate or not s:
        return pcm
    if src_rate % dst_rate == 0:
        k = src_rate // dst_rate
        return _pack([sum(s[i:i + k]) // k for i in range(0, len(s) - len(s) % k, k)])
    n_out = len(s) * dst_rate // src_rate
    step = src_rate / dst_rate
    out: list[int] = []
    last = len(s) - 1
    for i in range(n_out):
        pos = i * step
        j = int(pos)
        frac = pos - j
        nxt = s[j + 1] if j < last else s[last]
        out.append(round(s[j] * (1 - frac) + nxt * frac))
    return _pack(out)


def resample_slices(pcm: bytes, src_rate: int, dst_rate: int, *, ms: int = 20,
                    frames_per_slice: int = 10) -> Iterator[bytes]:
    """``resample`` in bounded pieces so a long buffer never blocks the caller for long.

    Every piece but the last covers a whole number of ``ms`` output frames, so ``frames`` adds no padding
    mid-buffer. Each upsampled piece borrows one input sample from the next, so interpolation runs across
    slice joins as it would over the whole buffer. Rates without an exact per-frame input length, and all
    downsampling, keep a single whole-buffer ``resample``."""
    if len(pcm) % 2:
        raise AudioFormatError("PCM16 data must have an even byte length")
    if src_rate <= 0 or dst_rate <= 0:
        raise AudioFormatError("sample rates must be positive")
    per_frame = src_rate * ms
    if src_rate == dst_rate or src_rate >= dst_rate or per_frame % 1000 or not pcm:
        yield resample(pcm, src_rate, dst_rate)
        return
    step = per_frame // 1000 * frames_per_slice * 2  # input bytes per slice
    want = dst_rate * ms // 1000 * frames_per_slice * 2  # output bytes per slice
    for start in range(0, len(pcm), step):
        piece = pcm[start:start + step]
        if len(piece) < step:
            yield resample(piece, src_rate, dst_rate)
            return
        yield resample(piece + pcm[start + step:start + step + 2], src_rate, dst_rate)[:want]


def frames(pcm: bytes, rate: int, ms: int = 20) -> list[bytes]:
    _samples(pcm)
    size = rate * ms // 1000 * 2
    chunks = [pcm[i:i + size] for i in range(0, len(pcm), size)]
    if chunks and len(chunks[-1]) < size:
        chunks[-1] = chunks[-1] + b"\x00" * (size - len(chunks[-1]))
    return chunks


def rms(pcm: bytes) -> float:
    s = _samples(pcm)
    return math.sqrt(sum(x * x for x in s) / len(s)) if s else 0.0


class EnergyVAD:
    """Energy threshold with a minimum continuous-speech duration (barge-in detection)."""

    def __init__(self, *, threshold: float = 700.0, min_speech_ms: int = 120, rate: int = 16000) -> None:
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.rate = rate
        self._speech_ms = 0.0

    def update(self, frame: bytes) -> bool:
        duration_ms = len(frame) / 2 / self.rate * 1000
        self._speech_ms = self._speech_ms + duration_ms if rms(frame) >= self.threshold else 0.0
        return self._speech_ms >= self.min_speech_ms

    def reset(self) -> None:
        self._speech_ms = 0.0


def read_wav(path: Path | str) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getcomptype() != "NONE":
            raise AudioFormatError(f"{Path(path).name}: need mono 16-bit PCM WAV")
        return w.readframes(w.getnframes()), w.getframerate()


def write_wav(path: Path | str, pcm: bytes, rate: int) -> None:
    _samples(pcm)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
