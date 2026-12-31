"""PCM helpers: signed 16-bit little-endian mono only. No provider's sample rate is assumed here."""

from __future__ import annotations

import math
import struct
import wave
from collections.abc import Iterator
from pathlib import Path

__all__ = ["AudioFormatError", "EnergyVAD", "frames", "normalize_rms", "read_wav", "resample", "resample_slices",
           "rms", "trim_silence", "write_wav"]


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


def trim_silence(
    pcm: bytes,
    rate: int,
    *,
    threshold: float = 150.0,
    frame_ms: int = 10,
    pad_ms: int = 20,
) -> bytes:
    """Trim leading and trailing silence from PCM16 mono audio, keeping a small edge pad.

    Uses ``min(threshold, peak_window_rms * 0.05)`` so normal speech trims quiet edges while
    quiet synthetic audio keeps its non-silent region intact. All-zero audio is returned unchanged."""
    samples = _samples(pcm)
    if rate <= 0:
        raise AudioFormatError("sample rate must be positive")
    if frame_ms <= 0 or pad_ms < 0:
        raise AudioFormatError("frame_ms must be positive and pad_ms non-negative")
    if not samples:
        return b""
    step = max(1, rate * frame_ms // 1000)
    window_rms: list[float] = []
    for start in range(0, len(samples), step):
        chunk = samples[start:start + step]
        window_rms.append(math.sqrt(sum(x * x for x in chunk) / len(chunk)))
    peak_rms = max(window_rms)
    if peak_rms <= 0.0:
        return pcm
    cutoff = min(float(threshold), peak_rms * 0.05)
    active = [idx for idx, val in enumerate(window_rms) if val >= cutoff]
    if not active:
        return pcm
    pad_samples = rate * pad_ms // 1000
    lo = max(0, active[0] * step - pad_samples)
    hi = min(len(samples), (active[-1] + 1) * step + pad_samples)
    return pcm[lo * 2:hi * 2]


def normalize_rms(pcm: bytes, *, target_rms: float = 3200.0, peak_limit: int = 30000) -> bytes:
    """Scale PCM16 mono audio to ``target_rms`` while capping peak amplitude at ``peak_limit``."""
    samples = _samples(pcm)
    if target_rms <= 0.0:
        raise AudioFormatError("target_rms must be positive")
    if not 1 <= peak_limit <= 32767:
        raise AudioFormatError("peak_limit must be in [1, 32767]")
    if not samples:
        return b""
    current_rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    if current_rms <= 0.0:
        return pcm
    max_abs = max(abs(x) for x in samples)
    gain = float(target_rms) / current_rms
    if max_abs > 0 and max_abs * gain > peak_limit:
        gain = peak_limit / max_abs
    return _pack([round(x * gain) for x in samples])


class EnergyVAD:
    """Adaptive-floor energy VAD with a minimum continuous-speech duration (barge-in detection)."""

    def __init__(
        self,
        *,
        threshold: float = 700.0,
        min_speech_ms: int = 400,
        rate: int = 16000,
        floor_ratio: float = 2.5,
        floor_alpha: float = 0.02,
        dip_tolerance_ms: int = 120,
        min_loud_ratio: float = 0.6,
        initial_floor: float | None = None,
    ) -> None:
        self.threshold = float(threshold)
        self.min_speech_ms = int(min_speech_ms)
        self.rate = int(rate)
        self.floor_ratio = float(floor_ratio)
        self.floor_alpha = float(floor_alpha)
        self.dip_tolerance_ms = max(0, int(dip_tolerance_ms))
        self.min_loud_ratio = float(min_loud_ratio)
        self._floor = 0.0 if initial_floor is None else max(0.0, float(initial_floor))
        self._floor_initialized = initial_floor is not None
        self._speech_ms = 0.0
        self._dip_ms = 0.0
        self._window_frames = 0
        self._loud_frames = 0
        self._last_rms = 0.0
        self._last_voice_energy = False
        self._onset_energies: list[float] = []
        self._triggered_energies: list[float] = []
        self._consecutive_false_alarms = 0

    @property
    def noise_floor(self) -> float:
        return self._floor

    @property
    def effective_threshold(self) -> float:
        return max(self.threshold, self._floor * self.floor_ratio)

    @property
    def voice_energy_threshold(self) -> float:
        """Lower threshold (above the adaptive floor, below the pause threshold) indicating recent voice energy."""
        return min(self.effective_threshold, max(200.0, self._floor * 1.5))

    @property
    def speech_ms(self) -> float:
        return self._speech_ms

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def last_voice_energy(self) -> bool:
        return self._last_voice_energy

    @property
    def loud_ratio(self) -> float:
        return (self._loud_frames / self._window_frames) if self._window_frames else 0.0

    def _update_floor(self, energy: float) -> None:
        if not self._floor_initialized:
            self._floor = energy
            self._floor_initialized = True
        else:
            self._floor += self.floor_alpha * (energy - self._floor)

    def update(self, frame: bytes) -> bool:
        duration_ms = len(frame) / 2 / self.rate * 1000
        energy = rms(frame)
        self._last_rms = energy
        # Check recent voice energy against the adaptive floor BEFORE this frame can raise the floor.
        self._last_voice_energy = energy >= self.voice_energy_threshold
        if energy >= self.effective_threshold:
            self._speech_ms += duration_ms
            self._dip_ms = 0.0
            self._window_frames += 1
            self._loud_frames += 1
            if len(self._onset_energies) < 200:
                self._onset_energies.append(energy)
            if self._triggered_energies and len(self._triggered_energies) < 200:
                self._triggered_energies.append(energy)
        else:
            self._update_floor(energy)
            if self._speech_ms > 0.0:
                self._dip_ms += duration_ms
                self._window_frames += 1
                if self._dip_ms > self.dip_tolerance_ms:
                    self._speech_ms = 0.0
                    self._dip_ms = 0.0
                    self._window_frames = 0
                    self._loud_frames = 0
                    self._onset_energies.clear()
            else:
                self._dip_ms = 0.0
                self._window_frames = 0
                self._loud_frames = 0
                self._onset_energies.clear()
        triggered = self._speech_ms >= self.min_speech_ms and self.loud_ratio >= self.min_loud_ratio
        if triggered and not self._triggered_energies:
            self._triggered_energies = list(self._onset_energies)
        return triggered

    def confirm_speech(self) -> None:
        """Reset consecutive false-alarm streak once real speech is confirmed."""
        self._consecutive_false_alarms = 0

    def reject_onset(self) -> None:
        """Called when a triggered onset was not confirmed as speech (false alarm).

        Learns the noise floor if the signal is still continuously elevated (steady ambient noise) OR
        after two false alarms in a row (repeated intermittent noise such as typing). A single transient
        impulse (e.g. one door slam) leaves the floor intact."""
        self._consecutive_false_alarms += 1
        steady = self._speech_ms > 0.0 and self._dip_ms == 0.0 and bool(self._onset_energies)
        repeated = self._consecutive_false_alarms >= 2 and bool(self._triggered_energies)
        if steady:
            for energy in self._onset_energies:
                self._update_floor(energy)
        elif repeated:
            mean_energy = sum(self._triggered_energies) / len(self._triggered_energies)
            needed_floor = min(mean_energy, max(mean_energy * 0.5, (mean_energy / self.floor_ratio) * 1.15))
            self._floor = max(self._floor, needed_floor)
            self._floor_initialized = True
        self._speech_ms = 0.0
        self._dip_ms = 0.0
        self._window_frames = 0
        self._loud_frames = 0
        self._onset_energies.clear()
        self._triggered_energies.clear()

    def reset(self) -> None:
        """Reset sustained-speech accumulation while keeping the learned ambient noise floor."""
        self._speech_ms = 0.0
        self._dip_ms = 0.0
        self._window_frames = 0
        self._loud_frames = 0
        self._onset_energies.clear()
        self._triggered_energies.clear()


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
