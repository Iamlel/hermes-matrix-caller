"""Local spoken acknowledgement, greeting, and hold clips played post-auth.

Clips are rendered once offline by ``matrix-caller-controller render-acks`` into a private local
directory (0700 dir, 0600 mono 16-bit PCM WAV files) and read only from disk during calls: no
network, no provider, and no speech guard (fixed neutral phrases, never model output).
"""

from __future__ import annotations

import io
import logging
import os
import random
import stat
import wave
from dataclasses import dataclass
from pathlib import Path

from ..audio import AudioFormatError, normalize_rms, trim_silence
from .base import Synthesizer
from .fallback import CLOUD_TIMEOUT_S, collect_pcm

logger = logging.getLogger(__name__)

__all__ = [
    "ACK_PHRASES",
    "GREETING_PHRASES",
    "HOLD_PHRASES",
    "MAX_ACK_DURATION_S",
    "RENDER_PHRASES",
    "TARGET_ACK_RMS",
    "WARN_ACK_DURATION_S",
    "AckClip",
    "AckPack",
    "AckPackError",
    "GreetingPack",
    "load_ack_pack",
    "load_greeting_pack",
    "render_ack_clips",
]

#: Fixed neutral short spoken phrases (each under ~0.8 s). Never model output.
ACK_PHRASES: tuple[tuple[str, str], ...] = (
    ("ack_0", "Mm."),
    ("ack_1", "Mhm."),
    ("ack_2", "Okay."),
    ("ack_3", "Right."),
    ("ack_4", "Got it."),
    ("ack_5", "Hmm, one sec."),
)

#: Fixed short spoken greetings for owner-started calls (each <= ~1.0 s). Never model output.
GREETING_PHRASES: tuple[tuple[str, str], ...] = (
    ("greet_0", "Go ahead."),
    ("greet_1", "What's up?"),
    ("greet_2", "I'm listening."),
    ("greet_3", "Yeah?"),
    ("greet_4", "I'm here."),
)

#: Fixed short hold phrases played before the model opener on Hermes-started (ring/rendezvous/news) calls.
HOLD_PHRASES: tuple[tuple[str, str], ...] = (
    ("hold_0", "Hey, one sec."),
)

#: All fixed local clips rendered together in one ``render-acks`` run.
RENDER_PHRASES: tuple[tuple[str, str], ...] = ACK_PHRASES + GREETING_PHRASES + HOLD_PHRASES

#: Target active RMS (~ -20 dBFS) matching conversational TTS loudness.
TARGET_ACK_RMS: float = 3200.0
_MAX_ACK_FILE_BYTES: int = 1 << 20
#: Hard maximum loaded clip duration (s); longer clips are refused so an ack cannot stall a reply.
MAX_ACK_DURATION_S: float = 1.2
#: Soft duration threshold (s) above which ``render-acks`` logs a warning (name + duration only).
WARN_ACK_DURATION_S: float = 0.8


class AckPackError(ValueError):
    """Invalid, missing, or unwriteable acknowledgement clips. ``reason`` is a fixed metadata-only code."""

    def __init__(
        self,
        reason: str,
        detail: str | None = None,
        *,
        rendered: list[tuple[str, float]] | None = None,
        failures: list[tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.rendered: list[tuple[str, float]] = list(rendered) if rendered is not None else []
        self.failures: list[tuple[str, str]] = list(failures) if failures is not None else []


@dataclass(frozen=True)
class AckClip:
    index: int
    name: str
    pcm: bytes
    rate: int
    phrase: str = ""

    @property
    def duration_s(self) -> float:
        return (len(self.pcm) / 2 / self.rate) if self.rate > 0 else 0.0


def _read_ack_wav(path: Path) -> tuple[bytes, int]:
    """Read one mono 16-bit PCM WAV regular file without following symlinks."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise AckPackError("bad_clip", f"{path.name} cannot be opened") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or info.st_size > _MAX_ACK_FILE_BYTES:
            raise AckPackError("bad_clip", f"{path.name} must be a regular bounded WAV file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            raw = handle.read(_MAX_ACK_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _MAX_ACK_FILE_BYTES:
        raise AckPackError("bad_clip", f"{path.name} exceeds size limit")
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getcomptype() != "NONE":
                raise AckPackError("bad_clip", f"{path.name} must be mono 16-bit PCM WAV")
            rate = w.getframerate()
            pcm = w.readframes(w.getnframes())
    except AckPackError:
        raise
    except (wave.Error, EOFError, OSError):
        raise AckPackError("bad_clip", f"{path.name} is not a valid WAV file") from None
    if rate <= 0 or not pcm or len(pcm) % 2:
        raise AckPackError("bad_clip", f"{path.name} contains invalid PCM")
    duration_s = len(pcm) / 2 / rate
    if duration_s > MAX_ACK_DURATION_S:
        raise AckPackError("too_long", f"{path.name} exceeds maximum ack duration")
    return pcm, rate


def _encode_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _load_phrase_set(
    path: Path,
    phrases: tuple[tuple[str, str], ...],
    *,
    log_kind: str,
) -> tuple[list[AckClip], str | None]:
    """Read known WAV files for ``phrases`` inside ``path``, isolating per-clip failures."""
    clips: list[AckClip] = []
    bad_reason: str | None = None
    for idx, (stem, phrase) in enumerate(phrases):
        wav_path = path / f"{stem}.wav"
        if not wav_path.exists() and not wav_path.is_symlink():
            continue
        try:
            pcm, rate = _read_ack_wav(wav_path)
        except AckPackError as exc:
            bad_reason = bad_reason or exc.reason
            logger.warning("rtc_turns %s=clip_skipped clip=%d reason=%s", log_kind, idx, exc.reason)
            continue
        clips.append(AckClip(index=idx, name=wav_path.name, pcm=pcm, rate=rate, phrase=phrase))
    return clips, bad_reason


class AckPack:
    """In-memory set of local acknowledgement clips loaded once from disk."""

    def __init__(self, clips: tuple[AckClip, ...], *, rng: random.Random | None = None) -> None:
        if not clips:
            raise AckPackError("no_clips", "ack pack requires at least one clip")
        self._clips = clips
        self._rng = rng or random.Random()

    @property
    def clips(self) -> tuple[AckClip, ...]:
        return self._clips

    def __len__(self) -> int:
        return len(self._clips)

    def choose(self, *, exclude_index: int | None = None) -> AckClip:
        """Select a random clip without repeating ``exclude_index`` when more than one clip is loaded."""
        if len(self._clips) == 1:
            return self._clips[0]
        candidates = [c for c in self._clips if c.index != exclude_index]
        if not candidates:
            candidates = list(self._clips)
        return self._rng.choice(candidates)

    @classmethod
    def load(cls, directory: Path | str, *, rng: random.Random | None = None) -> AckPack:
        path = Path(directory)
        if path.is_symlink() or not path.is_dir():
            raise AckPackError("dir_missing", "ack clip directory is missing")
        clips, bad_reason = _load_phrase_set(path, ACK_PHRASES, log_kind="ack")
        if not clips:
            if bad_reason is not None:
                raise AckPackError(bad_reason, "no valid ack clips found")
            raise AckPackError("no_clips", "ack clip directory contains no known ack WAV files")
        return cls(tuple(clips), rng=rng)


def load_ack_pack(directory: Path | str, *, rng: random.Random | None = None) -> AckPack | None:
    """Load local ack clips, silently disabling acks with one metadata-only log line on any defect."""
    try:
        return AckPack.load(directory, rng=rng)
    except AckPackError as exc:
        logger.warning("rtc_turns ack=disabled reason=%s", exc.reason)
        return None
    except Exception:
        logger.warning("rtc_turns ack=disabled reason=io_error")
        return None


class GreetingPack:
    """In-memory set of local instant greeting (``greet_*``) and hold (``hold_*``) clips loaded from disk."""

    def __init__(
        self,
        *,
        greetings: AckPack | None = None,
        holds: AckPack | None = None,
    ) -> None:
        if greetings is None and holds is None:
            raise AckPackError("no_clips", "greeting pack requires at least one greeting or hold clip")
        self._greetings = greetings
        self._holds = holds

    @property
    def greetings(self) -> AckPack | None:
        return self._greetings

    @property
    def holds(self) -> AckPack | None:
        return self._holds

    def choose_greeting(self, *, exclude_index: int | None = None) -> AckClip | None:
        return self._greetings.choose(exclude_index=exclude_index) if self._greetings is not None else None

    def choose_hold(self, *, exclude_index: int | None = None) -> AckClip | None:
        return self._holds.choose(exclude_index=exclude_index) if self._holds is not None else None

    @classmethod
    def load(cls, directory: Path | str, *, rng: random.Random | None = None) -> GreetingPack:
        path = Path(directory)
        if path.is_symlink() or not path.is_dir():
            raise AckPackError("dir_missing", "greeting clip directory is missing")
        greet_clips, greet_bad = _load_phrase_set(path, GREETING_PHRASES, log_kind="greeting")
        hold_clips, hold_bad = _load_phrase_set(path, HOLD_PHRASES, log_kind="hold")
        greet_pack = AckPack(tuple(greet_clips), rng=rng) if greet_clips else None
        hold_pack = AckPack(tuple(hold_clips), rng=rng) if hold_clips else None
        if greet_pack is None and hold_pack is None:
            reason = greet_bad or hold_bad or "no_clips"
            raise AckPackError(reason, "greeting clip directory contains no valid greeting or hold WAV files")
        if greet_pack is None:
            logger.warning("rtc_turns greeting=inbound_disabled reason=%s", greet_bad or "no_clips")
        if hold_pack is None:
            logger.warning("rtc_turns greeting=hold_disabled reason=%s", hold_bad or "no_clips")
        return cls(greetings=greet_pack, holds=hold_pack)


def load_greeting_pack(directory: Path | str, *, rng: random.Random | None = None) -> GreetingPack | None:
    """Load local greeting and hold clips, falling back cleanly with one metadata-only log line on defect."""
    try:
        return GreetingPack.load(directory, rng=rng)
    except AckPackError as exc:
        logger.warning("rtc_turns greeting=disabled reason=%s", exc.reason)
        return None
    except Exception:
        logger.warning("rtc_turns greeting=disabled reason=io_error")
        return None


async def _render_single_clip(
    name: str,
    text: str,
    synth: Synthesizer,
    rate: int,
    *,
    target_rms: float,
    timeout_s: float,
) -> tuple[bytes, float]:
    """Synthesize, trim, and RMS-normalise one clip. Raises ``AckPackError`` on failure."""
    try:
        pcm = await collect_pcm(synth, text, timeout_s=timeout_s)
    except Exception:
        raise AckPackError("synth_failed", f"{name}.wav synthesis failed") from None
    try:
        trimmed = trim_silence(pcm, rate)
        normalised = normalize_rms(trimmed, target_rms=target_rms)
    except AudioFormatError as exc:
        raise AckPackError("bad_clip", str(exc)) from None
    if not normalised or len(normalised) % 2:
        raise AckPackError("bad_clip", f"{name}.wav rendered empty audio")
    duration_s = len(normalised) / 2 / rate
    return normalised, duration_s


async def render_ack_clips(
    directory: Path | str,
    synth: Synthesizer,
    *,
    phrases: tuple[tuple[str, str], ...] = ACK_PHRASES,
    force: bool = False,
    target_rms: float = TARGET_ACK_RMS,
    timeout_s: float = CLOUD_TIMEOUT_S,
    failures_out: list[tuple[str, str]] | None = None,
) -> list[tuple[str, float]]:
    """Render fixed local clips via ``synth``, trim silence, RMS-normalise, and write 0600 WAV files into a
    0700 ``directory``.

    By default (``force=False``), valid existing clip files are skipped and only missing or loader-rejected
    clips (corrupt, empty, wrong format, or exceeding ``MAX_ACK_DURATION_S``) are rendered; ``force=True``
    re-renders and overwrites all clips. Clips exceeding ``MAX_ACK_DURATION_S`` (1.2 s) are retried once and
    refused (never written) if still too long. A per-clip failure is reported without aborting the remaining
    phrases; when ``failures_out`` is omitted, any failures raise ``AckPackError`` after all other phrases
    have been written. Returns ``[(filename, duration_s), ...]``."""
    out_dir = Path(directory)
    if out_dir.is_symlink():
        raise AckPackError("symlink", "ack directory must not be a symlink")
    if out_dir.exists() and not out_dir.is_dir():
        raise AckPackError("bad_dir", "ack path exists and is not a directory")
    to_render: list[tuple[str, str, bool]] = []
    for name, text in phrases:
        target = out_dir / f"{name}.wav"
        overwrite = force
        if out_dir.is_dir():
            if target.is_symlink():
                raise AckPackError("symlink", f"refusing symlink {target.name}")
            if target.exists() and not force:
                try:
                    _read_ack_wav(target)
                except AckPackError:
                    overwrite = True
                else:
                    continue
        to_render.append((name, text, overwrite))

    if not to_render:
        return []

    rate = int(synth.sample_rate)
    if rate <= 0:
        raise AckPackError("bad_clip", "synthesizer sample rate must be positive")

    dir_ready = False
    results: list[tuple[str, float]] = []
    failures: list[tuple[str, str]] = []

    for name, text, overwrite in to_render:
        filename = f"{name}.wav"
        try:
            normalised, duration_s = await _render_single_clip(
                name, text, synth, rate, target_rms=target_rms, timeout_s=timeout_s
            )
            if duration_s > MAX_ACK_DURATION_S:
                logger.warning(
                    "rtc_speech stage=render_acks clip=%s duration_s=%.2f exceeds_max_s=%.2f action=retry",
                    filename,
                    duration_s,
                    MAX_ACK_DURATION_S,
                )
                normalised, duration_s = await _render_single_clip(
                    name, text, synth, rate, target_rms=target_rms, timeout_s=timeout_s
                )
                if duration_s > MAX_ACK_DURATION_S:
                    logger.warning(
                        "rtc_speech stage=render_acks clip=%s duration_s=%.2f exceeds_max_s=%.2f action=refused",
                        filename,
                        duration_s,
                        MAX_ACK_DURATION_S,
                    )
                    failures.append((filename, "too_long"))
                    continue
        except AckPackError as exc:
            logger.warning("rtc_speech stage=render_acks clip=%s outcome=failed reason=%s", filename, exc.reason)
            failures.append((filename, exc.reason))
            continue

        if duration_s > WARN_ACK_DURATION_S:
            logger.warning(
                "rtc_speech stage=render_acks clip=%s duration_s=%.2f exceeds_target_s=%.2f",
                filename,
                duration_s,
                WARN_ACK_DURATION_S,
            )

        wav_bytes = _encode_wav(normalised, rate)
        if not dir_ready:
            out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(out_dir, 0o700)
            dir_ready = True

        target = out_dir / filename
        flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
        flags |= os.O_TRUNC if overwrite else os.O_EXCL
        try:
            fd = os.open(target, flags, 0o600)
        except FileExistsError:
            logger.warning("rtc_speech stage=render_acks clip=%s outcome=failed reason=exists", filename)
            failures.append((filename, "exists"))
            continue
        except OSError:
            logger.warning("rtc_speech stage=render_acks clip=%s outcome=failed reason=bad_dir", filename)
            failures.append((filename, "bad_dir"))
            continue
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb", closefd=False) as handle:
                handle.write(wav_bytes)
        except OSError:
            logger.warning("rtc_speech stage=render_acks clip=%s outcome=failed reason=io_error", filename)
            failures.append((filename, "io_error"))
            continue
        finally:
            os.close(fd)
        results.append((filename, duration_s))

    if failures:
        if failures_out is not None:
            failures_out.extend(failures)
        else:
            reason = failures[0][1] if len(failures) == 1 else "render_failed"
            summary = ", ".join(f"{fn} ({why})" for fn, why in failures)
            raise AckPackError(
                reason,
                f"failed to render {len(failures)} clip(s): {summary}",
                rendered=results,
                failures=failures,
            )
    return results
