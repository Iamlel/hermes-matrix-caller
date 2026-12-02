"""Behavior: PCM is resampled/framed correctly; prompt clips are local; synthesis is gated."""

import math
import struct
import wave

import pytest

from matrix_caller.audio import AudioFormatError, EnergyVAD, frames, read_wav, resample, write_wav
from matrix_caller.policy import REDIRECT_TEXT, InfoPolicy
from matrix_caller.speech.base import GuardedSynthesizer, PromptPack, PromptPackError


def sine(freq, rate, seconds, amp=8000):
    n = int(rate * seconds)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)))


def zero_crossings(pcm):
    s = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    return sum(1 for a, b in zip(s, s[1:], strict=False) if (a < 0) != (b < 0))


def test_downsample_48k_to_16k_preserves_pitch_and_duration():
    src = sine(440, 48000, 1.0)
    out = resample(src, 48000, 16000)
    assert len(out) == len(src) // 3
    assert abs(zero_crossings(out) - 880) <= 4


def test_upsample_16k_to_48k_and_24k_to_48k():
    assert len(resample(sine(300, 16000, 0.5), 16000, 48000)) == 2 * 24000
    out = resample(sine(300, 24000, 0.5), 24000, 48000)
    assert len(out) == 2 * 24000 and abs(zero_crossings(out) - 300) <= 4


def test_frames_are_20ms_and_last_is_padded():
    pcm = b"\x01\x00" * (48000 // 50 * 2 + 10)
    out = frames(pcm, 48000)
    assert [len(f) for f in out] == [1920, 1920, 1920]
    assert out[-1].endswith(b"\x00\x00" * 950)


def test_odd_length_pcm_rejected():
    with pytest.raises(AudioFormatError):
        resample(b"\x00\x01\x02", 16000, 48000)


def test_energy_vad_detects_speech_not_silence():
    vad = EnergyVAD(threshold=500, min_speech_ms=60, rate=16000)
    silence = b"\x00\x00" * 320
    assert not any(vad.update(silence) for _ in range(10))
    loud = sine(200, 16000, 0.02)
    assert [vad.update(loud) for _ in range(3)][-1] is True


def test_wav_roundtrip_and_rejects_non_mono_16bit(tmp_path):
    pcm = sine(500, 16000, 0.1)
    write_wav(tmp_path / "a.wav", pcm, 16000)
    assert read_wav(tmp_path / "a.wav") == (pcm, 16000)
    with wave.open(str(tmp_path / "st.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 200)
    with pytest.raises(AudioFormatError):
        read_wav(tmp_path / "st.wav")


def make_pack(tmp_path):
    for i, name in enumerate(PromptPack.REQUIRED):
        write_wav(tmp_path / f"{name}.wav", sine(200 + 20 * i, 16000, 0.05), 16000)
    return PromptPack.load(tmp_path)


def test_prompt_pack_requires_all_clips(tmp_path):
    write_wav(tmp_path / "announce.wav", sine(200, 16000, 0.05), 16000)
    with pytest.raises(PromptPackError, match="missing"):
        PromptPack.load(tmp_path)


def test_prompt_pack_speaks_digits_locally_in_order(tmp_path):
    pack = make_pack(tmp_path)
    pcm = pack.digits("407")
    assert pcm == pack.clip("digit_4") + pack.clip("digit_0") + pack.clip("digit_7")
    with pytest.raises(PromptPackError):
        pack.digits("4a")
    assert pack.rate == 16000


class RecordingSynth:
    sample_rate = 16000

    def __init__(self):
        self.texts = []

    async def synthesize(self, text):
        self.texts.append(text)
        yield b"\x01\x00" * 160


async def test_guarded_synthesizer_never_sends_withheld_text_to_provider():
    synth = RecordingSynth()
    guarded = GuardedSynthesizer(synth, InfoPolicy(redactor=lambda t: t))
    verdict, chunks = await guarded.prepare("Your password is hunter2.")
    pcm = b"".join([c async for c in chunks])
    assert not verdict.speak and synth.texts == [REDIRECT_TEXT] and pcm
    verdict, chunks = await guarded.prepare("See you at six.")
    _ = [c async for c in chunks]
    assert verdict.speak and synth.texts[-1] == "See you at six."
