"""Sintesis suara lalat 'mamah aku takut' -> flyview/assets/mamah_aku_takut.wav.

Sumber: sawtooth f0 ~210 Hz (khas kepakan sayap lalat) + vibrato + tremolo
28 Hz + sedikit noise. Vokal difilter formant (a/u), konsonal m/nasal, k/t
burst. Kontur pitch naik di akhir = panik.
"""
import wave
from pathlib import Path

import numpy as np
from scipy.signal import sawtooth, sosfilt, butter

SR = 22050
OUT = Path(__file__).parent / "flyview" / "assets" / "mamah_aku_takut.wav"

VOWELS = {
    "a": [(800, 1.0), (1200, 0.7), (2600, 0.3)],
    "u": [(350, 1.0), (850, 0.6), (2400, 0.25)],
    "m": [(250, 0.8), (1000, 0.4), (2200, 0.15)],
}


def formant_filter(x, vowel, gain=1.0):
    out = np.zeros_like(x)
    for f, g in VOWELS[vowel]:
        sos = butter(2, [max(60, f - 120), min(SR / 2 - 100, f + 120)],
                     btype="bandpass", fs=SR, output="sos")
        out += g * sosfilt(sos, x)
    return out * gain


def source(n, f0_start, f0_end, tremolo=28.0, breath=0.12):
    t = np.arange(n) / SR
    f0 = np.linspace(f0_start, f0_end, n) * (1 + 0.05 * np.sin(2 * np.pi * 7 * t))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sawtooth(phase) + breath * np.random.default_rng(3).normal(size=n)
    x *= 1 - 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * tremolo * t))
    return x


def env(n, attack=0.02, release=0.05):
    e = np.ones(n)
    a, r = int(attack * SR), int(release * SR)
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    return e


def burst(n, hp):
    x = np.random.default_rng(9).normal(size=n)
    sos = butter(2, hp, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, x) * 0.5


def syllable(vowel, dur, f0a, f0b, nasal=False, k_burst=False, t_burst=False):
    parts = []
    if nasal:
        n = int(0.06 * SR)
        parts.append(formant_filter(source(n, f0a * 0.9, f0a * 0.9, tremolo=30), "m", 0.5) * env(n, 0.01, 0.02))
    if t_burst:
        n = int(0.025 * SR)
        parts.append(burst(n, 3500) * env(n, 0.002, 0.01))
    if k_burst:
        n = int(0.03 * SR)
        parts.append(np.zeros(int(0.015 * SR)))
        parts.append(burst(n, 1800) * env(n, 0.002, 0.015))
    n = int(dur * SR)
    parts.append(formant_filter(source(n, f0a, f0b), vowel) * env(n))
    return np.concatenate(parts)


def gap(dur):
    return np.zeros(int(dur * SR))


rng = np.random.default_rng(1)
# "ma-mah a-ku ta-kut" — pitch naik menjelang akhir (takut)
audio = np.concatenate([
    syllable("a", 0.20, 200, 215, nasal=True),          # ma
    syllable("a", 0.24, 215, 225, nasal=True),          # mah
    gap(0.07),
    syllable("a", 0.18, 225, 235),                      # a
    syllable("u", 0.24, 235, 250, k_burst=True),        # ku
    gap(0.07),
    syllable("a", 0.16, 255, 275, t_burst=True),        # ta
    syllable("u", 0.32, 280, 320, k_burst=True),        # kut
])
audio = audio / np.max(np.abs(audio)) * 0.8
pcm = (audio * 32767).astype(np.int16)
OUT.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(OUT), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
print(f"saved {OUT} ({len(audio)/SR:.2f} s)")
