"""Synthetic audio for the tests: clock-exact 16 kHz mono float32, like the worker.

These helpers live under `tests/` on purpose: nothing here is shipped to the mod.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import wave

SAMPLE_RATE: Final = 16000


def samples_for(seconds: float) -> int:
    """Sample count for a duration at the seam sample rate."""
    return int(round(seconds * SAMPLE_RATE))


def silence(seconds: float) -> np.ndarray:
    """All zeros: the quietest possible input."""
    return np.zeros(samples_for(seconds), dtype=np.float32)


def tone(seconds: float, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    """A pure sine tone well below clipping."""
    positions = np.arange(samples_for(seconds), dtype=np.float32) / SAMPLE_RATE
    return (amp * np.sin(2.0 * np.pi * freq * positions)).astype(np.float32)


def noise(seconds: float, amp: float = 0.01, seed: int = 0) -> np.ndarray:
    """Reproducible white noise at a low amplitude (a room, not a phrase)."""
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(samples_for(seconds))).astype(np.float32)


def speech_like(
    seconds: float, *, amp: float = 0.4, freq: float = 200.0, modulation_hz: float = 4.0
) -> np.ndarray:
    """An amplitude-modulated tone: an energy burst shaped like an utterance.

    The envelope stays in 0.25..1.0 of `amp`, so every 32 ms block carries real
    energy instead of a near-silent syllable edge.
    """
    positions = np.arange(samples_for(seconds), dtype=np.float32) / SAMPLE_RATE
    envelope = 0.625 + 0.375 * np.cos(2.0 * np.pi * modulation_hz * positions)
    carrier = np.sin(2.0 * np.pi * freq * positions)
    return (amp * envelope * carrier).astype(np.float32)


def write_wav(
    path: Path,
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    sampwidth: int = 2,
) -> Path:
    """Write a WAV with the stdlib `wave` module; 16-bit PCM from float samples.

    Non-16-bit widths write zero bytes: the format checks in the source must
    reject them before any sample is interpreted.
    """
    data = np.asarray(samples, dtype=np.float32)
    if sampwidth == 2:
        pcm = np.clip(np.round(data * 32767.0), -32768.0, 32767.0).astype("<i2")
        if channels > 1:
            pcm = np.repeat(pcm, channels)
        payload = pcm.tobytes()
    else:
        payload = bytes(data.size * channels * sampwidth)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)
    return path
