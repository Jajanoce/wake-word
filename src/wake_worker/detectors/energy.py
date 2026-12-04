"""Energy detector: the test-only wake engine (seam v0, S8).

It is not a wake-word engine at all, just the smallest thing that behaves like
one: a loud segment that lasts long enough is reported as a detection. The fake
host and the transport tests use it; real engines arrive in T4/T5.
"""

from __future__ import annotations

import time

import numpy as np

from ..sources import SAMPLE_RATE
from .base import Detection


class EnergyDetector:
    """One Detection per loud segment, as soon as it has lasted long enough.

    A segment is a run of blocks whose RMS stays above `threshold_rms`. The run
    accumulates across blocks; it fires once when it reaches `min_duration_ms` and
    re-arms when the audio drops back to (or below) the threshold, so a long burst
    never produces a burst of detections.
    """

    name = "energy"

    def __init__(
        self, threshold_rms: float, min_duration_ms: float, *, word: str = "energy"
    ) -> None:
        if not threshold_rms > 0.0:
            raise ValueError(f"threshold_rms must be > 0, got {threshold_rms}")
        if not min_duration_ms > 0.0:
            raise ValueError(f"min_duration_ms must be > 0, got {min_duration_ms}")
        self._threshold_rms = float(threshold_rms)
        self._min_duration_ms = float(min_duration_ms)
        self._word = word
        self._loud_ms = 0.0
        self._fired = False

    @property
    def threshold_rms(self) -> float:
        return self._threshold_rms

    @property
    def min_duration_ms(self) -> float:
        return self._min_duration_ms

    def reset(self) -> None:
        """Forget the current segment (a new lease starts from a clean slate)."""
        self._loud_ms = 0.0
        self._fired = False

    def detect(
        self, audio: np.ndarray, *, started_at: float | None = None
    ) -> Detection | None:
        began = time.perf_counter()
        samples = np.asarray(audio, dtype=np.float32)
        if _rms(samples) <= self._threshold_rms:
            self.reset()
            return None

        self._loud_ms += samples.size / SAMPLE_RATE * 1000.0
        if self._fired or self._loud_ms < self._min_duration_ms:
            return None
        self._fired = True
        since = began if started_at is None else started_at
        # A binary trigger has no score, so a fired detection is full confidence.
        return Detection(
            word=self._word,
            text=self._word,
            confidence=1.0,
            latency_ms=(time.perf_counter() - since) * 1000.0,
        )


def _rms(samples: np.ndarray) -> float:
    """Root mean square of one block; 0.0 for an empty block."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
