"""Detector seam: what a wake engine returns and what every engine must expose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


def rms(samples: np.ndarray) -> float:
    """Root mean square of one block of audio; 0.0 for an empty block.

    The one measure the energy engine, the placeholder segmenter and the worker's
    capture endpointing share, so they cannot drift apart.
    """
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


@dataclass(frozen=True, slots=True)
class Detection:
    """One accepted wake-word detection.

    The four fields mirror the legacy lab record
    (`research/wake_v2/detectors.py`, AGPL-3.0, owner's code): `word` is the
    canonical wake word the engine matched, `text` the transcript the match came
    from (the same string for engines with no transcript), `confidence` is 0..1,
    and `latency_ms` is the time from the audio block becoming available to the
    decision. Nothing but that field shape is reused.
    """

    word: str
    text: str
    confidence: float
    latency_ms: float


@runtime_checkable
class Detector(Protocol):
    """A wake engine the session calls block by block.

    `detect` is stateful: engines may accumulate across blocks, so the same
    instance must see the stream in order. `started_at` is the monotonic time the
    block became available, used to report `latency_ms`.
    """

    name: str

    def reset(self) -> None:
        """Forget any in-progress engine state so the next segment starts clean.

        The segmenter owns segment boundaries and calls this after each segment;
        an engine that latches on a detection stays silent for every later
        utterance if the boundary is never reported.
        """

    def detect(
        self, audio: np.ndarray, *, started_at: float | None = None
    ) -> Detection | None:
        """Return a Detection for this block, or None when nothing matched."""
