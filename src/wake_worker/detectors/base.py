"""Detector seam: what a wake engine returns and what every engine must expose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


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

    def detect(
        self, audio: np.ndarray, *, started_at: float | None = None
    ) -> Detection | None:
        """Return a Detection for this block, or None when nothing matched."""
