"""Online speech segmentation over a streaming VAD (S4: vendored legacy core).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/whisper-wake/scripts/wake_core.py`,
`VadConfig` (lines 58-71), `Segment` (179-198) and `VadSegmenter` (199-350), part
of the owner's AGPL-3.0 project. Copied here with these changes: one 512-sample
block per `feed` call yields at most one `Segment` (the legacy accepted arbitrary
chunks and returned a list), `Segment` is frozen and carries only the audio and
its timestamps, the `stats` counters, `flush()` and `speech_start_s` are not
vendored, the legacy 200 ms `min_segment_samples` guard is gone because
`min_speech_ms` already gates onset, the pre-roll default is the lab's session
value of 600 ms (`research/wake_v2/config.py`, `SessionConfig.pre_roll_ms`), and
`now` is injected per block instead of read from a clock.

Rules kept from the legacy segmentation:

* start on `threshold`, stay in speech until a probability drops below
  `neg_threshold` (hysteresis), and require `min_speech_ms` of consecutive
  windows above the start threshold before a segment opens;
* close after `min_silence_ms` below the stop threshold, so two bursts separated
  by a shorter gap stay one segment;
* force a close at `max_segment_s` even while speech continues; after such a
  forced split the next segment starts at the cut instead of replaying pre-roll
  audio that was already submitted (a phrase straddling the cut can be missed,
  but that is rare at the 15 s cap and better than submitting it twice);
* cut the segment out of the ring buffer with `pre_roll_ms` before onset and
  `post_roll_ms` after the last speech window, clamped to the buffered audio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sources import BLOCK_SAMPLES
from .ring import RingBuffer
from .vad import VadModel


@dataclass(frozen=True, slots=True)
class Segment:
    """One finished speech segment: its audio and its monotonic time range."""

    audio: np.ndarray
    start_ts: float
    end_ts: float


@dataclass(frozen=True, slots=True)
class SegmenterConfig:
    """Tuning for `VadSegmenter`; the defaults are the legacy lab's values."""

    sample_rate: int = 16000
    threshold: float = 0.50
    neg_threshold: float = 0.35
    min_speech_ms: int = 96
    min_silence_ms: int = 320
    pre_roll_ms: int = 600
    post_roll_ms: int = 400
    max_segment_s: float = 15.0
    ring_capacity_s: float = 30.0


class VadSegmenter:
    """Hysteresis speech segmentation on `sources.BLOCK_SAMPLES` blocks."""

    def __init__(
        self, vad: VadModel, config: SegmenterConfig | None = None
    ) -> None:
        self.config = config or SegmenterConfig()
        cfg = self.config
        self._vad = vad
        self._ring = RingBuffer(int(cfg.ring_capacity_s * cfg.sample_rate))
        self._min_speech_frames = max(
            1, round(cfg.min_speech_ms / 1000 * cfg.sample_rate / BLOCK_SAMPLES)
        )
        self._min_silence_frames = max(
            1, round(cfg.min_silence_ms / 1000 * cfg.sample_rate / BLOCK_SAMPLES)
        )
        self._pre_roll_samples = int(cfg.pre_roll_ms / 1000 * cfg.sample_rate)
        self._post_roll_samples = int(cfg.post_roll_ms / 1000 * cfg.sample_rate)
        self._max_segment_samples = int(cfg.max_segment_s * cfg.sample_rate)
        self._newest_ts = 0.0
        self._reset_speech()

    @property
    def in_speech(self) -> bool:
        """True while a segment is open."""
        return self._in_speech

    def feed(self, block: np.ndarray, now: float) -> Segment | None:
        """Consume one block; return the Segment it closed, if it closed one.

        `now` is the monotonic time at the end of `block`; it anchors the
        timestamps of every segment this block completes.
        """
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        if samples.size != BLOCK_SAMPLES:
            raise ValueError(
                f"feed() needs exactly {BLOCK_SAMPLES} samples (one 32 ms block), "
                f"got {samples.size}"
            )
        self._ring.append(samples)
        self._newest_ts = float(now)
        window_end = self._ring.written
        probability = float(self._vad.probability(samples))

        if not self._in_speech:
            if probability >= self.config.threshold:
                self._speech_run += 1
                if self._speech_run >= self._min_speech_frames:
                    self._in_speech = True
                    onset = window_end - BLOCK_SAMPLES
                    self._onset_abs = onset - (self._speech_run - 1) * BLOCK_SAMPLES
                    self._last_speech_end_abs = window_end
                    self._silence_run = 0
            else:
                self._speech_run = 0
            return None

        if probability >= self.config.neg_threshold:
            self._last_speech_end_abs = window_end
            self._silence_run = 0
        else:
            self._silence_run += 1
            if self._silence_run >= self._min_silence_frames:
                segment, _ = self._emit()
                self._reset_speech()
                return segment

        if window_end - self._onset_abs >= self._max_segment_samples:
            segment, split = self._emit()
            self._reset_speech()
            # The cut already submitted everything up to `split`, so the next
            # segment may not look back past it: its pre-roll stops at the cut.
            self._pre_roll_floor_abs = split
            return segment
        return None

    def reset(self) -> None:
        """Forget the open segment and the buffered audio, not the model's config."""
        self._reset_speech()
        self._ring = RingBuffer(self._ring.capacity)
        self._newest_ts = 0.0
        self._vad.reset()

    def _reset_speech(self) -> None:
        self._in_speech = False
        self._speech_run = 0
        self._silence_run = 0
        self._onset_abs = 0
        self._last_speech_end_abs = 0
        self._pre_roll_floor_abs = 0

    def _emit(self) -> tuple[Segment, int]:
        """The finished segment and the absolute sample position where it ends."""
        oldest = max(0, self._ring.written - self._ring.capacity)
        start = max(
            0,
            self._onset_abs - self._pre_roll_samples,
            oldest,
            self._pre_roll_floor_abs,
        )
        end = min(
            self._ring.written, self._last_speech_end_abs + self._post_roll_samples
        )
        segment = Segment(
            audio=self._ring.get(start, end),
            start_ts=self._timestamp(start),
            end_ts=self._timestamp(end),
        )
        return segment, end

    def _timestamp(self, position: int) -> float:
        """Monotonic time of an absolute sample position, anchored on the newest block."""
        behind = (self._ring.written - position) / self.config.sample_rate
        return self._newest_ts - behind
