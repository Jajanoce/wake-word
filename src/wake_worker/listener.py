"""Listeners: turn a stream of 32 ms blocks into wake detections (seam v0, S8).

The worker feeds one block per loop iteration while it holds a listening lease
and acts on the `Detection` a listener returns. Two listeners exist:
`VadListener` (Silero VAD segmentation, T3) is the real path, and
`SimpleSegmentListener` is the small energy placeholder T2b shipped, still used by
the worker tests. `VadListener` also keeps the unpadded audio of the segment that
produced its last detection, so `capture` can hand that utterance to the ASR
without opening a second recording (T7).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .core.segmenter import VadSegmenter
from .detectors import Detection, Detector
from .detectors.base import rms


@runtime_checkable
class Listener(Protocol):
    """Block-by-block wake detection with an explicit segment boundary.

    `feed` is stateful: it accumulates blocks and returns a Detection only when a
    segment finishes. `now` is the injected monotonic time of the block, so the
    segmenter never reads a clock of its own. `reset` forgets the current
    segment, which the worker calls after a capture.
    """

    name: str
    """The engine name reported in `wake_detected` (the detector's own name)."""

    def feed(self, block: np.ndarray, *, now: float) -> Detection | None:
        """Consume one block; return a Detection when a segment completes."""

    def reset(self) -> None:
        """Drop the current segment without reporting anything."""

    def take_pending_segment(self) -> np.ndarray | None:
        """The audio behind the last Detection, once; None when there is none.

        `capture` uses it for the wake-utterance handoff. Reading it clears it;
        `reset` and every new lease also discard it.
        """


class SimpleSegmentListener:
    """Placeholder energy segmenter: gather loud blocks, detect on the segment.

    A segment is a run of blocks whose RMS stays above `rms_threshold`. It ends
    when a quieter block arrives or after `max_blocks` loud blocks, and only then
    is the detector called once with the whole segment; runs shorter than
    `min_blocks` are treated as noise and dropped. `VadListener` supersedes this
    class on the real path, so it intentionally carries no tuning beyond these
    four knobs.
    """

    def __init__(
        self,
        detector: Detector,
        rms_threshold: float,
        min_blocks: int,
        max_blocks: int,
    ) -> None:
        if not rms_threshold > 0.0:
            raise ValueError(f"rms_threshold must be > 0, got {rms_threshold}")
        if min_blocks < 1:
            raise ValueError(f"min_blocks must be >= 1, got {min_blocks}")
        if max_blocks < min_blocks:
            raise ValueError(
                f"max_blocks must be >= min_blocks, got {max_blocks} < {min_blocks}"
            )
        self._detector = detector
        self._rms_threshold = float(rms_threshold)
        self._min_blocks = int(min_blocks)
        self._max_blocks = int(max_blocks)
        self._blocks: list[np.ndarray] = []
        self._started_at: float | None = None

    @property
    def name(self) -> str:
        return self._detector.name

    def feed(self, block: np.ndarray, *, now: float) -> Detection | None:
        samples = np.asarray(block, dtype=np.float32)
        if rms(samples) <= self._rms_threshold:
            return self._flush()
        if self._started_at is None:
            self._started_at = now
        self._blocks.append(samples)
        if len(self._blocks) >= self._max_blocks:
            return self._flush()
        return None

    def reset(self) -> None:
        self._blocks.clear()
        self._started_at = None

    def take_pending_segment(self) -> np.ndarray | None:
        """The placeholder performs no handoff: it never keeps wake audio."""
        return None

    def _flush(self) -> Detection | None:
        blocks, self._blocks = self._blocks, []
        started_at, self._started_at = self._started_at, None
        if len(blocks) < self._min_blocks:
            return None
        segment = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        # The segment's first block is when the audio the detector judges became
        # available, so the reported latency covers the whole segment.
        detection = self._detector.detect(segment, started_at=started_at)
        # The segment ended: re-arm the engine so the next utterance is judged
        # from a clean slate instead of staying latched on this detection.
        self._detector.reset()
        return detection


class VadListener:
    """VAD segmentation in front of a detector: one detection per utterance.

    The worker feeds one 32 ms block per loop iteration. Blocks go to the
    segmenter, and only when a segment closes is the detector called, once, with
    the whole segment (pre-roll and post-roll included). `started_at` is
    `Segment.start_ts`, the time the oldest judged sample became available, so a
    reported latency is an upper bound that covers the pre-roll as well.

    The detector receives the segment plus `tail_pad_ms` of digital silence
    (default 400 ms). The streaming KWS spotter only emits a keyword when its
    decode chunk completes, and a VAD segment can end 0.22-0.32 s after the
    phrase (T6/L11); the pad never reaches the capture path. `tail_pad_ms=0`
    restores the pre-T7 detector input exactly.

    When the detector returns a Detection, the unpadded segment is kept until
    `take_pending_segment()` reads it (or `reset`/a new lease discards it), so
    the worker's `capture` can transcribe the already-heard instruction.

    `reset` clears the open segment, the segmenter's buffer, the detector and the
    pending segment, so a new lease starts from a clean slate.
    """

    def __init__(
        self,
        segmenter: VadSegmenter,
        detector: Detector,
        *,
        tail_pad_ms: int = 400,
    ) -> None:
        if tail_pad_ms < 0:
            raise ValueError(f"tail_pad_ms must be >= 0, got {tail_pad_ms}")
        self._segmenter = segmenter
        self._detector = detector
        self._tail_pad_samples = int(
            round(segmenter.config.sample_rate * tail_pad_ms / 1000.0)
        )
        self._pending: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self._detector.name

    def feed(self, block: np.ndarray, *, now: float) -> Detection | None:
        segment = self._segmenter.feed(block, now=now)
        if segment is None:
            return None
        audio = segment.audio
        if self._tail_pad_samples:
            audio = np.concatenate(
                (audio, np.zeros(self._tail_pad_samples, dtype=np.float32))
            )
        detection = self._detector.detect(audio, started_at=segment.start_ts)
        # Re-arm the engine, exactly as the placeholder listener does: the next
        # utterance must not inherit this detection's latched state.
        self._detector.reset()
        if detection is not None:
            self._pending = segment.audio.copy()
        return detection

    def take_pending_segment(self) -> np.ndarray | None:
        segment, self._pending = self._pending, None
        return segment

    def reset(self) -> None:
        self._pending = None
        self._segmenter.reset()
        self._detector.reset()
