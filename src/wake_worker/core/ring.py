"""Bounded ring buffer of 16 kHz float32 samples (S4: vendored legacy core).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/whisper-wake/scripts/wake_core.py`,
`RingBuffer` (lines 99-145), part of the owner's AGPL-3.0 project. Copied here and
reduced to what the segmenter needs: `write` is named `append`, `latest()` was
added for pre-roll reads, and the docstrings say which invariant is which.
"""

from __future__ import annotations

import numpy as np


class RingBuffer:
    """Fixed-capacity mono float32 ring buffer addressed by absolute sample index.

    `written` counts every sample ever appended, so a position keeps its meaning
    as old samples fall out; `get` clamps to whatever is still buffered, which is
    what a pre-roll read has to tolerate.
    """

    def __init__(self, capacity_samples: int) -> None:
        capacity = int(capacity_samples)
        if capacity <= 0:
            raise ValueError(f"capacity_samples must be positive, got {capacity_samples}")
        self._capacity = capacity
        self._buffer = np.zeros(capacity, dtype=np.float32)
        self._written = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def written(self) -> int:
        """Absolute position just past the newest sample."""
        return self._written

    def append(self, audio: np.ndarray) -> None:
        """Append samples; a block longer than the capacity keeps only its tail."""
        data = np.asarray(audio, dtype=np.float32).reshape(-1)
        total = data.size
        if total == 0:
            return
        if total > self._capacity:
            data = data[-self._capacity :]
        count = data.size
        # Absolute position of the first kept sample, accounting for truncation.
        start = (self._written + total - count) % self._capacity
        end = start + count
        if end <= self._capacity:
            self._buffer[start:end] = data
        else:
            first = self._capacity - start
            self._buffer[start:] = data[:first]
            self._buffer[: count - first] = data[first:]
        self._written += total

    def get(self, start: int, end: int) -> np.ndarray:
        """Samples [start, end) by absolute index, clamped to what is buffered."""
        oldest = max(0, self._written - self._capacity)
        first = max(int(start), oldest)
        last = min(int(end), self._written)
        if last <= first:
            return np.zeros(0, dtype=np.float32)
        count = last - first
        offset = first % self._capacity
        if offset + count <= self._capacity:
            return self._buffer[offset : offset + count].copy()
        head = self._capacity - offset
        return np.concatenate([self._buffer[offset:], self._buffer[: count - head]])

    def latest(self, count: int) -> np.ndarray:
        """The newest `count` samples, or everything buffered when that is fewer."""
        wanted = max(0, int(count))
        return self.get(self._written - wanted, self._written)
