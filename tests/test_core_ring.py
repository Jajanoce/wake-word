"""Behavior tests for the bounded sample ring buffer (S4: vendored legacy core).

The ring keeps the newest `capacity` samples of the stream addressed by absolute
sample index, which is what the segmenter needs for pre-roll and post-roll.
"""

from __future__ import annotations

import numpy as np
import pytest

from wake_worker.core import RingBuffer


def ramp(count: int) -> np.ndarray:
    """Sample values are their own absolute positions: content proves the offsets."""
    return np.arange(count, dtype=np.float32)


def test_append_then_get_returns_what_was_written() -> None:
    ring = RingBuffer(8)
    ring.append(ramp(6))
    assert ring.written == 6
    assert ring.capacity == 8
    assert np.array_equal(ring.get(0, 6), ramp(6))


def test_get_clamps_to_what_is_still_buffered() -> None:
    ring = RingBuffer(8)
    ring.append(ramp(6))
    ring.append(np.arange(6, 12, dtype=np.float32))
    assert ring.written == 12
    # Samples 0..3 fell out of the 8-sample buffer; nothing exists past 12.
    assert np.array_equal(ring.get(0, 12), np.arange(4, 12, dtype=np.float32))
    assert np.array_equal(ring.get(10, 12), np.array([10, 11], dtype=np.float32))
    assert ring.get(12, 20).size == 0
    assert ring.get(0, 4).size == 0


def test_latest_returns_the_newest_samples() -> None:
    ring = RingBuffer(8)
    ring.append(ramp(12))
    assert np.array_equal(ring.latest(3), np.array([9, 10, 11], dtype=np.float32))
    assert np.array_equal(ring.latest(8), np.arange(4, 12, dtype=np.float32))
    # Asking for more than the capacity yields everything still buffered.
    assert np.array_equal(ring.latest(100), np.arange(4, 12, dtype=np.float32))
    assert ring.latest(0).size == 0


def test_wraparound_keeps_samples_in_order() -> None:
    ring = RingBuffer(8)
    for start in range(0, 12, 3):
        ring.append(np.arange(start, start + 3, dtype=np.float32))
    assert ring.written == 12
    assert np.array_equal(ring.latest(8), np.arange(4, 12, dtype=np.float32))
    assert np.array_equal(ring.get(1, 5), np.array([4], dtype=np.float32))


def test_a_block_longer_than_the_capacity_keeps_only_its_tail() -> None:
    ring = RingBuffer(5)
    ring.append(ramp(12))
    assert ring.written == 12
    assert np.array_equal(ring.latest(5), np.arange(7, 12, dtype=np.float32))


def test_buffer_never_grows_past_its_capacity() -> None:
    ring = RingBuffer(16)
    for start in range(0, 160, 8):
        ring.append(np.arange(start, start + 8, dtype=np.float32))
    buffered = ring.get(0, ring.written)
    assert buffered.size == 16
    assert np.array_equal(buffered, np.arange(144, 160, dtype=np.float32))


def test_samples_are_stored_as_float32() -> None:
    ring = RingBuffer(4)
    ring.append(np.array([0.5, -0.5], dtype=np.float64))
    stored = ring.latest(2)
    assert stored.dtype == np.float32
    assert np.array_equal(stored, np.array([0.5, -0.5], dtype=np.float32))


def test_appending_nothing_is_a_noop() -> None:
    ring = RingBuffer(4)
    ring.append(np.zeros(0, dtype=np.float32))
    assert ring.written == 0
    assert ring.latest(4).size == 0


@pytest.mark.parametrize("capacity", [0, -1])
def test_capacity_must_be_positive(capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        RingBuffer(capacity)
