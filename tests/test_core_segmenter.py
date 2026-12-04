"""Behavior tests for the streaming VAD segmenter (S4: vendored legacy core).

Every test scripts the VAD probabilities and checks the segment the segmenter
emits through the public `feed`/`reset` surface: hysteresis, min-speech
discarding, min-silence merging, pre/post-roll, the max-length cap and reset.
Audio is a ramp whose sample values are the absolute sample positions, so the
returned audio proves exactly which samples were included.
"""

from __future__ import annotations

import numpy as np
import pytest

import fake_vad
from wake_worker.core import SegmenterConfig, VadSegmenter
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE

BLOCK = BLOCK_SAMPLES  # 512 samples = 32 ms
PRE_ROLL = 9600  # 600 ms
T0 = 1000.0


def ramp(blocks: int) -> np.ndarray:
    return np.arange(blocks * BLOCK, dtype=np.float32)


def now_of(index: int) -> float:
    """End time of block `index` when the first block ends at T0 + 32 ms."""
    return T0 + (index + 1) * BLOCK / SAMPLE_RATE


def feed(segmenter: VadSegmenter, audio: np.ndarray) -> list[tuple[int, object]]:
    """Feed whole blocks; keep every segment with the block index it closed on."""
    found: list[tuple[int, object]] = []
    for index in range(audio.size // BLOCK):
        block = audio[index * BLOCK : (index + 1) * BLOCK]
        segment = segmenter.feed(block, now=now_of(index))
        if segment is not None:
            found.append((index, segment))
    return found


def test_hysteresis_starts_after_min_speech_and_closes_after_min_silence() -> None:
    # 30 blocks of silence, then 3 blocks at 0.6 start speech, 0.45 (below the
    # 0.50 start threshold but above the 0.35 stop threshold) keeps it open, and
    # 10 blocks at 0.34 close it.
    probabilities = [0.1] * 30 + [0.6] * 4 + [0.45] * 5 + [0.34] * 9 + [0.1] * 2
    audio = ramp(len(probabilities))
    scripted = fake_vad.ScriptedVad(probabilities)
    segmenter = VadSegmenter(scripted)

    found = feed(segmenter, audio)

    # Exactly one 32 ms window per block reaches the VAD, and nothing else does.
    assert set(scripted.block_sizes) == {BLOCK}
    # Onset is the first of the three 0.6 blocks (index 30); close is the tenth
    # 0.34 block (index 48); the last speech sample is the end of index 38.
    assert [index for index, _ in found] == [48]
    _, segment = found[0]
    onset = 30 * BLOCK  # 15360
    start = onset - PRE_ROLL  # 5760
    end = 39 * BLOCK + 5120  # last speech end + the 320 ms of silence buffered
    assert start == 5760
    assert end == 25088 == 49 * BLOCK
    assert segment.audio.size == end - start
    assert np.array_equal(segment.audio, audio[start:end])
    # The pre-roll is the audio immediately before onset, and the speech then
    # starts exactly at sample PRE_ROLL of the segment.
    assert np.array_equal(segment.audio[:PRE_ROLL], audio[start:onset])
    assert np.array_equal(
        segment.audio[PRE_ROLL : PRE_ROLL + 5 * BLOCK],
        audio[onset : onset + 5 * BLOCK],
    )
    # Timestamps are monotonic end-of-block times mapped onto the audio range.
    assert segment.start_ts == pytest.approx(now_of(48) - (end - start) / SAMPLE_RATE)
    assert segment.end_ts == pytest.approx(now_of(48))


def test_a_burst_shorter_than_min_speech_is_discarded() -> None:
    # Two 0.9 blocks cannot reach the 96 ms (3-block) minimum, so no segment.
    probabilities = [0.1] * 20 + [0.9] * 2 + [0.1] * 20
    segmenter = VadSegmenter(fake_vad.ScriptedVad(probabilities))

    found = feed(segmenter, ramp(len(probabilities)))

    assert found == []
    assert segmenter.in_speech is False


def test_two_bursts_separated_by_a_short_gap_are_merged() -> None:
    # 9 blocks (288 ms) of 0.2 are below the 320 ms close threshold, so the two
    # 0.9 bursts become one segment instead of two.
    probabilities = (
        [0.1] * 22 + [0.9] * 5 + [0.2] * 9 + [0.9] * 5 + [0.1] * 12
    )
    audio = ramp(len(probabilities))
    segmenter = VadSegmenter(fake_vad.ScriptedVad(probabilities))

    found = feed(segmenter, audio)

    # Onset is the first of the three 0.9 blocks (index 22); the last speech block
    # is index 40, and the tenth trailing 0.1 block closes it (index 50).
    assert [index for index, _ in found] == [50]
    _, segment = found[0]
    start = 22 * BLOCK - PRE_ROLL  # 1664
    end = 41 * BLOCK + 6400  # 27392, past the audio buffered at close
    assert start == 1664
    assert end > 51 * BLOCK  # the post-roll stops at what had arrived
    assert segment.audio.size == 51 * BLOCK - start
    assert np.array_equal(segment.audio, audio[start : 51 * BLOCK])


def test_max_segment_length_forces_a_close() -> None:
    config = SegmenterConfig(max_segment_s=0.5)
    probabilities = [0.1] * 30 + [0.6] * 16
    audio = ramp(len(probabilities))
    segmenter = VadSegmenter(fake_vad.ScriptedVad(probabilities), config)

    found = feed(segmenter, audio)

    # Speech starts on block 30 (onset 15360); the 8000-sample cap is reached by
    # the end of block 45, so it is cut there instead of waiting for silence.
    assert [index for index, _ in found] == [45]
    _, segment = found[0]
    start = 30 * BLOCK - PRE_ROLL
    assert segment.audio.size == 46 * BLOCK - start == 17792
    assert np.array_equal(segment.audio, audio[start : 46 * BLOCK])


def test_a_forced_split_does_not_repeat_audio_in_the_next_segment() -> None:
    # R4-002: continuous speech crosses the 0.5 s cap twice. The second segment
    # must start at the first split (sample 23552), not 600 ms before it, or the
    # phrase at the cut reaches the detector twice.
    config = SegmenterConfig(max_segment_s=0.5)
    probabilities = [0.1] * 30 + [0.6] * 32 + [0.1] * 20
    audio = ramp(len(probabilities))
    segmenter = VadSegmenter(fake_vad.ScriptedVad(probabilities), config)

    found = feed(segmenter, audio)

    assert [index for index, _ in found] == [45, 61]
    first, second = (segment for _, segment in found)
    first_range = (int(first.audio[0]), int(first.audio[-1]) + 1)
    second_range = (int(second.audio[0]), int(second.audio[-1]) + 1)
    assert first_range == (5760, 23552)
    assert second_range == (23552, 31744)
    assert second_range[0] == first_range[1]  # contiguous, never overlapping


def test_a_natural_close_keeps_the_full_pre_roll() -> None:
    # The fix only limits the pre-roll after a forced split; a silence close is
    # unchanged and still starts the full 600 ms before onset.
    probabilities = [0.1] * 30 + [0.6] * 4 + [0.1] * 12
    audio = ramp(len(probabilities))
    segmenter = VadSegmenter(fake_vad.ScriptedVad(probabilities))

    found = feed(segmenter, audio)

    assert [index for index, _ in found] == [43]
    _, segment = found[0]
    start = 30 * BLOCK - PRE_ROLL
    assert start == 5760
    assert np.array_equal(segment.audio, audio[start : 44 * BLOCK])


def test_reset_forgets_the_open_segment_and_the_buffered_audio() -> None:
    # Blocks 0..22 open a segment; after reset the stream restarts at sample 0
    # and only the second burst (blocks 48..50, then silence) may be reported.
    probabilities = [0.1] * 20 + [0.6] * 3 + [0.1] * 25 + [0.6] * 3 + [0.1] * 10
    audio = ramp(len(probabilities))
    scripted = fake_vad.ScriptedVad(probabilities)
    segmenter = VadSegmenter(scripted)

    before = feed(segmenter, audio[: 23 * BLOCK])
    assert before == []
    assert segmenter.in_speech is True

    segmenter.reset()
    assert segmenter.in_speech is False
    assert scripted.reset_count == 1

    after = feed(segmenter, audio[23 * BLOCK :])

    # Onset is the first of the three 0.6 blocks (relative index 25) and the
    # tenth trailing 0.1 block closes the segment (relative index 37).
    assert [index for index, _ in after] == [37]
    _, segment = after[0]
    restarted = audio[23 * BLOCK :]
    start = 25 * BLOCK - PRE_ROLL  # 3200
    assert start == 3200
    assert segment.audio.size == 38 * BLOCK - start == 16256
    assert np.array_equal(segment.audio, restarted[start : 38 * BLOCK])


def test_feed_requires_one_complete_block() -> None:
    segmenter = VadSegmenter(fake_vad.ScriptedVad([0.0]))
    with pytest.raises(ValueError, match="512"):
        segmenter.feed(np.zeros(BLOCK - 1, dtype=np.float32), now=T0)


def test_the_legacy_defaults_are_the_frozen_configuration() -> None:
    config = SegmenterConfig()
    assert (config.threshold, config.neg_threshold) == (0.50, 0.35)
    assert (config.min_speech_ms, config.min_silence_ms) == (96, 320)
    assert (config.pre_roll_ms, config.post_roll_ms) == (600, 400)
    assert (config.max_segment_s, config.ring_capacity_s) == (15.0, 30.0)
    assert config.sample_rate == SAMPLE_RATE
    with pytest.raises(AttributeError):
        config.threshold = 0.9  # frozen: the configuration is data, not state
