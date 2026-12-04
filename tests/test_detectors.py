"""Behavior tests for the detector seam and the test-only energy engine (S8).

A detector is called block by block and answers with a `Detection` or `None`; the
energy engine is the fake-host stand-in that must fire on a speech-like burst and
stay silent on silence, low noise and bursts shorter than its minimum.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest

import synth
from wake_worker.detectors import Detection, Detector, EnergyDetector
from wake_worker.sources import BLOCK_SAMPLES


def blocks(samples: np.ndarray) -> list[np.ndarray]:
    """Split audio into seam-sized blocks, zero-padding the tail."""
    chunks: list[np.ndarray] = []
    for start in range(0, samples.size, BLOCK_SAMPLES):
        chunk = samples[start : start + BLOCK_SAMPLES]
        if chunk.size < BLOCK_SAMPLES:
            chunk = np.pad(chunk, (0, BLOCK_SAMPLES - chunk.size))
        chunks.append(chunk.astype(np.float32))
    return chunks


def run(detector: Detector, samples: np.ndarray) -> list[tuple[int, Detection]]:
    """Feed audio through the detector block by block, keeping every detection."""
    found: list[tuple[int, Detection]] = []
    for index, block in enumerate(blocks(samples)):
        detection = detector.detect(block)
        if detection is not None:
            found.append((index, detection))
    return found


def loud_block() -> np.ndarray:
    """One 32 ms block well above the thresholds used below."""
    return synth.speech_like(1.0, amp=0.4)[:BLOCK_SAMPLES].copy()


# --- the detection record ------------------------------------------------


def test_detection_is_a_frozen_record_of_one_hit():
    detection = Detection(word="makise", text="Makise.", confidence=0.9, latency_ms=12.5)
    assert (detection.word, detection.text) == ("makise", "Makise.")
    assert detection.confidence == 0.9
    assert detection.latency_ms == 12.5
    with pytest.raises(dataclasses.FrozenInstanceError):
        detection.word = "other"  # type: ignore[misc]


# --- energy detector -----------------------------------------------------


def test_energy_detector_exposes_the_detector_seam():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=100)
    assert isinstance(detector, Detector)
    assert detector.name == "energy"
    assert detector.detect(np.zeros(BLOCK_SAMPLES, dtype=np.float32)) is None


def test_energy_detector_fires_once_the_loud_run_reaches_the_minimum():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=400)
    found = run(detector, synth.speech_like(0.5))

    assert len(found) == 1, "one loud segment must produce exactly one detection"
    index, detection = found[0]
    # 400 ms of audio needs 13 blocks of 32 ms; the 13th block is index 12.
    assert index == 12
    assert detection.word == "energy"
    assert detection.text == "energy"
    assert 0.0 < detection.confidence <= 1.0
    assert detection.latency_ms >= 0.0


def test_energy_detector_stays_silent_on_silence_and_low_noise():
    quiet = EnergyDetector(threshold_rms=0.05, min_duration_ms=50)
    assert run(quiet, synth.silence(0.5)) == []
    assert run(quiet, synth.noise(0.5, amp=0.01, seed=7)) == []


def test_energy_detector_ignores_a_burst_shorter_than_the_minimum():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=400)
    assert run(detector, synth.speech_like(0.2)) == []


def test_energy_detector_fires_once_per_loud_segment_and_rearms_after_silence():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=100)
    audio = np.concatenate(
        [synth.speech_like(0.5), synth.silence(0.2), synth.speech_like(0.5)]
    )
    found = run(detector, audio)
    assert len(found) == 2, "each loud segment fires once, and silence re-arms"
    assert [detection.word for _, detection in found] == ["energy", "energy"]


def test_energy_detector_accumulates_across_blocks_and_resets():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=100)
    block = loud_block()

    assert [detector.detect(block) for _ in range(3)] == [None, None, None]  # 96 ms
    detector.reset()
    assert [detector.detect(block) for _ in range(3)] == [None, None, None]
    assert detector.detect(block) is not None  # 128 ms >= 100 ms


def test_energy_detector_measures_latency_from_started_at():
    detector = EnergyDetector(threshold_rms=0.05, min_duration_ms=32)
    started = time.monotonic() - 0.05
    detection = detector.detect(loud_block(), started_at=started)
    assert detection is not None
    assert detection.latency_ms >= 50.0

    fresh = EnergyDetector(threshold_rms=0.05, min_duration_ms=32)
    assert fresh.detect(loud_block()).latency_ms >= 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"threshold_rms": 0.0, "min_duration_ms": 100}, id="zero_threshold"),
        pytest.param({"threshold_rms": -0.1, "min_duration_ms": 100}, id="negative_rms"),
        pytest.param({"threshold_rms": 0.1, "min_duration_ms": 0}, id="zero_duration"),
        pytest.param({"threshold_rms": 0.1, "min_duration_ms": -5}, id="negative_duration"),
    ],
)
def test_energy_detector_rejects_unusable_thresholds(kwargs):
    with pytest.raises(ValueError):
        EnergyDetector(**kwargs)
