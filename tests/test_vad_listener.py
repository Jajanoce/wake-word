"""End-to-end tests for the VAD listener (S8 + S4): segmenter in, Detection out.

The listener feeds 32 ms blocks to the segmenter and calls the detector once per
finished segment, so a stream of silence, speech and silence must yield exactly
one detection per utterance — and re-arm for the next one.
"""

from __future__ import annotations

import numpy as np

import fake_vad
import synth
from wake_worker.core import VadSegmenter
from wake_worker.detectors import EnergyDetector
from wake_worker.listener import VadListener
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE

BLOCK = BLOCK_SAMPLES
T0 = 1000.0


def blocks_for(count: int, samples: np.ndarray) -> np.ndarray:
    """Exactly `count` blocks of audio: the tail is trimmed or zero-padded."""
    wanted = count * BLOCK
    if samples.size > wanted:
        return samples[:wanted].astype(np.float32)
    padded = np.zeros(wanted, dtype=np.float32)
    padded[: samples.size] = samples
    return padded


def drive(listener: VadListener, audio: np.ndarray) -> list:
    """Feed the stream block by block and keep every detection, in order."""
    found = []
    for index in range(audio.size // BLOCK):
        block = audio[index * BLOCK : (index + 1) * BLOCK]
        detection = listener.feed(block, now=T0 + (index + 1) * BLOCK / SAMPLE_RATE)
        if detection is not None:
            found.append(detection)
    return found


def build_listener(probabilities: list[float]) -> VadListener:
    scripted = fake_vad.ScriptedVad(probabilities)
    detector = EnergyDetector(threshold_rms=0.01, min_duration_ms=100.0)
    return VadListener(VadSegmenter(scripted), detector)


def test_two_utterances_give_exactly_two_detections() -> None:
    # 32 blocks of silence (1.02 s), 32 of speech, 60 of silence, then a second
    # utterance and more silence: only the two speech runs may be reported.
    probabilities = [0.02] * 32 + [0.95] * 32 + [0.02] * 60 + [0.95] * 32
    probabilities += [0.02] * 40
    audio = np.concatenate(
        [
            blocks_for(32, synth.silence(1.0)),
            blocks_for(32, synth.speech_like(1.0)),
            blocks_for(60, synth.silence(1.0)),
            blocks_for(32, synth.speech_like(1.0)),
            blocks_for(40, synth.silence(1.0)),
        ]
    )
    listener = build_listener(probabilities)

    detections = drive(listener, audio)

    assert len(detections) == 2
    for detection in detections:
        assert detection.word == "energy"
        assert detection.confidence == 1.0
        # The detector judges the whole segment, pre-roll included, so the
        # reported latency is the age of the oldest sample in the decision.
        assert detection.latency_ms > 0.0
    assert listener.name == "energy"


def test_finished_segments_rearm_the_detector() -> None:
    # A single uninterrupted utterance must not produce a detection per block.
    probabilities = [0.02] * 20 + [0.95] * 40 + [0.02] * 40
    audio = np.concatenate(
        [
            blocks_for(20, synth.silence(1.0)),
            blocks_for(40, synth.speech_like(1.0)),
            blocks_for(40, synth.silence(1.0)),
        ]
    )
    listener = build_listener(probabilities)
    assert len(drive(listener, audio)) == 1


def test_reset_drops_the_open_segment() -> None:
    probabilities = [0.02] * 20 + [0.95] * 5 + [0.02] * 20
    audio = np.concatenate(
        [
            blocks_for(20, synth.silence(1.0)),
            blocks_for(5, synth.speech_like(1.0)),
            blocks_for(20, synth.silence(1.0)),
        ]
    )
    scripted = fake_vad.ScriptedVad(probabilities)
    listener = VadListener(
        VadSegmenter(scripted), EnergyDetector(threshold_rms=0.01, min_duration_ms=100.0)
    )

    head = audio[: 25 * BLOCK]
    assert drive(listener, head) == []
    listener.reset()

    assert drive(listener, audio[25 * BLOCK :]) == []
    assert scripted.reset_count == 1
