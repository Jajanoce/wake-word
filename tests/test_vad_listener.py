"""End-to-end tests for the VAD listener (S8 + S4): segmenter in, Detection out.

The listener feeds 32 ms blocks to the segmenter and calls the detector once per
finished segment, so a stream of silence, speech and silence must yield exactly
one detection per utterance — and re-arm for the next one.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import fake_vad
import synth
from wake_worker.core import VadSegmenter
from wake_worker.detectors import Detection, EnergyDetector
from wake_worker.listener import VadListener
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE

BLOCK = BLOCK_SAMPLES
# Same clock as time.perf_counter(), which the energy detector uses for latency:
# a fixed 1000.0 made latency negative on machines with under ~1000 s of uptime.
T0 = time.perf_counter()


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


# --- tail padding ---------------------------------------------------------


class RecordingDetector:
    """Records every audio block the listener hands it; optionally detects one."""

    name = "recording"

    def __init__(self, result: Detection | None = None) -> None:
        self.result = result
        self.audio: list[np.ndarray] = []
        self.reset_count = 0

    def detect(self, audio: np.ndarray, *, started_at: float | None = None):
        self.audio.append(np.asarray(audio, dtype=np.float32))
        return self.result

    def reset(self) -> None:
        self.reset_count += 1


def speech_run() -> np.ndarray:
    """A clean utterance with enough silence on both sides to close its segment."""
    return np.concatenate(
        [
            blocks_for(20, synth.silence(1.0)),
            blocks_for(30, synth.speech_like(1.0)),
            blocks_for(40, synth.silence(1.0)),
        ]
    )


PROBABILITIES = [0.02] * 20 + [0.95] * 30 + [0.02] * 40


def test_the_detector_receives_the_segment_plus_a_zero_tail() -> None:
    # T7: the streaming spotter needs a completed decode chunk, so the listener
    # pads the segment it submits, never the capture path. The default is 400 ms
    # and the unpadded detector call is exactly the old behavior.
    audio = speech_run()
    plain = RecordingDetector()
    padded = RecordingDetector()
    drive(
        VadListener(
            VadSegmenter(fake_vad.ScriptedVad(list(PROBABILITIES))),
            plain,
            tail_pad_ms=0,
        ),
        audio,
    )
    drive(
        VadListener(
            VadSegmenter(fake_vad.ScriptedVad(list(PROBABILITIES))), padded
        ),
        audio,
    )

    assert len(plain.audio) == len(padded.audio) == 1
    pad_samples = int(round(0.400 * SAMPLE_RATE))
    assert padded.audio[0].size == plain.audio[0].size + pad_samples
    assert np.array_equal(padded.audio[0][: plain.audio[0].size], plain.audio[0])
    assert np.array_equal(
        padded.audio[0][plain.audio[0].size :],
        np.zeros(pad_samples, dtype=np.float32),
    )


def test_a_negative_tail_pad_is_rejected() -> None:
    with pytest.raises(ValueError, match="tail_pad_ms"):
        VadListener(
            VadSegmenter(fake_vad.ScriptedVad([])),
            RecordingDetector(),
            tail_pad_ms=-1,
        )


# --- wake-segment handoff -------------------------------------------------


def test_a_detection_keeps_its_unpadded_segment_until_it_is_taken() -> None:
    # The handoff sends the audio the detector judged, without the tail pad.
    detector = RecordingDetector(
        Detection(word="energy", text="energy", confidence=1.0, latency_ms=0.0)
    )
    listener = VadListener(
        VadSegmenter(fake_vad.ScriptedVad(list(PROBABILITIES))), detector
    )

    assert len(drive(listener, speech_run())) == 1
    pending = listener.take_pending_segment()

    assert pending is not None
    judged = detector.audio[0]
    assert pending.size == judged.size - int(round(0.400 * SAMPLE_RATE))
    assert np.array_equal(pending, judged[: pending.size])
    assert listener.take_pending_segment() is None


def test_reset_forgets_the_pending_segment() -> None:
    detector = RecordingDetector(
        Detection(word="energy", text="energy", confidence=1.0, latency_ms=0.0)
    )
    listener = VadListener(
        VadSegmenter(fake_vad.ScriptedVad(list(PROBABILITIES))), detector
    )

    assert len(drive(listener, speech_run())) == 1
    listener.reset()

    assert listener.take_pending_segment() is None
