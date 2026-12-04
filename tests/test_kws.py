"""Behavior tests for the sherpa-onnx KWS engine (S5/S6) and its integration.

Unit tests pin the keyword line and the lazy import. The real-model tests run
against the pinned model fetched into the project cache; they skip with an
explicit reason when it is absent. Speech comes from the local Piper voice
(`tests/speech.py`), so no recording or network is involved.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import speech
from wake_worker import models
from wake_worker.core import SegmenterConfig, SileroVad, VadSegmenter
from wake_worker.detectors import Detector
from wake_worker.detectors.kws import (
    DEFAULT_KEYWORD,
    LEGACY_KEYWORD,
    KwsDetector,
    UnsupportedPhraseError,
    keyword_line,
    keyword_lines,
)
from wake_worker.listener import VadListener
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = models.model_dir(models.KWS)
MODEL_PROBLEMS = models.verify(models.KWS)
requires_model = pytest.mark.skipif(
    bool(MODEL_PROBLEMS),
    reason="KWS model not available: " + "; ".join(MODEL_PROBLEMS),
)


def blocks(samples: np.ndarray) -> list[np.ndarray]:
    """Split audio into 32 ms seam blocks, zero-padding the tail."""
    chunks: list[np.ndarray] = []
    for start in range(0, samples.size, BLOCK_SAMPLES):
        chunk = samples[start : start + BLOCK_SAMPLES]
        if chunk.size < BLOCK_SAMPLES:
            chunk = np.pad(chunk, (0, BLOCK_SAMPLES - chunk.size))
        chunks.append(chunk.astype(np.float32))
    return chunks


def run_detector(detector: Detector, samples: np.ndarray) -> list:
    """Feed one utterance plus tail silence through the detector."""
    audio = np.concatenate(
        [
            np.asarray(samples, dtype=np.float32),
            np.zeros(SAMPLE_RATE, dtype=np.float32),
        ]
    )
    found = []
    for block in blocks(audio):
        # The block is available now; this measures inference, not wall playback.
        detection = detector.detect(block, started_at=time.perf_counter())
        if detection is not None:
            found.append(detection)
    return found


# --- keyword line ---------------------------------------------------------


@requires_model
def test_default_phrase_reproduces_the_legacy_keyword_line():
    assert keyword_line("Makise", MODEL_DIR) == LEGACY_KEYWORD
    assert keyword_line("MAKISE", MODEL_DIR) == "▁ma k i se @MAKISE"


@requires_model
def test_custom_phrase_uses_its_own_bpe_line():
    assert keyword_line("Ayuda", MODEL_DIR) == "▁ayuda @Ayuda"
    assert keyword_lines("Ayuda", MODEL_DIR) == ("▁ayuda @Ayuda",)
    # The default keeps the observed acoustic spelling; only custom phrases are
    # regenerated from their text.
    assert keyword_lines("Makise", MODEL_DIR) == (DEFAULT_KEYWORD,)


@requires_model
@pytest.mark.parametrize(
    "phrase",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param("hola makise", id="multiword-label"),
        pytest.param("你好", id="outside-the-spanish-token-table"),
    ],
)
def test_unsupported_phrases_raise_a_clear_error(phrase):
    with pytest.raises(UnsupportedPhraseError) as raised:
        keyword_line(phrase, MODEL_DIR)
    assert phrase in str(raised.value) or phrase.strip() in str(raised.value)


@requires_model
def test_a_keyword_line_override_replaces_the_derived_line():
    detector = KwsDetector(MODEL_DIR, keyword=LEGACY_KEYWORD)

    assert detector.keyword == LEGACY_KEYWORD
    assert detector.keywords == (LEGACY_KEYWORD,)
    assert detector.phrase == "Makise"
    # The default still derives its own line; the override is opt-in only.
    assert KwsDetector(MODEL_DIR).keyword == DEFAULT_KEYWORD


@requires_model
@pytest.mark.parametrize(
    "keyword",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param("▁zzz @Makise", id="unknown-piece"),
        pytest.param("▁ma qui se", id="missing-label"),
        pytest.param("▁ma qui se\n▁ma k i se @Makise", id="two-lines"),
    ],
)
def test_an_invalid_keyword_override_is_rejected(keyword):
    with pytest.raises(UnsupportedPhraseError):
        KwsDetector(MODEL_DIR, keyword=keyword)


# --- lazy import ----------------------------------------------------------


def test_importing_detectors_does_not_import_the_onnx_engine():
    code = (
        "import sys, wake_worker.detectors; "
        "assert 'sherpa_onnx' not in sys.modules, 'sherpa_onnx imported eagerly'; "
        "assert 'sentencepiece' not in sys.modules, 'sentencepiece imported eagerly'"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )


# --- real engine ----------------------------------------------------------


@requires_model
def test_detector_exposes_the_seam_and_the_configured_keyword():
    detector = KwsDetector(MODEL_DIR)
    assert isinstance(detector, Detector)
    assert detector.name == "kws"
    assert detector.keyword == DEFAULT_KEYWORD
    assert detector.keywords == (DEFAULT_KEYWORD,)
    assert detector.phrase == "Makise"
    detector.reset()


@requires_model
@pytest.mark.skipif(
    speech.unavailable_reason() is not None, reason=speech.unavailable_reason() or ""
)
@pytest.mark.parametrize(
    "text",
    [
        pytest.param(speech.UTTERANCE, id="phrase-inside-a-sentence"),
        pytest.param("Makise, abre la ventana por favor.", id="phrase-first"),
    ],
)
def test_spoken_positive_utterances_are_detected(text):
    detector = KwsDetector(MODEL_DIR)

    found = run_detector(detector, speech.utterance(text))

    assert len(found) == 1, f"expected one detection for {text!r}, got {found!r}"
    detection = found[0]
    print(
        f"positive {text!r}: score={detection.confidence:.3f} "
        f"latency_ms={detection.latency_ms:.1f}"
    )
    assert detection.word == "Makise"
    assert detection.text == "Makise"
    assert detection.confidence == 1.0
    assert detection.latency_ms > 0.0


@requires_model
@pytest.mark.skipif(
    speech.unavailable_reason() is not None, reason=speech.unavailable_reason() or ""
)
def test_spoken_negatives_do_not_fire():
    detector = KwsDetector(MODEL_DIR)

    for text in (
        "hola, ¿me escuchas?",
        "Marisa, abre la ventana por favor.",
    ):
        found = run_detector(detector, speech.utterance(text))
        detector.reset()
        print(f"negative {text!r}: detections={len(found)}")
        assert found == [], f"false positive for {text!r}: {found!r}"


@requires_model
def test_silence_and_low_noise_do_not_fire():
    detector = KwsDetector(MODEL_DIR)
    noise = np.random.default_rng(7).normal(0.0, 0.01, SAMPLE_RATE).astype(np.float32)

    silence = run_detector(detector, np.zeros(SAMPLE_RATE, dtype=np.float32))
    detector.reset()
    low_noise = run_detector(detector, noise)
    print(f"negative silence: detections={len(silence)}")
    print(f"negative low noise: detections={len(low_noise)}")
    assert silence == []
    assert low_noise == []


# --- integrated VAD -> KWS path ------------------------------------------


@requires_model
@pytest.mark.skipif(
    speech.unavailable_reason() is not None, reason=speech.unavailable_reason() or ""
)
def test_real_vad_and_kws_detect_each_utterance_and_rearm():
    listener = VadListener(
        VadSegmenter(SileroVad(), SegmenterConfig(pre_roll_ms=300, post_roll_ms=500)),
        KwsDetector(MODEL_DIR),
    )
    audio = np.concatenate(
        [
            np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32),
            speech.utterance("hola, Makise, ¿me escuchas?"),
            np.zeros(int(1.0 * SAMPLE_RATE), dtype=np.float32),
            speech.utterance("Makise, abre la ventana por favor."),
            np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.float32),
        ]
    )

    found = []
    for block in blocks(audio):
        detection = listener.feed(block, now=time.perf_counter())
        if detection is not None:
            found.append(detection)

    assert len(found) == 2, f"expected one detection per utterance, got {found!r}"
    for detection in found:
        print(
            f"vad+kws: score={detection.confidence:.3f} "
            f"latency_ms={detection.latency_ms:.1f}"
        )
        assert detection.word == "Makise"
        assert detection.latency_ms > 0.0
    assert listener.name == "kws"


# --- tail padding on the real pipeline ------------------------------------


PADDING_TEXTS = (
    "Makise",
    "Makise.",
    "Necesito que vengas ahora, Makise.",
    "Pon música tranquila, Makise.",
)
PADDING_RATES = (0.85, 1.0, 1.2)
"""Three rates of four phrase-final positives: 12 clips, seconds to run."""


def count_end_of_phrase_detections(pad_ms: int) -> int:
    """How many of the 12 quick clips the real VAD + KWS pipeline detects."""
    listener = VadListener(
        VadSegmenter(SileroVad()), KwsDetector(MODEL_DIR), tail_pad_ms=pad_ms
    )
    hits = 0
    for text in PADDING_TEXTS:
        for scale in PADDING_RATES:
            audio = np.concatenate(
                [
                    np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32),
                    speech.utterance(text, length_scale=scale),
                    np.zeros(SAMPLE_RATE, dtype=np.float32),
                ]
            )
            detected = False
            for block in blocks(audio):
                if listener.feed(block, now=time.perf_counter()) is not None:
                    detected = True
                    break
            listener.reset()
            hits += int(detected)
    return hits


@requires_model
@pytest.mark.skipif(
    speech.unavailable_reason() is not None, reason=speech.unavailable_reason() or ""
)
def test_tail_padding_recovers_end_of_phrase_detections():
    # T6 measured 15/67 KWS positives lost through the VAD because the segment
    # ends before the streaming spotter completes a decode chunk. The padding is
    # judged only against the detector, never the capture path.
    without = count_end_of_phrase_detections(0)
    with_pad = count_end_of_phrase_detections(400)
    print(
        f"KWS end-of-phrase positives: unpadded {without}/12, "
        f"padded {with_pad}/12"
    )

    assert without < 12, "the quick clips no longer reproduce the loss"
    assert with_pad > without, "padding did not recover any positive"
