"""Tests for the Silero VAD wrapper (S3, S4): laziness and real inference.

The import test pins the design constraint that importing the core package stays
light: `faster_whisper` and `onnxruntime` may only enter `sys.modules` when a
`SileroVad` is actually constructed. The inference tests use locally synthesized
speech and are skipped, with a named reason, when the local tools are missing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fake_vad
import speech
from wake_worker.core import SileroVad, VadModel
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE

SRC = Path(__file__).resolve().parents[1] / "src"
HEAVY_MODULES = ("faster_whisper", "onnxruntime")


def run_python(code: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    return subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def test_vad_lazy_import() -> None:
    """Importing the core must not import the VAD runtime."""
    result = run_python(
        "import sys\n"
        "import wake_worker.core\n"
        "from wake_worker.core import matcher, ring, segmenter, vad\n"
        "print([name for name in ('faster_whisper', 'onnxruntime') if name in sys.modules])\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_constructing_silero_vad_loads_the_heavy_modules() -> None:
    # The counterpart of the test above: the import is deferred, not dropped.
    result = run_python(
        "import sys\n"
        "from wake_worker.core import SileroVad\n"
        "before = [name for name in ('faster_whisper', 'onnxruntime') if name in sys.modules]\n"
        "SileroVad()\n"
        "after = [name for name in ('faster_whisper', 'onnxruntime') if name in sys.modules]\n"
        "print(before, after)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[] ['faster_whisper', 'onnxruntime']"


def test_the_scripted_fake_satisfies_the_vad_protocol() -> None:
    assert isinstance(fake_vad.ScriptedVad([]), VadModel)


def test_missing_speech_tools_are_reported_with_a_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(speech, "PIPER", Path("/nonexistent/piper"))
    reason = speech.unavailable_reason()
    assert reason is not None
    assert "piper" in reason
    assert speech.available() is False


@pytest.fixture(scope="module")
def silero() -> SileroVad:
    reason = speech.unavailable_reason()
    if reason is not None:
        pytest.skip(f"real speech unavailable: {reason}")
    return SileroVad()


def probabilities(vad: VadModel, samples: np.ndarray) -> list[float]:
    """Feed whole 512-sample windows through the streaming model in order."""
    vad.reset()
    return [
        vad.probability(samples[offset : offset + BLOCK_SAMPLES])
        for offset in range(0, samples.size - samples.size % BLOCK_SAMPLES, BLOCK_SAMPLES)
    ]


def test_silence_and_low_noise_stay_quiet(silero: SileroVad) -> None:
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    quiet = probabilities(silero, silence)
    assert max(quiet) < 0.1, quiet

    noise = np.random.default_rng(0).standard_normal(SAMPLE_RATE).astype(np.float32) * 0.005
    noisy = probabilities(silero, noise)
    assert max(noisy) < 0.2, noisy


def test_real_speech_raises_high_probabilities(silero: SileroVad) -> None:
    samples = speech.utterance()
    assert samples.dtype == np.float32
    assert samples.size > SAMPLE_RATE  # a spoken phrase, not a click

    probs = probabilities(silero, samples)

    assert max(probs) > 0.8, probs
    assert sum(1 for p in probs if p >= 0.5) > len(probs) / 2, probs


def test_reset_restores_the_initial_streaming_state(silero: SileroVad) -> None:
    half = speech.utterance()[: SAMPLE_RATE // 2]
    first = probabilities(silero, half)
    second = probabilities(silero, half)
    assert first == pytest.approx(second)


def test_reusing_the_input_buffer_does_not_change_the_probabilities(
    silero: SileroVad,
) -> None:
    # R3-002/R4-001: the VAD keeps the 64-sample context, so it must copy it
    # instead of holding a view into the caller's block.
    samples = speech.utterance()
    fresh = probabilities(silero, samples)

    silero.reset()
    reused: list[float] = []
    block = np.empty(BLOCK_SAMPLES, dtype=np.float32)
    for offset in range(0, samples.size - samples.size % BLOCK_SAMPLES, BLOCK_SAMPLES):
        block[:] = samples[offset : offset + BLOCK_SAMPLES]
        reused.append(silero.probability(block))

    assert reused == pytest.approx(fresh)
