"""Behavior tests for the Whisper wake engine and capture transcriber (S5/S6).

Unit tests never load a model: `WhisperEngine` takes an injected `model_factory`
and `WhisperDetector` takes an injected engine, so decoding options, the device
fallback, the confidence mapping and the phrase match are pinned without CUDA.
The real-model tests run against the pinned CTranslate2 models in the project
cache and the local Piper voice; each skips with the exact missing reason.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import os
import subprocess
import sys
import types
import weakref
from pathlib import Path

import numpy as np
import pytest

import speech
from wake_worker import cuda_libs, models
from wake_worker.core.matcher import normalize
from wake_worker.detectors import (
    Detection,
    Detector,
    WhisperDetector,
    WhisperEngine,
    WhisperTranscriber,
)
from wake_worker.detectors.whisper import (
    PROMPT_TEMPLATE,
    SILENCE_RMS,
    WhisperStartupError,
    transcript_and_confidence,
)
from wake_worker.sources import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]


def no_preload() -> list[Path]:
    return []


def no_check() -> None:
    return None


def cuda_library_error(stage: str) -> cuda_libs.CudaLibraryError:
    soname = "libcublas.so.12" if stage == "preload" else "libcublasLt.so.12"
    prefix = "cannot preload " if stage == "preload" else ""
    return cuda_libs.CudaLibraryError(f"{prefix}{soname}: cannot open shared object file")


@dataclasses.dataclass
class FakeSegment:
    text: str
    avg_logprob: float = -0.1


class FakeModel:
    """The slice of `faster_whisper.WhisperModel` the engine uses."""

    def __init__(
        self,
        device: str,
        compute_type: str,
        *,
        text: str = " hola",
        avg_logprob: float = -0.1,
    ) -> None:
        self.model = types.SimpleNamespace(device=device, compute_type=compute_type)
        self.calls: list[dict] = []
        self._text = text
        self._avg_logprob = avg_logprob

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([FakeSegment(self._text, self._avg_logprob)]), types.SimpleNamespace()


class FailingModel(FakeModel):
    """A model whose inference fails on call or lazily after a partial segment."""

    def __init__(
        self, error: BaseException, *, device: str = "cuda",
        compute_type: str = "float16", on_iteration: bool = False,
    ) -> None:
        super().__init__(device, compute_type)
        self.error = error
        self.on_iteration = on_iteration

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if not self.on_iteration:
            raise self.error

        def segments():
            yield FakeSegment(" parcial", -0.2)
            raise self.error

        return segments(), types.SimpleNamespace()


class FakeEngine:
    """A transcript source shaped like `WhisperEngine`, with no model at all."""

    actual_device = "cpu"
    actual_compute_type = "int8"

    def __init__(self, text: str = "", confidence: float = 0.8) -> None:
        self.text = text
        self.confidence = confidence
        self.prompts: list[str | None] = []
        self.audio: list[np.ndarray] = []

    def transcribe(self, audio, *, initial_prompt=None):
        self.audio.append(np.asarray(audio))
        self.prompts.append(initial_prompt)
        return self.text, self.confidence


def make_engine(factory, *, preload=None, check=None, **kwargs) -> WhisperEngine:
    kwargs.setdefault("preload_libraries", no_preload if preload is None else preload)
    kwargs.setdefault("check_runtime", no_check if check is None else check)
    return WhisperEngine("unused-model-dir", model_factory=factory, **kwargs)


def factory_for(attempts, cuda_model, cpu_model):
    def factory(model_dir, device, compute_type):
        attempts.append((device, compute_type))
        return cuda_model if device == "cuda" else cpu_model

    return factory


def loud(seconds: float = 1.0) -> np.ndarray:
    positions = np.arange(int(seconds * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    return (0.1 * np.sin(2.0 * np.pi * 200.0 * positions)).astype(np.float32)


# --- confidence mapping ---------------------------------------------------


def test_confidence_is_the_geometric_mean_token_probability():
    text, confidence = transcript_and_confidence(
        [FakeSegment(" hola", -0.1), FakeSegment(" Makise", -0.3)]
    )

    assert text == "hola Makise"
    assert confidence == pytest.approx(math.exp(-0.2))
    assert 0.0 < confidence <= 1.0


@pytest.mark.parametrize(
    "segments",
    [
        pytest.param([], id="no-segments"),
        pytest.param([FakeSegment("  ", -0.2)], id="blank-text"),
    ],
)
def test_no_transcript_means_zero_confidence(segments):
    assert transcript_and_confidence(segments) == ("", 0.0)


@pytest.mark.parametrize(
    "logprob", [pytest.param(float("-inf"), id="minus-infinity"), pytest.param(float("nan"), id="nan")]
)
def test_non_finite_logprob_keeps_the_text_but_zeroes_the_confidence(logprob):
    assert transcript_and_confidence([FakeSegment(" x", logprob)]) == ("x", 0.0)


def test_positive_logprob_is_clamped_to_one():
    _, confidence = transcript_and_confidence([FakeSegment(" x", 0.4)])
    assert confidence == 1.0


# --- engine configuration and fallback ------------------------------------


def test_auto_prefers_cuda_then_falls_back_to_cpu_int8():
    attempts: list[tuple[str, str]] = []

    def factory(model_dir, device, compute_type):
        attempts.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("CUDA driver version is insufficient")
        return FakeModel(device, compute_type)

    engine = make_engine(factory, device="auto")

    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "int8")
    assert "CUDA driver" in str(engine.load_error)


def test_an_explicit_cuda_device_never_falls_back():
    attempts: list[str] = []

    def factory(model_dir, device, compute_type):
        attempts.append(device)
        raise RuntimeError("CUDA driver version is insufficient")

    with pytest.raises(WhisperStartupError, match="cuda"):
        make_engine(factory, device="cuda")

    assert attempts == ["cuda"]


def test_an_explicit_cpu_device_does_not_try_cuda():
    attempts: list[str] = []

    def factory(model_dir, device, compute_type):
        attempts.append(device)
        return FakeModel(device, compute_type)

    engine = make_engine(
        factory,
        device="cpu",
        compute_type="float32",
        preload=lambda: attempts.append("preload"),
        check=lambda: attempts.append("check"),
    )

    assert attempts == ["cpu"]
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "float32")


@pytest.mark.parametrize("device", ["tpu", "CUDA", ""])
def test_an_unknown_device_is_rejected(device):
    with pytest.raises(ValueError, match="device"):
        make_engine(lambda *args: FakeModel("cpu", "int8"), device=device)


def test_wrong_device_after_loading_is_a_startup_error():
    def factory(model_dir, device, compute_type):
        return FakeModel(device="cpu", compute_type="int8")

    with pytest.raises(WhisperStartupError):
        make_engine(factory, device="cuda")


@pytest.mark.parametrize(
    "failing,expected_order,missing",
    [
        ("preload", ["preload", "load:cpu"], "libcublas.so.12"),
        ("check", ["preload", "check", "load:cpu"], "libcublasLt.so.12"),
    ],
)
def test_auto_skips_cuda_when_runtime_is_unusable(failing, expected_order, missing):
    order: list[str] = []

    def preload():
        order.append("preload")
        if failing == "preload":
            raise cuda_library_error(failing)

    def check():
        order.append("check")
        if failing == "check":
            raise cuda_library_error(failing)

    def factory(model_dir, device, compute_type):
        order.append(f"load:{device}")
        return FakeModel(device, compute_type)

    engine = make_engine(factory, device="auto", preload=preload, check=check)

    assert order == expected_order
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "int8")
    assert missing in str(engine.load_error)


@pytest.mark.parametrize(
    "device,available,attempts_expected,state,error",
    [
        ("auto", False, [("cpu", "int8")], ("cpu", "int8"), "libcublas"),
        ("auto", True, [("cuda", "float16")], ("cuda", "float16"), None),
        ("cuda", True, [("cuda", "float16")], ("cuda", "float16"), None),
    ],
)
def test_default_runtime_check_opens_both_cublas_sonames(
    monkeypatch, device, available, attempts_expected, state, error
):
    opened: list[str] = []

    def fake_cdll(soname: str, *args, **kwargs):
        opened.append(soname)
        if not available:
            raise OSError(f"{soname}: cannot open shared object file")
        return object()

    monkeypatch.setattr(cuda_libs.ctypes, "CDLL", fake_cdll)
    attempts: list[tuple[str, str]] = []
    engine = WhisperEngine(
        "unused-model-dir",
        device=device,
        model_factory=factory_for(
            attempts, FakeModel("cuda", "float16"), FakeModel("cpu", "int8")
        ),
        preload_libraries=lambda: opened.append("preload"),
    )

    assert opened == ["preload", "libcublas.so.12", "libcublasLt.so.12"]
    assert attempts == attempts_expected
    assert (engine.actual_device, engine.actual_compute_type) == state
    if error is None:
        assert engine.load_error is None
    else:
        assert error in str(engine.load_error)


@pytest.mark.parametrize("failing", ["preload", "check"])
def test_explicit_cuda_without_runtime_is_a_startup_error(failing):
    attempts: list[tuple[str, str]] = []

    def preload():
        if failing == "preload":
            raise cuda_library_error(failing)

    def check():
        if failing == "check":
            raise cuda_library_error(failing)

    with pytest.raises(WhisperStartupError) as raised:
        make_engine(
            factory_for(
                attempts, FakeModel("cuda", "float16"), FakeModel("cpu", "int8")
            ),
            device="cuda",
            preload=preload,
            check=check,
        )

    assert attempts == []
    assert "cuda" in str(raised.value).lower()
    assert "libcublas" in str(raised.value)


@pytest.mark.parametrize(
    "error,on_iteration,missing",
    [
        pytest.param(
            RuntimeError("CUDA driver version is insufficient for CUDA runtime version"),
            False,
            "CUDA driver",
            id="call-driver",
        ),
        pytest.param(
            RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"),
            True,
            "libcublas.so.12",
            id="lazy-cublas",
        ),
    ],
)
def test_auto_falls_back_to_cpu_int8_on_first_cuda_inference_failure(
    error, on_iteration, missing
):
    attempts: list[tuple[str, str]] = []
    cuda_model = FailingModel(error, on_iteration=on_iteration)
    cpu_model = FakeModel("cpu", "int8", text=" Makise", avg_logprob=-0.2)
    engine = make_engine(factory_for(attempts, cuda_model, cpu_model), device="auto")

    text, confidence = engine.transcribe(loud(), initial_prompt="Vocabulario: Makise.")

    assert text == "Makise" and "parcial" not in text
    assert confidence == pytest.approx(math.exp(-0.2))
    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "int8")
    assert missing in str(engine.load_error)
    assert len(cuda_model.calls) == 1
    assert len(cpu_model.calls) == 1
    assert cpu_model.calls[0]["initial_prompt"] == "Vocabulario: Makise."
    assert cpu_model.calls[0]["language"] == "es"

    assert engine.transcribe(loud())[0] == "Makise"
    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert len(cuda_model.calls) == 1
    assert len(cpu_model.calls) == 2


@pytest.mark.parametrize("surface", ["constructor", "call", "lazy-iterator"])
def test_auto_fallback_detaches_load_error_and_releases_cuda_model(surface):
    class PayloadError(RuntimeError):
        def __str__(self):
            return self.args[0]

    message = "CUDA driver version is insufficient"
    error_refs: list[weakref.ref] = []
    model_refs: list[weakref.ref] = []
    cpu_model = FakeModel("cpu", "int8", text=" Makise", avg_logprob=-0.2)

    def factory(model_dir, device, compute_type):
        if device != "cuda":
            return cpu_model
        error = PayloadError(message, object())
        error.__cause__ = LookupError("cause")
        error.__context__ = LookupError("context")
        error_refs.append(weakref.ref(error))
        if surface == "constructor":
            raise error
        model = FailingModel(error, on_iteration=surface == "lazy-iterator")
        model_refs.append(weakref.ref(model))
        return model

    engine = make_engine(factory, device="auto")
    if surface != "constructor":
        assert engine.transcribe(loud())[0] == "Makise"
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "int8")
    gc.collect()
    if model_refs:
        assert model_refs[0]() is None
    assert error_refs[0]() is None
    diagnostic = engine.load_error
    assert type(diagnostic) is RuntimeError and str(diagnostic) == message
    assert diagnostic.args == (message,)
    assert diagnostic.__traceback__ is None
    assert diagnostic.__cause__ is None and diagnostic.__context__ is None


def test_shared_engine_fallback_updates_detector_and_transcriber():
    attempts: list[tuple[str, str]] = []
    cuda_model = FailingModel(RuntimeError("CUBLAS_STATUS_NOT_INITIALIZED"))
    cpu_model = FakeModel("cpu", "int8", text=" Makise", avg_logprob=-0.1)
    engine = make_engine(factory_for(attempts, cuda_model, cpu_model), device="auto")
    detector = WhisperDetector("unused-model-dir", engine=engine)
    transcriber = WhisperTranscriber(engine)

    detection = detector.detect(loud())

    assert detection is not None and detection.word == "Makise"
    assert (detector.actual_device, detector.actual_compute_type) == ("cpu", "int8")
    text, confidence = transcriber.transcribe(loud())
    assert (text, confidence) == ("Makise", pytest.approx(math.exp(-0.1)))
    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert len(cuda_model.calls) == 1


def test_auto_falls_back_once_when_the_cpu_retry_also_fails():
    attempts: list[tuple[str, str]] = []
    cuda_model = FailingModel(RuntimeError("CUDA driver version is insufficient"))
    cpu_model = FailingModel(
        RuntimeError("model inference failed"), device="cpu", compute_type="int8"
    )
    engine = make_engine(factory_for(attempts, cuda_model, cpu_model), device="auto")

    with pytest.raises(RuntimeError, match="model inference failed") as raised:
        engine.transcribe(loud())
    assert raised.value.__context__ is None

    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert (engine.actual_device, engine.actual_compute_type) == ("cpu", "int8")
    assert len(cuda_model.calls) == 1
    assert len(cpu_model.calls) == 1


@pytest.mark.parametrize(
    "error,on_iteration",
    [
        pytest.param(ValueError("audio data must be finite"), False, id="data"),
        pytest.param(RuntimeError("model file is corrupt"), False, id="model"),
        pytest.param(RuntimeError("decoder failed"), False, id="inference"),
        pytest.param(RuntimeError("invalid token data"), True, id="lazy-iterator"),
    ],
)
def test_auto_does_not_retry_unrelated_inference_errors(error, on_iteration):
    attempts: list[tuple[str, str]] = []
    cuda_model = FailingModel(error, on_iteration=on_iteration)
    cpu_model = FakeModel("cpu", "int8")
    engine = make_engine(factory_for(attempts, cuda_model, cpu_model), device="auto")

    with pytest.raises(type(error)) as raised:
        engine.transcribe(loud())

    assert raised.value is error
    assert attempts == [("cuda", "float16")]
    assert (engine.actual_device, engine.actual_compute_type) == ("cuda", "float16")
    assert cpu_model.calls == []


def test_explicit_cuda_does_not_fall_back_when_inference_fails():
    attempts: list[tuple[str, str]] = []
    cuda_model = FailingModel(RuntimeError("CUDA driver version is insufficient"))
    engine = make_engine(
        factory_for(attempts, cuda_model, FakeModel("cpu", "int8")), device="cuda"
    )

    with pytest.raises(RuntimeError, match="CUDA driver"):
        engine.transcribe(loud())

    assert attempts == [("cuda", "float16")]
    assert (engine.actual_device, engine.actual_compute_type) == ("cuda", "float16")


# --- decoding and silence -------------------------------------------------


def test_engine_transcribes_greedily_with_the_callers_prompt():
    model = FakeModel("cpu", "int8", text=" Makise", avg_logprob=-0.2)
    engine = make_engine(lambda *args: model, device="cpu")

    text, confidence = engine.transcribe(
        loud(), initial_prompt=PROMPT_TEMPLATE.format(phrase="Makise")
    )

    assert text == "Makise"
    assert confidence == pytest.approx(math.exp(-0.2))
    options = model.calls[0]
    assert options["beam_size"] == 1
    assert options["temperature"] == 0.0
    assert options["language"] == "es"
    assert options["initial_prompt"] == "Vocabulario: Makise."
    assert options["condition_on_previous_text"] is False
    assert options["vad_filter"] is False


@pytest.mark.parametrize(
    "audio",
    [
        pytest.param(np.zeros(0, dtype=np.float32), id="empty"),
        pytest.param(np.zeros(SAMPLE_RATE, dtype=np.float32), id="silence"),
        pytest.param(
            np.full(SAMPLE_RATE, SILENCE_RMS / 2.0, dtype=np.float32), id="near-silent"
        ),
    ],
)
def test_near_silent_audio_never_reaches_the_model(audio):
    model = FakeModel("cpu", "int8")
    engine = make_engine(lambda *args: model, device="cpu")

    assert engine.transcribe(audio) == ("", 0.0)
    assert model.calls == []


# --- detector -------------------------------------------------------------


def test_detector_exposes_the_seam_and_matches_case_and_accents():
    engine = FakeEngine(" Hola, MÁKISE, ¿me escuchas?", confidence=0.75)
    detector = WhisperDetector("unused-model-dir", engine=engine)

    detection = detector.detect(loud(), started_at=0.0)

    assert isinstance(detector, Detector)
    assert detector.name == "whisper"
    assert isinstance(detection, Detection)
    assert detection.word == "Makise"
    assert detection.text == " Hola, MÁKISE, ¿me escuchas?"
    assert detection.confidence == 0.75
    assert detection.latency_ms >= 0.0
    assert engine.prompts == ["Vocabulario: Makise."]


def test_detector_ignores_a_transcript_without_the_phrase():
    detector = WhisperDetector("unused-model-dir", engine=FakeEngine("hola, ¿me escuchas?"))
    assert detector.detect(loud()) is None


def test_detector_uses_the_configured_phrase_and_its_derived_prompt():
    engine = FakeEngine("despierta ya, por favor")
    detector = WhisperDetector("unused-model-dir", phrase="despierta", engine=engine)

    detection = detector.detect(loud())

    assert detection is not None
    assert detection.word == "despierta"
    assert engine.prompts == ["Vocabulario: despierta."]


def test_detector_reset_is_harmless_and_keeps_the_engine():
    engine = FakeEngine("Makise")
    detector = WhisperDetector("unused-model-dir", engine=engine)
    detector.reset()
    assert detector.detect(loud()) is not None


# --- transcriber ----------------------------------------------------------


def test_transcriber_shares_the_detectors_engine():
    engine = FakeEngine("abre la ventana", confidence=0.6)
    detector = WhisperDetector("unused-model-dir", engine=engine)
    transcriber = WhisperTranscriber(detector.engine)

    assert transcriber.engine is detector.engine
    text, confidence = transcriber.transcribe(loud())

    assert (text, confidence) == ("abre la ventana", 0.6)
    assert len(engine.audio) == 1


def test_transcriber_forwards_its_prompt():
    engine = FakeEngine("hola Makise")
    transcriber = WhisperTranscriber(engine, prompt="Vocabulario: Makise.")

    transcriber.transcribe(loud())

    assert engine.prompts == ["Vocabulario: Makise."]


# --- lazy import ----------------------------------------------------------


def test_importing_detectors_does_not_import_the_whisper_stack():
    code = (
        "import sys, wake_worker.detectors; "
        "assert 'faster_whisper' not in sys.modules, 'faster_whisper imported eagerly'; "
        "assert 'ctranslate2' not in sys.modules, 'ctranslate2 imported eagerly'"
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


# --- real models ----------------------------------------------------------


def model_problems(spec: models.ModelSpec) -> list[str]:
    return models.verify(spec)


BASE_PROBLEMS = model_problems(models.WHISPER_BASE)
SMALL_PROBLEMS = model_problems(models.WHISPER_SMALL)
SPEECH_REASON = speech.unavailable_reason()


@pytest.mark.skipif(bool(BASE_PROBLEMS), reason="; ".join(BASE_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_real_whisper_base_detects_the_spoken_phrase_on_cpu():
    detector = WhisperDetector(
        models.model_dir(models.WHISPER_BASE), device="cpu", compute_type="int8"
    )
    assert detector.actual_device == "cpu"
    # CTranslate2 resolves "int8" for Whisper to "int8_float32"; the worker
    # reports what was really loaded instead of the requested alias.
    assert detector.actual_compute_type is not None
    assert detector.actual_compute_type.startswith("int8")

    detection = detector.detect(speech.utterance())

    assert detection is not None, "the spoken phrase was not detected"
    print(
        f"whisper-base cpu: text={detection.text!r} "
        f"score={detection.confidence:.3f} latency_ms={detection.latency_ms:.1f}"
    )
    assert detection.word == "Makise"
    assert "makise" in normalize(detection.text)
    assert 0.0 < detection.confidence <= 1.0


@pytest.mark.skipif(bool(SMALL_PROBLEMS), reason="; ".join(SMALL_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_real_whisper_small_detects_the_spoken_phrase_on_cpu():
    detector = WhisperDetector(
        models.model_dir(models.WHISPER_SMALL), device="cpu", compute_type="int8"
    )

    detection = detector.detect(speech.utterance())

    assert detection is not None, "the spoken phrase was not detected"
    print(
        f"whisper-small cpu: text={detection.text!r} "
        f"score={detection.confidence:.3f} latency_ms={detection.latency_ms:.1f}"
    )
    assert detection.word == "Makise"


@pytest.mark.skipif(bool(BASE_PROBLEMS), reason="; ".join(BASE_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
@pytest.mark.parametrize(
    "audio,label",
    [
        pytest.param(
            "hola, ¿me escuchas?",
            "speech without the phrase",
            id="other-speech",
        ),
        pytest.param(None, "silence", id="silence"),
        pytest.param("noise", "low noise", id="low-noise"),
    ],
)
def test_real_whisper_base_negatives_do_not_fire(audio, label):
    detector = WhisperDetector(models.model_dir(models.WHISPER_BASE), device="cpu")
    if audio is None:
        samples = np.zeros(SAMPLE_RATE, dtype=np.float32)
    elif audio == "noise":
        samples = np.random.default_rng(7).normal(0.0, 0.01, SAMPLE_RATE).astype(
            np.float32
        )
    else:
        samples = speech.utterance(audio)

    detection = detector.detect(samples)

    print(f"whisper-base cpu negative ({label}): detections={int(detection is not None)}")
    assert detection is None


@pytest.mark.skipif(bool(BASE_PROBLEMS), reason="; ".join(BASE_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_real_transcriber_returns_the_phrase_from_the_shared_engine():
    detector = WhisperDetector(models.model_dir(models.WHISPER_BASE), device="cpu")
    transcriber = WhisperTranscriber(
        detector.engine, prompt=f"Vocabulario: {detector.phrase}."
    )

    text, confidence = transcriber.transcribe(speech.utterance())

    print(f"whisper-base transcriber: text={text!r} confidence={confidence:.3f}")
    assert transcriber.engine is detector.engine
    assert "makise" in normalize(text)
    assert 0.0 < confidence <= 1.0


CUDA_REASON = None
if not (Path("/dev/nvidia0").exists() or Path("/proc/driver/nvidia/version").exists()):
    CUDA_REASON = "no NVIDIA kernel driver on this machine"


@pytest.mark.skipif(CUDA_REASON is not None, reason=CUDA_REASON or "")
@pytest.mark.skipif(bool(BASE_PROBLEMS), reason="; ".join(BASE_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_real_whisper_cuda_if_ctranslate2_can_use_the_gpu():
    try:
        engine = WhisperEngine(
            models.model_dir(models.WHISPER_BASE), device="cuda", compute_type="float16"
        )
    except WhisperStartupError as exc:
        pytest.skip(f"ctranslate2 4.9.2 cannot use CUDA here: {exc}")

    assert engine.actual_device == "cuda"
    assert engine.actual_compute_type == "float16"
    detector = WhisperDetector("unused", engine=engine)

    first = detector.detect(speech.utterance())
    second = detector.detect(speech.utterance())

    assert first is not None and second is not None
    print(
        f"whisper-base cuda/float16: "
        f"first_latency_ms={first.latency_ms:.1f} "
        f"steady_latency_ms={second.latency_ms:.1f} score={second.confidence:.3f}"
    )
