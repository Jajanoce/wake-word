"""Whisper as the wake engine and as the capture transcriber (S5/S6/S7).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/wake_v2/detectors.py`
(`WhisperDetector`, lines 57-119) and
`research/whisper-wake/scripts/common.py` (`ModelRunner.load`, lines 298-317),
part of the owner's AGPL-3.0 project. Reused ideas: faster-whisper over one VAD
segment, beam 1 and temperature 0, the vocabulary hint prompt, `actual_device` /
`actual_compute_type` read back from the loaded model, a CPU int8 fallback only
when the device was `auto`, and a hard error for an explicit device. Rewritten for
this worker: one `WhisperEngine` owns the loaded model so the detector and the
capture transcriber share it, the phrase comes from S6 and the hint prompt is
derived from it, the result is the `Detection` seam (not a label list), and the
venv's NVIDIA libraries are preloaded in-process instead of touching `PATH`.

Confidence: `transcript_and_confidence` reports `exp(mean(avg_logprob))` over the
non-empty segments, i.e. the geometric mean token probability, clamped to 0..1
(a missing, NaN or -inf logprob yields 0.0). That is the probability the decoder
assigns to the tokens it produced, not the wake decision: the `PhraseMatcher`
decides the match.

Empty or near-silent audio (RMS <= `SILENCE_RMS`, about -60 dBFS) never reaches
the model and returns `("", 0.0)`; this keeps a quiet room from being transcribed
into a hallucinated phrase.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .. import cuda_libs
from ..core.matcher import DEFAULT_PHRASE, PhraseMatcher
from .base import Detection, rms

log = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "es"
DEFAULT_CUDA_COMPUTE_TYPE = "float16"
DEFAULT_CPU_COMPUTE_TYPE = "int8"
DEFAULT_COMPUTE_TYPES = {"cuda": DEFAULT_CUDA_COMPUTE_TYPE, "cpu": DEFAULT_CPU_COMPUTE_TYPE}
DEVICES = ("auto", "cpu", "cuda")
PROMPT_TEMPLATE = "Vocabulario: {phrase}."
"""The legacy hint prompt (`Vocabulario: Makise.`), derived from S6's phrase."""
SILENCE_RMS = 0.001
"""At or below this block RMS the audio is treated as silence (-60 dBFS)."""
CPU_THREADS = 4
"""The legacy CTranslate2 CPU thread count."""
CUDA_ERROR_MARKERS = (
    "cuda", "cublas", "cudnn", "cufft", "curand",
    "cusolver", "cusparse", "nvrtc", "nvjpeg", "nvidia driver",
)
"""Lower-case markers that identify a CUDA runtime/inference failure."""


class WhisperStartupError(RuntimeError):
    """The requested Whisper device could not be started."""


class _Transcriber(Protocol):
    """The slice of `faster_whisper.WhisperModel` the engine depends on."""

    model: object

    def transcribe(self, audio, **options): ...


ModelFactory = Callable[[Path, str, str], _Transcriber]
Preloader = Callable[[], object]
RuntimeChecker = Callable[[], object]


def _is_cuda_error(exc: BaseException) -> bool:
    """Whether an inference failure is a recognized CUDA runtime error."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = f"{type(current).__name__}: {current}".casefold()
        if any(marker in text for marker in CUDA_ERROR_MARKERS):
            return True
        current = current.__cause__ or current.__context__
    return False


def _load_model(model_dir: Path, device: str, compute_type: str) -> _Transcriber:
    """The only place `faster_whisper` is imported: engine construction."""
    from faster_whisper import WhisperModel  # lazy: detectors stay importable

    return WhisperModel(
        str(model_dir),
        device=device,
        compute_type=compute_type,
        cpu_threads=CPU_THREADS,
        local_files_only=True,
    )


def transcript_and_confidence(segments) -> tuple[str, float]:
    """Join the non-empty segment texts and map their logprobs to 0..1."""
    texts: list[str] = []
    logprobs: list[float] = []
    for segment in segments:
        text = str(getattr(segment, "text", "")).strip()
        if not text:
            continue
        texts.append(text)
        logprobs.append(float(getattr(segment, "avg_logprob", float("-inf"))))
    if not texts:
        return "", 0.0
    average = sum(logprobs) / len(logprobs)
    if not math.isfinite(average):
        return " ".join(texts), 0.0
    return " ".join(texts), math.exp(min(0.0, average))


class WhisperEngine:
    """One loaded faster-whisper model, shared by detector and transcriber.

    `auto` verifies the CUDA runtime (preload plus both cuBLAS sonames) before
    choosing CUDA `float16`; a runtime, model-start or first-inference CUDA
    failure then loads CPU `int8` once and updates the effective values, keeping
    the constructor/inference CUDA error on the instance. An explicit `cuda` or
    `cpu` never falls back: a start or inference failure raises, and a model that
    reports another device after loading is rejected the same way.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        device: str = "auto",
        compute_type: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        model_factory: ModelFactory | None = None,
        preload_libraries: Preloader | None = None,
        check_runtime: RuntimeChecker | None = None,
    ) -> None:
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
        if compute_type is not None and not compute_type.strip():
            raise ValueError(f"compute_type must not be blank, got {compute_type!r}")
        self._model_dir = Path(model_dir)
        self._language = language
        self._factory = _load_model if model_factory is None else model_factory
        self._auto = device == "auto"
        self._inference_fallback_used = False
        self.load_error: BaseException | None = None
        self.actual_device: str | None = None
        self.actual_compute_type: str | None = None

        preload = (
            cuda_libs.preload_cuda_libraries
            if preload_libraries is None
            else preload_libraries
        )
        check = (
            cuda_libs.check_cuda_runtime if check_runtime is None else check_runtime
        )

        wanted = device
        if device == "auto":
            diagnostic: RuntimeError | None = None
            try:
                preload()  # the venv's NVIDIA wheels, before the first CUDA use
                check()
                model = self._load("cuda", compute_type or DEFAULT_CUDA_COMPUTE_TYPE)
                wanted = "cuda"
            except Exception as exc:  # noqa: BLE001 - any CUDA start failure degrades
                diagnostic = RuntimeError(str(exc))
            if diagnostic is not None:
                log.warning("cuda is not usable (%s); falling back to cpu/int8", diagnostic)
                self.load_error = diagnostic
                model = self._load_cpu_fallback()
                wanted = "cpu"
        else:
            try:
                if device == "cuda":
                    preload()
                    check()
                model = self._load(
                    device, compute_type or DEFAULT_COMPUTE_TYPES[device]
                )
            except WhisperStartupError:
                raise
            except Exception as exc:
                # An explicit device is a promise: never degrade silently.
                raise WhisperStartupError(
                    f"requested device {device!r} with compute type "
                    f"{compute_type or DEFAULT_COMPUTE_TYPES[device]!r} could not "
                    f"start: {exc}"
                ) from exc

        self._activate(model, wanted)

    def _load(self, device: str, compute_type: str) -> _Transcriber:
        try:
            return self._factory(self._model_dir, device, compute_type)
        except WhisperStartupError:
            raise
        except Exception as exc:
            if device == "cuda" and self.load_error is None:
                self.load_error = exc
            raise

    def _load_cpu_fallback(self) -> _Transcriber:
        try:
            return self._load("cpu", DEFAULT_CPU_COMPUTE_TYPE)
        except WhisperStartupError:
            raise
        except Exception as exc:
            raise WhisperStartupError(
                f"requested device 'cpu' with compute type "
                f"{DEFAULT_CPU_COMPUTE_TYPE!r} could not start: {exc}"
            ) from exc

    def _activate(self, model: _Transcriber, expected_device: str) -> None:
        actual_device = str(getattr(model.model, "device", ""))
        actual_compute = str(getattr(model.model, "compute_type", ""))
        if actual_device != expected_device:
            raise WhisperStartupError(
                f"requested device {expected_device!r} but the model loaded on "
                f"{actual_device!r} (device fallback is forbidden)"
            )
        self._model = model
        self.actual_device = actual_device
        self.actual_compute_type = actual_compute

    @property
    def language(self) -> str:
        return self._language

    def _run(
        self, model: _Transcriber, samples: np.ndarray, initial_prompt: str | None
    ) -> tuple[str, float]:
        segments, _info = model.transcribe(
            samples,
            language=self._language,
            beam_size=1,
            temperature=0.0,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
            word_timestamps=False,
            without_timestamps=True,
            vad_filter=False,
        )
        return transcript_and_confidence(segments)

    def _fallback_to_cpu(self, error: BaseException) -> None:
        log.warning("cuda inference is not usable (%s); falling back to cpu/int8", error)
        self._inference_fallback_used = True
        if self.load_error is None:
            self.load_error = error
        model = self._load_cpu_fallback()
        self._activate(model, "cpu")

    def transcribe(
        self, audio: np.ndarray, *, initial_prompt: str | None = None
    ) -> tuple[str, float]:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0 or rms(samples) <= SILENCE_RMS:
            return "", 0.0
        try:
            return self._run(self._model, samples, initial_prompt)
        except Exception as exc:
            if (
                not self._auto
                or self._inference_fallback_used
                or self.actual_device != "cuda"
                or not _is_cuda_error(exc)
            ):
                raise
            diagnostic = RuntimeError(str(exc))
        self._fallback_to_cpu(diagnostic)
        return self._run(self._model, samples, initial_prompt)


class WhisperDetector:
    """`Detector` over one Whisper segment: transcribe once, then match the phrase."""

    name = "whisper"

    def __init__(
        self,
        model_dir: Path | str,
        phrase: str = DEFAULT_PHRASE,
        device: str = "auto",
        compute_type: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        *,
        engine: WhisperEngine | None = None,
        matcher: PhraseMatcher | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._engine = (
            WhisperEngine(
                model_dir,
                device=device,
                compute_type=compute_type,
                language=language,
            )
            if engine is None
            else engine
        )
        self._phrase = phrase.strip() or DEFAULT_PHRASE
        self._matcher = PhraseMatcher(self._phrase) if matcher is None else matcher
        self._prompt = PROMPT_TEMPLATE.format(phrase=self._phrase)
        self._clock = clock

    @property
    def engine(self) -> WhisperEngine:
        return self._engine

    @property
    def phrase(self) -> str:
        return self._phrase

    @property
    def prompt(self) -> str:
        return self._prompt

    @property
    def actual_device(self) -> str | None:
        return self._engine.actual_device

    @property
    def actual_compute_type(self) -> str | None:
        return self._engine.actual_compute_type

    def reset(self) -> None:
        """Whisper is stateless per segment; nothing to forget."""
        return

    def detect(
        self, audio: np.ndarray, *, started_at: float | None = None
    ) -> Detection | None:
        began = self._clock()
        text, confidence = self._engine.transcribe(audio, initial_prompt=self._prompt)
        if self._matcher.match(text) is None:
            return None
        since = began if started_at is None else started_at
        return Detection(
            word=self._phrase,
            text=text,
            confidence=confidence,
            latency_ms=max(0.0, (self._clock() - since) * 1000.0),
        )


class WhisperTranscriber:
    """The worker's `Transcriber` over a `WhisperEngine` (shared with a detector).

    Pass the engine a detector already built (`WhisperTranscriber(detector.engine)`)
    so the process loads exactly one model. A path builds its own engine, for a
    capture-only configuration.
    """

    def __init__(
        self,
        engine: WhisperEngine | Path | str,
        *,
        device: str = "auto",
        compute_type: str | None = None,
        language: str = DEFAULT_LANGUAGE,
        prompt: str | None = None,
    ) -> None:
        # Only a path needs a new model; any engine-like object (including a test
        # fake) is shared as-is so one process never loads the model twice.
        self.engine = (
            WhisperEngine(
                engine, device=device, compute_type=compute_type, language=language
            )
            if isinstance(engine, (str, Path))
            else engine
        )
        self._prompt = prompt

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        return self.engine.transcribe(audio, initial_prompt=self._prompt)
