"""Engine wiring from a settings file or the environment to a listener (S3/S5).

Settings arrive from `launch-settings.json` in the worker's cwd (the host's file,
see `wake_worker.settings`), else from these environment variables, never argv:

| variable | values | default |
|---|---|---|
| `WAKE_ENGINE` | `kws`, `whisper`, `energy` | `whisper` |
| `WAKE_WHISPER_MODEL` | `base`, `small` | `small` |
| `WAKE_DEVICE` | `auto`, `cpu`, `cuda` | `auto` |
| `WAKE_PHRASE` | any phrase with a word character | `Makise` |
| `WAKE_DEV_WAV` | a 16 kHz mono 16-bit WAV path | unset |
| `WAKE_HANDOFF` | `on`, `off` | `on` |
| `WAKE_MODELS_DIR` | the standalone models root | the mode default (see below) |

The models root follows the settings source: a **valid `launch-settings.json`**
means the host mode, so the `models_dir` setting (default `models`, relative to
the cwd) or `<cwd>/models` is the root, and `WAKE_MODELS_DIR`/`HF_HOME` are
ignored like every other developer variable (the host launches with an empty
environment). No file, an invalid file or an environment-only launch keep the
standalone mode and its precedence `WAKE_MODELS_DIR` > `HF_HOME` sibling >
project cache (see `wake_worker.models.resolve_root`).

The defaults are the D-W2 measurement's recommendation (RESULTS.md §6): in that
corpus whisper-small is the only configuration with no false positive anywhere
and 100% wake TPR, while KWS loses one pipeline utterance in three, so KWS is an
explicit opt-in (`WAKE_ENGINE=kws`, threshold 0.25). Whisper gates on the phrase
match alone: there is no confidence threshold.

`build_engine` verifies and loads the selected model at launch, before the
handshake, so a missing or corrupt model is a launch failure (exit 4, logged on
stderr) rather than a protocol event: a worker that cannot listen must never
claim `ready`.

The real engines share one shape: `VadListener(VadSegmenter(SileroVad(),
SegmenterConfig(min_silence_ms=SEGMENT_MIN_SILENCE_MS)), detector)`. The worker
closes a wake segment after 1 s of silence instead of the vendored lab default
(320 ms), so a pause inside a one-breath instruction does not split the segment;
the bench keeps the lab default. Capture always transcribes with Whisper, so a
`kws` wake still answers `capture` with a Whisper transcript; `whisper` shares
the one loaded model between its detector and its transcriber. `energy` is the
documented test-only placeholder and has no transcriber.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from . import models
from .core import SegmenterConfig, SileroVad, VadSegmenter
from .detectors import (
    Detector,
    EnergyDetector,
    KwsDetector,
    WhisperDetector,
    WhisperEngine,
    WhisperTranscriber,
)
from .detectors.whisper import DEFAULT_LANGUAGE, PROMPT_TEMPLATE
from .listener import Listener, SimpleSegmentListener, VadListener
from .worker import Transcriber

ENGINES: Final = ("kws", "whisper", "energy")
WHISPER_MODELS: Final = ("base", "small")
DEVICES: Final = ("auto", "cpu", "cuda")
FILE_SOURCE: Final = "file"
"""A valid `launch-settings.json`: the host launch, whose root is `<cwd>/models`
by default and which ignores the developer environment."""
ENVIRONMENT_VARIABLES: Final = (
    "WAKE_ENGINE",
    "WAKE_WHISPER_MODEL",
    "WAKE_DEVICE",
    "WAKE_PHRASE",
    "WAKE_DEV_WAV",
    "WAKE_HANDOFF",
    "WAKE_MODELS_DIR",
)
"""The developer fallback variables; none set means the safe defaults."""

ENERGY_RMS_THRESHOLD: Final = 0.02
ENERGY_MIN_DURATION_MS: Final = 100.0
SEGMENT_MIN_BLOCKS: Final = 4
SEGMENT_MAX_BLOCKS: Final = 96
SEGMENT_MIN_SILENCE_MS: Final = 1000
"""Worker VAD tail silence before a wake segment closes (31 frames = 992 ms)."""

WHISPER_SPECS: Final = {
    "base": models.WHISPER_BASE,
    "small": models.WHISPER_SMALL,
}


class EngineConfigError(RuntimeError):
    """The settings or the model they select cannot start a worker."""


@dataclass(frozen=True, slots=True)
class EngineSettings:
    """Everything `build_engine` needs, read once from the file or environment."""

    engine: str = "whisper"
    whisper_model: str = "small"
    device: str = "auto"
    phrase: str = "Makise"
    dev_wav: str | None = None
    handoff: bool = True
    """T7: reuse the detected wake segment for capture instead of recording."""
    models_dir: str = ""
    """The pinned models root: "" keeps the mode default, host mode resolves it.

    A valid settings file defaults this key to `models` (relative to the cwd);
    an absolute path is allowed. `models.resolve_root` resolves it against the
    data directory, never against an environment requirement. The standalone
    launch keeps "" so `WAKE_MODELS_DIR` and `HF_HOME` still apply there.
    """
    source: str = "defaults"
    """Which source produced the values: `file`, `env` or `defaults` (metadata).

    Provenance, not a value the host supplies: `mode` derives the models root
    policy from it, so a valid settings file selects the host's `<cwd>/models`.
    """

    @property
    def mode(self) -> str:
        """`host` after a valid settings file, otherwise the standalone mode."""
        if self.source == FILE_SOURCE:
            return models.HOST_MODE
        return models.STANDALONE_MODE

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> "EngineSettings":
        source = os.environ if environ is None else environ
        values = cls()
        engine = source.get("WAKE_ENGINE") or values.engine
        whisper_model = source.get("WAKE_WHISPER_MODEL") or values.whisper_model
        device = source.get("WAKE_DEVICE") or values.device
        phrase = source.get("WAKE_PHRASE") or values.phrase
        dev_wav = source.get("WAKE_DEV_WAV") or None
        handoff = source.get("WAKE_HANDOFF") or "on"
        _check("WAKE_ENGINE", engine, ENGINES)
        _check("WAKE_WHISPER_MODEL", whisper_model, WHISPER_MODELS)
        _check("WAKE_DEVICE", device, DEVICES)
        _check("WAKE_HANDOFF", handoff, ("on", "off"))
        configured = any(source.get(name) for name in ENVIRONMENT_VARIABLES)
        return cls(
            engine=engine,
            whisper_model=whisper_model,
            device=device,
            phrase=phrase,
            dev_wav=dev_wav,
            handoff=handoff == "on",
            source="env" if configured else "defaults",
        )


def _check(variable: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise EngineConfigError(
            f"{variable} must be one of {', '.join(choices)}; got {value!r}"
        )


@dataclass(frozen=True, slots=True)
class Engine:
    """The worker's engine seam: what to listen with and what to transcribe with."""

    name: str
    listener_factory: Callable[[], Listener]
    transcriber: Transcriber | None = None
    models_used: tuple[str, ...] = field(default_factory=tuple)


def _ensure(spec: models.ModelSpec, root: Path) -> Path:
    """The verified model directory under `root`, or a launch-time config error."""
    try:
        return models.ensure(spec, root=root)
    except models.ModelNotAvailable as exc:
        raise EngineConfigError(
            f"{exc}; fetch it with "
            f"`python -m wake_worker.fetch_models {spec.name}`"
        ) from exc


def _vad_listener(detector: Detector) -> Callable[[], Listener]:
    def build() -> Listener:
        config = SegmenterConfig(min_silence_ms=SEGMENT_MIN_SILENCE_MS)
        return VadListener(VadSegmenter(SileroVad(), config), detector)

    return build


def _whisper_engine(
    settings: EngineSettings, spec: models.ModelSpec, root: Path
) -> tuple[Path, WhisperEngine]:
    model_dir = _ensure(spec, root)
    return model_dir, WhisperEngine(
        model_dir,
        device=settings.device,
        language=DEFAULT_LANGUAGE,
    )


def build_engine(settings: EngineSettings) -> Engine:
    """Load the selected engine; raises `EngineConfigError` before `ready`."""
    if settings.engine == "energy":
        detector = EnergyDetector(
            ENERGY_RMS_THRESHOLD, ENERGY_MIN_DURATION_MS, word=settings.phrase
        )

        def build_placeholder() -> Listener:
            return SimpleSegmentListener(
                detector,
                ENERGY_RMS_THRESHOLD,
                SEGMENT_MIN_BLOCKS,
                SEGMENT_MAX_BLOCKS,
            )

        return Engine(name="energy", listener_factory=build_placeholder)

    whisper_spec = WHISPER_SPECS[settings.whisper_model]
    root = models.resolve_root(settings.models_dir, mode=settings.mode)
    if settings.engine == "kws":
        detector = KwsDetector(_ensure(models.KWS, root), phrase=settings.phrase)
        _, whisper_engine = _whisper_engine(settings, whisper_spec, root)
        transcriber = WhisperTranscriber(
            whisper_engine,
            prompt=PROMPT_TEMPLATE.format(phrase=settings.phrase),
        )
        return Engine(
            name="kws",
            listener_factory=_vad_listener(detector),
            transcriber=transcriber,
            models_used=(models.KWS.name, whisper_spec.name),
        )

    whisper_dir, whisper_engine = _whisper_engine(settings, whisper_spec, root)
    detector = WhisperDetector(
        whisper_dir, phrase=settings.phrase, engine=whisper_engine
    )
    return Engine(
        name="whisper",
        listener_factory=_vad_listener(detector),
        transcriber=WhisperTranscriber(
            whisper_engine, prompt=PROMPT_TEMPLATE.format(phrase=settings.phrase)
        ),
        models_used=(whisper_spec.name,),
    )
