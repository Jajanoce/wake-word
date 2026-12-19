"""Behavior tests for the engine factory and its environment settings (S3/S5).

The factory is the single place that turns `WAKE_*` settings into a listener
factory plus the capture transcriber. Unit tests replace the heavy constructors,
so nothing here loads a model or CUDA; the real stacks are covered by the
engine-specific tests and the end-to-end run.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

import fake_vad
from wake_worker import engines, models
from wake_worker.detectors import Detection
from wake_worker.engines import Engine, EngineConfigError, EngineSettings, build_engine
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE


class FakeDetector:
    name = "fake"

    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs

    def reset(self) -> None:
        return

    def detect(self, audio, *, started_at=None):
        return None


class FakeListener:
    name = "fake"

    def __init__(self, *parts) -> None:
        self.parts = parts

    def feed(self, block, *, now):
        return None

    def reset(self) -> None:
        return


class FakeWhisperEngine:
    instances: list["FakeWhisperEngine"] = []

    def __init__(self, model_dir, **kwargs) -> None:
        self.model_dir = Path(model_dir)
        self.kwargs = kwargs
        self.__class__.instances.append(self)


class FakeWhisperDetector(FakeDetector):
    name = "whisper"

    def __init__(self, model_dir=None, phrase="Makise", *, engine=None) -> None:
        super().__init__(model_dir, phrase, engine=engine)
        self.engine = engine


class FakeWhisperTranscriber:
    instance: "FakeWhisperTranscriber | None" = None

    def __init__(self, engine, *, prompt=None) -> None:
        self.engine = engine
        self.prompt = prompt
        self.__class__.instance = self


@pytest.fixture
def fake_stack(monkeypatch):
    """Replace every heavy constructor; `models.ensure` returns a fake path."""
    ensured: list[models.ModelSpec] = []
    roots: list[Path] = []
    kws_instances: list[FakeDetector] = []

    def ensure(spec, download=False, *, root=None):
        assert download is False, "the worker never downloads at launch"
        ensured.append(spec)
        roots.append(root)
        return Path("/fake") / spec.name

    def kws_detector(model_dir, phrase="Makise"):
        detector = FakeDetector(model_dir, phrase)
        kws_instances.append(detector)
        return detector

    FakeWhisperEngine.instances = []
    FakeWhisperTranscriber.instance = None
    monkeypatch.setattr(engines.models, "ensure", ensure)
    monkeypatch.setattr(engines, "KwsDetector", kws_detector)
    monkeypatch.setattr(engines, "WhisperEngine", FakeWhisperEngine)
    monkeypatch.setattr(engines, "WhisperDetector", FakeWhisperDetector)
    monkeypatch.setattr(engines, "WhisperTranscriber", FakeWhisperTranscriber)
    monkeypatch.setattr(engines, "SileroVad", lambda: "vad")
    monkeypatch.setattr(
        engines, "VadSegmenter", lambda vad, config=None: ("segmenter", vad)
    )
    monkeypatch.setattr(engines, "VadListener", FakeListener)
    return {"ensured": ensured, "roots": roots, "kws": kws_instances}


# --- settings -------------------------------------------------------------


def test_defaults_are_the_documented_values():
    settings = EngineSettings.from_environment({})

    assert settings == EngineSettings()
    assert settings.engine == "whisper"
    assert settings.whisper_model == "small"
    assert settings.device == "auto"
    assert settings.phrase == "Makise"
    assert settings.dev_wav is None
    assert settings.handoff is True


@pytest.mark.parametrize(
    "variable,value,field,expected",
    [
        ("WAKE_ENGINE", "whisper", "engine", "whisper"),
        ("WAKE_ENGINE", "kws", "engine", "kws"),
        ("WAKE_WHISPER_MODEL", "small", "whisper_model", "small"),
        ("WAKE_WHISPER_MODEL", "base", "whisper_model", "base"),
        ("WAKE_DEVICE", "cuda", "device", "cuda"),
        ("WAKE_PHRASE", "despierta", "phrase", "despierta"),
        ("WAKE_DEV_WAV", "/audio/dev.wav", "dev_wav", "/audio/dev.wav"),
        ("WAKE_HANDOFF", "off", "handoff", False),
        ("WAKE_HANDOFF", "on", "handoff", True),
    ],
)
def test_environment_values_reach_the_settings(variable, value, field, expected):
    assert getattr(EngineSettings.from_environment({variable: value}), field) == expected


@pytest.mark.parametrize(
    "variable", ["WAKE_ENGINE", "WAKE_WHISPER_MODEL", "WAKE_DEVICE", "WAKE_HANDOFF"]
)
def test_an_empty_value_uses_the_default(variable):
    assert EngineSettings.from_environment({variable: ""}) == EngineSettings()


@pytest.mark.parametrize(
    "variable,value",
    [
        ("WAKE_ENGINE", "stub"),
        ("WAKE_WHISPER_MODEL", "medium"),
        ("WAKE_DEVICE", "tpu"),
        ("WAKE_HANDOFF", "maybe"),
    ],
)
def test_bad_values_name_the_variable_and_its_choices(variable, value):
    with pytest.raises(EngineConfigError) as raised:
        EngineSettings.from_environment({variable: value})

    assert variable in str(raised.value)
    assert value in str(raised.value)
    assert "must be one of" in str(raised.value)


def test_settings_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        EngineSettings().engine = "whisper"


# --- factory --------------------------------------------------------------


def test_kws_uses_the_pinned_model_and_a_whisper_capture_transcriber(fake_stack):
    engine = build_engine(EngineSettings(engine="kws", phrase="despierta"))

    assert isinstance(engine, Engine)
    assert engine.name == "kws"
    assert fake_stack["ensured"] == [models.KWS, models.WHISPER_SMALL]
    assert len(fake_stack["kws"]) == 1
    assert fake_stack["kws"][0].args == (Path("/fake/kws"), "despierta")

    # Capture after a KWS wake still transcribes with Whisper.
    assert len(FakeWhisperEngine.instances) == 1
    whisper_engine = FakeWhisperEngine.instances[0]
    assert whisper_engine.model_dir == Path("/fake/whisper-small")
    assert FakeWhisperTranscriber.instance is not None
    assert FakeWhisperTranscriber.instance.engine is whisper_engine
    assert FakeWhisperTranscriber.instance.prompt == "Vocabulario: despierta."

    listener = engine.listener_factory()
    assert isinstance(listener, FakeListener)
    assert listener.name == "fake"
    assert listener.parts[0] == ("segmenter", "vad")
    assert listener.parts[1].args == (Path("/fake/kws"), "despierta")


def test_whisper_loads_one_engine_shared_by_detector_and_transcriber(fake_stack):
    engine = build_engine(
        EngineSettings(engine="whisper", whisper_model="small", device="cuda")
    )

    assert engine.name == "whisper"
    assert fake_stack["ensured"] == [models.WHISPER_SMALL]
    assert len(FakeWhisperEngine.instances) == 1
    whisper_engine = FakeWhisperEngine.instances[0]
    assert whisper_engine.kwargs["device"] == "cuda"

    assert FakeWhisperTranscriber.instance.engine is whisper_engine
    listener = engine.listener_factory()
    assert listener.parts[1].engine is whisper_engine
    # The real detector takes its model_dir positionally; the fake must see it.
    assert listener.parts[1].args[0] == Path("/fake/whisper-small")


def test_auto_is_the_default_device_for_whisper(fake_stack):
    build_engine(EngineSettings(engine="whisper"))

    assert FakeWhisperEngine.instances[0].kwargs["device"] == "auto"


def test_the_empty_environment_builds_whisper_small_on_auto(fake_stack):
    engine = build_engine(EngineSettings.from_environment({}))

    assert engine.name == "whisper"
    assert fake_stack["ensured"] == [models.WHISPER_SMALL]
    assert FakeWhisperEngine.instances[0].kwargs["device"] == "auto"


@pytest.mark.parametrize(
    "engine_name,missing",
    [("kws", models.KWS), ("whisper", models.WHISPER_SMALL)],
)
def test_a_missing_or_corrupt_model_is_a_launch_config_error(
    monkeypatch, engine_name, missing
):
    def ensure(spec, download=False, *, root=None):
        raise models.ModelNotAvailable(
            f"{spec.name} model is not usable in /models/{spec.name}: missing"
        )

    monkeypatch.setattr(engines.models, "ensure", ensure)

    with pytest.raises(EngineConfigError) as raised:
        build_engine(EngineSettings(engine=engine_name))

    assert missing.name in str(raised.value)
    assert "fetch_models" in str(raised.value)


def test_the_models_dir_setting_reaches_ensure(fake_stack, tmp_path):
    build_engine(EngineSettings(engine="whisper", models_dir=str(tmp_path)))

    assert fake_stack["roots"] == [tmp_path]


def test_a_host_settings_file_ignores_the_developer_environment(
    fake_stack, tmp_path, monkeypatch
):
    # A valid launch-settings.json was loaded: the default root is `<cwd>/models`,
    # even when that directory does not exist yet, and a leftover developer
    # variable or HF_HOME cannot redirect it (host mode ignores both).
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path / "stale"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache" / "hf"))
    monkeypatch.chdir(tmp_path)

    build_engine(EngineSettings(engine="whisper", source="file"))

    assert fake_stack["roots"] == [tmp_path / "models"]


def test_kws_resolves_each_model_spec_separately_with_host_default_fallback(
    tmp_path, monkeypatch
):
    cwd, xdg = tmp_path / "data", tmp_path / "xdg"

    def tiny(name, payload):
        file = models.ModelFile("model.onnx", len(payload), hashlib.sha256(payload).hexdigest())
        return models.ModelSpec(name, "owner/tiny", "0" * 40, (file,)), payload

    def put(root, spec, payload):
        directory = root / spec.name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "model.onnx").write_bytes(payload)

    kws, kws_bytes = tiny("kws", b"kws-model")
    whisper, whisper_bytes = tiny("whisper-small", b"whisper-model")
    # KWS is in the cwd's primary root; Whisper only exists in the user fallback.
    put(cwd / "models", kws, kws_bytes)
    put(xdg / "modora-wake-word" / "models", whisper, whisper_bytes)
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(engines.models, "KWS", kws)
    monkeypatch.setattr(engines, "WHISPER_SPECS", {"small": whisper, "base": whisper})
    seen: dict[str, Path] = {}

    def kws_detector(model_dir, phrase="Makise"):
        seen["kws"] = Path(model_dir)
        return FakeDetector(model_dir, phrase)

    FakeWhisperEngine.instances = []
    FakeWhisperTranscriber.instance = None
    patches = {
        "KwsDetector": kws_detector,
        "WhisperEngine": FakeWhisperEngine,
        "WhisperDetector": FakeWhisperDetector,
        "WhisperTranscriber": FakeWhisperTranscriber,
        "SileroVad": lambda: "vad",
        "VadSegmenter": lambda vad, config=None: ("segmenter", vad),
        "VadListener": FakeListener,
    }
    for name, fake in patches.items():
        monkeypatch.setattr(engines, name, fake)
    build_engine(EngineSettings(engine="kws", source="file"))
    assert seen["kws"] == cwd / "models" / "kws"
    assert FakeWhisperEngine.instances[0].model_dir == (
        xdg / "modora-wake-word" / "models" / "whisper-small"
    )


def test_a_standalone_launch_keeps_the_project_cache_root(
    fake_stack, tmp_path, monkeypatch
):
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    (tmp_path / "models").mkdir()
    monkeypatch.chdir(tmp_path)

    build_engine(EngineSettings(engine="whisper"))

    assert fake_stack["roots"] == [models.PROJECT_CACHE / "models"]


class RecordingDetector:
    """Records every finished segment the wired listener sends it."""

    name = "recording"

    def __init__(self) -> None:
        self.audio: list[np.ndarray] = []

    def detect(self, audio, *, started_at=None):
        self.audio.append(np.asarray(audio, dtype=np.float32))
        return Detection(
            word="Makise", text="Makise", confidence=1.0, latency_ms=0.0
        )

    def reset(self) -> None:
        return


def wired_listener(monkeypatch, probabilities: list[float]):
    """The real engine wiring with only the heavy models and VAD scripted."""
    scripted = fake_vad.ScriptedVad(probabilities)
    detector = RecordingDetector()
    monkeypatch.setattr(
        engines.models,
        "ensure",
        lambda spec, download=False, *, root=None: Path("/fake") / spec.name,
    )
    monkeypatch.setattr(engines, "WhisperEngine", FakeWhisperEngine)
    monkeypatch.setattr(engines, "WhisperDetector", lambda *args, **kwargs: detector)
    monkeypatch.setattr(engines, "WhisperTranscriber", FakeWhisperTranscriber)
    monkeypatch.setattr(engines, "SileroVad", lambda: scripted)
    engine = build_engine(EngineSettings(engine="whisper"))
    return engine.listener_factory(), detector


def feed_blocks(listener, stream: list[np.ndarray]) -> list[int]:
    """Feed blocks and return the indices that produced a detection."""
    found: list[int] = []
    for index, block in enumerate(stream):
        detection = listener.feed(
            block, now=1000.0 + (index + 1) * BLOCK_SAMPLES / SAMPLE_RATE
        )
        if detection is not None:
            found.append(index)
    return found


def test_the_worker_segmenter_keeps_an_800ms_pause_inside_one_segment(monkeypatch):
    # 10 blocks of speech, an 800 ms (25-block) sub-threshold pause, another 10
    # blocks of speech and sustained silence: the pause must not split the phrase
    # and instruction, and the eventual close must carry both bursts in one call.
    probabilities = (
        [0.02] * 10
        + [0.95] * 10
        + [0.02] * 25
        + [0.95] * 10
        + [0.02] * 31
    )
    listener, detector = wired_listener(monkeypatch, probabilities)
    silence = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
    first = np.full(BLOCK_SAMPLES, 0.1, dtype=np.float32)
    second = np.full(BLOCK_SAMPLES, 0.2, dtype=np.float32)
    stream = [silence] * 10 + [first] * 10 + [silence] * 25 + [second] * 10
    stream += [silence] * 31

    found = feed_blocks(listener, stream)

    assert found == [85]
    assert len(detector.audio) == 1
    segment = detector.audio[0]
    assert np.any(segment == first[0])
    assert np.any(segment == second[0])


def test_the_worker_segmenter_closes_after_exactly_31_silent_frames(monkeypatch):
    # 1000 ms at 32 ms per frame is 31 frames (992 ms): 30 silent blocks must
    # leave the segment open and the 31st closes it.
    probabilities = [0.95] * 10 + [0.02] * 31
    listener, detector = wired_listener(monkeypatch, probabilities)
    speech = np.full(BLOCK_SAMPLES, 0.1, dtype=np.float32)
    silence = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
    stream = [speech] * 10 + [silence] * 31

    found = feed_blocks(listener, stream)

    # Speech blocks are 0..9 and the 31st silent block is index 40, so index 39
    # (30 silent frames) is still inside the open segment.
    assert found == [40]
    assert len(detector.audio) == 1


def test_energy_keeps_the_test_placeholder_and_needs_no_model(monkeypatch):
    def ensure(*_args, **_kwargs):
        raise AssertionError("the energy engine must not load a model")

    monkeypatch.setattr(engines.models, "ensure", ensure)
    engine = build_engine(EngineSettings(engine="energy", phrase="Makise"))

    assert engine.name == "energy"
    assert engine.transcriber is None

    listener = engine.listener_factory()
    block = np.full(BLOCK_SAMPLES, 0.5, dtype=np.float32)
    detection = None
    for index in range(5):
        detection = detection or listener.feed(block, now=index * 0.032)
    detection = detection or listener.feed(
        np.zeros(BLOCK_SAMPLES, dtype=np.float32), now=6 * 0.032
    )

    assert detection is not None
    assert detection.word == "Makise"
