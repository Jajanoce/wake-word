"""Deterministic synthetic corpus for the D-W2 bench (S5/T6).

Everything is generated locally from the single Piper Spanish voice the tests
already use (`es_MX-claude-high`; there is no second voice on this machine), then
cached under `<project>/.build-cache/wake/corpus/bench/` with a JSON manifest.
Nothing is committed. The manifest records every parameter and the sha256 of
every array, so the same seed rebuilds byte-identical data and a number can be
traced back to the exact clip that produced it.

The factorial is sentences x speaking rate x gain x condition, subsampled
deterministically (state the counts from the manifest, never from this module):
every positive sentence is rendered clean at three rates and three gains, and a
rotating subset of the same sentences and rates is mixed with white noise at
20 dB SNR and pink noise at 10 dB SNR. Negatives get the same treatment at a
lower count. Noise-only clips and two ten-minute streams (negative speech with
pauses, and a noise/silence mix) measure the false-positive rate per hour.

Limitations the numbers inherit: one synthetic speaker, Piper's own prosody and
microphone-free acoustics. Synthetic speech proves nothing about real accents,
real microphones, real rooms or TTS suppression in the Utsuwa host.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Final, Iterable

import numpy as np

from ..models import PROJECT_CACHE

SAMPLE_RATE: Final = 16000
SEED: Final = 20261204
# Piper is a local tool, not a dependency: point PIPER_BIN at the binary and
# PIPER_VOICE at the voice model, and nothing workstation-specific is pinned here.
PIPER: Final = Path(os.environ.get("PIPER_BIN", "piper"))
VOICE: Final = Path(os.environ.get("PIPER_VOICE", "es_MX-claude-high.onnx"))
FFMPEG: Final = Path("/usr/bin/ffmpeg")
DEFAULT_VOICE_RATE: Final = 22050
PIPER_ARGS: Final = ("--output-raw", "--sentence-silence", "0.0")

RATES: Final = (0.85, 1.0, 1.2)
GAINS_DB: Final = (0.0, -6.0, -12.0)
CONDITIONS: Final = ("clean", "white20", "pink10")
CONDITION_NOISE: Final = {"white20": ("white", 20.0), "pink10": ("pink", 10.0)}
LEAD_S: Final = 0.4
TAIL_S: Final = 0.9
NOISE_CLIP_S: Final = 10.0
STREAM_IDS: Final = ("negative-speech", "noise-mix")

POSITIVE_SENTENCES: tuple[str, ...] = (
    "Makise, abre la ventana por favor.",
    "Oye, Makise, ¿me escuchas?",
    "Necesito que vengas ahora, Makise.",
    "Makise",
    "Makise, ¿qué hora es?",
    "Buenos días, Makise, ¿cómo amaneciste?",
    "Pon música tranquila, Makise.",
    "Makise.",
    "Makise, apaga la luz del pasillo.",
    "Dile a Makise que ya llegué.",
    "Creo que ya terminamos por hoy, Makise.",
    "¿Makise?",
)

NEGATIVE_SENTENCES: tuple[str, ...] = (
    "Marisa me dijo que vendría más tarde.",
    "La máquina de café está rota otra vez.",
    "La marquesa llegó tarde a la cena.",
    "Mackenzie estudia arquitectura en la capital.",
    "Mi casa queda a diez minutos del centro.",
    "Me quise ir temprano, pero se hizo tarde.",
    "Compré maquillaje nuevo para la fiesta.",
    "¿Qué hace ese paquete encima de la mesa?",
    "Hola, ¿me escuchas bien ahora?",
    "Abre la ventana por favor.",
    "Necesito que vengas ahora mismo.",
    "Pon música tranquila para cenar.",
    "Apaga la luz del pasillo cuando salgas.",
    "La reunión empieza a las diez de la mañana.",
    "Dile a Juana que ya llegué al aeropuerto.",
    "Creo que ya terminamos por hoy.",
    "¿Qué hora es en Tokio ahora mismo?",
    "El tren de las ocho siempre viene lleno.",
    "Prepara un té bien caliente, por favor.",
    "Los niños están jugando en el jardín.",
    "Mariana compró pan en la panadería de la esquina.",
    "La máquina no reconoce mi tarjeta.",
    "Mackenna se mudó a otra ciudad el mes pasado.",
    "Quisiera un café con leche y dos tostadas.",
    "Máquinas nuevas llegaron al taller esta semana.",
    "Marisol canta en el coro de la universidad.",
    "Me parece que se me olvidó la cartera.",
    "El clima de esta ciudad cambia muy rápido.",
    "La farmacia cierra a las nueve de la noche.",
    "¿Qué hacemos mañana por la tarde?",
    "Ese vestido azul te queda muy bien.",
    "El perro ladra cada vez que pasa el cartero.",
    "Tenemos que revisar los números del informe.",
    "Me gustaría aprender a tocar el piano.",
    "La quise mucho, pero ya pasó el tiempo.",
    "Marque el número dos para hablar con soporte.",
    "Masticar bien la comida ayuda a la digestión.",
    "Dos limones y una naranja, por favor.",
    "El proyecto de la casa quedó terminado ayer.",
    "¿Dónde dejaste las llaves del coche?",
)

NOISE_PLAN: tuple[tuple[str, float | None], ...] = (
    ("white", -30.0),
    ("white", -40.0),
    ("white", -50.0),
    ("pink", -30.0),
    ("pink", -40.0),
    ("brown", -30.0),
    ("brown", -40.0),
    ("hum", -25.0),
    ("hum", -40.0),
    ("clicks", -20.0),
    ("clicks", -40.0),
    ("silence", None),
)


CACHE_ROOT: Final = PROJECT_CACHE.parent
"""The project's `.build-cache`: the only tree the bench may write to.

Its own corpus and results default to `.build-cache/wake/`; the wider root is
allowed so a test can keep its scratch in the project's `TMPDIR`
(`.build-cache/tmp`) instead of `/tmp`.
"""


class BenchPathError(ValueError):
    """The bench would write outside the project cache."""


class CorpusIntegrityError(RuntimeError):
    """The cached corpus is missing, stale or corrupted: it cannot be measured."""


def refuse_symlink(path: Path) -> None:
    """Refuse to write through a destination symlink."""
    if path.is_symlink():
        raise BenchPathError(f"{path} is a symlink; refusing to write through it")


@dataclass(frozen=True, slots=True)
class Clip:
    """One corpus item: the parameters that produced it, not the audio."""

    id: str
    label: str  # positive | negative | noise
    text: str | None
    rate: float | None
    gain_db: float | None
    condition: str
    snr_db: float | None
    seed: int
    lead_s: float
    speech_s: float
    noise_seconds: float = 0.0
    level_dbfs: float | None = None

    @property
    def speech_end_s(self) -> float:
        """Audio time at which the phrase ends: lead silence plus the speech."""
        return self.lead_s + self.speech_s

    @property
    def duration_s(self) -> float:
        return self.noise_seconds or self.speech_end_s + TAIL_S


@dataclass(frozen=True, slots=True)
class Stream:
    """One long stream used for the false-positive-per-hour measurement."""

    id: str
    label: str
    duration_s: float


def samples_for(seconds: float) -> int:
    return int(round(seconds * SAMPLE_RATE))


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def sha256_of(samples: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(samples, dtype="<f4").tobytes()).hexdigest()


def apply_gain(samples: np.ndarray, gain_db: float) -> np.ndarray:
    return (np.asarray(samples, dtype=np.float32) * 10.0 ** (gain_db / 20.0)).astype(
        np.float32
    )


def _set_rms(signal: np.ndarray, level_dbfs: float) -> np.ndarray:
    level = rms(signal)
    if level == 0.0:
        return signal.astype(np.float32)
    return (signal * (10.0 ** (level_dbfs / 20.0) / level)).astype(np.float32)


def shaped_noise(
    kind: str, seconds: float, *, seed: int, level_dbfs: float
) -> np.ndarray:
    """Deterministic white/pink/brown noise, 50 Hz hum or sparse clicks.

    White, pink (1/sqrt(f)) and brown (1/f) noise and the hum are scaled to the
    requested RMS in dBFS; clicks are scaled to that value as a peak.
    """
    count = samples_for(seconds)
    if kind == "silence":
        return np.zeros(count, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if kind in ("white", "pink", "brown"):
        spectrum = np.fft.rfft(rng.standard_normal(count))
        frequencies = np.fft.rfftfreq(count, 1.0 / SAMPLE_RATE)
        frequencies[0] = frequencies[1] if frequencies.size > 1 else 1.0
        if kind == "pink":
            spectrum /= np.sqrt(frequencies)
        elif kind == "brown":
            spectrum /= frequencies
        return _set_rms(np.fft.irfft(spectrum, count), level_dbfs)
    if kind == "hum":
        positions = np.arange(count, dtype=np.float64) / SAMPLE_RATE
        signal = sum(
            np.sin(2.0 * np.pi * 50.0 * harmonic * positions) / harmonic
            for harmonic in (1, 2, 3)
        )
        return _set_rms(signal, level_dbfs)
    if kind == "clicks":
        signal = np.zeros(count, dtype=np.float64)
        width = int(0.004 * SAMPLE_RATE)
        envelope = np.exp(-np.linspace(0.0, 8.0, width))
        for position in rng.integers(0, count, size=max(1, count // 8000)):
            end = min(count, position + width)
            signal[position:end] += envelope[: end - position] * rng.choice((-1.0, 1.0))
        peak = float(np.max(np.abs(signal))) or 1.0
        return (signal * (10.0 ** (level_dbfs / 20.0) / peak)).astype(np.float32)
    raise ValueError(f"unknown noise kind: {kind!r}")


def mix_at_snr(speech: np.ndarray, kind: str, snr_db: float, *, seed: int) -> np.ndarray:
    """Add `kind` noise at the requested SNR against the speech RMS."""
    noise = shaped_noise(kind, speech.size / SAMPLE_RATE, seed=seed, level_dbfs=-20.0)
    return (
        speech + noise * (rms(speech) / 10.0 ** (snr_db / 20.0) / rms(noise))
    ).astype(np.float32)


def _seed_for(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big") | 1


def _clip_id(prefix: str, index: int, rate: float, gain_db: float, condition: str) -> str:
    return f"{prefix}{index:02d}-r{int(round(rate * 100)):03d}-g{gain_db:+.0f}-{condition}"


def _speech_clip(
    label: str,
    index: int,
    text: str,
    rate: float,
    gain_db: float,
    condition: str,
) -> Clip:
    name = _clip_id(label[:3], index, rate, gain_db, condition)
    snr = CONDITION_NOISE[condition][1] if condition in CONDITION_NOISE else None
    return Clip(
        id=name,
        label=label,
        text=text,
        rate=rate,
        gain_db=gain_db,
        condition=condition,
        snr_db=snr,
        seed=0 if condition == "clean" else _seed_for(name),
        lead_s=LEAD_S,
        speech_s=0.0,
    )


def clip_plan() -> tuple[Clip, ...]:
    """The full deterministic clip list; `speech_s` is filled in by `build`."""
    clips: list[Clip] = []
    for index, text in enumerate(POSITIVE_SENTENCES):
        for rate in RATES:
            for gain in GAINS_DB:
                clips.append(_speech_clip("positive", index, text, rate, gain, "clean"))
        # One rotating rate per noisy condition keeps the factorial affordable
        # (13 clips per sentence) while every rate, gain and condition is used.
        for condition, gains in (("white20", (0.0, -12.0)), ("pink10", (-6.0, -12.0))):
            rate = RATES[(index + CONDITIONS.index(condition)) % len(RATES)]
            for gain in gains:
                clips.append(_speech_clip("positive", index, text, rate, gain, condition))
    for index, text in enumerate(NEGATIVE_SENTENCES):
        for gain in (0.0, -6.0):
            clips.append(
                _speech_clip("negative", index, text, RATES[index % 3], gain, "clean")
            )
        rate = RATES[(index + 1) % 3]
        clips.append(_speech_clip("negative", index, text, rate, -6.0, "white20"))
        rate = RATES[(index + 2) % 3]
        clips.append(_speech_clip("negative", index, text, rate, 0.0, "pink10"))
    for index, (kind, level) in enumerate(NOISE_PLAN):
        name = f"noise{index:02d}-{kind}"
        clips.append(
            Clip(
                id=name,
                label="noise",
                text=None,
                rate=None,
                gain_db=None,
                condition=kind,
                snr_db=None,
                seed=_seed_for(name),
                lead_s=0.0,
                speech_s=0.0,
                noise_seconds=NOISE_CLIP_S,
                level_dbfs=level,
            )
        )
    return tuple(clips)


# --- synthesis and cache --------------------------------------------------


def default_dir() -> Path:
    return resolve_dir(PROJECT_CACHE / "corpus" / "bench")


def resolve_dir(value: str | Path) -> Path:
    """The directory, refusing anything outside the project cache.

    `/tmp`, the worktree and the home directory are all outside `.build-cache`, so
    the bench cannot leave generated audio, raw results or scratch there.
    """
    path = Path(value).expanduser().resolve()
    root = CACHE_ROOT.resolve()
    if not path.is_relative_to(root):
        raise BenchPathError(
            f"{path} is outside the project cache {root}: the bench never writes "
            "under /tmp, the worktree or the home directory"
        )
    return path


def _voice_rate() -> int:
    try:
        config = json.loads(Path(f"{VOICE}.json").read_text(encoding="utf-8"))
        return int(config["audio"]["sample_rate"])
    except (OSError, KeyError, TypeError, ValueError):
        return DEFAULT_VOICE_RATE


def piper_synthesis(text: str, length_scale: float) -> np.ndarray:
    """Piper raw PCM piped straight into ffmpeg; 16 kHz mono float32, in memory."""
    if not PIPER.is_file() or not VOICE.is_file() or not FFMPEG.is_file():
        raise RuntimeError(
            f"piper/voice/ffmpeg not available: {PIPER}, {VOICE}, {FFMPEG}"
        )
    piper = subprocess.run(  # noqa: S603 - fixed local binary, no shell
        [str(PIPER), "-m", str(VOICE), *PIPER_ARGS, "--length-scale", f"{length_scale}"],
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
        timeout=180,
    )
    if not piper.stdout:
        raise RuntimeError(f"piper produced no audio for {text!r}")
    ffmpeg = subprocess.run(  # noqa: S603 - fixed local binary, no shell
        [
            str(FFMPEG),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(_voice_rate()),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=piper.stdout,
        capture_output=True,
        check=True,
        timeout=180,
    )
    samples = np.frombuffer(ffmpeg.stdout, dtype="<f4").astype(np.float32)
    if samples.size == 0:
        raise RuntimeError(f"ffmpeg produced no samples for {text!r}")
    return samples


Synthesizer = Callable[[str, float], np.ndarray]


def _speech_base(
    root: Path, text: str, rate: float, synthesize: Synthesizer
) -> np.ndarray:
    key = hashlib.sha256(f"{VOICE.name}\x00{rate}\x00{text}".encode()).hexdigest()[:16]
    path = root / "speech" / f"{key}.npy"
    if path.is_file():
        cached = np.load(path, allow_pickle=False)
        if cached.size:
            return np.asarray(cached, dtype=np.float32)
    samples = np.asarray(synthesize(text, rate), dtype=np.float32)
    if samples.size == 0:
        raise RuntimeError(f"empty synthesis for {text!r}")
    np.save(path, samples)
    return samples


def _render(clip: Clip, bases: dict[tuple[str, float], np.ndarray]) -> np.ndarray:
    if clip.noise_seconds:
        return shaped_noise(
            clip.condition if clip.condition != "silence" else "silence",
            clip.noise_seconds,
            seed=clip.seed,
            level_dbfs=clip.level_dbfs if clip.level_dbfs is not None else -120.0,
        )
    speech = apply_gain(
        bases[(str(clip.text), float(clip.rate))],
        clip.gain_db if clip.gain_db is not None else 0.0,
    )
    if clip.condition in CONDITION_NOISE:
        kind, snr = CONDITION_NOISE[clip.condition]
        speech = mix_at_snr(speech, kind, snr, seed=clip.seed)
    audio = np.concatenate(
        [
            np.zeros(samples_for(clip.lead_s), dtype=np.float32),
            speech,
            np.zeros(samples_for(TAIL_S), dtype=np.float32),
        ]
    )
    # Full-scale clipping after mixing; both engines see 16-bit-scale audio.
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def _negative_stream(bases: dict[tuple[str, float], np.ndarray], seconds: float) -> np.ndarray:
    """Negative speech with pauses, cycled until it covers `seconds`."""
    pieces: list[np.ndarray] = [np.zeros(samples_for(LEAD_S), dtype=np.float32)]
    total = pieces[0].size
    order = sorted(bases)
    rng = np.random.default_rng(SEED)
    while total / SAMPLE_RATE < seconds:
        for key in order:
            speech = bases[key]
            pause = np.zeros(samples_for(float(rng.uniform(0.5, 1.6))), dtype=np.float32)
            pieces.extend((speech, pause))
            total += speech.size + pause.size
            if total / SAMPLE_RATE >= seconds:
                break
    pieces.append(np.zeros(samples_for(TAIL_S), dtype=np.float32))
    return np.clip(np.concatenate(pieces), -1.0, 1.0).astype(np.float32)


def _noise_stream(seconds: float) -> np.ndarray:
    """A noise/silence mix cycled until it covers `seconds`."""
    pieces: list[np.ndarray] = []
    total = 0
    index = 0
    while total / SAMPLE_RATE < seconds:
        kind, level = NOISE_PLAN[index % len(NOISE_PLAN)]
        chunk_s = 20.0 + 5.0 * (index % 5)
        chunk = shaped_noise(
            kind, chunk_s, seed=_seed_for(f"stream-{index}"), level_dbfs=level or -120.0
        )
        pieces.append(chunk)
        total += chunk.size
        index += 1
    return np.clip(np.concatenate(pieces), -1.0, 1.0).astype(np.float32)


def _write_array(root: Path, relative: str, samples: np.ndarray) -> dict:
    np.save(root / relative, samples)
    return {
        "path": relative,
        "sha256": sha256_of(samples),
        "samples": int(samples.size),
        "duration_s": samples.size / SAMPLE_RATE,
    }


def build(
    directory: str | Path,
    *,
    synthesize: Synthesizer | None = None,
    stream_seconds: float = 600.0,
) -> dict:
    """Generate (or reuse) the corpus and write its manifest; returns the manifest."""
    root = resolve_dir(directory)
    manifest_path = root / "manifest.json"
    # A stale or hostile symlink must never receive the manifest or an array.
    refuse_symlink(manifest_path)
    refuse_symlink(manifest_path.with_name(manifest_path.name + ".tmp"))
    for sub in ("speech", "clips", "streams"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    synth: Synthesizer = piper_synthesis if synthesize is None else synthesize

    plan = clip_plan()
    bases: dict[tuple[str, float], np.ndarray] = {}
    for clip in plan:
        if clip.text is not None and (clip.text, float(clip.rate)) not in bases:
            bases[(clip.text, float(clip.rate))] = _speech_base(
                root, clip.text, float(clip.rate), synth
            )

    items = []
    for clip in plan:
        audio = _render(clip, bases)
        speech_s = (
            0.0
            if clip.noise_seconds
            else bases[(str(clip.text), float(clip.rate))].size / SAMPLE_RATE
        )
        clip = Clip(**{**asdict(clip), "speech_s": speech_s})
        relative = f"clips/{clip.id}.npy"
        items.append(
            {
                **asdict(clip),
                "speech_end_s": clip.speech_end_s,
                **_write_array(root, relative, audio),
            }
        )

    streams = []
    for stream_id, label, audio in (
        (
            "negative-speech",
            "negative",
            _negative_stream(
                {
                    key: value
                    for key, value in bases.items()
                    if key[0] in NEGATIVE_SENTENCES
                },
                stream_seconds,
            ),
        ),
        ("noise-mix", "noise", _noise_stream(stream_seconds)),
    ):
        relative = f"streams/{stream_id}.npy"
        streams.append({"id": stream_id, "label": label, **_write_array(root, relative, audio)})

    manifest = {
        "version": 1,
        "sample_rate": SAMPLE_RATE,
        "seed": SEED,
        "voice": VOICE.name,
        "params": {
            "voice": VOICE.name,
            "voice_sha256": _file_sha256(VOICE),
            "voice_sample_rate": _voice_rate(),
            "rates": list(RATES),
            "gains_db": list(GAINS_DB),
            "conditions": list(CONDITIONS),
            "snr_db": {name: value[1] for name, value in CONDITION_NOISE.items()},
            "lead_s": LEAD_S,
            "tail_s": TAIL_S,
            "noise_clip_s": NOISE_CLIP_S,
            "piper": str(PIPER),
            "piper_args": list(PIPER_ARGS),
            "ffmpeg": str(FFMPEG),
        },
        "counts": {
            label: sum(1 for item in items if item["label"] == label)
            for label in ("positive", "negative", "noise")
        },
        "clips": items,
        "streams": streams,
    }
    # The manifest is the commit point: write it last and atomically, so a run
    # never sees a manifest that describes arrays it has not published yet.
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, manifest_path)
    return manifest


def _file_sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


CLIP_FIELDS: Final = tuple(field.name for field in fields(Clip))
REGENERATE: Final = "regenerate the cache with `python -m wake_worker.bench corpus`"


def verify(root: Path, manifest: dict) -> list[str]:
    """Every cached array must match its manifest entry: sample count and sha256."""
    problems: list[str] = []
    for entry in (*manifest.get("clips", ()), *manifest.get("streams", ())):
        label = str(entry.get("path", entry.get("id", "?")))
        try:
            samples = np.load(root / label, allow_pickle=False)
        except (OSError, ValueError) as exc:
            problems.append(f"{label}: {exc}")
            continue
        if samples.size != entry["samples"]:
            problems.append(
                f"{label}: {samples.size} samples, the manifest says {entry['samples']}"
            )
        elif sha256_of(samples) != entry["sha256"]:
            problems.append(f"{label}: sha256 differs from the manifest")
    return problems


def load(directory: str | Path) -> tuple[list[Clip], list[Stream], dict]:
    """Read the manifest back, verifying every array before it is measured."""
    root = resolve_dir(directory)
    manifest_path = root / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CorpusIntegrityError(
            f"{manifest_path}: no usable manifest ({exc}); {REGENERATE}"
        ) from exc
    problems = verify(root, manifest)
    if problems:
        raise CorpusIntegrityError(
            f"{len(problems)} cached array(s) do not match {manifest_path}: "
            + "; ".join(problems[:3])
            + f"; {REGENERATE}"
        )
    clips = [
        Clip(**{name: item[name] for name in CLIP_FIELDS}) for item in manifest["clips"]
    ]
    streams = [
        Stream(id=item["id"], label=item["label"], duration_s=item["duration_s"])
        for item in manifest["streams"]
    ]
    return clips, streams, manifest


def array(directory: str | Path, relative: str) -> np.ndarray:
    return np.load(resolve_dir(directory) / relative, allow_pickle=False)


def paths(directory: str | Path) -> Iterable[Path]:
    root = resolve_dir(directory)
    return sorted(path for path in root.rglob("*.npy"))
