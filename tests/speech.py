"""Real Spanish speech for the Silero VAD tests, synthesized locally with Piper.

Nothing here is shipped and nothing is committed. Piper writes raw 16-bit PCM at
the voice's own sample rate on stdout (`-f -` is broken in this piper build: it
never flushes its WAV header and it uses a temporary file), so the raw stream is
piped straight into `/usr/bin/ffmpeg`, which resamples it to 16 kHz mono float32.
No intermediate audio file and no `/tmp` write is involved.

The result is cached under the project cache — `$WAKE_CORPUS_DIR`, by default
`/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake/corpus` — never under the
worktree and never under `/home` or `/tmp`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Final

import numpy as np

SAMPLE_RATE: Final = 16000
UTTERANCE: Final = "hola, Makise, ¿me escuchas?"
PIPER: Final = Path("/home/jajanoc/.local/bin/piper")
VOICE: Final = Path("/home/jajanoc/.local/share/piper-voices/es_MX-claude-high.onnx")
FFMPEG: Final = Path("/usr/bin/ffmpeg")
CORPUS: Final = Path(
    os.environ.get(
        "WAKE_CORPUS_DIR",
        "/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake/corpus",
    )
)
DEFAULT_VOICE_RATE: Final = 22050


def unavailable_reason() -> str | None:
    """Why the speech fixture cannot be produced here, or None when it can."""
    for path, what in ((PIPER, "piper"), (VOICE, "piper voice"), (FFMPEG, "ffmpeg")):
        if not path.is_file():
            return f"{what} not available at {path}"
    return None


def available() -> bool:
    return unavailable_reason() is None


def utterance(text: str = UTTERANCE, *, length_scale: float = 1.0) -> np.ndarray:
    """A 16 kHz mono float32 rendering of `text`, generated once and cached.

    `length_scale` is Piper's speaking-rate knob (0.85 faster, 1.2 slower). The
    cache key includes it; the default reuses the existing cache entries.
    """
    path = _cache_path(text, length_scale)
    if path.is_file():
        try:
            cached = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            cached = None  # a truncated cache file: synthesize again below
        if cached is not None and cached.size > 0:
            return np.asarray(cached, dtype=np.float32)
    samples = _synthesize(text, length_scale)
    CORPUS.mkdir(parents=True, exist_ok=True)
    np.save(path, samples)
    return samples


def _cache_path(text: str, length_scale: float) -> Path:
    material = (
        f"{VOICE.name}\x00{text}"
        if length_scale == 1.0
        else f"{VOICE.name}\x00{length_scale}\x00{text}"
    )
    key = hashlib.sha256(material.encode()).hexdigest()[:16]
    return CORPUS / f"piper-{key}-16k.npy"


def _voice_rate() -> int:
    config = Path(f"{VOICE}.json")
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
        return int(data["audio"]["sample_rate"])
    except (OSError, KeyError, TypeError, ValueError):
        return DEFAULT_VOICE_RATE


def _synthesize(text: str, length_scale: float = 1.0) -> np.ndarray:
    reason = unavailable_reason()
    if reason is not None:
        raise RuntimeError(reason)
    arguments = [str(PIPER), "-m", str(VOICE), "--output-raw"]
    if length_scale != 1.0:
        arguments += ["--length-scale", str(length_scale)]
    piper = subprocess.run(  # noqa: S603 - fixed local binary, no shell
        arguments,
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
        raise RuntimeError(f"ffmpeg produced no samples: {ffmpeg.stderr!r}")
    return samples
