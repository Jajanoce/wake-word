"""Pinned local model registry with fail-closed verification (S3, S4).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/makise-kws/`
(`model-manifest.json`, `fetch_model.py` and `test_model.py`), part of the owner's
AGPL-3.0 project. The pinned repository, revision and sha256 values are facts
copied from that manifest; the size of each file was observed from the Hugging
Face object metadata before the first fetch. The code is rewritten for this
worker: a data-driven `ModelSpec`, a cache directory derived from `HF_HOME`, and
a verification that reports every problem instead of raising on the first one.

A model is usable only when every listed file exists with the pinned size and
sha256. Extra files in the cache (download metadata, derived keyword files) are
ignored; a missing or corrupt pinned file fails closed.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

PROJECT_CACHE: Final = Path(__file__).resolve().parents[5] / ".build-cache" / "wake"
"""Fallback cache root when `HF_HOME` is unset: `<project>/.build-cache/wake`."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """One pinned file: its name under the model directory, size and sha256."""

    name: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """A downloadable model: one repository, one full revision, its files."""

    name: str
    repo_id: str
    revision: str
    files: tuple[ModelFile, ...]


class ModelNotAvailable(RuntimeError):
    """The model directory is missing or does not match the pinned manifest."""


KWS: Final = ModelSpec(
    name="kws",
    repo_id="jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08",
    revision="b55eae785857eba4af1e24b200104354be23a975",
    files=(
        ModelFile(
            name="bpe.model",
            size=247347,
            sha256="21661e7892f33bd7495bea5f319f6edf45eed681c1f5afbc0a275b5d30625838",
        ),
        ModelFile(
            name="decoder-epoch-20-avg-2-chunk-16-left-64.onnx",
            size=1063189,
            sha256="61e75374f546c07b404f93509157a54b1d2f53d00a648bdd5de08599c711a7ae",
        ),
        ModelFile(
            name="encoder-epoch-20-avg-2-chunk-16-left-64.onnx",
            size=12533711,
            sha256="b97a544b46e0e18fb4a9fc022c3f75256d4e60ab244cc7217dd01819e2d8145f",
        ),
        ModelFile(
            name="joiner-epoch-20-avg-2-chunk-16-left-64.onnx",
            size=642462,
            sha256="97f105dfa7bb1230f99abd153643106da73e5de7795b40e1a81a836c34eb5c60",
        ),
        ModelFile(
            name="keywords.txt",
            size=263,
            sha256="dcc3f373ba47ac29e89eb29a4d5774557ce74c75c7e6d6f4e37d4129b0024661",
        ),
        ModelFile(
            name="README.md",
            size=5372,
            sha256="6694bfea29de02c08a5f08b8b5ae1c437fe29717573dc8daa161ecdcca04742f",
        ),
        ModelFile(
            name="tokens.txt",
            size=5018,
            sha256="556298e4c8e3173076a285f9b9191e2aceb8d476aed02dcb87f25f9db2ac1142",
        ),
    ),
)

MODELS: Final[dict[str, ModelSpec]] = {KWS.name: KWS}


def _cache_root() -> Path:
    """The models root: the `models` sibling of `HF_HOME`, or the project cache."""
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser().parent / "models"
    return PROJECT_CACHE / "models"


def model_dir(spec: ModelSpec) -> Path:
    """Where `spec` lives; `WAKE_MODELS_DIR` replaces the models root for tests."""
    override = os.environ.get("WAKE_MODELS_DIR")
    root = Path(override).expanduser() if override else _cache_root()
    return root / spec.name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_problem(file: ModelFile, directory: Path) -> str | None:
    """Why `file` is not usable in `directory`, or None when it matches the pin."""
    path = directory / file.name
    if not path.is_file():
        return f"{file.name}: missing in {directory}"
    size = path.stat().st_size
    if size != file.size:
        return f"{file.name}: size {size} != pinned {file.size}"
    actual = _sha256(path)
    if actual != file.sha256:
        return f"{file.name}: sha256 {actual} != pinned {file.sha256}"
    return None


def verify(spec: ModelSpec) -> list[str]:
    """Every problem that makes `spec` unusable; an empty list means verified."""
    directory = model_dir(spec)
    problems: list[str] = []
    for file in spec.files:
        problem = file_problem(file, directory)
        if problem is not None:
            problems.append(problem)
    return problems


def ensure(spec: ModelSpec, download: bool = False) -> Path:
    """Return the model directory, or raise unless the model verifies.

    `download=True` delegates to `fetch_models.download` (the only network path)
    and verifies again afterwards. Verification always decides usability: a
    download that leaves a wrong file still fails closed.
    """
    problems = verify(spec)
    if problems and download:
        from .fetch_models import download as download_model

        download_model(spec)
        problems = verify(spec)
    if problems:
        raise ModelNotAvailable(
            f"{spec.name} model is not usable in {model_dir(spec)}: "
            + "; ".join(problems)
        )
    return model_dir(spec)
