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

The models root is an explicit input (ODD T8a): the worker passes
`settings.json`'s `models_dir` resolved against its cwd. With no setting,
`WAKE_MODELS_DIR` (the developer fallback) and then `HF_HOME`'s sibling still
apply; the host's `<cwd>/models` is used only when that directory exists, else a
standalone launch keeps the project cache default it had before 8d1b457. Nothing
here needs `HOME`, `PATH`, `TMPDIR` or any `XDG_*` variable: every path is
absolute or relative to the given cwd, which is why the worker starts under an
empty environment.

Whisper: `research/whisper-wake/model-lock.json` pins the repository, the full
revision and the total byte count of each CTranslate2 model, plus the sha256 of
`model.bin`. That total is exactly `model.bin` + `config.json` +
`tokenizer.json` + `vocabulary.txt`, so those four files are the pinned model;
the repository's `README.md` and `.gitattributes` are not fetched. The sha256 of
the three non-LFS files was observed from that exact pinned revision and checked
against the repository's git blob object id (sha1) before it was recorded here.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

PROJECT_CACHE: Final = Path(__file__).resolve().parents[5] / ".build-cache" / "wake"
"""The project's SSD cache root: the standalone models fallback, the bench corpus."""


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

WHISPER_BASE: Final = ModelSpec(
    name="whisper-base",
    repo_id="Systran/faster-whisper-base",
    revision="ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
    files=(
        ModelFile(
            name="config.json",
            size=2309,
            sha256="56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a",
        ),
        ModelFile(
            name="model.bin",
            size=145217532,
            sha256="d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
        ),
        ModelFile(
            name="tokenizer.json",
            size=2203239,
            sha256="fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
        ),
        ModelFile(
            name="vocabulary.txt",
            size=459861,
            sha256="34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
        ),
    ),
)
"""`Systran/faster-whisper-base`, MIT; 147 882 941 B is the legacy lock's total."""

WHISPER_SMALL: Final = ModelSpec(
    name="whisper-small",
    repo_id="Systran/faster-whisper-small",
    revision="536b0662742c02347bc0e980a01041f333bce120",
    files=(
        ModelFile(
            name="config.json",
            size=2370,
            sha256="b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
        ),
        ModelFile(
            name="model.bin",
            size=483546902,
            sha256="3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
        ),
        ModelFile(
            name="tokenizer.json",
            size=2203239,
            sha256="fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
        ),
        ModelFile(
            name="vocabulary.txt",
            size=459861,
            sha256="34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
        ),
    ),
)
"""`Systran/faster-whisper-small`, MIT; 486 212 372 B is the legacy lock's total."""

MODELS: Final[dict[str, ModelSpec]] = {
    KWS.name: KWS,
    WHISPER_BASE.name: WHISPER_BASE,
    WHISPER_SMALL.name: WHISPER_SMALL,
}


def resolve_root(
    models_dir: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """The models root: the setting, `WAKE_MODELS_DIR`, `HF_HOME`, cwd, cache.

    A relative value resolves against `cwd` (the worker's data directory), never
    against an environment variable. Without a setting or a variable, an existing
    `<cwd>/models` wins; otherwise the root is the project cache default every
    launch had before 8d1b457, so a standalone worker keeps its verified models.
    """
    source = os.environ if environ is None else environ
    base = Path.cwd() if cwd is None else Path(cwd)
    value = str(models_dir or source.get("WAKE_MODELS_DIR") or "")
    if value:
        path = Path(value).expanduser()
        return path if path.is_absolute() else base / path
    hf_home = source.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser().parent / "models"
    local = base / "models"
    return local if local.is_dir() else PROJECT_CACHE / "models"


def model_dir(spec: ModelSpec, root: str | Path | None = None) -> Path:
    """Where `spec` lives under `root`, or under the resolved models root."""
    return resolve_root(root) / spec.name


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


def verify(spec: ModelSpec, root: str | Path | None = None) -> list[str]:
    """Every problem that makes `spec` unusable; an empty list means verified."""
    directory = model_dir(spec, root)
    problems: list[str] = []
    for file in spec.files:
        problem = file_problem(file, directory)
        if problem is not None:
            problems.append(problem)
    return problems


def ensure(
    spec: ModelSpec, root: str | Path | None = None, download: bool = False
) -> Path:
    """Return the model directory, or raise unless the model verifies.

    `download=True` delegates to `fetch_models.download` (the only network path)
    and verifies again afterwards. Verification always decides usability: a
    download that leaves a wrong file still fails closed. The download writes
    into `resolve_root(None)` (the CLI's root), so an explicit `root` describes
    an already-fetched tree.
    """
    problems = verify(spec, root)
    if problems and download:
        from .fetch_models import download as download_model

        download_model(spec)
        problems = verify(spec, root)
    if problems:
        raise ModelNotAvailable(
            f"{spec.name} model is not usable in {model_dir(spec, root)}: "
            + "; ".join(problems)
        )
    return model_dir(spec, root)
