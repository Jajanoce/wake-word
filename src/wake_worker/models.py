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

The models root is an explicit input (ODD T8a/T9): the worker passes
`launch-settings.json`'s `models_dir` resolved against its cwd. With no setting,
the **mode** decides: a valid host file puts the worker in host mode, whose
default root is `<cwd>/models` (verified per requested model first; if missing
or invalid, the host default falls back to the fixed per-user folder
`$XDG_DATA_HOME/modora-wake-word/models` or
`~/.local/share/modora-wake-word/models`, from absolute `HOME` or POSIX `pwd`
when the environment is empty) and which **ignores**
`WAKE_MODELS_DIR` and `HF_HOME` (the host launches with an empty environment).
Any other explicit `models_dir` (including `./models`) is strict, with no fallback.
Every other launch -- no file, an invalid file, the fetch CLI, or an
environment/standalone launch -- keeps the standalone precedence
`WAKE_MODELS_DIR` > `HF_HOME`'s sibling > the project cache, even next to an
empty `<cwd>/models`; fetch never reads passwd or `Path.home`.
Nothing here needs `HOME`, `PATH`, `TMPDIR` or any `XDG_*` variable: every path
is absolute or relative to the given cwd, which is why the worker starts under
an empty environment.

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

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
"""The repository root that holds `pyproject.toml`: `src/wake_worker/models.py`
is three parents below it (`wake_worker` -> `src` -> the root)."""
CACHE_DIR_NAME: Final = ".build-cache"
CACHE_ROOT_ENV: Final = "WAKE_CACHE_ROOT"


def project_cache(environ: Mapping[str, str] | None = None) -> Path:
    """The project cache: `WAKE_CACHE_ROOT` when set and non-empty, else
    `<repo>/.build-cache/wake`.

    `env.sh` exports `WAKE_CACHE_ROOT` as an absolute path derived from its own
    directory; an explicit mapping is read exactly the same way, so the variable
    wins and an empty value never selects an empty cache root. Nothing here
    defaults to a path outside the repository.
    """
    source = os.environ if environ is None else environ
    if value := source.get(CACHE_ROOT_ENV):
        return Path(value).expanduser()
    return REPO_ROOT / CACHE_DIR_NAME / "wake"


PROJECT_CACHE: Final = project_cache()
"""The project's SSD cache root: the standalone models fallback, the bench corpus."""

HOST_MODE: Final = "host"
"""A valid host `launch-settings.json`: explicit settings are strict; the
default (`models` or `""`) tries `<cwd>/models` before its fixed user fallback."""
STANDALONE_MODE: Final = "standalone"
"""No valid settings file: the project cache stays the default standalone root."""
MODES: Final = (HOST_MODE, STANDALONE_MODE)

DEFAULT_MODELS_DIRNAME: Final = "models"
"""The `models_dir` default in a valid file and the host root's name under cwd."""
USER_MODELS_APP_DIR: Final = "modora-wake-word"
"""The fixed per-user app folder shared by host fallback and frozen fetch."""


def _home_models(home: str | Path) -> Path:
    return Path(home) / ".local" / "share" / USER_MODELS_APP_DIR / DEFAULT_MODELS_DIRNAME


def user_models_root(
    environ: Mapping[str, str] | None = None,
    *,
    allow_pwd_fallback: bool = False,
) -> Path | None:
    """The fixed per-user models folder, or None without an absolute home.

    Absolute `XDG_DATA_HOME` wins over `HOME`; `allow_pwd_fallback` (host only)
    adds POSIX passwd `pw_dir`; failures or relative paths return None.
    """
    source = os.environ if environ is None else environ
    xdg = source.get("XDG_DATA_HOME")
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / USER_MODELS_APP_DIR / DEFAULT_MODELS_DIRNAME
    home = source.get("HOME")
    if home and Path(home).is_absolute():
        return _home_models(home)
    if not allow_pwd_fallback:
        return None
    try:
        import pwd
        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
    except Exception:
        return None
    return _home_models(pw_dir) if pw_dir and Path(pw_dir).is_absolute() else None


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
    mode: str = STANDALONE_MODE,
) -> Path:
    """The primary models root: the setting, the mode, then the standalone variables.

    A relative value resolves against `cwd` (the worker's data directory), never
    against an environment variable. In `host` mode (a valid
    `launch-settings.json` was loaded) the setting wins, an empty one means
    `<cwd>/models`, and `WAKE_MODELS_DIR`/`HF_HOME` are ignored: the host
    launches with an empty environment and its file is the only settings source.
    The fixed per-user fallback for the default setting is applied per model by
    `ensure_for_launch`, after this primary root fails verification. In
    `standalone` mode (no file, an invalid file, or the fetch CLI) the
    precedence is unchanged: `WAKE_MODELS_DIR`, then the `models` sibling of
    `HF_HOME`, then the project cache the standalone worker always used.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}")
    base = Path.cwd() if cwd is None else Path(cwd)

    def under_base(value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else base / path

    if models_dir:
        return under_base(str(models_dir))
    if mode == HOST_MODE:
        return under_base(DEFAULT_MODELS_DIRNAME)
    source = os.environ if environ is None else environ
    if value := source.get("WAKE_MODELS_DIR"):
        return under_base(value)
    if hf_home := source.get("HF_HOME"):
        return Path(hf_home).expanduser().parent / DEFAULT_MODELS_DIRNAME
    return project_cache(source) / DEFAULT_MODELS_DIRNAME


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
    spec: ModelSpec, download: bool = False, *, root: str | Path | None = None
) -> Path:
    """Return the model directory, or raise unless the model verifies.

    `ensure(spec, True)` means `download=True` (the positional shape callers had
    before the explicit root existed); `root` is keyword-only, so a path can never
    be mistaken for the download flag. `download=True` delegates to
    `fetch_models.download` (the only network path) and verifies again afterwards.
    Verification always decides usability: a download that leaves a wrong file
    still fails closed. The download writes into `resolve_root(None)` (the CLI's
    root, a standalone mode), so an explicit `root` describes an already-fetched
    tree. Launch-time host-default fallback belongs to `ensure_for_launch`; one
    explicit root is always strict.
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


def ensure_for_launch(
    spec: ModelSpec,
    models_dir: str | Path | None = None,
    *,
    mode: str = STANDALONE_MODE,
    environ: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Return verified `spec` dir with host-default fallback.

    Primary is verified first; only host default `models`/`""` lazily resolves
    the fixed user folder (never standalone/custom). Fails closed naming the
    primary path, or both when both fail; never downloads or uses the network.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}; got {mode!r}")
    root = resolve_root(models_dir, environ=environ, cwd=cwd, mode=mode)
    try:
        return ensure(spec, root=root)
    except ModelNotAvailable as primary_failure:
        is_default = models_dir is None or str(models_dir) in ("", DEFAULT_MODELS_DIRNAME)
        if mode != HOST_MODE or not is_default:
            raise
        fallback_root = user_models_root(environ, allow_pwd_fallback=True)
        if fallback_root is None:
            raise
        try:
            return ensure(spec, root=fallback_root)
        except ModelNotAvailable as fallback_failure:
            raise ModelNotAvailable(
                f"{primary_failure}; user fallback {fallback_failure}"
            ) from fallback_failure
