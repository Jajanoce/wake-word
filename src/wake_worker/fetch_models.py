"""The only network-touching module: fetch a pinned model into the local cache.

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/makise-kws/fetch_model.py`,
part of the owner's AGPL-3.0 project. That script downloaded one URL per file
with `urllib`; this version uses the `huggingface_hub` client that is already a
dependency, pins the full revision, refuses to overwrite any existing file, and
verifies every size and sha256 from `wake_worker.models` before reporting
success. It never follows a branch or a different revision.

Usage: `python -m wake_worker.fetch_models kws` (legacy one-model CLI, progress
on stderr) or `wake-worker fetch-models <model...> [--models-dir PATH]` (release
binary manual CLI, progress on stdout, errors on stderr; its default models
base is the fixed user folder `$XDG_DATA_HOME/modora-wake-word/models` or
`$HOME/.local/share/modora-wake-word/models`, kept across release versions).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Callable, TextIO

from . import models

Fetcher = Callable[[str, str, str, Path], Path]
"""`(repo_id, filename, revision, directory) -> downloaded path`."""

EXIT_CLI_OK = 0
EXIT_CLI_ERROR = 1
EXIT_CLI_USAGE = 2
USER_MODELS_APP_DIR = "modora-wake-word"


class DownloadError(RuntimeError):
    """The downloaded model does not match its pinned manifest."""


class CliUsageError(ValueError):
    """The manual CLI cannot resolve its required input before any work."""


def _huggingface_fetch(
    repo_id: str, filename: str, revision: str, directory: Path
) -> Path:
    from huggingface_hub import hf_hub_download  # the lazy, network-facing import
    from huggingface_hub.errors import XetDownloadError

    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_dir=directory,
            )
        )
    except XetDownloadError as exc:
        raise DownloadError(
            f"{repo_id}@{revision}/{filename}: download failed: {exc}"
        ) from exc


def download(
    spec: models.ModelSpec,
    *,
    fetcher: Fetcher | None = None,
    stream: TextIO | None = None,
    root: str | Path | None = None,
) -> Path:
    """Download and verify every missing file of `spec`; return its directory.

    `root` is the explicit models base (keyword-only); without it standalone
    resolution is unchanged. A verified model is untouched; a mismatching
    existing file is never overwritten. Output goes to `stream` (stderr default).
    """
    out = sys.stderr if stream is None else stream
    directory = models.model_dir(spec, root)
    if not models.verify(spec, root):
        print(f"{spec.name}: already verified in {directory}", file=out)
        return directory

    directory.mkdir(parents=True, exist_ok=True)
    # Check every existing file before downloading anything: a corrupt local
    # file is reported, never overwritten, and never mixed with fresh downloads.
    for file in spec.files:
        if (directory / file.name).exists():
            problem = models.file_problem(file, directory)
            if problem is not None:
                raise DownloadError(
                    f"{problem}; refusing to overwrite it "
                    f"(remove {directory / file.name} and retry)"
                )

    fetch = _huggingface_fetch if fetcher is None else fetcher
    for file in spec.files:
        target = directory / file.name
        if target.exists():
            continue
        print(
            f"{spec.name}: downloading {spec.repo_id}@{spec.revision}/{file.name} "
            f"-> {target}",
            file=out,
        )
        fetch(spec.repo_id, file.name, spec.revision, directory)

    problems = models.verify(spec, root)
    if problems:
        raise DownloadError(
            f"{spec.name}: downloaded files do not verify: " + "; ".join(problems)
        )
    print(f"{spec.name}: {len(spec.files)} files verified in {directory}", file=out)
    return directory


def _is_frozen(frozen: bool | None) -> bool:
    return bool(getattr(sys, "frozen", False)) if frozen is None else frozen


def _frozen_user_root(environ: Mapping[str, str]) -> Path | None:
    """The fixed user data folder for the release binary, or None if absent.

    Only an absolute non-empty `XDG_DATA_HOME` or `HOME` counts: relative
    values are ignored as XDG specifies, with no cwd or `Path.home()` fallback.
    """
    xdg = environ.get("XDG_DATA_HOME")
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / USER_MODELS_APP_DIR / models.DEFAULT_MODELS_DIRNAME
    home = environ.get("HOME")
    if home and Path(home).is_absolute():
        return (
            Path(home)
            / ".local"
            / "share"
            / USER_MODELS_APP_DIR
            / models.DEFAULT_MODELS_DIRNAME
        )
    return None


def resolve_cli_root(
    models_dir: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    frozen: bool | None = None,
) -> Path:
    """The models base for the manual `fetch-models` CLI only.

    `--models-dir` follows mod-setting semantics (absolute kept, `~` expanded,
    relative against cwd) and ignores the environment. A frozen binary then
    takes `WAKE_MODELS_DIR`, else the fixed user folder
    `$XDG_DATA_HOME/modora-wake-word/models` (absolute non-empty XDG_DATA_HOME)
    or `$HOME/.local/share/modora-wake-word/models` (absolute non-empty HOME).
    With none of them a frozen run raises `CliUsageError` before any output or
    write; `WAKE_CACHE_ROOT` and `HF_HOME` never redirect it. Source runs and
    the no-arg seam keep the repository cache.
    """
    source = os.environ if environ is None else environ
    base = Path.cwd() if cwd is None else Path(cwd)
    if models_dir:
        return models.resolve_root(models_dir, environ=source, cwd=base)
    if _is_frozen(frozen):
        if wake_models_dir := source.get("WAKE_MODELS_DIR"):
            return models.resolve_root(wake_models_dir, environ=source, cwd=base)
        user_root = _frozen_user_root(source)
        if user_root is None:
            raise CliUsageError(
                "no default models directory: pass --models-dir PATH, set "
                "WAKE_MODELS_DIR, or set an absolute XDG_DATA_HOME or HOME"
            )
        return user_root
    return models.resolve_root(None, environ=source, cwd=base)


def _nonempty_models_dir(value: str) -> str:
    if value == "":
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _cli_parser(prog: str = "wake-worker") -> argparse.ArgumentParser:
    names = ", ".join(sorted(models.MODELS))
    parser = argparse.ArgumentParser(
        prog=prog, allow_abbrev=False,
        description=(
            "Utsuwa wake-word worker. With no arguments it speaks the process-mod seam "
            "on stdout (host launch); fetch-models is the manual model downloader."
        ),
        epilog=(
            f"Manual download: {prog} fetch-models whisper-small "
            f"[--models-dir PATH]; supported models: {names}."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    fetch = subcommands.add_parser(
        "fetch-models", help="download and verify pinned models (network access)", allow_abbrev=False,
        description=(
            "Download one or more pinned wake_word models and verify every file's "
            "size and SHA-256. Existing files are never overwritten. The release "
            "binary uses a fixed models folder, $XDG_DATA_HOME/modora-wake-word/"
            "models or ~/.local/share/modora-wake-word/models, kept across versions."
        ),
    )
    fetch.add_argument(
        "models", nargs="+", choices=sorted(models.MODELS), metavar="MODEL",
        help=f"model(s) to download: {names}",
    )
    fetch.add_argument(
        "--models-dir", metavar="PATH", type=_nonempty_models_dir,
        help=(
            "non-empty models base directory (same meaning as the mod's models_dir; "
            "absolute, or relative to the current directory); its final absolute "
            "path is printed for Modora's models_dir. Release default when omitted: "
            "WAKE_MODELS_DIR, else the fixed folder $XDG_DATA_HOME/modora-wake-word/"
            "models or ~/.local/share/modora-wake-word/models"
        ),
    )
    return parser


def _exit_code(exc: SystemExit) -> int:
    if isinstance(exc.code, int):
        return exc.code
    return EXIT_CLI_OK if exc.code is None else EXIT_CLI_ERROR


def cli(
    argv: Sequence[str] | None = None,
    *,
    prog: str = "wake-worker",
    environ: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    frozen: bool | None = None,
    fetcher: Fetcher | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """The explicit manual `wake-worker` CLI (never the no-arg seam path)."""
    parser = _cli_parser(prog)
    out_stream = sys.stdout if out is None else out
    err_stream = sys.stderr if err is None else err
    try:
        with contextlib.redirect_stdout(out_stream), contextlib.redirect_stderr(err_stream):
            parsed = parser.parse_args(argv)
    except SystemExit as exc:
        return _exit_code(exc)
    is_frozen = _is_frozen(frozen)
    try:
        root = resolve_cli_root(parsed.models_dir, environ=environ, cwd=cwd, frozen=frozen)
        if is_frozen:
            base = root if root.is_absolute() else Path(os.path.abspath(root))
            print(f"Models base (models_dir): {base}", file=out_stream)
        # Argparse validated every name and option before any download starts.
        for spec in [models.MODELS[name] for name in parsed.models]:
            if fetcher is None:
                download(spec, root=root, stream=out_stream)
            else:
                download(spec, root=root, stream=out_stream, fetcher=fetcher)
    except CliUsageError as exc:
        print(f"error: {exc}", file=err_stream)
        return EXIT_CLI_USAGE
    except (DownloadError, models.ModelNotAvailable, OSError) as exc:
        print(f"error: {exc}", file=err_stream)
        return EXIT_CLI_ERROR
    return EXIT_CLI_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m wake_worker.fetch_models",
        description="Download and verify a pinned wake_word model (network access).",
    )
    parser.add_argument("model", choices=sorted(models.MODELS))
    args = parser.parse_args(argv)
    try:
        download(models.MODELS[args.model])
    except (DownloadError, models.ModelNotAvailable, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
