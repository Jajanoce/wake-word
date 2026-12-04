"""The only network-touching module: fetch a pinned model into the local cache.

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/makise-kws/fetch_model.py`,
part of the owner's AGPL-3.0 project. That script downloaded one URL per file
with `urllib`; this version uses the `huggingface_hub` client that is already a
dependency, pins the full revision, refuses to overwrite any existing file, and
verifies every size and sha256 from `wake_worker.models` before reporting
success. It never follows a branch or a different revision.

Usage: `PYTHONPATH=src python -m wake_worker.fetch_models kws`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, TextIO

from . import models

Fetcher = Callable[[str, str, str, Path], Path]
"""`(repo_id, filename, revision, directory) -> downloaded path`."""


class DownloadError(RuntimeError):
    """The downloaded model does not match its pinned manifest."""


def _huggingface_fetch(
    repo_id: str, filename: str, revision: str, directory: Path
) -> Path:
    from huggingface_hub import hf_hub_download  # the lazy, network-facing import

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=directory,
        )
    )


def download(
    spec: models.ModelSpec,
    *,
    fetcher: Fetcher | None = None,
    stream: TextIO | None = None,
) -> Path:
    """Download and verify every missing file of `spec`; return its directory.

    A model that already verifies is left untouched. An existing file is never
    overwritten: if it does not match the pin, the fetch stops with a clear
    error so the user can inspect or remove it. Everything the command does is
    reported on `stream` (stderr by default), never on stdout.
    """
    out = sys.stderr if stream is None else stream
    directory = models.model_dir(spec)
    if not models.verify(spec):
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

    problems = models.verify(spec)
    if problems:
        raise DownloadError(
            f"{spec.name}: downloaded files do not verify: " + "; ".join(problems)
        )
    print(f"{spec.name}: {len(spec.files)} files verified in {directory}", file=out)
    return directory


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
