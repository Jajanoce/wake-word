"""Build the developer-only test package for the mod host (seam §11, A.3).

Generates one package directory under `<repo>/.build-cache/wake/package/utsuwa.wake/`:

| file | content |
|---|---|
| `manifest.json` | the frozen manifest v2 of `manifest.template.json` with this build's entry and SHA-256 digest |
| `run.sh` | the executable entry: `#!/bin/sh`, `PYTHONPATH=<abs src> exec <abs python> -P -m wake_worker` |

The entry is what the host launches: no shell, `argv[0]` only, an **empty**
environment (no `PATH`, no `HOME`) and the package data directory as cwd. The
host writes `launch-settings.json` into that cwd before every launch; the package
itself carries no settings. It is plain `sh` because `/bin/sh` is absolute; the interpreter and the module path are
baked in as absolute paths of this machine, so the package is **not relocatable**
and is **not distributable**. Shipping the Python runtime is still the open owner
decision D-W3. `-P` (python >= 3.11) keeps the data directory off `sys.path`, so
a `wake_worker` module or package the host or the data directory happens to
leave there is never imported in place of the real one.

The build is atomic: both files are written into a fresh staging directory under
the output root, re-read and re-hashed there, and only then renamed into place
(with the previous package renamed aside first and deleted last). A pre-existing
symlink is never followed -- the staging directory is always new and the
published directory is a rename of it -- so a link planted at `run.sh` or
`manifest.json` is replaced, never written through, and a symlinked package
directory is refused.

Usage:

    source env.sh
    uv run python src/wake_worker/package/build_dev_package.py

On success it prints the package directory, its platform digest row, the exact
`manifest.json` to import, the entry, the entry's SHA-256 and a note that the
package must be rebuilt and re-imported if this repository, its `.venv` or
`run.sh` changes.

The interpreter default is `sys.executable` without resolving its symlinks: the
venv finds its own site-packages through the `pyvenv.cfg` next to that path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Final

HERE: Final = Path(__file__).resolve()
PACKAGE_SOURCE: Final = HERE.parent
PROJECT_ROOT: Final = HERE.parents[3]
"""The repository root that holds `pyproject.toml`: `package` -> `wake_worker`
-> `src` -> the root."""
SRC_DIR: Final = PROJECT_ROOT / "src"
TEMPLATE: Final = PACKAGE_SOURCE / "manifest.template.json"

CACHE_DIR_NAME: Final = ".build-cache"
CACHE_ROOT_ENV: Final = "WAKE_CACHE_ROOT"


def project_cache(environ: Mapping[str, str] | None = None) -> Path:
    """The cache root `<repo>/.build-cache/wake`, or `WAKE_CACHE_ROOT` when set.

    Duplicated from `wake_worker.models` on purpose: this script is run directly
    (`python src/wake_worker/package/build_dev_package.py`), so the worker
    package may not be importable here. `tests/test_package.py` pins both to the
    same value, so the two derivations cannot drift.
    """
    source = os.environ if environ is None else environ
    if value := source.get(CACHE_ROOT_ENV):
        return Path(value).expanduser()
    return PROJECT_ROOT / CACHE_DIR_NAME / "wake"


DEFAULT_OUT: Final = project_cache() / "package"
MOD_ID: Final = "utsuwa.wake"
ENTRY: Final = "run.sh"
MANIFEST: Final = "manifest.json"
ARCHES: Final = ("x86_64", "aarch64")


class BuildError(RuntimeError):
    """The package cannot be built: refused root, bad architecture or path."""


def host_arch() -> str:
    """The seam's `platforms[].arch` for this machine (Linux only, D-W4)."""
    machine = platform.machine()
    if machine not in ARCHES:
        raise BuildError(
            f"unsupported host architecture {machine!r}; "
            f"the seam v0 declares {', '.join(ARCHES)}"
        )
    return machine


def check_output_root(out_root: str | Path) -> Path:
    """The resolved output root; only a path inside a `.build-cache` is allowed."""
    resolved = Path(out_root).expanduser().resolve()
    if CACHE_DIR_NAME not in resolved.parts:
        raise BuildError(f"refusing an output root outside {CACHE_DIR_NAME}/: {resolved}")
    return resolved


def shell_quote(value: str) -> str:
    """Single-quote for plain `sh`, so a path with a space or `$` stays literal."""
    return "'" + value.replace("'", "'\\''") + "'"


def render_entry(python: str | Path, pythonpath: str | Path) -> str:
    """The entry file: absolute paths, inline PYTHONPATH, no PATH or `env` lookup."""
    return (
        "#!/bin/sh\n"
        "# Developer-only entry (ODD T8a): absolute paths of this machine.\n"
        "# The host launches it with an empty process environment; cwd = data dir.\n"
        "# -P keeps the data directory off sys.path, so a shadow wake_worker\n"
        "# module there is never imported.\n"
        f"PYTHONPATH={shell_quote(str(pythonpath))} "
        f"exec {shell_quote(str(python))} -P -m wake_worker\n"
    )


def build_manifest(entry_digest: str, *, arch: str | None = None) -> dict:
    """The template manifest with the one host row's arch and the entry digest."""
    manifest = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    manifest["platforms"] = [
        {"os": "linux", "arch": host_arch() if arch is None else arch, "digest": entry_digest}
    ]
    return manifest


def _absolute(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).absolute()


def _fresh_path(root: Path, prefix: str) -> Path:
    """An unused path under `root`, so the build never adopts someone else's."""
    for _ in range(16):
        candidate = root / f"{prefix}{uuid.uuid4().hex[:12]}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise BuildError(f"cannot find a free {prefix!r} name under {root}")


def _write_file(directory: Path, name: str, data: bytes, mode: int) -> None:
    """Write `name` as a fresh regular file in `directory` and rename it into place.

    `xb` (O_EXCL) never opens an existing file or follows a symlink; the rename
    publishes the finished bytes atomically. The staging directory is always new,
    so this can only refuse, never overwrite.
    """
    target = directory / name
    temporary = directory / f".{name}.tmp"
    for path in (target, temporary):
        if path.exists() or path.is_symlink():
            raise BuildError(
                f"{path} already exists; the staging directory is not fresh"
            )
    with temporary.open("xb") as handle:
        handle.write(data)
    os.chmod(temporary, mode)
    os.replace(temporary, target)


def _rename(source: Path, target: Path) -> None:
    """One atomic rename of the package directory (a seam for the failure tests)."""
    os.replace(source, target)


def _check_staged(directory: Path, entry_digest: str) -> None:
    """Re-read the staged bytes the host will hash; refuse a link or a mismatch."""
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise BuildError(f"{path} is a symlink; the host rejects them")
    entry_path = directory / ENTRY
    actual = hashlib.sha256(entry_path.read_bytes()).hexdigest()
    if actual != entry_digest:
        raise BuildError(f"the staged entry digest {actual} != {entry_digest}")
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    digests = [row.get("digest") for row in manifest.get("platforms", [])]
    if digests != [entry_digest]:
        raise BuildError(
            f"the staged manifest digests {digests} != the entry digest {entry_digest}"
        )


def _unowned_entries(package: Path) -> list[str]:
    """Entries of an existing package that are not exactly the two owned files."""
    owned = (ENTRY, MANIFEST)
    return [
        path.name
        for path in sorted(package.iterdir())
        if path.name not in owned or path.is_symlink() or not path.is_file()
    ]


def _publish(staging: Path, package: Path, root: Path) -> None:
    """Rename the finished staging directory into place, never a partial one.

    The old package is renamed aside first and deleted only after the new one is
    in place (and renamed back if that fails), so an interruption leaves either
    the previous complete package or no package at all -- never a directory whose
    manifest digest does not match its entry. Only a package this build owns
    (exactly the two regular files) may be replaced: anything else in it is
    refused untouched, so a developer's notes or a planted link are never lost.
    """
    previous: Path | None = None
    if package.is_symlink():
        raise BuildError(f"{package} is a symlink; refusing to publish through it")
    if package.exists():
        if not package.is_dir():
            raise BuildError(f"{package} is not a real directory")
        unowned = _unowned_entries(package)
        if unowned:
            raise BuildError(
                f"{package} holds entries this build does not own: {unowned}; "
                "move them out first"
            )
        previous = _fresh_path(root, f".{MOD_ID}.old-")
        _rename(package, previous)
    try:
        _rename(staging, package)
    except BaseException:
        if previous is not None:
            try:
                _rename(previous, package)
            except OSError as exc:
                raise BuildError(
                    f"publishing failed; the previous package is at {previous} ({exc})"
                ) from exc
        raise
    if previous is not None:
        shutil.rmtree(previous)


def build(
    out_root: str | Path | None = None,
    *,
    python: str | Path | None = None,
    pythonpath: str | Path | None = None,
) -> Path:
    """Write the package under `out_root`; return the package directory."""
    root = check_output_root(DEFAULT_OUT if out_root is None else out_root)
    interpreter = _absolute(sys.executable if python is None else python)
    module_root = _absolute(SRC_DIR if pythonpath is None else pythonpath)
    if not interpreter.is_file():
        raise BuildError(f"the interpreter is not a file: {interpreter}")
    if not (module_root / "wake_worker").is_dir():
        raise BuildError(f"no wake_worker package under the module path: {module_root}")

    entry = render_entry(interpreter, module_root).encode("utf-8")
    digest = hashlib.sha256(entry).hexdigest()
    manifest = build_manifest(digest)
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    package = root / MOD_ID
    if package.is_symlink():
        raise BuildError(f"{package} is a symlink; refusing to publish through it")
    if package.exists() and not package.is_dir():
        raise BuildError(f"{package} is not a real directory")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{MOD_ID}.staging-", dir=root))
    if staging.is_symlink() or not staging.is_dir():
        raise BuildError(f"{staging} is not a fresh staging directory")
    try:
        os.chmod(staging, 0o700)  # A.3: the host wants a private, real directory
        _write_file(staging, ENTRY, entry, 0o755)
        _write_file(staging, MANIFEST, manifest_bytes, 0o600)
        _check_staged(staging, digest)
        _publish(staging, package, root)
    finally:
        if staging.exists() and not staging.is_symlink():
            shutil.rmtree(staging, ignore_errors=True)
    return package


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="build_dev_package",
        description=(
            "Build the developer-only wake-worker test package (manifest v2, "
            "absolute paths, not relocatable; D-W3)."
        ),
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT),
        help=f"output root, must live under {CACHE_DIR_NAME}/ (default: %(default)s)",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="absolute interpreter path to bake into the entry (default: this one)",
    )
    parser.add_argument(
        "--pythonpath",
        default=str(SRC_DIR),
        help="module path to bake into the entry (default: src/)",
    )
    args = parser.parse_args(argv)
    try:
        package = build(args.out, python=args.python, pythonpath=args.pythonpath)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    manifest = json.loads((package / MANIFEST).read_text(encoding="utf-8"))
    entry = package / ENTRY
    digest = hashlib.sha256(entry.read_bytes()).hexdigest()
    print(f"package: {package}")
    for row in manifest["platforms"]:
        print(f"  {row['os']}/{row['arch']} sha256 {row['digest']}")
    print(f"manifest: {package / MANIFEST}")
    print(f"entry: {entry}")
    print(f"digest: {digest}")
    print(
        "note: developer package for this machine only; it bakes absolute paths "
        "to this repository and its .venv, so rebuild and import it again as an "
        "update if either moves or run.sh changes"
    )
    print(
        "developer-only: absolute interpreter and module paths, not relocatable "
        "(D-W3)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
