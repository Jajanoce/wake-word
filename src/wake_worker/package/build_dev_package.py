"""Build the developer-only test package for the mod host (seam §11, A.3).

Generates one package directory under `<repo>/.build-cache/wake/package/utsuwa.wake/`:

| file | content |
|---|---|
| `manifest.json` | the frozen manifest v2 of `manifest.template.json` with this build's entry and SHA-256 digest |
| `run.sh` | the executable entry: `#!/bin/sh`, `PYTHONPATH=<abs src> exec <abs python> -m wake_worker` |

The entry is what the host launches: no shell, `argv[0]` only, an **empty**
environment (no `PATH`, no `HOME`) and the package data directory as cwd. It is
plain `sh` because `/bin/sh` is absolute; the interpreter and the module path are
baked in as absolute paths of this machine, so the package is **not relocatable**
and is **not distributable**. Shipping the Python runtime is still the open owner
decision D-W3.

Usage:

    cd wake_worker && source env.sh
    uv run python src/wake_worker/package/build_dev_package.py

The interpreter default is `sys.executable` without resolving its symlinks: the
venv finds its own site-packages through the `pyvenv.cfg` next to that path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Final

HERE: Final = Path(__file__).resolve()
PACKAGE_SOURCE: Final = HERE.parent
PROJECT_ROOT: Final = HERE.parents[3]
"""`repo/tasks/<task>/wake_worker`, the same depth `wake_worker.models` assumes."""
REPO_ROOT: Final = PROJECT_ROOT.parents[2]
SRC_DIR: Final = PROJECT_ROOT / "src"
TEMPLATE: Final = PACKAGE_SOURCE / "manifest.template.json"

CACHE_DIR_NAME: Final = ".build-cache"
DEFAULT_OUT: Final = REPO_ROOT / CACHE_DIR_NAME / "wake" / "package"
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
        f"PYTHONPATH={shell_quote(str(pythonpath))} "
        f"exec {shell_quote(str(python))} -m wake_worker\n"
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

    package = root / MOD_ID
    root.mkdir(parents=True, exist_ok=True)
    if package.is_symlink() or (package.exists() and not package.is_dir()):
        raise BuildError(f"{package} is not a real directory")
    package.mkdir(exist_ok=True)
    os.chmod(package, 0o700)  # A.3: the host wants a private, real directory
    stale = sorted(
        path.name for path in package.iterdir() if path.name not in (ENTRY, MANIFEST)
    )
    if stale:
        raise BuildError(
            f"{package} holds files this build does not own: {stale}; remove them first"
        )

    entry_path = package / ENTRY
    entry_path.write_bytes(entry)
    os.chmod(entry_path, 0o755)
    (package / MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    os.chmod(package / MANIFEST, 0o600)
    # Read back: the digest the host will compare must be the bytes it will hash.
    if hashlib.sha256(entry_path.read_bytes()).hexdigest() != digest:
        raise BuildError(f"the written entry does not match its digest in {package}")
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
    print(f"package: {package}")
    for row in manifest["platforms"]:
        print(f"  {row['os']}/{row['arch']} sha256 {row['digest']}")
    print(
        "developer-only: absolute interpreter and module paths, not relocatable "
        "(D-W3)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
