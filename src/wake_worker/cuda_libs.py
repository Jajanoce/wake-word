"""Load the venv's pip-installed NVIDIA runtime libraries in-process (S3, T5).

ctranslate2 4.9.2 resolves `libcublas.so.12` with a plain `dlopen` by soname. The
`nvidia-cublas-cu12` wheel installs it under
`<venv>/lib/python3.12/site-packages/nvidia/cublas/lib`, a directory the dynamic
loader does not search, so a CUDA model fails to start even though the library is
installed.

This module loads every `nvidia/*/lib/*.so*` file with
`ctypes.CDLL(path, mode=RTLD_GLOBAL)` before the first CUDA call. Once a library
is mapped, a later `dlopen("libcublas.so.12")` returns the already-loaded object,
so ctranslate2 finds it without any environment change. Failed loads are retried
after the rest of the set: `libcublas.so.12` needs `libcublasLt.so.12`, which may
not be mapped yet on the first attempt. `check_cuda_runtime` then opens both
cuBLAS sonames (`libcublas.so.12` and `libcublasLt.so.12`) to verify the runtime
is actually usable before a CUDA model is chosen; neither function is called on
the explicit CPU path.

Nothing global is touched: no `PATH`, no `LD_LIBRARY_PATH`, no LD config file, no
system directory. The wheel is the only CUDA runtime involved; the driver stays
the system's.
"""

from __future__ import annotations

import ctypes
import sysconfig
from pathlib import Path
from typing import Callable, Final

Loader = Callable[[str], object]
"""`path -> handle`; the tests inject a fake, the default is `ctypes.CDLL`."""

CUDA_RUNTIME_SONAMES: Final = ("libcublas.so.12", "libcublasLt.so.12")
"""The cuBLAS sonames ctranslate2 resolves at inference time."""

_HANDLES: Final[list[object]] = []
"""Keep every mapped library alive for the life of the process."""


class CudaLibraryError(RuntimeError):
    """An installed NVIDIA runtime library could not be preloaded."""


def _site_packages() -> Path:
    """The running interpreter's platform site-packages (the venv's, not global)."""
    return Path(sysconfig.get_paths()["platlib"])


def _default_loader(path: str) -> object:
    # RTLD_GLOBAL makes the soname resolvable for ctranslate2's own dlopen.
    return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def _candidates(root: Path) -> list[Path]:
    """Every NVIDIA runtime library in `root`, deduplicated by resolved path."""
    found: dict[Path, Path] = {}
    for path in sorted(root.glob("nvidia/*/lib/*.so*")):
        if path.is_file():
            found.setdefault(path.resolve(), path)
    return list(found.values())


def preload_cuda_libraries(
    *, site_packages: Path | None = None, loader: Loader | None = None
) -> list[Path]:
    """Map every NVIDIA runtime library; return the paths actually loaded.

    An empty list means no NVIDIA wheel is installed (a CPU-only venv). One
    library that cannot load raises `CudaLibraryError` listing the path and the
    loader's error, rather than letting ctranslate2 fail later with a bare
    soname.
    """
    root = _site_packages() if site_packages is None else Path(site_packages)
    load = _default_loader if loader is None else loader
    remaining = _candidates(root)
    loaded: list[Path] = []
    errors: dict[Path, OSError] = {}

    while remaining:
        progress = False
        for path in list(remaining):
            try:
                handle = load(str(path))
            except OSError as exc:  # a dependency may still be missing: retry later
                errors[path] = exc
                continue
            _HANDLES.append(handle)
            loaded.append(path)
            remaining.remove(path)
            errors.pop(path, None)
            progress = True
        if not progress:
            details = "; ".join(
                f"{path}: {error}" for path, error in sorted(errors.items())
            )
            raise CudaLibraryError(
                f"cannot preload the NVIDIA runtime libraries in {root}: {details}"
            )
    return loaded


def check_cuda_runtime(*, loader: Loader | None = None) -> None:
    """Verify both cuBLAS runtime sonames can be loaded, after preload.

    `ctypes.CDLL` opens each soname through the dynamic loader, so a missing or
    broken runtime is detected before a CUDA model is chosen instead of failing
    later on the first inference. Both names are attempted even when the first
    fails; every failure is reported in one `CudaLibraryError`.
    """
    load = _default_loader if loader is None else loader
    failures: dict[str, OSError] = {}

    for soname in CUDA_RUNTIME_SONAMES:
        try:
            handle = load(soname)
        except OSError as exc:
            failures[soname] = exc
            continue
        _HANDLES.append(handle)

    if failures:
        details = "; ".join(
            f"{soname}: {error}" for soname, error in failures.items()
        )
        raise CudaLibraryError(f"the CUDA runtime is not usable: {details}")
