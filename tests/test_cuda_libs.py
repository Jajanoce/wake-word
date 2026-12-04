"""Behavior tests for the in-process NVIDIA runtime preload (S3, T5).

The helper exists because ctranslate2 `dlopen`s `libcublas.so.12` by soname,
while the pip wheel lives in a directory the loader does not search. Tests use a
fake loader and a temporary tree, so they never need a GPU and never touch the
real site-packages.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from wake_worker import cuda_libs


def make_tree(root: Path, names: list[str]) -> Path:
    """A fake `site-packages` root with `<root>/nvidia/<package>/lib/<names>`."""
    directories = {
        "libcublas": root / "nvidia" / "cublas" / "lib",
        "libnvrtc": root / "nvidia" / "cuda_nvrtc" / "lib",
    }
    for directory in directories.values():
        directory.mkdir(parents=True)
    for name in names:
        package = "libnvrtc" if "nvrtc" in name else "libcublas"
        (directories[package] / name).touch()
    return root


def fake_loader(calls: list[str], loaded: list[str], failures: dict[str, OSError] | None = None):
    def load(path: str):
        calls.append(path)
        error = (failures or {}).get(Path(path).name)
        if error is not None:
            raise error
        loaded.append(Path(path).name)
        return object()

    return load


def test_preload_retries_a_dependent_library_after_its_dependency(
    tmp_path, monkeypatch
):
    make_tree(
        tmp_path,
        ["libcublas.so.12", "libcublasLt.so.12", "libnvrtc.so.12"],
    )
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    environment = dict(os.environ)
    calls: list[str] = []
    loaded: list[str] = []

    def load(path: str):
        calls.append(path)
        if Path(path).name == "libcublas.so.12" and "libcublasLt.so.12" not in loaded:
            raise OSError("libcublasLt.so.12: cannot open shared object file")
        loaded.append(Path(path).name)
        return object()

    result = cuda_libs.preload_cuda_libraries(
        site_packages=tmp_path, loader=load
    )

    assert {path.name for path in result} == {
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libnvrtc.so.12",
    }
    names = [path.name for path in result]
    assert names.index("libcublasLt.so.12") < names.index("libcublas.so.12")
    # The failed first attempt is retried, never silently dropped.
    assert [Path(call).name for call in calls].count("libcublas.so.12") == 2
    assert dict(os.environ) == environment, "the helper must not modify the environment"


def test_preload_without_nvidia_wheels_is_a_no_op(tmp_path):
    assert cuda_libs.preload_cuda_libraries(site_packages=tmp_path) == []


def test_preload_reports_a_library_that_never_loads(tmp_path):
    make_tree(tmp_path, ["broken.so.1"])
    calls: list[str] = []
    loaded: list[str] = []

    with pytest.raises(cuda_libs.CudaLibraryError) as raised:
        cuda_libs.preload_cuda_libraries(
            site_packages=tmp_path,
            loader=fake_loader(
                calls, loaded, {"broken.so.1": OSError("cannot open")}
            ),
        )

    assert "broken.so.1" in str(raised.value)
    assert "cannot open" in str(raised.value)


def test_preload_loads_each_resolved_path_once(tmp_path):
    make_tree(tmp_path, ["libcublas.so.12"])
    # A second name for the same file, as pip wheels often ship `.so` and `.so.12`.
    link = tmp_path / "nvidia" / "cublas" / "lib" / "libcublas.so"
    link.symlink_to(tmp_path / "nvidia" / "cublas" / "lib" / "libcublas.so.12")
    calls: list[str] = []
    loaded: list[str] = []

    result = cuda_libs.preload_cuda_libraries(
        site_packages=tmp_path, loader=fake_loader(calls, loaded)
    )

    assert len(result) == 1
    assert len(calls) == 1, f"the same resolved file was loaded twice: {calls!r}"
