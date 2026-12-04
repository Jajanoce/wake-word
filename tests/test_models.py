"""Behavior tests for the pinned model registry and its fail-closed verification.

The registry is the only description of a downloadable model: repository,
revision and one size + sha256 per file. Verification must reject a model whose
files are missing, truncated or changed, ignore unrelated files in the cache,
and resolve its directory from `HF_HOME` or the test-only `WAKE_MODELS_DIR`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wake_worker import fetch_models, models


def make_spec(
    contents: dict[str, bytes] | None = None,
) -> tuple[models.ModelSpec, dict[str, bytes]]:
    data = contents or {"encoder.onnx": b"encoder-bytes", "tokens.txt": b"a 1\n"}
    files = tuple(
        models.ModelFile(
            name=name,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        for name, payload in data.items()
    )
    spec = models.ModelSpec(
        name="fake",
        repo_id="owner/fake-kws",
        revision="0" * 40,
        files=files,
    )
    return spec, data


def write_model(root: Path, data: dict[str, bytes]) -> Path:
    directory = root / "fake"
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in data.items():
        (directory / name).write_bytes(payload)
    return directory


# --- the pinned KWS entry -------------------------------------------------


def test_pinned_kws_spec_matches_the_legacy_manifest():
    spec = models.KWS
    assert spec.name == "kws"
    assert spec.repo_id == "jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08"
    assert spec.revision == "b55eae785857eba4af1e24b200104354be23a975"
    assert {file.name: file.sha256 for file in spec.files} == {
        "bpe.model": "21661e7892f33bd7495bea5f319f6edf45eed681c1f5afbc0a275b5d30625838",
        "decoder-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "61e75374f546c07b404f93509157a54b1d2f53d00a648bdd5de08599c711a7ae"
        ),
        "encoder-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "b97a544b46e0e18fb4a9fc022c3f75256d4e60ab244cc7217dd01819e2d8145f"
        ),
        "joiner-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "97f105dfa7bb1230f99abd153643106da73e5de7795b40e1a81a836c34eb5c60"
        ),
        "keywords.txt": (
            "dcc3f373ba47ac29e89eb29a4d5774557ce74c75c7e6d6f4e37d4129b0024661"
        ),
        "README.md": "6694bfea29de02c08a5f08b8b5ae1c437fe29717573dc8daa161ecdcca04742f",
        "tokens.txt": "556298e4c8e3173076a285f9b9191e2aceb8d476aed02dcb87f25f9db2ac1142",
    }
    assert all(file.size > 0 for file in spec.files)
    assert len({file.name for file in spec.files}) == len(spec.files)


# --- directory resolution -------------------------------------------------


def test_model_dir_defaults_to_the_models_sibling_of_hf_home(tmp_path, monkeypatch):
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    spec, _ = make_spec()
    assert models.model_dir(spec) == tmp_path / "models" / "fake"


def test_model_dir_honours_the_override(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path / "override"))
    spec, _ = make_spec()
    assert models.model_dir(spec) == tmp_path / "override" / "fake"


# --- fail-closed verification --------------------------------------------


def test_verify_accepts_a_complete_model(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    write_model(tmp_path, data)
    assert models.verify(spec) == []


def test_verify_reports_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / "encoder.onnx").unlink()

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "missing" in problems[0]
    assert "encoder.onnx" in problems[0]


def test_verify_reports_a_wrong_size(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / "tokens.txt").write_bytes(b"wrong")

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "tokens.txt" in problems[0]
    assert "size" in problems[0]


def test_verify_reports_a_wrong_sha256(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    # Same length, different bytes: only the hash can catch this.
    (directory / "encoder.onnx").write_bytes(b"X" * len(data["encoder.onnx"]))

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "encoder.onnx" in problems[0]
    assert "sha256" in problems[0]


def test_verify_ignores_unlisted_files(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / ".cache").mkdir()
    (directory / "extra.txt").write_text("derived cache state", encoding="utf-8")

    assert models.verify(spec) == []


# --- ensure ---------------------------------------------------------------


def test_ensure_fails_closed_when_the_model_is_not_usable(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, _ = make_spec()

    with pytest.raises(models.ModelNotAvailable) as raised:
        models.ensure(spec)

    assert "missing" in str(raised.value)


def test_ensure_returns_a_verified_model_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    write_model(tmp_path, data)

    assert models.ensure(spec) == tmp_path / "fake"


def test_ensure_downloads_once_and_then_returns_the_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    calls: list[models.ModelSpec] = []

    def fake_download(specification, **_kwargs):
        calls.append(specification)
        write_model(tmp_path, data)
        return tmp_path / "fake"

    monkeypatch.setattr(fetch_models, "download", fake_download)

    directory = models.ensure(spec, download=True)

    assert directory == tmp_path / "fake"
    assert calls == [spec]
    assert models.verify(spec) == []
