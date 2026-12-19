"""Behavior tests for the explicit, offline-by-default model fetch (S3).

`fetch_models` is the only network-touching module. The tests inject a fake
fetcher, so they never download anything: they pin the requested revision, the
per-file verification, the refusal to touch an already verified model, and a
clear failure for a payload that does not match its size or hash.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from wake_worker import fetch_models, models


def make_spec(contents: dict[str, bytes] | None = None):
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
        revision="1" * 40,
        files=files,
    )
    return spec, data


def fake_fetcher(data: dict[str, bytes], calls: list[tuple[str, str, str]]):
    def fetch(repo_id: str, filename: str, revision: str, directory: Path) -> Path:
        calls.append((repo_id, filename, revision))
        target = Path(directory) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data[filename])
        return target

    return fetch


def test_download_fetches_every_pinned_file_at_the_pinned_revision(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    calls: list[tuple[str, str, str]] = []
    output = io.StringIO()

    directory = fetch_models.download(
        spec, fetcher=fake_fetcher(data, calls), stream=output
    )

    assert directory == tmp_path / "fake"
    assert calls == [(spec.repo_id, name, spec.revision) for name in data]
    assert models.verify(spec) == []
    assert "downloading" in output.getvalue()
    assert "verified" in output.getvalue()


def test_download_refuses_to_touch_an_already_verified_model(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = tmp_path / "fake"
    directory.mkdir()
    for name, payload in data.items():
        (directory / name).write_bytes(payload)
    output = io.StringIO()

    def must_not_fetch(*_args, **_kwargs):
        raise AssertionError("the network must not be touched")

    result = fetch_models.download(spec, fetcher=must_not_fetch, stream=output)

    assert result == directory
    assert "already verified" in output.getvalue()


def test_download_rejects_a_payload_that_does_not_match_the_pin(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()

    def corrupt(repo_id: str, filename: str, revision: str, directory: Path) -> Path:
        target = Path(directory) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"X" * len(data[filename]))
        return target

    with pytest.raises(fetch_models.DownloadError) as raised:
        fetch_models.download(spec, fetcher=corrupt, stream=io.StringIO())

    assert "sha256" in str(raised.value)
    assert models.verify(spec), "a corrupt model must never verify"


def test_download_uses_an_explicit_models_root_without_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path / "decoy"))
    spec, data = make_spec()
    calls, root = [], tmp_path / "explicit"
    directory = fetch_models.download(
        spec, fetcher=fake_fetcher(data, calls), stream=io.StringIO(), root=root)
    assert directory == root / "fake"
    assert calls == [(spec.repo_id, name, spec.revision) for name in data]
    assert models.verify(spec, root) == [] and not (tmp_path / "decoy").exists()


def test_download_explicit_root_still_refuses_a_corrupt_local_file(tmp_path):
    spec, data = make_spec()
    root = tmp_path / "explicit"
    directory = root / "fake"
    directory.mkdir(parents=True)
    for name, payload in data.items():
        (directory / name).write_bytes(payload)
    (directory / "encoder.onnx").write_bytes(b"corrupt")
    calls = []
    with pytest.raises(fetch_models.DownloadError, match="encoder.onnx"):
        fetch_models.download(
            spec, fetcher=fake_fetcher(data, calls), stream=io.StringIO(), root=root)
    assert calls == [] and (directory / "encoder.onnx").read_bytes() == b"corrupt"


def test_download_defaults_progress_to_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    fetch_models.download(spec, fetcher=fake_fetcher(data, []))
    captured = capsys.readouterr()
    assert captured.out == "" and "downloading" in captured.err and "verified" in captured.err


def test_download_does_not_overwrite_a_corrupt_local_file(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = tmp_path / "fake"
    directory.mkdir()
    for name, payload in data.items():
        (directory / name).write_bytes(payload)
    (directory / "encoder.onnx").write_bytes(b"corrupt")
    calls: list[tuple[str, str, str]] = []

    with pytest.raises(fetch_models.DownloadError) as raised:
        fetch_models.download(
            spec, fetcher=fake_fetcher(data, calls), stream=io.StringIO()
        )

    assert calls == [], "an existing file is never overwritten"
    assert "encoder.onnx" in str(raised.value)


@pytest.mark.parametrize(
    "name,spec",
    [
        pytest.param("kws", models.KWS, id="kws"),
        pytest.param("whisper-base", models.WHISPER_BASE, id="whisper-base"),
        pytest.param("whisper-small", models.WHISPER_SMALL, id="whisper-small"),
    ],
)
def test_main_downloads_the_named_model(monkeypatch, name, spec):
    downloaded: list[models.ModelSpec] = []

    def fake_download(specification):
        downloaded.append(specification)

    monkeypatch.setattr(fetch_models, "download", fake_download)

    assert fetch_models.main([name]) == 0
    assert downloaded == [spec]


def test_main_rejects_an_unknown_model_name():
    with pytest.raises(SystemExit) as raised:
        fetch_models.main(["whisper"])

    assert raised.value.code == 2


def test_main_keeps_one_model_positional_and_downloads_nothing_on_extra(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(fetch_models, "download", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(SystemExit) as raised:
        fetch_models.main(["kws", "whisper-base"])
    assert raised.value.code == 2 and calls == []


def test_the_fetch_destination_is_the_project_cache_for_a_standalone_cwd(
    tmp_path, monkeypatch
):
    """The CLI writes into the same root function the worker resolves.

    A standalone launch (no settings file) is not decided by an existing
    `<cwd>/models` directory: it keeps writing to the project cache, the root
    the standalone worker reads, so the two never disagree.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    spec, _ = make_spec()

    assert models.model_dir(spec) == models.PROJECT_CACHE / "models" / "fake"


def test_the_fetch_destination_ignores_a_launch_settings_file(tmp_path, monkeypatch):
    """The CLI is a standalone launch: host settings never redirect a fetch."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "launch-settings.json").write_text(
        '{"schemaVersion": 1, "modId": "modora.wake", '
        '"values": {"models_dir": "data-models"}}',
        encoding="utf-8",
    )
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    spec, _ = make_spec()

    assert models.model_dir(spec) == models.PROJECT_CACHE / "models" / "fake"
    assert not (tmp_path / "data-models").exists()
