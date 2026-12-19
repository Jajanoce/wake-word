"""CLI tests for the explicit manual `wake-worker fetch-models` entry point (Unit 4)."""
from __future__ import annotations
import hashlib, io, subprocess, sys
from pathlib import Path
import pytest
from wake_worker import __main__ as entry
from wake_worker import fetch_models, models
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

def install_tiny_models(monkeypatch, names: list[str]) -> dict[str, bytes]:
    payloads = {}
    for name in names:
        payload = f"{name}-pinned-bytes".encode()
        monkeypatch.setitem(models.MODELS, name, models.ModelSpec(
            name=name, repo_id="owner/test", revision="f" * 40, files=(
                models.ModelFile("config.json", len(payload), hashlib.sha256(payload).hexdigest()),)))
        payloads[name] = payload
    return payloads

def writing_fetcher(payloads: dict[str, bytes], calls: list[tuple]):
    def fetch(repo_id: str, filename: str, revision: str, directory: Path) -> Path:
        calls.append((repo_id, filename, revision, Path(directory)))
        assert filename == "config.json"
        target = Path(directory) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payloads[Path(directory).name])
        return target
    return fetch

def run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    bootstrap = ("import runpy, sys; " f"sys.path.insert(0, {str(SRC)!r}); "
                 "runpy.run_module('wake_worker', run_name='__main__')")
    return subprocess.run([sys.executable, "-I", "-c", bootstrap, *args], input=b"",
                          capture_output=True, env={}, cwd=str(cwd), timeout=60, check=False)

def test_help_lists_fetch_models_models_and_models_dir_exit_zero(tmp_path):
    for args in (["--help"], ["fetch-models", "--help"]):
        process = run_cli(args, tmp_path)
        assert process.returncode == 0 and process.stderr == b"", process.stderr.decode(errors="replace")
        text = process.stdout.decode()
        assert "fetch-models" in text and "--models-dir" in text
        assert all(name in text for name in models.MODELS)

@pytest.mark.parametrize("args", [
    ["frobnicate"], ["--bogus"], ["--hel"], ["fetch-models"], ["fetch-models", "unknown"],
    ["fetch-models", "kws", "--bogus"], ["fetch-models", "kws", "--models-dir"],
    ["fetch-models", "kws", "--models", "abbrev-models"],
], ids=["unknown-subcommand", "unknown-option", "root-abbreviation", "missing-model", "unknown-model",
         "unknown-subcommand-option", "missing-models-dir", "models-dir-abbreviation"])
def test_usage_errors_are_clean_stderr_only_and_never_download(tmp_path, monkeypatch, args):
    calls: list[tuple] = []
    monkeypatch.setattr(fetch_models, "download", lambda *a, **k: calls.append((a, k)))
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(args, environ={}, cwd=tmp_path, frozen=False, out=out, err=err)
    assert code == 2 and out.getvalue() == "" and err.getvalue().strip() and calls == []
    assert sorted(tmp_path.iterdir()) == []

@pytest.mark.parametrize("args", [
    ["fetch-models", "kws", "--models-dir", ""], ["fetch-models", "kws", "--models-dir="],
], ids=["separate", "equals"])
def test_empty_models_dir_is_a_usage_error_before_any_work(tmp_path, monkeypatch, args):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("empty --models-dir must stop before any path/verify/download work")
    monkeypatch.setattr(fetch_models, "resolve_cli_root", forbidden)
    monkeypatch.setattr(fetch_models, "download", forbidden)
    monkeypatch.setattr(models, "verify", forbidden)
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(args, environ={}, cwd=tmp_path, frozen=False, out=out, err=err)
    assert code == 2 and out.getvalue() == "" and "must not be empty" in err.getvalue()
    assert sorted(tmp_path.iterdir()) == []

def test_unknown_subcommand_with_empty_environment_prints_nothing_on_stdout(tmp_path):
    process = run_cli(["frobnicate"], tmp_path)
    assert process.returncode == 2 and process.stdout == b""
    assert b"frobnicate" in process.stderr and sorted(tmp_path.iterdir()) == []

def test_help_and_invalid_args_start_neither_seam_engine_nor_network(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the seam/engines/network must not run")
    for name in ("claim_stdout_for_protocol", "load_settings", "build_engine"):
        monkeypatch.setattr(entry, name, forbidden)
    monkeypatch.setattr(fetch_models, "_huggingface_fetch", forbidden)
    assert entry.main(["fetch-models", "--help"]) == 0
    captured = capsys.readouterr()
    assert "fetch-models" in captured.out and captured.err == ""
    assert entry.main(["frobnicate"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.strip() and "huggingface_hub" not in sys.modules

def test_fetch_models_selects_one_or_more_models_into_an_explicit_models_dir(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws", "whisper-small"])
    calls, out, err = [], io.StringIO(), io.StringIO()
    base = tmp_path / "shared-models"
    code = fetch_models.cli(
        ["fetch-models", "whisper-small", "kws", "--models-dir", str(base)], environ={},
        cwd=tmp_path, frozen=False, fetcher=writing_fetcher(payloads, calls), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    assert sorted(path.name for path in base.iterdir()) == ["kws", "whisper-small"]
    for name, payload in payloads.items():
        assert (base / name / "config.json").read_bytes() == payload
    assert all(f"{name}:" in out.getvalue() for name in payloads)
    assert {Path(row[3]).name for row in calls} == {"kws", "whisper-small"}
    assert {row[2] for row in calls} == {"f" * 40}

def test_all_selected_models_are_validated_before_any_download(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    calls, out, err = [], io.StringIO(), io.StringIO()
    base = tmp_path / "base"
    code = fetch_models.cli(
        ["fetch-models", "kws", "not-a-model", "--models-dir", str(base)], environ={},
        cwd=tmp_path, frozen=False, fetcher=writing_fetcher(payloads, calls), out=out, err=err)
    assert code == 2 and out.getvalue() == "" and err.getvalue().strip()
    assert calls == [] and not base.exists()

@pytest.mark.parametrize("relative", [True, False], ids=["relative", "absolute"])
def test_models_dir_uses_existing_settings_path_semantics(tmp_path, monkeypatch, relative):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    calls = []
    work = tmp_path / "work"
    if relative:
        arg, expected = "shared/models", work / "shared" / "models"
    else:
        arg = str(tmp_path / "absolute-models")
        expected = Path(arg)
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws", "--models-dir", arg], environ={"WAKE_CACHE_ROOT": str(tmp_path / "decoy")},
        cwd=work, frozen=True, executable=tmp_path / "bin" / "wake-worker",
        fetcher=writing_fetcher(payloads, calls), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    assert (expected / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not (tmp_path / "decoy").exists()

def test_frozen_binary_defaults_beside_the_executable_without_overrides(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    calls = []
    executable = tmp_path / "bin" / "wake-worker"
    executable.parent.mkdir()
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws"], environ={}, cwd=tmp_path / "cwd", frozen=True,
        executable=executable, fetcher=writing_fetcher(payloads, calls), out=out, err=err)
    target = executable.parent / ".build-cache" / "wake" / "models" / "kws"
    assert code == 0 and err.getvalue() == ""
    assert (target / "config.json").read_bytes() == payloads["kws"]
    assert str(target) in out.getvalue()

def test_frozen_binary_honors_cache_and_developer_roots_over_the_side_default(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    executable = tmp_path / "bin" / "wake-worker"
    executable.parent.mkdir()
    cases = [
        ({"WAKE_CACHE_ROOT": str(tmp_path / "cache")}, tmp_path / "cache" / "models"),
        ({"WAKE_MODELS_DIR": str(tmp_path / "dev-models")}, tmp_path / "dev-models"),
        ({"HF_HOME": str(tmp_path / "hf" / "wake")}, tmp_path / "hf" / "models"),
    ]
    for environ, expected in cases:
        out, err = io.StringIO(), io.StringIO()
        code = fetch_models.cli(["fetch-models", "kws"], environ=environ, cwd=tmp_path,
                                frozen=True, executable=executable,
                                fetcher=writing_fetcher(payloads, []), out=out, err=err)
        assert code == 0 and err.getvalue() == ""
        assert (expected / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not (executable.parent / ".build-cache").exists()

def test_source_default_remains_the_repository_project_cache(tmp_path):
    expected = models.REPO_ROOT / ".build-cache" / "wake" / "models"
    assert fetch_models.resolve_cli_root(None, environ={}, cwd=tmp_path, frozen=False) == expected


def test_no_arguments_still_takes_the_host_seam_path(tmp_path):
    process = run_cli([], tmp_path)
    assert process.returncode == 4 and process.stdout == b"", process.stderr.decode(errors="replace")
    assert b"Traceback" not in process.stderr
    assert b"engine configuration failed" in process.stderr and sorted(tmp_path.iterdir()) == []


def test_manual_cli_translates_xet_download_error_cleanly_without_mutation(tmp_path):
    base, model_dir = tmp_path / "models", tmp_path / "models" / "kws"
    model_dir.mkdir(parents=True)
    existing = model_dir / "existing.bin"
    existing.write_bytes(b"pinned-existing")
    bootstrap = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(SRC)!r})
from wake_worker import __main__ as entry, models
import hashlib
payload = b"new-file"
spec = models.ModelSpec(name="kws", repo_id="owner/test", revision="f" * 40, files=(
    models.ModelFile("existing.bin", {len(b"pinned-existing")}, hashlib.sha256(b"pinned-existing").hexdigest()),
    models.ModelFile("missing.bin", len(payload), hashlib.sha256(payload).hexdigest())))
models.MODELS["kws"] = spec
import huggingface_hub
from huggingface_hub.errors import XetDownloadError
def fail(*_args, **_kwargs):
    raise XetDownloadError("transfer failed")
huggingface_hub.hf_hub_download = fail
raise SystemExit(entry.main(["fetch-models", "kws", "--models-dir", {str(base)!r}]))
"""
    run = subprocess.run([sys.executable, "-I", "-c", bootstrap], cwd=str(tmp_path),
                         env={}, input=b"", capture_output=True, timeout=60, check=False)
    assert run.returncode == 1
    assert b"Traceback" not in run.stderr
    assert run.stderr.startswith(b"error: ") and b"transfer failed" in run.stderr
    assert b"downloading" in run.stdout
    assert existing.read_bytes() == b"pinned-existing"
    assert sorted(path.name for path in model_dir.iterdir()) == ["existing.bin"]
