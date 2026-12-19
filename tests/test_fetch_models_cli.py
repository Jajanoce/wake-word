"""CLI tests for the explicit manual `wake-worker fetch-models` entry point (Units 4/4c)."""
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

def run_frozen_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[bytes]:
    bootstrap = ("import runpy, sys; sys.frozen = True; " f"sys.path.insert(0, {str(SRC)!r}); "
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
    helped = run_cli(["fetch-models", "--help"], tmp_path).stdout.decode()
    for token in ("modora-wake-word", "XDG_DATA_HOME", "fixed", "versions"):
        assert token in helped, token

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
    assert "Models base (models_dir):" not in out.getvalue()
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
        cwd=work, frozen=True, fetcher=writing_fetcher(payloads, calls), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    assert (expected / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not (tmp_path / "decoy").exists()
    assert out.getvalue().splitlines().count(f"Models base (models_dir): {expected}") == 1

def test_frozen_binary_defaults_to_xdg_data_home_models_folder(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    xdg, home, cwd = tmp_path / "xdg", tmp_path / "home", tmp_path / "cwd"
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws"], environ={"XDG_DATA_HOME": str(xdg), "HOME": str(home)},
        cwd=cwd, frozen=True, fetcher=writing_fetcher(payloads, []), out=out, err=err)
    base = xdg / "modora-wake-word" / "models"
    assert code == 0 and err.getvalue() == ""
    assert (base / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not home.exists() and not cwd.exists()
    assert out.getvalue().splitlines().count(f"Models base (models_dir): {base}") == 1

@pytest.mark.parametrize("xdg", [None, "", "relative/xdg", "~/xdg"], ids=["unset", "empty", "relative", "tilde"])
def test_frozen_binary_falls_back_to_home_when_xdg_is_unusable(tmp_path, monkeypatch, xdg):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    environ = {"HOME": str(home)}
    if xdg is not None:
        environ["XDG_DATA_HOME"] = xdg
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws"], environ=environ, cwd=cwd, frozen=True,
        fetcher=writing_fetcher(payloads, []), out=out, err=err)
    base = home / ".local" / "share" / "modora-wake-word" / "models"
    assert code == 0 and err.getvalue() == ""
    assert (base / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not cwd.exists()
    assert out.getvalue().splitlines().count(f"Models base (models_dir): {base}") == 1

def test_frozen_binary_precedence_models_dir_then_wake_models_dir_then_user_folder(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    root1 = tmp_path / "case1"
    xdg1, home1, wake1, explicit1 = (root1 / name for name in ("xdg", "home", "wake", "explicit"))
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws", "--models-dir", str(explicit1)],
        environ={"XDG_DATA_HOME": str(xdg1), "HOME": str(home1), "WAKE_MODELS_DIR": str(wake1)},
        cwd=root1, frozen=True, fetcher=writing_fetcher(payloads, []), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    assert (explicit1 / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not wake1.exists() and not xdg1.exists() and not home1.exists()
    assert out.getvalue().splitlines().count(f"Models base (models_dir): {explicit1}") == 1
    root2 = tmp_path / "case2"
    xdg2, home2, wake2, cache2, hf2 = (root2 / name for name in ("xdg", "home", "wake", "cache", "hf"))
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws"],
        environ={"XDG_DATA_HOME": str(xdg2), "HOME": str(home2), "WAKE_MODELS_DIR": str(wake2),
                 "WAKE_CACHE_ROOT": str(cache2), "HF_HOME": str(hf2)},
        cwd=root2, frozen=True, fetcher=writing_fetcher(payloads, []), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    assert (wake2 / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not xdg2.exists() and not home2.exists() and not cache2.exists() and not hf2.exists()
    assert out.getvalue().splitlines().count(f"Models base (models_dir): {wake2}") == 1

def test_frozen_binary_ignores_wake_cache_root_and_hf_home(tmp_path, monkeypatch):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    xdg, home, cache, hf = (tmp_path / name for name in ("xdg", "home", "cache", "hf"))
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(
        ["fetch-models", "kws"],
        environ={"XDG_DATA_HOME": str(xdg), "HOME": str(home),
                 "WAKE_CACHE_ROOT": str(cache), "HF_HOME": str(hf)},
        cwd=tmp_path, frozen=True, fetcher=writing_fetcher(payloads, []), out=out, err=err)
    base = xdg / "modora-wake-word" / "models"
    assert code == 0 and err.getvalue() == ""
    assert (base / "kws" / "config.json").read_bytes() == payloads["kws"]
    assert not cache.exists() and not hf.exists() and not home.exists()

@pytest.mark.parametrize("case", ["empty", "relative-home", "empty-home", "relative-xdg-home", "cache-and-hf"])
def test_frozen_binary_without_valid_location_is_clean_usage_error(tmp_path, monkeypatch, case):
    root, release = tmp_path / case, tmp_path / case / "release"
    release.mkdir(parents=True)
    (release / "wake-worker").write_bytes(b"binary")
    environ = {
        "empty": {},
        "relative-home": {"HOME": "relative/home"},
        "empty-home": {"HOME": ""},
        "relative-xdg-home": {"XDG_DATA_HOME": "relative/xdg", "HOME": "relative/home"},
        "cache-and-hf": {"WAKE_CACHE_ROOT": str(root / "cache"), "HF_HOME": str(root / "hf")},
    }[case]
    def forbidden(*_args, **_kwargs):
        raise AssertionError("a missing models location must stop before any work")
    monkeypatch.setattr(fetch_models, "download", forbidden)
    monkeypatch.setattr(models, "verify", forbidden)
    monkeypatch.setattr(fetch_models, "_huggingface_fetch", forbidden)
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(["fetch-models", "kws"], environ=environ, cwd=release,
                            frozen=True, out=out, err=err)
    assert code == 2 and out.getvalue() == ""
    assert "error:" in err.getvalue() and "--models-dir" in err.getvalue()
    assert sorted(p.name for p in release.iterdir()) == ["wake-worker"]
    assert sorted(p.name for p in root.iterdir()) == ["release"]

def test_resolve_cli_root_rejects_missing_frozen_location(tmp_path):
    with pytest.raises(fetch_models.CliUsageError, match="--models-dir"):
        fetch_models.resolve_cli_root(None, environ={}, cwd=tmp_path, frozen=True)

def test_frozen_cli_never_uses_pwd_or_path_home_as_a_fallback(tmp_path, monkeypatch):
    import pwd
    calls = []
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: calls.append(uid))
    monkeypatch.setattr(Path, "home", lambda *a, **k: pytest.fail("Path.home fallback"))
    assert fetch_models._frozen_user_root({}) is None
    assert fetch_models._frozen_user_root(
        {"XDG_DATA_HOME": "relative/xdg", "HOME": "relative/home"}
    ) is None
    with pytest.raises(fetch_models.CliUsageError):
        fetch_models.resolve_cli_root(None, environ={}, cwd=tmp_path, frozen=True)
    assert calls == []

def test_resolve_cli_root_frozen_precedence_and_fixed_user_folder(tmp_path):
    xdg, home, wake, explicit = (tmp_path / name for name in ("xdg", "home", "wake", "explicit"))
    resolve = fetch_models.resolve_cli_root
    assert resolve(explicit, environ={"WAKE_MODELS_DIR": str(wake)}, frozen=True) == explicit
    assert resolve(None, environ={"XDG_DATA_HOME": str(xdg), "WAKE_MODELS_DIR": str(wake)},
                   frozen=True) == wake
    assert resolve(None, environ={"XDG_DATA_HOME": str(xdg), "HOME": str(home)},
                   frozen=True) == xdg / "modora-wake-word" / "models"
    home_base = home / ".local" / "share" / "modora-wake-word" / "models"
    assert resolve(None, environ={"HOME": str(home)}, frozen=True) == home_base
    assert resolve(None, environ={"XDG_DATA_HOME": "relative/xdg", "HOME": str(home)},
                   frozen=True) == home_base
    assert resolve(None, environ={"XDG_DATA_HOME": "", "HOME": str(home)}, frozen=True) == home_base

def test_frozen_binary_empty_environment_subprocess_fails_cleanly_without_writes(tmp_path):
    process = run_frozen_cli(["fetch-models", "kws"], tmp_path)
    assert process.returncode == 2 and process.stdout == b""
    assert b"--models-dir" in process.stderr and b"Traceback" not in process.stderr
    assert sorted(tmp_path.iterdir()) == []

def test_source_cli_default_uses_repository_cache_without_base_line(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(fetch_models, "download", lambda spec, **kwargs: seen.append((spec, kwargs)))
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(["fetch-models", "kws"], environ={}, cwd=tmp_path, frozen=False, out=out, err=err)
    assert code == 0 and err.getvalue() == "" and out.getvalue() == ""
    assert seen[0][1]["root"] == models.REPO_ROOT / ".build-cache" / "wake" / "models"

@pytest.mark.parametrize(("environ", "relative_base"), [
    ({"HF_HOME": "rel-hf/wake"}, Path("rel-hf/models")),
    ({"WAKE_CACHE_ROOT": "rel-cache"}, Path("rel-cache/models")),
], ids=["relative-hf-home", "relative-wake-cache-root"])
def test_source_cli_keeps_baseline_stdout_and_relative_root(tmp_path, monkeypatch, environ, relative_base):
    payloads = install_tiny_models(monkeypatch, ["kws"])
    monkeypatch.chdir(tmp_path)
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(["fetch-models", "kws"], environ=environ, frozen=False,
                            fetcher=writing_fetcher(payloads, []), out=out, err=err)
    assert code == 0 and err.getvalue() == ""
    absolute_base = tmp_path / relative_base
    target = absolute_base / "kws" / "config.json"
    assert target.read_bytes() == payloads["kws"]
    assert out.getvalue() == (
        f"kws: downloading owner/test@{'f' * 40}/config.json -> {target}\n"
        f"kws: 1 files verified in {absolute_base / 'kws'}\n"
    )

@pytest.mark.parametrize("frozen", [False, True], ids=["source", "frozen"])
def test_cli_maps_root_resolution_oserror_to_clean_error_exit_1(tmp_path, monkeypatch, frozen):
    def broken(*_args, **_kwargs):
        raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(fetch_models, "resolve_cli_root", broken)
    out, err = io.StringIO(), io.StringIO()
    code = fetch_models.cli(["fetch-models", "kws"], environ={}, cwd=tmp_path,
                            frozen=frozen, out=out, err=err)
    assert code == 1 and out.getvalue() == ""
    assert err.getvalue().startswith("error: ") and "No such file" in err.getvalue()

def test_source_default_remains_the_repository_project_cache(tmp_path):
    expected = models.REPO_ROOT / ".build-cache" / "wake" / "models"
    assert fetch_models.resolve_cli_root(None, environ={}, cwd=tmp_path, frozen=False) == expected
    assert fetch_models.resolve_cli_root(
        None, environ={"WAKE_MODELS_DIR": str(tmp_path / "wake")}, cwd=tmp_path, frozen=False
    ) == tmp_path / "wake"
    assert fetch_models.resolve_cli_root(
        None, environ={"HF_HOME": str(tmp_path / "hf" / "wake")}, cwd=tmp_path, frozen=False
    ) == tmp_path / "hf" / "models"
    assert fetch_models.resolve_cli_root(
        None, environ={"WAKE_CACHE_ROOT": str(tmp_path / "cache")}, cwd=tmp_path, frozen=False
    ) == tmp_path / "cache" / "models"

def test_legacy_module_cli_is_unchanged_and_keeps_rootless_download(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(fetch_models, "download", lambda spec: calls.append(spec))
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the legacy python -m CLI must not use the subcommand resolver")
    monkeypatch.setattr(fetch_models, "resolve_cli_root", forbidden)
    monkeypatch.setattr(fetch_models, "cli", forbidden)
    assert fetch_models.main(["kws"]) == 0 and calls == [models.MODELS["kws"]]
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""

def test_frozen_no_arguments_seam_with_empty_environment_is_unchanged(tmp_path):
    process = run_frozen_cli([], tmp_path)
    assert process.returncode == 4 and process.stdout == b""
    assert b"Traceback" not in process.stderr
    assert b"engine configuration failed" in process.stderr and sorted(tmp_path.iterdir()) == []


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
