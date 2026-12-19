"""Public-command tests for the reproducible release package builder (Unit 2)."""
from __future__ import annotations
import hashlib, importlib.util, json, os, stat, struct, subprocess, sys
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src/wake_worker/package"
RELEASE, REQUIREMENTS = PKG / "build_release.py", PKG / "release-build-requirements.txt"
TEMPLATE, README, MOD_ID = PKG / "manifest.template.json", ROOT / "README.md", "modora.wake"
MAGIC, COOKIE, TOC = b"MEI\014\013\012\013\016", struct.Struct("!8sIIII64s"), struct.Struct("!IIIIBc")
spec = importlib.util.spec_from_file_location("build_release", RELEASE)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
def make_artifact(path: Path, extra: tuple[str, ...] = (), size: int | None = None) -> Path:
    names = ["entry.py", "libpython3.12.so.1.0", "faster_whisper/assets/silero_vad_v6.onnx",
             "av.libs/libasound-abc.so.2.0.0", *extra]
    parts = []
    for name in names:
        raw = name.encode()
        length = len(raw) + 1
        if (TOC.size + length) % 16:
            length += 16 - (TOC.size + length) % 16
        parts.append(TOC.pack(TOC.size + length, 0, 0, 0, 0, b"x") + raw.ljust(length, b"\0"))
    toc = b"".join(parts)
    pad = 64 if size is None else size - 64 - len(toc) - COOKIE.size
    assert pad >= 0
    header = bytearray(64)
    header[:4], header[4], header[5] = b"\x7fELF", 2, 1
    struct.pack_into("<HH", header, 16, 2, 62)
    cookie = COOKIE.pack(MAGIC, pad + len(toc) + COOKIE.size, pad, len(toc), 312, b"libpython3.12.so.1.0")
    path.write_bytes(bytes(header) + b"\0" * pad + toc + cookie)
    os.chmod(path, 0o755)
    return path
def write_provenance(path: Path, binaries=None) -> Path:
    venv = "/build/venv/lib/python3.12/site-packages"
    document = {
        "binaries": binaries or [{"dest": "_cffi.so", "source": f"{venv}/_cffi.so"},
                                 {"dest": "av.libs/libasound-abc.so.2.0.0",
                                  "source": f"{venv}/av.libs/libasound-abc.so.2.0.0"}],
        "datas": [{"dest": "faster_whisper/assets/silero_vad_v6.onnx",
                   "source": f"{venv}/faster_whisper/assets/silero_vad_v6.onnx"}],
        "removed_portaudio": 1, "removed_host_system": ["libasound.so.2"]}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path
@pytest.fixture
def artifact(tmp_path): return make_artifact(tmp_path / "wake-worker")
@pytest.fixture
def provenanced(tmp_path): return write_provenance(tmp_path / "provenance.json")
@pytest.fixture
def fake_readelf(tmp_path):
    def write(name: str, lines: tuple[str, ...], returncode: int = 0) -> str:
        path = tmp_path / name
        body = "".join(f"printf '%s\\n' '{line}'\n" for line in lines) + f"exit {returncode}\n"
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return str(path)
    return write
@pytest.fixture
def fake_boot(tmp_path):
    def write(name: str, body: str) -> Path:
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return path
    return write
def run(out, artifact, provenance):
    return release.main(["--out", str(out), "--artifact", str(artifact), "--provenance", str(provenance)])
def snapshot(package):
    return sorted((p.name, p.is_symlink(), p.read_bytes() if p.is_file() and not p.is_symlink() else None)
                  for p in package.iterdir())
def test_public_command_writes_only_mod_json_and_executable_with_digest(
    tmp_path, capsys, artifact, provenanced
):
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenanced) == 0
    captured, package = capsys.readouterr().out, out / MOD_ID
    entries = sorted(package.iterdir())
    assert [p.name for p in entries] == ["mod.json", "wake-worker"]
    assert all(p.is_file() and not p.is_symlink() for p in entries)
    assert stat.S_IMODE(package.stat().st_mode) == 0o700
    entry = package / "wake-worker"
    assert entry.read_bytes() == artifact.read_bytes() and entry.stat().st_mode & 0o111
    digest = hashlib.sha256(entry.read_bytes()).hexdigest()
    manifest = json.loads((package / "mod.json").read_text(encoding="utf-8"))
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    assert template["entry"] == "run.sh"
    assert manifest["schemaVersion"] == 2 and manifest["kind"] == "process"
    assert manifest["id"] == MOD_ID and manifest["entry"] == "wake-worker"
    assert manifest["platforms"] == [{"os": "linux", "arch": "x86_64", "digest": digest}]
    for field in set(template) - {"entry", "platforms"}:
        assert manifest[field] == template[field]
    for line in (f"package: {package.resolve()}", f"manifest: {package / 'mod.json'}",
                 f"entry: {entry}", f"digest: {digest}"):
        assert line in captured
def test_public_command_enforces_the_256_mib_boundary(tmp_path, capsys, monkeypatch, provenanced):
    assert release.MAX_BYTES == 256 * 1024 * 1024
    monkeypatch.setattr(release, "MAX_BYTES", 2048)
    out = tmp_path / ".build-cache" / "out"
    assert run(out, make_artifact(tmp_path / "ok", size=2048), provenanced) == 0
    before = (out / MOD_ID / "wake-worker").read_bytes()
    assert run(out, make_artifact(tmp_path / "big", size=2049), provenanced) == 1
    error = capsys.readouterr().err
    assert "2049" in error and "2048" in error
    assert (out / MOD_ID / "wake-worker").read_bytes() == before
@pytest.mark.parametrize("kind", ["missing", "symlink", "not-elf", "no-archive", "wrong-os"])
def test_public_command_refuses_invalid_or_symlinked_artifacts(tmp_path, capsys, monkeypatch, kind, provenanced):
    artifact = tmp_path / "artifact"
    if kind == "wrong-os":
        monkeypatch.setattr(release.platform, "system", lambda: "Darwin")
    elif kind == "symlink":
        artifact.symlink_to(make_artifact(tmp_path / "real"))
    elif kind == "not-elf":
        artifact.write_bytes(b"not an ELF file")
    elif kind == "no-archive":
        artifact.write_bytes(make_artifact(tmp_path / "real").read_bytes()[:64] + b"no cookie")
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenanced) == 1
    error = capsys.readouterr().err
    assert error and "output root" not in error
    assert kind != "wrong-os" or "Linux" in error
    assert not (out / MOD_ID).exists()
@pytest.mark.parametrize("kind", ["extra-file", "symlink-entry"])
def test_public_command_refuses_unowned_or_symlinked_package_entries(
    tmp_path, capsys, kind, artifact, provenanced
):
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenanced) == 0
    package, sentinel = out / MOD_ID, tmp_path / "sentinel"
    sentinel.write_bytes(b"keep")
    if kind == "extra-file":
        (package / "notes.txt").write_bytes(b"keep me")
    else:
        (package / "wake-worker").unlink()
        (package / "wake-worker").symlink_to(sentinel)
    before = snapshot(package)
    assert run(out, artifact, provenanced) == 1
    assert capsys.readouterr().err
    assert sentinel.read_bytes() == b"keep" and snapshot(package) == before
@pytest.mark.parametrize(("entry", "word"), [
    ("whisper-small/model.bin", "model"), ("kws/tokens.txt", "model"),
    ("other/model.onnx", "model"), ("nvidia/cublas/lib/libcublas.so.12", "cuda"),
    ("libportaudio.so.2", "portaudio"), ("libstdc++.so.6", "host system")])
def test_public_command_refuses_forbidden_archive_inventory(
    tmp_path, capsys, entry, word, provenanced
):
    out = tmp_path / ".build-cache" / "out"
    assert run(out, make_artifact(tmp_path / "artifact", extra=(entry,)), provenanced) == 1
    assert word in capsys.readouterr().err.lower()
    assert not (out / MOD_ID).exists()
@pytest.mark.parametrize("source", ["/usr/lib/libstdc++.so.6",
                                    "/lib/x86_64-linux-gnu/libz.so.1",
                                    "/usr/lib/libportaudio.so.2"])
def test_public_command_refuses_host_system_library_sources(tmp_path, capsys, source, artifact):
    provenance = write_provenance(tmp_path / "prov.json", [{"dest": "lib.so", "source": source}])
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenance) == 1
    error = capsys.readouterr().err.lower()
    assert "host system" in error or "portaudio" in error
    assert not (out / MOD_ID).exists()
def test_release_requirements_and_readme_pin_and_document_the_builder():
    lines = [l.strip() for l in REQUIREMENTS.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    assert lines and all("==" in l for l in lines)
    assert "pyinstaller==6.22.3" in lines and "pyinstaller-hooks-contrib==2026.11" in lines
    text = README.read_text(encoding="utf-8")
    start = text.index("## Release package")
    section = text[start:text.index("\n## ", start + 1)]
    for token in ("build_release.py", "release-build-requirements.txt", "mod.json",
                  "wake-worker", "256 MiB", "GUI", "headless"):
        assert token in section
def test_public_command_allows_selected_host_libpython(tmp_path, artifact):
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    lib = f"/usr/lib/libpython{version}.so.1.0"
    provenance = write_provenance(tmp_path / "prov.json", [{"dest": f"libpython{version}.so.1.0", "source": lib}])
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenance) == 0
def test_glibc_floor_accepts_2_28_and_rejects_above_and_unknown(tmp_path, provenanced, fake_readelf):
    elf = tmp_path / "elf"
    elf.write_bytes(b"\x7fELF")
    release._verify_glibc(elf, provenanced, fake_readelf("ok", (
        "Version needs section:", "  Name: GLIBC_2.28  Flags: none  Version: 2")))
    above = fake_readelf("above", (
        "Version needs section:", "  Name: GLIBC_2.34  Flags: none  Version: 2"))
    with pytest.raises(release.BuildError, match="glibc requirement > 2.28"):
        release._verify_glibc(elf, provenanced, above)
    unknown = fake_readelf("unknown", (), returncode=1)
    with pytest.raises(release.BuildError, match="unknown glibc analysis"):
        release._verify_glibc(elf, provenanced, unknown)
def test_glibc_floor_rejects_missing_readelf(tmp_path, provenanced):
    with pytest.raises(release.BuildError, match="readelf"):
        release._verify_glibc(tmp_path / "elf", provenanced, str(tmp_path / "missing-readelf"))
DIAGNOSTIC = "engine configuration failed: whisper-small model is not usable"
def test_smoke_boot_accepts_missing_model_exit_with_no_stdout_and_diagnostic(fake_boot):
    executable = fake_boot("good", f"printf '%s\\n' '{DIAGNOSTIC} in /missing: model.bin: missing' >&2\nexit 4\n")
    release._smoke_boot(executable)
@pytest.mark.parametrize(("name", "body", "match"), [
    ("wrong-exit", f"printf '%s\\n' '{DIAGNOSTIC}' >&2\nexit 1\n", "exit 4"),
    ("stdout", f"printf '%s\\n' '{DIAGNOSTIC}' >&2\nprintf 'noise'\nexit 4\n", "stdout"),
    ("diagnostic", "printf 'unexpected\\n' >&2\nexit 4\n", "diagnostic"),
    ("traceback", f"printf '%s\\n' '{DIAGNOSTIC}' 'Traceback (most recent call last):' >&2\nexit 4\n",
     "diagnostic"),
])
def test_smoke_boot_rejects_unexpected_boot(fake_boot, name, body, match):
    with pytest.raises(release.BuildError, match=match):
        release._smoke_boot(fake_boot(name, body))
def test_smoke_boot_uses_fresh_cwd_controlled_tmpdir_and_bounded_timeout(tmp_path, monkeypatch):
    executable, seen = tmp_path / "wake-worker", {}
    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        assert Path(kwargs["cwd"]).is_dir() and list(Path(kwargs["cwd"]).iterdir()) == []
        return subprocess.CompletedProcess(command, 4, b"", f"{DIAGNOSTIC}\n".encode())
    monkeypatch.setattr(release.subprocess, "run", fake_run)
    release._smoke_boot(executable)
    assert seen["command"] == [str(executable)]
    assert seen["env"] == {"TMPDIR": str(Path(seen["cwd"]).resolve())}
    assert seen["stdin"] == subprocess.DEVNULL and seen["capture_output"] is True
    assert seen["timeout"] == 30 and seen["check"] is False
    assert not Path(seen["cwd"]).exists()
def test_smoke_boot_honors_configured_tmpdir_and_drops_ambient_env(tmp_path, monkeypatch):
    temp_root = tmp_path / "configured-tmp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    monkeypatch.setenv("HOME", str(tmp_path / "leaked-home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "leaked-xdg"))
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path / "leaked-models"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "leaked-hf"))
    monkeypatch.setattr(release.tempfile, "tempdir", None)
    executable, seen = tmp_path / "wake-worker", {}
    def fake_run(command, **kwargs):
        seen.update(command=command, **kwargs)
        cwd = Path(kwargs["cwd"])
        assert cwd.is_dir() and cwd.resolve().parent == temp_root.resolve() and list(cwd.iterdir()) == []
        return subprocess.CompletedProcess(command, 4, b"", f"{DIAGNOSTIC}\n".encode())
    monkeypatch.setattr(release.subprocess, "run", fake_run)
    release._smoke_boot(executable)
    assert seen["env"] == {"TMPDIR": str(Path(seen["cwd"]).resolve())}
    assert Path(seen["env"]["TMPDIR"]).is_absolute()
    assert Path(seen["env"]["TMPDIR"]).parent == temp_root.resolve()
    assert not Path(seen["cwd"]).exists()
def test_smoke_boot_rejects_timeout(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
    monkeypatch.setattr(release.subprocess, "run", timeout)
    with pytest.raises(release.BuildError, match="timed out"):
        release._smoke_boot(tmp_path / "wake-worker")
@pytest.fixture
def fake_build(tmp_path, monkeypatch):
    cache = tmp_path / ".build-cache" / "wake"
    monkeypatch.setattr(release, "CACHE_ROOT", cache)
    monkeypatch.setattr(release.shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(release, "_verify_glibc", lambda *args: None)
    def fake_run(command, env):
        if "PyInstaller" in command:
            dist = Path(command[command.index("--distpath") + 1])
            make_artifact(dist / release.ARTIFACT)
            write_provenance(Path(env["WAKE_RELEASE_PROVENANCE"]))
    monkeypatch.setattr(release, "_run", fake_run)
    return cache
def test_release_entry_source_serves_fetch_models_help_and_rejects_unknown(tmp_path):
    entry = tmp_path / "entry.py"
    entry.write_text(release.ENTRY_SOURCE, encoding="utf-8")
    def run(*args):
        return subprocess.run([sys.executable, str(entry), *args], cwd=str(tmp_path),
                              env={"PYTHONPATH": str(ROOT / "src")}, capture_output=True,
                              text=True, check=False)
    helped = run("fetch-models", "--help")
    assert helped.returncode == 0 and helped.stderr == ""
    assert "fetch-models" in helped.stdout and "--models-dir" in helped.stdout
    for token in ("modora-wake-word", "XDG_DATA_HOME", "fixed", "versions"):
        assert token in helped.stdout, token
    rejected = run("unknown")
    assert rejected.returncode == 2 and rejected.stdout == "" and rejected.stderr


@pytest.mark.parametrize("fail_smoke", [False, True])
def test_fresh_build_smokes_staged_executable_before_publish(
    tmp_path, monkeypatch, fake_build, fail_smoke
):
    out, seen = tmp_path / ".build-cache" / "out", {}
    def smoke(executable):
        seen["path"], seen["package_exists"] = executable, (out / MOD_ID).exists()
        assert executable.name == release.ARTIFACT and executable.read_bytes().startswith(b"\x7fELF")
        assert executable.parent != out / MOD_ID
        if fail_smoke:
            raise release.BuildError("smoke rejected")
    monkeypatch.setattr(release, "_smoke_boot", smoke)
    if fail_smoke:
        with pytest.raises(release.BuildError, match="smoke rejected"):
            release._build_and_package(out)
        assert not (out / MOD_ID).exists()
        assert not [p for p in out.iterdir() if p.name.startswith(f".{MOD_ID}.staging-")]
    else:
        package, _, _ = release._build_and_package(out)
        assert package == out / MOD_ID and (package / release.ARTIFACT).is_file()
    assert seen["path"].name == release.ARTIFACT and not seen["package_exists"]
