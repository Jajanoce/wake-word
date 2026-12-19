"""Public-command tests for the reproducible release package builder (Unit 2)."""
from __future__ import annotations
import hashlib, importlib.util, json, os, shutil, stat, struct, subprocess
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src/wake_worker/package"
RELEASE, REQUIREMENTS = PKG / "build_release.py", PKG / "release-build-requirements.txt"
TEMPLATE, README, MOD_ID = PKG / "manifest.template.json", ROOT / "README.md", "utsuwa.wake"
RELEASE_ARTIFACT = ROOT / ".build-cache" / "wake" / "release" / MOD_ID / "wake-worker"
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
    lib = "/usr/lib/libpython3.12.so.1.0"
    provenance = write_provenance(tmp_path / "prov.json", [{"dest": "libpython3.12.so.1.0", "source": lib}])
    out = tmp_path / ".build-cache" / "out"
    assert run(out, artifact, provenance) == 0
def test_glibc_floor_rejects_above_2_28_and_unknown_analysis(provenanced):
    for readelf in ("/bin/false", shutil.which("readelf")):
        with pytest.raises(release.BuildError, match="glibc"):
            release._verify_glibc(Path("/bin/true"), provenanced, readelf)
def test_model_free_boot_smoke_exits_4_with_no_stdout(tmp_path):
    if not RELEASE_ARTIFACT.is_file():
        pytest.skip("release artifact not built")
    cwd, tmp = tmp_path / ".build-cache" / "cwd", tmp_path / ".build-cache" / "tmp"
    cwd.mkdir(parents=True); tmp.mkdir()
    p = subprocess.run([str(RELEASE_ARTIFACT)], stdin=subprocess.DEVNULL, capture_output=True,
                       env={"TMPDIR": str(tmp)}, cwd=str(cwd), timeout=30, check=False)
    assert (p.returncode, p.stdout) == (4, b"")
    assert b"whisper-small" in p.stderr and b"Traceback" not in p.stderr
