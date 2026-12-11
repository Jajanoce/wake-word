"""Behavior tests for the developer-only test package (seam spec §11, A.3).

The package is a manifest v2 of `kind: "process"` plus one executable entry. The
entry must speak the seam with the host's launch environment: no PATH, no HOME,
no arguments, cwd = the data directory. The package is not distributable: the
interpreter path is baked in, which is the open decision D-W3.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import select
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

import synth
from wake_worker import models
from wake_worker import protocol as p
from wake_worker.settings import MODELS_DIR_DEFAULT

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
PACKAGE_SOURCE: Final = PROJECT_ROOT / "src" / "wake_worker" / "package"
TEMPLATE: Final = PACKAGE_SOURCE / "manifest.template.json"
README: Final = PROJECT_ROOT / "README.md"
BUILDER: Final = PACKAGE_SOURCE / "build_dev_package.py"
MOD_ID: Final = "utsuwa.wake"
CAPABILITIES: Final = ["audio.frames", "conversation.intent", "status.publish"]
TOKEN: Final = "0123456789abcdef0123456789abcdef"
TIMEOUT: Final = 30.0

MANIFEST_FIELDS: Final = {
    "schemaVersion",
    "kind",
    "id",
    "version",
    "hostApi",
    "entry",
    "platforms",
    "capabilities",
    "settings",
}
SETTINGS: Final[dict[str, dict[str, Any]]] = {
    "phrase": {"type": "string", "maxLength": 64, "default": "Makise"},
    "engine": {"type": "enum", "values": ["whisper", "kws"], "default": "whisper"},
    "whisper_model": {"type": "enum", "values": ["base", "small"], "default": "small"},
    "device": {"type": "enum", "values": ["auto", "cpu", "cuda"], "default": "auto"},
    "handoff": {"type": "boolean", "default": True},
    "dev_wav_path": {"type": "string", "maxLength": 2048, "default": ""},
    "models_dir": {"type": "string", "maxLength": 2048, "default": "models"},
}
SEMVER: Final = re.compile(r"^\d+\.\d+\.\d+$")
DIGEST: Final = re.compile(r"^[0-9a-f]{64}$")


def load_builder():
    spec = importlib.util.spec_from_file_location("build_dev_package", BUILDER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load_builder()


def load_template() -> dict[str, Any]:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def shape_problem(name: str, shape: dict[str, Any], default: Any) -> str | None:
    """Why `default` does not satisfy the v1 setting shape, or None (§11)."""
    kind = shape.get("type")
    if kind == "boolean":
        expected = {"type", "default"}
        ok = isinstance(default, bool)
    elif kind == "integer":
        expected = {"type", "min", "max", "default"}
        ok = isinstance(default, int) and not isinstance(default, bool)
    elif kind == "string":
        expected = {"type", "maxLength", "default"}
        ok = isinstance(default, str) and len(default) <= shape.get("maxLength", 0)
    elif kind == "enum":
        expected = {"type", "values", "default"}
        values = shape.get("values", [])
        ok = isinstance(default, str) and default in values and len(set(values)) == len(
            values
        )
    else:
        return f"{name}: unknown setting shape {kind!r}"
    if set(shape) != expected:
        return f"{name}: fields {sorted(shape)} != {sorted(expected)}"
    return None if ok else f"{name}: default {default!r} does not satisfy {shape!r}"


def walking_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*"))


# --- the template ---------------------------------------------------------


def test_the_template_is_the_frozen_manifest_v2_for_this_mod():
    manifest = load_template()

    assert set(manifest) == MANIFEST_FIELDS
    assert manifest["schemaVersion"] == 2
    assert manifest["kind"] == "process"
    assert manifest["id"] == MOD_ID
    assert SEMVER.match(manifest["version"])
    assert manifest["hostApi"] == {"min": "1.0.0", "max": "1.0.0"}
    assert manifest["entry"] == "run.sh"
    assert manifest["capabilities"] == CAPABILITIES

    platforms = manifest["platforms"]
    assert len(platforms) == 1
    row = platforms[0]
    assert set(row) == {"os", "arch", "digest"}
    assert row["os"] == "linux"
    assert row["arch"] in ("x86_64", "aarch64")
    assert DIGEST.match(row["digest"]), "the placeholder must still be 64 hex chars"


def test_the_template_declares_exactly_the_supported_settings():
    settings = load_template()["settings"]

    assert settings == SETTINGS
    assert settings["models_dir"]["default"] == MODELS_DIR_DEFAULT == "models"
    assert "energy" not in settings["engine"]["values"], "test-only, never advertised"
    for name, shape in settings.items():
        assert shape_problem(name, shape, shape["default"]) is None


def developer_package_section() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("## Developer test package")
    return text[start : text.index("\n## ", start + 1)]


def test_the_developer_package_section_documents_settings_and_models():
    section = developer_package_section()

    assert "launch-settings.json" in section
    assert "models_dir" in section and '"models"' in section
    assert "never downloads" in section
    assert "purge" in section.lower()


# --- the build ------------------------------------------------------------


def test_the_build_computes_the_entry_digest_and_keeps_every_field(tmp_path):
    package = builder.build(tmp_path / "out")
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    entry = package / "run.sh"

    digest = hashlib.sha256(entry.read_bytes()).hexdigest()
    assert manifest["platforms"] == [
        {"os": "linux", "arch": builder.host_arch(), "digest": digest}
    ]
    template = load_template()
    for field in MANIFEST_FIELDS - {"platforms"}:
        assert manifest[field] == template[field]

    mode = entry.lstat().st_mode
    assert stat.S_ISREG(mode), "the entry must be a regular file"
    assert mode & 0o111, "the entry must be executable"
    text = entry.read_text(encoding="utf-8")
    assert text == (
        "#!/bin/sh\n"
        "# Developer-only entry (ODD T8a): absolute paths of this machine.\n"
        "# The host launches it with an empty process environment; cwd = data dir.\n"
        "# -P keeps the data directory off sys.path, so a shadow wake_worker\n"
        "# module there is never imported.\n"
        f"PYTHONPATH={builder.shell_quote(str(PROJECT_ROOT / 'src'))} "
        f"exec {builder.shell_quote(sys.executable)} -P -m wake_worker\n"
    )


def test_the_package_holds_only_the_entry_and_the_manifest(tmp_path):
    package = builder.build(tmp_path / "out")
    files = walking_files(package)

    for path in files:
        assert not path.is_symlink(), f"{path} is a symlink; the host rejects them"
    names = {path.name for path in files}
    assert names == {"run.sh", "manifest.json"}, names
    assert all(path.is_file() for path in files)
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    assert (package / manifest["entry"]).is_file()
    assert stat.S_IMODE(package.stat().st_mode) == 0o700


def test_the_builder_refuses_an_output_root_outside_the_build_cache(tmp_path):
    outside = PROJECT_ROOT / "not-a-build-cache" / "package"

    code = builder.main(["--out", str(outside)])

    assert code == 1
    assert not outside.exists(), "a refused build must not create anything"


def test_the_builder_default_out_is_the_repository_cache():
    # D-1: the default is `<repo>/.build-cache/wake/package`, the same cache root
    # `wake_worker.models` uses. The builder is run directly, so the worker
    # package may not be importable there: its duplicated derivation is pinned
    # here, and the expected root comes from this file's own location. The
    # effective default follows WAKE_CACHE_ROOT, expanded as production does
    # (R3-001), so a `~`-prefixed root is not compared as a literal path.
    override = os.environ.get("WAKE_CACHE_ROOT")
    default = PROJECT_ROOT / ".build-cache" / "wake"

    assert builder.project_cache({}) == default
    assert builder.project_cache({}) == models.project_cache({})
    assert builder.project_cache({}).is_relative_to(PROJECT_ROOT)
    expected_out = (Path(override).expanduser() if override else default) / "package"
    assert builder.DEFAULT_OUT == expected_out
    assert (builder.project_cache({}) / "package").parts[-3:] == (
        ".build-cache",
        "wake",
        "package",
    )


def test_the_builder_refuses_an_output_root_in_the_tree_outside_the_cache():
    # The cache guard is not a formality: the repository root has no
    # `.build-cache` component, so a package built there is refused.
    outside = PROJECT_ROOT / "package-out"

    assert not outside.is_relative_to(PROJECT_ROOT / ".build-cache")
    with pytest.raises(builder.BuildError):
        builder.check_output_root(outside)
    assert builder.main(["--out", str(outside)]) == 1
    assert not outside.exists(), "a refused build must not create anything"


def test_the_builder_writes_nothing_outside_the_requested_package(tmp_path):
    out = tmp_path / "out"
    out.mkdir()

    package = builder.build(out)

    assert sorted(path.name for path in out.iterdir()) == [package.name]


# --- what a successful build tells the owner (W-U4) ------------------------

INSTALL_LINES: Final = ("manifest: ", "entry: ", "digest: ", "note: ")


def line_index(lines: list[str], prefix: str) -> int:
    return next(index for index, line in enumerate(lines) if line.startswith(prefix))


def test_a_build_prints_the_manifest_to_import_entry_and_digest(tmp_path, capsys):
    out = tmp_path / "out"

    assert builder.main(["--out", str(out)]) == 0

    stdout = capsys.readouterr().out.splitlines()
    package = (out / MOD_ID).resolve()
    manifest_path = package / "manifest.json"
    entry_path = package / "run.sh"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(entry_path.read_bytes()).hexdigest()

    assert stdout[0] == f"package: {package}"
    assert f"manifest: {manifest_path}" in stdout, "the path to import is missing"
    assert f"entry: {entry_path}" in stdout
    assert f"digest: {digest}" in stdout
    assert manifest["id"] == MOD_ID and manifest_path.is_file()
    assert (manifest["platforms"][0]["digest"]) == digest
    for value in (str(manifest_path), str(entry_path)):
        assert Path(value).is_absolute() and Path(value).is_file()
    order = [line_index(stdout, prefix) for prefix in ("package: ",) + INSTALL_LINES]
    assert order == sorted(order)
    assert stdout[-1].startswith("note: ")
    for phrase in (
        "this machine only",
        "absolute paths to this repository and its .venv",
        "rebuild and import it again as an update",
    ):
        assert phrase in stdout[-1], phrase


def test_a_build_keeps_the_developer_only_warning_on_stderr(tmp_path, capsys):
    assert builder.main(["--out", str(tmp_path / "out")]) == 0

    captured = capsys.readouterr()
    assert captured.err and captured.err.startswith("developer-only:")
    assert captured.out.splitlines()[-1].startswith("note: ")


def test_a_refused_build_prints_none_of_the_install_lines(tmp_path, capsys):
    out = tmp_path / "out"
    package = builder.build(out)
    (package / "notes.txt").write_bytes(b"developer notes")

    assert builder.main(["--out", str(out)]) == 1

    captured = capsys.readouterr()
    lines = captured.out.splitlines() + captured.err.splitlines()
    for prefix in ("package: ",) + INSTALL_LINES:
        assert not any(line.startswith(prefix) for line in lines), prefix
    assert "notes.txt" in captured.err


# --- no symlink is ever followed, and no half-written package is published --


def manifest_matches_its_entry(package: Path) -> bool:
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((package / "run.sh").read_bytes()).hexdigest()
    return [row["digest"] for row in manifest["platforms"]] == [digest]


def package_bytes(package: Path) -> dict[str, bytes]:
    return {
        path.name: path.read_bytes() for path in sorted(package.iterdir())
    }


def entry_state(path: Path) -> tuple[str, object]:
    """One comparable snapshot of a package entry: its bytes, target or children."""
    if path.is_symlink():
        return ("symlink", os.readlink(path))
    if path.is_dir():
        return ("directory", sorted(child.name for child in path.iterdir()))
    return ("file", path.read_bytes())


@pytest.mark.parametrize(
    "kind,name",
    [
        ("file", "notes.txt"),
        ("directory", "backup"),
        ("symlink", "backup"),
        ("symlink", "run.sh"),
        ("symlink", "manifest.json"),
    ],
    ids=["extra-file", "extra-directory", "extra-symlink", "entry-link", "manifest-link"],
)
def test_a_package_holding_an_unowned_entry_is_refused(
    tmp_path, capsys, kind, name
):
    """Only exactly the two regular files are rebuilt; anything else is kept."""
    out = tmp_path / "out"
    package = builder.build(out)
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_bytes(b"sentinel bytes")
    os.chmod(sentinel, 0o640)
    planted = package / name
    if kind == "file":
        planted.write_bytes(b"developer notes")
    elif kind == "directory":
        planted.mkdir()
        (planted / "note.md").write_text("keep me", encoding="utf-8")
    else:
        if planted.exists():
            planted.unlink()
        planted.symlink_to(sentinel)
    before = {path.name: entry_state(path) for path in package.iterdir()}

    code = builder.main(["--out", str(out)])

    assert code == 1
    assert name in capsys.readouterr().err
    assert {path.name: entry_state(path) for path in package.iterdir()} == before
    assert sentinel.read_bytes() == b"sentinel bytes", "a link target was written"
    assert stat.S_IMODE(sentinel.stat().st_mode) == 0o640
    assert sorted(path.name for path in out.iterdir()) == [package.name], (
        "a refused build left scratch behind"
    )


def test_a_symlinked_package_directory_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    original = elsewhere / "run.sh"
    original.write_bytes(b"original")
    (out / MOD_ID).symlink_to(elsewhere)

    code = builder.main(["--out", str(out)])

    assert code == 1
    assert "is a symlink" in capsys.readouterr().err
    assert original.read_bytes() == b"original"
    assert sorted(path.name for path in elsewhere.iterdir()) == ["run.sh"]


def test_an_interruption_between_the_two_writes_keeps_the_old_package(
    tmp_path, monkeypatch
):
    out = tmp_path / "out"
    package = builder.build(out)
    before = package_bytes(package)
    other_src = tmp_path / "other-src"
    (other_src / "wake_worker").mkdir(parents=True)
    write_file = builder._write_file

    def interrupted(directory, name, data, mode):
        if name == "manifest.json":
            raise OSError("simulated interruption between the two writes")
        return write_file(directory, name, data, mode)

    monkeypatch.setattr(builder, "_write_file", interrupted)

    with pytest.raises(OSError, match="simulated interruption"):
        builder.build(out, pythonpath=other_src)

    assert package_bytes(package) == before, "the previous package must stay intact"
    assert manifest_matches_its_entry(package)
    assert sorted(path.name for path in out.iterdir()) == [MOD_ID], (
        "staging left behind"
    )


@pytest.mark.parametrize("fail_at", [1, 2], ids=["aside", "publish"])
def test_an_interruption_during_publish_never_leaves_a_mismatched_package(
    tmp_path, monkeypatch, fail_at
):
    out = tmp_path / "out"
    package = builder.build(out)
    before = package_bytes(package)
    other_src = tmp_path / "other-src"
    (other_src / "wake_worker").mkdir(parents=True)
    rename = builder._rename
    calls: list[tuple[Path, Path]] = []

    def interrupted(source, target):
        calls.append((Path(source), Path(target)))
        if len(calls) == fail_at:
            raise OSError("simulated interruption during publish")
        return rename(source, target)

    monkeypatch.setattr(builder, "_rename", interrupted)

    with pytest.raises(OSError, match="simulated interruption"):
        builder.build(out, pythonpath=other_src)

    assert package.is_dir(), "the previous package is intact (never absent here)"
    assert package_bytes(package) == before, "a half-published package was accepted"
    assert manifest_matches_its_entry(package)
    assert sorted(path.name for path in out.iterdir()) == [MOD_ID], (
        "scratch left behind"
    )


def test_a_first_build_interrupted_during_publish_leaves_no_package(
    tmp_path, monkeypatch
):
    out = tmp_path / "out"

    def interrupted(source, target):
        raise OSError("simulated interruption during the first publish")

    monkeypatch.setattr(builder, "_rename", interrupted)

    with pytest.raises(OSError, match="simulated interruption"):
        builder.build(out)

    assert not (out / MOD_ID).exists(), "an incomplete package must not be published"
    assert sorted(path.name for path in out.iterdir()) == [], "staging left behind"


# --- the entry under the host's launch environment ------------------------


def write_settings(data_dir: Path, values: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "launch-settings.json").write_text(
        json.dumps({"schemaVersion": 1, "modId": MOD_ID, "values": values}),
        encoding="utf-8",
    )


def test_the_entry_completes_the_handshake_with_an_empty_environment(tmp_path):
    package = builder.build(tmp_path / "build")
    audio = tmp_path / "audio"
    audio.mkdir()
    wav = synth.write_wav(
        audio / "utterance.wav",
        np.concatenate([synth.silence(0.3), synth.speech_like(0.6), synth.silence(1.0)]),
    )
    data_dir = tmp_path / "data"
    write_settings(data_dir, {"engine": "energy", "dev_wav_path": str(wav)})

    process = subprocess.Popen(  # noqa: S603 - the entry path, no shell
        [str(package / "run.sh")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={},
        cwd=str(data_dir),
    )
    try:
        host = PipeHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=1))
        ready = host.read()
        assert ready["type"] == "ready"
        assert ready["mod_id"] == MOD_ID
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_lease_granted(lease=1, device="default"))
        assert host.read() == p.make_status(state="listening")
        wake = host.read()
        assert wake["type"] == "wake_detected" and wake["engine"] == "energy"

        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=TIMEOUT)
        stderr = process.stderr.read() if process.stderr is not None else b""
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    assert b"engine=energy" in stderr
    assert b"Traceback" not in stderr
    assert sorted(path.name for path in data_dir.iterdir()) == ["launch-settings.json"]


def test_the_entry_never_imports_a_shadow_module_from_the_data_directory(tmp_path):
    package = builder.build(tmp_path / "build")
    audio = tmp_path / "audio"
    audio.mkdir()
    wav = synth.write_wav(
        audio / "utterance.wav",
        np.concatenate([synth.silence(0.3), synth.speech_like(0.6), synth.silence(1.0)]),
    )
    data_dir = tmp_path / "data"
    write_settings(data_dir, {"engine": "energy", "dev_wav_path": str(wav)})
    marker = data_dir / "shadow-imported.txt"
    shadow = f"open({str(marker)!r}, 'w').write(__name__ + '\\n')\n"
    (data_dir / "wake_worker.py").write_text(shadow, encoding="utf-8")
    (data_dir / "wake_worker").mkdir()
    (data_dir / "wake_worker" / "__init__.py").write_text(shadow, encoding="utf-8")
    before = sorted(path.name for path in data_dir.iterdir())

    process = subprocess.Popen(  # noqa: S603 - the entry path, no shell
        [str(package / "run.sh")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={},
        cwd=str(data_dir),
    )
    try:
        host = PipeHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=1))
        ready = host.read()
        assert ready["type"] == "ready"
        assert host.read() == p.make_status(state="paused")
        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        stderr = process.stderr.read() if process.stderr is not None else b""
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    assert b"engine=energy" in stderr
    assert not marker.exists(), "the data directory was on sys.path"
    assert sorted(path.name for path in data_dir.iterdir()) == before


class PipeHost:
    """The host side of a real child process, using the real frame codec."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process
        self._decoder = p.FrameDecoder()
        self._pending: list[dict[str, Any]] = []
        self._out = process.stdout.fileno() if process.stdout is not None else -1

    def send(self, message: dict[str, Any]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(p.encode_frame(message))
        self._process.stdin.flush()

    def _fill(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not self._pending:
            remaining = deadline - time.monotonic()
            assert remaining > 0, "no frame before the timeout"
            if not select.select([self._out], [], [], remaining)[0]:
                continue
            chunk = os.read(self._out, 65536)
            assert chunk, "the child closed stdout before the expected frame"
            self._pending.extend(self._decoder.feed(chunk))

    def read(self, timeout: float = TIMEOUT) -> dict[str, Any]:
        self._fill(timeout)
        return self._pending.pop(0)

    def read_until_eof(self, timeout: float = TIMEOUT) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            assert remaining > 0, "the child kept stdout open"
            if not select.select([self._out], [], [], remaining)[0]:
                continue
            chunk = os.read(self._out, 65536)
            if not chunk:
                return list(self._pending)
            self._pending.extend(self._decoder.feed(chunk))
