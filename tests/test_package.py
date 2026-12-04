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
from wake_worker import protocol as p

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
PACKAGE_SOURCE: Final = PROJECT_ROOT / "src" / "wake_worker" / "package"
TEMPLATE: Final = PACKAGE_SOURCE / "manifest.template.json"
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
    "models_dir": {"type": "string", "maxLength": 2048, "default": ""},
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
    assert "energy" not in settings["engine"]["values"], "test-only, never advertised"
    for name, shape in settings.items():
        assert shape_problem(name, shape, shape["default"]) is None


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
    assert text.startswith("#!/bin/sh\n")
    assert "PYTHONPATH=" in text and " exec " in text
    engine = text.split(" exec ", 1)[1].split(" -m wake_worker", 1)[0].strip("'")
    assert Path(engine).is_absolute()
    assert "PATH=" not in text.split("PYTHONPATH=", 1)[1].split("exec", 1)[0]
    assert "env " not in text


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


def test_the_builder_writes_nothing_outside_the_requested_package(tmp_path):
    out = tmp_path / "out"
    out.mkdir()

    package = builder.build(out)

    assert sorted(path.name for path in out.iterdir()) == [package.name]


# --- the entry under the host's launch environment ------------------------


def write_settings(data_dir: Path, values: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "settings.json").write_text(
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
    assert sorted(path.name for path in data_dir.iterdir()) == ["settings.json"]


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
