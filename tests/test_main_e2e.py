"""End-to-end test of `python -m wake_worker` over real pipes (S6/S7/S8).

The child is a separate process speaking the seam on stdout; the WAV file is the
developer-only audio setting. The test drives it with the real frame codec and
checks that stdout carried protocol frames only, that stderr carried the logs,
and that the configured phrase reached the worker.
"""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

import synth
import speech
import wake_worker
from wake_worker import models
from wake_worker import protocol as p
from wake_worker.core.matcher import normalize
from wake_worker.sources import WavFileSource

SRC_DIR: Final = Path(wake_worker.__file__).resolve().parents[1]
TIMEOUT: Final = 15.0
TOKEN: Final = "0123456789abcdef0123456789abcdef"
"""The seam token shape: 128 bits as 32 lowercase hex characters."""
MOD_ID: Final = "modora.wake"
"""The manifest v2 id the worker reports in `ready`."""


def clean_environment() -> dict[str, str]:
    """The parent environment minus `WAKE_*`, so a child starts from the defaults."""
    return {
        key: value for key, value in os.environ.items() if not key.startswith("WAKE_")
    }


class ChildHost:
    """A minimal host on the child's real stdout/stdin pipes."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process
        self._decoder = p.FrameDecoder()
        self._pending: list[dict[str, Any]] = []
        self._out = process.stdout.fileno() if process.stdout is not None else -1
        self.raw = bytearray()

    def send(self, message: dict[str, Any]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(p.encode_frame(message))
        self._process.stdin.flush()

    def _fill(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while not self._pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    f"no frame within {timeout}s; raw stdout so far: {bytes(self.raw)!r}"
                )
            if not select.select([self._out], [], [], remaining)[0]:
                continue
            chunk = os.read(self._out, 65536)
            if not chunk:
                raise AssertionError(f"the child closed stdout; raw: {bytes(self.raw)!r}")
            self.raw += chunk
            self._pending.extend(self._decoder.feed(chunk))

    def read(self, timeout: float = TIMEOUT) -> dict[str, Any]:
        self._fill(timeout)
        return self._pending.pop(0)

    def read_until_eof(self, timeout: float = TIMEOUT) -> list[dict[str, Any]]:
        """Drain stdout to end of file and return any frames decoded on the way."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("the child kept stdout open")
            if not select.select([self._out], [], [], remaining)[0]:
                continue
            chunk = os.read(self._out, 65536)
            if not chunk:
                return list(self._pending)
            self.raw += chunk
            self._pending.extend(self._decoder.feed(chunk))


def test_the_environment_sets_the_phrase_and_the_audio_setting():
    from wake_worker.__main__ import config_from_environment, make_source_factory
    from wake_worker.mic import MicrophoneSource

    assert config_from_environment({}).phrase == "Makise"
    assert config_from_environment({"WAKE_PHRASE": "despierta"}).phrase == "despierta"
    assert config_from_environment({"WAKE_PHRASE": ""}).phrase == "Makise"

    # Without a dev WAV the lease's device selects the microphone source; the
    # object only opens the stream when the worker holds a lease.
    microphone = make_source_factory(None)("usb")
    assert isinstance(microphone, MicrophoneSource)
    assert microphone.is_open is False
    developer = make_source_factory("audio/dev.wav")("default")
    assert isinstance(developer, WavFileSource)

    # T7: the handoff is on by default and the environment can turn it off.
    assert config_from_environment({}).handoff_enabled is True
    assert config_from_environment({"WAKE_HANDOFF": "off"}).handoff_enabled is False


def test_python_m_wake_worker_speaks_the_seam_over_real_pipes(tmp_path):
    wav = synth.write_wav(
        tmp_path / "utterance.wav",
        np.concatenate(
            [synth.silence(0.3), synth.speech_like(0.6), synth.silence(1.0)]
        ),
    )
    env = {
        **clean_environment(),
        "PYTHONPATH": str(SRC_DIR),
        "WAKE_ENGINE": "energy",
        "WAKE_DEV_WAV": str(wav),
        "WAKE_PHRASE": "despierta",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "wake_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(SRC_DIR.parent),
    )
    stderr = b""
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=11))
        assert host.read() == {
            "type": "ready",
            "protocol": p.PROTOCOL_VERSION,
            "mod_id": MOD_ID,
            "generation": 11,
            "session_token": TOKEN,
            "capabilities": ["audio.frames", "conversation.intent", "status.publish"],
        }
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_lease_granted(lease=1, device="default"))
        assert host.read() == p.make_status(state="listening")

        wake = host.read()
        assert wake["type"] == "wake_detected"
        assert wake["lease"] == 1
        assert wake["engine"] == "energy"
        assert 0.0 <= wake["score"] <= 1.0
        assert isinstance(wake["ts_ms"], int) and not isinstance(wake["ts_ms"], bool)
        assert wake["ts_ms"] >= 0

        host.send(p.make_ping(nonce=4))
        assert host.read() == p.make_pong(nonce=4)

        host.send(p.make_lease_revoked(lease=1, reason="user"))
        assert host.read() == p.make_lease_released(lease=1)
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")

        assert host.read_until_eof() == [], "the child sent frames after `stopped`"
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=TIMEOUT)

    assert process.stderr is not None
    stderr = process.stderr.read()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()

    # Every byte the child wrote to stdout decoded as a valid frame, in order.
    decoded = p.FrameDecoder().feed(bytes(host.raw))
    assert [message["type"] for message in decoded] == [
        "ready",
        "status",
        "status",
        "wake_detected",
        "pong",
        "lease_released",
        "status",
        "status",
    ]
    for message in decoded:
        assert not isinstance(p.parse_mod_message(message), p.UnknownMessage)

    # stderr carried the logs, including the configured phrase (S6).
    assert b"despierta" in stderr
    assert b"wake_worker" in stderr
    assert b'"type"' not in stderr


# --- launch failures ------------------------------------------------------


def run_launch_failure(tmp_path, **settings) -> subprocess.CompletedProcess[bytes]:
    """Run the worker with no host and return its finished process."""
    env = {
        **clean_environment(),
        "PYTHONPATH": str(SRC_DIR),
        "WAKE_MODELS_DIR": str(tmp_path),
        **settings,
    }
    return subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-m", "wake_worker"],
        input=b"",
        capture_output=True,
        env=env,
        cwd=str(SRC_DIR.parent),
        timeout=TIMEOUT * 4,
    )


def test_a_missing_default_model_exits_4_before_any_protocol_byte(tmp_path):
    process = run_launch_failure(tmp_path)  # no WAKE_* setting: the defaults

    assert process.returncode == 4, process.stderr.decode(errors="replace")
    assert process.stdout == b"", "a worker that cannot listen must not write stdout"
    assert b"whisper-small" in process.stderr
    assert b"fetch_models" in process.stderr


def test_a_bad_engine_setting_exits_4_before_any_protocol_byte(tmp_path):
    process = run_launch_failure(tmp_path, WAKE_ENGINE="stub")

    assert process.returncode == 4
    assert process.stdout == b""
    assert b"WAKE_ENGINE" in process.stderr
    assert b"stub" in process.stderr


def test_a_bad_handoff_setting_exits_4_before_any_protocol_byte(tmp_path):
    process = run_launch_failure(tmp_path, WAKE_HANDOFF="maybe")

    assert process.returncode == 4
    assert process.stdout == b""
    assert b"WAKE_HANDOFF" in process.stderr
    assert b"maybe" in process.stderr


# --- real wake plus Whisper capture ---------------------------------------

KWS_PROBLEMS = models.verify(models.KWS)
BASE_PROBLEMS = models.verify(models.WHISPER_BASE)
SMALL_PROBLEMS = models.verify(models.WHISPER_SMALL)
SPEECH_REASON = speech.unavailable_reason()
STANDALONE_MODELS: Final = models.PROJECT_CACHE / "models"
"""The pre-8d1b457 root a standalone launch falls back to (R4-001)."""
STANDALONE_PROBLEMS = models.verify(models.WHISPER_SMALL, STANDALONE_MODELS)


def drive_wake_then_capture(
    tmp_path: Path, *, name: str, settings: dict[str, str], engine: str, startup: bytes
) -> None:
    """One real wake and one capture; checks the seam frames and the startup log.

    Two utterances separated by silence: the WAV is replayed faster than real
    time. The detector consumes the first utterance and the silence after it;
    `capture` then reads the second utterance from where the stream stopped.
    """
    samples = np.concatenate(
        [
            synth.silence(0.3),
            speech.utterance("hola, Makise, ¿me escuchas?"),
            synth.silence(4.0),
            speech.utterance("abre la ventana por favor"),
            synth.silence(1.5),
        ]
    )
    wav = synth.write_wav(tmp_path / name, samples)
    env = {
        **clean_environment(),
        "PYTHONPATH": str(SRC_DIR),
        "WAKE_DEV_WAV": str(wav),
        # This flow exercises the recording path (a second utterance after the
        # wake); the one-segment handoff has its own test below.
        "WAKE_HANDOFF": "off",
        **settings,
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "wake_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(SRC_DIR.parent),
    )
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=5))
        ready = host.read()
        assert ready["type"] == "ready"
        assert ready["mod_id"] == MOD_ID
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_lease_granted(lease=1, device="default"))
        assert host.read() == p.make_status(state="listening")

        wake = host.read()
        assert wake["type"] == "wake_detected"
        assert wake["engine"] == engine
        assert wake["lease"] == 1
        assert 0.0 <= wake["score"] <= 1.0

        host.send(p.make_capture())
        assert host.read() == p.make_status(state="capturing")
        transcript = host.read()
        assert transcript["type"] == "propose_transcript"
        assert transcript["lease"] == 1
        print(f"capture transcript: {transcript['text']!r}")
        assert "abre" in normalize(transcript["text"]), transcript
        assert "ventana" in normalize(transcript["text"]), transcript
        assert 0.0 <= transcript["confidence"] <= 1.0
        assert host.read() == p.make_status(state="listening")

        host.send(p.make_lease_revoked(lease=1, reason="user"))
        assert host.read() == p.make_lease_released(lease=1)
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=TIMEOUT)

    assert process.stderr is not None
    stderr = process.stderr.read()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()

    assert startup in stderr
    assert b'"type"' not in stderr


@pytest.mark.skipif(bool(SMALL_PROBLEMS), reason="; ".join(SMALL_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_the_defaults_hand_off_a_one_segment_wake_and_instruction(tmp_path):
    # One breath: the whole utterance is the VAD segment the detector judges, so
    # the instruction is already in the audio and capture must reuse it instead
    # of recording the silence that follows. No WAKE_* override: the documented
    # defaults (whisper/small/auto, handoff on) are what run.
    samples = np.concatenate(
        [
            synth.silence(0.4),
            speech.utterance("Makise, abre la ventana por favor."),
            synth.silence(2.0),
        ]
    )
    wav = synth.write_wav(tmp_path / "one-breath.wav", samples)
    env = {
        **clean_environment(),
        "PYTHONPATH": str(SRC_DIR),
        "WAKE_DEV_WAV": str(wav),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "wake_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(SRC_DIR.parent),
    )
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=5))
        ready = host.read()
        assert ready["type"] == "ready"
        assert ready["mod_id"] == MOD_ID
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_lease_granted(lease=1, device="default"))
        assert host.read() == p.make_status(state="listening")

        wake = host.read()
        assert wake["type"] == "wake_detected"
        assert wake["lease"] == 1

        host.send(p.make_capture())
        assert host.read() == p.make_status(state="capturing")
        transcript = host.read()
        assert transcript["type"] == "propose_transcript"
        assert transcript["lease"] == 1
        words = normalize(transcript["text"])
        print(f"handoff transcript: {transcript['text']!r}")
        assert "abre" in words, transcript
        assert "ventana" in words, transcript
        assert "makise" not in words, "the wake phrase must be stripped"
        assert 0.0 <= transcript["confidence"] <= 1.0
        assert host.read() == p.make_status(state="listening")

        host.send(p.make_lease_revoked(lease=1, reason="user"))
        assert host.read() == p.make_lease_released(lease=1)
        assert host.read() == p.make_status(state="paused")

        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=TIMEOUT)

    assert process.stderr is not None
    stderr = process.stderr.read()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()

    assert b"engine=whisper models=whisper-small" in stderr
    assert b'"type"' not in stderr


@pytest.mark.skipif(bool(SMALL_PROBLEMS), reason="; ".join(SMALL_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_the_documented_defaults_wake_with_whisper_small(tmp_path):
    drive_wake_then_capture(
        tmp_path,
        name="default-wake-capture.wav",
        settings={},  # no WAKE_* override: whisper / small / auto from the docs
        engine="whisper",
        startup=b"engine=whisper models=whisper-small",
    )


@pytest.mark.skipif(bool(KWS_PROBLEMS), reason="; ".join(KWS_PROBLEMS))
@pytest.mark.skipif(bool(BASE_PROBLEMS), reason="; ".join(BASE_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_the_kws_opt_in_wake_then_capture_transcribes_with_whisper(tmp_path):
    drive_wake_then_capture(
        tmp_path,
        name="wake-capture.wav",
        settings={"WAKE_ENGINE": "kws", "WAKE_WHISPER_MODEL": "base"},
        engine="kws",
        startup=b"engine=kws models=kws,whisper-base",
    )


# --- an empty environment: the host's launch (I3a/A.3) --------------------

EMPTY_ENV: Final[dict[str, str]] = {}
"""`env={}`: exactly the host's launch environment (A.3) -- no PATH and no HOME."""

SETTINGS: Final = "launch-settings.json"
"""The host's delivery file name in the cwd; its own settings.json is ignored."""


def empty_environment_command(*, pw_dir: Path | None = None) -> list[str]:
    """`python -m wake_worker` with no environment variable at all.

    `-I` also ignores every PYTHON* variable and the user site, so this run
    proves the worker needs none of them. The module path is inserted by a `-c`
    bootstrap instead of PYTHONPATH; argv is never read by the worker. `pw_dir`
    optionally stubs the child's POSIX passwd lookup.
    """
    setup = ""
    if pw_dir is not None:
        setup = (
            "import pwd, types\n"
            f"pwd.getpwuid = lambda uid: types.SimpleNamespace(pw_dir={str(pw_dir)!r})\n"
        )
    bootstrap = (
        f"{setup}import runpy, sys; "
        f"sys.path.insert(0, {str(SRC_DIR)!r}); "
        "runpy.run_module('wake_worker', run_name='__main__')"
    )
    return [sys.executable, "-I", "-c", bootstrap]


def write_settings(data_dir: Path, values: dict[str, Any], **envelope: Any) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "schemaVersion": 1,
        "modId": MOD_ID,
        "values": values,
        **envelope,
    }
    path = data_dir / SETTINGS
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def spawn_without_environment(data_dir: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(  # noqa: S603 - fixed interpreter, no shell
        empty_environment_command(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=EMPTY_ENV,
        cwd=str(data_dir),
    )


def finish(process: subprocess.Popen[bytes]) -> bytes:
    """Kill a stuck child, then collect its stderr."""
    if process.poll() is None:
        process.kill()
    process.wait(timeout=TIMEOUT)
    stderr = process.stderr.read() if process.stderr is not None else b""
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()
    return stderr


def run_without_environment(
    data_dir: Path, *, pw_dir: Path | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        empty_environment_command(pw_dir=pw_dir),
        input=b"",
        capture_output=True,
        env=EMPTY_ENV,
        cwd=str(data_dir),
        timeout=TIMEOUT * 4,
    )


def drive_ready_wake_quit(host: ChildHost, *, engine: str) -> dict[str, Any]:
    """The seam path every empty-environment run must reach, from the file only."""
    host.send(p.make_hello(session_token=TOKEN, generation=3))
    ready = host.read()
    assert ready["type"] == "ready"
    assert ready["mod_id"] == MOD_ID
    assert host.read() == p.make_status(state="paused")

    host.send(p.make_lease_granted(lease=1, device="default"))
    assert host.read() == p.make_status(state="listening")

    wake = host.read()
    assert wake["type"] == "wake_detected"
    assert wake["engine"] == engine
    assert wake["lease"] == 1

    host.send(p.make_lease_revoked(lease=1, reason="user"))
    assert host.read() == p.make_lease_released(lease=1)
    assert host.read() == p.make_status(state="paused")

    host.send(p.make_quit())
    assert host.read() == p.make_status(state="stopped")
    return wake


def test_the_settings_file_alone_starts_and_wakes_with_an_empty_environment(tmp_path):
    audio = tmp_path / "audio"
    audio.mkdir()
    wav = synth.write_wav(
        audio / "utterance.wav",
        np.concatenate([synth.silence(0.3), synth.speech_like(0.6), synth.silence(1.0)]),
    )
    data_dir = tmp_path / "data"
    write_settings(
        data_dir,
        {"engine": "energy", "phrase": "despierta", "dev_wav_path": str(wav)},
    )
    before = sorted(path.name for path in data_dir.iterdir())

    process = spawn_without_environment(data_dir)
    try:
        host = ChildHost(process)
        drive_ready_wake_quit(host, engine="energy")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT) == 0
    finally:
        stderr = finish(process)

    assert b"engine=energy" in stderr, "energy can only come from the settings file"
    assert b"despierta" in stderr
    assert b"settings:" in stderr
    assert b"loaded" in stderr
    assert b"Traceback" not in stderr
    assert b'"type"' not in stderr
    assert sorted(path.name for path in data_dir.iterdir()) == before, (
        "the worker must not write to its cwd"
    )


@pytest.mark.skipif(bool(SMALL_PROBLEMS), reason="; ".join(SMALL_PROBLEMS))
@pytest.mark.skipif(SPEECH_REASON is not None, reason=SPEECH_REASON or "")
def test_the_settings_file_alone_runs_whisper_small_with_an_empty_environment(tmp_path):
    wav = synth.write_wav(
        tmp_path / "one-breath.wav",
        np.concatenate(
            [
                synth.silence(0.4),
                speech.utterance("Makise, abre la ventana por favor."),
                synth.silence(2.0),
            ]
        ),
    )
    data_dir = tmp_path / "data"
    write_settings(
        data_dir,
        {
            "whisper_model": "small",
            "models_dir": str(models.resolve_root()),
            "dev_wav_path": str(wav),
        },
    )
    before = sorted(path.name for path in data_dir.iterdir())

    process = spawn_without_environment(data_dir)
    try:
        host = ChildHost(process)
        drive_ready_wake_quit(host, engine="whisper")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT * 2) == 0
    finally:
        stderr = finish(process)

    assert b"engine=whisper models=whisper-small" in stderr
    assert b"settings:" in stderr and b"loaded" in stderr
    assert b"Traceback" not in stderr
    assert sorted(path.name for path in data_dir.iterdir()) == before


@pytest.mark.skipif(bool(STANDALONE_PROBLEMS), reason="; ".join(STANDALONE_PROBLEMS))
def test_a_settings_less_launch_still_finds_the_standalone_cache_models(tmp_path):
    """R4-001: a standalone launch with no cwd `models` still reaches `ready`.

    No settings file and no `models` directory: the root is the project cache.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    assert models.resolve_root(environ={}, cwd=data_dir) == STANDALONE_MODELS

    process = spawn_without_environment(data_dir)
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=1))
        ready = host.read()
        assert ready["type"] == "ready"
        assert host.read() == p.make_status(state="paused")
        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert process.wait(timeout=TIMEOUT * 2) == 0
    finally:
        stderr = finish(process)

    assert b"settings:" in stderr and b"not found" in stderr
    assert b"engine=whisper models=whisper-small" in stderr
    assert b"Traceback" not in stderr


def test_a_missing_model_setting_fails_closed_with_an_empty_environment(tmp_path):
    data_dir = tmp_path / "data"
    empty_models = tmp_path / "empty-models"
    empty_models.mkdir()
    write_settings(data_dir, {"models_dir": str(empty_models)})

    process = run_without_environment(data_dir)

    assert process.returncode == 4, process.stderr.decode(errors="replace")
    assert process.stdout == b"", "a worker that cannot listen must not write stdout"
    assert b"settings:" in process.stderr and b"loaded" in process.stderr
    assert str(empty_models / "whisper-small").encode() in process.stderr
    assert b"Traceback" not in process.stderr


@pytest.mark.parametrize("existing_models", [False, True], ids=["absent", "present"])
def test_a_valid_settings_file_without_models_dir_uses_the_cwd_models_root(
    tmp_path, existing_models
):
    """A valid file tries `<cwd>/models` first; passwd is mocked to an isolated temp home."""
    data_dir = tmp_path / "data"
    write_settings(data_dir, {})
    if existing_models:
        (data_dir / "models").mkdir()
        (data_dir / "models" / "stale.bin").write_bytes(b"not a model")
    pw_home = tmp_path / "pw-home"

    process = run_without_environment(data_dir, pw_dir=pw_home)

    assert process.returncode == 4, process.stderr.decode(errors="replace")
    assert process.stdout == b"", "a worker that cannot listen must not write stdout"
    assert b"settings:" in process.stderr and b"loaded" in process.stderr
    assert str(data_dir / "models" / "whisper-small").encode() in process.stderr
    fallback = pw_home / ".local" / "share" / "modora-wake-word" / "models"
    assert str(fallback / "whisper-small").encode() in process.stderr
    assert b"Traceback" not in process.stderr


@pytest.mark.skipif(bool(STANDALONE_PROBLEMS), reason="; ".join(STANDALONE_PROBLEMS))
def test_an_invalid_settings_file_falls_back_to_the_standalone_cache(tmp_path):
    """An invalid file is the standalone mode: the cwd models dir is ignored."""
    data_dir = tmp_path / "data"
    (data_dir / "models").mkdir(parents=True)
    (data_dir / SETTINGS).write_text('{"schemaVersion": 9}', encoding="utf-8")

    process = spawn_without_environment(data_dir)
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=1))
        assert host.read()["type"] == "ready"
        assert host.read() == p.make_status(state="paused")
        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT * 2) == 0
    finally:
        stderr = finish(process)

    assert b"settings:" in stderr and b"invalid" in stderr
    assert b"engine=whisper models=whisper-small" in stderr
    assert b"Traceback" not in stderr


@pytest.mark.skipif(bool(STANDALONE_PROBLEMS), reason="; ".join(STANDALONE_PROBLEMS))
def test_a_missing_settings_file_ignores_an_unrelated_cwd_models_directory(tmp_path):
    """No file is the standalone mode: an existing `<cwd>/models` is not the root."""
    data_dir = tmp_path / "data"
    (data_dir / "models").mkdir(parents=True)
    (data_dir / "models" / "stale.bin").write_bytes(b"not a model")

    process = spawn_without_environment(data_dir)
    try:
        host = ChildHost(process)
        host.send(p.make_hello(session_token=TOKEN, generation=1))
        assert host.read()["type"] == "ready"
        assert host.read() == p.make_status(state="paused")
        host.send(p.make_quit())
        assert host.read() == p.make_status(state="stopped")
        assert host.read_until_eof() == []
        assert process.wait(timeout=TIMEOUT * 2) == 0
    finally:
        stderr = finish(process)

    assert b"settings:" in stderr and b"not found" in stderr
    assert b"engine=whisper models=whisper-small" in stderr
    assert b"Traceback" not in stderr
