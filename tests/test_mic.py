"""Behavior tests for the microphone source (S7, D-W1).

Nothing here loads PortAudio: `fake_sounddevice.install` puts a fake
`sounddevice` first on `sys.path`. The source's runtime-directory rule, its
device mapping, the lease-bound stream lifecycle and the worker's error mapping
are checked through the public interfaces only.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import fake_sounddevice
import wake_worker
from fake_host import FakeHost
from wake_worker.mic import MicUnavailable, MicrophoneSource, validated_runtime_dir
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE, SourceError
from wake_worker.worker import Worker, WorkerConfig

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = Path(wake_worker.__file__).resolve().parents[1]
JOIN_TIMEOUT = 5.0

DEVICES = [
    {"index": 0, "name": "USB Microphone", "max_input_channels": 1},
    {"index": 1, "name": "Built-in Audio Analog Stereo", "max_input_channels": 2},
    {"index": 2, "name": "USB Audio Input", "max_input_channels": 1},
    {"index": 3, "name": "HDMI Output", "max_input_channels": 0},
]


@pytest.fixture(autouse=True)
def _forget_the_fake_module():
    """Drop any fake `sounddevice` this test imported; never keep it for others."""
    before = sys.modules.get("sounddevice")
    yield
    if before is None:
        sys.modules.pop("sounddevice", None)
    else:
        sys.modules["sounddevice"] = before


@pytest.fixture()
def runtime_dir(tmp_path, monkeypatch):
    """An accepted private runtime directory, inherited through the environment."""
    path = tmp_path / "run-user"
    path.mkdir()
    path.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
    return path


def private_dir(parent: Path, name: str) -> Path:
    path = parent / name
    path.mkdir()
    path.chmod(0o700)
    return path


# --- the runtime-directory rule ------------------------------------------


def test_accepts_the_derived_uid_directory_and_prefers_an_inherited_one(tmp_path):
    derived = private_dir(tmp_path, str(os.getuid()))
    inherited = private_dir(tmp_path, "inherited")

    assert validated_runtime_dir({}, uid=os.getuid(), base=str(tmp_path)) == str(derived)
    assert (
        validated_runtime_dir(
            {"XDG_RUNTIME_DIR": str(inherited)},
            uid=os.getuid(),
            base=str(tmp_path),
        )
        == str(inherited)
    )


@pytest.mark.parametrize(
    ("kind", "rule"),
    [
        ("missing", "does not exist"),
        ("file", "is not a directory"),
        ("symlink", "is a symlink"),
        ("mode", "mode 0755, not 0700"),
        ("owner", "owned by uid"),
    ],
)
def test_rejects_every_bad_runtime_directory_with_the_failed_rule(tmp_path, kind, rule):
    uid = os.getuid()
    path = tmp_path / "runtime"
    if kind == "missing":
        pass
    elif kind == "file":
        path.write_text("not a directory", encoding="utf-8")
    elif kind == "symlink":
        real = private_dir(tmp_path, "real")
        path.symlink_to(real, target_is_directory=True)
    else:
        path.mkdir()
        path.chmod(0o700 if kind == "owner" else 0o755)
    if kind == "owner":
        uid += 1  # the directory is owned by the real uid, not the requested one

    with pytest.raises(MicUnavailable) as caught:
        validated_runtime_dir({"XDG_RUNTIME_DIR": str(path)}, uid=uid)

    message = str(caught.value)
    assert str(path) in message
    assert rule in message


def test_an_invalid_inherited_value_never_falls_back_to_the_derived_path(tmp_path):
    derived = private_dir(tmp_path, str(os.getuid()))  # would be valid
    bad = private_dir(tmp_path, "bad")
    bad.chmod(0o755)

    with pytest.raises(MicUnavailable, match="mode 0755, not 0700"):
        validated_runtime_dir(
            {"XDG_RUNTIME_DIR": str(bad)}, uid=os.getuid(), base=str(tmp_path)
        )
    assert derived.exists()


def test_mic_unavailable_is_a_source_error():
    assert issubclass(MicUnavailable, SourceError)


# --- opening, reading and closing ----------------------------------------


def test_building_the_source_imports_nothing_and_opens_nothing(tmp_path, monkeypatch):
    control = fake_sounddevice.install(monkeypatch, tmp_path)

    assert "sounddevice" not in sys.modules
    source = MicrophoneSource("default")

    assert source.is_open is False
    assert "sounddevice" not in sys.modules
    assert control.streams == []


def test_open_sets_the_runtime_dir_before_the_import_and_opens_one_stream(
    runtime_dir, tmp_path, monkeypatch
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.blocks = [np.full(BLOCK_SAMPLES, 0.25, dtype=np.float32)]
    source = MicrophoneSource("default")

    source.open()
    try:
        shim = sys.modules["sounddevice"]
        assert shim.__file__ == str(tmp_path / "sounddevice.py")
        assert shim.IMPORT_RUNTIME_DIR == str(runtime_dir)
        assert os.environ["XDG_RUNTIME_DIR"] == str(runtime_dir)
        assert len(control.streams) == 1
        stream = control.streams[0]
        assert stream.kwargs == {
            "device": None,
            "samplerate": SAMPLE_RATE,
            "channels": 1,
            "dtype": "float32",
            "blocksize": BLOCK_SAMPLES,
        }
        assert stream.started is True
        assert source.is_open is True

        block = source.read()
        assert block.shape == (BLOCK_SAMPLES,)
        assert block.dtype == np.float32
        assert np.all(block == np.float32(0.25))
        assert stream.reads == [BLOCK_SAMPLES]
    finally:
        source.close()


def test_one_stream_per_open_and_close_is_idempotent(tmp_path, monkeypatch, runtime_dir):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    events: list[str] = []
    control.events = events
    source = MicrophoneSource("default")

    source.open()
    first = control.streams[0]
    source.close()

    assert first.started is True
    assert first.stopped is True
    assert first.closed is True
    assert source.is_open is False
    assert events == ["stream.start", "stream.stop", "stream.close"]

    source.close()  # idempotent: no second stop or close
    assert events == ["stream.start", "stream.stop", "stream.close"]
    assert len(control.streams) == 1

    source.open()
    assert len(control.streams) == 2
    assert control.streams[1] is not first
    source.close()


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("", None),
        ("default", None),
        ("USB Microphone", 0),  # exact match wins over a substring collision
        ("usb microphone", 0),
        ("analog", 1),  # case-insensitive substring
        ("USB Audio Input", 2),
    ],
)
def test_the_lease_device_name_selects_a_portaudio_input(
    device, expected, tmp_path, monkeypatch, runtime_dir
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.devices = list(DEVICES)
    source = MicrophoneSource(device)

    source.open()
    try:
        assert control.streams[-1].kwargs["device"] == expected
    finally:
        source.close()

    if expected is None:
        assert control.queries == 0, "the default needs no device lookup"


@pytest.mark.parametrize(
    ("device", "rule"),
    [
        ("usb", "ambiguous"),
        ("audio", "ambiguous"),
        ("HDMI Output", "not found"),  # exists, but has no input channels
        ("webcam", "not found"),
    ],
)
def test_an_unusable_device_name_fails_without_opening_a_stream(
    device, rule, tmp_path, monkeypatch, runtime_dir
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.devices = list(DEVICES)
    source = MicrophoneSource(device)

    with pytest.raises(SourceError, match=rule) as caught:
        source.open()

    assert device in str(caught.value)
    assert source.is_open is False
    assert control.streams == []


def test_an_input_overflow_logs_one_line_and_keeps_going(
    runtime_dir, tmp_path, monkeypatch, caplog
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.blocks = [
        np.full(BLOCK_SAMPLES, 0.1, dtype=np.float32),
        np.full(BLOCK_SAMPLES, 0.2, dtype=np.float32),
    ]
    control.overflow_next = True
    source = MicrophoneSource("default")

    source.open()
    try:
        with caplog.at_level(logging.WARNING, logger="wake_worker.mic"):
            assert np.all(source.read() == np.float32(0.1))
        overflows = [record for record in caplog.records if "overflow" in record.getMessage()]
        assert len(overflows) == 1
        assert np.all(source.read() == np.float32(0.2))
    finally:
        source.close()


def test_a_portaudio_open_error_becomes_a_source_error(
    runtime_dir, tmp_path, monkeypatch
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.open_error = fake_sounddevice.PortAudioError("Error opening stream", -9996)
    source = MicrophoneSource("default")

    with pytest.raises(SourceError, match="Error opening stream"):
        source.open()

    assert source.is_open is False
    assert control.streams == []


def test_a_portaudio_read_error_becomes_a_source_error(
    runtime_dir, tmp_path, monkeypatch
):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.read_error = fake_sounddevice.PortAudioError("Device unavailable", -9985)
    source = MicrophoneSource("default")

    source.open()
    try:
        with pytest.raises(SourceError, match="Device unavailable"):
            source.read()
    finally:
        source.close()


# --- the worker's lease, pause, revoke and error paths -------------------


class QuietListener:
    """Never detects anything: these tests only exercise the audio source."""

    name = "quiet"

    def feed(self, block: np.ndarray, *, now: float):
        return None

    def reset(self) -> None:
        return None


class Rig:
    """A fake host driving the real worker with the real microphone source."""

    def __init__(self) -> None:
        self.host = FakeHost()
        self.run = None

    def start(self) -> None:
        worker = Worker(
            transport=self.host.worker_transport,
            config=WorkerConfig(),
            source_factory=MicrophoneSource,
            listener_factory=QuietListener,
        )
        self.run = self.host.run_worker(worker)

    def handshake(self) -> None:
        self.host.hello()
        assert self.host.expect("ready")["type"] == "ready"
        assert self.host.expect("status")["state"] == "paused"

    def listen(self, lease: int = 1) -> None:
        self.host.grant(lease)
        assert self.host.expect("status")["state"] == "listening"

    def stop(self) -> None:
        self.host.close()
        if self.run is not None:
            self.run.wait(JOIN_TIMEOUT)


@pytest.fixture()
def rig():
    created = Rig()
    yield created
    created.stop()


def test_pause_closes_the_stream_before_its_status(runtime_dir, tmp_path, monkeypatch, rig):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.events = rig.host.events
    rig.start()
    rig.handshake()
    rig.listen(3)
    stream = control.streams[0]

    rig.host.pause()
    assert rig.host.expect("status")["state"] == "paused"

    assert stream.stopped is True
    assert stream.closed is True
    close_at = rig.host.events.index("stream.close")
    statuses = [
        index for index, event in enumerate(rig.host.events) if event == "recv:status"
    ]
    assert close_at < statuses[-1]


def test_revoke_closes_the_stream_before_lease_released(runtime_dir, tmp_path, monkeypatch, rig):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.events = rig.host.events
    rig.start()
    rig.handshake()
    rig.listen(4)
    stream = control.streams[0]

    rig.host.revoke(4, reason="tts")
    assert rig.host.expect("lease_released")["lease"] == 4
    assert rig.host.expect("status")["state"] == "paused"

    assert stream.stopped is True and stream.closed is True
    closes = [index for index, event in enumerate(rig.host.events) if event == "stream.close"]
    assert closes[-1] < rig.host.events.index("recv:lease_released")


def test_an_invalid_runtime_dir_reports_E_AUDIO_DEVICE_and_the_worker_still_pings(
    tmp_path, monkeypatch, caplog, rig
):
    bad = tmp_path / "runtime"
    bad.mkdir()
    bad.chmod(0o755)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(bad))
    rig.start()
    rig.handshake()

    with caplog.at_level(logging.WARNING, logger="wake_worker.worker"):
        rig.host.grant(1)
        assert rig.host.expect("error")["code"] == "E_AUDIO_DEVICE"

    # The worker never left `paused`: an open failure holds no stream and no
    # status is repeated, exactly like the other audio failures (L6 rule 5).
    assert rig.host.events.count("recv:status") == 1

    assert str(bad) in caplog.text
    assert "0700" in caplog.text
    assert "sounddevice" not in sys.modules, "the runtime dir is validated first"

    rig.host.ping(9)
    assert rig.host.expect("pong")["nonce"] == 9
    rig.host.quit()
    assert rig.host.expect("status")["state"] == "stopped"
    assert rig.run.join(JOIN_TIMEOUT) == 0


def test_a_read_failure_reports_E_AUDIO_DEVICE_then_paused(runtime_dir, tmp_path, monkeypatch, rig):
    control = fake_sounddevice.install(monkeypatch, tmp_path)
    control.events = rig.host.events
    rig.start()
    rig.handshake()
    rig.listen(2)
    stream = control.streams[0]

    control.read_error = fake_sounddevice.PortAudioError("device lost", -1)
    assert rig.host.expect("error")["code"] == "E_AUDIO_DEVICE"
    assert rig.host.expect("status")["state"] == "paused"

    assert stream.stopped is True and stream.closed is True
    closes = [index for index, event in enumerate(rig.host.events) if event == "stream.close"]
    statuses = [
        index for index, event in enumerate(rig.host.events) if event == "recv:status"
    ]
    assert closes[-1] < statuses[-1]
    rig.host.ping(10)
    assert rig.host.expect("pong")["nonce"] == 10


# --- empty environment and static guards ---------------------------------

RUNNER = """\
import json
import sys

sys.path.insert(0, {tests!r})
sys.path.insert(0, {fake!r})
sys.path.insert(0, {src!r})

import fake_sounddevice

fake_sounddevice.CONTROL = fake_sounddevice.Control()
from wake_worker.mic import MicrophoneSource  # noqa: E402

source = MicrophoneSource("default")
source.open()
block = source.read()
source.close()
shim = sys.modules["sounddevice"]
print(
    json.dumps(
        {{
            "runtime": shim.IMPORT_RUNTIME_DIR,
            "file": shim.__file__,
            "size": int(block.size),
            "dtype": str(block.dtype),
            "is_open": source.is_open,
        }}
    )
)
"""


def test_an_empty_environment_derives_and_uses_the_runtime_dir(tmp_path):
    """`env={}` like the host: no XDG_RUNTIME_DIR, so the source derives it."""
    derived = Path("/run/user") / str(os.getuid())
    try:
        expected = validated_runtime_dir({})
    except MicUnavailable as exc:
        pytest.skip(f"this host has no private {derived}: {exc}")
    assert expected == str(derived)

    fake_dir = tmp_path / "fake"
    fake_dir.mkdir()
    (fake_dir / "sounddevice.py").write_text(
        fake_sounddevice.SHIM_SOURCE, encoding="utf-8"
    )
    runner = tmp_path / "runner.py"
    runner.write_text(
        RUNNER.format(tests=str(TESTS_DIR), fake=str(fake_dir), src=str(SRC_DIR)),
        encoding="utf-8",
    )

    result = subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-I", str(runner)],
        capture_output=True,
        env={},
        cwd=str(tmp_path),
        timeout=60,
    )

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    payload = json.loads(result.stdout)
    assert payload["runtime"] == str(derived)
    assert Path(payload["file"]).parent == fake_dir, "the fake module, not PortAudio"
    assert payload["size"] == BLOCK_SAMPLES
    assert payload["dtype"] == "float32"
    assert payload["is_open"] is False


def test_the_package_never_falls_back_to_the_system_pulse_socket():
    package = SRC_DIR / "wake_worker"
    offenders = [
        str(path)
        for path in package.rglob("*.py")
        if "/var/run/pulse" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_only_the_opt_in_hardware_test_imports_the_real_module():
    offenders = [
        path.name
        for path in TESTS_DIR.glob("test_*.py")
        if path.name != "test_mic_hardware.py"
        and any(
            line.strip().startswith("import sounddevice")
            for line in path.read_text(encoding="utf-8").splitlines()
        )
    ]
    assert offenders == []
