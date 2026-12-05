"""A fake `sounddevice` for the microphone tests (S7, D-W1).

No automated test loads PortAudio. `install()` writes a `sounddevice.py` shim
into a temporary directory and puts that directory first on `sys.path`, so the
source's lazy `import sounddevice` picks the fake. The shim records
`os.environ["XDG_RUNTIME_DIR"]` while it is imported, which proves the source set
the variable before importing the module. `Control` is the script the test
writes: devices, blocks, errors and an event log shared with the fake host.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import pytest

IDLE_READ_S: Final = 0.02
"""How long an idle read waits before it returns silence, like a quiet room."""
MISSING_CONTROL: Final = "fake sounddevice installed without a Control"
SHIM_SOURCE: Final = '''"""Written by tests/fake_sounddevice.py: the fake import target."""
import os

IMPORT_RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR")

from fake_sounddevice import InputStream, PortAudioError, query_devices
'''


class PortAudioError(Exception):
    """The real exception's shape: `PortAudioError(message, PaErrorCode)`."""


@dataclass
class Control:
    """Everything the fake reports and the knobs a test can turn."""

    devices: list[dict[str, object]] = field(
        default_factory=lambda: [
            {
                "index": 0,
                "name": "default input",
                "max_input_channels": 2,
                "max_output_channels": 0,
            }
        ]
    )
    blocks: list[np.ndarray] = field(default_factory=list)
    overflow_next: bool = False
    """The next read reports an input overflow and keeps going."""
    open_error: Exception | None = None
    read_error: Exception | None = None
    events: list[str] | None = None
    streams: list["FakeStream"] = field(default_factory=list)
    queries: int = 0

    def record(self, event: str) -> None:
        if self.events is not None:
            self.events.append(event)

    def next_block(self, frames: int) -> np.ndarray:
        """One scripted block, else silence after a short wait."""
        if self.blocks:
            block = np.asarray(self.blocks.pop(0), dtype=np.float32).reshape(-1)
            if block.size >= frames:
                return block[:frames]
            padded = np.zeros(frames, dtype=np.float32)
            padded[: block.size] = block
            return padded
        time.sleep(IDLE_READ_S)
        return np.zeros(frames, dtype=np.float32)


CONTROL: Control | None = None
"""The script the shim's classes consult; `install()` replaces it per test."""


def _control() -> Control:
    if CONTROL is None:
        raise RuntimeError(MISSING_CONTROL)
    return CONTROL


def query_devices(*args: object, **kwargs: object) -> list[dict[str, object]]:
    control = _control()
    control.queries += 1
    return list(control.devices)


class FakeStream:
    """One PortAudio stream: records the open arguments and the lifecycle."""

    def __init__(
        self,
        *,
        device: object = None,
        samplerate: object = None,
        channels: object = None,
        dtype: object = None,
        blocksize: object = None,
        **kwargs: object,
    ) -> None:
        self.kwargs: dict[str, object] = {
            "device": device,
            "samplerate": samplerate,
            "channels": channels,
            "dtype": dtype,
            "blocksize": blocksize,
            **kwargs,
        }
        self.started = False
        self.stopped = False
        self.closed = False
        self.reads: list[int] = []
        _control().streams.append(self)

    def start(self) -> None:
        self.started = True
        _control().record("stream.start")

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        _control().record("stream.stop")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        _control().record("stream.close")

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        if not self.started or self.closed:
            raise PortAudioError("Stream is stopped", -9970)
        self.reads.append(frames)
        control = _control()
        if control.read_error is not None:
            error, control.read_error = control.read_error, None
            raise error
        overflowed = control.overflow_next
        control.overflow_next = False
        return control.next_block(frames).reshape(-1, 1), overflowed


class InputStream(FakeStream):
    """The input stream the source opens; an `open_error` fails construction."""

    def __init__(self, **kwargs: object) -> None:
        error = _control().open_error
        if error is not None:
            raise error
        super().__init__(**kwargs)


def install(monkeypatch: pytest.MonkeyPatch, directory: Path | str) -> Control:
    """Put the fake `sounddevice` first on `sys.path`; return its `Control`."""
    global CONTROL
    CONTROL = Control()
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    root = Path(directory)
    (root / "sounddevice.py").write_text(SHIM_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(root))
    return CONTROL
