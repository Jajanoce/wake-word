"""A fake `sounddevice` for the microphone tests (S7, D-W1).

No automated test loads PortAudio. `install()` writes a `sounddevice.py` shim
into a temporary directory and puts that directory first on `sys.path`, so the
source's lazy `import sounddevice` picks the fake. The shim records
`os.environ["XDG_RUNTIME_DIR"]` while it is imported, which proves the source set
the variable before importing the module. `Control` is the script the test
writes: devices, blocks, errors and an event log shared with the fake host.

The stream is callback-driven like PortAudio's: `pump()` calls the source's
callback synchronously with one scripted block in a reused buffer and a status
object, then overwrites that buffer so a source that forgot to copy the data
fails the test. `Control.stall = True` means no callback fires at all, the way a
hung audio server looks from the stream.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
import pytest

FRAMES: Final = 512
"""The production block size; the fake stays independent of the source modules."""
MISSING_CONTROL: Final = "fake sounddevice installed without a Control"
SHIM_SOURCE: Final = '''"""Written by tests/fake_sounddevice.py: the fake import target."""
import os

IMPORT_RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR")

from fake_sounddevice import InputStream, PortAudioError, query_devices
'''


class PortAudioError(Exception):
    """The real exception's shape: `PortAudioError(message, PaErrorCode)`."""


@dataclass
class Status:
    """The `CallbackFlags` shape: only `input_overflow` matters to the source."""

    input_overflow: bool = False
    input_underflow: bool = False
    output_underflow: bool = False
    priming_output: bool = False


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
    """The next callback reports an input overflow and keeps going."""
    stall: bool = False
    """No callback fires at all: the audio server is hung, not quiet."""
    bad_data: bool = False
    """The next callback receives an object that fails indexing, like a broken driver."""
    open_error: Exception | None = None
    start_hook: Callable[[], None] | None = None
    """Runs at the end of `start()`; lets a test simulate a slow device open."""
    events: list[str] | None = None
    streams: list["FakeStream"] = field(default_factory=list)
    queries: int = 0

    def record(self, event: str) -> None:
        if self.events is not None:
            self.events.append(event)

    def next_block(self, frames: int) -> np.ndarray:
        """One scripted block truncated or zero-padded to `frames`; else silence."""
        if self.blocks:
            block = np.asarray(self.blocks.pop(0), dtype=np.float32).reshape(-1)
        else:
            block = np.zeros(frames, dtype=np.float32)
        if block.size >= frames:
            return block[:frames]
        padded = np.zeros(frames, dtype=np.float32)
        padded[: block.size] = block
        return padded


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


class _BadBuffer:
    """Fails like a driver handing the callback a shape it cannot slice."""

    def __getitem__(self, item: object) -> object:
        raise TypeError("the fake callback received an unusable audio buffer")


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
        callback: object = None,
        **kwargs: object,
    ) -> None:
        self.kwargs: dict[str, object] = {
            "device": device,
            "samplerate": samplerate,
            "channels": channels,
            "dtype": dtype,
            "blocksize": blocksize,
            "callback": callback,
            **kwargs,
        }
        self.callback = callback
        self.started = False
        self.stopped = False
        self.closed = False
        self.pumped = 0
        self._buffer = np.zeros((FRAMES, 1), dtype=np.float32)
        _control().streams.append(self)

    def start(self) -> None:
        if self.callback is None:
            raise PortAudioError("Callback must be provided for InputStream", -9998)
        self.started = True
        control = _control()
        control.record("stream.start")
        if control.start_hook is not None:
            control.start_hook()

    def pump(self, frames: int = FRAMES) -> bool:
        """Fire the callback once; False when no callback is due (a stall)."""
        if not self.started or self.stopped or self.closed or self.callback is None:
            return False
        control = _control()
        if control.stall:
            return False
        if control.bad_data:
            data: object = _BadBuffer()
        else:
            self._buffer = np.empty((frames, 1), dtype=np.float32)
            self._buffer[:, 0] = control.next_block(frames)
            data = self._buffer
        status = Status(input_overflow=control.overflow_next)
        control.overflow_next = False
        callback = self.callback
        assert callable(callback)
        callback(data, frames, None, status)
        if data is self._buffer:
            # PortAudio reuses the buffer after the callback returns: a source
            # that keeps a view instead of a copy reads this sentinel.
            self._buffer.fill(99.0)
        self.pumped += 1
        return True

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        _control().record("stream.stop")

    def abort(self, *, ignore_errors: bool = False) -> None:
        """The prompt shutdown of an input stream: no buffered data to wait for."""
        if self.stopped:
            return
        self.stopped = True
        _control().record("stream.abort")

    def close(self, *, ignore_errors: bool = False) -> None:
        if self.closed:
            return
        self.stopped = True
        self.closed = True
        _control().record("stream.close")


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
