"""The lease-bound microphone source (S7, D-W1).

The worker opens this source only inside lease handling and closes it on pause,
revoke or an audio failure, so the real stream exists exactly while the host
holds the microphone lease. Nothing here imports `sounddevice` (or touches
PortAudio) until `open()`; building the object is inert.

PortAudio drives a callback on its own thread; the callback copies each block
into a bounded queue and never blocks, so a stuck audio server can no longer
freeze the worker's single loop inside a blocking `stream.read`. `read()` waits
at most a short timeout for a block and otherwise returns `None` ("no block
yet"): the source is non-finite, so the worker keeps the stream open, polls the
host and reads again. A watchdog turns a long gap without any block into a
`SourceError` the worker reports as `E_AUDIO_DEVICE`.

The host launches the worker with an empty environment, and PortAudio's
PulseAudio backend needs `XDG_RUNTIME_DIR` to find the per-user server. The
worker therefore derives `/run/user/<uid>` in-process and accepts it only when
it is a real directory owned by the user with mode 0700 (an inherited value, in
a standalone launch, is validated the same way). An invalid value fails the
open with a named reason; there is no fallback to the system-mode server. The
source sets the variable before the import because libpulse reads it when
PortAudio initializes, not when the stream is created.
"""

from __future__ import annotations

import contextlib
import logging
import os
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, Final

import numpy as np

from .sources import BLOCK_SAMPLES, SAMPLE_RATE, SourceError

log = logging.getLogger(__name__)

DEFAULT_DEVICE: Final = "default"
"""The lease value that selects the PortAudio default input device."""
DEFAULT_RUNTIME_BASE: Final = "/run/user"
"""Where systemd puts the per-user runtime directory: `<base>/<uid>`."""
PRIVATE_MODE: Final = 0o700
"""The only accepted permission bits: the runtime directory is user-private."""
READ_TIMEOUT_S: Final = 0.05
"""The longest `read()` waits for the next callback block before yielding."""
STALL_TIMEOUT_S: Final = 3.0
"""No callback block for this long means a dead device, not a quiet room."""
MAX_BUFFERED_BLOCKS: Final = 32
"""About one second of audio; a full queue drops the oldest block."""


class MicUnavailable(SourceError):
    """The runtime directory cannot be used, so PortAudio cannot find the server."""


def validated_runtime_dir(
    environ: Mapping[str, str] | None = None,
    uid: int | None = None,
    *,
    base: str = DEFAULT_RUNTIME_BASE,
) -> str:
    """Return the `XDG_RUNTIME_DIR` value PortAudio may use; raise if unusable.

    The inherited value wins when the mapping has the key (a standalone launch);
    otherwise the path is derived from the uid. It must be a directory, not a
    symlink, owned by `uid`, with permission bits exactly 0700. Everything is
    injectable so the rule is unit-testable without the real runtime directory.
    """
    source = os.environ if environ is None else environ
    user = os.getuid() if uid is None else uid
    inherited = source.get("XDG_RUNTIME_DIR")
    path = inherited if inherited is not None else os.path.join(base, str(user))
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise MicUnavailable(f"XDG_RUNTIME_DIR {path!r} does not exist") from exc
    except OSError as exc:
        raise MicUnavailable(
            f"XDG_RUNTIME_DIR {path!r} cannot be inspected: {exc}"
        ) from exc
    if stat.S_ISLNK(info.st_mode):
        raise MicUnavailable(f"XDG_RUNTIME_DIR {path!r} is a symlink, not a directory")
    if not stat.S_ISDIR(info.st_mode):
        raise MicUnavailable(f"XDG_RUNTIME_DIR {path!r} is not a directory")
    if info.st_uid != user:
        raise MicUnavailable(
            f"XDG_RUNTIME_DIR {path!r} is owned by uid {info.st_uid}, not {user}"
        )
    mode = stat.S_IMODE(info.st_mode)
    if mode != PRIVATE_MODE:
        raise MicUnavailable(
            f"XDG_RUNTIME_DIR {path!r} has mode {mode:04o}, not {PRIVATE_MODE:04o}"
        )
    return path


class MicrophoneSource:
    """16 kHz mono float32 from the PortAudio input device the lease names.

    The lease carries a device name: `""`/`"default"` mean the PortAudio default
    input. Anything else resolves a literal exact-name input first, then rejects
    a name whose only exact match is output-only, then takes a case-insensitive
    exact match among input-capable devices, and only then a case-insensitive
    substring among them. Integer device indexes are not accepted: the seam
    carries a name.

    PortAudio's thread pushes copied 512-sample blocks into a bounded deque.
    `read()` waits at most `read_timeout_s` for one and otherwise returns `None`
    (the source is non-finite: the worker keeps polling and reading); if no block
    arrives for `stall_timeout_s` (the startup grace is the same), `read()`
    raises `SourceError` and the worker reports `E_AUDIO_DEVICE`.
    """

    name = "microphone"
    finite = False

    def __init__(
        self,
        device: str,
        *,
        read_timeout_s: float = READ_TIMEOUT_S,
        stall_timeout_s: float = STALL_TIMEOUT_S,
        max_blocks: int = MAX_BUFFERED_BLOCKS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if read_timeout_s <= 0:
            raise ValueError("read_timeout_s must be positive")
        if stall_timeout_s <= 0:
            raise ValueError("stall_timeout_s must be positive")
        if max_blocks < 1:
            raise ValueError("max_blocks must be at least one")
        self._device = device
        self._read_timeout_s = float(read_timeout_s)
        self._stall_timeout_s = float(stall_timeout_s)
        self._max_blocks = int(max_blocks)
        self._clock = clock
        self._stream: Any = None
        self._generation = 0
        self._condition = threading.Condition()
        self._blocks: deque[np.ndarray] = deque()
        self._last_block_at = 0.0
        self._callback_error: BaseException | None = None
        self._overflowing = False
        self._overflow_bursts = 0

    @property
    def device(self) -> str:
        return self._device

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    def _label(self) -> str:
        return f"microphone {self._device!r}" if self._device else "default microphone"

    def open(self) -> None:
        if self._stream is not None:
            raise SourceError("source is already open")
        runtime_dir = validated_runtime_dir()
        # Before the import: PortAudio initializes libpulse with this variable.
        os.environ["XDG_RUNTIME_DIR"] = runtime_dir
        try:
            import sounddevice as sd
        except Exception as exc:  # noqa: BLE001 - a broken install is a source error
            raise SourceError(f"{self._label()}: cannot load sounddevice: {exc}") from exc
        selection = _select_device(sd, self._device)
        with self._condition:
            self._generation += 1
            generation = self._generation
            self._blocks.clear()
            self._callback_error = None
            self._overflowing = False
            self._overflow_bursts = 0

        def callback(
            indata: Any, frames: int, time_info: Any, status: Any
        ) -> None:  # noqa: ARG001 - PortAudio's fixed callback signature
            self._push(generation, indata, status)

        stream = None
        try:
            stream = sd.InputStream(
                device=selection,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCK_SAMPLES,
                callback=callback,
            )
            with self._condition:
                self._stream = stream
            stream.start()
            with self._condition:
                # The startup grace starts when PortAudio can actually deliver
                # blocks, not before a potentially slow device open.
                self._last_block_at = self._clock()
        except Exception as exc:  # noqa: BLE001 - PortAudio reports open errors here
            with self._condition:
                self._stream = None
                self._generation += 1
                self._blocks.clear()
                self._callback_error = None
                self._overflowing = False
                self._overflow_bursts = 0
            if stream is not None:
                _shutdown_stream(stream)
            raise SourceError(
                f"{self._label()}: cannot open the microphone: {exc}"
            ) from exc

    def _push(self, generation: int, indata: Any, status: Any) -> None:
        """PortAudio's callback: copy the block, enqueue it, never block or raise."""
        try:
            if generation != self._generation:
                return
            data = np.array(indata, dtype=np.float32, copy=True)
            if data.ndim > 1:
                data = data[:, 0]
            block = _fit_block(data.reshape(-1))
            overflowed = bool(getattr(status, "input_overflow", False))
            with self._condition:
                if generation != self._generation or self._stream is None:
                    return
                self._last_block_at = self._clock()
                dropped = len(self._blocks) >= self._max_blocks
                if dropped:
                    self._blocks.popleft()
                self._blocks.append(block)
                if overflowed or dropped:
                    if not self._overflowing:
                        self._overflowing = True
                        # Recorded only; read() writes the stderr line so the
                        # callback never touches logging or blocks in PortAudio.
                        self._overflow_bursts += 1
                else:
                    self._overflowing = False
                self._condition.notify()
        except Exception as exc:  # noqa: BLE001 - never raise into PortAudio
            with self._condition:
                # A callback that outlived its stream (close/reopen happened
                # while it was copying) must not poison the current generation.
                if generation != self._generation or self._stream is None:
                    return
                if self._callback_error is None:
                    self._callback_error = exc
                self._condition.notify()

    def read(self) -> np.ndarray | None:
        overflow_bursts = 0
        try:
            with self._condition:
                if self._stream is None:
                    raise SourceError("read() on a closed source")
                deadline = time.monotonic() + self._read_timeout_s
                while not self._blocks and self._callback_error is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._condition.wait(remaining)
                overflow_bursts, self._overflow_bursts = self._overflow_bursts, 0
                if self._callback_error is not None:
                    error, self._callback_error = self._callback_error, None
                    raise SourceError(
                        f"{self._label()}: microphone callback failed: {error}"
                    ) from error
                if self._blocks:
                    return self._blocks.popleft()
                stalled_for = self._clock() - self._last_block_at
                if stalled_for >= self._stall_timeout_s:
                    raise SourceError(
                        f"{self._label()}: audio stalled: no block for "
                        f"{stalled_for:.1f} s"
                    )
                return None
        finally:
            # On the worker thread, after the lock is released: one line per burst.
            for _ in range(overflow_bursts):
                log.warning(
                    "%s: input overflow, audio blocks were dropped", self._label()
                )

    def close(self) -> None:
        with self._condition:
            stream, self._stream = self._stream, None
            if stream is None:
                return
            self._generation += 1
            self._blocks.clear()
            self._callback_error = None
            self._overflowing = False
            self._overflow_bursts = 0
            self._condition.notify_all()
        _shutdown_stream(stream)


def _fit_block(data: np.ndarray) -> np.ndarray:
    if data.size == BLOCK_SAMPLES:
        return data
    block = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
    block[: min(data.size, BLOCK_SAMPLES)] = data[:BLOCK_SAMPLES]
    return block


def _shutdown_stream(stream: Any) -> None:
    """Abort without waiting for buffered audio; close must stay idempotent."""
    abort = getattr(stream, "abort", None)
    with contextlib.suppress(Exception):
        if callable(abort):
            abort(ignore_errors=True)
        else:
            stream.stop()
    try:
        stream.close(ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 - a stuck device must not leak the stream
        log.warning("closing the microphone stream failed: %s", exc)


def _select_device(sd: Any, device: str) -> int | None:
    """The PortAudio input index for a lease device name; None means default."""
    if device in ("", DEFAULT_DEVICE):
        return None
    devices = _devices(sd)
    inputs = [
        entry for entry in devices if int(entry.get("max_input_channels", 0)) > 0
    ]
    literal = [entry for entry in inputs if str(entry.get("name", "")) == device]
    if len(literal) == 1:
        return int(literal[0]["index"])
    if literal:
        raise SourceError(f"microphone {device!r} is ambiguous: {_names(literal)}")
    wanted = device.casefold()
    exact = [
        entry for entry in devices if str(entry.get("name", "")).casefold() == wanted
    ]
    if exact and not any(
        int(entry.get("max_input_channels", 0)) > 0 for entry in exact
    ):
        # An exact output-only name must not fall through to a substring match
        # on some other device (e.g. its monitor source).
        raise SourceError(
            f"microphone {device!r} is not an input device (max_input_channels=0)"
        )
    exact_inputs = [
        entry for entry in inputs if str(entry.get("name", "")).casefold() == wanted
    ]
    if len(exact_inputs) == 1:
        return int(exact_inputs[0]["index"])
    if exact_inputs:
        raise SourceError(
            f"microphone {device!r} is ambiguous: {_names(exact_inputs)}"
        )
    partial = [
        entry
        for entry in inputs
        if wanted in str(entry.get("name", "")).casefold()
    ]
    if len(partial) == 1:
        return int(partial[0]["index"])
    if partial:
        raise SourceError(f"microphone {device!r} is ambiguous: {_names(partial)}")
    raise SourceError(
        f"microphone {device!r} not found; inputs: {_names(inputs) or 'none'}"
    )


def _devices(sd: Any) -> list[dict[str, Any]]:
    try:
        devices = sd.query_devices()
    except Exception as exc:  # noqa: BLE001 - no server or no backend
        raise SourceError(f"cannot list audio input devices: {exc}") from exc
    return [dict(entry) for entry in devices]


def _names(devices: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"{entry.get('index', '?')}:{entry.get('name', '?')}" for entry in devices
    )
