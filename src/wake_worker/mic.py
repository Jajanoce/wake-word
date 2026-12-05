"""The lease-bound microphone source (S7, D-W1).

The worker opens this source only inside lease handling and closes it on pause,
revoke or an audio failure, so the real stream exists exactly while the host
holds the microphone lease. Nothing here imports `sounddevice` (or touches
PortAudio) until `open()`; building the object is inert.

The host launches the worker with an empty environment, and PortAudio's PulseAudio
backend needs `XDG_RUNTIME_DIR` to find the per-user server. The worker therefore
derives `/run/user/<uid>` in-process and accepts it only when it is a real
directory owned by the user with mode 0700 (an inherited value, in a standalone
launch, is validated the same way). An invalid value fails the open with a named
reason; there is no fallback to the system-mode server. The source sets the
variable before the import because libpulse reads it when PortAudio initializes,
not when the stream is created.
"""

from __future__ import annotations

import contextlib
import logging
import os
import stat
from collections.abc import Mapping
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
    input, anything else is an exact name first and then a case-insensitive
    substring. Integer device indexes are not accepted: the seam carries a name.
    """

    name = "microphone"

    def __init__(self, device: str) -> None:
        self._device = device
        self._stream: Any = None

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
        stream = None
        try:
            stream = sd.InputStream(
                device=selection,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCK_SAMPLES,
            )
            stream.start()
        except Exception as exc:  # noqa: BLE001 - PortAudio reports open errors here
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
            raise SourceError(
                f"{self._label()}: cannot open the microphone: {exc}"
            ) from exc
        self._stream = stream

    def read(self) -> np.ndarray | None:
        stream = self._stream
        if stream is None:
            raise SourceError("read() on a closed source")
        try:
            result = stream.read(BLOCK_SAMPLES)
        except Exception as exc:  # noqa: BLE001 - a dead device is a source error
            raise SourceError(f"{self._label()}: microphone read failed: {exc}") from exc
        # sounddevice 0.5 returns (data, overflowed); keep the older shape working.
        if isinstance(result, tuple):
            block, overflowed = result
        else:
            block, overflowed = result, False
        if overflowed:
            log.warning("%s: input overflow, PortAudio dropped one block", self._label())
        data = np.asarray(block, dtype=np.float32).reshape(-1)
        if data.size == BLOCK_SAMPLES:
            return data
        padded = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
        padded[: min(data.size, BLOCK_SAMPLES)] = data[:BLOCK_SAMPLES]
        return padded

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        with contextlib.suppress(Exception):
            stream.stop()  # an already stopped stream is not an error
        try:
            stream.close()
        except Exception as exc:  # noqa: BLE001 - the stream must not leak
            raise SourceError(
                f"{self._label()}: cannot close the microphone: {exc}"
            ) from exc


def _select_device(sd: Any, device: str) -> int | None:
    """The PortAudio input index for a lease device name; None means default."""
    if device in ("", DEFAULT_DEVICE):
        return None
    devices = _input_devices(sd)
    exact = [entry for entry in devices if entry.get("name") == device]
    if len(exact) == 1:
        return int(exact[0]["index"])
    if exact:
        raise SourceError(f"microphone {device!r} is ambiguous: {_names(exact)}")
    wanted = device.casefold()
    partial = [
        entry for entry in devices if wanted in str(entry.get("name", "")).casefold()
    ]
    if len(partial) == 1:
        return int(partial[0]["index"])
    if partial:
        raise SourceError(f"microphone {device!r} is ambiguous: {_names(partial)}")
    raise SourceError(
        f"microphone {device!r} not found; inputs: {_names(devices) or 'none'}"
    )


def _input_devices(sd: Any) -> list[dict[str, Any]]:
    try:
        devices = sd.query_devices()
    except Exception as exc:  # noqa: BLE001 - no server or no backend
        raise SourceError(f"cannot list audio input devices: {exc}") from exc
    return [
        dict(entry)
        for entry in devices
        if int(entry.get("max_input_channels", 0)) > 0
    ]


def _names(devices: list[dict[str, Any]]) -> str:
    return ", ".join(f"{entry.get('index', '?')}:{entry.get('name', '?')}" for entry in devices)
