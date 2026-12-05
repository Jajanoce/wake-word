"""A fake host for the worker tests (seam v0, S8).

`FakeHost` is the host side of `MemoryTransport.pair()`: it drives the worker
through the real frame codec and speaks raw dicts, so a test can send types and
fields the protocol does not accept. `ScriptedSource` is the audio the host
feeds: the test queues blocks, and an idle read yields a block of silence, the
way a microphone in a quiet room would. Nothing here asserts internal state of
the worker.
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Final

import numpy as np

from wake_worker.protocol import (
    SAMPLE_RATE,
    make_capture,
    make_hello,
    make_lease_granted,
    make_lease_revoked,
    make_pause,
    make_ping,
    make_quit,
    make_resume,
)
from wake_worker.sources import BLOCK_SAMPLES, SourceError
from wake_worker.transport import MemoryTransport, TransportClosed

SESSION_TOKEN: Final = "0123456789abcdef0123456789abcdef"
"""The seam token shape: 128 bits as 32 lowercase hex characters (spec section 4)."""

EXPECT_TIMEOUT: Final = 2.0
NOTHING_TIMEOUT: Final = 0.15
JOIN_TIMEOUT: Final = 5.0
IDLE_READ_TIMEOUT: Final = 0.02
"""How long an idle read waits for a queued block before answering with silence."""


# --- scripted audio -------------------------------------------------------


class ScriptedSource:
    """A `FrameSource` the test feeds block by block; idle reads yield silence.

    Open and close are appended to a shared `events` log, so a test can prove the
    ordering of a close against a protocol message the host received. Reads never
    block for long, which keeps the worker's single loop responsive to a pause or
    a revoke while it is listening. `finite=False` models a live source: after
    `stop()` every read returns `None` ("no block yet") without ending it.
    """

    name = "scripted"

    def __init__(
        self,
        *,
        events: list[str] | None = None,
        open_error: Exception | None = None,
        finite: bool = True,
    ) -> None:
        self.events: list[str] = [] if events is None else events
        self.finite = finite
        self.reads = 0
        self._open_error = open_error
        self._blocks: queue.Queue[np.ndarray] = queue.Queue()
        self._pending_error: Exception | None = None
        self._stopped = False
        self._open = False
        self.open_count = 0
        self.close_count = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self.events.append("source.open")
        if self._open_error is not None:
            error, self._open_error = self._open_error, None
            raise error
        if self._open:
            raise SourceError("source is already open")
        self._open = True
        self.open_count += 1

    def read(self) -> np.ndarray | None:
        if not self._open:
            raise SourceError("read() on a closed source")
        self.reads += 1
        if self._pending_error is not None:
            error, self._pending_error = self._pending_error, None
            raise error
        if self._stopped:
            return None  # the stream ended, like a WAV whose frames ran out
        try:
            return self._blocks.get(timeout=IDLE_READ_TIMEOUT)
        except queue.Empty:
            return np.zeros(BLOCK_SAMPLES, dtype=np.float32)

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        self.close_count += 1
        self.events.append("source.close")

    # --- test controls ---

    def feed(self, block: np.ndarray) -> None:
        """Queue one block."""
        self._blocks.put(np.asarray(block, dtype=np.float32))

    def feed_audio(self, samples: np.ndarray) -> None:
        """Queue audio as seam-sized blocks, zero-padding the tail."""
        data = np.asarray(samples, dtype=np.float32)
        for start in range(0, data.size, BLOCK_SAMPLES):
            chunk = data[start : start + BLOCK_SAMPLES]
            if chunk.size < BLOCK_SAMPLES:
                chunk = np.pad(chunk, (0, BLOCK_SAMPLES - chunk.size))
            self._blocks.put(chunk.astype(np.float32))

    def fail(self, error: Exception) -> None:
        """Make the next `read` raise, as an unplugged device would."""
        self._pending_error = error

    def stop(self) -> None:
        """End the stream: every later read returns None, like a finished WAV."""
        self._stopped = True


class SourceRig:
    """The worker's `source_factory`: records every call and builds sources.

    A factory call is the only place the worker may acquire audio, so `calls`
    being empty is the observable proof that no stream was opened.
    """

    def __init__(
        self,
        *,
        events: list[str] | None = None,
        fail_opens: int = 0,
        finite: bool = True,
    ) -> None:
        self.events: list[str] = [] if events is None else events
        self._fail_opens = fail_opens
        self._finite = finite
        self.calls: list[str] = []
        self.sources: list[ScriptedSource] = []

    def __call__(self, device: str) -> ScriptedSource:
        self.calls.append(device)
        open_error: Exception | None = None
        if len(self.sources) < self._fail_opens:
            open_error = SourceError(f"cannot open {device}")
        source = ScriptedSource(
            events=self.events, open_error=open_error, finite=self._finite
        )
        self.sources.append(source)
        return source

    @property
    def last(self) -> ScriptedSource:
        return self.sources[-1]

    @property
    def close_count(self) -> int:
        return sum(source.close_count for source in self.sources)


# --- the worker thread ----------------------------------------------------


class WorkerThread:
    """Runs `Worker.run()` on a thread and keeps its exit code."""

    def __init__(self, worker: Any) -> None:
        self.exit_code: int | None = None
        self._worker = worker
        self._thread = threading.Thread(target=self._main, name="worker", daemon=True)
        self._thread.start()

    def _main(self) -> None:
        self.exit_code = self._worker.run()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def wait(self, timeout: float = JOIN_TIMEOUT) -> bool:
        """True when the worker exited within `timeout`; never raises."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def join(self, timeout: float = JOIN_TIMEOUT) -> int:
        """The exit code; fails the test instead of hanging."""
        if not self.wait(timeout):
            raise AssertionError(f"the worker did not exit within {timeout}s")
        assert self.exit_code is not None, "the worker exited without an exit code"
        return self.exit_code


# --- the host -------------------------------------------------------------


class FakeHost:
    """The host side of the seam, over `MemoryTransport.pair()`."""

    def __init__(self) -> None:
        self.transport, self.worker_transport = MemoryTransport.pair()
        self.events: list[str] = []
        self.received: list[dict[str, Any]] = []

    # --- sending: builders validate, `send` does not ---

    def send(self, type_: str, **fields: Any) -> None:
        """Send a raw message, so unknown types and bad fields reach the worker."""
        self.transport.write_message({"type": type_, **fields})

    def write_raw(self, data: bytes) -> None:
        """Push undecodable bytes at the worker: the fatal-frame probe."""
        self.transport.write_raw(data)

    def hello(self, *, session_token: str = SESSION_TOKEN, generation: int = 0) -> None:
        self.transport.write_message(
            make_hello(session_token=session_token, generation=generation)
        )

    def grant(
        self, lease: int, *, device: str = "default", sample_rate: int = SAMPLE_RATE
    ) -> None:
        self.transport.write_message(
            make_lease_granted(lease=lease, device=device, sample_rate=sample_rate)
        )

    def revoke(self, lease: int, *, reason: str = "user") -> None:
        self.transport.write_message(make_lease_revoked(lease=lease, reason=reason))

    def pause(self) -> None:
        self.transport.write_message(make_pause())

    def resume(self) -> None:
        self.transport.write_message(make_resume())

    def capture(self) -> None:
        self.transport.write_message(make_capture())

    def quit(self) -> None:
        self.transport.write_message(make_quit())

    def ping(self, nonce: int) -> None:
        self.transport.write_message(make_ping(nonce=nonce))

    # --- receiving ---

    def _read(self, timeout: float) -> dict[str, Any] | None:
        message = self.transport.read_message(timeout=timeout)
        if message is not None:
            self.received.append(message)
            self.events.append(f"recv:{message.get('type')}")
        return message

    def expect(self, type_: str, timeout: float = EXPECT_TIMEOUT) -> dict[str, Any]:
        """The next message, which must be of `type_`; otherwise fail the test."""
        try:
            message = self._read(timeout)
        except TransportClosed as exc:
            self._drain(0.05)
            raise AssertionError(
                f"expected {type_!r} but the worker closed the transport ({exc}); "
                f"it sent: {[m.get('type') for m in self.received]}"
            ) from exc
        if message is None or message.get("type") != type_:
            self._drain(0.05)
            raise AssertionError(
                f"expected {type_!r}, got {message!r}; "
                f"the worker sent: {[m.get('type') for m in self.received]}"
            )
        return message

    def expect_nothing(self, timeout: float = NOTHING_TIMEOUT) -> None:
        """No message arrives within `timeout`; a closed transport counts as none."""
        try:
            message = self._read(timeout)
        except TransportClosed:
            return
        if message is not None:
            raise AssertionError(
                f"expected no message, got {message!r}; "
                f"the worker sent: {[m.get('type') for m in self.received]}"
            )

    def _drain(self, timeout: float) -> None:
        while True:
            try:
                if self._read(timeout) is None:
                    return
            except TransportClosed:
                return
            timeout = 0.0

    # --- lifecycle ---

    def run_worker(self, worker: Any) -> WorkerThread:
        return WorkerThread(worker)

    def close(self) -> None:
        self.transport.close()
