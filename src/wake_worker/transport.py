"""Transport layer for the wake-word worker (seam v0, S7/S8).

The worker speaks the seam protocol through a `Transport`, so a fake host can
drive it in-process. stdout carries protocol bytes only:
`claim_stdout_for_protocol()` takes the real stdout descriptor for the protocol
and points fd 1 and `sys.stdout` at stderr, so a stray `print` or library write
can never corrupt the stream. stderr carries logs only.

`StdioTransport` works on raw binary descriptors with `os.read`/`os.write`; it
never touches the `sys.stdin`/`sys.stdout` text objects.
"""

from __future__ import annotations

import contextlib
import os
import queue
import select
import sys
import threading
import time
from collections import deque
from typing import Any, Final, Protocol, runtime_checkable

from .protocol import FrameDecoder, ProtocolError, WakeProtocolError, encode_frame

READ_CHUNK: Final = 4096
"""Bytes per `os.read`; frames larger than this are reassembled in the decoder."""


class TransportClosed(WakeProtocolError):
    """The peer is gone: the transport can carry no more messages.

    Not a `ProtocolError`: a closed pipe is a lifecycle event, not a corrupted
    frame, so it must not look like a fatal framing failure to the caller.
    """


@runtime_checkable
class Transport(Protocol):
    """Duplex seam-protocol channel the worker reads from and writes to."""

    def read_message(self, timeout: float | None) -> dict[str, Any] | None:
        """Return the next decoded message, or None if `timeout` expires first."""

    def write_message(self, msg: dict[str, Any]) -> None:
        """Encode and send one message; whole frames only, safe across threads."""

    def close(self) -> None:
        """Release the channel; later reads and writes raise `TransportClosed`."""


_CLOSE: Final = object()


class MemoryTransport:
    """One side of an in-process pair, used by tests and the fake host.

    Bytes travel through thread-safe queues but are framed and decoded by the
    real codec, so a test exercises the wire format rather than a shortcut.
    """

    def __init__(self, inbox: queue.Queue[Any], outbox: queue.Queue[Any]) -> None:
        self._inbox = inbox
        self._outbox = outbox
        self._peer: MemoryTransport | None = None
        self._decoder = FrameDecoder()
        self._pending: deque[dict[str, Any]] = deque()
        self._closed = False
        self._peer_gone = False

    @classmethod
    def pair(cls) -> tuple[MemoryTransport, MemoryTransport]:
        """Two connected endpoints, returned as `(host_side, worker_side)`."""
        host_inbox: queue.Queue[Any] = queue.Queue()
        worker_inbox: queue.Queue[Any] = queue.Queue()
        host = cls(inbox=host_inbox, outbox=worker_inbox)
        worker = cls(inbox=worker_inbox, outbox=host_inbox)
        host._peer, worker._peer = worker, host
        return host, worker

    def read_message(self, timeout: float | None) -> dict[str, Any] | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._pending:
            if self._closed:
                raise TransportClosed("transport is closed")
            if self._peer_gone:
                raise TransportClosed("peer closed the transport")
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                # `timeout=0` polls once instead of skipping the queue: a worker
                # servicing an audio stream must still see a queued message.
                chunk = self._inbox.get(timeout=remaining)
            except queue.Empty:
                return None
            if chunk is _CLOSE:
                # Messages queued before the close stay deliverable; the close is
                # reported once they run out. A partial frame at the close is a
                # truncation (seam spec section 3), not a clean EOF.
                if self._decoder.has_partial_frame:
                    raise ProtocolError("the peer closed inside a frame")
                self._peer_gone = True
                continue
            self._pending.extend(self._decoder.feed(chunk))
        return self._pending.popleft()

    def write_message(self, msg: dict[str, Any]) -> None:
        if self._closed or (self._peer is not None and self._peer._closed):
            raise TransportClosed("transport is closed")
        self._outbox.put(encode_frame(msg))

    def write_raw(self, data: bytes) -> None:
        """Push raw bytes at the peer, bypassing the encoder.

        The fake host's fatal-frame probe: only a peer that can emit bytes the
        codec never produced can prove the worker treats them as fatal.
        """
        if self._closed or (self._peer is not None and self._peer._closed):
            raise TransportClosed("transport is closed")
        self._outbox.put(bytes(data))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Wake a peer blocked in `read_message`; it reports TransportClosed.
        self._outbox.put(_CLOSE)


class StdioTransport:
    """Frames over raw descriptors: reads `stdin_fd`, writes whole frames to `stdout_fd`.

    One reader thread is assumed; concurrent `write_message` calls are serialized
    by a lock so several producer threads can never interleave frame bytes.
    `close()` closes both descriptors, which the caller must then stop using.
    """

    def __init__(self, stdin_fd: int, stdout_fd: int) -> None:
        self._stdin_fd = stdin_fd
        self._stdout_fd = stdout_fd
        self._decoder = FrameDecoder()
        self._pending: deque[dict[str, Any]] = deque()
        self._write_lock = threading.Lock()
        self._closed = False
        self._eof = False

    def read_message(self, timeout: float | None) -> dict[str, Any] | None:
        if self._closed:
            raise TransportClosed("transport is closed")
        if self._eof:
            raise TransportClosed("stdin reached end of file")
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._pending:
            # `timeout=0` must still poll: select with a zero timeout reports the
            # bytes already there, which is what a busy worker needs.
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                # `select` rather than a selector: epoll refuses descriptors that
                # are not pollable (a redirected regular file or /dev/null), and
                # stdin is whatever the host handed us.
                ready, _, _ = select.select([self._stdin_fd], [], [], remaining)
            except OSError as exc:
                raise TransportClosed(f"stdin is unusable: {exc}") from exc
            if not ready:
                return None
            chunk = os.read(self._stdin_fd, READ_CHUNK)
            if not chunk:
                # Seam spec section 3: EOF is clean only at a frame boundary. A
                # short header or payload is a fatal truncation, because the peer
                # is gone and no later byte can complete that frame.
                self._eof = True
                if self._decoder.has_partial_frame:
                    raise ProtocolError("stdin reached end of file inside a frame")
                raise TransportClosed("stdin reached end of file")
            self._pending.extend(self._decoder.feed(chunk))
        return self._pending.popleft()

    def _write(self, view: memoryview) -> int:
        """One `os.write` on stdout; a seam so tests can force short writes."""
        return os.write(self._stdout_fd, view)

    def write_message(self, msg: dict[str, Any]) -> None:
        frame = encode_frame(msg)  # validate outside the lock: it is pure work
        with self._write_lock:
            if self._closed:
                raise TransportClosed("transport is closed")
            view = memoryview(frame)
            while view:
                try:
                    written = self._write(view)
                except OSError as exc:
                    raise TransportClosed(f"stdout is unusable: {exc}") from exc
                if written <= 0:
                    raise TransportClosed("stdout accepted no bytes")
                view = view[written:]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in (self._stdin_fd, self._stdout_fd):
            with contextlib.suppress(OSError):
                os.close(fd)


def claim_stdout_for_protocol() -> int:
    """Reserve fd 1 for protocol frames and send everything else to stderr.

    Returns a duplicate of the original stdout descriptor: the caller passes it
    to `StdioTransport`, while fd 1 and `sys.stdout` now point at stderr. Because
    fd 1 itself is redirected, even a stale reference to the old stdout object
    (a library that captured it earlier) lands on stderr. Call this once, before
    any protocol byte is written.
    """
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    with contextlib.suppress(ValueError, OSError):
        # Text buffered by the interpreter before the claim belongs on stderr.
        sys.stdout.flush()
    sys.stdout = sys.stderr
    return protocol_fd
