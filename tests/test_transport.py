"""Behavior tests for the worker transport layer (seam v0, S7/S8).

The worker never touches `sys.stdin`/`sys.stdout` text objects: it reads and
writes through a transport, so a fake host can drive it in-process. These tests
push the real frame codec through real pipe file descriptors and through the
in-memory pair; nothing here asserts internal state.
"""

from __future__ import annotations

import contextlib
import os
import select
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import wake_worker
from wake_worker import protocol as p
from wake_worker.transport import (
    MemoryTransport,
    StdioTransport,
    Transport,
    TransportClosed,
    claim_stdout_for_protocol,
)

SRC_DIR = Path(wake_worker.__file__).resolve().parents[1]
TIMEOUT = 10.0
TOKEN = "0123456789abcdef0123456789abcdef"
"""The seam token shape: 128 bits as 32 lowercase hex characters."""


def raw_frame(payload: bytes) -> bytes:
    """Wrap arbitrary bytes in the framing header, bypassing `encode_frame`."""
    return struct.pack(">I", len(payload)) + payload


def drain_raw(fd: int, total: int, *, timeout: float = TIMEOUT) -> bytes:
    """Read exactly `total` bytes from a raw descriptor, as a fake host would."""
    buffer = bytearray()
    deadline = time.monotonic() + timeout
    while len(buffer) < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if not select.select([fd], [], [], remaining)[0]:
            break
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        buffer += chunk
    return bytes(buffer)


class Pipes:
    """A `StdioTransport` wired to two real pipes, plus the host's far ends."""

    def __init__(self) -> None:
        stdin_read, self.stdin_write = os.pipe()  # host writes -> worker reads
        self.stdout_read, stdout_write = os.pipe()  # worker writes -> host reads
        self.transport = StdioTransport(stdin_read, stdout_write)

    def feed(self, data: bytes) -> None:
        """Write host -> worker bytes."""
        os.write(self.stdin_write, data)

    def drain(self, count: int) -> bytes:
        """Read worker -> host bytes straight from the raw descriptor."""
        received = drain_raw(self.stdout_read, count)
        if len(received) != count:
            raise AssertionError(f"read {len(received)} of {count} bytes")
        return received

    def close(self) -> None:
        self.transport.close()
        for fd in (self.stdin_write, self.stdout_read):
            with contextlib.suppress(OSError):
                os.close(fd)


@pytest.fixture()
def pipes() -> Iterator[Pipes]:
    created = Pipes()
    try:
        yield created
    finally:
        created.close()


# --- the seam both transports share --------------------------------------


def test_both_transports_satisfy_the_transport_protocol(pipes):
    host, worker = MemoryTransport.pair()
    try:
        assert isinstance(worker, Transport)
        assert isinstance(host, Transport)
        assert isinstance(pipes.transport, Transport)
    finally:
        host.close()
        worker.close()


# --- in-memory pair (fake host) ------------------------------------------


def test_memory_pair_round_trips_messages_in_both_directions():
    host, worker = MemoryTransport.pair()
    try:
        worker.write_message(p.make_status(state="listening"))
        worker.write_message(p.make_ping(nonce=7))
        assert host.read_message(timeout=TIMEOUT) == p.make_status(state="listening")
        assert host.read_message(timeout=TIMEOUT) == p.make_ping(nonce=7)

        host.write_message(p.make_hello(session_token=TOKEN, generation=3))
        assert worker.read_message(timeout=TIMEOUT) == p.make_hello(
            session_token=TOKEN, generation=3
        )
    finally:
        host.close()
        worker.close()


def test_memory_read_returns_none_when_nothing_arrives():
    host, worker = MemoryTransport.pair()
    try:
        assert worker.read_message(timeout=0.05) is None
        host.write_message(p.make_quit())
        assert worker.read_message(timeout=TIMEOUT) == p.make_quit()
        assert worker.read_message(timeout=0.05) is None
    finally:
        host.close()
        worker.close()


def test_memory_closing_one_side_makes_the_other_raise():
    host, worker = MemoryTransport.pair()
    host.close()
    with pytest.raises(TransportClosed):
        worker.read_message(timeout=TIMEOUT)
    with pytest.raises(TransportClosed):
        worker.read_message(timeout=TIMEOUT)  # stays closed, never a silent timeout
    with pytest.raises(TransportClosed):
        worker.write_message(p.make_pong(nonce=1))
    with pytest.raises(TransportClosed):
        host.read_message(timeout=0.05)
    worker.close()


def test_memory_close_keeps_messages_sent_before_it():
    host, worker = MemoryTransport.pair()
    worker.write_message(p.make_status(state="stopped"))
    worker.close()
    assert host.read_message(timeout=TIMEOUT) == p.make_status(state="stopped")
    with pytest.raises(TransportClosed):
        host.read_message(timeout=TIMEOUT)
    host.close()


def test_memory_close_wakes_a_blocked_reader():
    host, worker = MemoryTransport.pair()
    failures: list[BaseException] = []

    def read() -> None:
        try:
            worker.read_message(timeout=None)
        except BaseException as exc:  # noqa: BLE001 - the point of the test
            failures.append(exc)

    thread = threading.Thread(target=read)
    thread.start()
    host.close()
    thread.join(TIMEOUT)
    assert not thread.is_alive()
    assert isinstance(failures[0], TransportClosed)
    worker.close()


def test_memory_pair_uses_the_real_frame_codec():
    """A message the codec cannot serialize fails instead of reaching the peer."""
    host, worker = MemoryTransport.pair()
    try:
        with pytest.raises(p.ProtocolError):
            worker.write_message({"type": "quit", "when": object()})
        with pytest.raises(p.ProtocolError):
            worker.write_message({"type": "quit", "score": float("nan")})
        assert host.read_message(timeout=0.05) is None
    finally:
        host.close()
        worker.close()


# --- stdio transport over real descriptors -------------------------------


def test_stdio_round_trip_over_real_pipe_descriptors(pipes):
    message = p.make_wake_detected(lease=4, engine="energy", score=0.5, ts_ms=32)
    pipes.transport.write_message(message)
    # Worker -> host bytes come back out of the raw pipe, whole and framed.
    assert p.FrameDecoder().feed(pipes.drain(len(p.encode_frame(message)))) == [message]

    pipes.feed(p.encode_frame(p.make_resume()))
    assert pipes.transport.read_message(timeout=TIMEOUT) == p.make_resume()


def test_stdio_read_returns_none_when_no_bytes_arrive(pipes):
    assert pipes.transport.read_message(timeout=0.1) is None
    assert pipes.transport.read_message(timeout=0) is None


def test_stdio_read_raises_transport_closed_on_eof(pipes):
    pipes.feed(p.encode_frame(p.make_quit()))
    assert pipes.transport.read_message(timeout=TIMEOUT) == p.make_quit()
    os.close(pipes.stdin_write)
    with pytest.raises(TransportClosed):
        pipes.transport.read_message(timeout=TIMEOUT)


def test_stdio_frame_split_across_tiny_chunks_is_reassembled(pipes):
    data = p.encode_frame(p.make_ping(nonce=123456))

    def dribble() -> None:
        for index in range(len(data)):
            os.write(pipes.stdin_write, data[index : index + 1])

    thread = threading.Thread(target=dribble)
    thread.start()
    try:
        assert pipes.transport.read_message(timeout=TIMEOUT) == p.make_ping(
            nonce=123456
        )
    finally:
        thread.join(TIMEOUT)


def test_stdio_partial_frame_times_out_then_completes(pipes):
    data = p.encode_frame(p.make_status(state="paused"))
    pipes.feed(data[:6])
    assert pipes.transport.read_message(timeout=0.2) is None
    pipes.feed(data[6:])
    assert pipes.transport.read_message(timeout=TIMEOUT) == p.make_status(state="paused")


def test_stdio_garbage_byte_is_fatal_and_poisons_the_transport(pipes):
    pipes.feed(raw_frame(b"\xff\xfe"))
    with pytest.raises(p.ProtocolError):
        pipes.transport.read_message(timeout=TIMEOUT)
    pipes.feed(p.encode_frame(p.make_quit()))
    with pytest.raises(p.ProtocolError):
        pipes.transport.read_message(timeout=TIMEOUT)


def test_stdio_write_after_the_peer_hangs_up_raises_transport_closed(pipes):
    os.close(pipes.stdout_read)
    with pytest.raises(TransportClosed):
        pipes.transport.write_message(p.make_ping(nonce=1))


def test_stdio_write_after_close_raises_transport_closed(pipes):
    pipes.transport.close()
    with pytest.raises(TransportClosed):
        pipes.transport.write_message(p.make_ping(nonce=1))
    with pytest.raises(TransportClosed):
        pipes.transport.read_message(timeout=0.05)
    pipes.transport.close()  # close is idempotent


def test_stdio_concurrent_writers_emit_only_whole_frames(pipes):
    writers, per_writer = 6, 10
    pad = "x" * 8000  # far above PIPE_BUF: a lockless write would interleave here
    expected = [
        {"type": "ping", "nonce": f"{index}-{seq}", "pad": pad}
        for index in range(writers)
        for seq in range(per_writer)
    ]
    total = sum(len(p.encode_frame(message)) for message in expected)
    failures: list[BaseException] = []

    def write(index: int) -> None:
        try:
            for seq in range(per_writer):
                pipes.transport.write_message(
                    {"type": "ping", "nonce": f"{index}-{seq}", "pad": pad}
                )
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    scribes = [threading.Thread(target=write, args=(index,)) for index in range(writers)]
    for thread in scribes:
        thread.start()
    try:
        raw = drain_raw(pipes.stdout_read, total)
    finally:
        for thread in scribes:
            thread.join(TIMEOUT)

    assert [thread for thread in scribes if thread.is_alive()] == []
    assert failures == []
    assert len(raw) == total
    decoded = p.FrameDecoder().feed(raw)
    assert sorted(decoded, key=lambda message: message["nonce"]) == sorted(
        expected, key=lambda message: message["nonce"]
    )


def test_memory_concurrent_writers_emit_only_whole_frames():
    host, worker = MemoryTransport.pair()
    writers, per_writer = 6, 10
    pad = "x" * 8000
    expected = {
        f"{index}-{seq}" for index in range(writers) for seq in range(per_writer)
    }
    received: list[dict[str, Any]] = []
    failures: list[BaseException] = []

    def write(index: int) -> None:
        try:
            for seq in range(per_writer):
                worker.write_message(
                    {"type": "ping", "nonce": f"{index}-{seq}", "pad": pad}
                )
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    def read() -> None:
        try:
            while len(received) < writers * per_writer:
                message = host.read_message(timeout=TIMEOUT)
                if message is None:
                    return
                received.append(message)
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    reader = threading.Thread(target=read)
    reader.start()
    scribes = [threading.Thread(target=write, args=(index,)) for index in range(writers)]
    for thread in scribes:
        thread.start()
    for thread in scribes:
        thread.join(TIMEOUT)
    reader.join(TIMEOUT)

    assert [thread for thread in [*scribes, reader] if thread.is_alive()] == []
    assert failures == []
    assert {message["nonce"] for message in received} == expected
    assert {message["pad"] for message in received} == {pad}
    host.close()
    worker.close()


class ShortWriteTransport(StdioTransport):
    """A transport whose OS write always transfers a few bytes and then yields.

    Real pipes hand back whole buffers often enough that a missing write lock is
    invisible; forcing short writes makes a mid-frame interleave deterministic.
    """

    def _write(self, view: memoryview) -> int:
        written = os.write(self._stdout_fd, view[:7])
        time.sleep(0)  # let other writer threads run in the middle of a frame
        return written


def test_stdio_short_writes_never_split_frames_between_threads():
    """Six writers, every frame split into 7-byte writes, still arrives whole."""
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    transport = ShortWriteTransport(stdin_read, stdout_write)
    writers, per_writer = 6, 5
    expected = [
        {"type": "ping", "nonce": f"{index}-{seq}", "pad": "y" * 120}
        for index in range(writers)
        for seq in range(per_writer)
    ]
    total = sum(len(p.encode_frame(message)) for message in expected)
    failures: list[BaseException] = []

    def write(index: int) -> None:
        try:
            for seq in range(per_writer):
                transport.write_message(
                    {"type": "ping", "nonce": f"{index}-{seq}", "pad": "y" * 120}
                )
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    scribes = [threading.Thread(target=write, args=(index,)) for index in range(writers)]
    for thread in scribes:
        thread.start()
    try:
        raw = drain_raw(stdout_read, total)
    finally:
        for thread in scribes:
            thread.join(TIMEOUT)
        transport.close()
        for fd in (stdin_write, stdout_read):
            with contextlib.suppress(OSError):
                os.close(fd)

    assert [thread for thread in scribes if thread.is_alive()] == []
    assert failures == []
    assert len(raw) == total
    decoded = p.FrameDecoder().feed(raw)
    assert sorted(decoded, key=lambda message: message["nonce"]) == sorted(
        expected, key=lambda message: message["nonce"]
    )


# --- stdout ownership ----------------------------------------------------


CHILD_PROGRAM = """
import sys

from wake_worker.protocol import make_ping, make_status
from wake_worker.transport import StdioTransport, claim_stdout_for_protocol

protocol_fd = claim_stdout_for_protocol()
transport = StdioTransport(0, protocol_fd)
transport.write_message(make_status(state="listening"))
print("noise from print")
sys.stdout.write("more noise\\n")
transport.write_message(make_ping(nonce=7))
transport.close()
sys.stdout.flush()
"""


def test_claim_stdout_keeps_the_protocol_stream_pure():
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    child = subprocess.run(
        [sys.executable, "-c", CHILD_PROGRAM],
        capture_output=True,
        timeout=120,
        env=env,
        cwd=str(SRC_DIR.parent),
        check=False,
    )
    assert child.returncode == 0, child.stderr.decode("utf-8", "replace")
    assert p.FrameDecoder().feed(child.stdout) == [
        p.make_status(state="listening"),
        p.make_ping(nonce=7),
    ]
    assert b"noise from print" in child.stderr
    assert b"more noise" in child.stderr
    assert b"noise" not in child.stdout
