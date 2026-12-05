"""Audio frame sources for the wake-word worker (seam v0, S7/S8).

Audio is mono float32 at 16 kHz everywhere, delivered in `BLOCK_SAMPLES` (32 ms)
blocks. A source is opened only while the worker owns a lease, and reading a
closed source is a programming error, so it raises instead of returning silence.
A finite source returns `None` once it ends; a live source returns `None` when no
block is ready yet, which the worker treats as "keep reading".

`SyntheticSource` is the fake-host input; `WavFileSource` is the developer-only
E2E path selected by a mod setting, never by default.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

import numpy as np

from .protocol import SAMPLE_RATE

BLOCK_SAMPLES: Final = 512
"""Samples per block: 512 at 16 kHz is one 32 ms block."""
BLOCK_DURATION_MS: Final = BLOCK_SAMPLES / SAMPLE_RATE * 1000.0
PCM_SAMPLE_WIDTH: Final = 2  # bytes; the seam carries 16-bit PCM only


class SourceError(Exception):
    """The source cannot be opened, or was read after being closed."""


@runtime_checkable
class FrameSource(Protocol):
    """One block-at-a-time input of 16 kHz mono float32 audio."""

    name: str
    finite: bool
    """True when `read()` returns None only after the last block (a file).

    False for a live source (a microphone): there, None means "no block yet",
    so the worker keeps the stream open and reads again on the next iteration.
    """

    @property
    def is_open(self) -> bool:
        """True between `open()` and `close()`."""

    def open(self) -> None:
        """Acquire the stream; `SourceError` if it cannot be opened."""

    def read(self) -> np.ndarray | None:
        """Return the next block, or None when no block is ready or it ended."""

    def close(self) -> None:
        """Release the stream; idempotent."""


class SyntheticSource:
    """A fixed numpy buffer replayed block by block; the tail block is zero-padded.

    The open/close counters exist so a test can prove the worker really released
    the stream when it paused.
    """

    name = "synthetic"
    finite = True

    def __init__(self, samples: np.ndarray) -> None:
        buffer = np.asarray(samples, dtype=np.float32)
        if buffer.ndim != 1:
            raise SourceError("synthetic audio must be mono (a 1-D array)")
        self._samples = buffer.copy()  # the caller keeps ownership of its buffer
        self._cursor = 0
        self._open = False
        self.open_count = 0
        self.close_count = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        if self._open:
            raise SourceError("source is already open")
        self._open = True
        self._cursor = 0  # re-opening replays the stream from the first block
        self.open_count += 1

    def read(self) -> np.ndarray | None:
        if not self._open:
            raise SourceError("read() on a closed source")
        if self._cursor >= self._samples.size:
            return None
        block = self._samples[self._cursor : self._cursor + BLOCK_SAMPLES].copy()
        self._cursor += BLOCK_SAMPLES
        return _pad_block(block)

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        self.close_count += 1


class WavFileSource:
    """A 16 kHz mono 16-bit PCM WAV replayed block by block.

    Developer-only E2E input (a mod setting picks it): the seam accepts no other
    rate, channel count or sample width, so anything else is rejected up front
    rather than silently resampled.
    """

    name = "wav"
    finite = True

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._wave: wave.Wave_read | None = None
        self.open_count = 0
        self.close_count = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_open(self) -> bool:
        return self._wave is not None

    def open(self) -> None:
        if self._wave is not None:
            raise SourceError("source is already open")
        try:
            handle = wave.open(str(self._path), "rb")
        except (OSError, EOFError, wave.Error) as exc:
            raise SourceError(f"{self._path}: cannot open WAV file: {exc}") from exc
        try:
            self._check_seam_format(handle)
        except SourceError:
            handle.close()
            raise
        self._wave = handle
        self.open_count += 1

    def _check_seam_format(self, handle: wave.Wave_read) -> None:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        if (rate, channels, width) != (SAMPLE_RATE, 1, PCM_SAMPLE_WIDTH):
            raise SourceError(
                f"{self._path}: expected {SAMPLE_RATE} Hz mono 16-bit PCM, got "
                f"{rate} Hz, {channels} channel(s), {width * 8}-bit"
            )

    def read(self) -> np.ndarray | None:
        handle = self._wave
        if handle is None:
            raise SourceError("read() on a closed source")
        try:
            raw = handle.readframes(BLOCK_SAMPLES)
        except wave.Error as exc:
            raise SourceError(f"{self._path}: cannot read WAV data: {exc}") from exc
        if not raw:
            return None
        # 16-bit PCM is little-endian; /2**15 maps int16 onto [-1, 1).
        block = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return _pad_block(block)

    def close(self) -> None:
        handle = self._wave
        if handle is None:
            return
        self._wave = None
        handle.close()
        self.close_count += 1


def _pad_block(block: np.ndarray) -> np.ndarray:
    """Return a float32 block of exactly `BLOCK_SAMPLES`, zero-padded at the end."""
    if block.size == BLOCK_SAMPLES:
        return block
    padded = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
    padded[: block.size] = block
    return padded
