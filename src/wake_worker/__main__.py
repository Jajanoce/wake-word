"""`python -m wake_worker`: the process entry point behind the seam (S6/S7/S8).

stdout belongs to the protocol from the first statement: `claim_stdout_for_protocol`
takes the pipe before anything else, so logging and stray library writes land on
stderr. Settings arrive through environment variables only; argv is never read for
behavior.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from collections.abc import Callable, Mapping
from typing import Final

from .detectors import EnergyDetector
from .listener import Listener, SimpleSegmentListener
from .sources import FrameSource, SourceError, WavFileSource
from .transport import StdioTransport, claim_stdout_for_protocol
from .worker import Worker, WorkerConfig

log = logging.getLogger(__name__)

ENERGY_RMS_THRESHOLD: Final = 0.02
ENERGY_MIN_DURATION_MS: Final = 100.0
SEGMENT_MIN_BLOCKS: Final = 4
SEGMENT_MAX_BLOCKS: Final = 96
"""The test-only energy engine, a documented placeholder until T4/T5 land."""

LOG_FORMAT: Final = "wake_worker %(levelname)s %(name)s: %(message)s"


def config_from_environment(environ: Mapping[str, str] | None = None) -> WorkerConfig:
    """Build the config from the environment; `WAKE_PHRASE` is S6's setting."""
    source = os.environ if environ is None else environ
    base = WorkerConfig()
    phrase = source.get("WAKE_PHRASE") or base.phrase
    return dataclasses.replace(base, phrase=phrase)


def make_listener_factory(config: WorkerConfig) -> Callable[[], Listener]:
    """The energy engine stack: the phrase is carried for the real engines."""

    def build() -> Listener:
        detector = EnergyDetector(
            ENERGY_RMS_THRESHOLD, ENERGY_MIN_DURATION_MS, word=config.phrase
        )
        return SimpleSegmentListener(
            detector, ENERGY_RMS_THRESHOLD, SEGMENT_MIN_BLOCKS, SEGMENT_MAX_BLOCKS
        )

    return build


def make_source_factory(dev_wav: str | None) -> Callable[[str], FrameSource]:
    """Audio for a lease: the developer WAV, or nothing (no mic backend yet)."""

    def build(device: str) -> FrameSource:
        del device  # v0 resolves no device name: the WAV or an error
        if dev_wav is None:
            raise SourceError("no microphone backend yet")
        return WavFileSource(dev_wav)

    return build


def main() -> int:
    protocol_fd = claim_stdout_for_protocol()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format=LOG_FORMAT)
    transport = StdioTransport(0, protocol_fd)
    config = config_from_environment()
    dev_wav = os.environ.get("WAKE_DEV_WAV") or None
    log.info(
        "starting mod_id=%s phrase=%r dev_wav=%r", config.mod_id, config.phrase, dev_wav
    )
    worker = Worker(
        transport=transport,
        config=config,
        source_factory=make_source_factory(dev_wav),
        listener_factory=make_listener_factory(config),
    )
    try:
        return worker.run()
    finally:
        transport.close()


if __name__ == "__main__":
    raise SystemExit(main())
