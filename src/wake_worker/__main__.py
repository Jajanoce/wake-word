"""`python -m wake_worker`: the process entry point behind the seam (S6/S7/S8).

With no arguments (the host launch, argv = [entry]) stdout belongs to the
protocol from the first statement: `claim_stdout_for_protocol` takes the pipe
before anything else, so logging and stray library writes land on stderr.
Settings arrive from `launch-settings.json` in the cwd (the host's file) and,
when that file is missing or invalid, from the `WAKE_*` developer environment;
this seam path never reads argv for behavior and never touches the network.
An explicit manual subcommand (`wake-worker fetch-models ...`) is dispatched
before claiming stdout or loading settings/engines; unknown arguments fail
cleanly on stderr with stdout empty and never start the seam.

Engine selection happens before the handshake. A bad setting or a model that is
missing or does not verify is a launch failure: one `error` line on stderr and
exit code 4, with no protocol byte written. The host must never receive `ready`
from a worker that cannot listen.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from .engines import EngineConfigError, EngineSettings, build_engine
from .mic import MicrophoneSource
from .settings import load_settings
from .sources import FrameSource, WavFileSource
from .transport import StdioTransport, claim_stdout_for_protocol
from .worker import (
    EXIT_BAD_HANDSHAKE,
    EXIT_OK,
    EXIT_PROTOCOL_ERROR,
    Worker,
    WorkerConfig,
)

log = logging.getLogger(__name__)

EXIT_UNEXPECTED: Final = 1
"""An exception the worker does not catch: Python prints it and exits 1."""
EXIT_BAD_ENGINE_CONFIG: Final = 4
"""The selected engine or model cannot start; stdout carried no protocol bytes."""

EXIT_CODES: Final[dict[int, str]] = {
    EXIT_OK: "clean shutdown (quit or host EOF at a frame boundary)",
    EXIT_UNEXPECTED: "unexpected exception (traceback on stderr)",
    EXIT_PROTOCOL_ERROR: "fatal protocol error",
    EXIT_BAD_HANDSHAKE: "bad handshake before ready",
    EXIT_BAD_ENGINE_CONFIG: (
        "launch/engine configuration failure before any protocol byte"
    ),
}
"""The worker's exit codes and meanings: the single source of the README table."""

LOG_FORMAT: Final = "wake_worker %(levelname)s %(name)s: %(message)s"


def config_from_settings(settings: EngineSettings) -> WorkerConfig:
    """The worker-side settings that come from the same mod setting document."""
    return dataclasses.replace(
        WorkerConfig(), phrase=settings.phrase, handoff_enabled=settings.handoff
    )


def config_from_environment(environ: Mapping[str, str] | None = None) -> WorkerConfig:
    """Build the worker config from the environment; `WAKE_PHRASE` is S6's setting."""
    return config_from_settings(EngineSettings.from_environment(environ))


def make_source_factory(dev_wav: str | None) -> Callable[[str], FrameSource]:
    """Audio for a lease: the developer WAV, else the microphone the lease names.

    The object is inert until `open()`, which the worker calls only inside lease
    handling, so no host setting or source construction touches an audio device.
    """

    def build(device: str) -> FrameSource:
        if dev_wav is not None:
            return WavFileSource(dev_wav)
        return MicrophoneSource(device)

    return build


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        from . import fetch_models

        return fetch_models.cli(arguments)
    protocol_fd = claim_stdout_for_protocol()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format=LOG_FORMAT)
    transport = StdioTransport(0, protocol_fd)
    try:
        settings = load_settings()
        engine = build_engine(settings)
    except EngineConfigError as exc:
        log.error("engine configuration failed: %s", exc)
        transport.close()
        return EXIT_BAD_ENGINE_CONFIG
    config = config_from_settings(settings)
    log.info(
        "starting engine=%s models=%s phrase=%r dev_wav=%r handoff=%s",
        engine.name,
        ",".join(engine.models_used) or "none",
        config.phrase,
        settings.dev_wav,
        "on" if config.handoff_enabled else "off",
    )
    worker = Worker(
        transport=transport,
        config=config,
        source_factory=make_source_factory(settings.dev_wav),
        listener_factory=engine.listener_factory,
        transcriber=engine.transcriber,
    )
    try:
        return worker.run()
    finally:
        transport.close()


if __name__ == "__main__":
    raise SystemExit(main())
