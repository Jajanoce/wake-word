"""The worker: seam v0 behind the transport layer (S7/S8).

One worker loop; the microphone source owns PortAudio's callback thread, which
only copies blocks into a bounded queue. Each iteration drains the host
messages that are already there, then reads exactly one audio block if a stream
is open, so `ping` is answered in every state and a revoke is never stuck behind
a block. Every timing decision uses the injected `clock`, which keeps tests
deterministic. A `None` from a finite source ends it (the developer WAV); from a
live source it only means "no block yet", so the stream stays open and the next
iteration reads again.

Capture has two paths. The default handoff reuses the VAD segment that produced
the last `wake_detected` (the detector consumed the whole utterance, so an
instruction spoken in the same breath is already there), strips the wake phrase
and proposes the rest without recording new audio. When no fresh segment from the
current lease exists, capture records as before (`WAKE_HANDOFF=off` disables the
handoff).

Seam rules this module owns (S7, PROCESS-MOD-SEAM-V0.md): `hello` is answered
with `ready` + `status paused`, and `ready` is the first frame the worker ever
sends (a rejected handshake writes nothing and exits 3); the audio stream is
opened only inside lease handling; a `wake_detected` is only ever sent with the
current lease; `lease_released` follows a completed close; after `ready` an
unknown type, a hello for another generation and a stale-lease message are
discarded, and the eighth consecutive discard is fatal; a malformed known
message is fatal immediately (exit 2).
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

from .core.matcher import PhraseMatcher, normalize
from .detectors.base import rms
from .listener import Listener
from .protocol import (
    DISCARD_LIMIT,
    Capture,
    Hello,
    LeaseGranted,
    LeaseRevoked,
    MessageError,
    Pause,
    Ping,
    ProtocolError,
    Quit,
    Resume,
    UnknownMessage,
    is_stale_lease,
    make_error,
    make_lease_released,
    make_pong,
    make_propose_transcript,
    make_ready,
    make_status,
    make_wake_detected,
    parse_host_message,
)
from .sources import BLOCK_DURATION_MS, FrameSource
from .transport import Transport, TransportClosed

log = logging.getLogger(__name__)

EXIT_OK: Final = 0
"""Clean shutdown: `quit`, end of file, or the host closed the pipe."""
EXIT_PROTOCOL_ERROR: Final = 2
"""Fatal frame after `ready`: the byte stream can no longer be trusted."""
EXIT_BAD_HANDSHAKE: Final = 3
"""No valid `hello` before the version was ready to speak."""

READY_CAPABILITIES: Final = (
    "audio.frames",
    "conversation.intent",
    "status.publish",
)
"""The capabilities advertised in `ready`, ordered; a subset of the manifest."""

IDLE_READ_TIMEOUT: Final = 0.05
"""Longest wait for a host message when no audio block needs servicing."""

CAPTURE_SILENCE_RMS: Final = 0.01
"""Below this block RMS counts as silence while endpointing a capture.

A placeholder: the threshold is a module constant because T3's VAD segmenter
takes over capture endpointing. It is deliberately lower than a detector's speech
threshold, so trailing quiet is trimmed without cutting the utterance.
"""

_WORD: Final = re.compile(r"\w", re.UNICODE)
"""One word character; the handoff needs at least two after the wake phrase."""


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Settings the worker needs; the phrase comes from the mod's own settings."""

    mod_id: str = "utsuwa.wake"
    """The manifest v2 `id` reported in `ready`; a valid v1 id (two or more labels)."""
    phrase: str = "Makise"
    """S6: configurable wake phrase. Carried for the engines; the energy engine
    placeholder ignores it, and a real engine gets it from the factory."""
    hello_timeout_s: float = 10.0
    capture_max_s: float = 8.0
    capture_tail_silence_s: float = 1.0
    """Post-speech silence that closes a recording capture (32 blocks = 1.024 s)."""
    rearm_cooldown_s: float = 3.0
    handoff_enabled: bool = True
    """Reuse the detected wake segment for capture (T7); `WAKE_HANDOFF=off`."""
    handoff_max_age_s: float = 5.0
    """How old the detected segment may be, on the injected clock, to be reused."""


@runtime_checkable
class Transcriber(Protocol):
    """The ASR seam: capture audio in, (text, confidence 0..1) out."""

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        """Transcribe one utterance; confidence is clamped into 0..1 by the worker."""


def _blocks_for(seconds: float) -> int:
    """Blocks needed to cover `seconds` of 32 ms audio; always at least one."""
    return max(1, math.ceil(seconds * 1000.0 / BLOCK_DURATION_MS))


def _confidence(value: float) -> float:
    """Clamp an engine score into the seam range; a NaN score becomes 0.0."""
    score = float(value)
    if math.isnan(score):
        return 0.0
    return min(1.0, max(0.0, score))


class Worker:
    """The seam state machine: handshake, leases, listening, capture, shutdown."""

    def __init__(
        self,
        transport: Transport,
        config: WorkerConfig,
        source_factory: Callable[[str], FrameSource],
        listener_factory: Callable[[], Listener],
        transcriber: Transcriber | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._transport = transport
        self._config = config
        self._source_factory = source_factory
        self._listener_factory = listener_factory
        self._transcriber = transcriber
        self._clock = clock
        try:
            self._matcher: PhraseMatcher | None = PhraseMatcher(config.phrase)
        except ValueError as exc:
            # The placeholder engine never validates the phrase; never turn that
            # into a launch failure, just run without the handoff.
            log.warning(
                "the wake phrase %r cannot be matched (%s); the handoff is disabled",
                config.phrase,
                exc,
            )
            self._matcher = None

        self._state = "paused"  # paused | listening | capturing
        self._paused_by_host = False  # pause asked for and not yet resumed
        self._generation: int | None = None  # the launch generation of `hello`
        self._consecutive_discards = 0  # unknown type / stale generation / stale lease
        self._lease: int | None = None
        self._device: str | None = None
        self._highest_lease: int | None = None  # newest accepted epoch; None means none yet
        self._source: FrameSource | None = None
        self._source_exhausted = False
        self._listener: Listener | None = None
        self._capture: list[np.ndarray] | None = None
        self._capture_speech = False
        self._capture_silence_blocks = 0
        self._wake_sent_at: float | None = None
        self._pending_lease: int | None = None  # lease of the last wake_detected
        self._capture_max_blocks = _blocks_for(config.capture_max_s)
        self._capture_tail_blocks = _blocks_for(config.capture_tail_silence_s)

    # --- lifecycle --------------------------------------------------------

    def run(self) -> int:
        """Speak the seam until the host quits or the pipe breaks; return a code."""
        try:
            if not self._handshake():
                return EXIT_BAD_HANDSHAKE
            return self._loop()
        except ProtocolError as exc:
            log.error("fatal protocol error: %s", exc)
            return EXIT_PROTOCOL_ERROR
        except TransportClosed as exc:
            log.info("the host is gone: %s", exc)
            return EXIT_OK
        finally:
            self._close_source()

    def _handshake(self) -> bool:
        hello = self._await_hello()
        if hello is None:
            # Seam spec section 4: `ready` must be the first frame the mod sends,
            # so a rejected handshake writes no byte at all; the host sees the EOF
            # or the timeout and decides. The exit code is the worker's own report.
            with contextlib.suppress(TransportClosed):
                self._transport.close()
            return False
        self._generation = hello.generation
        self._listener = self._listener_factory()
        self._send(
            make_ready(
                mod_id=self._config.mod_id,
                generation=hello.generation,
                session_token=hello.session_token,
                capabilities=READY_CAPABILITIES,
            )
        )
        # No lease yet, so no stream: `paused` means exactly that.
        self._enter("paused")
        return True

    def _await_hello(self) -> Hello | None:
        try:
            message = self._transport.read_message(
                timeout=self._config.hello_timeout_s
            )
        except (ProtocolError, TransportClosed) as exc:
            log.warning("handshake rejected the first read: %s", exc)
            return None
        if message is None:
            log.warning(
                "handshake timed out after %s s", self._config.hello_timeout_s
            )
            return None
        try:
            parsed = parse_host_message(message)
        except MessageError as exc:
            log.warning("handshake rejected the first message: %s", exc)
            return None
        if not isinstance(parsed, Hello):
            log.warning("handshake expected hello, got %r", message.get("type"))
            return None
        return parsed

    def _loop(self) -> int:
        while True:
            message = self._transport.read_message(timeout=self._read_timeout())
            if message is not None:
                outcome = self._handle(message)
                if outcome is not None:
                    return outcome
                # Drain whatever else is already queued before touching audio.
                while (pending := self._transport.read_message(timeout=0.0)) is not None:
                    outcome = self._handle(pending)
                    if outcome is not None:
                        return outcome
            if self._stream_active():
                self._service_audio()

    def _read_timeout(self) -> float:
        return 0.0 if self._stream_active() else IDLE_READ_TIMEOUT

    def _stream_active(self) -> bool:
        """True when a block can be read right now."""
        return self._source is not None and not self._source_exhausted

    # --- host messages ----------------------------------------------------

    def _handle(self, message: dict[str, Any]) -> int | None:
        try:
            parsed = parse_host_message(message)
        except MessageError as exc:
            # Seam spec section 7: a known type with an extra, missing or mistyped
            # field is fatal after `ready`, never a discard.
            raise ProtocolError(f"malformed host message: {exc}") from exc
        if isinstance(parsed, UnknownMessage):
            self._discard(f"unknown message type {parsed.type!r}")
            return None
        if isinstance(parsed, Hello):
            self._on_repeated_hello(parsed)
            return None
        if isinstance(parsed, LeaseGranted):
            self._on_lease_granted(parsed)
            return None
        if isinstance(parsed, LeaseRevoked):
            self._on_lease_revoked(parsed)
            return None
        self._accept()
        if isinstance(parsed, Ping):
            self._send(make_pong(nonce=parsed.nonce))
        elif isinstance(parsed, Quit):
            self._close_source()
            self._send(make_status(state="stopped"))
            self._transport.close()
            return EXIT_OK
        elif isinstance(parsed, Pause):
            self._on_pause()
        elif isinstance(parsed, Resume):
            self._on_resume()
        elif isinstance(parsed, Capture):
            self._on_capture()
        return None

    def _on_repeated_hello(self, message: Hello) -> None:
        """The handshake happens exactly once per launch (seam spec section 4)."""
        if message.generation != self._generation:
            self._discard(f"a hello for generation {message.generation}")
            return
        raise ProtocolError("a second hello after ready")

    def _on_lease_granted(self, message: LeaseGranted) -> None:
        if self._highest_lease is not None and message.lease <= self._highest_lease:
            self._discard(
                f"stale lease_granted {message.lease} "
                f"(highest accepted {self._highest_lease})"
            )
            return
        self._accept()
        if self._lease is not None:
            # Seam spec section 6: the broker grants only when it holds no other
            # owner, so a second live epoch is a host-side protocol violation. The
            # spec does not say what the mod does with it; the worker keeps the
            # lease it holds and reports it with the closed code.
            log.warning(
                "lease_granted %d while lease %d is held", message.lease, self._lease
            )
            self._send(make_error(code="E_PROTOCOL"))
            return
        if self._paused_by_host:
            # Seam v0: a host pause wins over a grant, so hold the epoch and open
            # nothing until `resume` arrives.
            log.info(
                "holding lease %d while the host keeps the worker paused",
                message.lease,
            )
            self._lease = message.lease
            self._highest_lease = message.lease
            self._device = message.device
            return
        if self._open_stream(message.lease, message.device):
            self._enter("listening")

    def _on_lease_revoked(self, message: LeaseRevoked) -> None:
        if is_stale_lease(message.lease, self._lease):
            self._discard(
                f"lease_revoked for lease {message.lease} (current {self._lease!r})"
            )
            return
        self._accept()
        self._abort_capture()
        self._close_source()  # confirmed closed before the release goes out
        self._lease = None
        self._device = None
        self._wake_sent_at = None
        self._reset_listener()
        self._send(make_lease_released(lease=message.lease))
        self._enter("paused")

    def _on_pause(self) -> None:
        was_paused = self._state == "paused" and self._source is None
        self._paused_by_host = True
        if was_paused:
            return  # idempotent: no second close and no duplicate status
        self._abort_capture()
        self._close_source()
        self._reset_listener()
        self._enter("paused")

    def _on_resume(self) -> None:
        self._paused_by_host = False
        if self._state != "paused" or self._lease is None:
            return  # already streaming, or no lease to stream under
        if self._open_stream(self._lease, self._device or ""):
            self._enter("listening")

    def _on_capture(self) -> None:
        if self._lease is None or self._state != "listening":
            log.warning(
                "discarding capture in state %s with lease %r",
                self._state,
                self._lease,
            )
            return
        lease = self._lease
        handoff = self._take_handoff(lease)
        if handoff is not None:
            # The detector consumed the whole utterance, so an instruction spoken
            # in the same breath is already in this segment. Transcribe it now;
            # the host sees the normal capturing sequence either way.
            self._enter("capturing")
            result = self._transcribe(handoff)
            instruction = None if result is None else self._instruction(result[0])
            if result is not None and instruction is not None:
                self._send(
                    make_propose_transcript(
                        lease=lease, text=instruction, confidence=result[1]
                    )
                )
                self._back_to_listening()
                return
            if result is None or not self._stream_active():
                # The failure was already reported as E_MODEL; without a stream
                # there is nothing left to record, so end the capture honestly.
                self._back_to_listening()
                return
            # Only the wake phrase (or nothing usable): record the instruction.
            self._start_capture()
            return
        if not self._stream_active():
            # Recording nothing would leave the host waiting for a transcript.
            log.warning("discarding capture: the audio source is exhausted")
            return
        self._start_capture()
        self._enter("capturing")

    def _start_capture(self) -> None:
        self._capture = []
        self._capture_speech = False
        self._capture_silence_blocks = 0

    def _take_handoff(self, lease: int) -> np.ndarray | None:
        """The wake segment capture may reuse, or None for the recording path.

        The segment must come from the current lease and be fresh on the injected
        clock. It is consumed only when it is actually handed over, so the same
        detection can never feed two captures.
        """
        if not self._config.handoff_enabled or self._transcriber is None:
            return None
        last = self._wake_sent_at
        if last is None or self._pending_lease != lease:
            return None
        age = self._clock() - last
        if age < 0.0 or age > self._config.handoff_max_age_s:
            return None
        listener = self._listener
        take = getattr(listener, "take_pending_segment", None)
        if take is None:
            return None
        segment = take()
        if segment is None or segment.size == 0:
            return None
        return np.asarray(segment, dtype=np.float32)

    def _instruction(self, text: str) -> str | None:
        """Everything after the wake phrase, or None when no instruction remains.

        The remainder is the normalized text (lowercase, accents folded,
        punctuation collapsed to spaces), because `PhraseMatcher` reports offsets
        into that same normalized form.
        """
        if self._matcher is None:
            return None
        normalized = normalize(text)
        match = self._matcher.match(normalized)
        if match is None:
            return None
        rest = normalized[match.end :].strip()
        if len(_WORD.findall(rest)) < 2:
            return None
        return rest

    # --- audio ------------------------------------------------------------

    def _open_stream(self, lease: int, device: str) -> bool:
        """Acquire the stream for `lease`; on failure report and hold no stream."""
        source: FrameSource | None = None
        try:
            source = self._source_factory(device)
            source.open()
        except Exception as exc:  # noqa: BLE001 - any open failure is E_AUDIO_DEVICE
            log.warning("cannot open audio for lease %d: %s", lease, exc)
            if source is not None:
                with contextlib.suppress(Exception):
                    source.close()
            self._send(make_error(code="E_AUDIO_DEVICE"))
            return False
        self._source = source
        self._source_exhausted = False
        self._lease = lease
        self._device = device
        self._highest_lease = (
            lease if self._highest_lease is None else max(self._highest_lease, lease)
        )
        self._reset_listener()
        return True

    def _service_audio(self) -> None:
        source = self._source
        if source is None:
            return
        try:
            block = source.read()
        except Exception as exc:  # noqa: BLE001 - a dead device is E_AUDIO_DEVICE
            log.warning("the audio source failed: %s", exc)
            self._fail_audio("E_AUDIO_DEVICE")
            return
        if block is None:
            if not source.finite:
                # A live source has no end: None means no block was ready within
                # its own timeout. Keep the stream and let the next loop iteration
                # drain the host and read again; the source owns the stall
                # watchdog.
                return
            # A finite source ended. The developer-only WAV source does: stay
            # open and stop reading, so the host's messages still flow.
            log.info("the audio source is exhausted; waiting for the host")
            self._source_exhausted = True
            if self._state == "capturing":
                self._finish_capture()  # the end of the audio ends the utterance
            return
        if self._state == "capturing":
            self._capture_block(block)
        elif self._state == "listening":
            self._listen_block(block, self._clock())

    def _listen_block(self, block: np.ndarray, now: float) -> None:
        listener = self._listener
        if listener is None:
            return
        try:
            detection = listener.feed(block, now=now)
        except Exception as exc:  # noqa: BLE001 - a broken engine is E_MODEL
            log.warning("the wake engine failed: %s", exc)
            self._fail_audio("E_MODEL")
            return
        if detection is None or not self._detection_allowed(now):
            return
        lease = self._lease
        if lease is None:
            return
        self._wake_sent_at = now
        self._pending_lease = lease
        self._send(
            make_wake_detected(
                lease=lease,
                engine=listener.name,
                score=_confidence(detection.confidence),
                ts_ms=int(now * 1000),
            )
        )

    def _detection_allowed(self, now: float) -> bool:
        """Minimal anti-spam: one wake per utterance until capture ends or cooldown.

        T7 owns the real "one detection, at most one turn" policy.
        """
        if self._capture is not None:
            return False
        last = self._wake_sent_at
        return last is None or now - last >= self._config.rearm_cooldown_s

    def _capture_block(self, block: np.ndarray) -> None:
        # Capture limits count blocks, not wall time: one block is 32 ms of audio,
        # so a replayed file behaves exactly like a live stream of the same length.
        capture = self._capture
        if capture is None:
            return
        capture.append(block)
        if rms(block) > CAPTURE_SILENCE_RMS:
            self._capture_speech = True
            self._capture_silence_blocks = 0
        else:
            self._capture_silence_blocks += 1
        if len(capture) >= self._capture_max_blocks:
            self._finish_capture()
        elif (
            self._capture_speech
            and self._capture_silence_blocks >= self._capture_tail_blocks
        ):
            self._finish_capture()

    def _finish_capture(self) -> None:
        blocks, self._capture = self._capture, None
        lease = self._lease
        if blocks is None or lease is None:
            return
        audio: np.ndarray
        if not blocks:
            audio = np.zeros(0, dtype=np.float32)
        elif len(blocks) == 1:
            audio = blocks[0]
        else:
            audio = np.concatenate(blocks)
        # v0 transcribes synchronously in this loop: a slow engine delays `ping`
        # for as long as the inference takes. Threading it is a later task.
        result = self._transcribe(audio)
        if result is not None:
            text, confidence = result
            self._send(make_propose_transcript(lease=lease, text=text, confidence=confidence))
        self._back_to_listening()

    def _transcribe(self, audio: np.ndarray) -> tuple[str, float] | None:
        transcriber = self._transcriber
        if transcriber is None:
            log.warning("a capture finished with no transcriber configured")
            self._send(make_error(code="E_MODEL"))
            return None
        try:
            text, confidence = transcriber.transcribe(audio)
        except Exception as exc:  # noqa: BLE001 - any ASR failure is E_MODEL
            log.warning("the transcriber failed: %s", exc)
            self._send(make_error(code="E_MODEL"))
            return None
        return str(text), _confidence(confidence)

    def _back_to_listening(self) -> None:
        self._wake_sent_at = None  # the utterance is spent: re-arm detection
        self._reset_listener()
        self._enter("listening")

    def _fail_audio(self, code: str) -> None:
        """Report a dead audio or engine path and drop the stream, not the lease.

        Only the host revokes a lease, so the epoch stays as the host last saw it;
        no `lease_released` is sent from here.
        """
        self._send(make_error(code=code))
        self._abort_capture()
        self._close_source()
        self._reset_listener()
        self._enter("paused")

    # --- state helpers ----------------------------------------------------

    def _enter(self, state: str) -> None:
        self._state = state
        self._send(make_status(state=state))

    def _send(self, message: dict[str, Any]) -> None:
        self._transport.write_message(message)

    def _accept(self) -> None:
        """A handled message resets the consecutive-discard counter (spec section 7)."""
        self._consecutive_discards = 0

    def _discard(self, reason: str) -> None:
        """Drop one message; the eighth consecutive discard ends the launch."""
        self._consecutive_discards = min(self._consecutive_discards + 1, DISCARD_LIMIT)
        log.warning(
            "discarding %s (%d/%d consecutive)", reason, self._consecutive_discards, DISCARD_LIMIT
        )
        if self._consecutive_discards >= DISCARD_LIMIT:
            raise ProtocolError(f"{DISCARD_LIMIT} consecutive discards: {reason}")

    def _abort_capture(self) -> None:
        if self._capture is None:
            return
        log.info("aborting the capture")
        self._capture = None
        self._capture_speech = False
        self._capture_silence_blocks = 0

    def _close_source(self) -> None:
        source = self._source
        if source is None:
            return
        self._source = None
        self._source_exhausted = False
        try:
            source.close()
        except Exception as exc:  # noqa: BLE001 - the release must not be blocked
            log.warning("closing the audio source failed: %s", exc)
        with contextlib.suppress(Exception):
            if source.is_open:
                # Never hold `lease_released` hostage to a stuck device: the host
                # kills a worker that takes more than a second to answer.
                log.warning(
                    "the audio source is still open after close(); releasing anyway"
                )

    def _reset_listener(self) -> None:
        self._pending_lease = None
        if self._listener is None:
            return
        try:
            self._listener.reset()
        except Exception as exc:  # noqa: BLE001 - a broken engine must not kill the loop
            log.warning("resetting the wake engine failed: %s", exc)
