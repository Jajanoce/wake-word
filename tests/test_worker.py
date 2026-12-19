"""Behavior tests for the worker state machine (seam v0, S6/S7/S8).

Every test drives `Worker.run()` through the fake host: the host writes framed
messages into a memory pipe, the worker runs on its own thread, and the test only
asserts what the host can observe (messages, exit code, and the audio source's
open/close counters). Timing comes from an injected clock, so nothing here waits
on real audio.
"""

from __future__ import annotations

import dataclasses
import logging
import struct
import threading
import time
from collections import deque

import numpy as np
import pytest

import synth
from fake_host import JOIN_TIMEOUT, SESSION_TOKEN, FakeHost, SourceRig
from wake_worker.detectors import Detection, EnergyDetector
from wake_worker.listener import SimpleSegmentListener
from wake_worker.sources import BLOCK_SAMPLES, SAMPLE_RATE, SourceError
from wake_worker.worker import Worker, WorkerConfig

ENERGY_RMS = 0.02
ENERGY_MIN_MS = 100.0
SEGMENT_MIN_BLOCKS = 4
SEGMENT_MAX_BLOCKS = 96
CAPTURE_CONFIG = WorkerConfig(capture_tail_silence_s=0.1, capture_max_s=2.0)


# --- helpers --------------------------------------------------------------


class FakeClock:
    """A monotonic clock the test owns: every call advances one 32 ms block."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        value = self.now
        self.now += BLOCK_SAMPLES / SAMPLE_RATE
        return value


class FakeTranscriber:
    """Stands in for whisper: records the audio it was given and returns a line."""

    name = "fake"

    def __init__(self, text: str = "hola makise", confidence: float = 0.75) -> None:
        self.text = text
        self.confidence = confidence
        self.audio: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        self.audio.append(audio)
        return self.text, self.confidence


class BoomListener:
    """A listener whose engine explodes on the first block it sees."""

    name = "boom"

    def __init__(self) -> None:
        self.reset_count = 0

    def feed(self, block: np.ndarray, *, now: float):
        raise RuntimeError("detector exploded")

    def reset(self) -> None:
        self.reset_count += 1


class ScriptedTranscriber:
    """Returns one scripted text per call and records the audio it received."""

    name = "scripted"

    def __init__(self, *texts: str, confidence: float = 0.5) -> None:
        self._texts = list(texts)
        self.confidence = confidence
        self.audio: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> tuple[str, float]:
        self.audio.append(np.asarray(audio, dtype=np.float32))
        return (self._texts.pop(0) if self._texts else "recorded"), self.confidence


class PickupListener:
    """Reports scripted detections and keeps a scripted wake segment for handoff."""

    name = "pickup"

    def __init__(
        self,
        segment: np.ndarray | None = None,
        *,
        detections: int = 1,
        keep_on_reset: bool = False,
    ) -> None:
        self.segment = segment
        self.pending = segment
        self.remaining = detections
        self.keep_on_reset = keep_on_reset
        self.resets = 0

    def feed(self, block: np.ndarray, *, now: float):
        if self.remaining <= 0:
            return None
        self.remaining -= 1
        self.pending = self.segment
        return Detection(word="Makise", text="Makise", confidence=1.0, latency_ms=0.0)

    def take_pending_segment(self) -> np.ndarray | None:
        segment, self.pending = self.pending, None
        return segment

    def reset(self) -> None:
        self.resets += 1
        if not self.keep_on_reset:
            self.pending = None


def energy_listener() -> SimpleSegmentListener:
    """The test-only engine stack, wired the way `__main__` wires it."""
    detector = EnergyDetector(ENERGY_RMS, ENERGY_MIN_MS, word="Makise")
    return SimpleSegmentListener(
        detector, ENERGY_RMS, SEGMENT_MIN_BLOCKS, SEGMENT_MAX_BLOCKS
    )


class ControlledSource:
    """A live source whose blocks the test releases explicitly.

    Unlike the scripted source, an empty queue returns None (no block yet) instead
    of an idle silence block, so capture boundaries are exact block counts with no
    race against the worker loop.
    """

    name = "controlled"
    finite = False

    def __init__(self) -> None:
        self._blocks: deque[np.ndarray] = deque()
        self._condition = threading.Condition()
        self._open = False
        self._idle = False
        self.open_count = 0
        self.close_count = 0

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        with self._condition:
            if self._open:
                raise SourceError("source is already open")
            self._open = True
            self.open_count += 1
            self._idle = False
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            if not self._open:
                return
            self._open = False
            self.close_count += 1
            self._blocks.clear()
            self._condition.notify_all()

    def feed(self, block: np.ndarray) -> None:
        with self._condition:
            self._blocks.append(np.asarray(block, dtype=np.float32))
            self._idle = False
            self._condition.notify_all()

    def feed_audio(self, samples: np.ndarray) -> None:
        data = np.asarray(samples, dtype=np.float32)
        for start in range(0, data.size, BLOCK_SAMPLES):
            chunk = data[start : start + BLOCK_SAMPLES]
            if chunk.size < BLOCK_SAMPLES:
                chunk = np.pad(chunk, (0, BLOCK_SAMPLES - chunk.size))
            self.feed(chunk)

    def read(self) -> np.ndarray | None:
        with self._condition:
            if not self._open:
                raise SourceError("read() on a closed source")
            if not self._blocks:
                self._idle = True
                self._condition.notify_all()
                self._condition.wait_for(
                    lambda: bool(self._blocks) or not self._open, timeout=0.005
                )
                if not self._open or not self._blocks:
                    return None
            block = self._blocks.popleft()
            self._idle = False
            return block

    def wait_idle(self, timeout: float = 2.0) -> None:
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._idle or not self._open, timeout
            ):
                raise AssertionError("the worker did not drain the queued audio")


class Rig:
    """One fake host, one worker, one scripted audio factory."""

    def __init__(
        self,
        *,
        config: WorkerConfig | None = None,
        transcriber: object | None = None,
        listener_factory: object | None = None,
        fail_opens: int = 0,
        finite_sources: bool = True,
        source_factory: object | None = None,
    ) -> None:
        self.host = FakeHost()
        if source_factory is None:
            source_factory = SourceRig(
                events=self.host.events, fail_opens=fail_opens, finite=finite_sources
            )
        self.sources = source_factory
        self.config = config if config is not None else CAPTURE_CONFIG
        self.clock = FakeClock()
        self.worker = Worker(
            transport=self.host.worker_transport,
            config=self.config,
            source_factory=self.sources,
            listener_factory=listener_factory or energy_listener,
            transcriber=transcriber,  # type: ignore[arg-type]
            clock=self.clock,
        )
        self.run = self.host.run_worker(self.worker)

    def handshake(self, *, generation: int = 0) -> None:
        self.host.hello(generation=generation)
        self.host.expect("ready")
        assert self.host.expect("status")["state"] == "paused"

    def listen(self, lease: int = 1) -> None:
        self.host.grant(lease)
        assert self.host.expect("status")["state"] == "listening"

    def stop(self) -> None:
        self.host.close()
        self.run.wait(2.0)


@pytest.fixture()
def rig_factory():
    created: list[Rig] = []

    def build(**kwargs: object) -> Rig:
        rig = Rig(**kwargs)  # type: ignore[arg-type]
        created.append(rig)
        return rig

    yield build
    for rig in created:
        rig.stop()


def raw_frame(payload: bytes) -> bytes:
    """Wrap arbitrary bytes in the framing header, bypassing `encode_frame`."""
    return struct.pack(">I", len(payload)) + payload


def blocks(samples: np.ndarray) -> list[np.ndarray]:
    """Split audio into seam-sized float32 blocks, zero-padding the tail."""
    chunks: list[np.ndarray] = []
    for start in range(0, samples.size, BLOCK_SAMPLES):
        chunk = samples[start : start + BLOCK_SAMPLES]
        if chunk.size < BLOCK_SAMPLES:
            chunk = np.pad(chunk, (0, BLOCK_SAMPLES - chunk.size))
        chunks.append(chunk.astype(np.float32))
    return chunks


# --- handshake ------------------------------------------------------------


def test_handshake_answers_ready_then_paused(rig_factory):
    rig = rig_factory()
    rig.host.hello(session_token=SESSION_TOKEN, generation=7)

    ready = rig.host.expect("ready")
    assert ready == {
        "type": "ready",
        "protocol": 1,
        "mod_id": "modora.wake",
        "generation": 7,
        "session_token": SESSION_TOKEN,
        "capabilities": ["audio.frames", "conversation.intent", "status.publish"],
    }
    assert rig.host.expect("status") == {"type": "status", "state": "paused"}

    rig.host.quit()
    assert rig.host.expect("status")["state"] == "stopped"
    assert rig.run.join() == 0


def _hello(host: FakeHost, **fields: object) -> None:
    host.send(
        "hello",
        **{"protocol": 1, "session_token": SESSION_TOKEN, "generation": 0, **fields},
    )


BAD_HANDSHAKES = [
    pytest.param(lambda host: host.send("pause"), 2.0, id="not_a_hello"),
    pytest.param(lambda host: _hello(host, protocol=2), 2.0, id="protocol_two"),
    pytest.param(lambda host: _hello(host, session_token=""), 2.0, id="empty_token"),
    pytest.param(lambda host: _hello(host, session_token=SESSION_TOKEN[:31]), 2.0,
                 id="short_token"),
    pytest.param(lambda host: _hello(host, session_token=SESSION_TOKEN.upper()), 2.0,
                 id="uppercase_token"),
    pytest.param(lambda host: _hello(host, generation=-1), 2.0, id="negative_generation"),
    pytest.param(lambda host: _hello(host, generation="0"), 2.0, id="string_generation"),
    pytest.param(lambda host: host.send("nonsense"), 2.0, id="unknown_type"),
    pytest.param(lambda host: None, 0.05, id="timeout"),
    pytest.param(lambda host: host.close(), 2.0, id="eof"),
    pytest.param(lambda host: host.write_raw(raw_frame(b"\xff\xfe")), 2.0, id="garbage"),
]


@pytest.mark.parametrize("action, hello_timeout", BAD_HANDSHAKES)
def test_a_bad_handshake_is_fatal_before_ready(action, hello_timeout):
    # PROCESS-MOD-SEAM-V0.md section 4: `ready` must be the first frame the mod
    # sends, so a rejected handshake writes nothing at all to stdout.
    host = FakeHost()
    try:
        worker = Worker(
            transport=host.worker_transport,
            config=WorkerConfig(hello_timeout_s=hello_timeout),
            source_factory=SourceRig(),
            listener_factory=energy_listener,
        )
        run = host.run_worker(worker)
        action(host)
        host.expect_nothing(0.05)
        assert run.join() == 3
        assert host.received == [], "the worker wrote before `ready`"
    finally:
        host.close()


# --- lease acquisition ----------------------------------------------------


def test_the_source_is_not_opened_before_a_lease(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.host.ping(11)
    rig.host.expect("pong")
    rig.host.expect_nothing()
    assert rig.sources.calls == []

    rig.host.grant(1)
    assert rig.host.expect("status")["state"] == "listening"
    assert rig.sources.calls == ["default"]
    assert rig.sources.last.open_count == 1
    assert rig.sources.last.close_count == 0


def test_an_open_failure_reports_E_AUDIO_DEVICE_and_a_later_lease_works(rig_factory):
    rig = rig_factory(fail_opens=1)
    rig.handshake()

    rig.host.grant(1)
    assert rig.host.expect("error")["code"] == "E_AUDIO_DEVICE"
    rig.host.expect_nothing()
    assert rig.sources.last.is_open is False
    assert rig.sources.last.open_count == 0

    rig.host.grant(2)
    assert rig.host.expect("status")["state"] == "listening"
    assert len(rig.sources.calls) == 2
    assert rig.sources.last.is_open is True


def test_a_second_lease_while_one_is_held_is_a_conflict(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)

    rig.host.grant(2)
    assert rig.host.expect("error")["code"] == "E_PROTOCOL"
    rig.host.expect_nothing()
    assert rig.sources.last.open_count == 1

    rig.host.revoke(1)
    assert rig.host.expect("lease_released")["lease"] == 1
    assert rig.host.expect("status")["state"] == "paused"


def test_a_stale_lease_number_is_discarded(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(5)

    rig.host.grant(5)
    rig.host.grant(3)
    rig.host.expect_nothing()
    assert len(rig.sources.calls) == 1

    rig.host.revoke(5)
    assert rig.host.expect("lease_released")["lease"] == 5


def test_a_grant_while_the_host_holds_pause_opens_nothing_until_resume(rig_factory):
    rig = rig_factory()
    rig.handshake()

    rig.host.pause()  # already paused: idempotent, so no status and no close
    rig.host.expect_nothing()

    rig.host.grant(2)
    rig.host.expect_nothing()
    assert rig.sources.calls == []

    rig.host.resume()
    assert rig.host.expect("status")["state"] == "listening"
    assert rig.sources.calls == ["default"]
    assert rig.sources.last.open_count == 1


# --- pause, resume, revoke ------------------------------------------------


def test_pause_closes_the_stream_and_resume_reopens_it(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(3)
    first = rig.sources.last
    assert first.close_count == 0

    rig.host.pause()
    assert rig.host.expect("status")["state"] == "paused"
    assert first.close_count == 1
    assert first.is_open is False

    rig.host.resume()
    assert rig.host.expect("status")["state"] == "listening"
    # A stream is acquired through the factory, so resume asks for a new one.
    assert rig.sources.calls == ["default", "default"]
    assert rig.sources.last.open_count == 1
    assert rig.sources.last.is_open is True


def test_repeated_pause_and_resume_are_idempotent(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)
    first = rig.sources.last

    rig.host.pause()
    assert rig.host.expect("status")["state"] == "paused"
    rig.host.pause()
    rig.host.expect_nothing()
    assert first.close_count == 1
    assert len(rig.sources.calls) == 1

    rig.host.resume()
    assert rig.host.expect("status")["state"] == "listening"
    rig.host.resume()
    rig.host.expect_nothing()
    assert len(rig.sources.calls) == 2
    assert rig.sources.last.open_count == 1


def test_resume_without_a_lease_changes_nothing(rig_factory):
    rig = rig_factory()
    rig.handshake()

    rig.host.resume()
    rig.host.expect_nothing()
    assert rig.sources.calls == []
    rig.host.ping(11)
    assert rig.host.expect("pong")["nonce"] == 11


def test_resume_reopens_the_stream_after_a_lost_device(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(2)

    rig.sources.last.fail(SourceError("device unplugged"))
    assert rig.host.expect("error")["code"] == "E_AUDIO_DEVICE"
    assert rig.host.expect("status")["state"] == "paused"

    rig.host.resume()
    assert rig.host.expect("status")["state"] == "listening"
    assert rig.sources.calls == ["default", "default"]
    assert rig.sources.last.is_open is True


def test_revoke_closes_the_stream_before_releasing_within_one_second(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(4)

    started = time.monotonic()
    rig.host.revoke(4, reason="tts")
    released = rig.host.expect("lease_released")
    elapsed = time.monotonic() - started

    assert released == {"type": "lease_released", "lease": 4}
    assert elapsed < 1.0
    assert rig.host.expect("status")["state"] == "paused"
    # The close happened before the release reached the host.
    assert "source.close" in rig.host.events
    assert rig.host.events.index("source.close") < rig.host.events.index(
        "recv:lease_released"
    )
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1


def test_a_non_finite_source_returning_none_keeps_the_stream_and_serves_messages(
    rig_factory,
):
    rig = rig_factory(finite_sources=False)
    rig.handshake()
    rig.listen(1)
    source = rig.sources.last
    source.stop()  # every read is now None: no block yet, not the end

    # Several consecutive Nones: nothing is sent and the stream stays open.
    rig.host.expect_nothing(0.05)
    assert source.is_open is True
    assert source.close_count == 0
    before = source.reads
    assert before > 0

    rig.host.ping(21)
    assert rig.host.expect("pong")["nonce"] == 21
    rig.host.expect_nothing(0.05)  # more iterations after the pong
    assert source.reads > before, "the worker kept reading after a live None"

    rig.host.revoke(1, reason="tts")
    assert rig.host.expect("lease_released")["lease"] == 1
    assert rig.host.expect("status")["state"] == "paused"
    assert source.is_open is False
    assert rig.host.events.index("source.close") < rig.host.events.index(
        "recv:lease_released"
    )


def test_a_finite_source_returning_none_is_still_treated_as_exhausted(
    rig_factory, caplog
):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)
    source = rig.sources.last

    with caplog.at_level(logging.INFO, logger="wake_worker.worker"):
        source.stop()  # the WAV rule: None means the stream ended
        for nonce in (11, 12):
            rig.host.ping(nonce)
            assert rig.host.expect("pong")["nonce"] == nonce

    assert "exhausted" in caplog.text
    assert source.is_open is True
    after_end = source.reads
    rig.host.ping(13)
    assert rig.host.expect("pong")["nonce"] == 13
    assert source.reads == after_end, "a finite source is not read after its end"


def test_a_stale_revoke_is_discarded(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(6)

    rig.host.revoke(5)
    rig.host.expect_nothing()
    assert rig.sources.last.close_count == 0

    rig.host.ping(12)
    assert rig.host.expect("pong")["nonce"] == 12


def test_a_revoke_without_a_lease_is_discarded(rig_factory):
    rig = rig_factory()
    rig.handshake()

    rig.host.revoke(1)
    rig.host.expect_nothing()
    rig.host.ping(1)
    assert rig.host.expect("pong")["nonce"] == 1


# --- ping, discard rules --------------------------------------------------


def _reach(rig: Rig, state: str) -> None:
    rig.handshake()
    if state in ("listening", "capturing"):
        rig.listen(1)
    if state == "capturing":
        rig.host.capture()
        assert rig.host.expect("status")["state"] == "capturing"


@pytest.mark.parametrize("state", ["paused", "listening", "capturing"])
@pytest.mark.parametrize("nonce", [17, 0, 2**64 - 1])
def test_ping_is_answered_in_every_state(rig_factory, state, nonce):
    rig = rig_factory()
    _reach(rig, state)

    rig.host.ping(nonce)
    assert rig.host.expect("pong") == {"type": "pong", "nonce": nonce}
    assert rig.run.alive is True


def test_unknown_types_and_a_foreign_generation_hello_are_discarded_after_ready(
    rig_factory, caplog
):
    # PROCESS-MOD-SEAM-V0.md section 7: UnknownType and StaleGeneration are discards;
    # the session survives them.
    rig = rig_factory()
    rig.handshake(generation=7)

    with caplog.at_level(logging.WARNING, logger="wake_worker.worker"):
        for _ in range(3):
            rig.host.send("nonsense")
        rig.host.hello(session_token=SESSION_TOKEN, generation=6)
        rig.host.expect_nothing(0.25)

    assert len(caplog.records) >= 4
    assert all(record.levelno >= logging.WARNING for record in caplog.records)
    assert rig.sources.calls == []
    rig.host.ping(1)
    assert rig.host.expect("pong")["nonce"] == 1


def test_a_malformed_known_message_is_fatal_after_ready(rig_factory, caplog):
    # PROCESS-MOD-SEAM-V0.md section 7: an extra, missing or mistyped field is a
    # fatal E_PROTOCOL after ready, never a counted discard.
    rig = rig_factory()
    rig.handshake()

    with caplog.at_level(logging.ERROR, logger="wake_worker.worker"):
        rig.host.send("ping", nonce=[])
        assert rig.run.join(JOIN_TIMEOUT) == 2
    assert rig.sources.calls == []


def test_a_repeated_hello_for_the_current_generation_is_fatal(rig_factory):
    # PROCESS-MOD-SEAM-V0.md section 4: the handshake happens exactly once.
    rig = rig_factory()
    rig.handshake(generation=3)

    rig.host.hello(session_token=SESSION_TOKEN, generation=3)
    assert rig.run.join(JOIN_TIMEOUT) == 2


# --- detection ------------------------------------------------------------


def test_a_detection_reports_the_current_lease_and_engine(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(9)

    rig.sources.last.feed_audio(synth.speech_like(0.4))
    wake = rig.host.expect("wake_detected")

    assert wake["lease"] == 9
    assert wake["engine"] == "energy"
    assert 0.0 <= wake["score"] <= 1.0
    assert isinstance(wake["ts_ms"], int) and not isinstance(wake["ts_ms"], bool)
    assert wake["ts_ms"] >= 0


def test_silence_and_room_noise_never_report_a_detection(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(2)

    rig.sources.last.feed_audio(
        np.concatenate([synth.silence(0.3), synth.noise(0.3, amp=0.01)])
    )
    rig.host.expect_nothing(0.25)

    rig.host.ping(11)
    assert rig.host.expect("pong")["nonce"] == 11


def test_one_detection_per_utterance_until_the_cooldown(rig_factory):
    rig = rig_factory()  # default rearm_cooldown_s = 3.0
    rig.handshake()
    rig.listen(1)

    rig.sources.last.feed_audio(
        np.concatenate(
            [
                synth.speech_like(0.3),
                synth.silence(0.2),
                synth.speech_like(0.3),
                synth.silence(0.2),
            ]
        )
    )
    assert rig.host.expect("wake_detected")["lease"] == 1
    rig.host.expect_nothing(0.3)


def test_a_second_utterance_is_reported_after_the_cooldown(rig_factory):
    quick = WorkerConfig(
        capture_tail_silence_s=0.1, capture_max_s=2.0, rearm_cooldown_s=0.0
    )
    rig = rig_factory(config=quick)
    rig.handshake()
    rig.listen(1)

    rig.sources.last.feed_audio(
        np.concatenate(
            [
                synth.speech_like(0.3),
                synth.silence(0.2),
                synth.speech_like(0.3),
                synth.silence(0.2),
            ]
        )
    )
    first = rig.host.expect("wake_detected")
    second = rig.host.expect("wake_detected")
    assert first["lease"] == second["lease"] == 1
    assert second["ts_ms"] >= first["ts_ms"]
    rig.host.expect_nothing(0.2)


# --- capture and transcription -------------------------------------------


def test_capture_transcribes_under_the_current_lease(rig_factory):
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(8)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    transcript = rig.host.expect("propose_transcript")
    assert transcript == {
        "type": "propose_transcript",
        "lease": 8,
        "text": "hola makise",
        "confidence": 0.75,
    }
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1
    assert transcriber.audio[0].size >= BLOCK_SAMPLES
    assert rig.sources.last.is_open is True


def test_default_capture_tail_keeps_an_800ms_pause_inside_one_utterance(rig_factory):
    # The real default WorkerConfig (handoff off) must not cut the instruction at
    # an 800 ms pause: 16 blocks of speech, 25 blocks of silence, 32 blocks of
    # speech and 32 blocks of trailing silence are one 105-block capture.
    config = WorkerConfig(handoff_enabled=False)
    transcriber = FakeTranscriber()
    source = ControlledSource()
    rig = rig_factory(
        config=config,
        transcriber=transcriber,
        source_factory=lambda device: source,
    )
    rig.handshake()
    rig.listen(1)
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"

    first = synth.speech_like(1.0, amp=0.3)[: 16 * BLOCK_SAMPLES]
    pause = np.zeros(25 * BLOCK_SAMPLES, dtype=np.float32)
    second = synth.speech_like(2.0, amp=0.5)[: 32 * BLOCK_SAMPLES]
    tail = np.zeros(32 * BLOCK_SAMPLES, dtype=np.float32)
    expected = np.concatenate([first, pause, second, tail])
    source.feed_audio(expected)
    source.wait_idle()

    transcript = rig.host.expect("propose_transcript")
    assert transcript["lease"] == 1
    assert transcript["text"] == "hola makise"
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1
    captured = transcriber.audio[0]
    assert captured.size == 105 * BLOCK_SAMPLES
    assert np.array_equal(captured, expected)
    second_start = (16 + 25) * BLOCK_SAMPLES
    assert np.any(captured[second_start : second_start + 32 * BLOCK_SAMPLES] != 0)


def test_default_capture_closes_after_exactly_32_silent_blocks(rig_factory):
    # 1.0 s of tail silence is 32 blocks (1.024 s): 31 silent blocks stay inside
    # the capture, and the 32nd closes it with the speech plus all 32 blocks.
    config = WorkerConfig(handoff_enabled=False)
    transcriber = FakeTranscriber()
    source = ControlledSource()
    rig = rig_factory(
        config=config,
        transcriber=transcriber,
        source_factory=lambda device: source,
    )
    rig.handshake()
    rig.listen(1)
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"

    speech = synth.speech_like(1.0)[: 10 * BLOCK_SAMPLES]
    silence = np.zeros(32 * BLOCK_SAMPLES, dtype=np.float32)
    source.feed_audio(np.concatenate([speech, silence[: 31 * BLOCK_SAMPLES]]))
    source.wait_idle()
    rig.host.expect_nothing(0.1)

    source.feed(silence[31 * BLOCK_SAMPLES :])
    source.wait_idle()
    transcript = rig.host.expect("propose_transcript")
    assert transcript["lease"] == 1
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1
    captured = transcriber.audio[0]
    assert captured.size == (10 + 32) * BLOCK_SAMPLES
    assert np.array_equal(captured, np.concatenate([speech, silence])[: captured.size])


def test_default_capture_still_stops_at_the_8s_cap_without_speech(rig_factory):
    config = WorkerConfig(handoff_enabled=False)
    transcriber = FakeTranscriber()
    source = ControlledSource()
    rig = rig_factory(
        config=config,
        transcriber=transcriber,
        source_factory=lambda device: source,
    )
    rig.handshake()
    rig.listen(1)
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"

    source.feed_audio(np.zeros(250 * BLOCK_SAMPLES, dtype=np.float32))
    source.wait_idle()

    transcript = rig.host.expect("propose_transcript")
    assert transcript["lease"] == 1
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1
    assert transcriber.audio[0].size == 250 * BLOCK_SAMPLES


def test_capture_without_a_lease_is_discarded(rig_factory):
    rig = rig_factory()
    rig.handshake()

    rig.host.capture()
    rig.host.expect_nothing()
    assert rig.sources.calls == []
    rig.host.ping(11)
    assert rig.host.expect("pong")["nonce"] == 11


def test_capture_while_paused_is_discarded(rig_factory):
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(1)
    rig.host.pause()
    assert rig.host.expect("status")["state"] == "paused"

    rig.host.capture()
    rig.host.expect_nothing(0.25)
    assert transcriber.audio == []
    assert rig.sources.last.is_open is False


def test_capture_without_a_transcriber_reports_E_MODEL(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.3))

    assert rig.host.expect("error")["code"] == "E_MODEL"
    assert rig.host.expect("status")["state"] == "listening"
    assert rig.sources.last.is_open is True


def test_a_revoke_mid_capture_never_proposes_a_transcript(rig_factory):
    slow = WorkerConfig(capture_tail_silence_s=0.1, capture_max_s=5.0)
    transcriber = FakeTranscriber()
    rig = rig_factory(config=slow, transcriber=transcriber)
    rig.handshake()
    rig.listen(3)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.host.revoke(3)

    assert rig.host.expect("lease_released")["lease"] == 3
    assert rig.host.expect("status")["state"] == "paused"
    rig.host.expect_nothing(0.25)
    assert transcriber.audio == []
    assert "propose_transcript" not in [m.get("type") for m in rig.host.received]


def test_a_pause_mid_capture_never_proposes_a_transcript(rig_factory):
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(1)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.host.pause()

    assert rig.host.expect("status")["state"] == "paused"
    rig.host.expect_nothing(0.25)
    assert transcriber.audio == []


def test_capture_is_discarded_once_the_stream_has_ended(rig_factory):
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(1)

    rig.sources.last.stop()
    # Two round trips guarantee the worker has read past the end of the stream.
    for _ in range(2):
        rig.host.ping(11)
        assert rig.host.expect("pong")["nonce"] == 11

    rig.host.capture()
    rig.host.expect_nothing(0.25)
    assert transcriber.audio == []


def test_the_end_of_the_stream_ends_a_running_capture(rig_factory):
    slow = WorkerConfig(capture_tail_silence_s=5.0, capture_max_s=5.0)
    transcriber = FakeTranscriber()
    rig = rig_factory(config=slow, transcriber=transcriber)
    rig.handshake()
    rig.listen(1)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.stop()

    assert rig.host.expect("propose_transcript")["lease"] == 1
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1


# --- wake-utterance handoff ----------------------------------------------


def wake_segment() -> np.ndarray:
    return np.linspace(0.01, 0.2, 1600, dtype=np.float32)


def test_capture_hands_off_the_wake_segment_and_proposes_the_instruction(rig_factory):
    # T7: the detector consumed the whole wake utterance, so the instruction is
    # already inside the segment. Capture must reuse it instead of recording the
    # silence that follows, and it must not open a new recording.
    segment = wake_segment()
    transcriber = ScriptedTranscriber(" Makise, abre la ventana por favor.")
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    assert rig.host.expect("wake_detected")["lease"] == 1

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    transcript = rig.host.expect("propose_transcript")

    assert transcript == {
        "type": "propose_transcript",
        "lease": 1,
        "text": "abre la ventana por favor",
        "confidence": 0.5,
    }
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1
    assert np.array_equal(transcriber.audio[0], segment)
    # ADR P-A6: one detection is at most one turn, and the mod never asks for
    # the turn itself (the spec only defines `request_turn`, not a worker use).
    assert "request_turn" not in [message.get("type") for message in rig.host.received]


def test_a_wake_only_transcript_falls_back_to_recording(rig_factory):
    segment = wake_segment()
    transcriber = ScriptedTranscriber("Makise.", "abre la ventana por favor")
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    transcript = rig.host.expect("propose_transcript")
    assert transcript["text"] == "abre la ventana por favor"
    assert transcript["lease"] == 1
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 2


def test_a_stale_wake_segment_falls_back_to_recording(rig_factory):
    segment = wake_segment()
    transcriber = ScriptedTranscriber("abre la ventana por favor")
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")

    rig.clock.now += 10.0  # handoff_max_age_s is 5 s
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    assert rig.host.expect("propose_transcript")["text"] == "abre la ventana por favor"
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1  # the stale segment was never transcribed


def test_a_wake_segment_from_a_previous_lease_is_not_reused(rig_factory):
    # The listener here deliberately keeps its pending segment across `reset`,
    # so the worker's own lease tag is what refuses the old audio.
    segment = wake_segment()
    transcriber = ScriptedTranscriber("abre la ventana por favor")
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment, keep_on_reset=True),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")
    rig.host.revoke(1)
    rig.host.expect("lease_released")
    rig.host.expect("status")
    rig.host.grant(2)
    assert rig.host.expect("status")["state"] == "listening"

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    assert rig.host.expect("propose_transcript")["text"] == "abre la ventana por favor"
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1


def test_wake_handoff_off_records_the_capture(rig_factory):
    config = dataclasses.replace(CAPTURE_CONFIG, handoff_enabled=False)
    segment = wake_segment()
    transcriber = ScriptedTranscriber("abre la ventana por favor")
    rig = rig_factory(
        config=config,
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    assert rig.host.expect("propose_transcript")["text"] == "abre la ventana por favor"
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 1


def test_a_consumed_wake_segment_is_never_proposed_twice(rig_factory):
    segment = wake_segment()
    transcriber = ScriptedTranscriber(
        "Makise, abre la ventana por favor", "pon música tranquila"
    )
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    assert rig.host.expect("propose_transcript")["text"] == "abre la ventana por favor"
    assert rig.host.expect("status")["state"] == "listening"

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))

    assert rig.host.expect("propose_transcript")["text"] == "pon música tranquila"
    assert rig.host.expect("status")["state"] == "listening"
    assert len(transcriber.audio) == 2


# --- one detection, at most one turn (audit) ------------------------------


def test_a_second_capture_while_capturing_is_discarded(rig_factory):
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(1)

    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.host.capture()  # a host mistake, not a second turn
    rig.host.expect_nothing(0.2)

    rig.sources.last.feed_audio(synth.speech_like(0.5))
    assert rig.host.expect("propose_transcript")["lease"] == 1
    assert rig.host.expect("status")["state"] == "listening"
    states = [m["state"] for m in rig.host.received if m.get("type") == "status"]
    assert states.count("capturing") == 1
    assert len(transcriber.audio) == 1


def test_a_tts_revoke_discards_the_pending_wake_segment(rig_factory):
    # Section 6: while a revoke is pending nothing audio-derived is accepted, and
    # audio received before the revoke must never surface afterwards.
    segment = wake_segment()
    transcriber = ScriptedTranscriber("abre la ventana por favor")
    rig = rig_factory(
        transcriber=transcriber,
        listener_factory=lambda: PickupListener(segment),
    )
    rig.handshake()
    rig.listen(1)
    rig.host.expect("wake_detected")

    rig.host.revoke(1, reason="tts")
    assert rig.host.expect("lease_released")["lease"] == 1
    assert rig.host.expect("status")["state"] == "paused"
    rig.host.expect_nothing(0.2)
    assert transcriber.audio == []
    assert "propose_transcript" not in [m.get("type") for m in rig.host.received]

    rig.host.grant(2)
    assert rig.host.expect("status")["state"] == "listening"
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.5))
    assert rig.host.expect("propose_transcript")["lease"] == 2
    assert len(transcriber.audio) == 1


def test_the_worker_never_requests_a_turn(rig_factory):
    # The spec defines `request_turn` but the D2 capture flow is
    # wake_detected -> capture -> propose_transcript; the facade decides the turn.
    transcriber = FakeTranscriber()
    rig = rig_factory(transcriber=transcriber)
    rig.handshake()
    rig.listen(1)

    rig.sources.last.feed_audio(synth.speech_like(0.4))
    assert rig.host.expect("wake_detected")["lease"] == 1
    rig.host.capture()
    assert rig.host.expect("status")["state"] == "capturing"
    rig.sources.last.feed_audio(synth.speech_like(0.4))
    rig.host.expect("propose_transcript")

    assert "request_turn" not in [m.get("type") for m in rig.host.received]


# --- shutdown -------------------------------------------------------------


def test_quit_stops_the_worker_and_closes_the_stream(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)

    rig.host.quit()
    assert rig.host.expect("status")["state"] == "stopped"
    assert rig.run.join() == 0
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1


def test_eof_shuts_the_worker_down_cleanly(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)

    rig.host.close()
    assert rig.run.join() == 0
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1


def test_a_fatal_frame_after_ready_exits_with_code_two(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(1)

    rig.host.write_raw(raw_frame(b"\xff\xfe"))
    assert rig.run.join(JOIN_TIMEOUT) == 2
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1


# --- audio and engine failures -------------------------------------------


def test_a_source_read_failure_reports_E_AUDIO_DEVICE_and_keeps_the_lease(rig_factory):
    rig = rig_factory()
    rig.handshake()
    rig.listen(2)

    rig.sources.last.fail(SourceError("device unplugged"))
    assert rig.host.expect("error")["code"] == "E_AUDIO_DEVICE"
    assert rig.host.expect("status")["state"] == "paused"
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1

    # The host still owns the epoch: only a host revoke releases it.
    rig.host.revoke(2)
    assert rig.host.expect("lease_released")["lease"] == 2


def test_a_listener_failure_reports_E_MODEL(rig_factory):
    rig = rig_factory(listener_factory=BoomListener)
    rig.handshake()
    rig.listen(1)

    assert rig.host.expect("error")["code"] == "E_MODEL"
    assert rig.host.expect("status")["state"] == "paused"
    assert rig.sources.last.is_open is False
    assert rig.sources.last.close_count == 1


# --- the placeholder segmenter -------------------------------------------


def test_the_segmenter_hands_a_finished_segment_to_the_detector():
    listener = SimpleSegmentListener(
        EnergyDetector(ENERGY_RMS, ENERGY_MIN_MS, word="Makise"), ENERGY_RMS, 4, 96
    )
    audio = blocks(np.concatenate([synth.speech_like(0.3), synth.silence(0.1)]))
    found = [
        detection
        for block in audio
        if (detection := listener.feed(block, now=0.0)) is not None
    ]
    assert len(found) == 1
    assert found[0].word == "Makise"


def test_the_segmenter_drops_a_segment_shorter_than_its_minimum():
    listener = SimpleSegmentListener(
        EnergyDetector(ENERGY_RMS, ENERGY_MIN_MS), ENERGY_RMS, 8, 96
    )
    audio = blocks(np.concatenate([synth.speech_like(0.1), synth.silence(0.1)]))
    assert [listener.feed(block, now=0.0) for block in audio] == [None] * len(audio)


def test_the_segmenter_flushes_at_its_maximum_and_reset_forgets_the_segment():
    listener = SimpleSegmentListener(
        EnergyDetector(ENERGY_RMS, ENERGY_MIN_MS), ENERGY_RMS, 4, 6
    )
    results = [listener.feed(block, now=0.0) for block in blocks(synth.speech_like(0.5))]
    assert results[5] is not None  # the sixth loud block closes the segment
    assert sum(result is not None for result in results) >= 1

    listener.reset()
    assert listener.feed(np.zeros(BLOCK_SAMPLES, dtype=np.float32), now=0.0) is None


def test_the_segmenter_is_a_listener_and_exposes_the_engine_name():
    from wake_worker.listener import Listener

    listener = SimpleSegmentListener(
        EnergyDetector(ENERGY_RMS, ENERGY_MIN_MS), ENERGY_RMS, 4, 96
    )
    assert isinstance(listener, Listener)
    assert listener.name == "energy"
