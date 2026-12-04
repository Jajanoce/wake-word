"""Conformance tests against the frozen process-mod seam v0.

The contract is `coordination/PROCESS-MOD-SEAM-V0.md` at
`2a41b5b354b176803a0e608f075cac2132ea115c`. Vectors and closed sets come from
`seam_vectors.py`, which copies them out of the spec, so nothing here can pass by
agreeing with the implementation it checks.

Each test names the section it pins, e.g. `# PROCESS-MOD-SEAM-V0.md section 5.3`.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

import seam_vectors as v
from fake_host import FakeHost, SourceRig
from wake_worker import protocol as p
from wake_worker.transport import MemoryTransport, StdioTransport, TransportClosed
from wake_worker.worker import Worker, WorkerConfig


# --- Appendix A: the 17 golden vectors, byte for byte ---------------------


def build_from_fields(message: dict[str, Any]) -> dict[str, Any]:
    """Rebuild one vector through the protocol builder of its type."""
    type_ = message["type"]
    makers = {
        "hello": lambda m: p.make_hello(
            session_token=m["session_token"], generation=m["generation"]
        ),
        "lease_granted": lambda m: p.make_lease_granted(
            lease=m["lease"], device=m["device"], sample_rate=m["sample_rate"]
        ),
        "lease_revoked": lambda m: p.make_lease_revoked(
            lease=m["lease"], reason=m["reason"]
        ),
        "capture": lambda m: p.make_capture(),
        "pause": lambda m: p.make_pause(),
        "resume": lambda m: p.make_resume(),
        "quit": lambda m: p.make_quit(),
        "ping": lambda m: p.make_ping(nonce=m["nonce"]),
        "ready": lambda m: p.make_ready(
            mod_id=m["mod_id"],
            generation=m["generation"],
            session_token=m["session_token"],
            capabilities=m["capabilities"],
        ),
        "status": lambda m: p.make_status(state=m["state"]),
        "wake_detected": lambda m: p.make_wake_detected(
            lease=m["lease"], engine=m["engine"], score=m["score"], ts_ms=m["ts_ms"]
        ),
        "propose_transcript": lambda m: p.make_propose_transcript(
            lease=m["lease"], text=m["text"], confidence=m["confidence"]
        ),
        "request_turn": lambda m: p.make_request_turn(lease=m["lease"]),
        "cancel_own_request": lambda m: p.make_cancel_own_request(lease=m["lease"]),
        "pong": lambda m: p.make_pong(nonce=m["nonce"]),
        "error": lambda m: p.make_error(code=m["code"]),
        "lease_released": lambda m: p.make_lease_released(lease=m["lease"]),
    }
    return makers[type_](message)


ALL_VECTORS = [("host", vector) for vector in v.HOST_VECTORS] + [
    ("mod", vector) for vector in v.MOD_VECTORS
]


# PROCESS-MOD-SEAM-V0.md section 13: reproduce the 17 vectors byte for byte.
@pytest.mark.parametrize(
    "direction, vector",
    ALL_VECTORS,
    ids=[vector[1].split('"type":"')[1].split('"')[0] for _, vector in ALL_VECTORS],
)
def test_each_golden_vector_decodes_and_re_encodes_to_its_literal_bytes(direction, vector):
    literal = v.wire(vector)
    assert literal[: v.HEADER_BYTES] == len(literal[v.HEADER_BYTES:]).to_bytes(
        4, "big"
    )
    assert int(literal[:4].hex(), 16) == vector[0]

    decoded = p.FrameDecoder().feed(literal)
    assert decoded == [json.loads(vector[1])]
    message = decoded[0]

    assert p.encode_frame(message) == literal
    assert build_from_fields(message) == message
    parsed = (
        p.parse_host_message(message)
        if direction == "host"
        else p.parse_mod_message(message)
    )
    assert isinstance(parsed, p.UnknownMessage) is False


def test_the_four_fieldless_vectors_are_exactly_type_only():
    # PROCESS-MOD-SEAM-V0.md section 5.1: canonical encoding of the four.
    for vector, type_ in zip(v.HOST_VECTORS[3:7], ("capture", "pause", "resume", "quit")):
        assert v.wire(vector)[4:] == f'{{"type":"{type_}"}}'.encode()


def test_appendix_a_declares_eight_host_and_nine_mod_vectors():
    # PROCESS-MOD-SEAM-V0.md Appendix A: 17 vectors in total.
    assert len(v.HOST_VECTORS) == 8
    assert len(v.MOD_VECTORS) == 9
    assert {json.loads(vector[1])["type"] for vector in v.HOST_VECTORS} == set(
        v.HOST_MESSAGE_TYPES
    )
    assert {json.loads(vector[1])["type"] for vector in v.MOD_VECTORS} == set(
        v.MOD_MESSAGE_TYPES
    )


# --- closed sets and constants -------------------------------------------


def test_the_closed_sets_equal_the_spec_exactly():
    # PROCESS-MOD-SEAM-V0.md sections 5.1, 5.2, 5.3 and 11.
    assert set(p.CAPABILITIES) == set(v.CAPABILITIES)
    assert len(p.CAPABILITIES) == 3
    assert set(p.STATUS_STATES) == set(v.STATUS_STATES)
    assert len(p.STATUS_STATES) == 4
    assert set(p.LEASE_REVOKE_REASONS) == set(v.REVOKE_REASONS)
    assert len(p.LEASE_REVOKE_REASONS) == 4
    assert tuple(p.ERROR_CODES) == v.ERROR_CODES
    assert p.HOST_MESSAGE_TYPES == frozenset(v.HOST_MESSAGE_TYPES)
    assert p.MOD_MESSAGE_TYPES == frozenset(v.MOD_MESSAGE_TYPES)


def test_the_closed_numeric_bounds_and_deadline_equal_the_spec():
    # PROCESS-MOD-SEAM-V0.md sections 3, 4, 5 and 6.
    assert p.PROTOCOL_VERSION == v.PROTOCOL_VERSION
    assert p.HEADER_SIZE == v.HEADER_BYTES
    assert p.MIN_PAYLOAD_SIZE == v.MIN_PAYLOAD_BYTES
    assert p.MAX_PAYLOAD_SIZE == v.MAX_PAYLOAD_BYTES
    assert p.TOKEN_CHARS == v.TOKEN_CHARS
    assert p.MAX_MOD_ID_BYTES == v.MAX_MOD_ID_BYTES
    assert p.MAX_DEVICE_BYTES == v.MAX_DEVICE_BYTES
    assert p.MAX_ENGINE_BYTES == v.MAX_ENGINE_BYTES
    assert p.MAX_TEXT_BYTES == v.MAX_TEXT_BYTES
    assert p.SAMPLE_RATE_MIN == v.SAMPLE_RATE_MIN
    assert p.SAMPLE_RATE_MAX == v.SAMPLE_RATE_MAX
    assert p.U64_MAX == v.U64_MAX
    assert p.U32_MAX == v.U32_MAX
    assert p.DISCARD_LIMIT == v.DISCARD_LIMIT
    assert p.LEASE_RELEASE_DEADLINE_S == v.LEASE_RELEASE_DEADLINE_S


# --- section 3: framing limits -------------------------------------------


@pytest.mark.parametrize("length", [0, v.MAX_PAYLOAD_BYTES + 1])
def test_a_length_outside_one_and_max_is_rejected_before_reading_a_payload(length):
    # PROCESS-MOD-SEAM-V0.md section 3: reject 0 and > 65,536 before allocating.
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(length.to_bytes(4, "big"))


def test_a_max_payload_frame_is_accepted_and_an_oversize_encode_writes_nothing():
    # PROCESS-MOD-SEAM-V0.md section 3: 1..65,536 inclusive.
    message = {"type": "x", "pad": "a" * (v.MAX_PAYLOAD_BYTES - len('{"type":"x","pad":""}'))}
    encoded = p.encode_frame(message)
    assert len(encoded) == v.HEADER_BYTES + v.MAX_PAYLOAD_BYTES
    assert p.FrameDecoder().feed(encoded) == [message]
    with pytest.raises(p.ProtocolError):
        p.encode_frame({"type": "x", "pad": "a" * v.MAX_PAYLOAD_BYTES})


@pytest.mark.parametrize(
    "payload",
    [b"[]", b"null", b"{}", b'{"type":1}', b'{"type":"pong","type":"future","nonce":1}'],
    ids=["array", "null", "no_type", "int_type", "duplicate_type"],
)
def test_a_non_object_missing_or_non_string_type_is_fatal_at_the_decoder(payload):
    # PROCESS-MOD-SEAM-V0.md section 7: malformed framing is fatal in either phase.
    with pytest.raises(p.ProtocolError):
        p.FrameDecoder().feed(v.frame(payload))


def test_a_duplicate_key_frame_is_fatal():
    # PROCESS-MOD-SEAM-V0.md section 5: a duplicate field is malformed.
    with pytest.raises(p.ProtocolError):
        p.FrameDecoder().feed(v.frame(b'{"type":"quit","type":"quit"}'))


# --- sections 5 and 7: malformed known messages --------------------------

MALFORMED = [
    # host -> mod
    ("host", {"type": "hello", "protocol": 1, "session_token": v.TOKEN, "generation": 7, "extra": 1}),
    ("host", {"type": "hello", "protocol": 1, "session_token": v.TOKEN}),
    ("host", {"type": "hello", "protocol": 1, "session_token": v.TOKEN.upper(), "generation": 7}),
    ("host", {"type": "hello", "protocol": 1, "session_token": v.TOKEN[:31], "generation": 7}),
    ("host", {"type": "hello", "protocol": 1, "session_token": v.TOKEN, "generation": -1}),
    ("host", {"type": "hello", "protocol": 2, "session_token": v.TOKEN, "generation": 7}),
    ("host", {"type": "capture", "lease": 9}),
    ("host", {"type": "quit", "extra": False}),
    ("host", {"type": "lease_granted", "lease": 9, "device": "default", "sample_rate": 7999}),
    ("host", {"type": "lease_granted", "lease": 9, "device": "default", "sample_rate": 48001}),
    ("host", {"type": "lease_granted", "lease": 9, "device": "d" * 129, "sample_rate": 16000}),
    ("host", {"type": "lease_granted", "lease": -1, "device": "default", "sample_rate": 16000}),
    ("host", {"type": "lease_revoked", "lease": 9, "reason": "other"}),
    ("host", {"type": "ping", "nonce": "4"}),
    ("host", {"type": "ping"}),
    # mod -> host
    ("mod", {"type": "ready", "protocol": 1, "mod_id": "Fixture", "generation": 7,
             "session_token": v.TOKEN, "capabilities": []}),
    ("mod", {"type": "ready", "protocol": 1, "mod_id": "single", "generation": 7,
             "session_token": v.TOKEN, "capabilities": []}),
    ("mod", {"type": "ready", "protocol": 1, "mod_id": v.MOD_ID, "generation": 7,
             "session_token": v.TOKEN, "capabilities": ["audio.frames", "audio.frames"]}),
    ("mod", {"type": "ready", "protocol": 1, "mod_id": v.MOD_ID, "generation": 7,
             "session_token": v.TOKEN,
             "capabilities": ["audio.frames", "conversation.intent", "status.publish", "audio.frames"]}),
    ("mod", {"type": "ready", "protocol": 1, "mod_id": v.MOD_ID, "generation": 7,
             "session_token": v.TOKEN, "capabilities": ["bubble.visibility"]}),
    ("mod", {"type": "ready", "protocol": 1, "mod_id": v.MOD_ID, "generation": 7,
             "session_token": v.TOKEN, "capabilities": [], "extra": 0}),
    ("mod", {"type": "status", "state": "tts-suspended"}),
    ("mod", {"type": "status", "state": "capturing", "lease": 1}),
    ("mod", {"type": "wake_detected", "lease": 9, "engine": "dummy", "score": 1.5, "ts_ms": 3}),
    ("mod", {"type": "wake_detected", "lease": 9, "engine": "e" * 65, "score": 0.5, "ts_ms": 3}),
    ("mod", {"type": "wake_detected", "lease": 9, "engine": "dummy", "score": 0.5, "ts_ms": -1}),
    ("mod", {"type": "propose_transcript", "lease": 9, "text": "hola", "confidence": -0.1}),
    ("mod", {"type": "propose_transcript", "lease": 9, "text": "t" * 8193, "confidence": 1.0}),
    ("mod", {"type": "request_turn", "lease": 9, "extra": 1}),
    ("mod", {"type": "pong", "nonce": "4"}),
    ("mod", {"type": "pong", "nonce": 0, "extra": False}),
    ("mod", {"type": "error", "code": "E_OTHER"}),
    ("mod", {"type": "error", "code": "internal"}),
]


@pytest.mark.parametrize(
    "direction, message", MALFORMED, ids=[f"{d}-{i}" for i, (d, _) in enumerate(MALFORMED)]
)
def test_a_known_message_with_a_bad_field_is_rejected(direction, message):
    # PROCESS-MOD-SEAM-V0.md section 7: extra, missing or mistyped field.
    parse = p.parse_host_message if direction == "host" else p.parse_mod_message
    with pytest.raises(p.MessageError) as excinfo:
        parse(message)
    assert not isinstance(excinfo.value, p.ProtocolError)


@pytest.mark.parametrize("direction", ["host", "mod"])
def test_an_unknown_type_is_directional_and_not_an_error(direction):
    # PROCESS-MOD-SEAM-V0.md section 7: only a type unknown for that direction.
    message = {"type": "pong", "nonce": 4} if direction == "host" else {"type": "hello"}
    parse = p.parse_host_message if direction == "host" else p.parse_mod_message
    parsed = parse(message)
    assert isinstance(parsed, p.UnknownMessage)
    assert parsed.type == message["type"]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf"), 10**400])
def test_a_non_finite_score_is_malformed(score):
    # PROCESS-MOD-SEAM-V0.md section 5.2: finite f64 in 0..1, 1e999 included.
    with pytest.raises(p.MessageError):
        p.parse_mod_message(
            {"type": "wake_detected", "lease": 9, "engine": "d", "score": score, "ts_ms": 3}
        )


def test_the_one_e999_rendering_decodes_to_a_rejected_score():
    # PROCESS-MOD-SEAM-V0.md section 5.2: `1e999` is malformed.
    decoded = p.FrameDecoder().feed(
        v.frame(b'{"type":"wake_detected","lease":9,"engine":"d","score":1e999,"ts_ms":3}')
    )
    with pytest.raises(p.MessageError):
        p.parse_mod_message(decoded[0])


@pytest.mark.parametrize("field, limit", [("engine", 64), ("text", 8192)])
def test_string_bounds_count_utf8_bytes_not_characters(field, limit):
    # PROCESS-MOD-SEAM-V0.md section 5.2: bounds are UTF-8 bytes ("é" is two).
    message = (
        {"type": "wake_detected", "lease": 9, "engine": "dummy", "score": 0.5, "ts_ms": 3}
        if field == "engine"
        else {"type": "propose_transcript", "lease": 9, "text": "hola", "confidence": 1.0}
    )
    assert p.parse_mod_message({**message, field: "é" * (limit // 2)}) is not None
    with pytest.raises(p.MessageError):
        p.parse_mod_message({**message, field: "é" * (limit // 2 + 1)})


def test_the_device_bound_counts_utf8_bytes():
    # PROCESS-MOD-SEAM-V0.md section 5.1: device is at most 128 UTF-8 bytes.
    assert p.make_lease_granted(lease=9, device="é" * 64)["device"] == "é" * 64
    with pytest.raises(p.MessageError):
        p.make_lease_granted(lease=9, device="é" * 65)


@pytest.mark.parametrize("rate", [v.SAMPLE_RATE_MIN, v.SAMPLE_RATE_MAX])
def test_the_sample_rate_range_is_inclusive(rate):
    # PROCESS-MOD-SEAM-V0.md section 5.1: sample_rate u32, 8,000..48,000.
    assert p.make_lease_granted(lease=9, device="default", sample_rate=rate)[
        "sample_rate"
    ] == rate


def test_lease_generation_stage_and_ts_are_u64_with_zero_allowed():
    # PROCESS-MOD-SEAM-V0.md sections 4 and 5: u64, no fixed starting value.
    assert p.make_lease_granted(lease=0, device="default")["lease"] == 0
    assert p.make_lease_granted(lease=v.U64_MAX, device="default")["lease"] == v.U64_MAX
    assert p.make_hello(session_token=v.TOKEN, generation=v.U64_MAX)["generation"] == v.U64_MAX
    assert p.make_wake_detected(
        lease=v.U64_MAX, engine="e", score=0.0, ts_ms=v.U64_MAX
    )["ts_ms"] == v.U64_MAX
    for bad in (v.U64_MAX + 1, -1, True, 1.0):
        with pytest.raises(p.MessageError):
            p.make_lease_granted(lease=bad, device="default")
        with pytest.raises(p.MessageError):
            p.make_hello(session_token=v.TOKEN, generation=bad)


@pytest.mark.parametrize("nonce", [0, 4, v.U64_MAX])
def test_a_ping_nonce_is_a_u64_integer(nonce):
    # PROCESS-MOD-SEAM-V0.md section 5.1: ping{nonce} u64.
    assert p.parse_host_message({"type": "ping", "nonce": nonce}) == p.Ping(nonce=nonce)
    assert p.make_ping(nonce=nonce) == {"type": "ping", "nonce": nonce}


def test_a_mod_id_is_a_valid_v1_id_of_at_most_255_bytes():
    # PROCESS-MOD-SEAM-V0.md sections 4 and 11.
    assert p.is_valid_mod_id("fixture.worker")
    assert p.is_valid_mod_id("a." + "b" * 253)  # 255 bytes
    for bad in ("single", "", "a..b", "A.b", "a.b-", "-a.b", "a" * 256 + ".b"):
        assert p.is_valid_mod_id(bad) is False
        with pytest.raises(p.MessageError):
            p.make_ready(
                mod_id=bad, generation=0, session_token=v.TOKEN, capabilities=[]
            )


def test_the_worker_default_mod_id_is_a_valid_v1_id():
    # PROCESS-MOD-SEAM-V0.md section 4: `ready` must be well-formed, always.
    assert p.is_valid_mod_id(WorkerConfig().mod_id)


# --- section 12: the canonical transcript on the worker ------------------


class SilentListener:
    """A listener that never fires; the transcript only needs a valid seam."""

    name = "silent"

    def feed(self, block: Any, *, now: float) -> None:
        return None

    def reset(self) -> None:
        return None


class RecordingTransport:
    """Delegates to a real transport and records the exact bytes written."""

    def __init__(self, inner: MemoryTransport) -> None:
        self.inner = inner
        self.frames: list[bytes] = []

    def read_message(self, timeout: float | None) -> dict[str, Any] | None:
        return self.inner.read_message(timeout)

    def write_message(self, msg: dict[str, Any]) -> None:
        self.frames.append(p.encode_frame(msg))
        self.inner.write_message(msg)

    def close(self) -> None:
        self.inner.close()


class TranscriptRig:
    def __init__(self) -> None:
        self.host = FakeHost()
        self.transport = RecordingTransport(self.host.worker_transport)
        self.worker = Worker(
            transport=self.transport,
            config=WorkerConfig(mod_id=v.MOD_ID, hello_timeout_s=2.0),
            source_factory=SourceRig(),
            listener_factory=SilentListener,
            clock=lambda: 0.0,
        )
        self.run = self.host.run_worker(self.worker)

    def send(self, vector: tuple[int, str]) -> None:
        self.host.write_raw(v.wire(vector))

    def stop(self) -> None:
        self.host.close()


def status(state: str) -> bytes:
    return p.encode_frame(p.make_status(state=state))


def test_the_handshake_ping_and_revoke_steps_are_the_literal_vectors():
    # PROCESS-MOD-SEAM-V0.md section 12, steps 1, 2, 7, 8 plus the ping example.
    rig = TranscriptRig()
    try:
        rig.send(v.HOST_VECTORS[0])  # hello
        rig.send(v.HOST_VECTORS[7])  # ping nonce 4
        rig.send(v.HOST_VECTORS[1])  # lease_granted 9
        rig.send(v.HOST_VECTORS[2])  # lease_revoked tts
        rig.send(v.HOST_VECTORS[4])  # pause
        rig.send(v.HOST_VECTORS[6])  # quit
        assert rig.run.join() == 0
    finally:
        rig.stop()
    assert rig.transport.frames == [
        v.wire(v.MOD_VECTORS[0]),  # ready, first frame, echoed token
        status("paused"),
        v.wire(v.MOD_VECTORS[6]),  # pong{nonce:4}
        v.wire(v.MOD_VECTORS[1]),  # status listening
        v.wire(v.MOD_VECTORS[8]),  # lease_released{lease:9}
        status("paused"),
        status("stopped"),
    ]


def test_pause_resume_and_capture_keep_the_epoch_and_release_it_in_order():
    # PROCESS-MOD-SEAM-V0.md sections 5.1, 6 and 12, steps 3, 5, 7, 8.
    rig = TranscriptRig()
    try:
        rig.send(v.HOST_VECTORS[0])  # hello
        rig.send(v.HOST_VECTORS[1])  # lease_granted 9
        rig.send(v.HOST_VECTORS[4])  # pause
        rig.send(v.HOST_VECTORS[5])  # resume
        rig.send(v.HOST_VECTORS[3])  # capture (no payload)
        rig.send(v.HOST_VECTORS[2])  # lease_revoked tts
        rig.send(v.HOST_VECTORS[6])  # quit
        assert rig.run.join() == 0
    finally:
        rig.stop()
    assert rig.transport.frames == [
        v.wire(v.MOD_VECTORS[0]),  # ready
        status("paused"),
        v.wire(v.MOD_VECTORS[1]),  # status listening
        status("paused"),
        status("listening"),
        status("capturing"),
        v.wire(v.MOD_VECTORS[8]),  # lease_released before any status
        status("paused"),
        status("stopped"),
    ]


def test_the_worker_writes_nothing_before_ready():
    # PROCESS-MOD-SEAM-V0.md section 4: `ready` must be the first frame the mod sends.
    rig = TranscriptRig()
    try:
        rig.send(v.HOST_VECTORS[4])  # pause as the first frame: fatal before ready
        assert rig.run.join() == 3
    finally:
        rig.stop()
    assert rig.transport.frames == []


# --- section 7: the consecutive-discard limit on the worker --------------


def test_seven_consecutive_discards_keep_the_session_and_eight_are_fatal():
    # PROCESS-MOD-SEAM-V0.md section 7: N = 8, an accepted message resets.
    rig = TranscriptRig()
    try:
        rig.send(v.HOST_VECTORS[0])  # hello
        assert rig.host.expect("ready")["type"] == "ready"
        assert rig.host.expect("status")["state"] == "paused"
        for _ in range(7):
            rig.host.send("future")
        rig.host.ping(1)
        assert rig.host.expect("pong")["nonce"] == 1  # accepted: the counter resets
        for _ in range(7):
            rig.host.send("future")
        rig.host.ping(2)
        assert rig.host.expect("pong")["nonce"] == 2
        for _ in range(8):
            rig.host.send("future")
        assert rig.run.join() == 2
    finally:
        rig.stop()


def test_a_stale_lease_is_a_discard_and_counts_toward_the_limit():
    # PROCESS-MOD-SEAM-V0.md section 7: StaleLease increments the counter.
    rig = TranscriptRig()
    try:
        rig.send(v.HOST_VECTORS[0])  # hello, no lease granted
        for _ in range(8):
            rig.host.revoke(v.LEASE)  # stale: no lease is current
        assert rig.run.join() == 2
    finally:
        rig.stop()


# --- section 3: end of file ----------------------------------------------


def pipe_transport(payload: bytes) -> tuple[StdioTransport, int]:
    read_fd, write_fd = os.pipe()
    out_read_fd, out_write_fd = os.pipe()
    os.write(write_fd, payload)
    os.close(write_fd)
    return StdioTransport(read_fd, out_write_fd), out_read_fd


def test_a_frame_truncated_by_end_of_file_is_fatal():
    # PROCESS-MOD-SEAM-V0.md section 3: a short header or payload is unexpected eof.
    for payload in (b"\x00", b"\x00\x00\x00", b"\x00\x00\x00\x02x"):
        transport, out_read_fd = pipe_transport(payload)
        try:
            with pytest.raises(p.ProtocolError):
                transport.read_message(timeout=1.0)
        finally:
            transport.close()
            os.close(out_read_fd)


def test_clean_end_of_file_at_a_frame_boundary_is_not_fatal():
    # PROCESS-MOD-SEAM-V0.md section 3: clean only at a frame boundary.
    transport, out_read_fd = pipe_transport(v.wire(v.HOST_VECTORS[6]))
    try:
        assert transport.read_message(timeout=1.0) == {"type": "quit"}
        with pytest.raises(TransportClosed):
            transport.read_message(timeout=1.0)
    finally:
        transport.close()
        os.close(out_read_fd)
