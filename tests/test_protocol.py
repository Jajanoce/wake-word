"""Behavior tests for the wake-word worker wire protocol (seam v0).

stdout carries protocol bytes only, so framing and payload validation are the
contract under test here. Everything goes through the public module surface.
"""

from __future__ import annotations

import json
import struct

import pytest

from wake_worker import protocol as p

QUIT_PAYLOAD = b'{"type":"quit"}'
TOKEN = "0123456789abcdef0123456789abcdef"


def frame(payload: bytes) -> bytes:
    """Wrap a raw payload in the u32 big-endian length header."""
    return struct.pack(">I", len(payload)) + payload


def json_frame(message: dict) -> bytes:
    """Frame a Python dict as lenient (non-compact) JSON; the decoder accepts it."""
    return frame(json.dumps(message).encode("utf-8"))


# --- framing: encoding ----------------------------------------------------


def test_encode_frame_exact_bytes():
    encoded = p.encode_frame({"type": "quit"})
    assert len(QUIT_PAYLOAD) == 15
    assert encoded == b"\x00\x00\x00\x0f" + QUIT_PAYLOAD
    assert struct.unpack(">I", encoded[:4])[0] == 15


def test_encode_frame_keeps_utf8_and_compact_separators():
    encoded = p.encode_frame({"type": "x", "text": "ñandú"})
    payload = encoded[4:]
    assert encoded[:4] == struct.pack(">I", len(payload))
    assert payload == '{"type":"x","text":"ñandú"}'.encode("utf-8")


def test_encode_accepts_max_payload_and_max_frame_decodes():
    base = b'{"type":"x","pad":""}'
    pad = "a" * (p.MAX_PAYLOAD_SIZE - len(base))
    encoded = p.encode_frame({"type": "x", "pad": pad})
    assert len(encoded) == p.HEADER_SIZE + p.MAX_PAYLOAD_SIZE
    assert struct.unpack(">I", encoded[:4])[0] == p.MAX_PAYLOAD_SIZE
    assert p.FrameDecoder().feed(encoded) == [{"type": "x", "pad": pad}]


def test_encode_rejects_oversize_unserializable_and_non_objects():
    oversize = {"type": "x", "pad": "a" * p.MAX_PAYLOAD_SIZE}
    with pytest.raises(p.ProtocolError):
        p.encode_frame(oversize)
    with pytest.raises(p.ProtocolError):
        p.encode_frame({"type": "x", "score": float("nan")})
    for bad in ("quit", ["quit"], None, 7):
        with pytest.raises(p.ProtocolError):
            p.encode_frame(bad)  # type: ignore[arg-type]


def test_encode_minimum_object_payload_is_framed():
    # A JSON object is never empty, so encode's lower bound is 2 bytes: "{}".
    assert p.encode_frame({}) == b"\x00\x00\x00\x02{}"


# --- framing: incremental decoding ---------------------------------------


def test_single_byte_feeds_yield_only_the_complete_frame():
    decoder = p.FrameDecoder()
    data = p.encode_frame({"type": "ping", "nonce": 7})
    results = [decoder.feed(data[index : index + 1]) for index in range(len(data))]
    assert results[:-1] == [[] for _ in results[:-1]]
    assert results[-1] == [{"type": "ping", "nonce": 7}]


def test_two_frames_in_one_feed_are_both_returned():
    decoder = p.FrameDecoder()
    data = p.encode_frame({"type": "quit"}) + p.encode_frame({"type": "pause"})
    assert decoder.feed(data) == [{"type": "quit"}, {"type": "pause"}]


def test_frame_split_across_feeds_waits_for_the_remainder():
    decoder = p.FrameDecoder()
    data = p.encode_frame({"type": "quit"}) + p.encode_frame({"type": "resume"})
    assert decoder.feed(data[:7]) == []
    assert decoder.feed(data[7:]) == [{"type": "quit"}, {"type": "resume"}]


FATAL_PAYLOADS = [
    ("invalid_utf8", b"\xff\xfe"),
    ("invalid_json", b"{not json"),
    ("a_json_array", b"[1, 2]"),
    ("a_json_string", b'"quit"'),
    ("missing_type", b'{"state":"paused"}'),
    ("non_string_type", b'{"type":7}'),
]


@pytest.mark.parametrize("payload", [payload for _, payload in FATAL_PAYLOADS],
                         ids=[label for label, _ in FATAL_PAYLOADS])
def test_fatal_payload_kills_the_decoder_for_later_feeds(payload):
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(frame(payload))
    with pytest.raises(p.ProtocolError):
        decoder.feed(p.encode_frame({"type": "quit"}))


def test_zero_length_frame_is_fatal_and_stops_the_decoder():
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(b"\x00\x00\x00\x00")
    with pytest.raises(p.ProtocolError):
        decoder.feed(b"")


def test_frame_over_max_length_is_fatal_without_waiting_for_the_payload():
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(struct.pack(">I", p.MAX_PAYLOAD_SIZE + 1))
    with pytest.raises(p.ProtocolError):
        decoder.feed(p.encode_frame({"type": "quit"}))


def test_one_byte_payload_is_framed_and_fails_as_json_not_as_length():
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError) as excinfo:
        decoder.feed(b"\x00\x00\x00\x01{")
    assert "json" in str(excinfo.value).lower()


NON_JSON_CONSTANT_PAYLOADS = [
    ("nan_in_extra_field", b'{"type":"ping","nonce":1,"extra":NaN}'),
    ("infinity_in_extra_field", b'{"type":"ping","nonce":1,"extra":Infinity}'),
    ("negative_infinity_in_extra_field", b'{"type":"ping","nonce":1,"extra":-Infinity}'),
    ("nan_nested_in_an_array", b'{"type":"quit","extra":[1,{"deep":NaN}]}'),
    ("infinity_inside_a_known_field", b'{"type":"wake_detected","lease":1,"score":Infinity}'),
]


@pytest.mark.parametrize(
    "payload",
    [payload for _, payload in NON_JSON_CONSTANT_PAYLOADS],
    ids=[label for label, _ in NON_JSON_CONSTANT_PAYLOADS],
)
def test_non_json_numeric_constants_are_fatal_and_poison_the_decoder(payload):
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(frame(payload))
    # The decoder must stay dead: nothing after a non-JSON constant is trusted.
    with pytest.raises(p.ProtocolError):
        decoder.feed(p.encode_frame({"type": "quit"}))


def test_deeply_nested_payload_under_the_size_cap_is_fatal_not_a_crash():
    # NaN/Infinity are not the only way json.loads can fail outside ValueError:
    # a deeply nested payload that fits under the payload cap exhausts the
    # interpreter stack, and that must poison the decoder like any other
    # unparsable frame instead of escaping as RecursionError.
    depth = 20000  # CPython 3.12.16 raises RecursionError from depth ~9997 on
    payload = b'{"type":"quit","a":' + b"[" * depth + b"]" * depth + b"}"
    assert p.MIN_PAYLOAD_SIZE < len(payload) <= p.MAX_PAYLOAD_SIZE
    decoder = p.FrameDecoder()
    with pytest.raises(p.ProtocolError):
        decoder.feed(frame(payload))
    with pytest.raises(p.ProtocolError):
        decoder.feed(p.encode_frame({"type": "quit"}))


# --- message model: host side --------------------------------------------


def test_parse_hello_returns_typed_message_and_rejects_extra_fields():
    # PROCESS-MOD-SEAM-V0.md section 7: an extra field makes a known type malformed.
    message = {"type": "hello", "protocol": 1, "session_token": TOKEN,
               "generation": 0}
    parsed = p.parse_host_message(message)
    assert isinstance(parsed, p.Hello)
    assert parsed == p.Hello(protocol=1, session_token=TOKEN, generation=0)
    with pytest.raises(p.MessageError):
        p.parse_host_message({**message, "unknown_extra": {"nested": [1]}})


def test_parse_lease_granted_returns_typed_message():
    parsed = p.parse_host_message({"type": "lease_granted", "lease": 3,
                                   "device": "hw:0", "sample_rate": 16000})
    assert parsed == p.LeaseGranted(lease=3, device="hw:0", sample_rate=16000)


@pytest.mark.parametrize(
    "type_,cls",
    [("capture", p.Capture), ("pause", p.Pause), ("resume", p.Resume), ("quit", p.Quit)],
)
def test_control_messages_are_typed(type_, cls):
    assert isinstance(p.parse_host_message({"type": type_}), cls)


def test_ping_nonce_is_a_u64_integer_only():
    # PROCESS-MOD-SEAM-V0.md section 5.1: ping{nonce} is a u64, never a string.
    assert p.parse_host_message({"type": "ping", "nonce": 7}) == p.Ping(nonce=7)
    with pytest.raises(p.MessageError):
        p.parse_host_message({"type": "ping", "nonce": "abc"})


INVALID_HOST_MESSAGES = [
    {"type": "hello", "protocol": 2, "session_token": "t", "generation": 0},
    {"type": "hello", "protocol": 1, "session_token": "", "generation": 0},
    {"type": "hello", "protocol": 1, "session_token": "t", "generation": -1},
    {"type": "hello", "protocol": 1, "session_token": "t", "generation": True},
    {"type": "hello", "protocol": 1, "session_token": 7, "generation": 0},
    {"type": "hello", "protocol": 1, "generation": 0},
    {"type": "lease_granted", "lease": -1, "device": "d", "sample_rate": 16000},
    {"type": "lease_granted", "lease": True, "device": "d", "sample_rate": 16000},
    {"type": "lease_granted", "lease": 1, "device": "d", "sample_rate": 48001},
    {"type": "lease_granted", "lease": 1, "sample_rate": 16000},
    {"type": "lease_revoked", "lease": 1, "reason": "capture"},
    {"type": "lease_revoked", "lease": 1},
    {"type": "ping", "nonce": True},
    {"type": "ping"},
]


@pytest.mark.parametrize("message", INVALID_HOST_MESSAGES)
def test_invalid_known_host_message_raises_non_fatal_message_error(message):
    with pytest.raises(p.MessageError) as excinfo:
        p.parse_host_message(message)
    assert not isinstance(excinfo.value, p.ProtocolError)


def test_unknown_host_type_is_returned_not_raised():
    message = {"type": "mod.probe", "x": 1}
    parsed = p.parse_host_message(message)
    assert isinstance(parsed, p.UnknownMessage)
    assert parsed.type == "mod.probe"
    assert parsed.payload == message


def test_non_object_input_raises_message_error():
    with pytest.raises(p.MessageError):
        p.parse_host_message(["quit"])  # type: ignore[arg-type]


# --- message model: mod side and builders --------------------------------


def test_make_ready_validates_and_round_trips():
    ready = p.make_ready(mod_id="fixture.worker", generation=0, session_token=TOKEN,
                         capabilities=["status.publish"])
    assert ready == {"type": "ready", "protocol": 1, "mod_id": "fixture.worker",
                     "generation": 0, "session_token": TOKEN,
                     "capabilities": ["status.publish"]}
    assert p.parse_mod_message(ready) == p.Ready(
        protocol=1, mod_id="fixture.worker", generation=0, session_token=TOKEN,
        capabilities=("status.publish",),
    )


def test_make_ready_rejects_capability_outside_the_closed_set():
    with pytest.raises(p.MessageError):
        p.make_ready(mod_id="fixture.worker", generation=0, session_token=TOKEN,
                     capabilities=["audio.frames", "network.http"])
    with pytest.raises(p.MessageError):
        p.make_ready(mod_id="fixture.worker", generation=0, session_token=TOKEN,
                     capabilities=[""])
    with pytest.raises(p.MessageError):
        p.parse_mod_message({"type": "ready", "protocol": 1, "mod_id": "fixture.worker",
                             "generation": 0, "session_token": TOKEN,
                             "capabilities": ["network.http"]})


def test_host_builders_validate_and_round_trip_through_frames():
    built = [
        p.make_hello(session_token=TOKEN, generation=0),
        p.make_lease_granted(lease=1, device="hw:0"),
        p.make_lease_revoked(lease=1, reason="tts"),
        p.make_capture(), p.make_pause(), p.make_resume(), p.make_quit(),
        p.make_ping(nonce=1),
    ]
    for message in built:
        p.parse_host_message(message)
        assert p.FrameDecoder().feed(p.encode_frame(message)) == [message]
    with pytest.raises(p.MessageError):
        p.make_lease_granted(lease=-1, device="hw:0")
    with pytest.raises(p.MessageError):
        p.make_lease_granted(lease=1, device="hw:0", sample_rate=48001)
    with pytest.raises(p.MessageError):
        p.make_lease_revoked(lease=1, reason="capture")


@pytest.mark.parametrize("code", p.ERROR_CODES)
def test_make_error_accepts_every_closed_code(code):
    assert p.make_error(code=code) == {"type": "error", "code": code}


def test_error_code_outside_the_closed_set_is_rejected():
    with pytest.raises(p.MessageError):
        p.make_error(code="oops")
    with pytest.raises(p.MessageError):
        p.parse_mod_message({"type": "error", "code": "oops"})


INVALID_MOD_MESSAGES = [
    {"type": "status", "state": "running"},
    {"type": "status"},
    {"type": "wake_detected", "lease": 1, "engine": "energy", "score": 1.5, "ts_ms": 0},
    {"type": "wake_detected", "lease": 1, "engine": "energy", "score": -0.1, "ts_ms": 0},
    {"type": "wake_detected", "lease": 1, "engine": "energy", "score": "0.5", "ts_ms": 0},
    {"type": "wake_detected", "lease": 1, "engine": "energy", "score": 0.5, "ts_ms": -1},
    {"type": "wake_detected", "lease": -1, "engine": "energy", "score": 0.5, "ts_ms": 0},
    {"type": "wake_detected", "lease": 1, "engine": "energy", "score": True, "ts_ms": 0},
    {"type": "propose_transcript", "lease": 1, "text": "hola", "confidence": 2.0},
    {"type": "propose_transcript", "lease": 1, "text": "hola"},
    {"type": "request_turn", "lease": True},
    {"type": "lease_released", "lease": -1},
]


@pytest.mark.parametrize("message", INVALID_MOD_MESSAGES)
def test_invalid_known_mod_message_raises_message_error(message):
    with pytest.raises(p.MessageError):
        p.parse_mod_message(message)


@pytest.mark.parametrize("state", sorted(p.STATUS_STATES))
def test_make_status_accepts_every_closed_state(state):
    assert p.make_status(state=state) == {"type": "status", "state": state}


def test_builders_round_trip_through_frames():
    message = p.make_wake_detected(lease=2, engine="energy", score=0.75, ts_ms=1200)
    decoded = p.FrameDecoder().feed(p.encode_frame(message))
    assert decoded == [message]
    assert p.parse_mod_message(decoded[0]) == p.WakeDetected(
        lease=2, engine="energy", score=0.75, ts_ms=1200
    )


def test_all_mod_builders_produce_closed_message_types():
    built = [
        p.make_ready(mod_id="fixture.worker", generation=1, session_token=TOKEN,
                     capabilities=["audio.frames", "status.publish"]),
        p.make_lease_released(lease=4),
        p.make_pong(nonce=1),
        p.make_status(state="paused"),
        p.make_wake_detected(lease=4, engine="kws", score=0.9, ts_ms=10),
        p.make_propose_transcript(lease=4, text="hola", confidence=0.5),
        p.make_request_turn(lease=4),
        p.make_cancel_own_request(lease=4),
        p.make_error(code="E_INTERNAL"),
    ]
    for message in built:
        p.parse_mod_message(message)
        assert p.FrameDecoder().feed(p.encode_frame(message)) == [message]


# --- staleness helpers ----------------------------------------------------


def test_staleness_helpers_compare_against_the_current_counter():
    assert p.is_stale_lease(1, 1) is False
    assert p.is_stale_lease(1, 2) is True
    assert p.is_stale_lease(1, None) is True
    assert p.is_stale_generation(0, 0) is False
    assert p.is_stale_generation(1, 0) is True
    assert p.is_stale_generation(0, None) is True
