"""Wire protocol for the Utsuwa wake-word worker (process-mod seam v0).

stdout carries protocol bytes only: a 4-byte big-endian unsigned length followed
by a UTF-8 JSON object whose payload is 1..65536 bytes. stderr carries logs. Any
invalid byte is fatal because the host kills the worker when the stream breaks.

The contract is `coordination/PROCESS-MOD-SEAM-V0.md`, frozen at
`2a41b5b354b176803a0e608f075cac2132ea115c`; every constant, closed set and field
bound below is a copy of it, and `tests/test_seam_vectors.py` checks them against
the spec's own golden vectors so they cannot drift silently.

The module is pure: no I/O, no environment reads, no mutable module state.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeAlias

PROTOCOL_VERSION: Final = 1
HEADER_SIZE: Final = 4
MIN_PAYLOAD_SIZE: Final = 1
MAX_PAYLOAD_SIZE: Final = 65536
SAMPLE_RATE: Final = 16000

# Field bounds of the message catalogue (seam spec section 5).
SAMPLE_RATE_MIN: Final = 8000
SAMPLE_RATE_MAX: Final = 48000
TOKEN_CHARS: Final = 32
MAX_MOD_ID_BYTES: Final = 255
MAX_DEVICE_BYTES: Final = 128
MAX_ENGINE_BYTES: Final = 64
MAX_TEXT_BYTES: Final = 8192
U32_MAX: Final = 2**32 - 1
U64_MAX: Final = 2**64 - 1

# Consecutive discards that end the launch, and the revoke-acknowledgement deadline.
DISCARD_LIMIT: Final = 8
LEASE_RELEASE_DEADLINE_S: Final = 1.0

# Closed set of capabilities a mod may advertise in `ready`; the host manifest is
# the authority, so anything else is a protocol violation.
CAPABILITIES: Final = frozenset({"audio.frames", "conversation.intent", "status.publish"})
# `lease_revoked.reason` values.
LEASE_REVOKE_REASONS: Final = frozenset({"tts", "stt", "user", "shutdown"})
# `status.state` values.
STATUS_STATES: Final = frozenset({"listening", "capturing", "paused", "stopped"})

# Closed set of error codes, in the spec's order: a new code needs a seam change,
# not a free string. `E_UNSUPPORTED` belongs to the platform stub, not to the wire.
ERROR_CODES: Final = (
    "E_PROTOCOL",     # framing/protocol violation; a fatal one ends the launch
    "E_CAPABILITY",   # a capability claim or use outside the negotiated set
    "E_AUDIO_DEVICE", # the mod reports an audio-device problem
    "E_MODEL",        # the mod reports a model or engine problem
    "E_INTERNAL",     # the mod reports its own failure
)
ERROR_CODE_SET: Final = frozenset(ERROR_CODES)

_HEX_DIGITS: Final = frozenset("0123456789abcdef")
_ALNUM: Final = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")
_LABEL_CHARS: Final = _ALNUM | {"-"}


class WakeProtocolError(Exception):
    """Base class for protocol problems."""


class ProtocolError(WakeProtocolError):
    """Fatal: the byte stream can no longer be trusted; stop speaking on stdout."""


class MessageError(WakeProtocolError):
    """Non-fatal: one well-framed message has invalid fields; discard it.

    Deliberately not a ``ProtocolError`` subclass, so a fatal-error handler can
    never swallow a merely invalid message.
    """


# --- field validation helpers (raise MessageError, never ProtocolError) ---


def _need_str(msg: Mapping[str, Any], name: str, *, allow_empty: bool = True) -> str:
    value = msg.get(name)
    if not isinstance(value, str):
        raise MessageError(f"{name} must be a string")
    if not allow_empty and not value:
        raise MessageError(f"{name} must not be empty")
    return value


def _need_int(
    msg: Mapping[str, Any], name: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    value = msg.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise MessageError(f"{name} must be an integer (booleans are rejected)")
    if minimum is not None and value < minimum:
        raise MessageError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise MessageError(f"{name} must be <= {maximum}, got {value}")
    return value


def _need_u64(msg: Mapping[str, Any], name: str) -> int:
    """A seam `u64`: an integer in 0..2**64-1; a lease may start at zero."""
    return _need_int(msg, name, minimum=0, maximum=U64_MAX)


def _need_bounded_str(msg: Mapping[str, Any], name: str, limit: int) -> str:
    """A string bounded by UTF-8 bytes, not characters (seam spec section 5)."""
    value = _need_str(msg, name)
    size = len(value.encode("utf-8"))
    if size > limit:
        raise MessageError(f"{name} must be at most {limit} UTF-8 bytes, got {size}")
    return value


def _need_token(msg: Mapping[str, Any], name: str = "session_token") -> str:
    """128 random bits as 32 lowercase hex characters; never echo the value."""
    value = _need_str(msg, name)
    if len(value) != TOKEN_CHARS or any(ch not in _HEX_DIGITS for ch in value):
        raise MessageError(f"{name} must be {TOKEN_CHARS} lowercase hex characters")
    return value


def _need_mod_id(msg: Mapping[str, Any], name: str = "mod_id") -> str:
    value = _need_str(msg, name)
    if not is_valid_mod_id(value):
        raise MessageError(f"{name} must be a valid v1 mod id")
    return value


def _need_fields(msg: Mapping[str, Any], *names: str) -> None:
    """`deny_unknown_fields`: every field is declared and none is extra."""
    unexpected = sorted(set(msg) - {"type", *names})
    if unexpected:
        raise MessageError(f"{msg.get('type')!r} does not accept {unexpected}")
    missing = [name for name in names if name not in msg]
    if missing:
        raise MessageError(f"{msg.get('type')!r} requires {missing}")


def is_valid_mod_id(value: str) -> bool:
    """The manifest v1 id rule: two or more non-empty dot-separated labels."""
    if not value or "." not in value or len(value.encode("utf-8")) > MAX_MOD_ID_BYTES:
        return False
    for label in value.split("."):
        if not label or label[0] not in _ALNUM or label[-1] not in _ALNUM:
            return False
        if any(ch not in _LABEL_CHARS for ch in label):
            return False
    return True


def _need_number(
    msg: Mapping[str, Any], name: str, *, minimum: float, maximum: float
) -> float:
    value = msg.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MessageError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:  # a JSON integer too large for a f64
        raise MessageError(f"{name} must be a finite f64 in {minimum}..{maximum}") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise MessageError(
            f"{name} must be a finite f64 within {minimum}..{maximum}, got {number}"
        )
    return number


def _need_choice(msg: Mapping[str, Any], name: str, allowed: frozenset[str]) -> str:
    value = _need_str(msg, name)
    if value not in allowed:
        raise MessageError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return value


def _need_version(msg: Mapping[str, Any]) -> int:
    value = _need_int(msg, "protocol")
    if value != PROTOCOL_VERSION:
        raise MessageError(f"protocol must be {PROTOCOL_VERSION}, got {value}")
    return value


def _need_nonce(msg: Mapping[str, Any]) -> int:
    return _need_u64(msg, "nonce")


def _need_capabilities(msg: Mapping[str, Any]) -> tuple[str, ...]:
    value = msg.get("capabilities")
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise MessageError("capabilities must be a list of strings")
    if len(value) > len(CAPABILITIES):
        raise MessageError(f"capabilities must hold at most {len(CAPABILITIES)} names")
    capabilities: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise MessageError("capabilities must be a list of strings")
        if item not in CAPABILITIES:
            raise MessageError(f"capability {item!r} is not one of {sorted(CAPABILITIES)}")
        if item in capabilities:
            raise MessageError(f"capability {item!r} is repeated")
        capabilities.append(item)
    return tuple(capabilities)


# --- host -> mod messages -------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hello:
    """First message on the pipe; the session token travels only here."""

    protocol: int
    session_token: str
    generation: int


@dataclass(frozen=True, slots=True)
class LeaseGranted:
    lease: int
    device: str
    sample_rate: int


@dataclass(frozen=True, slots=True)
class LeaseRevoked:
    lease: int
    reason: str


@dataclass(frozen=True, slots=True)
class Capture:
    """Capture one utterance under the current lease (sent after wake_detected)."""


@dataclass(frozen=True, slots=True)
class Pause:
    pass


@dataclass(frozen=True, slots=True)
class Resume:
    pass


@dataclass(frozen=True, slots=True)
class Quit:
    pass


@dataclass(frozen=True, slots=True)
class Ping:
    nonce: int


@dataclass(frozen=True, slots=True)
class UnknownMessage:
    """A well-framed message whose `type` this version does not know."""

    type: str
    payload: Mapping[str, Any]


HostMessage: TypeAlias = (
    Hello | LeaseGranted | LeaseRevoked | Capture | Pause | Resume | Quit | Ping | UnknownMessage
)


def _parse_hello(msg: Mapping[str, Any]) -> Hello:
    _need_fields(msg, "protocol", "session_token", "generation")
    return Hello(
        protocol=_need_version(msg),
        session_token=_need_token(msg),
        generation=_need_u64(msg, "generation"),
    )


def _parse_lease_granted(msg: Mapping[str, Any]) -> LeaseGranted:
    _need_fields(msg, "lease", "device", "sample_rate")
    return LeaseGranted(
        lease=_need_u64(msg, "lease"),
        device=_need_bounded_str(msg, "device", MAX_DEVICE_BYTES),
        sample_rate=_need_int(
            msg, "sample_rate", minimum=SAMPLE_RATE_MIN, maximum=SAMPLE_RATE_MAX
        ),
    )


def _parse_lease_revoked(msg: Mapping[str, Any]) -> LeaseRevoked:
    _need_fields(msg, "lease", "reason")
    return LeaseRevoked(
        lease=_need_u64(msg, "lease"),
        reason=_need_choice(msg, "reason", LEASE_REVOKE_REASONS),
    )


def _parse_capture(msg: Mapping[str, Any]) -> Capture:
    _need_fields(msg)
    return Capture()


def _parse_pause(msg: Mapping[str, Any]) -> Pause:
    _need_fields(msg)
    return Pause()


def _parse_resume(msg: Mapping[str, Any]) -> Resume:
    _need_fields(msg)
    return Resume()


def _parse_quit(msg: Mapping[str, Any]) -> Quit:
    _need_fields(msg)
    return Quit()


def _parse_ping(msg: Mapping[str, Any]) -> Ping:
    _need_fields(msg, "nonce")
    return Ping(nonce=_need_nonce(msg))


# --- mod -> host messages -------------------------------------------------


@dataclass(frozen=True, slots=True)
class Ready:
    """Answer to hello; the session token is echoed and capabilities are closed."""

    protocol: int
    mod_id: str
    generation: int
    session_token: str
    capabilities: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LeaseReleased:
    lease: int


@dataclass(frozen=True, slots=True)
class Pong:
    nonce: int


@dataclass(frozen=True, slots=True)
class Status:
    state: str


@dataclass(frozen=True, slots=True)
class WakeDetected:
    lease: int
    engine: str
    score: float
    ts_ms: int


@dataclass(frozen=True, slots=True)
class ProposeTranscript:
    lease: int
    text: str
    confidence: float


@dataclass(frozen=True, slots=True)
class RequestTurn:
    lease: int


@dataclass(frozen=True, slots=True)
class CancelOwnRequest:
    lease: int


@dataclass(frozen=True, slots=True)
class Error:
    code: str


ModMessage: TypeAlias = (
    Ready
    | LeaseReleased
    | Pong
    | Status
    | WakeDetected
    | ProposeTranscript
    | RequestTurn
    | CancelOwnRequest
    | Error
    | UnknownMessage
)


def _parse_ready(msg: Mapping[str, Any]) -> Ready:
    _need_fields(msg, "protocol", "mod_id", "generation", "session_token", "capabilities")
    return Ready(
        protocol=_need_version(msg),
        mod_id=_need_mod_id(msg),
        generation=_need_u64(msg, "generation"),
        session_token=_need_token(msg),
        capabilities=_need_capabilities(msg),
    )


def _parse_lease_released(msg: Mapping[str, Any]) -> LeaseReleased:
    _need_fields(msg, "lease")
    return LeaseReleased(lease=_need_u64(msg, "lease"))


def _parse_pong(msg: Mapping[str, Any]) -> Pong:
    _need_fields(msg, "nonce")
    return Pong(nonce=_need_nonce(msg))


def _parse_status(msg: Mapping[str, Any]) -> Status:
    _need_fields(msg, "state")
    return Status(state=_need_choice(msg, "state", STATUS_STATES))


def _parse_wake_detected(msg: Mapping[str, Any]) -> WakeDetected:
    _need_fields(msg, "lease", "engine", "score", "ts_ms")
    return WakeDetected(
        lease=_need_u64(msg, "lease"),
        engine=_need_bounded_str(msg, "engine", MAX_ENGINE_BYTES),
        score=_need_number(msg, "score", minimum=0.0, maximum=1.0),
        ts_ms=_need_u64(msg, "ts_ms"),
    )


def _parse_propose_transcript(msg: Mapping[str, Any]) -> ProposeTranscript:
    _need_fields(msg, "lease", "text", "confidence")
    return ProposeTranscript(
        lease=_need_u64(msg, "lease"),
        text=_need_bounded_str(msg, "text", MAX_TEXT_BYTES),
        confidence=_need_number(msg, "confidence", minimum=0.0, maximum=1.0),
    )


def _parse_request_turn(msg: Mapping[str, Any]) -> RequestTurn:
    _need_fields(msg, "lease")
    return RequestTurn(lease=_need_u64(msg, "lease"))


def _parse_cancel_own_request(msg: Mapping[str, Any]) -> CancelOwnRequest:
    _need_fields(msg, "lease")
    return CancelOwnRequest(lease=_need_u64(msg, "lease"))


def _parse_error(msg: Mapping[str, Any]) -> Error:
    _need_fields(msg, "code")
    return Error(code=_need_choice(msg, "code", ERROR_CODE_SET))


_HOST_PARSERS: Final[dict[str, Callable[[Mapping[str, Any]], Any]]] = {
    "hello": _parse_hello,
    "lease_granted": _parse_lease_granted,
    "lease_revoked": _parse_lease_revoked,
    "capture": _parse_capture,
    "pause": _parse_pause,
    "resume": _parse_resume,
    "quit": _parse_quit,
    "ping": _parse_ping,
}

_MOD_PARSERS: Final[dict[str, Callable[[Mapping[str, Any]], Any]]] = {
    "ready": _parse_ready,
    "lease_released": _parse_lease_released,
    "pong": _parse_pong,
    "status": _parse_status,
    "wake_detected": _parse_wake_detected,
    "propose_transcript": _parse_propose_transcript,
    "request_turn": _parse_request_turn,
    "cancel_own_request": _parse_cancel_own_request,
    "error": _parse_error,
}

# The eight host -> mod and nine mod -> host types of seam v0, per direction. A
# well-formed type outside its own direction is an UnknownType discard, never a
# malformed message.
HOST_MESSAGE_TYPES: Final = frozenset(_HOST_PARSERS)
MOD_MESSAGE_TYPES: Final = frozenset(_MOD_PARSERS)


def _dispatch(
    message: Mapping[str, Any],
    parsers: Mapping[str, Callable[[Mapping[str, Any]], Any]],
    direction: str,
) -> Any:
    if not isinstance(message, Mapping):
        raise MessageError(f"{direction} message must be a JSON object")
    type_ = message.get("type")
    if not isinstance(type_, str):
        raise MessageError(f"{direction} message type must be a string")
    parser = parsers.get(type_)
    if parser is None:
        return UnknownMessage(type=type_, payload=message)
    return parser(message)


def parse_host_message(message: Mapping[str, Any]) -> HostMessage:
    """Validate one decoded host payload.

    An unknown `type` returns `UnknownMessage` (the worker discards it after
    ready); a known type with a missing, extra or mistyped field raises the
    non-fatal `MessageError`, which the worker turns into a fatal `E_PROTOCOL`.
    """
    return _dispatch(message, _HOST_PARSERS, "host")


def parse_mod_message(message: Mapping[str, Any]) -> ModMessage:
    """Validate one decoded worker payload; mirrors `parse_host_message`."""
    return _dispatch(message, _MOD_PARSERS, "mod")


# --- builders (they validate before returning the dict) -------------------


def _emit(
    type_: str, validate: Callable[[Mapping[str, Any]], Any], **fields: Any
) -> dict[str, Any]:
    message = {"type": type_, **fields}
    validate(message)
    return message


def make_hello(*, session_token: str, generation: int) -> dict[str, Any]:
    return _emit(
        "hello", parse_host_message,
        protocol=PROTOCOL_VERSION, session_token=session_token, generation=generation,
    )


def make_lease_granted(
    *, lease: int, device: str, sample_rate: int = SAMPLE_RATE
) -> dict[str, Any]:
    return _emit(
        "lease_granted", parse_host_message,
        lease=lease, device=device, sample_rate=sample_rate,
    )


def make_lease_revoked(*, lease: int, reason: str) -> dict[str, Any]:
    return _emit("lease_revoked", parse_host_message, lease=lease, reason=reason)


def make_capture() -> dict[str, Any]:
    return _emit("capture", parse_host_message)


def make_pause() -> dict[str, Any]:
    return _emit("pause", parse_host_message)


def make_resume() -> dict[str, Any]:
    return _emit("resume", parse_host_message)


def make_quit() -> dict[str, Any]:
    return _emit("quit", parse_host_message)


def make_ping(*, nonce: int) -> dict[str, Any]:
    return _emit("ping", parse_host_message, nonce=nonce)


def make_ready(
    *,
    mod_id: str,
    generation: int,
    session_token: str,
    capabilities: Sequence[str],
) -> dict[str, Any]:
    return _emit(
        "ready", parse_mod_message,
        protocol=PROTOCOL_VERSION, mod_id=mod_id, generation=generation,
        session_token=session_token, capabilities=list(capabilities),
    )


def make_lease_released(*, lease: int) -> dict[str, Any]:
    return _emit("lease_released", parse_mod_message, lease=lease)


def make_pong(*, nonce: int) -> dict[str, Any]:
    return _emit("pong", parse_mod_message, nonce=nonce)


def make_status(*, state: str) -> dict[str, Any]:
    return _emit("status", parse_mod_message, state=state)


def make_wake_detected(
    *, lease: int, engine: str, score: float, ts_ms: int
) -> dict[str, Any]:
    return _emit(
        "wake_detected", parse_mod_message,
        lease=lease, engine=engine, score=score, ts_ms=ts_ms,
    )


def make_propose_transcript(
    *, lease: int, text: str, confidence: float
) -> dict[str, Any]:
    return _emit(
        "propose_transcript", parse_mod_message,
        lease=lease, text=text, confidence=confidence,
    )


def make_request_turn(*, lease: int) -> dict[str, Any]:
    return _emit("request_turn", parse_mod_message, lease=lease)


def make_cancel_own_request(*, lease: int) -> dict[str, Any]:
    return _emit("cancel_own_request", parse_mod_message, lease=lease)


def make_error(*, code: str) -> dict[str, Any]:
    return _emit("error", parse_mod_message, code=code)


# --- staleness helpers ----------------------------------------------------


def is_stale_lease(msg_lease: int, current_lease: int | None) -> bool:
    """True when a message belongs to an older lease than the current one.

    `current_lease is None` means no lease is granted, so any lease is stale.
    """
    return current_lease is None or msg_lease != current_lease


def is_stale_generation(msg_generation: int, current_generation: int | None) -> bool:
    """True when a message belongs to a different launch than the current one.

    `current_generation is None` means no generation is known yet (before ready),
    so any generation is stale.
    """
    return current_generation is None or msg_generation != current_generation


# --- framing --------------------------------------------------------------


def encode_frame(message: Mapping[str, Any]) -> bytes:
    """Frame one message: 4-byte big-endian length + compact UTF-8 JSON object."""
    if not isinstance(message, dict):
        raise ProtocolError("frame payload must be a JSON object")
    try:
        payload = json.dumps(
            message, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"frame payload is not JSON-serializable: {exc}") from exc
    if not MIN_PAYLOAD_SIZE <= len(payload) <= MAX_PAYLOAD_SIZE:
        raise ProtocolError(
            f"frame payload must be {MIN_PAYLOAD_SIZE}..{MAX_PAYLOAD_SIZE} bytes, "
            f"got {len(payload)}"
        )
    return struct.pack(">I", len(payload)) + payload


def _reject_non_json_constant(token: str) -> Any:
    """Reject `NaN`, `Infinity` and `-Infinity`: standard JSON has no such tokens.

    `json.loads` accepts them by default, which would let a peer smuggle a
    non-finite float through a field the message model never inspects.
    """
    raise ProtocolError(f"frame payload contains the non-JSON constant {token}")


class _DuplicateKey(ValueError):
    """A JSON object repeated a key; the host decoder rejects duplicates."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`object_pairs_hook` that rejects a repeated key at any nesting level."""
    message: dict[str, Any] = {}
    for key, value in pairs:
        if key in message:
            raise _DuplicateKey(f"duplicate JSON key {key!r}")
        message[key] = value
    return message


def _decode_payload(payload: bytes) -> dict[str, Any]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError(f"frame payload is not valid UTF-8: {exc}") from exc
    try:
        message = json.loads(
            text,
            parse_constant=_reject_non_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except RecursionError as exc:
        # Depth, not size, is what fails here: a payload well under the byte cap
        # can still nest past the interpreter stack and must poison the decoder.
        raise ProtocolError("frame payload nests too deeply to decode") from exc
    except ValueError as exc:
        raise ProtocolError(f"frame payload is not valid JSON: {exc}") from exc
    if not isinstance(message, dict):
        raise ProtocolError("frame payload must be a JSON object")
    if not isinstance(message.get("type"), str):
        raise ProtocolError("frame payload must carry a string 'type'")
    return message


class FrameDecoder:
    """Incremental decoder for length-prefixed JSON frames.

    `feed` returns every message completed by the new bytes and keeps an
    incomplete tail buffered. The first fatal problem poisons the decoder: every
    later `feed` raises `ProtocolError` without inspecting its input.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._dead = False

    @property
    def has_partial_frame(self) -> bool:
        """True when the buffer holds an incomplete frame (a truncated frame at EOF)."""
        return bool(self._buffer)

    def feed(self, data: bytes) -> list[dict[str, Any]]:
        if self._dead:
            raise ProtocolError("decoder already failed on an invalid frame")
        self._buffer += data
        messages: list[dict[str, Any]] = []
        try:
            while len(self._buffer) >= HEADER_SIZE:
                (length,) = struct.unpack(">I", self._buffer[:HEADER_SIZE])
                if length < MIN_PAYLOAD_SIZE:
                    raise ProtocolError(
                        f"frame length {length} is below {MIN_PAYLOAD_SIZE}"
                    )
                if length > MAX_PAYLOAD_SIZE:
                    raise ProtocolError(
                        f"frame length {length} exceeds {MAX_PAYLOAD_SIZE}"
                    )
                end = HEADER_SIZE + length
                if len(self._buffer) < end:
                    break
                payload = bytes(self._buffer[HEADER_SIZE:end])
                del self._buffer[:end]
                messages.append(_decode_payload(payload))
        except ProtocolError:
            self._dead = True
            self._buffer.clear()
            raise
        return messages
