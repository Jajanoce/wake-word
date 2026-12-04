"""Golden vectors and closed sets of the frozen process-mod seam v0.

Every value here is copied from `coordination/PROCESS-MOD-SEAM-V0.md` at the
freeze commit, not derived from the worker: the test that consumes this module
therefore compares the implementation against the contract, never against
itself. `PROCESS-MOD-SEAM-V0.md section N` in `test_seam_vectors.py` names the
spec section a vector or bound comes from.

Appendix A stores each vector as four header bytes in hex, a display-only space,
then the exact JSON bytes. `HOST_VECTORS`/`MOD_VECTORS` keep that shape, so a
test can rebuild the literal wire bytes with `wire()`.
"""

from __future__ import annotations

import struct

SPEC_PATH = "coordination/PROCESS-MOD-SEAM-V0.md"
SPEC_COMMIT = "2a41b5b354b176803a0e608f075cac2132ea115c"
SPEC_MANIFEST_COMMIT = "ff673e24dff50dac154fefd1452a4698d07c595e"

# Section 3: transport and framing.
PROTOCOL_VERSION = 1
HEADER_BYTES = 4
MIN_PAYLOAD_BYTES = 1
MAX_PAYLOAD_BYTES = 65_536

# Section 4: handshake.
TOKEN = "0123456789abcdef0123456789abcdef"
TOKEN_CHARS = 32
GENERATION = 7
MOD_ID = "fixture.worker"
MAX_MOD_ID_BYTES = 255

# Section 5: message catalogue bounds.
LEASE = 9
MAX_DEVICE_BYTES = 128
MAX_ENGINE_BYTES = 64
MAX_TEXT_BYTES = 8_192
SAMPLE_RATE_MIN = 8_000
SAMPLE_RATE_MAX = 48_000
SAMPLE_RATE = 16_000
U32_MAX = 2**32 - 1
U64_MAX = 2**64 - 1

# Section 6: revoke acknowledgement deadline.
LEASE_RELEASE_DEADLINE_S = 1.0

# Section 7: the consecutive-discard limit.
DISCARD_LIMIT = 8

# Section 5.3: the closed error codes, in the spec's order.
ERROR_CODES = (
    "E_PROTOCOL",
    "E_CAPABILITY",
    "E_AUDIO_DEVICE",
    "E_MODEL",
    "E_INTERNAL",
)

# Section 5.2 / section 11: closed capability names.
CAPABILITIES = ("audio.frames", "conversation.intent", "status.publish")
# Section 5.2: closed status states.
STATUS_STATES = ("listening", "capturing", "paused", "stopped")
# Section 5.1: closed revoke reasons.
REVOKE_REASONS = ("tts", "stt", "user", "shutdown")

# Section 5.1 and 5.2: the eight and nine message types of each direction.
HOST_MESSAGE_TYPES = (
    "hello",
    "lease_granted",
    "lease_revoked",
    "capture",
    "pause",
    "resume",
    "quit",
    "ping",
)
MOD_MESSAGE_TYPES = (
    "ready",
    "status",
    "wake_detected",
    "propose_transcript",
    "request_turn",
    "cancel_own_request",
    "pong",
    "error",
    "lease_released",
)

# Appendix A.1: the eight host -> mod frames, verbatim.
HOST_VECTORS = (
    (0x5F, '{"type":"hello","protocol":1,"session_token":"0123456789abcdef0123456789abcdef","generation":7}'),
    (0x49, '{"type":"lease_granted","lease":9,"device":"default","sample_rate":16000}'),
    (0x31, '{"type":"lease_revoked","lease":9,"reason":"tts"}'),
    (0x12, '{"type":"capture"}'),
    (0x10, '{"type":"pause"}'),
    (0x11, '{"type":"resume"}'),
    (0x0F, '{"type":"quit"}'),
    (0x19, '{"type":"ping","nonce":4}'),
)

# Appendix A.2: the nine mod -> host frames, verbatim.
MOD_VECTORS = (
    (0xC0, '{"type":"ready","protocol":1,"mod_id":"fixture.worker","generation":7,"session_token":"0123456789abcdef0123456789abcdef","capabilities":["audio.frames","conversation.intent","status.publish"]}'),
    (0x25, '{"type":"status","state":"listening"}'),
    (0x49, '{"type":"wake_detected","lease":9,"engine":"dummy","score":0.5,"ts_ms":3}'),
    (0x46, '{"type":"propose_transcript","lease":9,"text":"hola","confidence":1.0}'),
    (0x21, '{"type":"request_turn","lease":9}'),
    (0x27, '{"type":"cancel_own_request","lease":9}'),
    (0x19, '{"type":"pong","nonce":4}'),
    (0x24, '{"type":"error","code":"E_INTERNAL"}'),
    (0x23, '{"type":"lease_released","lease":9}'),
)


def wire(vector: tuple[int, str]) -> bytes:
    """The literal bytes of one Appendix A vector: header + JSON, no newline."""
    header, json_text = vector
    return struct.pack(">I", header) + json_text.encode("utf-8")


def frame(payload: bytes) -> bytes:
    """Wrap arbitrary bytes in a big-endian length header, as the wire would."""
    return struct.pack(">I", len(payload)) + payload
