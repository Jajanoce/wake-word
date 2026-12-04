"""Streaming Silero VAD over the ONNX asset bundled with `faster_whisper` (S3, S4).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/whisper-wake/scripts/wake_core.py`,
`StreamingSileroVad` (lines 146-176), part of the owner's AGPL-3.0 project. Copied
here with these changes: the `VadModel` protocol is new, the window size is
validated instead of left to a reshape, the module-level constants are named, and
the heavy imports stay inside `__init__` so importing this module (or
`wake_worker.core`) never pulls in `onnxruntime` or `faster_whisper`.

The entry point is unchanged: `faster_whisper.vad.get_vad_model()` (1.2.1) returns
a cached `SileroVADModel` whose `.session` runs the bundled
`faster_whisper/assets/silero_vad_v6.onnx` with `input` [seq_len, 576],
`h`/`c` [1, 1, 128] and outputs `speech_probs`, `hn`, `cn`. Silero's `__call__`
resets h/c on every call, so the state carry-over has to live here: 512-sample
(32 ms) windows at 16 kHz, each fed as the previous 64-sample context plus the
window, exactly as the legacy wrapper did. Verified to match the legacy offline
probabilities, which is also what the real-model tests pin down.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

WINDOW_SAMPLES = 512
"""Samples per VAD window: 512 at 16 kHz is 32 ms."""
CONTEXT_SAMPLES = 64
"""Tail of the previous window prepended to the next one."""
STATE_SIZE = 128
"""Width of the model's recurrent h/c state."""


@runtime_checkable
class VadModel(Protocol):
    """What the segmenter needs from a VAD: one probability per block and reset."""

    def probability(self, block: np.ndarray) -> float:
        """Speech probability for exactly `WINDOW_SAMPLES` samples, in 0..1."""

    def reset(self) -> None:
        """Forget the streaming state so the next block starts a fresh stream."""


class SileroVad:
    """Silero VAD state machine; constructs the ONNX session on first use."""

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model  # the lazy, heavy import

        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, STATE_SIZE), dtype=np.float32)
        self._c = np.zeros((1, 1, STATE_SIZE), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def probability(self, block: np.ndarray) -> float:
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        if samples.size != WINDOW_SAMPLES:
            raise ValueError(
                f"Silero needs one {WINDOW_SAMPLES}-sample window (32 ms), "
                f"got {samples.size}"
            )
        window = samples.reshape(1, WINDOW_SAMPLES)
        inputs = np.concatenate([self._context, window], axis=1)
        output, self._h, self._c = self._session.run(
            None, {"input": inputs, "h": self._h, "c": self._c}
        )
        # The context outlives this call: copy it, or a caller that refills the
        # same block buffer in place would corrupt the next window.
        self._context = window[:, -CONTEXT_SAMPLES:].copy()
        return float(np.asarray(output).reshape(-1)[0])
