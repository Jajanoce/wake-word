"""A scripted `VadModel`: it hands out prepared probabilities, one per block.

Test-only, like the rest of `tests/`: it keeps the segmenter tests deterministic
and free of inference, and it records what the segmenter actually fed it.
"""

from __future__ import annotations

import numpy as np


class ScriptedVad:
    """Returns `probabilities` in order; fails loudly when the script runs out."""

    def __init__(self, probabilities: list[float] | tuple[float, ...]) -> None:
        self._probabilities = list(probabilities)
        self._next = 0
        self.reset_count = 0
        self.block_sizes: list[int] = []

    def probability(self, block: np.ndarray) -> float:
        self.block_sizes.append(int(np.asarray(block).size))
        if self._next >= len(self._probabilities):
            raise AssertionError(
                f"scripted VAD asked for block {self._next + 1}, "
                f"but only {len(self._probabilities)} probabilities were scripted"
            )
        value = self._probabilities[self._next]
        self._next += 1
        return float(value)

    def reset(self) -> None:
        self.reset_count += 1
