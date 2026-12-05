"""Owner-run real-microphone check (physical validation P-A12).

This module is the only test that loads the real PortAudio. It is skipped unless
`WAKE_TEST_MIC=1`, is marked `hardware`, and is never part of an automated run:
it opens the real default input for about one second. The owner runs it.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.hardware

WAKE_TEST_MIC = os.environ.get("WAKE_TEST_MIC") == "1"
"""The explicit opt-in; unset means the real microphone stays untouched."""


@pytest.mark.skipif(
    not WAKE_TEST_MIC,
    reason="owner-run hardware test: set WAKE_TEST_MIC=1 to open the real microphone",
)
def test_the_default_input_yields_about_one_second_of_audio():
    import sounddevice as sd  # the real module: only in this opt-in run

    from wake_worker.mic import MicrophoneSource
    from wake_worker.sources import BLOCK_SAMPLES

    for index, device in enumerate(sd.query_devices()):
        print(  # noqa: T201 - the owner reads the list in the test output
            f"{index}: {device['name']!r} inputs={device['max_input_channels']}"
        )

    source = MicrophoneSource("default")
    source.open()
    try:
        blocks = [source.read() for _ in range(31)]  # 31 * 32 ms ~= 1 s
    finally:
        source.close()

    assert len(blocks) == 31
    assert all(block.shape == (BLOCK_SAMPLES,) for block in blocks)
    assert all(block.dtype == np.float32 for block in blocks)
    assert source.is_open is False
