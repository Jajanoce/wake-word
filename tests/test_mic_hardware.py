"""Owner-run real-microphone check (physical validation P-A12).

This module is the only test that loads the real PortAudio. It is skipped unless
`WAKE_TEST_MIC=1`, is marked `hardware`, and is never part of an automated run:
it opens the real default input for about one second. The owner runs it.

R4-002: the real `MicrophoneSource.open()` must run FIRST, in a fresh process
with `XDG_RUNTIME_DIR` removed from the environment, because the source derives
and sets that variable before importing `sounddevice`. Only after that process
succeeds does this one enumerate the devices; a query before the open cannot
find the per-user PulseAudio server under the host's empty environment.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.hardware

WAKE_TEST_MIC = os.environ.get("WAKE_TEST_MIC") == "1"
"""The explicit opt-in; unset means the real microphone stays untouched."""
SRC_DIR = Path(__file__).resolve().parents[1] / "src"

OPEN_AND_READ = """\
import json
import sys
import time

sys.path.insert(0, sys.argv[1])

from wake_worker.mic import MicrophoneSource
from wake_worker.sources import BLOCK_SAMPLES

DEADLINE_S = 10.0
WANTED = 31  # 31 * 32 ms ~= 1 s

source = MicrophoneSource("default")
source.open()
try:
    deadline = time.monotonic() + DEADLINE_S
    blocks = []
    while len(blocks) < WANTED:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"only {len(blocks)} of {WANTED} blocks arrived in {DEADLINE_S} s"
            )
        block = source.read()
        if block is not None:  # a transient None is normal for a live source
            blocks.append(block)
finally:
    source.close()
print(
    json.dumps(
        {
            "sizes": [int(block.size) for block in blocks],
            "dtypes": sorted({str(block.dtype) for block in blocks}),
            "expected": BLOCK_SAMPLES,
            "is_open": source.is_open,
        }
    )
)
"""


@pytest.mark.skipif(
    not WAKE_TEST_MIC,
    reason="owner-run hardware test: set WAKE_TEST_MIC=1 to open the real microphone",
)
def test_the_real_source_opens_first_and_only_then_are_devices_enumerated():
    env = {key: value for key, value in os.environ.items() if key != "XDG_RUNTIME_DIR"}
    opened = subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-I", "-c", OPEN_AND_READ, str(SRC_DIR)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert opened.returncode == 0, opened.stderr
    payload = json.loads(opened.stdout)
    assert payload["is_open"] is False
    assert set(payload["sizes"]) == {payload["expected"]}
    assert payload["dtypes"] == ["float32"]

    # Only now, after the fresh process proved the open works with no inherited
    # variable, enumerate devices in this process with the same derived value.
    from wake_worker.mic import validated_runtime_dir

    os.environ["XDG_RUNTIME_DIR"] = validated_runtime_dir()
    import sounddevice as sd  # the real module: only in this opt-in run

    devices = sd.query_devices()
    for index, device in enumerate(devices):
        print(  # noqa: T201 - the owner reads the list in the test output
            f"{index}: {device['name']!r} inputs={device['max_input_channels']}"
        )
    assert any(int(device["max_input_channels"]) > 0 for device in devices)
