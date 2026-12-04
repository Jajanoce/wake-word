"""Pytest configuration for the wake-word worker tests.

Test scratch stays on the project SSD: `env.sh` exports `TMPDIR` inside
`.build-cache`, and this hook points pytest's `--basetemp` at it explicitly so no
test ever writes under `/tmp`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    if config.option.basetemp is None:
        tmpdir = os.environ.get("TMPDIR")
        if tmpdir:
            config.option.basetemp = str(Path(tmpdir) / "pytest")
