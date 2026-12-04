"""Guardrail tests for the test harness itself.

The project rule is that no scratch state lands in `/tmp` (S9); these tests fail
loudly when the harness is run without that environment in place.
"""

from __future__ import annotations

import os
from pathlib import Path


def test_pytest_tmp_path_stays_out_of_slash_tmp(tmp_path):
    resolved = tmp_path.resolve()
    assert Path("/tmp") not in resolved.parents, (
        f"pytest scratch {resolved} is under /tmp; run `source env.sh` first"
    )
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        assert Path(tmpdir).resolve() in resolved.parents or resolved == Path(
            tmpdir
        ).resolve()
