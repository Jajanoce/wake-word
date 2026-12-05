"""The documented exit codes are one mapping (README + `wake_worker.__main__`).

The README table is the host coordinator's contract: the code, what it means,
whether stdout already carried protocol bytes, and whether a retry without a
change can succeed. This suite pins the code/meaning rows to the single exported
mapping so the table cannot drift, and pins the one code the interpreter owns
(an uncaught exception is exit 1 with a traceback on stderr).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

import wake_worker
from wake_worker import worker
from wake_worker.__main__ import (
    EXIT_BAD_ENGINE_CONFIG,
    EXIT_CODES,
    EXIT_UNEXPECTED,
)

README: Final = Path(__file__).resolve().parents[1] / "README.md"
SRC_DIR: Final = Path(wake_worker.__file__).resolve().parents[1]
ROW: Final = re.compile(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|")
HEADER: Final = (
    "| code | meaning | protocol bytes on stdout | host handling (suggestion) |"
)


def exit_code_section() -> list[str]:
    """The README lines from the `### Exit codes` heading to the next section."""
    lines = README.read_text(encoding="utf-8").splitlines()
    start = next(
        index for index, line in enumerate(lines) if line.strip() == "### Exit codes"
    )
    section: list[str] = []
    for line in lines[start:]:
        if section and (line.startswith("## ") or line.startswith("### ")):
            break
        section.append(line)
    return section


def test_the_mapping_covers_the_worker_and_the_entry_point_constants():
    assert set(EXIT_CODES) == {0, 1, 2, 3, 4}
    assert worker.EXIT_OK in EXIT_CODES
    assert worker.EXIT_PROTOCOL_ERROR in EXIT_CODES
    assert worker.EXIT_BAD_HANDSHAKE in EXIT_CODES
    assert EXIT_BAD_ENGINE_CONFIG in EXIT_CODES
    assert EXIT_UNEXPECTED in EXIT_CODES


def test_the_readme_table_is_the_mapping():
    section = exit_code_section()
    rows = {
        int(match.group(1)): match.group(2)
        for line in section
        if (match := ROW.match(line))
    }

    assert rows == EXIT_CODES


def test_the_table_declares_the_stdout_and_retry_columns():
    section = exit_code_section()

    assert HEADER in section
    assert any("retry" in line.lower() for line in section if line.startswith("| 4 "))


def test_an_unexpected_exception_exits_1_with_a_traceback_and_no_protocol_bytes(
    tmp_path,
):
    # The interpreter owns code 1: an exception the worker does not catch leaves
    # a traceback on stderr. Here it happens before `ready`, so stdout stays empty.
    script = (
        "import wake_worker.__main__ as main\n"
        "def boom():\n"
        "    raise RuntimeError('unexpected')\n"
        "main.load_settings = boom\n"
        "raise SystemExit(main.main())\n"
    )
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("WAKE_")
    }
    env["PYTHONPATH"] = str(SRC_DIR)
    process = subprocess.run(  # noqa: S603 - fixed interpreter, no shell
        [sys.executable, "-c", script],
        input=b"",
        capture_output=True,
        env=env,
        cwd=str(tmp_path),
        timeout=60,
    )

    assert process.returncode == EXIT_UNEXPECTED == 1, process.stderr.decode(
        errors="replace"
    )
    assert process.stdout == b"", "no protocol byte may be written before ready"
    assert b"Traceback" in process.stderr
    assert b"RuntimeError" in process.stderr
