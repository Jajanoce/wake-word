# wake_worker

Standalone wake-word detector worker for Utsuwa (Linux only). The host launches it
as a child process and speaks to it over a stdout pipe; the seam protocol lives in
`src/wake_worker/protocol.py` and stdout carries protocol bytes only.

## Development

Python 3.12 is managed by uv and every uv/HF cache lives in the project SSD cache
(`/mnt/Datos-2TB/AI/Tools/utsuwa-modded/.build-cache/wake`), so nothing is written to
`~/.local/share`, `~/.cache` or `/tmp`. From this directory:

```sh
source env.sh
uv sync
uv run pytest -q
```

`env.sh` also exports `TMPDIR` inside `.build-cache`, and `tests/conftest.py` points
pytest's `--basetemp` at `$TMPDIR/pytest`, so test scratch never lands in `/tmp`.
`uv.lock` is committed and `.venv/` is not. The project is not built as a wheel yet
(`[tool.uv] package = false`), so pytest adds `src/` to `sys.path`.

## Layout

- `src/wake_worker/protocol.py` — framing, message model, builders, staleness helpers.
- `src/wake_worker/transport.py` — `Transport` seam, `StdioTransport` on raw file
  descriptors, `MemoryTransport.pair()` for the fake host, and
  `claim_stdout_for_protocol()`, which reserves fd 1 for frames and sends every
  other write (including `print`) to stderr.
- `src/wake_worker/sources.py` — 16 kHz mono float32 audio in 512-sample blocks:
  `SyntheticSource` for tests, `WavFileSource` for the developer-only E2E setting.
- `src/wake_worker/detectors/` — the `Detector`/`Detection` seam and the test-only
  `EnergyDetector`.
- `tests/` — behavior tests, written test-first; `tests/synth.py` generates the
  synthetic audio (silence, tone, noise, speech-like burst).
- `ATTRIBUTION.md` — legacy-code origin and third-party licenses.
