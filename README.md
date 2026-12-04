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

## Running the worker

`python -m wake_worker` speaks the seam on stdout. Settings come from the
environment only; argv is never read for behavior:

| variable | meaning |
| --- | --- |
| `WAKE_PHRASE` | S6 wake phrase; defaults to `Makise`. Carried to the engines, so the energy placeholder ignores it. |
| `WAKE_DEV_WAV` | Developer-only audio: a 16 kHz mono 16-bit WAV replayed block by block through `WavFileSource`. Unset means there is no microphone backend yet, so a `lease_granted` is answered with `error{audio_open_failed}`. |

Exit codes: `0` clean shutdown (`quit`, end of file, or the host closed the pipe),
`2` a fatal frame after `ready`, `3` no valid `hello` before the worker was ready.
Everything else goes to stderr as `logging` output; nothing is ever printed.

v0 limitations, all deliberate:

- Transcription runs synchronously inside the single loop, so a slow ASR engine
delays `ping` for the length of one inference. A later task threads it.
- The wake engine is the energy placeholder (`EnergyDetector` plus
`SimpleSegmentListener`); it detects a loud segment, not the phrase. T4/T5 add the
real KWS and Whisper engines, and T3 replaces the segmenter with a VAD one.
- Capture endpointing uses a fixed block-RMS threshold
(`worker.CAPTURE_SILENCE_RMS`), not a VAD.
- When the developer WAV runs out, the stream stays open but is no longer read;
the worker keeps answering host messages and a `capture` is discarded.

## Layout

- `src/wake_worker/protocol.py` — framing, message model, builders, staleness helpers.
- `src/wake_worker/transport.py` — `Transport` seam, `StdioTransport` on raw file
  descriptors, `MemoryTransport.pair()` for the fake host (plus `write_raw` for the
  fatal-frame probe), and `claim_stdout_for_protocol()`, which reserves fd 1 for
  frames and sends every other write (including `print`) to stderr.
- `src/wake_worker/sources.py` — 16 kHz mono float32 audio in 512-sample blocks:
  `SyntheticSource` for tests, `WavFileSource` for the developer-only E2E setting.
- `src/wake_worker/detectors/` — the `Detector`/`Detection` seam and the test-only
  `EnergyDetector`.
- `src/wake_worker/listener.py` — the `Listener` seam (`feed`/`reset`) and
  `SimpleSegmentListener`, the placeholder energy segmenter.
- `src/wake_worker/worker.py` — the seam state machine: handshake, leases, pause/
  resume, listen, capture, ping, quit, and the exit codes above.
- `src/wake_worker/__main__.py` — the process entry point: claims stdout, configures
  stderr logging, reads the environment, and exits with `Worker.run()`'s code.
- `tests/` — behavior tests, written test-first; `tests/synth.py` generates the
  synthetic audio (silence, tone, noise, speech-like burst), `tests/fake_host.py`
  is the fake host plus the scripted audio source it feeds, and
  `tests/test_main_e2e.py` drives a real `python -m wake_worker` over pipes.
- `ATTRIBUTION.md` — legacy-code origin and third-party licenses.
