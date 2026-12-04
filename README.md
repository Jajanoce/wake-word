# wake_worker

Standalone wake-word detector worker for Utsuwa (Linux only). The host launches it
as a child process and speaks to it over a stdout pipe; the seam protocol lives in
`src/wake_worker/protocol.py` and stdout carries protocol bytes only. Its reusable
core (ring buffer, Silero VAD, segmenter, phrase matcher) is in
`src/wake_worker/core/`.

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
- The wake engine wired into the process is still the energy placeholder
(`EnergyDetector` plus `SimpleSegmentListener`); it detects a loud segment, not
the phrase. T3 added the VAD segmenter and `VadListener`, and T4 added the real
`KwsDetector`, but the process is not wired to them yet; T5 connects the engines
to the worker.
- Capture endpointing uses a fixed block-RMS threshold
(`worker.CAPTURE_SILENCE_RMS`), not a VAD.
- When the developer WAV runs out, the stream stays open but is no longer read;
the worker keeps answering host messages and a `capture` is discarded.

## Wake engines

`src/wake_worker/detectors/` holds the `Detector` seam and its implementations.
`EnergyDetector` is the test-only placeholder. `KwsDetector` is the real engine:
a sherpa-onnx streaming zipformer keyword spotter, CPU only, one inference thread.

### KWS model fetch

The checkpoint is pinned by repository and full revision in
`src/wake_worker/models.py`; every listed file also has its size and sha256. The
fetch is explicit and is the only network path in the worker:

```sh
source env.sh
PYTHONPATH=src uv run python -m wake_worker.fetch_models kws
```

The seven pinned files land under `$HF_HOME/../models/kws` (default
`.../.build-cache/wake/models/kws`). `WAKE_MODELS_DIR` replaces the models root for
tests. A model that already verifies is left untouched; no existing file is ever
overwritten; every download is checked against the pin and the command reports
what it did on stderr. Runtime code never touches the network.
`models.verify()` fails closed and `models.ensure(spec)` returns the directory
only when every size and sha256 match. The derived keyword file
`.wake-keywords-*.txt` is cache state, not part of the pin.

License caveat: the model repository declares `license: apache-2.0`, but its README
qualifies that with training-data and Piper-voice attribution obligations and the
published inventory has no standalone LICENSE. It was trained on MLS Spanish plus
Piper TTS keyword augmentation. **Do not redistribute or bundle the weights**:
keep them in the local cache and never commit them. `ATTRIBUTION.md` records the
exact wording observed in the repository and in the legacy lab.

### Phrase, confidence and latency

`KwsDetector(model_dir, phrase="Makise", threshold=0.25)` defaults to the S6
phrase. The legacy diagnosis (`research/makise-kws/DIAGNOSIS.md` in the read-only
lab) found that the literal BPE line `▁ma k i se @Makise` did not activate on
speech, while the model's observed acoustic spelling did. This worker therefore
configures the BPE line for `maquise` (`▁ma qui se @Makise`) for the default phrase
but always reports the configured phrase. Custom phrases are limited to one word
that the model's `bpe.model` and `tokens.txt` can tokenize; anything else raises
`UnsupportedPhraseError`. Token coverage is not a phoneme guarantee.

sherpa-onnx 2.0.1 returns only the matched keyword string, no probability, so
`Detection.confidence` is `1.0` and the configured `threshold` is the gate.
`latency_ms` is measured from `started_at` when the caller supplies it; through
`VadListener` that is the segment's oldest judged sample, so it includes the
pre-roll and the whole segment.

## Core package

`src/wake_worker/core/` is the reusable, engine-agnostic core vendored from the
legacy lab (AGPL-3.0, owner's code; origin and line ranges in `ATTRIBUTION.md`).
Importing it is light: `faster_whisper` and `onnxruntime` are imported only when a
`SileroVad` is constructed.

- `ring.py` — `RingBuffer`: a bounded float32 window (30 s by default) addressed
  by absolute sample index, with `append`, `get(start, end)` and `latest(n)` for
  pre-roll reads.
- `vad.py` — `VadModel` protocol (`probability(block)` / `reset()`) and
  `SileroVad`, which runs the Silero ONNX asset bundled with `faster_whisper`
  (`faster_whisper.vad.get_vad_model().session`, 512-sample windows at 16 kHz with
  64 samples of context and h/c state carried between windows).
- `segmenter.py` — `SegmenterConfig` (legacy thresholds: 0.50/0.35, 96 ms of
  speech, 320 ms of silence, 600 ms pre-roll, 400 ms post-roll, 15 s max) and
  `VadSegmenter.feed(block, now) -> Segment | None`, which closes a segment on
  silence or at the maximum length and cuts it out of the ring buffer. After a
  forced max-length split the next segment starts at the cut instead of
  replaying its pre-roll, so no audio reaches the detector twice; the trade-off
  is that a phrase straddling the split can be missed, which the 15 s cap makes
  rare.
- `matcher.py` — `PhraseMatcher(phrase="Makise", aliases=None)`: case/accent
  folding, punctuation stripped, whole words only, returning
  `Match(word, start, end)`; the phrase is per instance, so S6 can configure it.
  The legacy `maquise` alias applies only when the phrase normalizes to the
  default `Makise`; a custom phrase gets only the aliases passed explicitly.
- `VadListener` in `src/wake_worker/listener.py` — the `Listener` implementation
  that feeds the segmenter and calls the detector once per finished segment.

The core tests run with a scripted `VadModel` (`tests/fake_vad.py`), so they need
no model. The real Silero tests generate a short Spanish utterance with the local
Piper voice (`tests/speech.py`, cached under
`.build-cache/wake/corpus`, `ffmpeg` resampling) and are skipped with an explicit
reason when `piper`, the voice or `ffmpeg` is missing.

## Layout

- `src/wake_worker/protocol.py` — framing, message model, builders, staleness helpers.
- `src/wake_worker/transport.py` — `Transport` seam, `StdioTransport` on raw file
  descriptors, `MemoryTransport.pair()` for the fake host (plus `write_raw` for the
  fatal-frame probe), and `claim_stdout_for_protocol()`, which reserves fd 1 for
  frames and sends every other write (including `print`) to stderr.
- `src/wake_worker/sources.py` — 16 kHz mono float32 audio in 512-sample blocks:
  `SyntheticSource` for tests, `WavFileSource` for the developer-only E2E setting.
- `src/wake_worker/detectors/` — the `Detector`/`Detection` seam, the test-only
  `EnergyDetector`, and `KwsDetector` (sherpa-onnx imported only on construction).
- `src/wake_worker/listener.py` — the `Listener` seam (`feed`/`reset`),
  `SimpleSegmentListener` (the placeholder energy segmenter) and `VadListener`.
- `src/wake_worker/core/` — the vendored legacy core: ring buffer, Silero VAD,
  VAD segmenter, phrase matcher (see above).
- `src/wake_worker/models.py` — the pinned model registry (`ModelSpec`,
  `model_dir`, fail-closed `verify`, `ensure`).
- `src/wake_worker/fetch_models.py` — the explicit `python -m
  wake_worker.fetch_models kws` downloader; the only network path.
- `src/wake_worker/worker.py` — the seam state machine: handshake, leases, pause/
  resume, listen, capture, ping, quit, and the exit codes above.
- `src/wake_worker/__main__.py` — the process entry point: claims stdout, configures
  stderr logging, reads the environment, and exits with `Worker.run()`'s code.
- `tests/` — behavior tests, written test-first; `tests/synth.py` generates the
  synthetic audio (silence, tone, noise, speech-like burst), `tests/speech.py`
  generates the Piper speech fixture for the real VAD tests, `tests/fake_vad.py`
  is the scripted `VadModel`, `tests/fake_host.py` is the fake host plus the
  scripted audio source it feeds, and `tests/test_main_e2e.py` drives a real
  `python -m wake_worker` over pipes. `tests/test_models.py` and
  `tests/test_fetch_models.py` use fake files and an injected fetcher (no
  network); `tests/test_kws.py` runs the real model and skips with an explicit
  reason when it is absent.
- `ATTRIBUTION.md` — legacy-code origin and third-party licenses.
