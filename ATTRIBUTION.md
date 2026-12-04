# Attribution

## License of this worker

`wake_worker` is part of the owner's project and is licensed **AGPL-3.0-or-later**,
the same license as the rest of the repository (`core/README.md` names
`GNU AGPL-3.0-or-later`; the license text is `core/LICENSE`) and as the legacy lab
this code comes from (`/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/LICENSE`, AGPL-3.0).
Every module copied from the legacy tree carries a header naming its origin file
and that license.

## Code copied from the owner's legacy project

Code reused from `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/` (the owner's project,
AGPL-3.0, with no per-file license headers). That checkout is read-only: nothing of
it is modified or executed there. T1 and T2 copied no legacy code; T3 vendored the
reusable core below.

| Legacy source (path:lines) | Copied into | What changed |
|---|---|---|
| `research/whisper-wake/scripts/wake_core.py:60-71` (`VadConfig`) | `src/wake_worker/core/segmenter.py` (`SegmenterConfig`) | Frozen dataclass; `window` is not configurable (one `sources.BLOCK_SAMPLES` block per call); the pre-roll default is the lab session value of 600 ms (`research/wake_v2/config.py:SessionConfig.pre_roll_ms`) instead of that class's 400 ms. |
| `research/whisper-wake/scripts/wake_core.py:99-141` (`RingBuffer`) | `src/wake_worker/core/ring.py` (`RingBuffer`) | `write` renamed `append`; `written`/`capacity` are read-only properties; `latest()` added for pre-roll reads; input validation message kept. |
| `research/whisper-wake/scripts/wake_core.py:146-174` (`StreamingSileroVad`) | `src/wake_worker/core/vad.py` (`SileroVad`, plus the new `VadModel` protocol) | Same `faster_whisper.vad.get_vad_model().session` entry point and the same 512-sample window with 64 samples of carried context and h/c state; the window size is validated instead of left to a reshape; the heavy import stays inside `__init__`; no `lru_cache` is shared (the session is reused, the state is not). |
| `research/whisper-wake/scripts/wake_core.py:179-194` (`Segment`) | `src/wake_worker/core/segmenter.py` (`Segment`) | Frozen dataclass with only `audio`, `start_ts`, `end_ts`; the sample indices, index counter and wall-clock fields of the legacy record are gone (timestamps are monotonic and derived from the injected `now`). |
| `research/whisper-wake/scripts/wake_core.py:199-346` (`VadSegmenter`) | `src/wake_worker/core/segmenter.py` (`VadSegmenter`) | One 512-sample block per `feed` yields at most one `Segment` (the legacy took arbitrary chunks, buffered a remainder and returned lists); `now` is injected per block instead of read from `time.perf_counter`; `stats`, `flush()`, `speech_start_s` and the 200 ms `min_segment_samples` guard are not vendored; the ring is rebuilt on `reset()`. The hysteresis, `min_speech_ms`, `min_silence_ms`, pre/post-roll and max-length rules are unchanged. |
| `research/whisper-wake/scripts/common.py:169-211` (`WAKE_VARIANTS`, `normalize_text`, `_word_re`, `detect_makise`) | `src/wake_worker/core/matcher.py` (`normalize`, `PhraseMatcher`, `Match`, `DEFAULT_PHRASE`, `DEFAULT_ALIASES`) | The phrase is per instance instead of a module-level constant and the import-time `MATCHER = common.detect_makise` binding is gone (S6); the variant list becomes `DEFAULT_PHRASE = "Makise"` plus `DEFAULT_ALIASES = ("maquise",)`; punctuation is replaced by spaces before matching; matching returns whole-word offsets into the normalized text instead of a list of canonical variants. |
| `research/wake_v2/session.py:56-128` (`load_segmenter`, `InstructionCapture`) | reference only | Read for the wiring and the `InstructionCapture` endpointing idea; not copied (T5 owns capture/transcription). |

## Third-party runtime dependencies

Versions and licenses are read from the installed metadata in `.venv` (`uv add
faster-whisper`, `*.dist-info/METADATA`), not from upstream web pages.

| Component | Version | License (source of that fact) | Role |
|---|---|---|---|
| faster-whisper | 1.2.1 | MIT — `METADATA` `License: MIT`, `License-File: LICENSE` (MIT, Copyright (c) 2023 SYSTRAN) | ships the Silero VAD ONNX asset used in T3; the ASR engine for T5 |
| ctranslate2 | 4.9.2 | MIT — `METADATA` `License: MIT` (no license file inside the wheel) | inference runtime under faster-whisper |
| onnxruntime | 1.32.0 | MIT — `METADATA` `License: MIT License` and the OSI MIT classifier (no license file inside the wheel) | ONNX runtime that executes the Silero VAD |
| av | 19.0.2 | BSD-3-Clause — `METADATA` `License-Expression: BSD-3-Clause`, `licenses/LICENSE.txt` | audio decoding for faster-whisper |
| huggingface_hub | 2.6.0 | Apache-2.0 — `METADATA` `License: Apache-2.0`, `licenses/LICENSE` | model download/cache client |
| tokenizers | 0.23.3 | Apache-2.0 — `METADATA` classifier `License :: OSI Approved :: Apache Software License` (no `License`/`License-Expression` field, no license file inside the wheel) | Whisper tokenizer |
| numpy | 2.5.5 | BSD-3-Clause — `METADATA` license files | arrays everywhere |

Transitive packages pulled in by those (`flatbuffers`, `protobuf`, `pyyaml`,
`tqdm`, `httpx2`, `truststore`, `filelock`, `fsspec`, `hf-xet`, `click`, `h11`,
`idna`, `anyio`, `typing-extensions`, `packaging`) are not listed per package yet;
`uv.lock` pins them with their metadata.

### Silero VAD asset license

`faster_whisper/assets/silero_vad_v6.onnx` (1 245 151 bytes) is the VAD model this
worker runs. **The faster-whisper wheel contains no license or notice file for that
asset**: `faster_whisper-1.2.1.dist-info/RECORD` lists only the MIT
`faster_whisper-1.2.1.dist-info/LICENSE` (for the faster-whisper code) next to
`faster_whisper/assets/{__init__.py,silero_vad_v6.onnx}`, and neither the wheel nor
`faster_whisper/vad.py` states the asset's license. `vad.py` only says its *code*
is adapted from `https://github.com/snakers4/silero-vad`. The model is used
locally from the installed wheel and is never copied into or committed to this
repository; if redistribution ever becomes necessary, the asset's license must be
confirmed with its upstream before that happens.

## Third-party models and weights

No third-party model or weight is committed to this repository. Models stay in the
untracked HF cache (`HF_HOME` inside the project `.build-cache`) and are fetched only
with the owner's approval. The Silero VAD asset is not downloaded separately: it
arrives inside the `faster-whisper` wheel.

## Planned third-party components

Each row reads "to be confirmed when added": the license is confirmed against the
installed package metadata or the model card before the dependency or model lands.

| Component | Role | License | Status |
|---|---|---|---|
| sherpa-onnx | streaming KWS runtime | Apache-2.0 | planned, to be confirmed when added |
| KWS weights `jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08` | Spanish streaming KWS model | Apache-2.0 | planned; carries its dataset and Piper-voice attribution; **no redistribution** (downloaded locally, never committed) |
| `Systran/faster-whisper-base` | ASR weights | MIT | planned; local cache only |
| `Systran/faster-whisper-small` | ASR weights | MIT | planned; local cache only |
| Piper voice `es_MX-claude-high` | synthetic speech for the tests and the bench corpus | to be confirmed when added | planned; local file only, never committed |
