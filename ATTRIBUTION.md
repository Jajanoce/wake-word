# Attribution

## License of this worker

`wake_worker` is part of the owner's project and is licensed **AGPL-3.0-or-later**,
the same license as the rest of the repository (`core/README.md` names
`GNU AGPL-3.0-or-later`; the license text is `core/LICENSE`) and as the legacy lab
this code comes from (the owner's legacy project `utsuwa-wake-v2`, `LICENSE`, AGPL-3.0).
Every module copied from the legacy tree carries a header naming its origin file
and that license.

## Code copied from the owner's legacy project

Code reused from the owner's legacy project `utsuwa-wake-v2` (the owner's project,
AGPL-3.0, with no per-file license headers). That checkout is read-only: nothing of
it is modified or executed there. T1 and T2 copied no legacy code; T3 vendored the
reusable core and T4 the KWS manifest/engine below.

| Legacy source (path:lines) | Copied into | What changed |
|---|---|---|
| `research/whisper-wake/scripts/wake_core.py:60-71` (`VadConfig`) | `src/wake_worker/core/segmenter.py` (`SegmenterConfig`) | Frozen dataclass; `window` is not configurable (one `sources.BLOCK_SAMPLES` block per call); the pre-roll default is the lab session value of 600 ms (`research/wake_v2/config.py:SessionConfig.pre_roll_ms`) instead of that class's 400 ms. |
| `research/whisper-wake/scripts/wake_core.py:99-141` (`RingBuffer`) | `src/wake_worker/core/ring.py` (`RingBuffer`) | `write` renamed `append`; `written`/`capacity` are read-only properties; `latest()` added for pre-roll reads; input validation message kept. |
| `research/whisper-wake/scripts/wake_core.py:146-174` (`StreamingSileroVad`) | `src/wake_worker/core/vad.py` (`SileroVad`, plus the new `VadModel` protocol) | Same `faster_whisper.vad.get_vad_model().session` entry point and the same 512-sample window with 64 samples of carried context and h/c state; the window size is validated instead of left to a reshape; the heavy import stays inside `__init__`; no `lru_cache` is shared (the session is reused, the state is not). |
| `research/whisper-wake/scripts/wake_core.py:179-194` (`Segment`) | `src/wake_worker/core/segmenter.py` (`Segment`) | Frozen dataclass with only `audio`, `start_ts`, `end_ts`; the sample indices, index counter and wall-clock fields of the legacy record are gone (timestamps are monotonic and derived from the injected `now`). |
| `research/whisper-wake/scripts/wake_core.py:199-346` (`VadSegmenter`) | `src/wake_worker/core/segmenter.py` (`VadSegmenter`) | One 512-sample block per `feed` yields at most one `Segment` (the legacy took arbitrary chunks, buffered a remainder and returned lists); `now` is injected per block instead of read from `time.perf_counter`; `stats`, `flush()`, `speech_start_s` and the 200 ms `min_segment_samples` guard are not vendored; the ring is rebuilt on `reset()`. The hysteresis, `min_speech_ms`, `min_silence_ms`, pre/post-roll and max-length rules are unchanged. |
| `research/whisper-wake/scripts/common.py:169-211` (`WAKE_VARIANTS`, `normalize_text`, `_word_re`, `detect_makise`) | `src/wake_worker/core/matcher.py` (`normalize`, `PhraseMatcher`, `Match`, `DEFAULT_PHRASE`, `DEFAULT_ALIASES`) | The phrase is per instance instead of a module-level constant and the import-time `MATCHER = common.detect_makise` binding is gone (S6); the variant list becomes `DEFAULT_PHRASE = "Makise"` plus `DEFAULT_ALIASES = ("maquise",)`; punctuation is replaced by spaces before matching; matching returns whole-word offsets into the normalized text instead of a list of canonical variants. |
| `research/makise-kws/model-manifest.json` (whole file) and `fetch_model.py:1-22` | `src/wake_worker/models.py`, `src/wake_worker/fetch_models.py` | The repository, full revision, file names and sha256 values are facts copied from that manifest; each size was observed from the Hugging Face object metadata before the first fetch. The `urllib` download loop is replaced by `huggingface_hub`, and the new registry adds `ModelSpec`/`ModelFile`, an `HF_HOME`-derived cache, fail-closed size+sha256 verification and a no-overwrite policy. |
| `research/makise-kws/probe.py:30-93` (`Detector`), `makise.keywords.txt`, `makise-observed.keywords.txt`, `DIAGNOSIS.md:1-30` | `src/wake_worker/detectors/kws.py` | Engine construction, CPU/one-thread settings, threshold 0.25/boost 1.0 and reset-after-hit are kept; `feed` becomes one block per `detect`, the event list becomes `Detection`, `sherpa_onnx` is imported only on construction, unsupported phrases raise `UnsupportedPhraseError`, and the default phrase uses the observed acoustic line (`▁ma qui se @Makise`) because the literal legacy line produced no activations. |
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
| sherpa-onnx | 2.0.1 | Apache-2.0 — `METADATA` `License: Apache licensed, as found in the LICENSE file`, `License-File: LICENSE` | streaming keyword-spotter runtime, CPU provider |
| sherpa-onnx-core | 2.0.1 | Apache-2.0 — `METADATA` `License: Apache-2.0` (native runtime pulled in by `sherpa-onnx`) | ONNX runtime bindings for the keyword spotter |
| sentencepiece | 0.2.2 | Apache-2.0 — `METADATA` `License-Expression: Apache-2.0` (no license file inside the wheel) | BPE tokenization for keyword lines |
| tokenizers | 0.23.3 | Apache-2.0 — `METADATA` classifier `License :: OSI Approved :: Apache Software License` (no `License`/`License-Expression` field, no license file inside the wheel) | Whisper tokenizer |
| numpy | 2.5.5 | BSD-3-Clause — `METADATA` license files | arrays everywhere |
| sounddevice | 0.5.6 | MIT — `METADATA` `License-Expression: MIT`, `License-File: LICENSE` | the PortAudio input stream behind the lease-bound microphone source; binds the system library, which is not bundled |
| cffi | 2.1.1 | MIT-0 — `METADATA` `License-Expression: MIT-0`, `License-File: LICENSE` | CFFI bindings pulled in by sounddevice |
| pycparser | 3.12 | BSD-3-Clause — `METADATA` `License-Expression: BSD-3-Clause`, `License-File: LICENSE` | C parser used by CFFI |

Transitive packages pulled in by those (`flatbuffers`, `protobuf`, `pyyaml`,
`tqdm`, `httpx2`, `truststore`, `filelock`, `fsspec`, `hf-xet`, `click`, `h11`,
`idna`, `anyio`, `typing-extensions`, `packaging`) are not listed per package yet;
`uv.lock` pins them with their metadata.

### PortAudio (system library, not redistributed)

`sounddevice` 0.5.6 is only a Python binding: it loads the PortAudio shared
library the host system provides (`/usr/lib/libportaudio.so.2`, Arch package
`portaudio 1:19.7.0-4.1`, MIT). PortAudio is **not bundled, copied or
redistributed** by this project; the wheel in `.venv` contains the binding and
its CFFI dependency only. The microphone is opened only while the worker holds
the host's lease, and only the owner-run `tests/test_mic_hardware.py` uses the
real library.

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

No third-party model or weight is committed to this repository. The Silero VAD
asset is not downloaded separately: it arrives inside the `faster-whisper` wheel.
The KWS weights are fetched explicitly into the untracked model cache and are never
copied into the worktree.

### KWS weights `jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08`

Pinned at revision `b55eae785857eba4af1e24b200104354be23a975`; the seven files and
their sizes/sha256 are in `src/wake_worker/models.py` (seven files, 14 497 362 bytes
in total). The local fetch verified all seven hashes.

The legacy lab's caveat (`research/makise-kws/README.md:60`): *"The repository
declares an Apache-2.0 label, but its card qualifies it with training-data/Piper-voice
attribution obligations. A standalone LICENSE and the referenced
`MODEL_DESCRIPTION.md` and `TEST_RESULTS.md` are absent from the published inventory.
Training recipe, voice provenance and the author's reported accuracy are therefore
not independently verified. Do not redistribute/bundle the weights before clarifying
these obligations."* Its results note (`RESULTS.md:46`): *"Training provenance and
redistribution conditions require clarification: model card references reports not
present in the repository and qualifies its Apache-2.0 label with data/voice
obligations."*

Observed in the pinned repository's own `README.md` (a pinned file; no standalone
LICENSE is in the inventory):

- front matter: `license: apache-2.0`;
- training data: "Multilingual LibriSpeech (MLS) Spanish, 300 h, plus Piper-TTS
  keyword augmentation";
- "Code/recipe: icefall & sherpa-onnx (Apache-2.0). Training data: MLS (CC BY 4.0,
  derived from LibriVox) and MUSAN; keyword audio synthesized with Piper voices.
  **Verify the license of each specific Piper voice and confirm attribution
  requirements before redistribution.** `license:` above is a suggested default —
  adjust to match your data/voice obligations."

**No redistribution**: the weights stay in the local cache, are never committed, and
are never bundled with the mod. The repository's `MODEL_DESCRIPTION.md`,
`TEST_RESULTS.md`, diagrams and int8 exports were not downloaded (they are outside
the pinned file list).

## Whisper weights `Systran/faster-whisper-base` and `Systran/faster-whisper-small`

Pinned in `src/wake_worker/models.py` from the legacy
`research/whisper-wake/model-lock.json`:

| Spec | Repository | Revision | Files | Bytes |
|---|---|---|---|---|
| `whisper-base` | `Systran/faster-whisper-base` | `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66` | config.json, model.bin, tokenizer.json, vocabulary.txt | 147 882 941 |
| `whisper-small` | `Systran/faster-whisper-small` | `536b0662742c02347bc0e980a01041f333bce120` | config.json, model.bin, tokenizer.json, vocabulary.txt | 486 212 372 |

The lock's `model_sha256` is the sha256 of `model.bin`
(`d01c3014…a0a6a9` for base, `3e305921…70d671` for small). The byte total is
exactly the four listed files (the repository's `README.md` and `.gitattributes`
are not model files and were not fetched). The other three sha256 values were
observed from the pinned revision and checked against the repository's git blob
object ids before being recorded in the registry. Both fetches verified all four
hashes.

License: both model cards declare `license: mit` in their front matter. **Neither
repository publishes a standalone LICENSE file in its file list**;
`.gitattributes`, `README.md`, `config.json`, `model.bin`, `tokenizer.json` and
`vocabulary.txt` are the complete inventory. The MIT label is therefore taken from
the model card as published, not from an observed license text. The weights are
converted from `openai/whisper-base` / `openai/whisper-small` and stay in the local
cache: never committed, never bundled.

## Planned third-party components

Each row reads "to be confirmed when added": the license is confirmed against the
installed package metadata or the model card before the dependency or model lands.

| Component | Role | License | Status |
|---|---|---|---|
| Piper voice `es_MX-claude-high` | synthetic speech for the tests and the bench corpus | to be confirmed when added | planned; local file only, never committed |
