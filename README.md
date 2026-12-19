# Wake Word

Wake Word is the wake-word and local voice-transcription mod for **Modora** on
Linux (x86_64). Once installed and started, it listens to the microphone and,
when it hears the configured wake phrase (the default is `Makise`), records what
you say next and transcribes it locally with Whisper (`faster-whisper`), using
Silero VAD to find speech. Modora then sends that transcript as your chat
message, so you can talk to your companion hands-free.

With the **handoff** setting on (the default), saying the phrase and the request
in one breath, for example "Makise, what time is it?", is transcribed from the
same speech segment, and the wake phrase itself is removed from the transcript.

An optional, experimental **barge-in** lets the wake word interrupt the
companion's spoken reply: turn on **Interrupt her reply with the wake word** for
the `modora.wake` entry in **Settings → Mods**. It is off by default and meant
for use with headphones.

Everything runs locally: the mod never sends audio anywhere, and Modora never
downloads models for it.

The compiled worker is a child process that Modora's Mod Host launches and talks
to over a stdout pipe. The seam protocol lives in `src/wake_worker/protocol.py`,
and stdout carries protocol bytes only. Its reusable core (ring buffer, Silero
VAD, segmenter, phrase matcher) is in `src/wake_worker/core/`.

## Install and use in Modora

The release package `modora.wake` is a compiled binary, so using it needs no
Python and no `uv`.

### Requirements

- Linux x86_64 with glibc 2.28 or newer, `libstdc++` and PortAudio.
- Modora for Linux (desktop app).
- A microphone, and an internet connection once, to download the models.
- For GPU inference, a working NVIDIA driver with CUDA 12 libraries. With the
  default `device: auto`, the mod checks the CUDA runtime and safely falls back
  to the CPU if it is missing or fails.

### 1. Download the release

Download `modora.wake-<version>-linux-x86_64.tar.gz` and `SHA256SUMS` from the
[releases of this repository](https://github.com/Jajanoce/wake-word/releases),
check the archive and extract it:

```sh
sha256sum --check --strict SHA256SUMS
tar -xzf modora.wake-<version>-linux-x86_64.tar.gz
```

This gives you a `modora.wake/` folder with `mod.json` and the `wake-worker`
binary.

### 2. Download the models

Models are not bundled. From the extracted folder, run:

```sh
cd modora.wake
./wake-worker fetch-models whisper-small
```

By default the models go to `~/.local/share/modora-wake-word/models`. Keep this
folder if you move or delete the extracted release. Details, other models
(`whisper-base`, `kws`) and custom folders are in [docs/RELEASE.md](docs/RELEASE.md).

### 3. Import and activate the mod

1. In Modora, open **Settings → Developer** and enable **Enable Mods
   administration**. **Mods** then appears in the settings navigation.
2. Open **Settings → Mods**, click **Import package**, enter the full local path
   of `modora.wake/mod.json` (the file, not the folder or the archive), click
   **Inspect package**, then **Approve and install**.
3. Click **Activate**.

### 4. Configure and start

In the mod's settings you can leave the defaults: `models_dir` = `models` (the
mod then finds the models in `~/.local/share/modora-wake-word/models` on its
own), `device` = `auto`, `engine` = `whisper`, `whisper_model` = `small`. Set
`phrase` to the wake word you want (for example `Maria`) and save.

Click **Start process**. The state goes to `running` and the mod starts
listening. Settings are read at start only: after changing one, stop and start
the process again.

### 5. Talk to your companion

Say the wake phrase followed by your request. The transcript is sent to Modora
as a chat message, and the reply needs a configured chat provider.

### Updating and removing

- **Update:** import the new `mod.json` from **Settings → Mods** and approve the
  update. Models in `~/.local/share/modora-wake-word/models` stay in place.
- **Uninstall** keeps the mod's data; **Purge** deletes the mod's private data
  directory, but not the models in the per-user folder outside it.

Error codes shown in the Process panel are listed in
[Last error in the Process panel](#last-error-in-the-process-panel).

## Development

Python 3.12 is managed by uv and every uv/HF cache lives in the repository's own
`.build-cache/wake` cache, so nothing is written to `~/.local/share`, `~/.cache`
or `/tmp`. From this directory:

```sh
source env.sh
uv sync                 # add `--extra gpu` for the pip CUDA runtime wheel
uv run pytest -q
```

`env.sh` also exports `TMPDIR` inside `.build-cache`, and `tests/conftest.py` points
pytest's `--basetemp` at `$TMPDIR/pytest`, so test scratch never lands in `/tmp`.
`uv.lock` is committed and `.venv/` is not. The project is not built as a wheel yet
(`[tool.uv] package = false`), so pytest adds `src/` to `sys.path`.

### Test suite status and skipped tests

One run on the development machine at commit `91b3bd2`:

```sh
source env.sh && uv run pytest -q      # or: .venv/bin/python -m pytest -q
```

It reported 663 passed and 38 skipped in about 11 s, with no network and no
microphone. Those are the counts at the time of writing, not a guarantee: they
change as tests are added, and the run command is the source of truth. Nothing
was downloaded for them; the skips, by cause:

| cause | skips | where |
| --- | --- | --- |
| no Piper text-to-speech binary and voice, so real speech cannot be synthesised | 20 | 16 across `tests/test_kws.py`, `tests/test_main_e2e.py` and `tests/test_whisper.py`, plus 4 in `tests/test_core_vad.py` |
| models absent from the repository cache (a fresh checkout has none) | 17 | 14 KWS model tests in `tests/test_kws.py`, 3 whisper-small end-to-end tests in `tests/test_main_e2e.py` |
| owner-run microphone hardware test, gated by `WAKE_TEST_MIC=1` | 1 | `tests/test_mic_hardware.py` |

No skip comes from `ffmpeg` in this run: `tests/speech.py` looks for it too, but
reports the missing Piper binary first. None of these skips affects installing
and using the mod in the Modora UI; they matter to those tests and to the
[engine bench](#engine-bench-d-w2-s5), which also needs Piper. The 17 model
tests would run if the models were placed in `<repo>/.build-cache/wake/models`.

## Seam conformance

The wire is the frozen process-mod seam v0, defined by Modora's Mod Host (spec
revision `2a41b5b354b176803a0e608f075cac2132ea115c`, host branch
`feat/mod-host-process`). The seam specification is maintained in the Modora
development workspace and is not part of this repository, but the parts the
worker relies on are captured here:
`tests/seam_vectors.py` copies the spec's constants, closed sets and Appendix A
vectors, and `tests/test_seam_vectors.py` pins the implementation to them, so no
constant or field can drift silently.

| Spec area | State |
|---|---|
| §3 framing: `u32` big-endian length + one JSON object, 1–65,536 B, no newline; empty/oversize/truncated/invalid UTF-8/malformed JSON/duplicate keys fatal; EOF clean only at a frame boundary | conforms |
| §4 handshake: `hello{protocol:1,session_token,generation}` → `ready` as the **first** frame, one-shot, token echoed verbatim and never logged, `capabilities` closed/distinct/≤3, `mod_id` a valid v1 id | conforms |
| §5 catalogue: 8 host → mod and 9 mod → host types, `deny_unknown_fields`, fieldless `capture`/`pause`/`resume`/`quit`, UTF-8 byte bounds, `u64` counters, `sample_rate` 8,000–48,000, finite `score`/`confidence` | conforms |
| §5.3 closed error codes `E_PROTOCOL`, `E_CAPABILITY`, `E_AUDIO_DEVICE`, `E_MODEL`, `E_INTERNAL` | conforms |
| §6 lease: grant opens the stream, revoke closes it **before** `lease_released` (1 s deadline), the epoch is carried on every audio-derived message | conforms |
| §7 drop policy: after `ready` an unknown type, a foreign-generation `hello` and a stale lease are discarded, the 8th consecutive discard is fatal; a malformed known message is fatal at once; before `ready` nothing is written but `ready` | conforms |
| §8 shutdown: `quit` → `status{stopped}` → exit 0 | conforms; grace and the signals are host-side |
| §9 stderr: logs only; `WAKE_*` output is a Wake Word convention, not a seam requirement | conforms |
| §10 host-side parameters (handshake timeout, `ping` cadence, grace, capture timeout) | not fixed by the spec; the worker owns `hello_timeout_s` and answers `ping` at once |
| §11 manifest v2 | the developer package (`src/wake_worker/package/`) carries the manifest with id `modora.wake` = `ready.mod_id`, one `linux` platform row and the digest of its entry |
| §12 and Appendix A: the 17 golden vectors | reproduced byte for byte, including the `ready`/`pong`/`lease_released` frames the worker emits |

The seam carries **no settings**: the host writes `launch-settings.json` into the
package data directory (the worker's cwd) before each launch, outside the wire,
and the worker reads it once at startup. That is the supervisor decision of T8a,
with the file name set by the host coordinator's contract update (ODD T9). The
host's own `settings.json` in the same directory is host-internal: the worker
never reads it and never writes it. The manifest's `settings` describes the
delivered values for the host UI (§11).

Worker failure → wire code: audio open/read failure → `E_AUDIO_DEVICE`; wake
engine or ASR failure (and a capture with no transcriber) → `E_MODEL`; a second
`lease_granted` while one is held → `E_PROTOCOL`; a fatal frame or a malformed
message is not reported at all because the worker stops (exit 2). The spec leaves
those mod-side choices open (§14).

## Running the worker

`python -m wake_worker` speaks the seam on stdout. Settings come from a file the
host writes (`launch-settings.json`, below) and, only as a developer fallback
when that file is missing or invalid, from the environment. With no arguments
(argv = the entry only) argv is never read for behavior and the seam never
touches the network; the explicit `wake-worker fetch-models ...` subcommand never
starts the seam (see [Release package](#release-package-linux-x86_64)).

### Microphone backend

Without `dev_wav_path` the lease's `device` selects a PortAudio input, and the
stream exists only while the worker holds the host's microphone lease: `open()`
runs inside lease handling, `close()` runs before `lease_released`, and `pause`,
`revoke` and a TTS suspend (a revoke) release it. Building the source or reading
the settings never imports `sounddevice` and never touches a device.

- `device` `""` or `"default"` selects PortAudio's default input. Any other value
  is resolved in this order: a literal exact-name match among input-capable
  devices wins first (an output with the same name does not make that input
  ambiguous); a name whose only exact match is output-only is rejected with a
  `SourceError` (e.g. `HDMI Output` never opens `Monitor of HDMI Output`); then a
  case-insensitive exact match among inputs (ambiguity is decided only here);
  then a case-insensitive substring among inputs. Ambiguous or no match is a
  `SourceError`; integer indexes are not accepted because the frozen seam
  carries a name (at most 128 bytes). Open question for the host: it must send
  PortAudio device NAMES.
- The stream is callback-driven: PortAudio's thread pushes copied, mono
  `float32`, 16 kHz, 512-sample blocks into a bounded deque (32 blocks, about
  1 s). A full queue drops the oldest block; the callback only counts the
  overflow burst and the next `read()` emits one stderr line per burst, so the
  realtime thread never touches logging. `read()` waits at most
  `read_timeout_s` (default 50 ms) for a block and otherwise returns `None` ("no
  block yet"). The microphone is a non-finite source (`FrameSource.finite =
  False`), so the worker keeps the stream open, drains host messages and reads
  again; a finite source such as the developer WAV keeps the old rule that
  `None` means the stream ended. If no block arrives for `stall_timeout_s`
  (default 3 s; the startup grace is the same and starts when the stream
  starts), `read()` raises `SourceError("audio stalled ...")` and the worker
  answers `error{E_AUDIO_DEVICE}` before pausing. `close()` aborts the stream
  without waiting for buffered audio, clears the queue and is idempotent; a
  later `open()` starts empty.
- `XDG_RUNTIME_DIR`: the host launches with an empty environment, and PortAudio's
  PulseAudio backend needs the per-user runtime directory to find the server. The
  worker derives `/run/user/<uid>` in-process, or validates an inherited value in
  a standalone launch, and accepts it only when it exists, is a real directory
  (no symlink), is owned by the uid, and has mode exactly `0700`. It sets the
  variable before importing `sounddevice`; there is no fallback to the
  system-mode server. An unusable directory keeps the worker running without
  audio: the next `lease_granted` answers `error{E_AUDIO_DEVICE}` with the reason
  on stderr, and `ping` is still answered. There is no new exit code.
- `sounddevice` 0.5.6 drives the system PortAudio (`/usr/lib/libportaudio.so.2`);
  neither is bundled or redistributed (see [ATTRIBUTION.md](ATTRIBUTION.md)).

The automated suite never opens the real microphone: `tests/test_mic.py` injects
a fake `sounddevice` through `sys.path`. The owner-only check is
`tests/test_mic_hardware.py`, skipped unless `WAKE_TEST_MIC=1` (marker
`hardware`); it opens the default input first in a fresh process with
`XDG_RUNTIME_DIR` removed from the environment, and only then lists the devices
and collects 31 non-`None` blocks under an overall deadline (a transient `None`
is normal for a live source). Physical validation P-A12 stays with the owner.

### The settings file (`launch-settings.json`, T8a/T9)

The host writes one JSON document into the package data directory, which is the
worker's cwd, before every launch:

```json
{"schemaVersion": 1, "modId": "modora.wake", "values": {"phrase": "Makise"}}
```

The worker reads exactly `<cwd>/launch-settings.json` -- a relative path, no
other location, no search upwards, and **no hot reload** (a change needs a
restart). The host's own `settings.json` in the same directory is host-internal
and is never read or written by the worker. The envelope is strict: only
`schemaVersion`, `modId` and `values`, with `schemaVersion` exactly `1` and
`modId` exactly `modora.wake`. Every `values` key is optional inside a valid
file:

| key | type | default | meaning |
| --- | --- | --- | --- |
| `phrase` | string, up to 64 characters after trim; empty or whitespace-only means the default | `"Makise"` | S6 wake phrase |
| `engine` | `whisper`, `kws` | `"whisper"` | wake engine; `energy` is accepted for tests only and never advertised |
| `whisper_model` | `base`, `small` | `"small"` | CTranslate2 model for the Whisper engine and every capture |
| `device` | `auto`, `cpu`, `cuda` | `"auto"` | `auto` verifies the CUDA runtime (preload plus both cuBLAS sonames) before choosing CUDA `float16`; a runtime or first-inference CUDA failure falls back to CPU `int8` |
| `handoff` | JSON boolean | `true` | reuse the detected wake segment for `capture` (T7) |
| `dev_wav_path` | string | `""` | developer-only WAV source instead of the microphone; `""` uses the lease's `device` |
| `models_dir` | string | `"models"` | models root; absolute or cwd-relative. Host defaults `"models"` (or `""`) try `<cwd>/models` then the fixed per-user folder (see [Where the models live](#where-the-models-live)); any explicit custom path (including `./models`) is strict, no fallback |

`models_dir` is this worker's addition to the supervisor's list of settings: the
seam's launch environment carries no `HF_HOME`, so the host has to be able to say
where the downloaded models live. The host never downloads models: fetching is a
manual step (`./wake-worker fetch-models ...` in the release binary, or
`python -m wake_worker.fetch_models ...` from source, below). The release
binary defaults to a fixed user folder outside the release and data directory:
`~/.local/share/modora-wake-word/models` (standard POSIX) or
`$XDG_DATA_HOME/modora-wake-word/models` when `XDG_DATA_HOME` is absolute and
non-empty. A host purge deletes `data/<id>`, including a `<cwd>/models`, but not
paths outside it. Only the standard POSIX `~/.local/share/modora-wake-word/models`
is found automatically by the default `models_dir`; a custom XDG base needs the
printed base as `models_dir` (see [Where the models live](#where-the-models-live)).

Precedence: a **valid file** wins over the `WAKE_*` **environment**, which wins
over the **safe defaults**. One unknown key at any level, a wrong type, a wrong
`schemaVersion` or `modId`, a duplicate JSON key, a non-finite number or
malformed JSON invalidates the **whole** file: the fallback applies and one
`settings:` line on stderr says why (never stdout, and the worker never crashes
on it). A missing file is normal and also logs one line. An **empty phrase** is
the one value that does not invalidate the file: `""` (or whitespace) is a
missing phrase, so the default phrase applies, one extra `settings:` line says
so, and every other value is kept -- the host sends `""` for an unset string
setting.

### Where the models live

A valid `launch-settings.json` selects **host mode**. With default `models_dir`
(`"models"` or `""`), each model (`kws` and Whisper independently) verifies
`<cwd>/models` (`data/<id>/models`) first; only if missing or invalid there does
it fall back to the fixed per-user folder: absolute non-empty `XDG_DATA_HOME`
(`$XDG_DATA_HOME/modora-wake-word/models`), else absolute non-empty `HOME`
(`$HOME/.local/share/modora-wake-word/models`), else POSIX `pwd` home
(`pwd.getpwuid(os.getuid()).pw_dir`) for `~/.local/share/modora-wake-word/models`.
A failed or relative lookup fails closed naming `<cwd>/models`. Any other
`models_dir` (including `./models`) is strict: only that path, no fallback;
invalid in both default locations fails closed (exit 4) without network.

Mod Host uses `env_clear()`, so a `XDG_DATA_HOME` set only in your terminal
during `fetch-models` is invisible to the worker: automatic discovery means the
standard POSIX `~/.local/share/modora-wake-word/models` (from `HOME` or the POSIX
home). If fetch used a custom `XDG_DATA_HOME`/override, set `models_dir` to the
printed base unless it is that standard path; an `XDG_DATA_HOME` in the launch
environment is honored.

Host mode **ignores** `WAKE_MODELS_DIR` and `HF_HOME`: the host launches the
worker with an empty environment, so its file is the only settings source. A
missing model fails closed on the named root, and exit 4 names it.

Without a valid file the worker is a **standalone** launch: no file, an invalid
file, or a developer environment run. Its pre-T8a precedence is unchanged:

1. `WAKE_MODELS_DIR`;
2. the `models` sibling of `HF_HOME` when that is set;
3. the project cache `.build-cache/wake/models`.

The release binary's manual `fetch-models` CLI is the one exception to that
standalone precedence: for a frozen binary the order is `--models-dir`,
`WAKE_MODELS_DIR`, then a fixed user folder outside the release,
`$XDG_DATA_HOME/modora-wake-word/models` when `XDG_DATA_HOME` is an absolute
non-empty path, else `$HOME/.local/share/modora-wake-word/models` when `HOME`
is absolute and non-empty. `WAKE_CACHE_ROOT` and `HF_HOME` never redirect the
frozen CLI, and with no usable location it fails as a usage error (exit 2,
stderr asks for `--models-dir`, stdout empty) before writing or downloading
anything. The subcommand prints the final absolute base once on stdout as
`Models base (models_dir): <path>`; use that printed base as `models_dir` for a
custom folder or an override the host will not see (see [Where the models live](#where-the-models-live)). Source
`python -m wake_worker.fetch_models` and no-argument worker runs keep the
repository cache and seam settings.
The mode decides, never directory existence: an existing empty `<cwd>/models`
is ignored without a settings file, a valid file follows the host rule, and an
invalid file logs one `settings:` line and falls back to the standalone behavior.

### Developer environment (fallback)

The `WAKE_*` variables are a developer fallback, not a delivery path: the host
launch environment is empty and the spec says no host behavior depends on them.
They apply only when `launch-settings.json` is absent or invalid:

| variable | meaning |
| --- | --- |
| `WAKE_ENGINE` | `whisper` (default), `kws`, or `energy`. `whisper` transcribes each VAD segment; `kws` is the opt-in low-power streaming sherpa-onnx keyword spotter; `energy` is the test-only placeholder. |
| `WAKE_WHISPER_MODEL` | `small` (default) or `base`: which pinned CTranslate2 Whisper model the Whisper engine and every capture transcriber use. |
| `WAKE_DEVICE` | `auto` (default), `cpu`, or `cuda`. `auto` verifies the CUDA runtime before choosing CUDA `float16` and falls back to CPU `int8` on a runtime or first-inference CUDA failure; an explicit device never falls back. |
| `WAKE_PHRASE` | S6 wake phrase; defaults to `Makise`. It reaches both real engines, and each derives its hint prompt from it (`Vocabulario: Makise.`). The energy placeholder ignores it. |
| `WAKE_DEV_WAV` | Developer-only audio: a 16 kHz mono 16-bit WAV replayed block by block through `WavFileSource`. Unset means the lease's `device` selects the microphone backend (see [Microphone backend](#microphone-backend)). |
| `WAKE_HANDOFF` | `on` (default) or `off`: answer `capture` from the VAD segment that produced the wake (one-breath «Makise, abre la ventana») instead of recording a second utterance. Note the file uses a JSON boolean, the variable `on`/`off`. See [Wake-utterance handoff](#wake-utterance-handoff-t7). |
| `WAKE_MODELS_DIR` | standalone models root; defaults to the `models` sibling of `HF_HOME` when that is set, else the project cache `.build-cache/wake/models`. Ignored in host mode, like `HF_HOME`. |

### Empty environment

The host launches the process with an **empty** environment (`env_clear()`: no
`PATH`, no `HOME`), `argv` = the entry only, and cwd = the package data
directory (spec Addendum A.3). Nothing the worker needs comes from a variable:
the settings file is relative to the cwd, every configured path is absolute or
cwd-relative, and the models root comes from `launch-settings.json` (host mode:
its `models_dir`, default `models` applying the fallback above; the POSIX home
needs no variable) or, without that file, from the standalone project cache.
`XDG_RUNTIME_DIR` is derived and validated
in-process when it is absent (see [Microphone backend](#microphone-backend)), so
it is never required from the environment.
`HOME`, `PATH`,
`HF_HOME`, `TMPDIR` and the `XDG_*` variables are never required. The tests
spawn the interpreter with `env={}` (a `-I -c` bootstrap supplies the module
path, so not even `PYTHONPATH` is used), drive the real frame codec, and check
that the worker writes nothing to its cwd.

The defaults follow the D-W2 measurement in [RESULTS.md](RESULTS.md) §6: through
the VAD pipeline whisper-small kept every wake and produced no false positive in
that corpus, while KWS lost one utterance in three, so KWS is an explicit opt-in
(`WAKE_ENGINE=kws`). Whisper gates on the phrase match alone, with no confidence
threshold; KWS keeps its 0.25 spotter threshold. The handoff is on by default;
the listening engine is otherwise unchanged.

### Exit codes

| code | meaning | protocol bytes on stdout | host handling (suggestion) |
| --- | --- | --- | --- |
| 0 | clean shutdown (quit or host EOF at a frame boundary) | yes: `ready` and the session frames | normal stop; do not restart |
| 1 | unexpected exception (traceback on stderr) | possible, if it happens after `ready` | a defect: report the stderr traceback; not retryable without a fix |
| 2 | fatal protocol error | possible, if it happens after `ready` | fix the protocol mismatch; a retry without a change fails again |
| 3 | bad handshake before ready | none | fix the handshake; a retry without a change fails again |
| 4 | launch/engine configuration failure before any protocol byte | none | a setup problem: supply the models or change the settings; a retry without a change cannot succeed |

`wake_worker.__main__.EXIT_CODES` is the single source of the code/meaning rows
and `tests/test_exit_codes.py` compares this table against it, so the two cannot
drift. Exit 4 happens before `ready`: stderr carries one
`engine configuration failed` line and stdout carries no protocol byte, because
a worker that cannot listen must never claim the seam. An invalid
`launch-settings.json` is **not** an exit 4: it falls back and the model decides.
Everything else goes to stderr as `logging` output; nothing is ever printed.

The host handling column is a suggestion, not a seam requirement: of these, only
4 is a setup problem the user can fix by supplying models or changing a setting,
so retrying it without a change cannot succeed.

v0 limitations, all deliberate:

- The microphone is lease-bound and name-addressed: the lease's `device` must
  match a PortAudio input name (literal exact input first, then a rejected
  output-only exact name, then a case-insensitive exact input, then a
  case-insensitive substring among inputs); numeric device indexes are not
  accepted. The real-voice/microphone room check (P-A12) stays with the owner;
  the automated suite uses the fake backend only.
- Distribution is open: the developer package below bakes absolute interpreter
  paths and is not relocatable (D-W3).
- Transcription runs synchronously inside the single loop, so a slow ASR engine
delays `ping` for the length of one inference. A later task threads it.
- The `energy` engine (a loud-segment placeholder) is test-only; the process now
tests the selected model and loads the real engine at launch. A capture with the
`energy` engine has no transcriber, so it answers `error{E_MODEL}` exactly as
before; `kws` and `whisper` captures transcribe with Whisper.
- Capture endpointing uses a fixed block-RMS threshold
(`worker.CAPTURE_SILENCE_RMS`), not a VAD; once speech has been seen, silence
closes the recording after `capture_tail_silence_s` (default 1.0 s, 32 blocks
= 1.024 s), with `capture_max_s` (default 8 s) as the hard cap.
- The first CUDA inference after a fresh boot can be several hundred milliseconds
longer: CTranslate2 4.9.2 ships the sm_120 kernels but the driver still pays its
one-time module/JIT load.
- When the developer WAV runs out, the stream stays open but is no longer read;
the worker keeps answering host messages and a `capture` is discarded.

## Install and use from source (developer package, local use)

End-to-end path from this repository to a running mod in the Modora mod
administration UI. Users of the release package should follow
[Install and use in Modora](#install-and-use-in-modora) instead. It stays a developer package: the entry bakes absolute paths
of this machine, so it is not relocatable and not distributable (D-W3). The
build mechanics, the atomic publish and the manifest fields are in
[Developer test package](#developer-test-package-host-i6-developer-only) below.

### Prerequisites

- `uv`.
- Python 3.12, provided by uv's managed interpreter: the system Python is not used.
- The system PortAudio library (`/usr/lib/libportaudio.so.2`, Arch package
  `portaudio`).
- A working NVIDIA driver only for GPU inference: the CUDA runtime wheel arrives
  with `uv sync --extra gpu`, and no system CUDA installation is used.
- PulseAudio or PipeWire-pulse running for the user session.

The first `uv sync` needs the caches in `.build-cache/wake` or network access. An
offline sync works when the uv cache and the managed Python are already present
there.

### Step 1: synchronise the environment

```sh
source env.sh
uv sync --extra gpu        # add --offline when the cache is complete
```

### Step 2: prepare the models

The host **never downloads models**, so you provide them. They live under one
directory, one subdirectory per model:

```text
<models_dir>/whisper-small/config.json
<models_dir>/whisper-small/model.bin
<models_dir>/whisper-small/tokenizer.json
<models_dir>/whisper-small/vocabulary.txt
<models_dir>/whisper-base/        # optional
<models_dir>/kws/                 # optional, only for engine kws
```

The `models_dir` setting defaults to `models`: host mode checks
`<package data directory>/models` first, then the fixed per-user folder (see
[Where the models live](#where-the-models-live)); custom paths are strict. A
purge deletes `<package data directory>`; only paths outside it survive (such as
the fixed per-user folder or an absolute `models_dir` outside it). A relative
custom path is purged if it resolves inside it.

If you already have models in a local directory (for example one that holds
`whisper-small`, `whisper-base` and `kws`), you can point `models_dir` at that
absolute path and skip the download. The startup measurement in
[Operational notes](#operational-notes) used such a local directory with
whisper-small. Otherwise, point `models_dir` at the directory where you prepared
the models, or use the standard fallback above. For the compiled release,
`~/.local/share/modora-wake-word/models` is the standard default model
directory.

The repository's own cache, `<repo>/.build-cache/wake`, holds **no models**: a
fresh checkout has only the uv cache and the managed Python there, so the tests
that need models are skipped (see [Test suite status and skipped
tests](#test-suite-status-and-skipped-tests)). The host never downloads models
either, so `models_dir` (or the default host fallback) must resolve to a
directory that already has them.

To fetch the pinned models manually, with network access:

```sh
source env.sh
uv run python -m wake_worker.fetch_models whisper-small   # also whisper-base, kws
```

It writes under `<repo>/.build-cache/wake/models` (or `$WAKE_MODELS_DIR`) and
verifies every file's size and SHA-256 against the pins in
`src/wake_worker/models.py`.

### Step 3: build the package

```sh
source env.sh
uv run python src/wake_worker/package/build_dev_package.py
```

It writes `<repo>/.build-cache/wake/package/modora.wake/{manifest.json,run.sh}`
(or under `$WAKE_CACHE_ROOT/package`) and prints the package directory and its
platform digest row, then `manifest:` (the exact file to import in step 4),
`entry:`, `digest:` and a closing `note:` reminding you to re-import after a
rebuild.

### Step 4: import it in the administration UI

1. Settings, Developer, Mods: enable **Enable Mods administration**. It is a
   local developer toggle, and the Mods page stays blocked without it.
2. Settings, Mods: choose **Import package**. The field is **Package path** and
   takes the local path of the JSON file `manifest.json` -- a file path, not a
   directory or an archive; its parent directory is the package root.
3. **Inspect package** shows the id `modora.wake`, the version, the capabilities
   and the digest, and re-verifies the digest of `run.sh`. **Approve and
   install** installs it.

### Step 5: activate, configure and start

Click **Activate**: **Start** stays disabled until the mod is active. In the
settings form set `models_dir` to the absolute models directory from
[Step 2](#step-2-prepare-the-models) and save. The other defaults are
phrase `Makise`, engine `whisper`, `whisper_model` `small`, device `auto`,
handoff on, `dev_wav_path` empty. Click **Start process**: the state goes
`starting`, then `running`, and the microphone starts listening.
Pause/Resume microphone and Stop process are on the same panel.

### Step 6: use it

Say the phrase followed by the request, for example "Makise, ...". The worker
proposes the transcript to the host, and Modora sends it as a chat
message (a reply needs a configured provider). The real microphone and voice are **not validated
yet** (owner check P-A12).

### How the install works

The host copies **only** `mod.json` (the manifest) and the entry `run.sh` into
its private package store,
`<app data>/mods/v1/packages/modora.wake/<version>/` (directories `0700`, entry
`0700`). The interpreter, this repository's `src/` and the `.venv` stay where
they are, and the digest covers only `run.sh`. This repository and its `.venv`
must therefore stay at their current paths while the mod is installed; the
package is not relocatable and not distributable (decision **D-W3** is open).
After a rebuild -- a changed interpreter path, or any change to `run.sh`, changes
the digest -- import the new `manifest.json` again; the UI offers it as an
update.

The worker's working directory is the host's private data directory,
`<app data>/mods/v1/data/modora.wake/`, where the host writes
`launch-settings.json` before every start. There is no hot reload: after
changing a setting, Stop and Start. `<app data>` is the Modora application data
directory of the build you run (the identifier is
`com.modora.app`; confirm it on your machine). Uninstall keeps the data
directory; Purge deletes it, including `models/` and relative custom paths inside
it. Only paths outside `data/<id>` survive.

### Operational notes

- Quit the application normally from its UI. Killing it with SIGTERM/SIGKILL can
  leave a run marker, and the next start may open in safe mode (host behaviour
  reported by the host team).
- While a worker is starting, the host may hold its registry lock for up to the
  5 s handshake limit, so the Mods page and other administration calls can pause
  briefly (known host limit, recorded in seam addendum C.13).
- The worker answers the handshake in about 1.3 s cold and 0.7 s warm: a single
  measurement on the development machine (RTX 5070 Ti, `whisper small`, models
  already on disk), not a guarantee.

### Last error in the Process panel

The host codes below come from the seam and from the worker's exit table.

| code | meaning and fix |
| --- | --- |
| `E_WORKER_CONFIG` | worker exit 4: models missing or not matching the pinned hashes, or an invalid engine setting; check `models_dir` and the stderr tail |
| `E_WORKER_HANDSHAKE` | worker exit 3 |
| `E_WORKER_PROTOCOL` | worker exit 2 |
| `E_WORKER_CRASH` | worker exit 1; the traceback is on stderr |
| `E_TIMEOUT` | no `ready` within 5 s |
| `E_DIGEST` | `run.sh` changed after import; rebuild and re-import |
| `E_ENTRY` | the entry is missing or not executable, usually because the repository or `.venv` moved |
| `E_PLATFORM` | no manifest row for this CPU architecture; the package declares linux/x86_64 only |
| `E_STORAGE` | host data directory or settings file problem |
| `E_AUDIO_DEVICE`, `E_MODEL` | informational errors the worker reported about the microphone or the transcription engine |

Exit codes 3 and 4 put the mod in `disabled` with no automatic restart; start it
again by hand after fixing the cause.

## Developer test package (host I6, developer-only)

`src/wake_worker/package/` builds the package the mod host imports and launches
(host increment I6). It is a **developer-only** package: not distributable. The
end-to-end install-and-use path in the Modora administration UI is
[above](#install-and-use-from-source-developer-package-local-use).

```sh
source env.sh
uv run python src/wake_worker/package/build_dev_package.py
```

It writes `<repo>/.build-cache/wake/package/modora.wake/` and refuses any output
root outside a `.build-cache` directory. The package holds exactly two files:

| file | content |
| --- | --- |
| `manifest.json` | the frozen manifest v2 (`schemaVersion` 2, `kind: "process"`, id `modora.wake`, `hostApi` 1.0.0, `entry` `run.sh`, one `linux` `platforms` row for this machine's arch with the SHA-256 of the entry file as `digest`, the three capabilities, and the seven settings shapes of the table above; `engine` offers only `whisper`/`kws`) |
| `run.sh` | the entry: `#!/bin/sh` then `PYTHONPATH='<abs src>' exec '<abs python>' -P -m wake_worker` |

`manifest.template.json` is the source manifest with an all-zero placeholder
digest; the builder fills the host `arch` and the digest of the entry it writes.
The package directory is mode `0700`, the entry `0755`, and nothing inside is a
symlink (the host rejects one, spec A.3).

The host launches the entry with `env={}` and cwd = the package data directory
(`data/<id>/`). Before every launch it writes `launch-settings.json` into that
cwd; the file is not part of the package. Its `models_dir` setting defaults to
`"models"`: `data/<id>/models` first, then the fixed per-user folder (see
[Where the models live](#where-the-models-live)); a custom path is strict. The host
**never downloads models**: fetching into the default directory, an absolute
`models_dir`, or the project cache is the manual step below
(`python -m wake_worker.fetch_models ...`). A host purge deletes `data/<id>`,
including its `models` default and any custom relative `models_dir` resolved
inside it; only paths outside `data/<id>` (such as the fixed per-user folder or
an absolute `models_dir` outside it) survive -- a developer decision, not a host
guarantee.

The build is **atomic and never follows a link**. Both files are written as
fresh regular files in a staging directory under the output root (inside
`.build-cache/wake/package/`), re-read and re-hashed there, and only then is the
finished directory renamed into place: an existing package is renamed aside
first, the staging directory becomes `modora.wake/`, and only then is the old
directory deleted. An interruption at any point therefore leaves the previous
complete package or no package at all -- never a directory whose manifest digest
does not match its entry, and after a successful build the package holds exactly
the two files. A previous package is rebuilt only when it is exactly those two
regular files: any other entry (a developer's notes, a subdirectory, a symlink --
including one at `run.sh` or `manifest.json`) is refused with a clear error and
exit `1`, and the existing directory is left untouched; a symlinked `modora.wake`
directory is refused the same way.

The entry runs Python with `-P` (safe path, python >= 3.11), so the package data
directory, which is the launch cwd, never lands on `sys.path`: a `wake_worker`
module or package left there cannot shadow the real one. `PYTHONPATH` still
supplies the absolute `src/` the entry bakes in.

**Not relocatable, not distributable.** `run.sh` bakes the absolute interpreter
and module paths of this machine, which is what makes it work with `env={}` and
argv `[entry]` only. Shipping a Python runtime with the mod (a bundled
interpreter, a zipapp or a compiled bundle) is still the open owner decision
**D-W3**. The test suite builds the package into a temporary root and drives
`run.sh` with an empty environment through the real frame codec.

## Release package (Linux x86_64)

Release guide: [RELEASE.md](docs/RELEASE.md).

`src/wake_worker/package/build_release.py` builds the reproducible package in an
isolated CPU-only venv from `uv.lock` (no GPU extra) and pinned
`release-build-requirements.txt` (PyInstaller 6.22.3 and hooks), with fixed
`SOURCE_DATE_EPOCH`/`PYTHONHASHSEED`:
`source env.sh && uv run python src/wake_worker/package/build_release.py`.

It writes only `.build-cache/wake/release/modora.wake/`: `mod.json` (shared
`manifest.template.json` except `entry: "wake-worker"` and one linux/x86_64
`platforms` row with the binary SHA-256) and one regular `wake-worker` (no
symlinks). It rejects non-Linux hosts, over 256 MiB, models, CUDA/NVIDIA and
bundled host system libraries/PortAudio, checking archive entry names and
supplied provenance source paths (not a cryptographic binding; real builds use
provenance from the same private build directory). Real builds check ELF GLIBC
needs <= 2.28 via readelf and retain selected libpython; runtime: Linux x86_64/glibc 2.28, libstdc++/PortAudio, GUI-only host import, no headless route.

### Fetching models with the release binary (without Python or uv)

Models are never bundled. The compiled `wake-worker` downloads and verifies them
itself (network only on this explicit manual command):

```sh
./wake-worker fetch-models whisper-small                 # also whisper-base, kws
./wake-worker fetch-models whisper-small kws --models-dir /abs/path/to/models
```

`--models-dir <PATH>` is optional and is the models base folder with the same
meaning as the mod's `models_dir` setting (absolute, or relative to the current
directory); files land in `<PATH>/<model>/...`. By default the binary uses a
fixed user folder outside the release,
`$XDG_DATA_HOME/modora-wake-word/models` (absolute non-empty `XDG_DATA_HOME`) or
`~/.local/share/modora-wake-word/models` (absolute non-empty `HOME`), kept
across versions; precedence is `--models-dir` > `WAKE_MODELS_DIR` > that fixed
folder, and `WAKE_CACHE_ROOT`/`HF_HOME` do not redirect the compiled binary.
The standard POSIX `~/.local/share/modora-wake-word/models` is found automatically by
the default `models_dir`; a custom `--models-dir` or a base from a custom
`XDG_DATA_HOME` not visible under the host's empty environment needs that printed
base as `models_dir` (see [Where the models live](#where-the-models-live)). If
none of them is valid (for example an empty environment), it fails cleanly on
stderr asking for `--models-dir`, exit `2`, with empty stdout and nothing written
or downloaded. The subcommand prints the final absolute base once on stdout as
`Models base (models_dir): <path>`. Source
`python -m wake_worker.fetch_models` keeps the repository `.build-cache/wake/models`.
`./wake-worker --help` and `./wake-worker fetch-models --help` show usage; info
is stdout, errors stderr, exit `0` success, `2` usage error, `1` download or
verification failure. Verified models are untouched and mismatching local files
are never overwritten. With no arguments the binary remains the host seam worker;
an unknown subcommand/argument fails cleanly on stderr with stdout empty.

### Updating an existing installation

Models live outside the release in a fixed user folder: the standard POSIX
`~/.local/share/modora-wake-word/models`, or `$XDG_DATA_HOME/modora-wake-word/models`
when `XDG_DATA_HOME` is absolute and non-empty, so `--models-dir` is optional for
fetching and updating the package does not remove them. To update, use the host
to inspect, approve and update the new package (`mod.json` + `wake-worker`). The
default `models_dir` finds only the standard POSIX folder automatically, with no
Settings edit; a nonstandard base (for example a custom `XDG_DATA_HOME` visible
only in your terminal, or a custom `--models-dir`) needs `models_dir` set to the
printed base. Models in the standard folder stay in place and need not be
downloaded again. Re-running `fetch-models <models>` leaves already verified
models untouched and downloads only new or missing files; a mismatching local
file is never overwritten (remove it manually and retry). Reapplying fetch only
needs `models_dir` set for a nonstandard base. If you downloaded models beside
the executable with an older version
(`<dir of wake-worker>/.build-cache/wake/models`), move them to the standard
folder or re-run `fetch-models <models>` there; any nonstandard base needs its
printed path in `models_dir`. A custom `--models-dir <abs-path>` still works if
you prefer another folder; use the same path in Modora (a custom `models_dir`
never falls back).

## Wake engines

`src/wake_worker/detectors/` holds the `Detector` seam and its implementations:
`EnergyDetector` (test-only placeholder), `KwsDetector` (streaming sherpa-onnx
zipformer, CPU only) and `WhisperDetector` (faster-whisper over one VAD segment).
`src/wake_worker/engines.py` turns the `WAKE_*` environment into a listener
factory plus the capture transcriber, and verifies/loads the model before the
handshake. The real engines share one listener shape:
`VadListener(VadSegmenter(SileroVad(), SegmenterConfig(min_silence_ms=1000)),
detector)`: the worker closes a wake segment after 1 s of silence (while the
bench keeps the vendored 320 ms lab default). Capture always transcribes
with Whisper: a `kws` wake loads the configured Whisper model too, so
`capture` → `propose_transcript` works after a keyword wake. The `whisper` engine
loads exactly one model and shares it between its detector and its transcriber.

### KWS model fetch

The checkpoint is pinned by repository and full revision in
`src/wake_worker/models.py`; every listed file also has its size and sha256. The
fetch is explicit and is the only network path in the worker (release binary:
`./wake-worker fetch-models kws`, optional `--models-dir <dir>`, without Python or uv):

```sh
source env.sh
PYTHONPATH=src uv run python -m wake_worker.fetch_models kws
```

The seven pinned files land under the resolved models root: `WAKE_MODELS_DIR` if
set, else the `models` sibling of `HF_HOME` (with `env.sh`,
`.../.build-cache/wake/models`), else the standalone default for a CLI run, that
same project cache: an older standalone launch keeps finding what it already
verified, and a `<cwd>/models` directory never silently captures the download.
The CLI is always a standalone launch: a `launch-settings.json` in its cwd does
not change the destination. The worker does not rely on the CLI's choice: in
host mode it uses its own `models_dir` setting (default `models`/`""` follows
[Where the models live](#where-the-models-live); any custom path is strict) and ignores the developer environment. A model that already
verifies is left untouched; no existing file is ever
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

### Whisper model fetch

Two pinned CTranslate2 builds of OpenAI Whisper are in the same registry
(`models.WHISPER_BASE`, `models.WHISPER_SMALL`) and the same CLI (release binary:
`./wake-worker fetch-models whisper-base whisper-small`, optional `--models-dir <dir>`):

```sh
source env.sh
PYTHONPATH=src uv run python -m wake_worker.fetch_models whisper-base
PYTHONPATH=src uv run python -m wake_worker.fetch_models whisper-small
```

The pinned file set is exactly the four files the legacy
`research/whisper-wake/model-lock.json` counts in its `bytes` total: `model.bin`,
`config.json`, `tokenizer.json` and `vocabulary.txt`. `model.bin` uses the lock's
sha256; the other three hashes were observed from the same pinned revision and
checked against the repository's git blob object ids. The repository's
`README.md` and `.gitattributes` are not fetched. Verified sizes: base
147 882 941 B; small 486 212 372 B. Both model cards declare `license: mit` and
neither repository publishes a standalone LICENSE file (see `ATTRIBUTION.md`).
The models are never committed and runtime code never touches the network: the
engine loads the verified cache directory with `local_files_only=True`.

### Whisper detector and transcriber

`WhisperDetector(model_dir, phrase="Makise", device="auto",
compute_type=None, language="es")` transcribes one VAD segment greedily (`beam_size=1`,
`temperature=0.0`, `condition_on_previous_text=False`, no timestamps) with the
phrase hint prompt `Vocabulario: <phrase>.`, runs the core `PhraseMatcher` on the
transcript and returns `Detection(word=phrase, text=transcript, confidence,
latency_ms)`. `confidence` is `exp(mean(segment.avg_logprob))` over the non-empty
segments: the geometric mean token probability, clamped to 0..1 (a missing, NaN
or `-inf` logprob gives 0.0). Empty or near-silent audio (RMS ≤ 0.001, about
−60 dBFS) returns `("", 0.0)` without running the model.

`WhisperTranscriber` implements the worker's `Transcriber` and returns the same
`(text, confidence)`. Built as `WhisperTranscriber(detector.engine)` it shares the
already-loaded model, so `WAKE_ENGINE=whisper` holds exactly one model in memory;
the capture path in every real engine passes the same phrase prompt.

Device handling matches the legacy lab's strictness: `auto` verifies that the
CUDA runtime is usable (`wake_worker.cuda_libs.check_cuda_runtime()` opens
`libcublas.so.12` and `libcublasLt.so.12` after the preload) before choosing CUDA
`float16`; if preload, the runtime probe, model load or a recognized CUDA error
in the first inference fails, it loads CPU `int8` once and retries the lazy
segment transcription, discarding any partial output (recording `actual_device`,
`actual_compute_type` and the CUDA error on `WhisperEngine`). An explicit `cuda`
raises `WhisperStartupError` instead of silently falling back, and the worker
exits 4.

### GPU notes (observed on this machine)

The only CUDA installation is the pip wheel inside `.venv`:
`uv sync --extra gpu` installs `nvidia-cublas-cu12 12.9.3.13` and its dependency
`nvidia-cuda-nvrtc-cu12 12.9.86` (639 MiB download, ~1.1 GiB installed). No system
CUDA, driver or `PATH`/`LD_LIBRARY_PATH` change is involved.
CTranslate2 4.9.2 `dlopen`s `libcublas.so.12` by soname from a directory the
loader does not search, so `wake_worker.cuda_libs.preload_cuda_libraries()` maps
every `nvidia/*/lib/*.so*` file with `ctypes.CDLL(..., RTLD_GLOBAL)` before the
first CUDA call, and `check_cuda_runtime()` opens both cuBLAS sonames by name to
verify the runtime before a CUDA model is chosen. Without it the first inference
fails with
`RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`.
CTranslate2 4.9.2 references no cuDNN symbol, so cuDNN is not installed.

Observed with an RTX 5070 Ti (driver 620.85.02): `WAKE_DEVICE=cuda` loads
`cuda/float16`, the wheel contains the sm_120 kernels, and the first inference of
a 2.5 s utterance took ~419 ms (driver warm-up) while the next took ~15 ms.
`WAKE_DEVICE=auto` remains the default; on a machine without the NVIDIA wheel the
runtime probe fails, is logged, and CPU `int8` is used without waiting for an
inference error.

Smoke measurements on the Piper fixture (`tests/speech.py`, ~2.5 s, one
utterance): base CPU `int8` 259 ms / score 0.788; small CPU `int8` 672 ms /
0.840; base CUDA `float16` 15 ms steady (419 ms first) / 0.786. All three
transcribed "Hola, Makise, me escuchas."; the base CPU detector returned 0
detections on phrase-free speech, silence and low noise. These are smoke values,
not the D-W2 benchmark (T6).

### KWS phrase, confidence and latency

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

### Segment tail padding (T7)

`VadListener(..., tail_pad_ms=400)` appends 400 ms of digital silence to the
segment it hands the detector; the capture path never sees that pad.
`sherpa-onnx` only emits a keyword when its streaming decode chunk completes, and
a VAD segment can end only 0.22–0.32 s after the phrase (T6/L11), so the pad
recovers most of the KWS positives the pipeline used to lose. `tail_pad_ms=0`
restores the exact pre-T7 detector input. The reported `Detection.latency_ms`
still starts at the segment's oldest judged sample and remains an upper bound;
the pad is neither wall time nor captured audio.

### Wake-utterance handoff (T7)

The detector consumes the whole VAD segment, so «Makise, abre la ventana» in one
breath is already inside the audio that produced `wake_detected`. With
`WAKE_HANDOFF=on` (the default), `capture` reuses that segment when it belongs to
the current lease and is fresh on the monotonic clock (default
`WorkerConfig.handoff_max_age_s` = 5 s): the worker transcribes it, strips
everything up to and including the configured phrase and its aliases with
`core.matcher.PhraseMatcher`, and answers `propose_transcript` with the normalized
remainder when at least two word characters remain. The host still sees `status
capturing`, the proposal and `status listening`; no new audio is recorded and no
audio leaves the worker.

It otherwise falls back to recording: no fresh segment, a segment from an older
lease, a transcript that contains only the wake phrase, or `WAKE_HANDOFF=off`.
Pause, revoke and a new lease discard the remembered segment, and taking it
consumes it, so one detection can never answer two captures. Trade-off: the
instruction is transcribed from the same VAD segment, so a pause longer than the
worker VAD minimum silence (1000 ms, `engines.SEGMENT_MIN_SILENCE_MS`) between
the phrase and the instruction splits them and the normal recording path
applies. Waiting 1 s of tail silence instead of the vendored 320 ms lab default
lets an 800 ms pause stay inside the segment, at the cost of about 680 ms more
delay before `wake_detected` in this path. The forwarded instruction is
normalized (lowercase, accents folded, punctuation collapsed to spaces).

## Engine bench (D-W2, S5)

`src/wake_worker/bench/` measures the engine choice with local synthetic audio. No
microphone is ever opened and nothing it generates is committed:

| path | content |
| --- | --- |
| `.build-cache/wake/corpus/bench/` | 156 positive clips (12 Spanish sentences with "Makise" at the start, middle, end and bare; 3 speaking rates, 3 gains, clean / white 20 dB SNR / pink 10 dB SNR), 160 negative clips including the confusables (Marisa, máquina, Marquesa, Mackenzie, mi casa, "me quise ir", maquillaje, "qué hace"), 12 noise/silence clips of 10 s, and two 10-minute streams (negative speech with pauses, noise/silence mix), behind a manifest that records every parameter and the sha256 of every array |
| `.build-cache/wake/bench/<run>/` | raw JSON per configuration: per-clip rows, threshold sweeps, stream detections, resources and hardware |

```sh
source env.sh

# generate or reuse the corpus (deterministic: same seed, same sha256s)
PYTHONPATH=src uv run python -m wake_worker.bench corpus

# measure one configuration per invocation
for engine in kws whisper-base-cpu whisper-base-cuda whisper-small-cpu whisper-small-cuda; do
  PYTHONPATH=src uv run python -m wake_worker.bench run --engine "$engine" \
    --out .build-cache/wake/bench/run1
done

# render the summary table
PYTHONPATH=src uv run python -m wake_worker.bench report \
  --runs .build-cache/wake/bench/run1
```

Each `run` measures the detector alone (load time, first call, median/p95 inference
latency, real-time factor, CPU seconds per audio second, peak RSS, GPU memory) and
then streams the same clips in 512-sample blocks through the real
`VadListener(VadSegmenter(SileroVad()), detector)`, where it reports the detection,
the audio-time delay from the end of the phrase to the end of the block that
produced it, and that hit's end-to-end latency (the same delay plus the wall time of
the `feed` call that returned it). `--pipeline-every N` subsamples the pipeline pass
(default 2), `--limit` caps the clip count, `--no-streams` / `--no-sweep` skip the
long streams and the threshold sweep, and `--only pipeline` re-measures just the
pipeline phase of an existing result file without touching its stored engine,
stream and sweep data. An explicit CUDA configuration never falls back: one that
cannot start is written with its exact error and the command exits 1, so the
remaining configurations can still run. Corpus and results directories outside
`.build-cache` are refused (including a destination symlink), the corpus is checked
against its manifest (sample count and sha256 per array) before any inference, and
`report` refuses an empty results directory instead of printing an empty table.

The measured comparison, the recommendation and the proposed targets are in
[`RESULTS.md`](RESULTS.md). The corpus has one synthetic speaker; it cannot prove
accents, real microphones, real rooms or TTS suppression.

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
  silence or at the maximum length and cuts it out of the ring buffer. The
  worker wires it with `min_silence_ms=1000` (1 s) so shorter pauses stay in one
  wake segment; the bench keeps the 320 ms lab default. After a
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
  that feeds the segmenter and calls the detector once per finished segment. It
  pads the detector input with 400 ms of silence by default (`tail_pad_ms`) and
  keeps the unpadded segment behind the last detection for `take_pending_segment()`
  (the capture handoff).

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
  Both are finite (`finite = True`): `None` means the stream ended.
- `src/wake_worker/detectors/` — the `Detector`/`Detection` seam, the test-only
  `EnergyDetector`, `KwsDetector` and `WhisperDetector` (sherpa-onnx and
  faster-whisper are imported only on construction).
- `src/wake_worker/listener.py` — the `Listener` seam
  (`feed`/`reset`/`take_pending_segment`), `SimpleSegmentListener` (the placeholder
  energy segmenter) and `VadListener`, which pads the detector input and keeps the
  wake segment for the capture handoff.
- `src/wake_worker/engines.py` — `EngineSettings` from the environment,
  `build_engine` and the `Engine(listener_factory, transcriber, name)` record.
- `src/wake_worker/cuda_libs.py` — in-process preload of the venv's pip-installed
  NVIDIA runtime libraries (no environment or system change).
- `src/wake_worker/detectors/whisper.py` — `WhisperEngine` (one loaded model),
  `WhisperDetector` and `WhisperTranscriber`; `faster_whisper` is imported only
  when an engine is constructed.
- `src/wake_worker/bench/` — the D-W2 bench: deterministic synthetic corpus
  (`corpus.py`), measurement runner (`run.py`), metric calculators (`metrics.py`)
  and the `python -m wake_worker.bench corpus|run|report` entry point.
- `src/wake_worker/core/` — the vendored legacy core: ring buffer, Silero VAD,
  VAD segmenter, phrase matcher (see above).
- `src/wake_worker/models.py` — the pinned model registry (`ModelSpec`,
  `model_dir`, fail-closed `verify`, `ensure`) and the mode-based models root.
- `src/wake_worker/fetch_models.py` — the explicit model downloader: the legacy
  `python -m wake_worker.fetch_models kws` one-model CLI and the release binary's
  `wake-worker fetch-models <model...> [--models-dir PATH]` subcommand; the only
  network path.
- `src/wake_worker/worker.py` — the seam state machine: handshake, leases, pause/
  resume, listen, capture, ping, quit, and the exit codes above.
- `src/wake_worker/settings.py` — the host's `launch-settings.json`: strict
  validation, the environment fallback, the safe-default fallback and its one
  stderr line, and the reported source that selects the models-root mode.
- `src/wake_worker/package/` — shared manifest v2 (`manifest.template.json`), developer
  builder `build_dev_package.py`, release `build_release.py` + `wake_worker.spec` + pins.
- `src/wake_worker/__main__.py` — the process entry point: dispatches explicit
  manual `fetch-models` before the seam; with no arguments claims stdout, loads
  `launch-settings.json` (or environment), exports `EXIT_CODES`, and runs the worker.
- `tests/` — behavior tests, written test-first; `tests/synth.py` generates the
  synthetic audio (silence, tone, noise, speech-like burst), `tests/speech.py`
  generates the Piper speech fixture for the real VAD/Whisper tests,
  `tests/fake_vad.py` is the scripted `VadModel`, `tests/fake_host.py` is the fake
  host plus the scripted audio source it feeds, `tests/seam_vectors.py` holds the
  frozen seam's constants and golden vectors, `tests/test_seam_vectors.py` is the
  conformance suite, and `tests/test_main_e2e.py`
  drives a real `python -m wake_worker` over pipes (KWS wake plus Whisper capture,
  and the exit-4 launch failures). `tests/test_models.py` and
  `tests/test_fetch_models.py` and `tests/test_fetch_models_cli.py` use fake
  files and an injected fetcher (no network); `tests/test_engines.py` replaces the heavy constructors;
  `tests/test_kws.py` and `tests/test_whisper.py` run the real models and skip
  with an explicit reason when one is absent.
- `ATTRIBUTION.md` — legacy-code origin and third-party licenses.

## Contributing & Feedback

Contributions, bug reports, and ideas are welcome!

- Read the [Contributing Guide](CONTRIBUTING.md) to learn how to report problems,
  suggest improvements, and open a pull request.
- Found a bug or have a suggestion? Open an
  [issue](https://github.com/Jajanoce/wake-word/issues).
- Want to ask a question or discuss an idea? Start a thread in
  [Discussions](https://github.com/Jajanoce/wake-word/discussions).
- Problems with the Modora desktop app itself belong in
  [Modora](https://github.com/Jajanoce/modora).

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). For security issues, see
[SECURITY.md](SECURITY.md).
