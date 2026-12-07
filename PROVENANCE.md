# Provenance

This repository is the standalone Wake Word worker of the Utsuwa platform,
imported from the platform repository with `git subtree split`. It is **local
only**: no remote, not published, no release tag, and the planned public name
`utsuwa-mod-wake-word` has not been used anywhere yet.

## 1. Origin

| item | value |
| --- | --- |
| origin project | `utsuwa-modded` (the platform workspace) |
| origin repository | `core` |
| source branch | `feat/wake-word` |
| source tip | `d12a88160690e236de450c394b30882752e24e54` |
| range base | `3bfd3a9eb42da739ab3298bd636be66659622d89` |
| imported directory | `wake_worker/` |
| method | `git subtree split --prefix=wake_worker` |
| split tip | `527f76e8f3e214397926c7e70a9206dcd243898f` |
| imported commits | 40 |
| imported files | 70 |
| imported tree | `128ac016d0e6125956d8c1182313537bac00d291` |

The split is deterministic: the same command ran three times in two independent
clones of the origin (one warm subtree cache, one cold) and produced the same
commit SHA every time.

Nothing here was re-created by hand. The 40 imported commits are the original
commits, and the imported tree object is exactly the `wake_worker/` subtree object
of `d12a881`, so the path set is identical to the original directory with the
`wake_worker/` prefix stripped once: 70 files, all regular files, no binary, no
third-party asset.

## 2. What was deliberately NOT imported

The range `3bfd3a9..d12a881` holds 51 commits; 40 of them changed `wake_worker/`
and are imported. The other 11 were left out on purpose:

- 10 `docs(wake-worker): record ...` commits that touched only
  `odd/tasks/wake-worker.md`, the platform's ODD task record;
- 1 platform merge (`8bf71fe`) that does not touch `wake_worker/`.

ODD documents and internal evidence stay outside the distributable repository;
their originals are preserved in the origin project, on the `feat/wake-word`
branch and in its `tasks/wake-word` worktree. The imported history is therefore
genuinely linear, with no merge commit.

The last commit of the range, `d12a881`, only edited the ODD record, so the split
tip maps to the original `4a65950`, the last origin commit that actually changed
`wake_worker/`.

## 3. Commit mapping

Every imported commit, origin SHA to local SHA. The same data, with trees, dates
and e-mail columns, is in the origin project's evidence file
`odd/evidence/step5/wake-commit-map.tsv`.

| # | origin commit | commit here | subject |
| --- | --- | --- | --- |
| 1 | `258446737b30f1180b5d85ad4dfaa1007c562304` | `600cd534f53d1adde81eba7262a09afe47febfa7` | chore(wake-worker): scaffold uv project and feature task record |
| 2 | `896249e268ac5c5a86558ed7feb274ee77e06f74` | `8716ae2651369d832b66505d97de790aa2a6ed43` | feat(wake-worker): add seam v0 wire protocol with strict framing and validation |
| 3 | `ced2c5a650d9868327a9b8d1a212f6e5ab41accc` | `a39266015791ebeb54977d76617bd01f2620853b` | fix(wake-worker): reject non-JSON constants and over-nested frames as fatal |
| 4 | `9c9f09f88baede0baff1a74eb6c4bcf45c967e7e` | `6fffdb591344a515105814289ffadb54f2fc4ab4` | feat(wake-worker): add protocol transport with stdout ownership guard and in-memory pair |
| 5 | `b02726786fdf10882794b2e921a56b72cb891f18` | `6db9d3a18fa535a81856f9e5546e0e57f7fd467e` | feat(wake-worker): add frame sources and detector seam with test-only energy engine |
| 6 | `cc76acd74cb2fb88a7fcc4f612a0fd6b69cd80bb` | `b83823e9c135fc82d2159733573b194f697f90d1` | fix(wake-worker): poll on zero-timeout reads and let detectors re-arm |
| 7 | `6b3e82c1be07d0847c2d67b5eaa38525740b1e3b` | `404762026efa795a4aee1300b0c5fabf748d1c5a` | feat(wake-worker): add worker state machine for seam v0 with fake host tests |
| 8 | `8d6548032089148e87566c14d917c4e0b6c57a65` | `b6d99afd0a937c616316d263f9a780ecfd589c17` | feat(wake-worker): add python -m entry point with subprocess end-to-end test |
| 9 | `ab022457a064286c66f505b3f364ac4aa9cf2f08` | `ca2ed5889caea1ba4dcb6269066ffd846481b866` | feat(wake-worker): vendor legacy VAD core and configurable phrase matcher |
| 10 | `9a16d3eea6219572ba8ef499bd3aebb08bede0a7` | `1bbd2443fe3c2edc09f9b26a51a86b1d26df0c1a` | feat(wake-worker): add VadListener combining segmenter and detector |
| 11 | `aa37ebd1a6e92e0174ce494c27545a7b91cf742d` | `51512ab5533b0f9e8e068b16a1a6b51e2d7fba56` | fix(wake-worker): scope default aliases, copy VAD context and avoid duplicate audio after forced split |
| 12 | `ba082927cde3d4e74e6730a930d4e51ce75b7ec2` | `b0a5063070a25f4ad1182e6ad813926bce5bb9a3` | feat(wake-worker): add pinned model registry with fail-closed verification and fetch command |
| 13 | `a4d1eff34bdf7811a742caceaf8ccf05dba572b8` | `cab7de92a576e858be2fdf4f6c6e5b001668bb34` | feat(wake-worker): add sherpa-onnx KWS detector with lazy import and phrase limits |
| 14 | `5d6be9ed8d8d19da3423e6d29b446aeed906e444` | `9c6bd9a2df3b680719435595521e4f5dae37f6ba` | feat(wake-worker): pin Whisper models and preload pip-installed CUDA libraries |
| 15 | `347c2223d2161ce9b5881377f2383dbb4c916e6e` | `94a2b852afc4600dca6838380ef75e6c3832db8f` | feat(wake-worker): add faster-whisper detector and capture transcriber |
| 16 | `3144a19085d87fa14f7a002f646d2a7aef0c99ff` | `aacc95124a0afddc1bbb161dfd9484bf9a8d0a59` | feat(wake-worker): select engine from environment settings and fail launch with exit 4 |
| 17 | `8013aca8489656b419db4a665497e454e7068993` | `f72ac7c16db461b7ae619341567acca824372603` | feat(wake-worker): align protocol and worker with frozen seam v0 |
| 18 | `4d8a1f7c5d9f5de18bb0399017d44beb1c82aaa9` | `592bbafa3a47b1b42a326ea0bc6bd3c13fcfd661` | test(wake-worker): pin seam v0 spec vectors and closed sets |
| 19 | `fde3ef2aa77e8503a6ed46a6b755c908a26342df` | `46a11a19a3aa0f78c8aa2701ec297a209bd477d6` | feat(wake-worker): add deterministic synthetic benchmark corpus generator |
| 20 | `ce2896b3aec3c10838821ced713b0b98ab8eb323` | `de2b28e8c49e323bde4880547e74a5063a55d2c5` | feat(wake-worker): add engine and pipeline benchmark runner with metrics and sweeps |
| 21 | `558bd02ee3ffece172ea2e47aecc21ab09ed2cc9` | `aad3136df764e2a93275c55170beb8e72e18b29b` | fix(wake-worker): keep bench pipeline delay in seconds end to end |
| 22 | `29b2e4ce4d3b285adb7ac4739223f0bfbb26009f` | `f36e28719f38ae2cb82a42433bb5d88274fcff11` | docs(wake-worker): record D-W2 synthetic measurement, recommendation and proposed targets |
| 23 | `e527972cdebbe3713917caaacf7f26a9c089c378` | `1c22d798fcedcfe024f92caeb268d74820a6d2d6` | fix(wake-worker): count-aware false-wake bound, per-hit latency and verified bench cache |
| 24 | `8a5ccc9dcbb40d299b6ecfdd761f5e6eb4291114` | `6a6ae86cf1007feab88e63bfac5432f4733c044f` | docs(wake-worker): correct D-W2 results with count-aware bounds and per-hit latency |
| 25 | `336e7b469497d82715ca91aad75c69a034d9029a` | `c09f4af4dec0f64075df5bad3408820dd426443c` | feat(wake-worker): default to whisper small with auto device per D-W2 |
| 26 | `a3f33a9bdf449eb37046877d4fe6a4160cb5c919` | `244e490b2840bdfda8601a3e34b205b1479fa2ed` | feat(wake-worker): pad detector input with 400 ms of silence and keep the pending segment |
| 27 | `594598fd25b6e125ed5c1737cf3927474fccd0df` | `5d62e59930b6e292d2ffd8934b4f6191ee8e70f9` | feat(wake-worker): serve the instruction from the wake segment on capture (WAKE_HANDOFF) |
| 28 | `8d1b45740aed2de3a1de78bb81863c67a509b01e` | `f786ee2a615401e05251273d9dadf50e3061772a` | feat(wake-worker): read host settings.json from cwd with strict validation and cwd-relative models |
| 29 | `cfe6640a946f170d94372d96d8efa048df780591` | `7ff8f9c7c4181a7e578b1619ac5d6854bf478c1d` | feat(wake-worker): add manifest v2 template and developer package builder with empty-env entry |
| 30 | `9badeb41e5536ffa983819c40cb3387e917c1d3d` | `39d214bd9d15b5c783de11b77423b67ae7ba154d` | fix(wake-worker): keep the standalone models fallback unless the cwd has a models dir |
| 31 | `b6c7faed5fcc0a08dfcf0af3dcee67bb6b1ed1a2` | `2b6a04c40d098a2adbd3c8e0b6fab0ebb7774d6e` | fix(wake-worker): harden the developer package builder against symlinks and partial rebuilds |
| 32 | `d37494965e3ecba96bace2e93add326716769c48` | `ff3968099bcdb670dca3f4aeacf11f4ae3f02264` | feat(wake-worker): decide the models root by launch mode and tolerate an empty phrase |
| 33 | `e891912e12980bc41bdf2bca099a82c2899c6083` | `e317c9d60f2016032315f53ae242b3eca9ba677a` | fix(wake-worker): refuse to rebuild a package directory that holds files the builder does not own |
| 34 | `751cb16c7e5436a8d88443e3ee3e37076ff558f2` | `a4c547c90be447cf3ba06b2cc6bd5de3ebebd61c` | feat(wake-worker): read launch-settings.json, resolve host-mode models from models_dir and pin exit codes |
| 35 | `ef4d0e39113d500861f0cb3b383494a153ee596d` | `eb369d718462087b222550214388348dd422e3b8` | feat(wake-worker): align the developer package with launch-settings.json and the models default |
| 36 | `1910da7d2f3dda62b5eed262a74794e2cc804657` | `fc08466df7b9b616fa9b4bbf718e324ed445f438` | build(wake-worker): add sounddevice for lease-bound microphone capture |
| 37 | `40ded57d567b0377325d232bbefffe40c640f43e` | `b4753cae4620e6e799498c6ac61e10c5bbf27d19` | feat(wake-worker): capture from the microphone only while holding the host lease |
| 38 | `93ae55d7132eb31a6bbde40a3ce2682e5874c317` | `7161e4427bf85a665fa1531703346b046820b84a` | feat(wake-worker): let live sources report no block yet without ending the stream |
| 39 | `19ab92b89b87cd702bba1ffa8c2363a64a0d825d` | `5ddf7c33110f3cc0f6bade34bbd92654e3915074` | feat(wake-worker): bound microphone reads with a callback queue and a stall watchdog |
| 40 | `4a659505fd924121ec55293e96e2a6ad8231e63b` | `527f76e8f3e214397926c7e70a9206dcd243898f` | fix(wake-worker): harden microphone capture against stale callbacks and callback-thread logging |

## 4. Authorship

All 40 imported commits keep the identity and the dates they had in the origin:
author and committer are `Gentle Shell <gentle-shell@agents.local>`, with the
original author and committer dates. Nothing was re-authored, re-dated, squashed
or rewritten, and no second identity was introduced.

## 5. Commits added on top of the import

Five commits sit above the imported history. They repair only what the split
itself made wrong or missing. No imported commit was modified, because editing
the imported history would change all 40 SHAs. Each commit is listed by its
message, not by SHA: a commit cannot contain its own SHA, and this file is
written before the last three of them exist.

1. `docs: add the AGPL-3.0 licence text` — adds `LICENSE`, the GNU Affero General
   Public License version 3 text. The origin's `ATTRIBUTION.md` declares
   AGPL-3.0-or-later and points at the licence text of the origin repository,
   which is outside the `wake_worker/` prefix, so no licence file travelled with
   the split.
2. `docs: add provenance` — adds this file.
3. `chore: add the worker .gitignore` — adds a root `.gitignore` with the worker
   ignore entries (`__pycache__/`, `.pytest_cache/`, `.build-cache/`, `models/`,
   `.venv/`). The scaffold commit in the origin added those lines to the origin
   repository's root `.gitignore`, which also sits outside the prefix.
4. `fix: make env.sh portable` — `env.sh` used to export four absolute
   workstation paths (`UV_PYTHON_INSTALL_DIR`, `UV_CACHE_DIR`, `TMPDIR`,
   `HF_HOME`). They now derive from the location of the script and from an
   overridable `WAKE_CACHE_ROOT` (default `<repository>/.build-cache/wake`) and
   `WAKE_TMP_DIR` (default `<repository>/.build-cache/tmp`), resolved whether the
   file is sourced from `bash` or from `zsh`. The exported variable names and the
   closing `unset UV_PROJECT_ENVIRONMENT` are unchanged.
5. `docs: make documented paths portable` — documentation and test-path
   adaptation only, no logic change: the project cache path and the two bench
   example commands in `README.md` become repository-relative; the four
   `cd wake_worker && source env.sh` occurrences (two in `README.md`, one in
   `RESULTS.md`, one in the `build_dev_package.py` usage docstring) become
   `source env.sh` from the repository root; `bench/__init__.py` stops pointing at
   `wake_worker/RESULTS.md`; and the Piper binary, the Piper voice and the corpus
   directory in `src/wake_worker/bench/corpus.py` and `tests/speech.py` become the
   `PIPER_BIN`, `PIPER_VOICE` and `WAKE_CORPUS_DIR` environment variables with
   defaults that no longer name a workstation.

## 6. Licence

The worker is licensed under **AGPL-3.0-or-later**, the same licence as the rest
of Utsuwa; `LICENSE` holds the full text.

`ATTRIBUTION.md` is unmodified, including its per-source provenance table, the
licence of every runtime dependency with the source of that fact, the Silero VAD
asset caveat, the KWS and Whisper no-redistribution statements and the planned
Piper voice. It still points at `core/LICENSE` for the licence text and at
`core/README.md` for the licence name; after the split that pointer means this
repository's own `LICENSE`, which is the same AGPL-3.0 text, and this file for
the provenance it describes.

## 7. Assets that are NOT included

The following are referenced by the code and described in `ATTRIBUTION.md`, and
none of them is tracked in any commit of this repository. They must never be
added without the authorization required for their redistribution, which
`ATTRIBUTION.md` records as unresolved for several of them:

- the Silero VAD asset `silero_vad_v6.onnx`, used from the installed
  faster-whisper wheel and never copied into the repository;
- the KWS weights of `jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08`
  pinned at `b55eae7` (seven files): marked "No redistribution" upstream;
- the Whisper models `Systran/faster-whisper-base` and
  `Systran/faster-whisper-small`, which stay in a local model cache;
- the Piper voice `es_MX-claude-high.onnx`, a local file only.

`ATTRIBUTION.md` is the authority for these restrictions. The frozen seam
contract `PROCESS-MOD-SEAM-V0.md` (FROZEN at `2a41b5b`) belongs to the platform
workspace and is referenced, not copied here; whether it should live in this
repository is an owner decision that is still pending.

## 8. Status

- Local repository only: no remote, no push, no fetch, nothing published.
- No tags: the owner decided that release tags are not created yet.
- The manifest keeps its id `utsuwa.wake` and its existing versions; nothing in
  `src/wake_worker/package/manifest.template.json` was changed by the added
  commits.
- Creating this repository is **not** functional validation of the mod. The
  worker was never run as part of this import: its real validation needs the
  platform's process-mod integration (host increments I6b/I7 and the later
  integration phase), which has not happened yet.

## 9. Pending before any publication

- `RESULTS.md` is kept exactly as recorded, with its privacy review still
  pending: it carries three absolute paths (lines 10, 321, 326) and a
  reference-machine description (lines 85-86: CPU count, memory, kernel, GPU and
  driver version). No name, e-mail, hostname, IP, MAC or serial is involved.
- Ten provenance-only absolute paths remain in imported files: `ATTRIBUTION.md`
  lines 8 and 14, plus the `Origin:` headers of the eight modules that document
  where their code came from.
- Both belong to the imported history, so removing them would rewrite all 40
  SHAs. They must be reviewed before publication, not rewritten now.
