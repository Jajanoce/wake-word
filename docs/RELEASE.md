# Wake Word release (Linux x86_64)

The stable version is `0.1.0`: it must match in `pyproject.toml`, the package manifest, and the tag `v0.1.0`.

## Requirements
- Linux x86_64 with glibc ≥ 2.28, `libstdc++`, and PortAudio.
- `uv` and Python 3.12 managed by `uv`; `uv.lock` and `release-build-requirements.txt` are used.

## Local build
```sh
source env.sh
uv run python src/wake_worker/package/build_release.py
```
The builder writes `.build-cache/wake/release/modora.wake/` (`mod.json` and the executable `wake-worker` binary)
and checks that the size is ≤ 256 MiB, the SHA-256, the absence of models, CUDA, and host libraries, glibc, and a smoke test.
`mod.json` declares the exact SHA-256 of `wake-worker` in `platforms[0].digest`.

## Import into Modora
The release ships a transport `.tar.gz` (`modora.wake-<version>-linux-x86_64.tar.gz` containing
`modora.wake/mod.json` and `wake-worker`) and `SHA256SUMS`. **Extract it before importing**:
1. Download both files and verify them with `sha256sum --check --strict SHA256SUMS`.
2. Extract with `tar -xzf modora.wake-0.1.0-linux-x86_64.tar.gz`.
3. In Modora, choose `modora.wake/mod.json` (next to `wake-worker`) as the local package; the host requires
   a local `mod.json`, not the archive, and checks the `digest` against `wake-worker`.

## Models
Models are **not included in the package**, and the worker never downloads models. Users of the compiled release
do not need Python or `uv`: they download and verify the models with the binary itself:
```sh
./wake-worker fetch-models whisper-small                # also: whisper-base, kws
./wake-worker fetch-models whisper-small kws --models-dir /absolute/path/models
```
- Supported models: `whisper-small`, `whisper-base`, and `kws` (one or more).
- By default, without `--models-dir`, the compiled binary stores models in a fixed folder outside the release:
  `$XDG_DATA_HOME/modora-wake-word/models` if `XDG_DATA_HOME` is a non-empty absolute path, or
  `~/.local/share/modora-wake-word/models` with a non-empty absolute `HOME`. That folder does not depend on
  the binary version, so it is kept across updates. `~/.local/share/modora-wake-word/models` is the standard default model directory.
- Precedence for the compiled binary: `--models-dir` > `WAKE_MODELS_DIR` > the fixed per-user folder.
  `WAKE_CACHE_ROOT` and `HF_HOME` do not redirect the compiled binary's models.
- With the default `models_dir` (`models` or `""`), the worker first checks `<data directory>/models`
  and, if the model is missing or fails verification, falls back to the fixed per-user folder (KWS and Whisper separately).
  Under `env_clear()` the automatic path is only the standard POSIX path
  `~/.local/share/modora-wake-word/models` (from `HOME` or the POSIX home from `pwd`); if `fetch-models`
  used a custom `XDG_DATA_HOME` or an override the host cannot see, set `models_dir` to the printed base
  unless it is that standard path; an `XDG_DATA_HOME` present in the launch environment is respected.
- `--models-dir <path>` is optional and is the models base folder, with the same meaning as the mod's
  `models_dir` setting: it can be absolute or relative to the current directory, and models are stored in
  `<path>/<model>/...`. A custom `models_dir` (including `./models`, which differs from the literal
  `models`) uses only that path: it never falls back to the fixed per-user folder. Without a valid `--models-dir`,
  `WAKE_MODELS_DIR`, `XDG_DATA_HOME`, or `HOME`, it fails cleanly on stderr asking for
  `--models-dir`, with exit code `2`, empty stdout, and without writing anything.
- The subcommand prints the final absolute path of the base folder to stdout as `Models base
  (models_dir): <path>`. Models are stored in `<base>/<model>/...`; if the base is custom (or
  came from an override the host will not see), use that printed path as `models_dir` in Modora, unless
  it matches the standard path.
- The download reuses the pins in `src/wake_worker/models.py`, verifies size and SHA-256, and never
  overwrites an existing file that does not match.
- `./wake-worker --help` and `./wake-worker fetch-models --help` show the help. Information goes to stdout,
  errors to stderr; exit codes: `0` success, `2` incorrect usage, `1` download or verification failed. With no
  arguments it is still the seam worker (an unknown subcommand fails on stderr with empty stdout).

From the repository (development), the single-model CLI stays the same and writes progress to stderr;
it keeps the repository's `.build-cache/wake/models` and respects `WAKE_MODELS_DIR`/`HF_HOME`/`WAKE_CACHE_ROOT`:
```sh
source env.sh
uv run python -m wake_worker.fetch_models whisper-small  # also: whisper-base, kws
```
For the development package that uses that repository cache, set `models_dir` in Modora to that
path (a custom one); the compiled release with `fetch-models` in the standard POSIX path does not need
that change. The worker never downloads models.

## Updating an existing installation

Models live outside the release: in the standard POSIX path
`~/.local/share/modora-wake-word/models`, or in `$XDG_DATA_HOME/modora-wake-word/models` if the fetch uses
a non-empty absolute `XDG_DATA_HOME`; updating the package does not delete them, and `--models-dir` is not needed
to keep them:
```sh
./wake-worker fetch-models whisper-small                # prints the base folder
```
- To update, inspect, approve, and update the new package from Modora (`mod.json` +
  `wake-worker`); do not edit the host's package store by hand. With the default setting, only the
  standard POSIX path `~/.local/share/modora-wake-word/models` is found automatically, without editing
  Settings; a non-standard base (for example a custom `XDG_DATA_HOME` visible only in your
  terminal, or a custom `--models-dir`) needs `models_dir` set to the printed base.
- If you run `./wake-worker fetch-models <models>` again on that folder, models that are already
  verified stay untouched and only new or missing files are downloaded. A local file that
  does not match is not overwritten: remove it by hand and retry. Re-running fetch only needs `models_dir`
  if the base is non-standard; the standard POSIX path remains automatic.
- If with an earlier version you downloaded models next to the executable
  (`<wake-worker directory>/.build-cache/wake/models`), move them to the standard path
  (`~/.local/share/modora-wake-word/models`) or run `./wake-worker fetch-models <models>` again
  in the base you prefer; the standard POSIX path is found automatically without editing Settings,
  while a non-standard base (including a custom `XDG_DATA_HOME`) needs its printed path
  in `models_dir`. That location next to the executable is no longer used.
- `--models-dir /absolute-fixed-path/models` is still available if you prefer another fixed folder; use the same
  path in Modora and in the command (a custom path does not fall back).

## Publishing a release with a tag
The workflow `.github/workflows/release.yml` runs only when a `v*` tag is pushed: on an `ubuntu-24.04` runner
(Linux x86_64) it pins `uv` 0.13.12 and Python 3.12.16, runs `uv sync --frozen`, `pytest -q`, and `build_release.py`,
checks the manifest version against `pyproject.toml` and that `refs/tags/v<version>^{commit}` matches
`HEAD`, and prepares the `.tar.gz` with `SHA256SUMS`. The publish job, isolated with `contents: write` and only
`GITHUB_TOKEN`, checks `SHA256SUMS` and runs `gh release create "$TAG_NAME" ... --verify-tag --draft`:
`--verify-tag` does not create the release if the tag does not exist, and `--draft` leaves it as a **draft** for the
owner to review. The workflow does not create tags or publish the release. Once the merge to `main` and the push are authorized:
```sh
git tag v0.1.0
git push origin v0.1.0
```
