# Contributing to Wake Word

Thank you for your interest in Wake Word, the wake-word and local voice-transcription mod for [Modora](https://github.com/Jajanoce/modora)! Contributions of every kind are welcome, and you don't need to write code to help.

By participating, you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

### Report a bug

If something doesn't work, please [open a bug report](https://github.com/Jajanoce/wake-word/issues/new?template=bug_report.md). Include the steps to reproduce it, what you expected, what happened, and your environment (Linux distribution, Modora version, and Wake Word version). Logs or screenshots help a lot.

### Suggest a feature or share an idea

Feature requests, improvements, and general recommendations are welcome. [Open a feature request or suggestion](https://github.com/Jajanoce/wake-word/issues/new?template=feature_request.md), or start a thread in [Discussions](https://github.com/Jajanoce/wake-word/discussions) to talk it through. For larger changes, please open an issue or discussion before writing code.

### Improve documentation

Clearer instructions, fixes for typos, and examples are valuable contributions and a good place to start.

### Security issues

Please report security problems privately, as described in [SECURITY.md](SECURITY.md). Do not open a public issue for them.

## Pull requests

1. **Fork** this repository on GitHub and clone your fork:
   ```sh
   git clone https://github.com/<your-username>/wake-word.git
   cd wake-word
   ```
2. **Create a branch from `main`**:
   ```sh
   git switch -c fix/short-description
   ```
3. Make your changes, keeping them focused on one thing.
4. Run the tests (see below).
5. Commit with a clear message, push to your fork, and **open a Pull Request against `main`**. Describe what changed and how you tested it.

## Local development and tests

Wake Word is a Python project managed by [uv](https://docs.astral.sh/uv/). Python 3.12 is selected by `.python-version`. From the repository root:

```sh
source env.sh    # keeps uv, Python, and temp caches inside the repository's .build-cache
uv sync
uv run pytest -q
```

The test suite runs without a network connection, a microphone, or downloaded models. Tests that need models, the Piper text-to-speech tool, or real microphone hardware are skipped automatically when those are missing, so a clean checkout is enough to run it. CI runs the same command on every pull request.

## Pull request checklist

- [ ] `source env.sh && uv sync && uv run pytest -q` passes
- [ ] Tests are added or updated for behavior changes
- [ ] Documentation is updated if the change affects users (`README.md`, `docs/RELEASE.md`)
- [ ] No models, audio files, build caches, or local machine paths are committed

## License

By contributing, you agree that your contributions are licensed under AGPL-3.0-or-later, the license of this repository.
