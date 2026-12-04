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

`uv.lock` is committed and `.venv/` is not. The project is not built as a wheel yet
(`[tool.uv] package = false`), so pytest adds `src/` to `sys.path`.

## Layout

- `src/wake_worker/protocol.py` — framing, message model, builders, staleness helpers.
- `tests/` — behavior tests, written test-first.
- `ATTRIBUTION.md` — legacy-code origin and third-party licenses.
