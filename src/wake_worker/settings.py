"""The package's `launch-settings.json`: the host's file, the environment, defaults.

The host writes one settings file into the package data directory, which is the
worker's cwd, before every launch (supervisor decision, ODD T8a; the file name
was corrected to `launch-settings.json` by the host coordinator's contract
update, ODD T9):

    {"schemaVersion": 1, "modId": "modora.wake", "values": {...}}

`load_settings` reads exactly `<cwd>/launch-settings.json` -- no other location,
no search upwards, no hot reload -- and returns validated `EngineSettings`. The
host's own `settings.json` in the same directory is host-internal: the worker
never reads it and never writes either file.

The precedence is: a **valid file** wins over the `WAKE_*` **environment
variables**, which win over the **safe defaults**. The environment stays
supported as the developer fallback the existing tests use; the host does not
deliver it.

Strictness is whole-file: one unknown key at any level, a wrong type, a wrong
`schemaVersion` or `modId`, a duplicate JSON key or a non-finite number makes
the file invalid, and an invalid or missing file never crashes the worker: the
safe defaults apply and one line on stderr (via `logging`, never stdout) says
why. Every settings key inside `values` is optional; an absent key uses its
documented default, and a valid file is the only settings source (the
environment is not mixed in key by key). An empty (or whitespace-only) `phrase`
is a missing phrase, not a broken file: the default phrase applies, one stderr
line says so, and every other value is kept -- the host sends "" for an unset
string setting.

`models_dir` defaults to `models` in a valid file (relative to the cwd) and `""`
is accepted as the same default. In host mode the default verifies
`<cwd>/models`, then falls back per model to the fixed per-user folder
(`$XDG_DATA_HOME/modora-wake-word/models` or
`~/.local/share/modora-wake-word/models`, POSIX passwd when env is empty); an
explicit custom setting is strict. Standalone keeps `WAKE_MODELS_DIR` >
`HF_HOME` > project cache. `load_settings` reports the source (`file`, `env`,
`defaults`) and `EngineSettings.mode` derives the policy: valid file means host
mode ignoring the developer environment; everything else keeps standalone.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from . import models
from .engines import (
    DEVICES,
    FILE_SOURCE,
    WHISPER_MODELS,
    EngineSettings,
)

log = logging.getLogger(__name__)

SETTINGS_NAME: Final = "launch-settings.json"
"""The one relative path the worker reads, from its cwd (the data directory)."""
MODELS_DIR_DEFAULT: Final = models.DEFAULT_MODELS_DIRNAME
"""The `models_dir` default in a valid file (relative to the cwd); "" means it."""
SCHEMA_VERSION: Final = 1
MOD_ID: Final = "modora.wake"
"""The manifest v2 `id`; a settings file for another mod is not ours."""
PHRASE_MAX_CHARS: Final = 64
ADVERTISED_ENGINES: Final = ("whisper", "kws")
"""What the manifest offers; `energy` is a test-only placeholder."""
ACCEPTED_ENGINES: Final = ("whisper", "kws", "energy")
"""What the loader accepts from the file, so the E2E can stay light."""

ENVELOPE_KEYS: Final = frozenset({"schemaVersion", "modId", "values"})
"""Exactly these top-level keys; anything else invalidates the file."""

Validator = Callable[[Any], Any]


def _phrase(value: Any) -> str:
    """A phrase up to `PHRASE_MAX_CHARS` after trim; an empty one means the default.

    An empty or whitespace-only phrase is not a broken file: the loader falls
    back to the default phrase and logs one line. A wrong type or an oversize
    phrase still invalidates the whole file.
    """
    if not isinstance(value, str):
        raise ValueError("phrase must be a string")
    text = value.strip()
    if len(text) > PHRASE_MAX_CHARS:
        raise ValueError(
            f"phrase must be at most {PHRASE_MAX_CHARS} characters after trim; "
            f"got {len(text)}"
        )
    return text


def _boolean(value: Any) -> bool:
    # JSON true/false only: 0/1 and "on"/"off" are not booleans in this file.
    if not isinstance(value, bool):
        raise ValueError(f"handoff must be a JSON boolean; got {value!r}")
    return value


def _path(name: str) -> Validator:
    def check(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string path; got {value!r}")
        return value

    return check


def _enum(choices: tuple[str, ...], name: str) -> Validator:
    def check(value: Any) -> str:
        if not isinstance(value, str) or value not in choices:
            raise ValueError(
                f"{name} must be one of {', '.join(choices)}; got {value!r}"
            )
        return value

    return check


VALIDATORS: Final[dict[str, Validator]] = {
    "phrase": _phrase,
    "engine": _enum(ACCEPTED_ENGINES, "engine"),
    "whisper_model": _enum(WHISPER_MODELS, "whisper_model"),
    "device": _enum(DEVICES, "device"),
    "handoff": _boolean,
    "dev_wav_path": _path("dev_wav_path"),
    "models_dir": _path("models_dir"),
}
"""The `values` keys the manifest v2 declares and this loader accepts."""


# --- strict JSON ----------------------------------------------------------


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite number {text!r}")
    return value


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name!r}")


def _decode(raw: bytes) -> dict[str, Any]:
    """Parse the file strictly; every violation is a ValueError with a reason."""
    document = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_float=_finite_float,
        parse_constant=_reject_constant,
    )
    if not isinstance(document, dict):
        raise ValueError("the document must be a JSON object")
    unknown = set(document) - ENVELOPE_KEYS
    if unknown:
        raise ValueError(f"unknown top-level key(s): {sorted(unknown)}")
    if type(document.get("schemaVersion")) is not int or (
        document["schemaVersion"] != SCHEMA_VERSION
    ):
        raise ValueError(f"schemaVersion must be the integer {SCHEMA_VERSION}")
    if document.get("modId") != MOD_ID:
        raise ValueError(f"modId must be {MOD_ID!r}")
    values = document.get("values")
    if not isinstance(values, dict):
        raise ValueError('"values" must be a JSON object')
    unknown = set(values) - set(VALIDATORS)
    if unknown:
        raise ValueError(f"unknown key(s) in values: {sorted(unknown)}")
    return {key: VALIDATORS[key](value) for key, value in values.items()}


def read_file(path: Path) -> dict[str, Any] | None:
    """The validated `values` of `path`, or None with one stderr line saying why."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        log.info("settings: %s not found; using the environment and defaults", path)
        return None
    except OSError as exc:
        log.warning(
            "settings: %s cannot be read (%s); using the environment and defaults",
            path,
            exc,
        )
        return None
    try:
        values = _decode(raw)
    except (ValueError, RecursionError) as exc:
        log.warning(
            "settings: %s is invalid (%s); using the environment and defaults",
            path,
            exc,
        )
        return None
    log.info("settings: %s loaded (%d value(s))", path, len(values))
    return values


# --- the loader -----------------------------------------------------------


def load_settings(
    cwd: str | Path = ".", *, environ: Mapping[str, str] | None = None
) -> EngineSettings:
    """The worker's settings: the valid file's values, else the environment.

    Called once, before the engine starts. `cwd` is the package data directory
    the host launches into; only `<cwd>/launch-settings.json` is read. `source`
    on the result says which input won, because the models root mode depends on
    it.
    """
    values = read_file(Path(cwd) / SETTINGS_NAME)
    if values is None:
        source = os.environ if environ is None else environ
        return EngineSettings.from_environment(source)
    defaults = EngineSettings()
    phrase = values.get("phrase", defaults.phrase)
    if not phrase:
        log.info(
            "settings: %s has an empty phrase; using the default %r",
            Path(cwd) / SETTINGS_NAME,
            defaults.phrase,
        )
        phrase = defaults.phrase
    return EngineSettings(
        engine=values.get("engine", defaults.engine),
        whisper_model=values.get("whisper_model", defaults.whisper_model),
        device=values.get("device", defaults.device),
        phrase=phrase,
        dev_wav=values.get("dev_wav_path") or None,
        handoff=values.get("handoff", defaults.handoff),
        models_dir=values.get("models_dir") or MODELS_DIR_DEFAULT,
        source=FILE_SOURCE,
    )
