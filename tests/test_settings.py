"""Behavior tests for the package settings file (ODD T8a, S6/S7).

The host writes `launch-settings.json` into the package data directory, which is
the worker's cwd, before every launch. The loader reads exactly that one
relative path, validates it strictly and never crashes: a missing or invalid
file falls back to the developer environment and then to the safe defaults,
with one line on stderr saying why. Nothing is ever written to stdout, and the
host's own `settings.json` in the same directory is never read or written.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from wake_worker import models
from wake_worker import settings as settings_module
from wake_worker.engines import EngineConfigError, EngineSettings
from wake_worker.settings import ADVERTISED_ENGINES, load_settings

SETTINGS_NAME = "launch-settings.json"
LOGGER = "wake_worker.settings"

VALID_VALUES = {
    "phrase": "Despierta",
    "engine": "kws",
    "whisper_model": "base",
    "device": "cpu",
    "handoff": False,
    "dev_wav_path": "audio/dev.wav",
    "models_dir": "models",
}
VALID_DOCUMENT = {
    "schemaVersion": 1,
    "modId": "utsuwa.wake",
    "values": VALID_VALUES,
}

INVALID_FILES = [
    ("unknown top-level key",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{},"extra":1}'),
    ("unknown values key",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"voice":"x"}}'),
    ("missing values",
     '{"schemaVersion":1,"modId":"utsuwa.wake"}'),
    ("values is not an object",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":[]}'),
    ("wrong schema version",
     '{"schemaVersion":2,"modId":"utsuwa.wake","values":{}}'),
    ("string schema version",
     '{"schemaVersion":"1","modId":"utsuwa.wake","values":{}}'),
    ("boolean schema version",
     '{"schemaVersion":true,"modId":"utsuwa.wake","values":{}}'),
    ("wrong mod id",
     '{"schemaVersion":1,"modId":"utsuwa.other","values":{}}'),
    ("phrase is not a string",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"phrase":3}}'),
    ("phrase is too long",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"phrase":"%s"}}' % ("a" * 65)),
    ("engine is unknown",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"engine":"stub"}}'),
    ("whisper model is unknown",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"whisper_model":"medium"}}'),
    ("device is unknown",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"device":"tpu"}}'),
    ("handoff is not a boolean",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"handoff":"on"}}'),
    ("dev wav path is not a string",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"dev_wav_path":3}}'),
    ("models dir is not a string",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"models_dir":null}}'),
    ("a setting is an object",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"phrase":{"value":"Makise"}}}'),
    ("duplicate top-level key",
     '{"schemaVersion":1,"schemaVersion":1,"modId":"utsuwa.wake","values":{}}'),
    ("duplicate values key",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"phrase":"a","phrase":"b"}}'),
    ("non-finite value",
     '{"schemaVersion":1,"modId":"utsuwa.wake","values":{"handoff":NaN}}'),
    ("infinite schema version",
     '{"schemaVersion":1e999,"modId":"utsuwa.wake","values":{}}'),
    ("malformed json", '{"schemaVersion":1,'),
    ("a json array", "[]"),
]


NEEDLES = {
    "unknown top-level key": "extra",
    "unknown values key": "voice",
    "missing values": "values",
    "values is not an object": "values",
    "wrong schema version": "schemaVersion",
    "string schema version": "schemaVersion",
    "boolean schema version": "schemaVersion",
    "wrong mod id": "modId",
    "phrase is not a string": "phrase",
    "phrase is too long": "64",
    "engine is unknown": "engine",
    "whisper model is unknown": "whisper_model",
    "device is unknown": "device",
    "handoff is not a boolean": "handoff",
    "dev wav path is not a string": "dev_wav_path",
    "models dir is not a string": "models_dir",
    "a setting is an object": "phrase",
    "duplicate top-level key": "duplicate",
    "duplicate values key": "duplicate",
    "non-finite value": "non-finite",
    "infinite schema version": "non-finite",
    "malformed json": "Expecting",
    "a json array": "JSON object",
}


def write_settings_text(directory: Path, text: str) -> Path:
    path = Path(directory) / SETTINGS_NAME
    path.write_text(text, encoding="utf-8")
    return path


def write_settings(directory: Path, document: object) -> Path:
    return write_settings_text(directory, json.dumps(document))


def records_for(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == LOGGER]


# --- defaults, the valid file and precedence ------------------------------


def test_the_documented_defaults_apply_without_a_file(tmp_path):
    assert load_settings(tmp_path, environ={}) == EngineSettings()


def test_a_valid_file_supplies_every_value(tmp_path):
    write_settings(tmp_path, VALID_DOCUMENT)

    settings = load_settings(tmp_path, environ={})

    assert settings == EngineSettings(
        engine="kws",
        whisper_model="base",
        device="cpu",
        phrase="Despierta",
        dev_wav="audio/dev.wav",
        handoff=False,
        models_dir="models",
        source="file",
    )


def test_a_relative_file_path_is_read_from_the_cwd(tmp_path, monkeypatch):
    write_settings(tmp_path, VALID_DOCUMENT)
    monkeypatch.chdir(tmp_path)

    assert load_settings(environ={}).engine == "kws"


def test_only_launch_settings_json_in_the_cwd_is_read(tmp_path):
    write_settings(tmp_path, VALID_DOCUMENT)
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    assert load_settings(data_dir, environ={}) == EngineSettings()


def write_decoy(directory: Path) -> tuple[Path, bytes]:
    """The host's own setting document: never read, never written by the worker."""
    path = Path(directory) / "settings.json"
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "modId": "utsuwa.wake",
                "values": {"engine": "kws", "phrase": "decoy"},
            }
        ),
        encoding="utf-8",
    )
    return path, path.read_bytes()


def test_a_decoy_settings_json_is_never_read_or_written(tmp_path):
    # A missing launch-settings.json is the defaults, and the host's internal file
    # next to it changes nothing and stays byte-identical.
    decoy, before = write_decoy(tmp_path)

    settings = load_settings(tmp_path, environ={})

    assert settings == EngineSettings()
    assert settings.mode == "standalone"
    assert decoy.read_bytes() == before, "the worker wrote the host's file"


def test_a_valid_launch_settings_json_wins_over_a_decoy_settings_json(tmp_path):
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"engine": "whisper"}},
    )
    decoy, before = write_decoy(tmp_path)

    settings = load_settings(tmp_path, environ={})

    assert settings.engine == "whisper", "the host-internal file must be ignored"
    assert settings.source == "file"
    assert decoy.read_bytes() == before


def test_a_valid_file_wins_over_the_environment(tmp_path):
    write_settings(tmp_path, VALID_DOCUMENT)

    settings = load_settings(
        tmp_path,
        environ={"WAKE_ENGINE": "whisper", "WAKE_PHRASE": "otra", "WAKE_HANDOFF": "on"},
    )

    assert settings.engine == "kws"
    assert settings.phrase == "Despierta"
    assert settings.handoff is False


def test_the_environment_is_the_fallback_without_a_file(tmp_path):
    settings = load_settings(
        tmp_path, environ={"WAKE_ENGINE": "kws", "WAKE_PHRASE": "despierta"}
    )

    assert settings.engine == "kws"
    assert settings.phrase == "despierta"


def test_a_bad_environment_value_still_fails_closed(tmp_path):
    with pytest.raises(EngineConfigError, match="WAKE_ENGINE"):
        load_settings(tmp_path, environ={"WAKE_ENGINE": "stub"})


def test_a_valid_file_shields_a_bad_environment_value(tmp_path):
    write_settings(tmp_path, VALID_DOCUMENT)

    assert load_settings(tmp_path, environ={"WAKE_ENGINE": "stub"}).engine == "kws"


def test_energy_is_accepted_by_the_loader_but_never_advertised(tmp_path):
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"engine": "energy"}},
    )

    assert load_settings(tmp_path, environ={}).engine == "energy"
    assert ADVERTISED_ENGINES == ("whisper", "kws")
    assert "energy" not in ADVERTISED_ENGINES
    assert settings_module.ACCEPTED_ENGINES == ("whisper", "kws", "energy")


def test_the_phrase_is_trimmed(tmp_path):
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"phrase": "  Makise "}},
    )

    assert load_settings(tmp_path, environ={}).phrase == "Makise"


@pytest.mark.parametrize("phrase", ["", "   "], ids=["empty", "whitespace-only"])
def test_an_empty_phrase_keeps_every_other_value_and_uses_the_default(
    tmp_path, caplog, phrase
):
    # An empty phrase is a missing phrase, not a broken file: the host may send
    # "" for an unset string setting and lose nothing else.
    write_settings(
        tmp_path,
        {
            "schemaVersion": 1,
            "modId": "utsuwa.wake",
            "values": {
                "phrase": phrase,
                "models_dir": "shared/models",
                "dev_wav_path": "audio/dev.wav",
            },
        },
    )

    with caplog.at_level(logging.INFO, logger=LOGGER):
        settings = load_settings(tmp_path, environ={})

    assert settings.phrase == "Makise"
    assert settings.models_dir == "shared/models"
    assert settings.dev_wav == "audio/dev.wav"
    assert settings.source == "file"
    records = records_for(caplog)
    assert len(records) == 2, [record.getMessage() for record in records]
    phrase_lines = [
        record for record in records if "empty phrase" in record.getMessage()
    ]
    assert len(phrase_lines) == 1
    assert "default" in phrase_lines[0].getMessage()
    assert "Makise" in phrase_lines[0].getMessage()
    assert phrase_lines[0].levelno == logging.INFO


# --- which source produced the values (decides the models root mode) ------


def test_a_valid_file_reports_the_file_and_the_host_mode(tmp_path):
    write_settings(tmp_path, VALID_DOCUMENT)

    settings = load_settings(tmp_path, environ={})

    assert settings.source == "file"
    assert settings.mode == "host"


def test_the_environment_reports_the_standalone_mode(tmp_path):
    settings = load_settings(tmp_path, environ={"WAKE_ENGINE": "kws"})

    assert settings.source == "env"
    assert settings.mode == "standalone"


def test_without_a_file_or_a_variable_the_defaults_are_the_source(tmp_path):
    settings = load_settings(tmp_path, environ={})

    assert settings.source == "defaults"
    assert settings.mode == "standalone"


def test_an_invalid_file_reports_the_defaults_as_the_source(tmp_path):
    write_settings_text(tmp_path, '{"schemaVersion": 9}')

    settings = load_settings(tmp_path, environ={})

    assert settings.source == "defaults"
    assert settings.mode == "standalone"


def test_a_missing_key_uses_its_default(tmp_path):
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"device": "cpu"}},
    )

    settings = load_settings(tmp_path, environ={"WAKE_PHRASE": "otra"})

    assert settings.device == "cpu"
    assert settings.phrase == "Makise", "a valid file is the only settings source"
    assert settings.whisper_model == "small"
    assert settings.models_dir == settings_module.MODELS_DIR_DEFAULT


@pytest.mark.parametrize("values", [{}, {"models_dir": ""}], ids=["absent", "empty"])
def test_the_models_dir_default_is_models(tmp_path, values):
    # The manifest declares "models" and "" means "use that default": both
    # resolve to <cwd>/models in host mode (models.resolve_root).
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": values},
    )

    settings = load_settings(tmp_path, environ={})

    assert settings.models_dir == settings_module.MODELS_DIR_DEFAULT == "models"
    assert models.resolve_root(
        settings.models_dir, environ={}, cwd=tmp_path, mode=settings.mode
    ) == (tmp_path / "models")


def test_the_loader_reads_the_file_fresh_on_every_call(tmp_path):
    # No hot reload: the worker reads the file once at startup, so a change needs
    # a restart. Nothing is cached between calls, and nothing watches the file.
    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"engine": "kws"}},
    )
    assert load_settings(tmp_path, environ={}).engine == "kws"

    write_settings(
        tmp_path,
        {"schemaVersion": 1, "modId": "utsuwa.wake", "values": {"engine": "whisper"}},
    )
    assert load_settings(tmp_path, environ={}).engine == "whisper"


# --- logging --------------------------------------------------------------


def test_a_missing_file_logs_one_line_and_nothing_else(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        load_settings(tmp_path, environ={})

    records = records_for(caplog)
    assert len(records) == 1
    message = records[0].getMessage()
    assert SETTINGS_NAME in message
    assert "not found" in message


def test_a_valid_file_logs_one_line(tmp_path, caplog):
    write_settings(tmp_path, VALID_DOCUMENT)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        load_settings(tmp_path, environ={})

    records = records_for(caplog)
    assert len(records) == 1
    assert "loaded" in records[0].getMessage()


@pytest.mark.parametrize(
    "reason,text,needle",
    [
        (reason, text, needle)
        for reason, text in INVALID_FILES
        for needle in [NEEDLES[reason]]
    ],
    ids=[reason for reason, _ in INVALID_FILES],
)
def test_an_invalid_file_uses_the_defaults_and_logs_one_line(
    tmp_path, caplog, reason, text, needle
):
    write_settings_text(tmp_path, text)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        settings = load_settings(tmp_path, environ={})

    assert settings == EngineSettings()
    records = records_for(caplog)
    assert len(records) == 1, [record.getMessage() for record in records]
    message = records[0].getMessage()
    assert records[0].levelno == logging.WARNING
    assert SETTINGS_NAME in message
    assert "invalid" in message
    assert "defaults" in message
    assert needle in message, message
