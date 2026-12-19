"""Behavior tests for the pinned model registry and its fail-closed verification.

The registry is the only description of a downloadable model: repository,
revision and one size + sha256 per file. Verification must reject a model whose
files are missing, truncated or changed, ignore unrelated files in the cache,
and resolve its directory from `HF_HOME` or the test-only `WAKE_MODELS_DIR`.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import pwd
from pathlib import Path
from types import SimpleNamespace
from typing import Final

import pytest

from wake_worker import fetch_models, models

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
"""This test file's own repository root, derived without asking `models`."""


def make_spec(
    contents: dict[str, bytes] | None = None,
) -> tuple[models.ModelSpec, dict[str, bytes]]:
    data = contents or {"encoder.onnx": b"encoder-bytes", "tokens.txt": b"a 1\n"}
    files = tuple(
        models.ModelFile(
            name=name,
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        for name, payload in data.items()
    )
    spec = models.ModelSpec(
        name="fake",
        repo_id="owner/fake-kws",
        revision="0" * 40,
        files=files,
    )
    return spec, data


def write_model(root: Path, data: dict[str, bytes]) -> Path:
    directory = root / "fake"
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in data.items():
        (directory / name).write_bytes(payload)
    return directory


# --- the pinned KWS entry -------------------------------------------------


def test_pinned_kws_spec_matches_the_legacy_manifest():
    spec = models.KWS
    assert spec.name == "kws"
    assert spec.repo_id == "jguerrisi/sherpa-onnx-kws-zipformer-es-3M-2026-08-08"
    assert spec.revision == "b55eae785857eba4af1e24b200104354be23a975"
    assert {file.name: file.sha256 for file in spec.files} == {
        "bpe.model": "21661e7892f33bd7495bea5f319f6edf45eed681c1f5afbc0a275b5d30625838",
        "decoder-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "61e75374f546c07b404f93509157a54b1d2f53d00a648bdd5de08599c711a7ae"
        ),
        "encoder-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "b97a544b46e0e18fb4a9fc022c3f75256d4e60ab244cc7217dd01819e2d8145f"
        ),
        "joiner-epoch-20-avg-2-chunk-16-left-64.onnx": (
            "97f105dfa7bb1230f99abd153643106da73e5de7795b40e1a81a836c34eb5c60"
        ),
        "keywords.txt": (
            "dcc3f373ba47ac29e89eb29a4d5774557ce74c75c7e6d6f4e37d4129b0024661"
        ),
        "README.md": "6694bfea29de02c08a5f08b8b5ae1c437fe29717573dc8daa161ecdcca04742f",
        "tokens.txt": "556298e4c8e3173076a285f9b9191e2aceb8d476aed02dcb87f25f9db2ac1142",
    }
    assert all(file.size > 0 for file in spec.files)
    assert len({file.name for file in spec.files}) == len(spec.files)


def test_pinned_whisper_specs_match_the_legacy_model_lock():
    """The lock's `bytes` is exactly model.bin + config + tokenizer + vocabulary."""
    lock = {
        models.WHISPER_BASE: {
            "repo_id": "Systran/faster-whisper-base",
            "revision": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
            "bytes": 147882941,
            "model_sha256": (
                "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"
            ),
        },
        models.WHISPER_SMALL: {
            "repo_id": "Systran/faster-whisper-small",
            "revision": "536b0662742c02347bc0e980a01041f333bce120",
            "bytes": 486212372,
            "model_sha256": (
                "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"
            ),
        },
    }
    for spec, expected in lock.items():
        assert spec.name in models.MODELS
        assert models.MODELS[spec.name] is spec
        assert spec.repo_id == expected["repo_id"]
        assert spec.revision == expected["revision"]
        files = {file.name: file for file in spec.files}
        # The legacy lock's byte total is the sum of exactly these four files; the
        # repository also publishes README.md and .gitattributes, which are not
        # model files and are therefore not pinned or fetched.
        assert set(files) == {
            "config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.txt",
        }
        assert files["model.bin"].sha256 == expected["model_sha256"]
        assert sum(file.size for file in spec.files) == expected["bytes"]
        assert len({file.sha256 for file in spec.files}) == len(spec.files)


# --- directory resolution -------------------------------------------------


def test_model_dir_defaults_to_the_models_sibling_of_hf_home(tmp_path, monkeypatch):
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    spec, _ = make_spec()
    assert models.model_dir(spec) == tmp_path / "models" / "fake"


def test_model_dir_honours_the_override(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path / "override"))
    spec, _ = make_spec()
    assert models.model_dir(spec) == tmp_path / "override" / "fake"


# --- fail-closed verification --------------------------------------------


def test_verify_accepts_a_complete_model(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    write_model(tmp_path, data)
    assert models.verify(spec) == []


def test_verify_reports_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / "encoder.onnx").unlink()

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "missing" in problems[0]
    assert "encoder.onnx" in problems[0]


def test_verify_reports_a_wrong_size(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / "tokens.txt").write_bytes(b"wrong")

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "tokens.txt" in problems[0]
    assert "size" in problems[0]


def test_verify_reports_a_wrong_sha256(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    # Same length, different bytes: only the hash can catch this.
    (directory / "encoder.onnx").write_bytes(b"X" * len(data["encoder.onnx"]))

    problems = models.verify(spec)

    assert len(problems) == 1
    assert "encoder.onnx" in problems[0]
    assert "sha256" in problems[0]


def test_verify_ignores_unlisted_files(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    directory = write_model(tmp_path, data)
    (directory / ".cache").mkdir()
    (directory / "extra.txt").write_text("derived cache state", encoding="utf-8")

    assert models.verify(spec) == []


# --- ensure ---------------------------------------------------------------


def test_ensure_fails_closed_when_the_model_is_not_usable(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, _ = make_spec()

    with pytest.raises(models.ModelNotAvailable) as raised:
        models.ensure(spec)

    assert "missing" in str(raised.value)


def test_ensure_returns_a_verified_model_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    write_model(tmp_path, data)

    assert models.ensure(spec) == tmp_path / "fake"


def test_ensure_downloads_once_and_then_returns_the_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    calls: list[models.ModelSpec] = []

    def fake_download(specification, **_kwargs):
        calls.append(specification)
        write_model(tmp_path, data)
        return tmp_path / "fake"

    monkeypatch.setattr(fetch_models, "download", fake_download)

    directory = models.ensure(spec, download=True)

    assert directory == tmp_path / "fake"
    assert calls == [spec]
    assert models.verify(spec) == []


def test_ensure_takes_download_as_the_second_positional_argument(
    tmp_path, monkeypatch
):
    # `ensure(spec, True)` must keep meaning download=True, not a positional root.
    monkeypatch.setenv("WAKE_MODELS_DIR", str(tmp_path))
    spec, data = make_spec()
    calls: list[models.ModelSpec] = []

    def fake_download(specification, **_kwargs):
        calls.append(specification)
        write_model(tmp_path, data)
        return tmp_path / "fake"

    monkeypatch.setattr(fetch_models, "download", fake_download)

    assert models.ensure(spec, True) == tmp_path / "fake"
    assert calls == [spec]


def test_ensure_names_the_root_it_used(tmp_path, monkeypatch):
    # The launch error (exit 4) must name the root the mode resolved to.
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    spec, _ = make_spec()

    with pytest.raises(models.ModelNotAvailable) as raised:
        models.ensure(spec)

    assert str(models.PROJECT_CACHE / "models" / "fake") in str(raised.value)


def test_ensure_root_is_keyword_only():
    # The positional shape stays `ensure(spec, download)`: a path can never be
    # mistaken for the download flag, and a download never comes from a root.
    parameters = inspect.signature(models.ensure).parameters

    assert list(parameters) == ["spec", "download", "root"]
    assert parameters["download"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["root"].kind is inspect.Parameter.KEYWORD_ONLY


# --- the models root: the setting, the variable, HF_HOME, then the mode ----


def test_resolve_root_uses_the_cwd_models_in_host_mode_without_the_directory(
    tmp_path,
):
    # A valid launch-settings.json was loaded: the host's default root is
    # <cwd>/models whether or not it exists yet (a missing model fails closed
    # on that path).
    assert models.resolve_root(environ={}, cwd=tmp_path, mode="host") == (
        tmp_path / "models"
    )


def test_resolve_root_uses_the_cwd_models_in_host_mode_with_an_existing_one(
    tmp_path,
):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "stale.bin").write_bytes(b"not a model")

    assert models.resolve_root(environ={}, cwd=tmp_path, mode="host") == (
        tmp_path / "models"
    )


def test_resolve_root_ignores_an_existing_cwd_models_directory_when_standalone(
    tmp_path,
):
    # The mode decides, not directory existence: a standalone launch keeps the
    # project cache even next to an empty `<cwd>/models`.
    (tmp_path / "models").mkdir()

    assert models.resolve_root(environ={}, cwd=tmp_path) == (
        models.project_cache({}) / "models"
    )
    assert models.resolve_root(environ={}, cwd=tmp_path, mode="standalone") == (
        models.project_cache({}) / "models"
    )


def test_resolve_root_rejects_an_unknown_mode(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        models.resolve_root(environ={}, cwd=tmp_path, mode="elsewhere")


def test_resolve_root_ignores_the_environment_in_host_mode(tmp_path):
    # The host launches with an empty environment; a leftover developer variable
    # must never redirect the models root away from the file's setting.
    environ = {
        "WAKE_MODELS_DIR": str(tmp_path / "stale-override"),
        "HF_HOME": str(tmp_path / "cache" / "hf"),
    }

    assert (
        models.resolve_root("", environ=environ, cwd=tmp_path, mode="host")
        == tmp_path / models.DEFAULT_MODELS_DIRNAME
    )
    assert (
        models.resolve_root(
            models.DEFAULT_MODELS_DIRNAME, environ=environ, cwd=tmp_path, mode="host"
        )
        == tmp_path / "models"
    )
    assert (
        models.resolve_root("shared/models", environ=environ, cwd=tmp_path, mode="host")
        == tmp_path / "shared" / "models"
    )
    absolute = tmp_path / "elsewhere"
    assert models.resolve_root(absolute, environ=environ, cwd="/data", mode="host") == (
        absolute
    )


# --- host default fallback to the fixed per-user models folder ------------


def _fake_pwd(monkeypatch, home: str | Path) -> list[int]:
    calls: list[int] = []
    monkeypatch.setattr(
        pwd, "getpwuid", lambda uid: calls.append(uid) or SimpleNamespace(pw_dir=str(home))
    )
    return calls


def test_the_user_models_root_is_shared_and_pwd_is_opt_in(tmp_path, monkeypatch):
    xdg, home, pw = tmp_path / "xdg", tmp_path / "home", tmp_path / "pw"
    calls = _fake_pwd(monkeypatch, pw)
    xdg_root = xdg / "modora-wake-word" / "models"
    home_root = home / ".local" / "share" / "modora-wake-word" / "models"
    pw_root = pw / ".local" / "share" / "modora-wake-word" / "models"
    env_both = {"XDG_DATA_HOME": str(xdg), "HOME": str(home)}
    assert models.user_models_root(env_both) == xdg_root
    assert models.user_models_root({**env_both, "XDG_DATA_HOME": "relative"}) == home_root
    assert models.user_models_root({}) is None and calls == []
    assert models.user_models_root({}, allow_pwd_fallback=True) == pw_root
    assert calls == [os.getuid()]
    assert models.user_models_root({"HOME": "relative"}, allow_pwd_fallback=True) == pw_root
    assert models.user_models_root(
        {"XDG_DATA_HOME": "", "HOME": str(home)}, allow_pwd_fallback=True
    ) == home_root


@pytest.mark.parametrize("models_dir", ["models", ""])
def test_host_default_verifies_cwd_then_xdg_then_pwd(
    tmp_path, monkeypatch, models_dir
):
    spec, data = make_spec()
    cwd, xdg, home = tmp_path / "data", tmp_path / "xdg", tmp_path / "home"
    cwd_models = write_model(cwd / "models", data)
    xdg_models = write_model(xdg / "modora-wake-word" / "models", data)
    home_models = home / ".local" / "share" / "modora-wake-word" / "models"
    write_model(home_models, data)
    calls = _fake_pwd(monkeypatch, home)
    xdg_env = {"XDG_DATA_HOME": str(xdg)}
    launch = lambda env: models.ensure_for_launch(
        spec, models_dir, mode="host", environ=env, cwd=cwd
    )
    assert launch(xdg_env) == cwd_models
    assert calls == []
    (cwd_models / "encoder.onnx").unlink()
    assert launch(xdg_env) == xdg_models
    assert calls == []
    (xdg_models / "encoder.onnx").unlink()
    assert launch({}) == home_models / "fake"
    assert calls == [os.getuid()]


def test_an_explicit_custom_models_dir_is_strict_and_never_falls_back(
    tmp_path, monkeypatch
):
    spec, data = make_spec()
    cwd, xdg, home = tmp_path / "data", tmp_path / "xdg", tmp_path / "home"
    write_model(xdg / "modora-wake-word" / "models", data)
    write_model(home / ".local" / "share" / "modora-wake-word" / "models", data)
    calls = _fake_pwd(monkeypatch, home)

    def launch(models_dir, env, mode="host"):
        return models.ensure_for_launch(
            spec, models_dir, mode=mode, environ=env, cwd=cwd
        )

    assert launch("models", {}) == home / ".local" / "share" / "modora-wake-word" / "models" / "fake"
    calls.clear()
    cases = [
        (str(tmp_path / "custom"), tmp_path / "custom", {}),
        ("shared/models", cwd / "shared" / "models", {"XDG_DATA_HOME": str(xdg)}),
        ("./models", cwd / "models", {"XDG_DATA_HOME": str(xdg)}),
    ]
    for custom, expected_root, env in cases:
        with pytest.raises(models.ModelNotAvailable) as raised:
            launch(custom, env)
        assert str(expected_root / "fake") in str(raised.value)
        assert "user fallback" not in str(raised.value)
    with pytest.raises(models.ModelNotAvailable) as raised:
        launch("", {"HOME": str(home)}, mode="standalone")
    assert str(models.PROJECT_CACHE / "models" / "fake") in str(raised.value)
    assert "user fallback" not in str(raised.value)
    assert calls == [], "explicit and standalone paths must never read passwd"


@pytest.mark.parametrize("failure", ["keyerror", "relative-home", "both-bad"])
@pytest.mark.parametrize("models_dir", ["models", ""])
def test_host_default_diagnostics_fail_closed(tmp_path, monkeypatch, failure, models_dir):
    spec, data = make_spec()
    cwd, home = tmp_path / "data", tmp_path / "home"
    fallback = home / ".local" / "share" / "modora-wake-word" / "models"
    if failure == "keyerror":
        def broken(uid: int):
            raise KeyError(uid)
        monkeypatch.setattr(pwd, "getpwuid", broken)
    elif failure == "relative-home":
        monkeypatch.setattr(
            pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir="relative/home")
        )
    else:
        (write_model(fallback, data) / "tokens.txt").write_bytes(b"wrong")
        _fake_pwd(monkeypatch, home)
    with pytest.raises(models.ModelNotAvailable) as raised:
        models.ensure_for_launch(
            spec, models_dir, mode="host", environ={}, cwd=cwd
        )
    message = str(raised.value)
    assert str(cwd / "models" / "fake") in message
    if failure == "both-bad":
        assert str(fallback / "fake") in message and "size" in message
    else:
        assert "missing" in message


def test_resolve_root_keeps_the_variable_and_hf_home_in_standalone_mode(tmp_path):
    # Standalone precedence is unchanged: WAKE_MODELS_DIR > HF_HOME > project cache.
    both = {
        "WAKE_MODELS_DIR": str(tmp_path / "override"),
        "HF_HOME": str(tmp_path / "cache" / "hf"),
    }
    assert (
        models.resolve_root("", environ=both, cwd=tmp_path, mode="standalone")
        == tmp_path / "override"
    )
    assert (
        models.resolve_root(
            "",
            environ={"HF_HOME": str(tmp_path / "cache" / "hf")},
            cwd=tmp_path,
            mode="standalone",
        )
        == tmp_path / "cache" / "models"
    )


def test_resolve_root_resolves_a_relative_setting_against_the_cwd(tmp_path):
    assert models.resolve_root("shared/models", environ={}, cwd=tmp_path) == (
        tmp_path / "shared" / "models"
    )


def test_resolve_root_honours_an_absolute_setting(tmp_path):
    override = str(tmp_path / "elsewhere")

    assert models.resolve_root(tmp_path / "models", environ={"WAKE_MODELS_DIR": override}) == (
        tmp_path / "models"
    )


def test_resolve_root_keeps_wake_models_dir_as_the_developer_fallback(tmp_path):
    assert models.resolve_root(
        "", environ={"WAKE_MODELS_DIR": str(tmp_path)}, cwd="/data"
    ) == tmp_path
    assert models.resolve_root("", environ={"WAKE_MODELS_DIR": "m"}, cwd="/data") == Path(
        "/data/m"
    )


def test_resolve_root_keeps_the_hf_home_default():
    assert models.resolve_root("", environ={"HF_HOME": "/cache/wake/hf"}, cwd="/data") == (
        Path("/cache/wake/models")
    )


def test_model_dir_takes_an_explicit_root(tmp_path):
    spec, _ = make_spec()

    assert models.model_dir(spec, tmp_path) == tmp_path / "fake"


def test_verify_and_ensure_take_an_explicit_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("WAKE_MODELS_DIR", raising=False)
    spec, data = make_spec()
    write_model(tmp_path / "cache", data)

    assert models.verify(spec, tmp_path / "cache") == []
    assert models.ensure(spec, root=tmp_path / "cache") == tmp_path / "cache" / "fake"


# --- the project cache (D-1) ----------------------------------------------


def test_the_default_project_cache_lives_inside_this_repository():
    # D-1: the *default* cache is `<repo>/.build-cache/wake`, derived from the
    # directory that holds `pyproject.toml`. The expected root comes from this
    # test file's location, not from `models`, so a wrong depth cannot agree with
    # itself. The effective root follows WAKE_CACHE_ROOT, which may be outside
    # the checkout, so containment is asserted for the default only (R3-001).
    default = REPO_ROOT / ".build-cache" / "wake"
    override = os.environ.get("WAKE_CACHE_ROOT")

    assert models.project_cache({}) == default
    assert default.is_relative_to(REPO_ROOT)
    expected = Path(override).expanduser() if override else default
    assert models.PROJECT_CACHE == expected


def test_the_project_cache_honours_the_wake_cache_root_override(tmp_path):
    # The variable wins when it is set and non-empty (env.sh exports an absolute
    # path); an empty value does not select an empty cache root, and a
    # `~`-prefixed value expands as production does (R3-001).
    override = tmp_path / "elsewhere" / "wake"

    assert models.project_cache({"WAKE_CACHE_ROOT": str(override)}) == override
    assert models.project_cache({"WAKE_CACHE_ROOT": "~/wake-cache"}) == (
        Path("~/wake-cache").expanduser()
    )
    assert models.project_cache({"WAKE_CACHE_ROOT": ""}) == (
        REPO_ROOT / ".build-cache" / "wake"
    )


def test_the_standalone_fallback_is_the_cache_models_directory(tmp_path):
    # No setting, no variable: `<repo>/.build-cache/wake/models`, so a standalone
    # launch keeps finding what it already verified.
    assert models.resolve_root(environ={}, cwd=tmp_path) == (
        REPO_ROOT / ".build-cache" / "wake" / "models"
    )
