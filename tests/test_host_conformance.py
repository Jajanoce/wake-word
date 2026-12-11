"""Host-conformance tests for the package this repository builds (seam §11).

`manifest.rs` denies unknown fields at every level and bounds each value,
`strict_json.rs` bounds the bytes of the documents it reads, `store.rs` hashes
the entry a manifest declares and `import.rs` refuses a capability outside the
approved set. These tests pin those rules on the built package and the template;
each rule is also exercised on a broken copy, so a test only passes while the
rule is enforced. No process, microphone or model is used here.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import stat
from pathlib import Path
from typing import Any, Callable

import pytest

from test_package import TEMPLATE, builder, load_template
from test_settings import records_for, write_settings_text
from wake_worker import models
from wake_worker import protocol as p
from wake_worker import settings as settings_module
from wake_worker.engines import EngineSettings
from wake_worker.settings import load_settings
from wake_worker.worker import READY_CAPABILITIES, WorkerConfig

APPROVED = frozenset({"audio.frames", "conversation.intent", "status.publish"})
TOP = frozenset({"schemaVersion", "kind", "id", "version", "hostApi", "entry",
                 "platforms", "capabilities", "settings"})
SHAPES = {
    "boolean": frozenset({"type", "default"}),
    "integer": frozenset({"type", "min", "max", "default"}),
    "string": frozenset({"type", "maxLength", "default"}),
    "enum": frozenset({"type", "values", "default"}),
}
# `fullmatch`, not `match` with `$`: `$` also matches before a final newline, and
# the host is stricter than that. `[0-9]`, not `\d`: `\d` accepts any Unicode digit.
LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
DIGEST = re.compile(r"[0-9a-f]{64}")
API = (1, 0, 0)


class Refused(ValueError):
    """A document or package the current host refuses; `rule` names the check."""

    def __init__(self, rule: str, detail: str) -> None:
        super().__init__(f"{rule}: {detail}")
        self.rule = rule


def refuse(rule: str, detail: str) -> None:
    raise Refused(rule, detail)


def semver(value: Any) -> tuple[int, int, int]:
    match = SEMVER.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        refuse("E_VERSION", f"{value!r} is not strict semver")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def check_setting(name: str, shape: Any) -> None:
    """One settings row against the four manifest.rs shapes."""
    kind = shape.get("type") if isinstance(shape, dict) else None
    if kind not in SHAPES or set(shape) != SHAPES[kind]:
        refuse("E_SETTING", f"{name}: {shape!r} is not a host setting shape")
    default = shape["default"]
    if kind == "boolean":
        ok = isinstance(default, bool)
    elif kind == "integer":
        low, high = shape["min"], shape["max"]
        ok = (type(low) is int and type(high) is int and low <= high
              and type(default) is int and low <= default <= high)
    elif kind == "string":
        limit = shape["maxLength"]
        ok = (type(limit) is int and 0 <= limit <= 2048 and isinstance(default, str)
              and len(default.encode("utf-8")) <= limit)
    else:
        values = shape["values"]
        ok = (isinstance(values, list) and all(isinstance(v, str) for v in values)
              and len(set(values)) == len(values) and default in values)
    if not ok:
        refuse("E_SETTING", f"{name}: {shape!r} does not satisfy its shape")


def check_manifest(document: Any) -> None:
    """Every manifest.rs document rule that needs no package directory."""
    def need(ok: Any, rule: str, detail: str) -> None:
        if not ok:
            refuse(rule, detail)

    need(isinstance(document, dict) and set(document) == TOP, "E_MANIFEST",
         f"top-level keys {sorted(document)} are not the closed set")
    schema = document["schemaVersion"]
    need(type(schema) is int and schema == 2, "E_MANIFEST", f"schemaVersion {schema!r} != 2")
    need(document["kind"] == "process", "E_MANIFEST", f"kind {document['kind']!r} != process")
    mod_id = document["id"]
    labels = mod_id.split(".") if isinstance(mod_id, str) else []
    need(len(labels) >= 2 and len(mod_id.encode("utf-8")) <= 255
         and all(LABEL.fullmatch(label) for label in labels),
         "E_ID", f"{mod_id!r} is not a manifest v1 id")
    semver(document["version"])
    api = document["hostApi"]
    need(isinstance(api, dict) and set(api) == {"min", "max"},
         "E_API", f"hostApi {api!r} has keys other than min/max")
    low, high = semver(api["min"]), semver(api["max"])
    need(low <= high and low[0] == API[0] == high[0] and low <= API <= high,
         "E_API", f"hostApi {api!r} does not accept API {API}")
    entry = document["entry"]
    parts = entry.split("/") if isinstance(entry, str) else None
    need(isinstance(entry, str) and bool(entry) and not entry.startswith("/")
         and "\\" not in entry and "\0" not in entry
         and ":" not in parts[0] and parts[0] != "mod.json"
         and not any(part in ("", "..") for part in parts),
         "E_ENTRY", f"entry {entry!r} is not a host-safe relative path")
    platforms = document["platforms"]
    need(isinstance(platforms, list) and bool(platforms), "E_PLATFORM",
         f"{platforms!r} is not a non-empty list")
    seen: set[tuple[str, str]] = set()
    for row in platforms:
        need(isinstance(row, dict) and set(row) == {"os", "arch", "digest"},
             "E_PLATFORM", f"{row!r} is not an os/arch/digest row")
        need(row["os"] == "linux" and row["arch"] in {"x86_64", "aarch64"},
             "E_PLATFORM", f"{row['os']!r}/{row['arch']!r} is unsupported")
        need(isinstance(row["digest"], str) and bool(DIGEST.fullmatch(row["digest"])),
             "E_DIGEST", f"{row['digest']!r} is not 64 lowercase hex")
        need((row["os"], row["arch"]) not in seen, "E_PLATFORM",
             f"{row['arch']!r} is declared twice")
        seen.add((row["os"], row["arch"]))
    caps = document["capabilities"]
    need(isinstance(caps, list) and bool(caps) and all(isinstance(c, str) for c in caps)
         and len(set(caps)) == len(caps),
         "E_CAPABILITY", f"{caps!r} is not a unique non-empty list")
    need(not set(caps) - APPROVED, "E_CAPABILITY",
         f"{sorted(set(caps) - APPROVED)} are not approved")
    need(isinstance(document["settings"], dict), "E_SETTING",
         f"{document['settings']!r} is not an object")
    for name, shape in document["settings"].items():
        check_setting(name, shape)


def selected_row(document: dict[str, Any]) -> int:
    """The index of the platforms row `store.rs` hashes for this machine."""
    machine = platform.machine()
    try:
        return next(index for index, row in enumerate(document["platforms"])
                    if row["arch"] == machine)
    except StopIteration:
        raise Refused("E_DIGEST", f"no platforms row for {machine}") from None


def check_package(package: Path, document: dict[str, Any]) -> None:
    """The store.rs view: exactly manifest + entry, regular, executable, hashed."""
    entries = sorted(package.iterdir())
    if entries != sorted([package / "manifest.json", package / document["entry"]]):
        refuse("E_PACKAGE", f"{package} holds {[path.name for path in entries]}")
    for path in entries:
        if path.is_symlink() or not path.is_file():
            refuse("E_PACKAGE", f"{path.name} is not a regular file")
    entry = package / document["entry"]
    mode = entry.lstat().st_mode
    if not stat.S_ISREG(mode) or not mode & 0o111:
        refuse("E_ENTRY", f"{entry.name} is not an executable regular file")
    if entry.stat().st_size > 256 * 1024 * 1024:
        refuse("E_ENTRY", f"{entry.name} is larger than 256 MiB")
    row = document["platforms"][selected_row(document)]
    digest = hashlib.sha256(entry.read_bytes()).hexdigest()
    if row["digest"] != digest:
        refuse("E_DIGEST", f"{row['digest']} != the entry sha256 {digest}")


def _depth(value: Any) -> int:
    if isinstance(value, dict):
        return 1 + max(map(_depth, value.values()), default=0)
    if isinstance(value, list):
        return 1 + max(map(_depth, value), default=0)
    return 0


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _object_keys(value: Any) -> int:
    if isinstance(value, dict):
        return len(value) + sum(map(_object_keys, value.values()))
    if isinstance(value, list):
        return sum(map(_object_keys, value))
    return 0


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            refuse("E_JSON", f"duplicate object key {key!r}")
        document[key] = value
    return document


def check_json(raw: bytes) -> None:
    """strict_json.rs: 64 KiB, depth 8, 2 KiB strings, 64 keys (one counter)."""
    if len(raw) > 64 * 1024:
        refuse("E_JSON", f"{len(raw)} B > 65536 B")
    document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if _depth(document) > 8:
        refuse("E_JSON", f"depth {_depth(document)} > 8")
    over = [text for text in _strings(document) if len(text.encode("utf-8")) > 2048]
    if over:
        refuse("E_JSON", f"string over 2048 UTF-8 bytes: {over[0][:20]!r}")
    if _object_keys(document) > 64:
        refuse("E_JSON", f"{_object_keys(document)} object keys > 64")


def mutated(
    document: dict[str, Any], change: Callable[[dict[str, Any]], object]
) -> dict[str, Any]:
    copy = json.loads(json.dumps(document))
    change(copy)
    return copy


def refused(
    manifest: dict[str, Any], change: Callable[[dict[str, Any]], object], rule: str
) -> None:
    with pytest.raises(Refused) as raised:
        check_manifest(mutated(manifest, change))
    assert raised.value.rule == rule


def refusal_document(document: dict[str, Any]) -> dict[str, Any]:
    """The digest counter-example: edit the row `store.rs` hashes, not row 0."""
    return mutated(document, lambda m: m["platforms"][selected_row(m)].update(
        digest="0" * 64))


def duplicate_phrase_key(raw: bytes) -> bytes:
    """Insert a second, equal phrase key taken from the document's own bytes."""
    match = re.search(rb'"phrase":"([^"\\]*)"', raw)
    assert match is not None, "the document declares no phrase value to duplicate"
    pair = match.group(0)
    return raw.replace(pair, pair + b"," + pair, 1)


def host_settings(manifest: dict[str, Any], **stored: Any) -> bytes:
    """The launch-settings.json the host writes: every key, sorted, compact."""
    values = {name: shape["default"] for name, shape in manifest["settings"].items()}
    values.update(stored)
    envelope = {"schemaVersion": 1, "modId": manifest["id"], "values": values}
    return json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")


def ready_frame() -> p.Ready:
    message = p.make_ready(mod_id=WorkerConfig().mod_id, generation=1,
                           session_token="0" * 32, capabilities=READY_CAPABILITIES)
    return p.parse_mod_message(message)


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return builder.build(tmp_path_factory.mktemp("host-package") / "out")


@pytest.fixture(scope="module")
def manifest(package: Path) -> dict[str, Any]:
    return json.loads((package / "manifest.json").read_text(encoding="utf-8"))


def test_the_template_and_built_package_pass_every_rule(package, manifest):
    check_manifest(load_template())
    check_manifest(manifest)
    check_json(TEMPLATE.read_bytes())
    check_json((package / "manifest.json").read_bytes())
    check_package(package, manifest)


@pytest.mark.parametrize(("rule", "change"), [
    pytest.param("E_MANIFEST", lambda m: m.pop("settings"), id="missing-settings"),
    pytest.param("E_MANIFEST", lambda m: m.update(extra=1), id="extra-top-level"),
    pytest.param("E_API", lambda m: m["hostApi"].update(patch=0), id="extra-host-api"),
    pytest.param("E_PLATFORM", lambda m: m["platforms"][0].update(note="x"), id="extra-platform"),
    pytest.param("E_SETTING", lambda m: m["settings"]["phrase"].update(unit="x"),
                 id="extra-setting"),
])
def test_closed_key_sets_reject_an_unknown_field(manifest, rule, change):
    refused(manifest, change, rule)


@pytest.mark.parametrize("value", ["utsuwa.wake", "utsuwa", ".utsuwa.wake", "utsuwa..wake",
                                   "Utsuwa.wake", "utsuwa.wake-", "utsuwa.wake ",
                                   "a." + "b" * 254,
                                   pytest.param("utsuwa.wake\n", id="last-label-newline")])
def test_the_id_is_the_ready_mod_id_and_a_v1_id(manifest, value):
    if value == "utsuwa.wake":
        assert manifest["id"] == ready_frame().mod_id == settings_module.MOD_ID
        assert manifest["id"] == "utsuwa.wake"
    else:
        refused(manifest, lambda m: m.update(id=value), "E_ID")


@pytest.mark.parametrize(("rule", "change"), [
    pytest.param("E_VERSION", lambda m, v=v: m.update(version=v), id=f"version-{v}")
    for v in ["1.01.0", "1.0", "v1.0.0"]
] + [
    pytest.param("E_API", lambda m, a=a: m.update(hostApi=a), id=f"api-{name}")
    for name, a in [("other-major", {"min": "2.0.0", "max": "2.0.0"}),
                    ("min-over-max", {"min": "1.1.0", "max": "1.0.0"}),
                    ("min-major-0", {"min": "0.9.0", "max": "1.0.0"})]
] + [
    pytest.param("E_VERSION", lambda m, v=v: m.update(version=v), id=f"version-{name}")
    for name, v in [("trailing-newline", "1.0.0\n"),
                    ("arabic-indic-patch", "1.0.1\u0662"),
                    ("arabic-indic-major", "\u0661.0.0")]
])
def test_the_version_and_host_api_are_strict(manifest, rule, change):
    refused(manifest, change, rule)


@pytest.mark.parametrize("entry", ["/run.sh", "run\\x.sh", "run\0.sh", "C:run.sh",
                                   "bin//run.sh", "bin/../run.sh", "mod.json",
                                   "mod.json/run.sh", ""])
def test_the_entry_is_a_host_safe_relative_path(manifest, entry):
    refused(manifest, lambda m: m.update(entry=entry), "E_ENTRY")


def platform_row(os_name: str = "linux", arch: str = "x86_64",
                 digest: str = "0" * 64) -> dict[str, str]:
    return {"os": os_name, "arch": arch, "digest": digest}


@pytest.mark.parametrize(("rule", "platforms"), [
    pytest.param("E_PLATFORM", [], id="empty"),
    pytest.param("E_PLATFORM", [platform_row(os_name="windows")], id="wrong-os"),
    pytest.param("E_PLATFORM", [platform_row(arch="arm64")], id="wrong-arch"),
    pytest.param("E_DIGEST", [platform_row(digest="0" * 63)], id="short-digest"),
    pytest.param("E_DIGEST", [platform_row(digest="A" * 64)], id="uppercase-digest"),
    pytest.param("E_DIGEST", [platform_row(digest="a" * 64 + "\n")], id="newline-digest"),
    pytest.param("E_DIGEST", [platform_row(digest="a" * 63 + "\u0661")],
                 id="non-ascii-digit-digest"),
    pytest.param("E_PLATFORM", [platform_row(), platform_row()], id="duplicate"),
])
def test_platform_rows_are_supported_arches_with_a_lowercase_digest(manifest, rule, platforms):
    refused(manifest, lambda m: m.update(platforms=platforms), rule)


@pytest.mark.parametrize(("rule", "damage"), [
    pytest.param("E_PACKAGE", lambda copy, m: (copy / "notes.txt").write_text("x"),
                 id="extra-file"),
    pytest.param("E_ENTRY", lambda copy, m: os.chmod(copy / m["entry"], 0o644),
                 id="no-exec-bit"),
    pytest.param("E_PACKAGE", lambda copy, m: ((copy / m["entry"]).unlink(),
                                               (copy / m["entry"]).symlink_to(
                                                   copy / "manifest.json")),
                 id="symlink"),
])
def test_the_package_holds_only_the_executable_entry_and_the_manifest(
    package, manifest, tmp_path, rule, damage
):
    check_package(package, manifest)
    copy = tmp_path / "copy"
    shutil.copytree(package, copy)
    damage(copy, manifest)
    with pytest.raises(Refused) as raised:
        check_package(copy, manifest)
    assert raised.value.rule == rule

    big = tmp_path / "big"
    shutil.copytree(package, big)
    os.truncate(big / manifest["entry"], 256 * 1024 * 1024 + 1)
    with pytest.raises(Refused, match="256 MiB"):
        check_package(big, manifest)

    row = next(item for item in manifest["platforms"] if item["arch"] == platform.machine())
    entry = package / manifest["entry"]
    assert row["digest"] == hashlib.sha256(entry.read_bytes()).hexdigest()
    with pytest.raises(Refused) as raised:
        check_package(package, refusal_document(manifest))
    assert raised.value.rule == "E_DIGEST"


def test_the_digest_counter_example_edits_the_row_the_package_check_hashes(
    package, manifest
):
    """store.rs hashes one row; an earlier row must not absorb the counter-example."""
    machine = platform.machine()
    other = "aarch64" if machine == "x86_64" else "x86_64"
    digest = hashlib.sha256((package / manifest["entry"]).read_bytes()).hexdigest()
    document = mutated(manifest, lambda m: m.update(platforms=[
        platform_row(arch=other, digest="1" * 64),
        platform_row(arch=machine, digest=digest),
    ]))
    check_package(package, document)
    # The machine's row is index 1, so editing index 0 must not raise...
    check_package(package, mutated(document,
                                   lambda m: m["platforms"][0].update(digest="0" * 64)))
    # ...and the counter-example must edit the row store.rs hashes.
    with pytest.raises(Refused) as raised:
        check_package(package, refusal_document(document))
    assert raised.value.rule == "E_DIGEST"


def test_capabilities_are_approved_and_cover_the_ready_frame(manifest):
    assert APPROVED == p.CAPABILITIES
    assert set(ready_frame().capabilities) <= set(manifest["capabilities"]) <= APPROVED
    for bad in ([], ["audio.frames", "audio.frames"], ["audio.output"]):
        refused(manifest, lambda m, bad=bad: m.update(capabilities=bad), "E_CAPABILITY")


@pytest.mark.parametrize("shape", [
    pytest.param({"type": "boolean", "default": 1}, id="boolean-default"),
    pytest.param({"type": "integer", "min": 5, "max": 1, "default": 3}, id="min-over-max"),
    pytest.param({"type": "integer", "min": 1, "max": 2, "default": 3}, id="default-outside"),
    pytest.param({"type": "integer", "min": 1, "max": 2, "default": True}, id="default-bool"),
    pytest.param({"type": "string", "maxLength": 2049, "default": ""}, id="maxlength-over-2048"),
    pytest.param({"type": "string", "maxLength": 2, "default": "éé"}, id="default-over-bytes"),
    pytest.param({"type": "enum", "values": ["a", "a"], "default": "a"}, id="duplicate-values"),
    pytest.param({"type": "enum", "values": ["a"], "default": "b"}, id="default-not-member"),
    pytest.param({"type": "number", "default": 0}, id="unknown-type"),
])
def test_setting_shapes_follow_the_hosts_shapes(manifest, shape):
    for declared in manifest["settings"].values():
        check_setting("declared", declared)
    with pytest.raises(Refused) as raised:
        check_setting("probe", shape)
    assert raised.value.rule == "E_SETTING"


def test_the_manifest_declares_exactly_the_settings_the_worker_reads(manifest):
    expected = {"phrase", "engine", "whisper_model", "device", "handoff",
                "dev_wav_path", "models_dir"}
    assert set(settings_module.VALIDATORS) == expected
    assert set(manifest["settings"]) == set(load_template()["settings"]) == expected


def test_the_manifest_bytes_stay_inside_the_strict_json_limits(package, manifest):
    raw = (package / "manifest.json").read_bytes()
    check_json(raw)
    for bad, needle in [
        (raw + b" " * 64 * 1024, "65536"),
        (b'{"schemaVersion": 2, "schemaVersion": 2}', "duplicate"),
        (json.dumps(mutated(manifest, lambda m: m["settings"]["phrase"].update(
            default=[[[[[[[[["x"]]]]]]]]]))).encode("utf-8"), "depth"),
        # 1025 characters but 2050 UTF-8 bytes: the host counts bytes.
        (json.dumps(mutated(manifest, lambda m: m["settings"]["phrase"].update(
            default="é" * 1025)), ensure_ascii=False).encode("utf-8"), "string"),
        (json.dumps(mutated(manifest, lambda m: m["settings"].update({
            f"s{index:02}": {"type": "string", "maxLength": 1, "default": ""}
            for index in range(40)}))).encode("utf-8"), "object keys"),
    ]:
        with pytest.raises(Refused, match=needle) as raised:
            check_json(bad)
        assert raised.value.rule == "E_JSON"


def test_the_host_launch_settings_document_is_accepted(manifest, tmp_path):
    document = host_settings(manifest, phrase="Despierta", engine="kws",
                             whisper_model="base", device="cpu", handoff=False,
                             dev_wav_path="audio/dev.wav", models_dir="models")
    assert document == (
        b'{"modId":"utsuwa.wake","schemaVersion":1,"values":{"dev_wav_path":"audio/dev.wav",'
        b'"device":"cpu","engine":"kws","handoff":false,"models_dir":"models",'
        b'"phrase":"Despierta","whisper_model":"base"}}'
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_settings_text(data_dir, document.decode("utf-8"))
    settings = load_settings(data_dir, environ={})
    assert settings == EngineSettings(engine="kws", whisper_model="base", device="cpu",
                                      phrase="Despierta", dev_wav="audio/dev.wav",
                                      handoff=False, models_dir="models", source="file")
    assert settings.mode == models.HOST_MODE


def test_an_empty_phrase_and_models_dir_follow_the_worker_loader(manifest, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_settings_text(data_dir, host_settings(manifest, phrase="").decode("utf-8"))
    settings = load_settings(data_dir, environ={})
    assert settings.source == settings_module.FILE_SOURCE
    assert settings.phrase == EngineSettings().phrase
    assert settings.models_dir == "models"
    assert models.resolve_root(settings.models_dir, environ={}, cwd=data_dir,
                               mode=settings.mode) == data_dir / "models"

    absolute = tmp_path / "elsewhere"
    write_settings_text(
        data_dir, host_settings(manifest, models_dir=str(absolute)).decode("utf-8")
    )
    settings = load_settings(data_dir, environ={})
    assert settings.mode == models.HOST_MODE
    assert models.resolve_root(settings.models_dir, environ={}, cwd=data_dir,
                               mode=settings.mode) == absolute


@pytest.mark.parametrize("mangle", [
    pytest.param(lambda raw: raw.replace(b'"values":{', b'"values":{"voice":"x",'),
                 id="extra-key"),
    pytest.param(lambda raw: raw.replace(b'"schemaVersion":1', b'"schemaVersion":2'),
                 id="schema-version"),
    pytest.param(lambda raw: raw.replace(b'"modId":"utsuwa.wake"', b'"modId":"utsuwa.other"'),
                 id="mod-id"),
    pytest.param(duplicate_phrase_key, id="duplicate-key"),
])
def test_an_invalid_host_document_falls_back_with_one_log_line(
    manifest, tmp_path, caplog, mangle
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    raw = mangle(host_settings(manifest))
    assert raw != host_settings(manifest), "the mutation must change the document"
    write_settings_text(data_dir, raw.decode("utf-8"))
    with caplog.at_level(logging.INFO, logger="wake_worker.settings"):
        settings = load_settings(data_dir, environ={})
    assert settings == EngineSettings() and settings.mode == models.STANDALONE_MODE
    records = records_for(caplog)
    assert len(records) == 1 and records[0].levelno == logging.WARNING
    assert "invalid" in records[0].getMessage()


@pytest.mark.parametrize("phrase", ["Makise", "Despierta", ""])
def test_the_duplicate_key_mutation_derives_the_key_from_the_document(manifest, phrase):
    """Another phrase default must not turn the duplicate-key mutation into a no-op."""
    original = mutated(manifest, lambda m: m["settings"]["phrase"].update(default=phrase))
    raw = host_settings(original)
    duplicate = duplicate_phrase_key(raw)
    assert duplicate != raw, "the duplicate key must change the document's bytes"
    assert duplicate.count(b'"phrase"') == 2
