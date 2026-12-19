"""Public CLI and workflow tests for distributable release assets (Unit 3)."""
from __future__ import annotations
import hashlib, io, json, os, re, subprocess, sys, tarfile, tomllib
from pathlib import Path
import pytest, yaml
ROOT = Path(__file__).resolve().parents[1]
SCRIPT, WORKFLOW = ROOT / "src/wake_worker/package/release_assets.py", ROOT / ".github/workflows/release.yml"
TEMPLATE, README, RELEASE_DOC, MOD_ID, ARCHIVE = ROOT / "src/wake_worker/package/manifest.template.json", ROOT / "README.md", ROOT / "docs/RELEASE.md", "modora.wake", "modora.wake-0.1.0-linux-x86_64.tar.gz"
class Yaml12Loader(yaml.SafeLoader): pass
Yaml12Loader.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:bool"] for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
Yaml12Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
def workflow_document(): return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=Yaml12Loader)
def make_package(root, version="0.1.0", worker=b"#!/bin/sh\nexit 4\n", extra=None):
    package = root / MOD_ID; package.mkdir(parents=True); entry = package / "wake-worker"
    entry.write_bytes(worker); entry.chmod(0o755)
    manifest = {**json.loads(TEMPLATE.read_text(encoding="utf-8")), "version": version, "entry": "wake-worker",
                "platforms": [{"os": "linux", "arch": "x86_64", "digest": hashlib.sha256(worker).hexdigest()}]}
    (package / "mod.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if extra is not None: (package / extra).write_text("extra\n", encoding="utf-8")
    return package
def write_pyproject(root, version="0.1.0"):
    path = root / "pyproject.toml"
    path.write_text(f'[project]\nname = "wake-worker"\nversion = "{version}"\n', encoding="utf-8")
    return path
def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, check=False)
def expected_output(out, worker):
    archive = out / ARCHIVE
    return (f"version: 0.1.0\narchive: {archive.resolve()}\nchecksums: {(out / 'SHA256SUMS').resolve()}\n"
            f"archive-sha256: {hashlib.sha256(archive.read_bytes()).hexdigest()}\n"
            f"worker-sha256: {hashlib.sha256(worker).hexdigest()}\nworker-size: {len(worker)} bytes\n")
def test_prepare_creates_deterministic_transport_archive_and_exact_checksums(tmp_path):
    package, pyproject, out = make_package(tmp_path / "pkg"), write_pyproject(tmp_path), tmp_path / "out"
    worker = (package / "wake-worker").read_bytes()
    proc = run_cli("prepare", "--package", package, "--pyproject", pyproject, "--tag", "v0.1.0", "--out", out)
    assert proc.returncode == 0 and proc.stderr == "" and proc.stdout == expected_output(out, worker)
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", ARCHIVE]
    assert (out / "SHA256SUMS").read_text(encoding="utf-8") == f"{hashlib.sha256((out / ARCHIVE).read_bytes()).hexdigest()}  {ARCHIVE}\n"
    check = subprocess.run(["sha256sum", "--check", "--strict", "SHA256SUMS"], cwd=out, capture_output=True, text=True, check=False)
    assert check.returncode == 0 and ARCHIVE in check.stdout
    with tarfile.open(out / ARCHIVE, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers()}
        assert list(members) == [MOD_ID, f"{MOD_ID}/mod.json", f"{MOD_ID}/wake-worker"]
        assert [members[name].mode for name in members] == [0o700, 0o600, 0o755]
        assert archive.extractfile(f"{MOD_ID}/mod.json").read() == (package / "mod.json").read_bytes()
        assert archive.extractfile(f"{MOD_ID}/wake-worker").read() == worker
    second = tmp_path / "second"
    assert run_cli("prepare", "--package", package, "--pyproject", pyproject, "--tag", "v0.1.0", "--out", second).returncode == 0
    assert (second / ARCHIVE).read_bytes() == (out / ARCHIVE).read_bytes()
    verify = run_cli("verify", "--assets", out, "--pyproject", pyproject, "--tag", "v0.1.0")
    assert verify.returncode == 0 and verify.stderr == "" and verify.stdout == expected_output(out, worker)
@pytest.mark.parametrize(("manifest_version", "pyproject_version", "tag", "token"), [
    ("0.2.0", "0.1.0", "v0.1.0", "manifest version"), ("0.1.0", "0.2.0", "v0.1.0", "manifest version"),
    ("0.1.0", "0.1.0", "v0.2.0", "tag"), ("0.1.0", "0.1.0", "0.1.0", "tag"), ("0.1.0", "0.1.0", "v0.1.0-rc1", "tag"),
])
def test_prepare_rejects_version_or_tag_mismatch_without_touching_assets(tmp_path, manifest_version, pyproject_version, tag, token):
    valid, pyproject, out = make_package(tmp_path / "valid"), write_pyproject(tmp_path), tmp_path / "out"
    assert run_cli("prepare", "--package", valid, "--pyproject", pyproject, "--tag", "v0.1.0", "--out", out).returncode == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    package, bad_pyproject, fresh = make_package(tmp_path / "bad", version=manifest_version), write_pyproject(tmp_path / "bad", version=pyproject_version), tmp_path / "fresh"
    for target in (out, fresh):
        proc = run_cli("prepare", "--package", package, "--pyproject", bad_pyproject, "--tag", tag, "--out", target)
        assert proc.returncode == 1 and token in proc.stderr.lower()
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before and not fresh.exists()
@pytest.mark.parametrize(("change", "token"), [
    ("extra", "package must hold exactly"), ("digest", "digest"), ("symlink", "regular file"), ("executable", "executable"),
])
def test_prepare_rejects_invalid_package_entries(tmp_path, change, token):
    package, pyproject = make_package(tmp_path / "pkg", extra="notes.txt" if change == "extra" else None), write_pyproject(tmp_path)
    if change == "digest":
        manifest = json.loads((package / "mod.json").read_text(encoding="utf-8")); manifest["platforms"][0]["digest"] = "0" * 64
        (package / "mod.json").write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "symlink":
        (package / "wake-worker").unlink(); (package / "wake-worker").symlink_to(package / "mod.json")
    elif change == "executable": (package / "wake-worker").chmod(0o644)
    proc = run_cli("prepare", "--package", package, "--pyproject", pyproject, "--tag", "v0.1.0", "--out", tmp_path / "out")
    assert proc.returncode == 1 and token in proc.stderr.lower() and not (tmp_path / "out").exists()
def test_verify_rejects_tampered_archive_checksums_and_unchecked_assets(tmp_path):
    package, pyproject, valid = make_package(tmp_path / "pkg"), write_pyproject(tmp_path), tmp_path / "valid"
    assert run_cli("prepare", "--package", package, "--pyproject", pyproject, "--tag", "v0.1.0", "--out", valid).returncode == 0
    tampered = tmp_path / "tampered"; tampered.mkdir()
    for item in valid.iterdir(): (tampered / item.name).write_bytes(item.read_bytes())
    archive_path = tampered / ARCHIVE
    with tarfile.open(archive_path, "r:gz") as source:
        contents = {m.name: (m, source.extractfile(m).read() if m.isfile() else b"") for m in source.getmembers()}
    with tarfile.open(archive_path, "w:gz") as target:
        for name, (member, data) in contents.items():
            if name.endswith("wake-worker"): data = b"tampered"; member.size = len(data)
            target.addfile(member, io.BytesIO(data) if member.isfile() else None)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    (tampered / "SHA256SUMS").write_text(f"{digest}  {ARCHIVE}\n", encoding="utf-8")
    bad_sums = tmp_path / "bad-sums"; bad_sums.mkdir()
    for item in valid.iterdir(): (bad_sums / item.name).write_bytes(item.read_bytes())
    lines = (bad_sums / "SHA256SUMS").read_text(encoding="utf-8")
    (bad_sums / "SHA256SUMS").write_text("0" * 64 + lines[64:], encoding="utf-8")
    for assets, token in ((tampered, "digest"), (bad_sums, "sha-256 mismatch")):
        proc = run_cli("verify", "--assets", assets, "--pyproject", pyproject, "--tag", "v0.1.0")
        assert proc.returncode == 1 and token in proc.stderr.lower()
    (bad_sums / "extra.txt").write_text("extra\n", encoding="utf-8")
    proc = run_cli("verify", "--assets", bad_sums, "--pyproject", pyproject, "--tag", "v0.1.0")
    assert proc.returncode == 1 and "assets must hold exactly" in proc.stderr.lower()
def test_workflow_triggers_on_version_tags_and_publishes_only_a_draft():
    doc = workflow_document()
    assert doc["name"] == "Release" and doc["on"] == {"push": {"tags": ["v*"]}} and True not in doc
    assert doc["permissions"] == {} and set(doc["jobs"]) == {"build", "publish"}
    build, publish = doc["jobs"]["build"], doc["jobs"]["publish"]
    assert build["runs-on"] == publish["runs-on"] == "ubuntu-24.04"
    assert build["permissions"] == {"contents": "read"} and publish["needs"] == "build" and publish["permissions"] == {"contents": "write"}
    steps = build["steps"] + publish["steps"]
    uses = [step["uses"] for step in steps if "uses" in step]
    assert uses == ["actions/checkout@v4", "astral-sh/setup-uv@v6", "actions/upload-artifact@v4", "actions/download-artifact@v4"]
    assert all(re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]+@(v\d+|[0-9a-f]{40})", action) for action in uses)
    checkout = next(step for step in build["steps"] if step.get("uses") == "actions/checkout@v4")
    assert checkout["with"] == {"fetch-depth": 0, "persist-credentials": False}
    runs = [step["run"] for step in steps if "run" in step]
    assert all("${{" not in script for script in runs)
    build_text = "\n".join(step.get("run", "") for step in build["steps"])
    for token in ("source env.sh", 'mkdir -p "$TMPDIR"', 'uv python install "$PYTHON_VERSION"', 'uv sync --frozen --python "$PYTHON_VERSION"',
                  'uv run --frozen --python "$PYTHON_VERSION" pytest -q', "build_release.py", "release_assets.py prepare",
                  "release_assets.py verify", '[[ "$TAG_NAME" =~ ^v[0-9]+\\.[0-9]+\\.[0-9]+$ ]]',
                  'tag_commit="$(git rev-parse --verify "refs/tags/${TAG_NAME}^{commit}")"', 'head_commit="$(git rev-parse --verify HEAD)"',
                  'test -n "$tag_commit" && test "$tag_commit" = "$head_commit"', '--tag "$TAG_NAME"'):
        assert token in build_text, token
    assert "git describe" not in build_text
    setup = next(step for step in build["steps"] if step.get("uses") == "astral-sh/setup-uv@v6")
    assert setup["with"]["version"] == "0.13.12" and "3.12.16" in json.dumps(doc) and "PYTHON_VERSION" in json.dumps(doc)
    publish_text = "\n".join(step.get("run", "") for step in publish["steps"])
    assert "gh release create" in publish_text and 'test "$TAG_NAME" = "v${version}"' not in publish_text
    for token in ("--verify-tag", "--draft", '"$GITHUB_REPOSITORY"', '"$TAG_NAME"', '"$archive"', "SHA256SUMS", "sha256sum --check --strict SHA256SUMS"):
        assert token in publish_text, token
    assert all(token not in publish_text for token in ("git tag", "git push", "pytest", "build_release.py"))
    assert set(re.findall(r"secrets\.([A-Za-z0-9_]+)", WORKFLOW.read_text(encoding="utf-8"))) == {"GITHUB_TOKEN"}
    assert '--package "$WAKE_CACHE_ROOT/release/modora.wake"' in build_text
    assert 'archive="modora.wake-${TAG_NAME#v}-linux-x86_64.tar.gz"' in publish_text
def test_workflow_tag_check_accepts_triggering_tag_among_same_commit_tags(tmp_path):
    script = next(step["run"] for step in workflow_document()["jobs"]["build"]["steps"]
                  if "refs/tags/${TAG_NAME}^{commit}" in step.get("run", ""))
    match = re.search(r"(?m)^\[\[[^\n]*\n[^\n]*\n[^\n]*\ntest -n[^\n]*", script)
    assert match is not None
    check = "set -euo pipefail\n" + "\n".join(line.strip() for line in match.group().splitlines())
    fake = tmp_path / "git"
    fake.write_text('#!/bin/sh\ncase "$*" in\n  *"refs/tags/v0.1.0^{commit}"*) printf "%s\\n" "${TAG_SHA:?}" ;;\n'
                    '  *"rev-parse --verify HEAD"*) printf "%s\\n" "${HEAD_SHA:?}" ;;\n  *describe*) printf "another-tag\\n" ;;\n  *) exit 9 ;;\nesac\n', encoding="utf-8")
    fake.chmod(0o755)
    def run(tag, head, tag_sha="same-sha"):
        return subprocess.run(["bash", "-c", check], capture_output=True, text=True, check=False, env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "TAG_NAME": tag, "TAG_SHA": tag_sha, "HEAD_SHA": head}).returncode
    assert (run("v0.1.0", "same-sha"), run("v0.1.0", "other-sha", "different-sha"), run("v0.1.0;echo nope", "same-sha")) == (0, 1, 1)
def test_release_docs_are_english_and_version_is_stable():
    readme, doc = README.read_text(encoding="utf-8"), RELEASE_DOC.read_text(encoding="utf-8")
    assert "docs/RELEASE.md" in readme and "[RELEASE.md](docs/RELEASE.md)" in readme and "## " in doc
    assert "modora.wake" in readme
    for token in ("build_release.py", "Modora", "mod.json", "wake-worker", "SHA256SUMS", "Linux x86_64", "glibc", "2.28",
                  "fetch_models", "not included in the package", "tag", "v*", "**draft**", "modora.wake",
                  "modora.wake-0.1.0-linux-x86_64.tar.gz", "modora.wake/mod.json"):
        assert token in doc, token
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == json.loads(TEMPLATE.read_text(encoding="utf-8"))["version"] == "0.1.0"
