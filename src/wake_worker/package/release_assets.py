"""Prepare and verify transport assets for a wake-worker GitHub release."""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, re, shutil, sys, tarfile, tempfile, tomllib
from collections.abc import Sequence
from pathlib import Path
MOD_ID, MANIFEST, ENTRY, SUMS_NAME, ARCHIVE_ROOT = "modora.wake", "mod.json", "wake-worker", "SHA256SUMS", "modora.wake"
DIGEST_RE, SEMVER_RE, TAG_RE = re.compile(r"^[0-9a-f]{64}$"), re.compile(r"^\d+\.\d+\.\d+$"), re.compile(r"^v(\d+\.\d+\.\d+)$")
EXPECTED_MEMBERS = {ARCHIVE_ROOT: (tarfile.DIRTYPE, 0o700),
                    f"{ARCHIVE_ROOT}/{MANIFEST}": (tarfile.REGTYPE, 0o600),
                    f"{ARCHIVE_ROOT}/{ENTRY}": (tarfile.REGTYPE, 0o755)}
class ReleaseError(RuntimeError): pass
def _require(ok: bool, message: str) -> None:
    if not ok: raise ReleaseError(message)
def sha256_file(path: Path) -> str:
    with path.open("rb") as handle: return hashlib.file_digest(handle, "sha256").hexdigest()
def archive_name(version: str) -> str: return f"{MOD_ID}-{version}-linux-x86_64.tar.gz"
def pyproject_version(path: Path) -> str:
    try: document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc: raise ReleaseError(f"cannot read pyproject {path}: {exc}") from exc
    version = document.get("project", {}).get("version") if isinstance(document, dict) else None
    _require(isinstance(version, str) and bool(SEMVER_RE.fullmatch(version)), f"pyproject version must be X.Y.Z, got {version!r}")
    return version
def tag_version(tag: str) -> str:
    match = TAG_RE.fullmatch(tag)
    _require(match is not None, f"tag must look like vX.Y.Z, got {tag!r}")
    return match.group(1)
def manifest_digest(manifest: dict) -> str:
    platforms = manifest.get("platforms")
    _require(isinstance(platforms, list) and len(platforms) == 1 and isinstance(platforms[0], dict)
             and platforms[0].get("os") == "linux" and platforms[0].get("arch") == "x86_64",
             "manifest platforms must hold one linux/x86_64 row")
    digest = platforms[0].get("digest")
    _require(isinstance(digest, str) and bool(DIGEST_RE.fullmatch(digest)), f"manifest digest must be 64 lowercase hex chars, got {digest!r}")
    return digest
def read_package(package: Path, pyproject: Path, tag: str) -> tuple[dict, str, str, int]:
    _require(package.is_dir() and not package.is_symlink(), f"package is not a real directory: {package}")
    expected = sorted((MANIFEST, ENTRY)); names = sorted(path.name for path in package.iterdir())
    _require(names == expected, f"package must hold exactly {expected}, got {names}")
    for name in expected:
        path = package / name
        _require(path.is_file() and not path.is_symlink(), f"package entry must be a regular file: {path}")
    entry = package / ENTRY
    _require(bool(entry.stat().st_mode & 0o111), f"package entry is not executable: {entry}")
    try: manifest = json.loads((package / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc: raise ReleaseError(f"cannot read package manifest {package / MANIFEST}: {exc}") from exc
    _require(isinstance(manifest, dict), "package manifest must be a JSON object")
    version = pyproject_version(pyproject)
    _require(manifest.get("id") == MOD_ID, f"manifest id must be {MOD_ID!r}, got {manifest.get('id')!r}")
    _require(manifest.get("entry") == ENTRY, f"manifest entry must be {ENTRY!r}, got {manifest.get('entry')!r}")
    _require(manifest.get("version") == version, f"manifest version {manifest.get('version')!r} does not match pyproject version {version!r}")
    _require(tag_version(tag) == version, f"tag {tag!r} does not match version {version!r} (expected v{version})")
    digest, actual = manifest_digest(manifest), sha256_file(entry)
    _require(actual == digest, f"manifest digest {digest} does not match wake-worker SHA-256 {actual}")
    return manifest, version, actual, entry.stat().st_size
def _tar_info(name: str, mode: int, size: int, kind: bytes) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name); info.type, info.mode, info.size = kind, mode, size
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    return info
def write_archive(package: Path, archive: Path) -> None:
    with archive.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gzip_file:
            with tarfile.open(fileobj=gzip_file, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                tar.addfile(_tar_info(ARCHIVE_ROOT, 0o700, 0, tarfile.DIRTYPE))
                for name, mode in ((MANIFEST, 0o600), (ENTRY, 0o755)):
                    source = package / name
                    info = _tar_info(f"{ARCHIVE_ROOT}/{name}", mode, source.stat().st_size, tarfile.REGTYPE)
                    with source.open("rb") as handle: tar.addfile(info, handle)
def verify_archive(archive: Path, version: str) -> tuple[dict, str, int]:
    try: tar = tarfile.open(archive, "r:gz")
    except (OSError, tarfile.TarError) as exc: raise ReleaseError(f"cannot read release archive {archive}: {exc}") from exc
    manifest, digest, size, seen = None, None, 0, set()
    with tar:
        for member in tar:
            _require(member.name in EXPECTED_MEMBERS and member.name not in seen, f"unexpected archive member: {member.name!r}")
            kind, mode = EXPECTED_MEMBERS[member.name]
            _require(member.type == kind and member.mode == mode, f"archive member has wrong type or mode: {member.name!r}")
            seen.add(member.name)
            if member.name == f"{ARCHIVE_ROOT}/{MANIFEST}":
                handle = tar.extractfile(member)
                _require(handle is not None and member.size <= 1024 * 1024, "invalid archive manifest entry")
                try: manifest = json.loads(handle.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise ReleaseError(f"cannot decode archive manifest: {exc}") from exc
            elif member.name == f"{ARCHIVE_ROOT}/{ENTRY}":
                handle = tar.extractfile(member); _require(handle is not None, "archive is missing the wake-worker entry")
                hasher, size = hashlib.sha256(), 0
                for chunk in iter(lambda: handle.read(1024 * 1024), b""): hasher.update(chunk); size += len(chunk)
                _require(size == member.size, "archive wake-worker size does not match its header")
                digest = hasher.hexdigest()
    _require(seen == set(EXPECTED_MEMBERS), f"archive is missing members: {sorted(set(EXPECTED_MEMBERS) - seen)}")
    _require(isinstance(manifest, dict), "archive manifest must be a JSON object")
    _require(manifest.get("id") == MOD_ID and manifest.get("entry") == ENTRY, "archive manifest id or entry is invalid")
    _require(manifest.get("version") == version, f"archive manifest version {manifest.get('version')!r} does not match {version!r}")
    _require(manifest_digest(manifest) == digest, f"archive manifest digest does not match wake-worker SHA-256 {digest}")
    return manifest, digest, size
def write_checksums(directory: Path, names: Sequence[str]) -> Path:
    path = directory / SUMS_NAME
    path.write_text("".join(f"{sha256_file(directory / name)}  {name}\n" for name in sorted(names)), encoding="utf-8")
    return path
def verify_checksums(directory: Path, names: Sequence[str]) -> None:
    path = directory / SUMS_NAME
    _require(path.is_file() and not path.is_symlink(), f"checksum file is missing or not a regular file: {path}")
    try: lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc: raise ReleaseError(f"cannot read checksum file {path}: {exc}") from exc
    parsed: dict[str, str] = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([^/\\\s]+)", line)
        _require(match is not None, f"malformed checksum line: {line!r}")
        digest, name = match.groups(); _require(name not in parsed, f"duplicate checksum entry: {name}")
        parsed[name] = digest
    _require(set(parsed) == set(names), f"checksum entries {sorted(parsed)} != {sorted(names)}")
    for name, digest in parsed.items():
        target = directory / name
        _require(target.is_file() and not target.is_symlink(), f"release asset is missing or not a regular file: {target}")
        actual = sha256_file(target); _require(actual == digest, f"SHA-256 mismatch for {name}: {actual} != {digest}")
def prepare(package: Path, pyproject: Path, tag: str, out: Path) -> tuple[Path, Path, str, str, int, str]:
    manifest, version, digest, size = read_package(package, pyproject, tag)
    _require(not out.is_symlink() and (not out.exists() or out.is_dir()), f"output root must be a real directory: {out}")
    name, owned = archive_name(version), {archive_name(version), SUMS_NAME}
    existing = sorted(out.iterdir()) if out.exists() else []
    extra = [path.name for path in existing if path.name not in owned]
    _require(not extra, f"output root holds entries release_assets does not own: {extra}")
    for path in existing:
        _require(path.is_file() and not path.is_symlink(), f"output entry must be a regular file: {path}")
    out.mkdir(parents=True, exist_ok=True); staging = Path(tempfile.mkdtemp(prefix=f".{MOD_ID}.assets-", dir=out))
    try:
        archive = staging / name
        write_archive(package, archive)
        _require(verify_archive(archive, version) == (manifest, digest, size), "archive contents do not match the built package")
        write_checksums(staging, [name]); verify_checksums(staging, [name])
        for filename in (name, SUMS_NAME): os.replace(staging / filename, out / filename)
    finally:
        if staging.exists() and not staging.is_symlink(): shutil.rmtree(staging, ignore_errors=True)
    archive = out / name
    return archive, out / SUMS_NAME, version, digest, size, sha256_file(archive)
def verify(assets: Path, pyproject: Path, tag: str) -> tuple[Path, Path, str, str, int, str]:
    version = tag_version(tag); project_version = pyproject_version(pyproject)
    _require(project_version == version, f"tag {tag!r} does not match pyproject version {project_version!r}")
    _require(assets.is_dir() and not assets.is_symlink(), f"assets root is not a real directory: {assets}")
    name = archive_name(version); expected = sorted((name, SUMS_NAME))
    entries = sorted(path.name for path in assets.iterdir())
    _require(entries == expected, f"assets must hold exactly {expected}, got {entries}")
    for path in assets.iterdir():
        _require(path.is_file() and not path.is_symlink(), f"release asset must be a regular file: {path}")
    archive = assets / name
    verify_checksums(assets, [name])
    manifest, digest, size = verify_archive(archive, version)
    _require(manifest.get("version") == project_version, "archive manifest version mismatch")
    return archive, assets / SUMS_NAME, version, digest, size, sha256_file(archive)
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="release_assets", description="Prepare and verify wake-worker release assets.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--pyproject", type=Path, required=True); command.add_argument("--tag", required=True)
        if name == "prepare":
            command.add_argument("--package", type=Path, required=True); command.add_argument("--out", type=Path, required=True)
        else:
            command.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.package, args.pyproject, args.tag, args.out) if args.command == "prepare" else verify(args.assets, args.pyproject, args.tag)
    except (ReleaseError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr); return 1
    archive, checksums, version, digest, size, archive_digest = result
    print(f"version: {version}\narchive: {archive.resolve()}\nchecksums: {checksums.resolve()}\n"
          f"archive-sha256: {archive_digest}\nworker-sha256: {digest}\nworker-size: {size} bytes")
    return 0
if __name__ == "__main__": raise SystemExit(main())
