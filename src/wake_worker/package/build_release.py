"""Build the reproducible Linux x86_64 release package (mod.json + wake-worker)."""
from __future__ import annotations

import argparse, hashlib, json, os, platform, re, shutil, struct, subprocess, sys, tempfile, uuid
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve()
PACKAGE_SOURCE, PROJECT_ROOT = HERE.parent, HERE.parents[3]
TEMPLATE, SPEC, REQUIREMENTS = (PACKAGE_SOURCE / "manifest.template.json",
    PACKAGE_SOURCE / "wake_worker.spec", PACKAGE_SOURCE / "release-build-requirements.txt")
CACHE_DIR_NAME = ".build-cache"
MOD_ID, MAIN_MANIFEST, ARTIFACT = "utsuwa.wake", "mod.json", "wake-worker"
MAX_BYTES, SOURCE_DATE_EPOCH, ARCH = 256 * 1024 * 1024, "1797567350", "x86_64"
MAX_GLIBC = (2, 28)
ARCHIVE_MAGIC = b"MEI\014\013\012\013\016"
COOKIE, TOC_ENTRY = struct.Struct("!8sIIII64s"), struct.Struct("!IIIIBc")
CUDA_RE = re.compile(r"(^|/)(lib)?(cublas|cublaslt|cudart|cudnn|cufft|cusparse|curand|cusolver|nvrtc|nccl|nvjitlink|nvidia)[^/]*\.so", re.IGNORECASE)
PORTAUDIO_RE = re.compile(r"(^|/)libportaudio[^/]*\.so", re.IGNORECASE)
MODEL_BASENAMES = frozenset({"model.bin", "tokens.txt", "bpe.model", "vocabulary.txt"})
ALLOWED_ONNX = "faster_whisper/assets/silero_vad_v6.onnx"
HOST_SYSTEM_LIBS = frozenset({"libstdc++.so.6", "libgcc_s.so.1", "libmvec.so.1", "libz.so.1",
                               "libasound.so.2", "libjack.so.0", "libdb-5.3.so"})
HOST_LIB_ROOTS = ("/usr/lib/", "/usr/lib64/", "/lib/", "/lib64/")
ENTRY_SOURCE = "from wake_worker.__main__ import main\n\nif __name__ == '__main__':\n    raise SystemExit(main())\n"
class BuildError(RuntimeError):
    """The release package cannot be built or verified."""
def _fail_if(condition: bool, message: str) -> None:
    if condition:
        raise BuildError(message)
CACHE_ROOT = Path(os.environ.get("WAKE_CACHE_ROOT") or PROJECT_ROOT / CACHE_DIR_NAME / "wake").expanduser()
DEFAULT_OUT = CACHE_ROOT / "release"
def check_cache_path(value: str | Path, label: str) -> Path:
    resolved = Path(value).expanduser().resolve()
    _fail_if(CACHE_DIR_NAME not in resolved.parts, f"refusing {label} outside {CACHE_DIR_NAME}/: {resolved}")
    return resolved
def host_platform() -> None:
    system, machine = platform.system(), platform.machine()
    _fail_if(system != "Linux", f"release package supports Linux only, not {system!r}")
    _fail_if(machine != ARCH, f"release package supports Linux/{ARCH} only, not {machine!r}")
def _read_inventory(artifact: Path) -> list[str]:
    with artifact.open("rb") as handle:
        end, cookie_offset = artifact.stat().st_size, -1
        while end >= len(ARCHIVE_MAGIC):
            start = max(0, end - 8192)
            handle.seek(start)
            found = handle.read(end - start).rfind(ARCHIVE_MAGIC)
            if found >= 0:
                cookie_offset = start + found
                break
            if start == 0:
                break
            end = start + len(ARCHIVE_MAGIC) - 1
        _fail_if(cookie_offset < 0, "artifact is not a PyInstaller onefile archive: cookie missing")
        handle.seek(cookie_offset)
        cookie = handle.read(COOKIE.size)
        _fail_if(len(cookie) != COOKIE.size, "truncated PyInstaller archive cookie")
        magic, archive_len, toc_offset, toc_len, _pyvers, pylib = COOKIE.unpack(cookie)
        start = cookie_offset + COOKIE.size - archive_len
        _fail_if(magic != ARCHIVE_MAGIC or not pylib or archive_len < COOKIE.size
                 or start < 0 or toc_offset + toc_len > archive_len, "invalid PyInstaller archive cookie")
        handle.seek(start + toc_offset)
        toc = handle.read(toc_len)
    _fail_if(len(toc) != toc_len, "truncated PyInstaller archive TOC")
    names, position = [], 0
    while position < len(toc):
        _fail_if(position + TOC_ENTRY.size > len(toc), "truncated PyInstaller archive TOC entry")
        entry_len, *_rest = TOC_ENTRY.unpack_from(toc, position)
        _fail_if(entry_len < TOC_ENTRY.size or position + entry_len > len(toc),
                 "invalid PyInstaller archive TOC entry length")
        name = toc[position + TOC_ENTRY.size:position + entry_len].split(b"\0", 1)[0].decode("utf-8")
        _fail_if(not name or name.startswith("/") or ".." in Path(name).parts, f"unsafe archive entry name: {name!r}")
        names.append(name)
        position += entry_len
    _fail_if(not names, "PyInstaller archive TOC is empty")
    return names
def verify_artifact(artifact: Path, provenance: Path) -> tuple[int, str]:
    _fail_if(artifact.is_symlink() or not artifact.is_file(),
             f"artifact is a symlink or not a regular file: {artifact}")
    size = artifact.stat().st_size
    _fail_if(size > MAX_BYTES, f"artifact is {size} bytes; limit is {MAX_BYTES} bytes (256 MiB)")
    with artifact.open("rb") as handle:
        header = handle.read(20)
    _fail_if(len(header) < 20 or header[:4] != b"\x7fELF" or header[4] != 2
             or header[5] != 1 or struct.unpack_from("<H", header, 18)[0] != 62,
             "artifact is not a little-endian ELF64 x86_64 executable")
    names = _read_inventory(artifact)
    _fail_if(not any(n.startswith("libpython") and ".so" in n for n in names), "required interpreter libpython missing from archive")
    checks = (
        ("forbidden CUDA/NVIDIA payload in archive", lambda n: CUDA_RE.search(n) or "nvidia/" in n.lower()
         or n.lower().startswith("nvidia") or "/nvidia-" in n.lower()),
        ("forbidden PortAudio library in archive", lambda n: PORTAUDIO_RE.search(n)),
        ("forbidden model payload in archive", lambda n: Path(n).name in MODEL_BASENAMES
         or "/models/" in f"/{n}/" or Path(n).name.startswith(("encoder-", "decoder-", "joiner-"))
         or (n.lower().endswith(".onnx") and n != ALLOWED_ONNX)),
        ("host system library bundled in archive", lambda n: Path(n).name in HOST_SYSTEM_LIBS),
    )
    for label, predicate in checks:
        bad = sorted(name for name in names if predicate(name))
        _fail_if(bool(bad), f"{label}: {bad}")
    document = None
    try:
        document = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(f"cannot read build provenance {provenance}: {exc}") from exc
    for group in ("binaries", "datas"):
        rows = document.get(group) if isinstance(document, dict) else None
        _fail_if(not isinstance(rows, list), "invalid build provenance document")
        for row in rows:
            source = row.get("source") if isinstance(row, dict) else None
            _fail_if(not isinstance(source, str) or not source, f"invalid build provenance row: {row!r}")
            name = Path(source).name
            is_python = name.startswith(f"libpython{sys.version_info.major}.{sys.version_info.minor}.so")
            _fail_if((source.startswith(HOST_LIB_ROOTS) and not is_python) or name in HOST_SYSTEM_LIBS
                     or PORTAUDIO_RE.search(name), f"host system library source in provenance: {source}")
    with artifact.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return size, digest
def _glibc_ok(elf: Path, readelf: str) -> None:
    try:
        run = subprocess.run([readelf, "--version-info", "--wide", str(elf)], capture_output=True, text=True,
                             env={"LC_ALL": "C"}, check=False)
    except FileNotFoundError as exc:
        raise BuildError(f"readelf is not available to verify the glibc 2.28 floor: {readelf}") from exc
    block = re.search(r"Version needs section(.*?)(?=Version (?:definition|symbols) section|\Z)", run.stdout, re.S)
    versions = [tuple(map(int, v.split("."))) for v in re.findall(r"Name:\s+GLIBC_([0-9]+(?:\.[0-9]+)*)", block.group(1))] if block else []
    _fail_if(run.returncode != 0 or not versions, f"unknown glibc analysis for {elf}: {run.stderr.strip()}")
    _fail_if(max(versions) > MAX_GLIBC, f"glibc requirement > 2.28 in {elf}: {max(versions)}")
def _verify_glibc(artifact: Path, provenance: Path, readelf: str) -> None:
    document = json.loads(provenance.read_text(encoding="utf-8"))
    targets = [artifact]
    for row in document.get("binaries", []):
        path = Path(row.get("source", "")) if isinstance(row, dict) else None
        if path is not None and path.is_absolute() and path.is_file():
            with path.open("rb") as handle:
                if handle.read(4) == b"\x7fELF":
                    targets.append(path)
    for target in targets:
        _glibc_ok(target, readelf)
def _smoke_boot(executable: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="wake-release-smoke-") as directory:
        try:
            run = subprocess.run([str(executable)], cwd=directory,
                                 env={"TMPDIR": str(Path(directory).resolve())},
                                 stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)
        except subprocess.TimeoutExpired as exc:
            raise BuildError(f"smoke boot timed out after 30s: {executable}") from exc
        except FileNotFoundError as exc:
            raise BuildError(f"smoke boot executable not found: {executable}") from exc
    stderr = run.stderr.decode("utf-8", errors="replace").strip()
    _fail_if(run.returncode != 4,
             f"smoke boot must exit 4 without models, got {run.returncode}: {stderr}")
    _fail_if(run.stdout != b"", f"smoke boot must write no stdout, got {run.stdout!r}")
    expected = b"engine configuration failed: whisper-small model is not usable"
    _fail_if(expected not in run.stderr or b"Traceback" in run.stderr,
             f"smoke boot missing expected diagnostic: {stderr}")
def build_manifest(digest: str) -> dict:
    manifest = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    manifest["entry"] = ARTIFACT
    manifest["platforms"] = [{"os": "linux", "arch": ARCH, "digest": digest}]
    return manifest
def _publish(staging: Path, package: Path) -> None:
    root = package.parent
    _fail_if(package.is_symlink(), f"{package} is a symlink; refusing to publish through it")
    previous: Path | None = None
    if package.exists():
        _fail_if(not package.is_dir(), f"{package} is not a real directory")
        unowned = [p.name for p in sorted(package.iterdir())
                   if p.name not in (MAIN_MANIFEST, ARTIFACT) or p.is_symlink() or not p.is_file()]
        _fail_if(bool(unowned), f"{package} holds entries this build does not own: {unowned}; move them out first")
        previous = root / f".{MOD_ID}.old-{uuid.uuid4().hex[:12]}"
        os.replace(package, previous)
    try:
        os.replace(staging, package)
    except BaseException:
        if previous is not None:
            os.replace(previous, package)
        raise
    if previous is not None:
        shutil.rmtree(previous)
def package_artifact(artifact: Path, provenance: Path, out_root: str | Path,
                     *, verify_boot: bool = False) -> tuple[Path, str, int]:
    root = check_cache_path(out_root, "an output root")
    size, digest = verify_artifact(artifact, provenance)
    package = root / MOD_ID
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{MOD_ID}.staging-", dir=root))
    try:
        os.chmod(staging, 0o700)
        with (staging / ARTIFACT).open("xb") as destination, artifact.open("rb") as source:
            shutil.copyfileobj(source, destination)
        os.chmod(staging / ARTIFACT, 0o755)
        with (staging / MAIN_MANIFEST).open("xb") as handle:
            handle.write((json.dumps(build_manifest(digest), indent=2) + "\n").encode("utf-8"))
        os.chmod(staging / MAIN_MANIFEST, 0o600)
        if verify_boot:
            _smoke_boot(staging / ARTIFACT)
        _publish(staging, package)
    finally:
        if staging.exists() and not staging.is_symlink():
            shutil.rmtree(staging, ignore_errors=True)
    return package, digest, size
def _run(command: Sequence[str], env: Mapping[str, str]) -> None:
    try:
        subprocess.run(list(command), cwd=str(PROJECT_ROOT), env=dict(env), check=True)
    except subprocess.CalledProcessError as exc:
        raise BuildError(f"command failed ({exc.returncode}): {' '.join(command)}") from exc
def _build_and_package(out_root: str | Path) -> tuple[Path, str, int]:
    uv = shutil.which("uv")
    _fail_if(uv is None, "uv is required to build the release package")
    python = Path(sys.executable).resolve()
    _fail_if(not python.is_file(), f"base Python interpreter is missing: {python}")
    cache = check_cache_path(CACHE_ROOT, "a cache root")
    cache.mkdir(parents=True, exist_ok=True)
    readelf = shutil.which("readelf")
    _fail_if(readelf is None, "readelf is required to verify the glibc 2.28 floor")
    with tempfile.TemporaryDirectory(prefix="wake-release-", dir=cache) as directory:
        work = Path(directory)
        home, tmp = work / "home", work / "tmp"
        for path in (home, tmp, work / "dist", work / "build"):
            path.mkdir()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home), "TMPDIR": str(tmp),
            "UV_CACHE_DIR": str(cache / "uv-cache"),
            "UV_PROJECT_ENVIRONMENT": str(work / "venv"),
            "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH, "PYTHONHASHSEED": "0",
        }
        _run([uv, "venv", "--clear", "--python", str(python), str(work / "venv")], env)
        _run([uv, "sync", "--frozen", "--no-dev", "--project", str(PROJECT_ROOT)], env)
        _run([uv, "pip", "install", "--python", str(work / "venv/bin/python"), "-r", str(REQUIREMENTS)], env)
        entry, provenance = work / "entry.py", work / "provenance.json"
        entry.write_text(ENTRY_SOURCE, encoding="utf-8")
        env.update({"WAKE_RELEASE_ROOT": str(PROJECT_ROOT), "WAKE_RELEASE_ENTRY": str(entry),
                    "WAKE_RELEASE_PROVENANCE": str(provenance), "WAKE_RELEASE_NAME": ARTIFACT})
        _run([str(work / "venv/bin/python"), "-m", "PyInstaller", "--noconfirm", "--clean",
              "--log-level=INFO", "--distpath", str(work / "dist"), "--workpath", str(work / "build"),
              str(SPEC)], env)
        artifact = work / "dist" / ARTIFACT
        _verify_glibc(artifact, provenance, readelf)
        return package_artifact(artifact, provenance, out_root, verify_boot=True)
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="build_release",
                                     description="Build the reproducible Linux x86_64 wake-worker release package.")
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help=f"output root, must live under {CACHE_DIR_NAME}/ (default: %(default)s)")
    parser.add_argument("--artifact", type=Path, help="verify and package an existing onefile artifact")
    parser.add_argument("--provenance", type=Path,
                        help="provenance JSON for source-path checks (not bound to the artifact)")
    args = parser.parse_args(argv)
    try:
        host_platform()
        if args.artifact is not None:
            _fail_if(args.provenance is None, "--artifact requires --provenance")
            package, digest, size = package_artifact(args.artifact, args.provenance, args.out)
        else:
            _fail_if(args.provenance is not None, "--provenance requires --artifact")
            package, digest, size = _build_and_package(args.out)
    except (BuildError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"package: {package}\nmanifest: {package / MAIN_MANIFEST}\nentry: {package / ARTIFACT}")
    print(f"digest: {digest}\nsize: {size} bytes ({size / (1024 * 1024):.2f} MiB)")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
