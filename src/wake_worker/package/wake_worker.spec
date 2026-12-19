"""Reproducible onefile spec for the wake-worker release binary (Linux x86_64)."""
import importlib.util, json, os, pathlib, re, sysconfig
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
ROOT = pathlib.Path(os.environ["WAKE_RELEASE_ROOT"])
ENTRY = pathlib.Path(os.environ["WAKE_RELEASE_ENTRY"])
NAME = os.environ.get("WAKE_RELEASE_NAME", "wake-worker")
PROVENANCE = pathlib.Path(os.environ["WAKE_RELEASE_PROVENANCE"])
PYTHON_LIBDIR, PYTHON_LIBNAME = sysconfig.get_config_var("LIBDIR"), sysconfig.get_config_var("INSTSONAME")
if not PYTHON_LIBDIR or not PYTHON_LIBNAME:
    raise SystemExit("[wake-release-spec] cannot identify selected interpreter libpython")
PYTHON_LIB = (pathlib.Path(PYTHON_LIBDIR) / PYTHON_LIBNAME).resolve()
datas = collect_data_files("faster_whisper", includes=["assets/*.onnx"])
datas += collect_data_files("sentencepiece", includes=["package_data/*.bin"])
binaries = collect_dynamic_libs("sherpa_onnx") + collect_dynamic_libs("onnxruntime")
site_packages = pathlib.Path(importlib.util.find_spec("ctranslate2").origin).parent.parent
for libs_name in ("sherpa_onnx.libs", "ctranslate2.libs", "numpy.libs", "av.libs"):
    libs_dir = site_packages / libs_name
    if not libs_dir.is_dir():
        raise SystemExit(f"[wake-release-spec] missing library directory: {libs_dir}")
    binaries += [(str(source), libs_name) for source in sorted(libs_dir.glob("*.so*"))
                 if source.is_file() and not source.is_symlink()]
hiddenimports = ["sounddevice", "_sounddevice", "_cffi_backend", "ctranslate2", "ctranslate2._ext",
                 "sherpa_onnx", "sherpa_onnx.lib._sherpa_onnx", "faster_whisper",
                 "faster_whisper.vad", "onnxruntime", "sentencepiece"]
excludes = ["nvidia", "torch", "triton", "cupy", "pycuda", "scipy", "pandas", "matplotlib",
            "PIL", "tkinter", "IPython", "pytest", "setuptools", "pkg_resources", "wheel", "pip",
            "ctranslate2.converters", "ctranslate2.specs", "onnxruntime.transformers",
            "onnxruntime.quantization", "onnxruntime.tools"]
a = Analysis([str(ENTRY)], pathex=[str(ROOT / "src")], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, hookspath=[], hooksconfig={}, runtime_hooks=[],
             excludes=excludes, noarchive=False, optimize=0)
# The sounddevice hook collects host PortAudio; rely on system PortAudio instead.
portaudio_re = re.compile(r"(^|/)libportaudio[^/]*\.so", re.IGNORECASE)
before_bin = len(a.binaries)
a.binaries = [entry for entry in a.binaries if not portaudio_re.search(entry[0])]
a.datas = [entry for entry in a.datas if not portaudio_re.search(entry[0])]
a.datas = [entry for entry in a.datas if not entry[0].endswith(".dist-info/RECORD")]
removed_portaudio = before_bin - len(a.binaries)
def host_system_library(source_path):
    path = pathlib.Path(source_path)
    return path.is_absolute() and path.resolve() != PYTHON_LIB and str(path).startswith(("/usr/lib/", "/usr/lib64/", "/lib/", "/lib64/"))
removed_host_system = sorted(entry[0] for entry in a.binaries if host_system_library(entry[1]))
a.binaries = [entry for entry in a.binaries if not host_system_library(entry[1])]
if not any(pathlib.Path(e[1]).is_absolute() and pathlib.Path(e[1]).resolve() == PYTHON_LIB for e in a.binaries):
    raise SystemExit(f"[wake-release-spec] required interpreter libpython missing: {PYTHON_LIB}")
print(f"[wake-release-spec] removed {removed_portaudio} PortAudio and "
      f"{len(removed_host_system)} host system libraries: {removed_host_system}")
cuda_re = re.compile(r"(^|/)(lib)?(cublas|cublaslt|cudart|cudnn|cufft|cusparse|curand|cusolver|nvrtc|nccl|nvjitlink|nvidia)[^/]*\.so", re.IGNORECASE)
cuda_entries = [entry[0] for entry in a.binaries + a.datas if cuda_re.search(entry[0])]
if cuda_entries:
    raise SystemExit(f"[wake-release-spec] refusing CUDA/NVIDIA payload: {cuda_entries}")
PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
PROVENANCE.write_text(json.dumps({
    "binaries": [{"dest": e[0], "source": str(e[1])} for e in a.binaries],
    "datas": [{"dest": e[0], "source": str(e[1])} for e in a.datas]}, indent=2) + "\n", encoding="utf-8")
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name=NAME, debug=False,
          bootloader_ignore_signals=False, strip=False, upx=False, upx_exclude=[],
          runtime_tmpdir=None, console=True, disable_windowed_traceback=False,
          argv_emulation=False, target_arch=None, codesign_identity=None,
          entitlements_file=None, exclude_binaries=False)
