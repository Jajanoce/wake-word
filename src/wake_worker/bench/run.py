"""D-W2 measurement runner: one engine configuration per invocation (S5/T6).

`--engine` selects the configuration the legacy lab compared: the streaming KWS
spotter on CPU, Whisper base and small on CPU `int8`, and the same two on CUDA
`float16`. An explicit device never falls back, so a configuration that cannot
start is recorded with its exact error instead of silently measuring CPU again.

Two measurement modes: ENGINE feeds the isolated clip to the detector alone
(inference latency, model load, first call, real-time factor), PIPELINE streams
the same clip in 512-sample blocks through the real
`VadListener(VadSegmenter(SileroVad()), detector)` and reports the detection and
the audio-time delay from the end of the phrase to the end of the block that
produced it. `Detection.latency_ms` is deliberately unused: through the listener
it starts at the segment's pre-roll, so it is an upper bound, not engine latency.

Resources come from `/proc/self/status` (`VmHWM`), `time.process_time()` and a
read-only `nvidia-smi` query. Latency and CPU readings are single facts about
this machine, not a portable guarantee.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Final, Sequence

import numpy as np

from .. import models
from ..core import SegmenterConfig, SileroVad, VadSegmenter
from ..detectors import Detector, KwsDetector, WhisperDetector
from ..detectors.kws import DEFAULT_KEYWORD, LEGACY_KEYWORD
from ..listener import Listener, VadListener
from ..sources import BLOCK_SAMPLES, SAMPLE_RATE
from . import corpus, metrics

BLOCK_S: Final = BLOCK_SAMPLES / SAMPLE_RATE
LEGACY_OBSERVED_KEYWORD: Final = "▁m á qui se @Makise"
"""The spelling the legacy DIAGNOSIS observed on human audio (L8)."""
KWS_THRESHOLDS: Final = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
CONFIDENCE_THRESHOLDS: Final = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8)
WHISPER_SPECS: Final = {"base": models.WHISPER_BASE, "small": models.WHISPER_SMALL}


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """One measured configuration: what loads and on which device."""

    name: str
    kind: str  # kws | whisper
    device: str
    compute_type: str | None = None
    whisper_model: str | None = None


CONFIGS: Final = {
    config.name: config
    for config in (
        EngineConfig("kws", "kws", "cpu"),
        EngineConfig("whisper-base-cpu", "whisper", "cpu", "int8", "base"),
        EngineConfig("whisper-small-cpu", "whisper", "cpu", "int8", "small"),
        EngineConfig("whisper-base-cuda", "whisper", "cuda", "float16", "base"),
        EngineConfig("whisper-small-cuda", "whisper", "cuda", "float16", "small"),
    )
}


# --- resources ------------------------------------------------------------


def peak_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        return None
    return None


def gpu_memory_mb() -> float | None:
    """GPU memory in use, read-only via `nvidia-smi`; None without an NVIDIA GPU."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed vendor query, no shell
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        return float(done.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _memory_total_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return float(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        return None
    return None


def _package_versions() -> dict:
    versions = {}
    for module in ("numpy", "ctranslate2", "sherpa_onnx", "faster_whisper", "onnxruntime"):
        try:
            versions[module] = importlib.import_module(module).__version__
        except Exception:  # noqa: BLE001 - a probe must never fail the bench
            versions[module] = None
    return versions


def hardware() -> dict:
    """What the numbers belong to: this machine, not a portable claim."""
    gpu = None
    try:
        done = subprocess.run(  # noqa: S603 - fixed vendor query, no shell
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        gpu = done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_total_mb": _memory_total_mb(),
        "gpu": gpu,
        "packages": _package_versions(),
    }


def _snapshot() -> dict:
    return {"cpu_s": time.process_time(), "perf_s": time.perf_counter()}


def _phase(before: dict, audio_s: float) -> dict:
    cpu_s = time.process_time() - before["cpu_s"]
    return {
        "audio_s": audio_s,
        "cpu_s": cpu_s,
        "wall_s": time.perf_counter() - before["perf_s"],
        "cpu_s_per_audio_s": cpu_s / audio_s if audio_s else None,
        "peak_rss_mb": peak_rss_mb(),
    }


# --- the two measurement modes -------------------------------------------


def build_detector(config: EngineConfig) -> Detector:
    """Load exactly the requested engine; an explicit CUDA device never falls back."""
    if config.kind == "kws":
        return KwsDetector(models.ensure(models.KWS))
    spec = WHISPER_SPECS[str(config.whisper_model)]
    return WhisperDetector(
        models.ensure(spec), device=config.device, compute_type=config.compute_type
    )


def _block(audio: np.ndarray, index: int) -> np.ndarray:
    chunk = audio[index : index + BLOCK_SAMPLES]
    if chunk.size == BLOCK_SAMPLES:
        return chunk
    padded = np.zeros(BLOCK_SAMPLES, dtype=np.float32)
    padded[: chunk.size] = chunk
    return padded


def engine_pass(
    detector: Detector, items: Sequence[tuple[corpus.Clip, np.ndarray]]
) -> list[dict]:
    """Inference latency of the detector alone, one isolated clip per call."""
    rows = []
    for clip, audio in items:
        began = time.perf_counter()
        detection = detector.detect(np.asarray(audio, dtype=np.float32), started_at=began)
        latency_ms = (time.perf_counter() - began) * 1000.0
        detector.reset()
        rows.append(
            {
                "id": clip.id,
                "label": clip.label,
                "condition": clip.condition,
                "hit": detection is not None,
                "latency_ms": latency_ms,
                "audio_s": audio.size / SAMPLE_RATE,
                "confidence": detection.confidence if detection else None,
            }
        )
    return rows


def pipeline_pass(
    listener: Listener,
    items: Sequence[tuple[corpus.Clip, np.ndarray]],
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> list[dict]:
    """Stream each clip in 32 ms blocks; delay is audio time, not wall time.

    A detection that comes back from the block covering audio time `t` is
    attributed to the end of that block, so the reported delay is
    `end_of_block - (lead silence + speech)`: the algorithmic cost of the VAD
    segmenter (silence confirmation plus post-roll) plus this engine's inference.
    Like `audio_s`, the row carries seconds; `metrics.delay_summary` renders ms.
    `feed_s` is the wall time of the `feed` call that returned the detection, so
    `latency_s` is that hit's end-to-end latency: audio-time delay plus the work
    that block triggered. Percentiles over `latency_s` are therefore per hit and
    are never a sum of two percentiles from different populations.
    """
    rows = []
    for clip, audio in items:
        listener.reset()
        detection = None
        fired_at = None
        feed_s = None
        detections = 0
        for index in range(0, audio.size, BLOCK_SAMPLES):
            now = (index // BLOCK_SAMPLES + 1) * BLOCK_S
            began = clock()
            found = listener.feed(_block(audio, index), now=now)
            elapsed = clock() - began
            if found is not None:
                detections += 1
                if fired_at is None:
                    detection, fired_at, feed_s = found, now, elapsed
        delay_s = None if fired_at is None else fired_at - clip.speech_end_s
        rows.append(
            {
                "id": clip.id,
                "label": clip.label,
                "condition": clip.condition,
                "hit": fired_at is not None,
                "delay_s": delay_s,
                "feed_s": feed_s,
                "latency_s": None if delay_s is None else delay_s + feed_s,
                "detections": detections,
                "audio_s": audio.size / SAMPLE_RATE,
                "confidence": detection.confidence if detection else None,
            }
        )
    return rows


def stream_pass(listener: Listener, audio: np.ndarray) -> int:
    """Feed one long stream through the pipeline and count its detections."""
    listener.reset()
    detections = 0
    for index in range(0, audio.size, BLOCK_SAMPLES):
        now = (index // BLOCK_SAMPLES + 1) * BLOCK_S
        if listener.feed(_block(audio, index), now=now) is not None:
            detections += 1
    return detections


def kws_sweep(items: Sequence[tuple[corpus.Clip, np.ndarray]]) -> list[dict]:
    """TPR and false positives per keyword line and per threshold."""
    rows = []
    for keyword in (DEFAULT_KEYWORD, LEGACY_KEYWORD, LEGACY_OBSERVED_KEYWORD):
        for threshold in KWS_THRESHOLDS:
            detector = KwsDetector(
                models.ensure(models.KWS), threshold=threshold, keyword=keyword
            )
            summary = metrics.summarize(engine_pass(detector, items))
            positive = summary.get("positive", {})
            rows.append(
                {
                    "keyword": keyword,
                    "threshold": threshold,
                    "positive_n": positive.get("n", 0),
                    "positive_hits": positive.get("hits", 0),
                    "tpr": positive.get("rate"),
                    "negative_n": summary.get("negative", {}).get("n", 0),
                    "negative_hits": summary.get("negative", {}).get("hits", 0),
                    "noise_n": summary.get("noise", {}).get("n", 0),
                    "noise_hits": summary.get("noise", {}).get("hits", 0),
                }
            )
    return rows


def _pipeline_block(listener: Listener, items: Sequence[tuple[corpus.Clip, np.ndarray]]) -> dict:
    """The pipeline phase: detections, audio-time delay and per-hit end-to-end latency."""
    before = _snapshot()
    rows = pipeline_pass(listener, items)
    return {
        **_phase(before, sum(row["audio_s"] for row in rows)),
        "clips": len(rows),
        "delay_ms": metrics.delay_summary(
            row["delay_s"] for row in rows if row["delay_s"] is not None
        ),
        "latency_ms": metrics.delay_summary(
            row["latency_s"] for row in rows if row["latency_s"] is not None
        ),
        "summary": metrics.summarize(rows),
        "rows": rows,
    }


def _corpus_items(corpus_dir: Path) -> list[tuple[corpus.Clip, np.ndarray]]:
    clips, _, _ = corpus.load(corpus_dir)
    return [(clip, corpus.array(corpus_dir, f"clips/{clip.id}.npy")) for clip in clips]


def measure_pipeline(
    config: EngineConfig, corpus_dir: Path, previous: dict, *, pipeline_every: int = 2
) -> dict:
    """Re-measure only the pipeline phase, keeping the stored engine/stream/sweep data."""
    items = _corpus_items(corpus_dir)
    detector = build_detector(config)
    listener = VadListener(VadSegmenter(SileroVad(), SegmenterConfig()), detector)
    result = dict(previous)
    result["pipeline"] = _pipeline_block(
        listener, items[:: max(1, pipeline_every)]
    )
    return result


# --- one configuration ----------------------------------------------------


def measure(
    config: EngineConfig,
    corpus_dir: Path,
    *,
    pipeline_every: int = 2,
    limit: int | None = None,
    streams: bool = True,
    sweep: bool = True,
) -> dict:
    """Measure one configuration over the cached corpus; returns its raw record."""
    clips, stream_defs, manifest = corpus.load(corpus_dir)
    if limit:
        clips = clips[:limit]
    items = [(clip, corpus.array(corpus_dir, f"clips/{clip.id}.npy")) for clip in clips]
    result = {
        "config": asdict(config),
        "corpus": {
            "dir": str(corpus_dir),
            "seed": manifest["seed"],
            "voice": manifest["voice"],
            "counts": manifest["counts"],
            "streams": [stream.id for stream in stream_defs],
        },
        "hardware": hardware(),
    }

    gpu_before = gpu_memory_mb()
    began = time.perf_counter()
    detector = build_detector(config)
    result["load_ms"] = (time.perf_counter() - began) * 1000.0
    result["gpu_before_mb"] = gpu_before
    result["gpu_after_load_mb"] = gpu_memory_mb()

    before = _snapshot()
    engine_rows = engine_pass(detector, items)
    engine_audio_s = sum(row["audio_s"] for row in engine_rows)
    result["engine"] = {
        **_phase(before, engine_audio_s),
        "clips": len(engine_rows),
        "first_call_ms": engine_rows[0]["latency_ms"] if engine_rows else None,
        "latency_ms": metrics.latency_summary(row["latency_ms"] for row in engine_rows),
        "rtf": (
            sum(row["latency_ms"] for row in engine_rows) / 1000.0 / engine_audio_s
            if engine_audio_s
            else None
        ),
        "gpu_used_mb": (
            None
            if result["gpu_after_load_mb"] is None or gpu_before is None
            else result["gpu_after_load_mb"] - gpu_before
        ),
        "summary": metrics.summarize(engine_rows),
        "rows": engine_rows,
    }

    listener = VadListener(VadSegmenter(SileroVad(), SegmenterConfig()), detector)
    result["pipeline"] = _pipeline_block(listener, items[:: max(1, pipeline_every)])

    if streams:
        measured = {}
        for stream in stream_defs:
            audio = corpus.array(corpus_dir, f"streams/{stream.id}.npy")
            seconds = audio.size / SAMPLE_RATE
            before = _snapshot()
            count = stream_pass(listener, audio)
            measured[stream.id] = {
                "label": stream.label,
                "audio_s": seconds,
                "detections": count,
                "per_hour": metrics.per_hour(count, seconds),
                "upper_95_per_hour": metrics.upper_95_per_hour(seconds),
                **_phase(before, seconds),
            }
        result["streams"] = measured

    if sweep and config.kind == "kws":
        result["keyword_sweep"] = kws_sweep(items)
    elif sweep:
        result["confidence_sweep"] = [
            metrics.sweep_point(engine_rows, threshold)
            for threshold in CONFIDENCE_THRESHOLDS
        ]
    result["peak_rss_mb"] = peak_rss_mb()
    return result


# --- report ---------------------------------------------------------------

HEADER: Final = (
    "| engine | device | load ms | 1st call ms | median ms | p95 ms | RTF | "
    "wake latency median/p95 ms | CPU s/s | RSS MB | GPU MB | TPR | FP neg | "
    "FP noise | FP/h neg (95% ≤) | FP/h noise (95% ≤) |"
)
SEPARATOR: Final = "|" + "---|" * HEADER.count(" | ") + "---|"
COLUMNS: Final = HEADER.count("|") - 1


def _hourly_bound(stream: dict) -> float | None:
    """The count-aware bound, recomputed from the events the stream actually saw."""
    count = stream.get("detections")
    if count is None:
        return None
    return metrics.upper_95_per_hour(int(count), float(stream.get("audio_s") or 0.0))


def _fmt(value, digits: int = 1) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report_markdown(results: Sequence[dict]) -> str:
    """One markdown row per measured configuration; failures are shown, not dropped."""
    lines = [HEADER, SEPARATOR]
    for result in results:
        config = result.get("config", {})
        name = config.get("name", "?")
        device = config.get("device", "?")
        if "error" in result:
            padding = " |" * (COLUMNS - 3)
            lines.append(f"| {name} | {device} | FAILED: {result['error']} |{padding}")
            continue
        engine = result.get("engine", {})
        pipeline = result.get("pipeline", {})
        streams = result.get("streams", {})
        latency = engine.get("latency_ms", {})
        wake_latency = pipeline.get("latency_ms", {})
        engine_summary = engine.get("summary", {})
        pipeline_summary = pipeline.get("summary", {})
        negative = streams.get("negative-speech", {})
        noise = streams.get("noise-mix", {})
        cells = [
            name,
            device,
            _fmt(result.get("load_ms")),
            _fmt(engine.get("first_call_ms")),
            _fmt(latency.get("median"), 2),
            _fmt(latency.get("p95"), 2),
            _fmt(engine.get("rtf"), 4),
            f"{_fmt(wake_latency.get('median_ms'))}/{_fmt(wake_latency.get('p95_ms'))}",
            _fmt(engine.get("cpu_s_per_audio_s"), 3),
            _fmt(engine.get("peak_rss_mb")),
            _fmt(engine.get("gpu_used_mb")),
            f"{_fmt(pipeline_summary.get('positive', {}).get('rate'), 3)} "
            f"(engine {_fmt(engine_summary.get('positive', {}).get('rate'), 3)})",
            f"{pipeline_summary.get('negative', {}).get('hits', 0)}/"
            f"{pipeline_summary.get('negative', {}).get('n', 0)}",
            f"{pipeline_summary.get('noise', {}).get('hits', 0)}/"
            f"{pipeline_summary.get('noise', {}).get('n', 0)}",
            f"{_fmt(negative.get('per_hour'))} (≤{_fmt(_hourly_bound(negative))})",
            f"{_fmt(noise.get('per_hour'))} (≤{_fmt(_hourly_bound(noise))})",
        ]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def write_result(path: Path, result: dict) -> Path:
    corpus.refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


# --- CLI ------------------------------------------------------------------


def resolve_out_dir(value: str | Path) -> Path:
    """Raw results live under the project cache too: never /tmp or the worktree."""
    return corpus.resolve_dir(value)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m wake_worker.bench",
        description="D-W2 engine bench over the synthetic corpus (S5/T6).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    builder = sub.add_parser("corpus", help="generate or reuse the synthetic corpus")
    builder.add_argument("--corpus-dir", default=None)
    builder.add_argument("--stream-seconds", type=float, default=600.0)

    runner = sub.add_parser("run", help="measure one engine configuration")
    runner.add_argument("--engine", required=True, choices=sorted(CONFIGS))
    runner.add_argument("--out", required=True)
    runner.add_argument("--corpus-dir", default=None)
    runner.add_argument("--pipeline-every", type=int, default=2)
    runner.add_argument("--limit", type=int, default=None)
    runner.add_argument("--no-streams", action="store_true")
    runner.add_argument("--no-sweep", action="store_true")
    runner.add_argument(
        "--only",
        choices=("all", "pipeline"),
        default="all",
        help="re-measure only the pipeline phase of an existing result file",
    )

    reporter = sub.add_parser("report", help="render the table for a results directory")
    reporter.add_argument("--runs", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "corpus":
            manifest = corpus.build(
                args.corpus_dir or corpus.default_dir(),
                stream_seconds=args.stream_seconds,
            )
            print(json.dumps(manifest["counts"], sort_keys=True))
            return 0
        if args.command == "report":
            results = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(Path(args.runs).glob("*.json"))
            ]
            if not results:
                print(
                    f"error: no result JSON in {args.runs}; run "
                    "`python -m wake_worker.bench run --engine <name> --out <dir>` first",
                    file=sys.stderr,
                )
                return 2
            print(report_markdown(results), end="")
            return 0

        config = CONFIGS[args.engine]
        out = resolve_out_dir(args.out)
        corpus_dir = (
            corpus.resolve_dir(args.corpus_dir)
            if args.corpus_dir
            else corpus.default_dir()
        )
        if not (corpus_dir / "manifest.json").is_file():
            print(f"generating the corpus in {corpus_dir} ...", file=sys.stderr)
            corpus.build(corpus_dir)
        out.mkdir(parents=True, exist_ok=True)
        if args.only == "pipeline":
            path = out / f"{config.name}.json"
            if not path.is_file():
                print(
                    f"error: {path} does not exist; --only pipeline updates a "
                    "complete measurement instead of clobbering it",
                    file=sys.stderr,
                )
                return 2
            try:
                result = measure_pipeline(
                    config,
                    corpus_dir,
                    json.loads(path.read_text(encoding="utf-8")),
                    pipeline_every=args.pipeline_every,
                )
            except Exception as exc:  # noqa: BLE001 - keep the stored measurement
                print(f"FAILED {config.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1
            write_result(out / f"{config.name}.json", result)
            print(report_markdown([result]), end="")
            return 0
        try:
            result = measure(
                config,
                corpus_dir,
                pipeline_every=args.pipeline_every,
                limit=args.limit,
                streams=not args.no_streams,
                sweep=not args.no_sweep,
            )
        except Exception as exc:  # noqa: BLE001 - record and continue with the rest
            result = {
                "config": asdict(config),
                "error": f"{type(exc).__name__}: {exc}",
            }
            write_result(out / f"{config.name}.json", result)
            print(f"FAILED {config.name}: {result['error']}", file=sys.stderr)
            return 1
        write_result(out / f"{config.name}.json", result)
        print(report_markdown([result]), end="")
        return 0
    except (corpus.BenchPathError, corpus.CorpusIntegrityError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
