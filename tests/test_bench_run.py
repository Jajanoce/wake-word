"""Behavior tests for the D-W2 bench runner and its metric calculators (S5/T6).

Nothing here loads a model or synthesizes speech: the calculators are pure, the
pipeline is driven by a scripted listener, and the CLI is exercised on argument
handling plus the cache-path guard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from wake_worker import models
from wake_worker.bench import corpus, metrics, run
from wake_worker.detectors import Detection

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
"""This test file's own repository root, derived without asking the module."""


# --- percentile and delay -------------------------------------------------


def test_percentile_interpolates_and_rejects_empty_input():
    assert metrics.percentile([1.0, 2.0, 3.0, 4.0], 50.0) == pytest.approx(2.5)
    assert metrics.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == pytest.approx(1.0)
    assert metrics.percentile([1.0, 2.0, 3.0, 4.0], 100.0) == pytest.approx(4.0)
    assert metrics.percentile([5.0], 95.0) == pytest.approx(5.0)
    assert metrics.percentile([], 50.0) is None


def test_delay_summary_reports_milliseconds():
    summary = metrics.delay_summary([0.5, 0.6, 1.0])

    assert summary["n"] == 3
    assert summary["median_ms"] == pytest.approx(600.0)
    assert summary["p95_ms"] >= summary["median_ms"]
    assert metrics.delay_summary([]) == {"n": 0, "median_ms": None, "p95_ms": None}


# --- detection rates ------------------------------------------------------


def rows(*items):
    return [
        {"label": label, "condition": condition, "hit": hit}
        for label, condition, hit in items
    ]


def test_summarize_reports_tpr_fnr_and_false_positives_per_condition():
    summary = metrics.summarize(
        rows(
            ("positive", "clean", True),
            ("positive", "clean", True),
            ("positive", "white20", False),
            ("negative", "clean", False),
            ("negative", "white20", False),
            ("negative", "clean", True),
            ("noise", "white", False),
            ("noise", "silence", True),
        )
    )

    assert (summary["positive"]["n"], summary["positive"]["hits"]) == (3, 2)
    assert summary["positive"]["rate"] == pytest.approx(2 / 3)
    assert summary["positive"]["miss"] == pytest.approx(1 / 3)
    assert (summary["negative"]["n"], summary["negative"]["hits"]) == (3, 1)
    assert summary["negative"]["rate"] == pytest.approx(1 / 3)
    assert summary["noise"] == {"n": 2, "hits": 1, "rate": pytest.approx(0.5)}
    # Every label shares the condition bucket, so "clean" covers the three
    # positives minus one white20 and the three negatives.
    assert (summary["by_condition"]["clean"]["n"], summary["by_condition"]["clean"]["hits"]) == (4, 3)
    assert summary["by_condition"]["clean"]["rate"] == pytest.approx(0.75)
    assert summary["by_condition"]["white20"]["hits"] == 0


def test_hourly_rate_and_the_zero_event_upper_bound():
    assert metrics.per_hour(0, 600.0) == 0.0
    assert metrics.per_hour(3, 600.0) == pytest.approx(18.0)
    # Ten minutes of evidence with zero events does not prove a zero rate: the
    # one-sided 95% Poisson bound is -ln(0.05) / hours.
    assert metrics.upper_95_per_hour(0, 600.0) == pytest.approx(17.98, abs=0.01)
    assert metrics.upper_95_per_hour(0, 3600.0) == pytest.approx(2.996, abs=0.001)
    assert metrics.upper_95_per_hour(0, 0.0) is None


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        pytest.param(0, 2.9957, id="zero"),
        pytest.param(1, 4.7439, id="one"),
        pytest.param(3, 7.7537, id="three"),
        # The 0/1/3 values above are the textbook ones. For k=10 the exact 95%
        # point is 16.9622, not the 15.7052 quoted in the review advisory: at
        # lambda=15.7052, P(X<=10) = 0.088, so that is a ~91% point. The assertion
        # below re-derives the definition instead of trusting any table.
        pytest.param(10, 16.9622, id="ten"),
    ],
)
def test_the_exact_poisson_upper_bound_for_k_events(count, expected):
    bound = metrics.poisson_upper_95(count)

    assert bound == pytest.approx(expected, abs=1e-3)
    assert metrics.poisson_cdf(count, bound) == pytest.approx(0.05, abs=1e-6)
    assert bound > count, "the bound must exceed the count"
    assert metrics.poisson_cdf(count, bound - 0.05) > 0.05, "the bound must be tight"


def test_the_hourly_bound_accounts_for_the_observed_events():
    # Three false wakes in 602.9 s: 17.9/h observed, and the 95% bound is 46.3/h,
    # not the zero-event 17.9/h the naive bound printed.
    assert metrics.upper_95_per_hour(3, 602.9) == pytest.approx(46.3, abs=0.1)
    assert metrics.upper_95_per_hour(1, 602.9) == pytest.approx(28.3, abs=0.1)
    assert metrics.upper_95_per_hour(0, 602.9) == pytest.approx(17.9, abs=0.1)


# --- pipeline delay -------------------------------------------------------


class ScriptedListener:
    """A listener that reports one detection on its `at`-th block."""

    name = "scripted"

    def __init__(self, at: int | None) -> None:
        self.at = at
        self.calls = 0

    def feed(self, block: np.ndarray, *, now: float):
        self.calls += 1
        if self.at is not None and self.calls == self.at:
            return Detection(word="Makise", text="Makise", confidence=1.0, latency_ms=0.0)
        return None

    def reset(self) -> None:
        self.calls = 0


def clock_from(step: float = 0.005):
    """A scripted clock: every read advances by `step` seconds."""
    reads = {"n": 0}

    def clock() -> float:
        value = reads["n"] * step
        reads["n"] += 1
        return value

    return clock


def clip(speech_s: float = 0.6, lead_s: float = 0.4, index: int = 0) -> corpus.Clip:
    return corpus.Clip(
        id=f"clip-{index}",
        label="positive",
        text="Makise",
        rate=1.0,
        gain_db=0.0,
        condition="clean",
        snr_db=None,
        seed=0,
        lead_s=lead_s,
        speech_s=speech_s,
    )


def test_pipeline_delay_runs_from_the_end_of_the_phrase_to_the_end_of_the_block():
    item = clip(speech_s=0.6, lead_s=0.4)
    audio = np.zeros(int(2.0 * corpus.SAMPLE_RATE), dtype=np.float32)

    found = run.pipeline_pass(ScriptedListener(at=40), [(item, audio)], clock=clock_from())

    assert len(found) == 1
    row = found[0]
    assert row["id"] == item.id
    assert row["hit"] is True
    # 40 blocks x 32 ms = 1.28 s of audio time; the phrase ends at 1.0 s.
    assert row["delay_s"] == pytest.approx(0.28)
    assert row["audio_s"] == pytest.approx(2.0)
    # The feed call that returned the detection took 5 ms of wall time, so the
    # end-to-end latency of this hit is the audio-time delay plus that call.
    assert row["feed_s"] == pytest.approx(0.005)
    assert row["latency_s"] == pytest.approx(0.285)


def test_pipeline_reports_a_miss_and_resets_between_clips():
    items = [(clip(index=0), np.zeros(16000, dtype=np.float32))]
    listener = ScriptedListener(at=None)

    found = run.pipeline_pass(listener, items)

    assert found[0]["hit"] is False
    assert found[0]["delay_s"] is None
    assert found[0]["feed_s"] is None
    assert found[0]["latency_s"] is None
    assert listener.calls > 0


def test_pipeline_rows_expose_seconds_and_the_summary_milliseconds():
    # Same units contract as `audio_s` in the same row: the row is seconds and the
    # summary is milliseconds. A row in milliseconds would come out 1000x too big.
    item = clip(speech_s=0.6, lead_s=0.4)
    rows = run.pipeline_pass(ScriptedListener(at=40), [(item, np.zeros(32000, np.float32))])

    summary = metrics.delay_summary(row["delay_s"] for row in rows if row["delay_s"] is not None)

    assert summary["median_ms"] == pytest.approx(280.0)
    assert summary["median_ms"] == pytest.approx(rows[0]["delay_s"] * 1000.0)


def test_the_end_to_end_latency_is_per_hit_not_a_sum_of_percentiles():
    items = [
        (clip(speech_s=0.6, lead_s=0.4, index=0), np.zeros(32000, np.float32)),
        (clip(speech_s=0.6, lead_s=0.4, index=1), np.zeros(32000, np.float32)),
    ]
    rows = run.pipeline_pass(
        ScriptedListener(at=40), items, clock=clock_from(step=0.01)
    )

    latencies = [row["latency_s"] for row in rows]
    assert latencies == pytest.approx([0.28 + 0.01, 0.28 + 0.01])
    boundary = metrics.delay_summary(latencies)
    assert boundary["median_ms"] == pytest.approx(290.0)


# --- CLI and paths --------------------------------------------------------


def test_parse_args_names_the_five_engine_configs():
    args = run.parse_args(["run", "--engine", "whisper-small-cuda", "--out", "/x"])

    assert args.engine in run.CONFIGS
    assert run.CONFIGS["whisper-small-cuda"].device == "cuda"
    assert run.CONFIGS["whisper-base-cpu"].compute_type == "int8"
    assert run.CONFIGS["kws"].kind == "kws"
    assert run.parse_args(["run", "--engine", "kws", "--out", "/x"]).only == "all"
    assert (
        run.parse_args(["run", "--engine", "kws", "--out", "/x", "--only", "pipeline"]).only
        == "pipeline"
    )
    with pytest.raises(SystemExit):
        run.parse_args(["run", "--engine", "gpt", "--out", "/x"])
    with pytest.raises(SystemExit):
        run.parse_args(["run", "--engine", "kws"])


def test_the_output_directory_must_stay_in_the_project_cache(tmp_path):
    inside = models.PROJECT_CACHE / "bench" / "unit"
    assert run.resolve_out_dir(inside) == inside

    # The guard is relative to the cache root in force, so these refusals hold
    # under any supported WAKE_CACHE_ROOT, inside or outside this checkout
    # (R1-001); the checkout and /tmp are never inside the cache.
    assert not REPO_ROOT.is_relative_to(corpus.CACHE_ROOT)
    assert not Path("/tmp/wake-bench").is_relative_to(corpus.CACHE_ROOT)
    with pytest.raises(corpus.BenchPathError):
        run.resolve_out_dir("/tmp/wake-bench")
    with pytest.raises(corpus.BenchPathError):
        run.resolve_out_dir(REPO_ROOT / "bench-out")


def test_main_refuses_a_forbidden_output_before_writing_anything(tmp_path):
    forbidden = Path("/tmp/wake-bench-should-not-exist")

    assert run.main(["run", "--engine", "kws", "--out", str(forbidden)]) == 2
    assert not forbidden.exists()


# --- report ---------------------------------------------------------------


def fake_result(name: str = "kws", device: str = "cpu", tpr: float = 0.9) -> dict:
    return {
        "config": {
            "name": name,
            "kind": "kws",
            "device": device,
            "compute_type": None,
        },
        "load_ms": 100.0,
        "first_call_ms": 20.0,
        "engine": {
            "latency_ms": {"median": 3.5, "p95": 5.0},
            "rtf": 0.001,
            "cpu_s_per_audio_s": 0.01,
            "peak_rss_mb": 210.0,
            "gpu_used_mb": 0.0,
            "summary": {"positive": {"n": 10, "hits": int(10 * tpr), "rate": tpr}},
        },
        "pipeline": {
            "delay_ms": {"median": 300.0, "p95": 330.0},
            "latency_ms": {"median_ms": 800.0, "p95_ms": 1200.0},
            "cpu_s_per_audio_s": 0.02,
            "peak_rss_mb": 220.0,
            "summary": {
                "positive": {"n": 10, "hits": 9, "rate": 0.9},
                "negative": {"n": 10, "hits": 0, "rate": 0.0},
                "noise": {"n": 12, "hits": 0, "rate": 0.0},
            },
        },
        "streams": {
            "negative-speech": {
                # The real negative stream: 602.9 s, so the zero-event bound is 17.9/h.
                "audio_s": 602.9,
                "detections": 0,
                "per_hour": 0.0,
                "upper_95_per_hour": 17.9,
            },
            "noise-mix": {
                "audio_s": 600.0,
                "detections": 0,
                "per_hour": 0.0,
                "upper_95_per_hour": 17.98,
            },
        },
    }


def test_the_report_has_one_row_per_run_and_an_honest_upper_bound():
    text = run.report_markdown([fake_result(), fake_result("whisper-base-cpu", "cpu", 0.8)])
    lines = [line for line in text.splitlines() if line.startswith("|")]

    assert len(lines) == 2 + 2  # header + separator + two runs
    assert "kws" in lines[2]
    assert "whisper-base-cpu" in lines[3]
    # One row shows the end-to-end per-hit latency, not the audio-time delay.
    assert "800.0/1200.0" in lines[2]


def test_the_report_recomputes_the_bound_from_the_observed_events():
    result = fake_result()
    result["streams"]["negative-speech"].update(
        {"detections": 3, "per_hour": 17.9, "upper_95_per_hour": 17.9}
    )

    row = [line for line in run.report_markdown([result]).splitlines() if line.startswith("|")][2]

    # The stored stale value is ignored: three events bound the rate at 46.3/h.
    assert "46.3" in row
    assert "17.9 (≤46.3)" in row


def test_the_report_renders_a_failed_config_instead_of_dropping_it():
    text = run.report_markdown(
        [
            {
                "config": {"name": "whisper-small-cuda", "kind": "whisper", "device": "cuda"},
                "error": "RuntimeError: Library libcublas.so.12 is not found",
            }
        ]
    )

    assert "whisper-small-cuda" in text
    assert "libcublas" in text


def test_report_refuses_a_missing_or_empty_results_directory(tmp_path, capsys):
    assert run.main(["report", "--runs", str(tmp_path / "absent")]) == 2
    assert "no result" in capsys.readouterr().err

    (tmp_path / "empty").mkdir()
    assert run.main(["report", "--runs", str(tmp_path / "empty")]) == 2
    assert "no result" in capsys.readouterr().err


def test_a_result_path_that_is_a_symlink_is_refused(tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "kws.json"
    link.symlink_to(target)

    with pytest.raises(corpus.BenchPathError):
        run.write_result(link, fake_result())

    assert target.read_text(encoding="utf-8") == "keep"


def test_results_round_trip_through_json(tmp_path):
    path = tmp_path / "kws.json"
    run.write_result(path, fake_result())

    assert json.loads(path.read_text(encoding="utf-8"))["config"]["name"] == "kws"
