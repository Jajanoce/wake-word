"""Pure metric calculators for the D-W2 bench (S5/T6).

No I/O and no model: the runner feeds rows in, so every rate in RESULTS.md can be
recomputed from the raw JSON. A zero-event measurement is reported with a
one-sided 95% Poisson upper bound (`-ln(0.05)` events), never as a zero rate.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

ZERO_EVENT_UPPER_95: float = -math.log(0.05)
"""Events a 95% one-sided bound allows when zero were observed (~2.996)."""

LABELS: tuple[str, ...] = ("positive", "negative", "noise")


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolated percentile (`q` in 0..100); None for an empty input."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * max(0.0, min(100.0, float(q))) / 100.0
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def delay_summary(delays_s: Iterable[float]) -> dict:
    """End-of-phrase delays in milliseconds: count, median and p95."""
    values = [float(delay) * 1000.0 for delay in delays_s]
    return {
        "n": len(values),
        "median_ms": percentile(values, 50.0),
        "p95_ms": percentile(values, 95.0),
    }


def latency_summary(latencies_ms: Iterable[float]) -> dict:
    values = [float(value) for value in latencies_ms]
    return {
        "n": len(values),
        "median": percentile(values, 50.0),
        "p95": percentile(values, 95.0),
        "max": max(values) if values else None,
    }


def summarize(rows: Sequence[Mapping[str, object]]) -> dict:
    """Detection counts per label (TPR/FNR, false positives) and per condition."""
    by_label: dict[str, dict] = {}
    by_condition: dict[str, dict] = {}
    for row in rows:
        hit = bool(row["hit"])
        for bucket, key in (
            (by_label, str(row["label"])),
            (by_condition, str(row["condition"])),
        ):
            entry = bucket.setdefault(key, {"n": 0, "hits": 0})
            entry["n"] += 1
            entry["hits"] += int(hit)
    for bucket in (by_label, by_condition):
        for entry in bucket.values():
            entry["rate"] = entry["hits"] / entry["n"] if entry["n"] else None
    summary = {label: by_label[label] for label in LABELS if label in by_label}
    if "positive" in summary:
        summary["positive"]["miss"] = 1.0 - summary["positive"]["rate"]
    summary["by_condition"] = by_condition
    return summary


def per_hour(count: int, seconds: float) -> float | None:
    if seconds <= 0.0:
        return None
    return count * 3600.0 / seconds


def upper_95_per_hour(seconds: float) -> float | None:
    """The 95% one-sided bound on the rate when a stream produced zero events."""
    if seconds <= 0.0:
        return None
    return ZERO_EVENT_UPPER_95 * 3600.0 / seconds


def sweep_point(rows: Sequence[Mapping[str, object]], threshold: float) -> dict:
    """TPR and false positives with a minimum-confidence gate at `threshold`.

    A confidence gate can only remove detections, so a row that did not match the
    phrase stays negative at every threshold.
    """
    positive = [row for row in rows if row["label"] == "positive"]
    negative = [row for row in rows if row["label"] == "negative"]
    noise = [row for row in rows if row["label"] == "noise"]

    def hits(rows_: Sequence[Mapping[str, object]]) -> int:
        return sum(
            1
            for row in rows_
            if row["hit"] and float(row.get("confidence") or 0.0) >= threshold
        )

    return {
        "threshold": threshold,
        "positive_n": len(positive),
        "positive_hits": hits(positive),
        "tpr": hits(positive) / len(positive) if positive else None,
        "negative_hits": hits(negative),
        "noise_hits": hits(noise),
    }
