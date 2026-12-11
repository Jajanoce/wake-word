"""Behavior tests for the D-W2 bench corpus generator (S5/T6).

No Piper, no ffmpeg, no model: the generator takes an injected `synthesize`, so
determinism, the factorial subsampling and the manifest are pinned without any
real synthesis. Every path used here lives under the project cache.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from wake_worker import models
from wake_worker.bench import corpus

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
"""This test file's own repository root, derived without asking the module."""


def fake_sine(text: str, length_scale: float) -> np.ndarray:
    """Deterministic stand-in for Piper: a 180 Hz tone, 20 ms per character."""
    seconds = 0.02 * len(text) * length_scale
    positions = np.arange(corpus.samples_for(seconds), dtype=np.float32)
    return (0.5 * np.sin(2.0 * np.pi * 180.0 * positions / corpus.SAMPLE_RATE)).astype(
        np.float32
    )


# --- plan -----------------------------------------------------------------


def test_the_plan_covers_the_positive_factorial():
    plan = corpus.clip_plan()
    positives = [clip for clip in plan if clip.label == "positive"]
    negatives = [clip for clip in plan if clip.label == "negative"]

    assert len(positives) >= 150, len(positives)
    assert len(negatives) >= 120, len(negatives)
    assert {clip.rate for clip in positives} == set(corpus.RATES)
    assert {clip.gain_db for clip in positives} == set(corpus.GAINS_DB)
    assert {clip.condition for clip in positives} == set(corpus.CONDITIONS)
    assert all("makise" in clip.text.casefold() for clip in positives)
    assert all("makise" not in clip.text.casefold() for clip in negatives)
    assert len({clip.id for clip in plan}) == len(plan)
    # Negative clips sample every condition and rate too, so the false-positive
    # rate is measured under the same acoustics as the positives.
    assert {clip.condition for clip in negatives} == set(corpus.CONDITIONS)
    assert {clip.rate for clip in negatives} == set(corpus.RATES)


def test_positive_sentences_cover_every_phrase_position():
    texts = corpus.POSITIVE_SENTENCES
    assert len(set(texts)) == len(texts) >= 12
    bare = {text.strip(" .,¿?¡!").casefold() for text in texts}
    assert "makise" in bare, "no bare-phrase sentence"
    assert any(text.casefold().startswith("makise") for text in texts)
    assert any(text.casefold().rstrip(".").endswith("makise") for text in texts)
    assert any("makise" in text.casefold()[5:-5] for text in texts)


def test_negative_sentences_cover_the_confusable_words():
    joined = " ".join(corpus.NEGATIVE_SENTENCES).casefold()
    assert len(set(corpus.NEGATIVE_SENTENCES)) == len(corpus.NEGATIVE_SENTENCES) >= 40
    for confusable in ("marisa", "máquina", "marquesa", "mackenzie", "mi casa"):
        assert confusable in joined, confusable


def test_the_noise_plan_has_twelve_ten_second_clips():
    noise = [clip for clip in corpus.clip_plan() if clip.label == "noise"]
    assert len(noise) >= 12
    assert {clip.condition for clip in noise} >= {
        "white",
        "pink",
        "brown",
        "hum",
        "clicks",
        "silence",
    }
    assert all(clip.noise_seconds == 10.0 for clip in noise)


def test_the_seed_reaches_every_noisy_clip():
    noisy = [clip for clip in corpus.clip_plan() if clip.condition != "clean"]
    assert noisy
    assert all(clip.seed > 0 for clip in noisy)
    assert len({clip.seed for clip in noisy}) == len(noisy)


# --- build ----------------------------------------------------------------


def manifest_of(directory: Path) -> dict:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def test_the_build_is_deterministic_for_the_same_seed(tmp_path):
    first = corpus.build(tmp_path / "a", synthesize=fake_sine, stream_seconds=5.0)
    second = corpus.build(tmp_path / "b", synthesize=fake_sine, stream_seconds=5.0)

    assert first == second
    assert [item["sha256"] for item in first["clips"]] == [
        item["sha256"] for item in second["clips"]
    ]


def test_the_manifest_records_labels_parameters_and_hashes(tmp_path):
    manifest = corpus.build(tmp_path, synthesize=fake_sine, stream_seconds=5.0)
    stored = manifest_of(tmp_path)

    assert stored == manifest
    assert manifest["sample_rate"] == corpus.SAMPLE_RATE
    assert manifest["seed"] == corpus.SEED
    assert manifest["params"]["rates"] == list(corpus.RATES)
    assert manifest["params"]["gains_db"] == list(corpus.GAINS_DB)
    assert manifest["params"]["conditions"] == list(corpus.CONDITIONS)
    assert manifest["params"]["voice"]
    assert manifest["counts"] == {
        "positive": sum(1 for c in manifest["clips"] if c["label"] == "positive"),
        "negative": sum(1 for c in manifest["clips"] if c["label"] == "negative"),
        "noise": sum(1 for c in manifest["clips"] if c["label"] == "noise"),
    }
    assert manifest["counts"]["positive"] >= 150
    for item in manifest["clips"]:
        assert len(item["sha256"]) == 64
        assert item["samples"] > 0
        assert item["duration_s"] > 0.0
        assert 0.0 <= item["speech_end_s"] <= item["duration_s"]
        if item["label"] != "noise":
            assert item["speech_end_s"] > 0.0
        assert (tmp_path / item["path"]).is_file()

    streams = {stream["id"]: stream for stream in manifest["streams"]}
    assert set(streams) == set(corpus.STREAM_IDS)
    for stream in streams.values():
        assert stream["duration_s"] >= 5.0
        assert len(stream["sha256"]) == 64
        assert (tmp_path / stream["path"]).is_file()


def test_an_existing_cache_is_reused_without_new_synthesis(tmp_path):
    calls: list[tuple[str, float]] = []

    def counting(text: str, length_scale: float) -> np.ndarray:
        calls.append((text, length_scale))
        return fake_sine(text, length_scale)

    first = corpus.build(tmp_path, synthesize=counting, stream_seconds=5.0)
    assert calls
    calls.clear()
    second = corpus.build(tmp_path, synthesize=counting, stream_seconds=5.0)

    assert calls == []
    assert first == second


def test_a_corrupted_array_is_rejected_with_a_diagnostic(tmp_path):
    manifest = corpus.build(tmp_path, synthesize=fake_sine, stream_seconds=5.0)
    entry = manifest["clips"][0]
    path = tmp_path / entry["path"]
    # Same sample count, different audio: only the sha256 can catch it.
    np.save(path, np.load(path, allow_pickle=False) + np.float32(0.25))

    with pytest.raises(corpus.CorpusIntegrityError) as raised:
        corpus.load(tmp_path)

    assert entry["path"] in str(raised.value)
    assert "bench corpus" in str(raised.value)


def test_a_manifest_without_its_arrays_is_rejected(tmp_path):
    corpus.build(tmp_path / "full", synthesize=fake_sine, stream_seconds=5.0)
    stale = tmp_path / "stale"
    stale.mkdir()
    shutil.copy(tmp_path / "full" / "manifest.json", stale / "manifest.json")

    with pytest.raises(corpus.CorpusIntegrityError) as raised:
        corpus.load(stale)

    assert "regenerate" in str(raised.value)


def test_a_directory_without_a_manifest_is_rejected(tmp_path):
    (tmp_path / "empty").mkdir()

    with pytest.raises(corpus.CorpusIntegrityError) as raised:
        corpus.load(tmp_path / "empty")

    assert "manifest" in str(raised.value)


def test_a_failed_build_publishes_no_manifest(tmp_path):
    calls: list[str] = []

    def failing(text: str, length_scale: float) -> np.ndarray:
        calls.append(text)
        if len(calls) > 3:
            raise RuntimeError("piper died")
        return fake_sine(text, length_scale)

    with pytest.raises(RuntimeError):
        corpus.build(tmp_path, synthesize=failing, stream_seconds=5.0)

    assert not (tmp_path / "manifest.json").exists()


def test_the_manifest_is_never_written_through_a_symlink(tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_text("keep", encoding="utf-8")
    (tmp_path / "manifest.json").symlink_to(target)

    with pytest.raises(corpus.BenchPathError):
        corpus.build(tmp_path, synthesize=fake_sine, stream_seconds=5.0)

    assert target.read_text(encoding="utf-8") == "keep"


def test_the_build_leaves_no_temporary_manifest_behind(tmp_path):
    manifest = corpus.build(tmp_path, synthesize=fake_sine, stream_seconds=5.0)

    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert not list(tmp_path.glob("*.tmp"))


def test_the_arrays_on_disk_match_the_manifest_hashes(tmp_path):
    manifest = corpus.build(tmp_path, synthesize=fake_sine, stream_seconds=5.0)

    for item in manifest["clips"][:5]:
        samples = np.load(tmp_path / item["path"], allow_pickle=False)
        assert samples.dtype == np.float32
        assert samples.size == item["samples"]
        assert corpus.sha256_of(samples) == item["sha256"]


# --- signal helpers -------------------------------------------------------


def test_the_requested_snr_is_the_measured_snr():
    speech = fake_sine("Makise, abre la ventana.", 1.0)
    mixed = corpus.mix_at_snr(speech, "white", 20.0, seed=3)
    noise = mixed - speech
    measured = 20.0 * np.log10(corpus.rms(speech) / corpus.rms(noise))

    assert measured == pytest.approx(20.0, abs=0.2)


def test_gain_is_applied_in_decibels():
    speech = fake_sine("Makise", 1.0)
    quieter = corpus.apply_gain(speech, -6.0)

    assert 20.0 * np.log10(corpus.rms(speech) / corpus.rms(quieter)) == pytest.approx(
        6.0, abs=0.01
    )


def test_shaped_noise_is_reproducible_and_at_the_requested_level():
    first = corpus.shaped_noise("pink", 1.0, seed=5, level_dbfs=-30.0)
    second = corpus.shaped_noise("pink", 1.0, seed=5, level_dbfs=-30.0)

    assert np.array_equal(first, second)
    assert 20.0 * np.log10(corpus.rms(first)) == pytest.approx(-30.0, abs=0.2)


# --- paths ----------------------------------------------------------------


def test_the_default_corpus_lives_under_the_project_cache():
    default = corpus.default_dir()

    assert default.is_relative_to(models.PROJECT_CACHE)
    assert default.name == "bench"
    assert "corpus" in default.parts


@pytest.mark.parametrize("forbidden", ["/tmp/wake-bench", "../outside"])
def test_a_directory_outside_the_project_cache_is_refused(forbidden):
    with pytest.raises(corpus.BenchPathError):
        corpus.resolve_dir(forbidden)


def test_the_repository_tree_itself_is_refused():
    # The guard is relative to the cache root in force (D-1), so it holds under
    # any supported WAKE_CACHE_ROOT, inside or outside this checkout: the bench
    # root never contains the checkout itself, so the tree is always refused
    # (R1-001). Removing the guard would drop the refusal and fail this test.
    assert not REPO_ROOT.is_relative_to(corpus.CACHE_ROOT)

    with pytest.raises(corpus.BenchPathError):
        corpus.resolve_dir(REPO_ROOT)
