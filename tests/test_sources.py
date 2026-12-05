"""Behavior tests for the audio frame sources (seam v0, S7/S8).

Every source yields the same thing: consecutive 512-sample float32 blocks at
16 kHz, and `None` once the stream is exhausted. The synthetic source is the
fake-host input; the WAV source is the developer-only E2E path, so its format
gate is part of the contract.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import synth
from wake_worker.sources import (
    BLOCK_SAMPLES,
    SAMPLE_RATE,
    FrameSource,
    SourceError,
    SyntheticSource,
    WavFileSource,
)


def read_all(source: FrameSource) -> list[np.ndarray]:
    """Open, drain and close a source, returning every block it produced."""
    source.open()
    try:
        blocks: list[np.ndarray] = []
        while (block := source.read()) is not None:
            blocks.append(block)
        return blocks
    finally:
        source.close()


# --- the seam both sources share -----------------------------------------


def test_sources_expose_the_frame_source_surface(tmp_path):
    synthetic = SyntheticSource(synth.silence(0.1))
    wav = WavFileSource(synth.write_wav(tmp_path / "silence.wav", synth.silence(0.1)))
    for source in (synthetic, wav):
        assert isinstance(source, FrameSource)
        assert isinstance(source.name, str)
        assert source.finite is True
        assert source.is_open is False


def test_block_geometry_matches_the_seam():
    assert SAMPLE_RATE == 16000
    assert BLOCK_SAMPLES == 512
    assert BLOCK_SAMPLES / SAMPLE_RATE == pytest.approx(0.032)


# --- synthetic source ----------------------------------------------------


def test_synthetic_source_yields_consecutive_blocks_with_a_zero_padded_tail():
    samples = synth.tone(0.1, freq=1000.0)  # 1600 samples: 3 full blocks + 64
    assert samples.size == 1600
    blocks = read_all(SyntheticSource(samples))

    assert len(blocks) == math.ceil(samples.size / BLOCK_SAMPLES) == 4
    assert [block.shape for block in blocks] == [(BLOCK_SAMPLES,)] * 4
    assert {block.dtype for block in blocks} == {np.dtype(np.float32)}

    joined = np.concatenate(blocks)
    assert np.array_equal(joined[: samples.size], samples)
    assert np.all(joined[samples.size :] == 0.0)


def test_synthetic_source_exhausts_exactly_on_the_block_boundary():
    samples = synth.silence(BLOCK_SAMPLES * 3 / SAMPLE_RATE)  # exactly 3 blocks
    blocks = read_all(SyntheticSource(samples))
    assert len(blocks) == 3
    assert np.all(np.concatenate(blocks) == 0.0)


def test_synthetic_source_returns_none_for_an_empty_buffer():
    assert read_all(SyntheticSource(np.zeros(0, dtype=np.float32))) == []


def test_synthetic_source_counts_opens_and_closes_on_pause():
    source = SyntheticSource(synth.tone(0.1))
    assert (source.open_count, source.close_count) == (0, 0)

    source.open()
    assert source.is_open is True
    assert (source.open_count, source.close_count) == (1, 0)
    source.read()

    source.close()
    source.close()  # close is idempotent and is not counted twice
    assert source.is_open is False
    assert (source.open_count, source.close_count) == (1, 1)

    # Re-opening on resume replays the stream from its first block.
    source.open()
    assert (source.open_count, source.close_count) == (2, 1)
    assert source.read() is not None
    source.close()
    assert (source.open_count, source.close_count) == (2, 2)


def test_synthetic_source_rejects_reading_while_closed():
    source = SyntheticSource(synth.silence(0.1))
    with pytest.raises(SourceError):
        source.read()

    source.open()
    assert source.read() is not None
    source.close()
    with pytest.raises(SourceError):
        source.read()


def test_synthetic_source_rejects_a_double_open_and_non_mono_audio():
    source = SyntheticSource(synth.silence(0.1))
    source.open()
    with pytest.raises(SourceError):
        source.open()
    source.close()

    with pytest.raises(SourceError):
        SyntheticSource(np.zeros((2, 512), dtype=np.float32))


# --- WAV file source (developer-only E2E path) ---------------------------


def test_wav_source_reads_16k_mono_pcm_as_normalised_float_blocks(tmp_path):
    samples = synth.tone(0.05, freq=1000.0, amp=0.5)  # 800 samples: 1 block + 288
    path = synth.write_wav(tmp_path / "tone.wav", samples)
    source = WavFileSource(path)

    blocks = read_all(source)
    assert len(blocks) == 2
    joined = np.concatenate(blocks)
    assert joined.shape == (BLOCK_SAMPLES * 2,)
    assert joined.dtype == np.dtype(np.float32)
    # 16-bit PCM quantisation: within one LSB of the source signal.
    assert np.allclose(joined[: samples.size], samples, atol=2.0 / 32768)
    assert np.all(joined[samples.size :] == 0.0)
    assert joined.min() >= -1.0
    assert joined.max() < 1.0


def test_wav_source_maps_full_scale_samples_into_the_float_range(tmp_path):
    path = synth.write_wav(
        tmp_path / "full.wav", np.array([-1.0, 1.0, 0.0, 0.5], dtype=np.float32)
    )
    block = read_all(WavFileSource(path))[0]
    assert block[0] == pytest.approx(-1.0, abs=1e-4)
    assert block[1] == pytest.approx(1.0 - 1.0 / 32768, abs=1e-4)
    assert block[2] == 0.0
    assert block[3] == pytest.approx(0.5, abs=1e-4)


def test_wav_source_counts_opens_and_closes(tmp_path):
    path = synth.write_wav(tmp_path / "tone.wav", synth.tone(0.1))
    source = WavFileSource(path)
    assert source.open_count == 0 and source.close_count == 0
    source.open()
    assert source.is_open is True and source.open_count == 1
    source.close()
    assert source.is_open is False and source.close_count == 1


FORMAT_CASES = [
    pytest.param({"sample_rate": 48000}, "16000", id="wrong_sample_rate"),
    pytest.param({"channels": 2}, "mono", id="stereo"),
    pytest.param({"sampwidth": 1}, "16-bit", id="eight_bit"),
]


@pytest.mark.parametrize("kwargs, needle", FORMAT_CASES)
def test_wav_source_rejects_formats_the_seam_cannot_carry(tmp_path, kwargs, needle):
    path = synth.write_wav(tmp_path / "bad.wav", synth.silence(0.05), **kwargs)
    source = WavFileSource(path)
    with pytest.raises(SourceError) as excinfo:
        source.open()
    assert needle in str(excinfo.value)
    assert source.is_open is False


def test_wav_source_rejects_missing_and_non_wav_files(tmp_path):
    missing = WavFileSource(tmp_path / "nope.wav")
    with pytest.raises(SourceError):
        missing.open()
    assert missing.is_open is False

    not_wav = tmp_path / "notes.txt"
    not_wav.write_text("this is not a wav file", encoding="utf-8")
    broken = WavFileSource(not_wav)
    with pytest.raises(SourceError):
        broken.open()
    assert broken.is_open is False


def test_wav_source_rejects_reading_while_closed(tmp_path):
    path = synth.write_wav(tmp_path / "tone.wav", synth.tone(0.05))
    source = WavFileSource(path)
    with pytest.raises(SourceError):
        source.read()

    source.open()
    assert source.read() is not None
    source.close()
    with pytest.raises(SourceError):
        source.read()
    source.close()  # idempotent


def test_wav_source_reports_its_name_and_path(tmp_path):
    path = synth.write_wav(tmp_path / "tone.wav", synth.tone(0.05))
    source = WavFileSource(path)
    assert source.name == "wav"
    assert Path(source.path) == path
