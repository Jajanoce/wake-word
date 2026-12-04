"""Streaming keyword spotting with the pinned sherpa-onnx Spanish KWS model (S5/S6).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/makise-kws/probe.py`,
`Detector` (lines 30-93) and the keyword construction in the same file, part of
the owner's AGPL-3.0 project. Reused ideas: the pinned file suffixes, the
`@Makise` BPE keyword format, CPU with one thread, `keywords_threshold` 0.25 and
`keywords_score` 1.0, and resetting the stream after a keyword. Rewritten
for this worker's `Detector` seam: lazy engine import on construction, one audio
block per call instead of a feed loop, an explicit `UnsupportedPhraseError`, and
a `Detection` with the canonical phrase instead of a raw event list.

Confidence: sherpa-onnx 2.0.1 exposes only the detected keyword string, no
probability, so a detection is reported with `confidence = 1.0` and the
configured `threshold` is the gate. `latency_ms` is measured from `started_at`
when the caller supplies it (the block's availability), otherwise from entry to
`detect`.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from ..sources import SAMPLE_RATE
from .base import Detection

LEGACY_KEYWORD = "▁ma k i se @Makise"
"""The legacy `makise.keywords.txt` line, kept as the format and test vector."""

DEFAULT_KEYWORD = "▁ma qui se @Makise"
"""The model's acoustic spelling of the default phrase.

The legacy diagnosis (`research/makise-kws/DIAGNOSIS.md`) found that the literal
BPE spelling `▁ma k i se` produced zero activations on real speech, while the
observed spelling `máquise` did. For the synthetic Piper voice the `▁ma qui se`
segmentation is the one that fires; the stricter `▁m á qui se` observed file
misses one of the two test sentences. Both labels are still `@Makise`, so the
configured phrase and the reported word never change.
"""

DEFAULT_PHRASE = "Makise"
DEFAULT_THRESHOLD = 0.25
DEFAULT_BOOST = 1.0


class UnsupportedPhraseError(ValueError):
    """The configured phrase cannot be expressed with this model's token table."""


def _vocabulary(model_dir: Path) -> set[str]:
    path = model_dir / "tokens.txt"
    if not path.is_file():
        raise FileNotFoundError(f"missing token table: {path}")
    return {
        line.rsplit(" ", 1)[0]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def keyword_line(phrase: str, model_dir: Path | str) -> str:
    """The sherpa keyword line for `phrase`, e.g. `▁ma k i se @Makise`.

    The phrase is lowercased and encoded with the model's own BPE model; every
    piece must exist in `tokens.txt`. Custom phrases are therefore limited to
    what this Spanish model can tokenize, and to one word because the keyword
    label ends at whitespace. Anything else raises `UnsupportedPhraseError`
    instead of silently configuring a keyword the model cannot represent.
    """
    directory = Path(model_dir)
    label = phrase.strip()
    if not label:
        raise UnsupportedPhraseError(f"{phrase!r} is empty")
    if any(character.isspace() for character in label):
        raise UnsupportedPhraseError(
            f"{phrase!r} contains whitespace; only one-word phrases are supported"
        )
    bpe_model = directory / "bpe.model"
    if not bpe_model.is_file():
        raise FileNotFoundError(f"missing BPE model: {bpe_model}")

    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(bpe_model))
    pieces = processor.encode(label.lower(), out_type=str)
    vocabulary = _vocabulary(directory)
    if not pieces or any(
        piece == "<unk>" or piece not in vocabulary for piece in pieces
    ):
        raise UnsupportedPhraseError(
            f"{phrase!r} cannot be encoded with {bpe_model.name}; "
            f"pieces={pieces!r}"
        )
    return " ".join(pieces) + f" @{label}"


def keyword_lines(phrase: str, model_dir: Path | str) -> tuple[str, ...]:
    """The keyword lines configured for `phrase`.

    The default phrase uses the model's observed acoustic spelling; every other
    phrase uses its BPE line. Keeping one line per detector matters: the legacy
    diagnosis observed that adding a second spelling can suppress both through
    keyword-graph competition.
    """
    label = phrase.strip()
    if label.casefold() == DEFAULT_PHRASE.casefold():
        return (DEFAULT_KEYWORD,)
    return (keyword_line(label, model_dir),)


def validated_keyword(keyword: str, model_dir: Path | str) -> str:
    """Check an explicit sherpa keyword line (`pieces @Label`) against the model.

    The bench compares the model's acoustic spellings at one threshold, so
    `KwsDetector` accepts a ready-made line; this keeps that override from
    configuring a keyword whose pieces the model cannot emit. `keyword_lines`
    stays the default path.
    """
    line = keyword.strip()
    if not line:
        raise UnsupportedPhraseError("keyword line is empty")
    if "\n" in line or "\r" in line:
        raise UnsupportedPhraseError(f"{keyword!r} is not a single line")
    pieces, separator, label = line.rpartition(" @")
    if not separator or not label.strip():
        raise UnsupportedPhraseError(f"{keyword!r} has no trailing `@Label`")
    tokens = pieces.split()
    if not tokens:
        raise UnsupportedPhraseError(f"{keyword!r} has no keyword pieces")
    vocabulary = _vocabulary(Path(model_dir))
    missing = [token for token in tokens if token not in vocabulary]
    if missing:
        raise UnsupportedPhraseError(
            f"{keyword!r} uses pieces missing from tokens.txt: {missing!r}"
        )
    return line


def _one_onnx(model_dir: Path, prefix: str) -> Path:
    matches = sorted(model_dir.glob(f"{prefix}-*.onnx"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one {prefix}-*.onnx in {model_dir}, found {len(matches)}"
        )
    return matches[0]


class KwsDetector:
    """One streaming keyword spotter per wake engine instance.

    `sherpa_onnx` is imported only here, on construction, so importing
    `wake_worker.detectors` stays light. The instance is stateful across
    `detect` calls; `reset` starts a fresh stream for the next utterance.
    """

    name = "kws"

    def __init__(
        self,
        model_dir: Path | str,
        phrase: str = DEFAULT_PHRASE,
        threshold: float = DEFAULT_THRESHOLD,
        *,
        boost: float = DEFAULT_BOOST,
        num_threads: int = 1,
        keyword: str | None = None,
    ) -> None:
        """`keyword` replaces the derived line (bench sweeps); defaults unchanged."""
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold!r}")
        if not math.isfinite(boost) or boost <= 0.0:
            raise ValueError(f"boost must be finite and > 0, got {boost!r}")
        if num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads!r}")

        self._model_dir = Path(model_dir)
        self._phrase = phrase.strip()
        self._threshold = float(threshold)
        self._boost = float(boost)
        self._keywords = (
            keyword_lines(self._phrase, self._model_dir)
            if keyword is None
            else (validated_keyword(keyword, self._model_dir),)
        )
        self._keyword = self._keywords[0]
        tokens = self._model_dir / "tokens.txt"
        encoder = _one_onnx(self._model_dir, "encoder")
        decoder = _one_onnx(self._model_dir, "decoder")
        joiner = _one_onnx(self._model_dir, "joiner")

        import sherpa_onnx  # lazy: importing the detectors package must stay light

        # The derived keyword file is written only after every prerequisite
        # validated, so a failed construction leaves no cache state behind.
        self._keyword_file = self._write_keyword_file(self._keywords)
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            keywords_file=str(self._keyword_file),
            num_threads=num_threads,
            provider="cpu",
            keywords_threshold=self._threshold,
            keywords_score=self._boost,
        )
        self.reset()

    @property
    def phrase(self) -> str:
        return self._phrase

    @property
    def keyword(self) -> str:
        return self._keyword

    @property
    def keywords(self) -> tuple[str, ...]:
        return self._keywords

    @property
    def threshold(self) -> float:
        return self._threshold

    def _write_keyword_file(self, keywords: tuple[str, ...]) -> Path:
        """Cache the derived keyword line next to the model, outside the pin.

        sherpa-onnx 2.0.1 requires a keywords file in the constructor; it has no
        inline buffer. The file is derived state, not part of the model, so
        `models.verify` ignores it and the fetch never treats it as a pin.
        """
        content = "\n".join(keywords) + "\n"
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        path = self._model_dir / f".wake-keywords-{digest}.txt"
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        return path

    def reset(self) -> None:
        """Start a fresh stream for the next utterance."""
        self._stream = self._kws.create_stream()

    def detect(
        self, audio: np.ndarray, *, started_at: float | None = None
    ) -> Detection | None:
        began = time.perf_counter()
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size:
            self._stream.accept_waveform(SAMPLE_RATE, samples)

        keyword = ""
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            keyword = self._kws.get_result(self._stream)
            if keyword:
                # The next utterance must not inherit this spotter state.
                self._kws.reset_stream(self._stream)
                break
        if not keyword:
            return None

        since = began if started_at is None else started_at
        return Detection(
            word=self._phrase,
            text=keyword,
            confidence=1.0,
            latency_ms=(time.perf_counter() - since) * 1000.0,
        )
