"""Configurable wake-phrase matcher with accent folding (S6, S4).

Origin: `/mnt/Datos-2TB/AI/Tools/utsuwa-wake-v2/research/whisper-wake/scripts/common.py`,
`WAKE_VARIANTS` / `normalize_text` / `_word_re` / `detect_makise` (lines 169-215),
part of the owner's AGPL-3.0 project. Copied here with these changes: the phrase
is per instance instead of a module-level constant (the legacy bound `MATCHER` at
import time), the surface variants become `DEFAULT_PHRASE` plus `DEFAULT_ALIASES`
(the latter only for the default phrase), punctuation is replaced by a space
instead of being left in the text, and a match
returns the matched offsets instead of a list of canonical variants.

Matching is deliberately strict: whole words only, so "makiseando" and "amakise"
are not the wake word. The legacy accent-sensitive first pass is gone because
folding the text once covers "makise", "mákise" and the alias "maquise".
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Sequence

DEFAULT_PHRASE = "Makise"
"""S6: the wake word spoken by the user."""
DEFAULT_ALIASES: tuple[str, ...] = ("maquise",)
"""The legacy variant set's surviving alias; only the default phrase owns it."""
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, fold accents (NFKD) and turn punctuation into single spaces."""
    decomposed = unicodedata.normalize("NFKD", text)
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_WORD.sub(" ", folded.casefold()).strip()


@dataclass(frozen=True, slots=True)
class Match:
    """One wake-phrase match: the canonical word and offsets in normalized text."""

    word: str
    start: int
    end: int


class PhraseMatcher:
    """Matches the configured phrase and its aliases as whole words.

    A custom phrase gets only the aliases passed to it; the default phrase also
    gets `DEFAULT_ALIASES`, compared after the same normalization.
    """

    def __init__(
        self, phrase: str = DEFAULT_PHRASE, aliases: Sequence[str] | None = None
    ) -> None:
        canonical = phrase.strip()
        normalized = normalize(canonical)
        if not normalized:
            raise ValueError(
                f"phrase must contain at least one word character, got {phrase!r}"
            )
        if aliases is None:
            # The legacy alias belongs to the default phrase only; inheriting it
            # here would make every custom phrase match "maquise" too.
            aliases = (
                DEFAULT_ALIASES if normalized == normalize(DEFAULT_PHRASE) else ()
            )
        forms = {normalized} | {normalize(alias) for alias in aliases}
        forms.discard("")
        self._phrase = canonical
        # Longest form first so a shorter alias can never shadow a longer one.
        alternatives = sorted(forms, key=lambda form: (-len(form), form))
        self._pattern = re.compile(
            r"(?<![\w])(?:" + "|".join(re.escape(form) for form in alternatives) + r")(?![\w])"
        )

    @property
    def phrase(self) -> str:
        """The canonical wake word reported in a `Match`."""
        return self._phrase

    def match(self, text: str) -> Match | None:
        """The first whole-word occurrence, with offsets into the normalized text."""
        found = self._pattern.search(normalize(text))
        if found is None:
            return None
        return Match(word=self._phrase, start=found.start(), end=found.end())
