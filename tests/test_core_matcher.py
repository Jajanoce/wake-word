"""Behavior tests for the configurable wake-phrase matcher (S6, S4).

The matcher folds case and accents, strips punctuation and matches whole words
only, so "Makise" is found in "¡Mákise!" but not inside "makiseando".
"""

from __future__ import annotations

import pytest

from wake_worker.core import matcher as matcher_module
from wake_worker.core import DEFAULT_ALIASES, DEFAULT_PHRASE, Match, PhraseMatcher


def test_default_phrase_and_its_legacy_alias() -> None:
    assert DEFAULT_PHRASE == "Makise"
    assert "maquise" in DEFAULT_ALIASES


def test_exact_phrase_matches_the_whole_text() -> None:
    match = PhraseMatcher().match("Makise")
    assert match == Match(word="Makise", start=0, end=6)


def test_accents_fold_so_the_legacy_variant_still_matches() -> None:
    assert PhraseMatcher().match("mákise") == Match(word="Makise", start=0, end=6)


def test_matching_is_case_insensitive() -> None:
    assert PhraseMatcher().match("MAKISE") == Match(word="Makise", start=0, end=6)


def test_punctuation_around_the_phrase_is_stripped() -> None:
    match = PhraseMatcher().match("Oye, Makise. ¿Me escuchas?")
    assert match == Match(word="Makise", start=4, end=10)


def test_offsets_are_into_the_normalized_text() -> None:
    # NFKD + accent folding keeps the length here: "háblame de Mákise ahora".
    match = PhraseMatcher().match("Háblame de Mákise ahora")
    assert match == Match(word="Makise", start=11, end=17)


@pytest.mark.parametrize(
    "text",
    ["makiseando", "amakise", "el makiseando ruido", "makises", "makiseñando"],
)
def test_words_that_only_contain_the_phrase_do_not_match(text: str) -> None:
    assert PhraseMatcher().match(text) is None


def test_alias_matches_and_reports_the_canonical_word() -> None:
    assert PhraseMatcher().match("¿maquise?") == Match(word="Makise", start=0, end=7)


def test_custom_phrase_replaces_the_default() -> None:
    matcher = PhraseMatcher("Kasumi")
    assert matcher.phrase == "Kasumi"
    assert matcher.match("habla kasumi ahora") == Match(word="Kasumi", start=6, end=12)
    assert matcher.match("dijo Makise") is None
    assert matcher.match("dijo maquise") is None
    assert PhraseMatcher().match("habla kasumi ahora") is None


def test_custom_phrase_accepts_explicit_aliases() -> None:
    matcher = PhraseMatcher("Kasumi", aliases=("kasumí",))
    assert matcher.match("kasumí") == Match(word="Kasumi", start=0, end=6)


def test_custom_phrase_does_not_inherit_the_default_alias() -> None:
    # R3-001: "maquise" belongs to the default phrase only, not to every phrase.
    assert PhraseMatcher("Kasumi").match("maquise") is None
    # The default phrase keeps its legacy alias, compared after normalization.
    assert PhraseMatcher().match("maquise") == Match(word="Makise", start=0, end=7)
    assert PhraseMatcher("Mákise").match("maquise") is not None
    # An alias explicitly passed for a custom phrase is still honoured.
    explicit = PhraseMatcher("Kasumi", aliases=("maquise",))
    assert explicit.match("maquise") == Match(word="Kasumi", start=0, end=7)


@pytest.mark.parametrize("text", ["", "   ", "nada que ver"])
def test_text_without_the_phrase_returns_none(text: str) -> None:
    assert PhraseMatcher().match(text) is None


@pytest.mark.parametrize("phrase", ["", "   ", "¿?", "!!!"])
def test_an_empty_phrase_is_rejected(phrase: str) -> None:
    with pytest.raises(ValueError, match="phrase"):
        PhraseMatcher(phrase)


def test_module_binds_no_matcher_at_import_time() -> None:
    # The legacy bound `MATCHER` at import; the phrase is now per instance (S6).
    assert not hasattr(matcher_module, "MATCHER")
