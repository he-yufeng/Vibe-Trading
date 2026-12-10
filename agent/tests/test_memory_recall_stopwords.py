"""Recall stopwords must load as strings, not YAML 1.1 booleans.

``memory.yaml`` lists ``no`` and ``on`` unquoted in the ``recall_stopwords``
flow sequence. PyYAML resolves both as YAML 1.1 booleans, so
``settings()["recall_stopwords"]`` holds ``False`` and ``True`` instead of the
two words. ``tokenize`` subtracts the stopword set from a set of string
tokens, so the words stayed recall tokens: a note that mentions "on"
anywhere was recalled by any question that contains "on" (for example
"How do I turn on dark mode?").
"""

from __future__ import annotations

import pytest

from src.memory import store as memory_store
from src.memory.recall import relevant_notes
from src.memory.store import MemoryStore

NOTE_NAME = "Holiday calendar"
NOTE_BODY = "US markets are closed on 2026-12-25 for Christmas."


def test_every_configured_stopword_is_a_string() -> None:
    stopwords = memory_store.settings().get("recall_stopwords") or []
    non_strings = [word for word in stopwords if not isinstance(word, str)]
    assert not non_strings, f"recall_stopwords parsed as non-strings: {non_strings!r}"


@pytest.mark.parametrize("word", ["no", "on"])
def test_boolean_like_stopwords_are_filtered_from_tokens(word: str) -> None:
    assert word not in memory_store.tokenize(f"does this {word} work")


def test_stopword_only_match_does_not_recall_a_note(tmp_path) -> None:
    mem = MemoryStore(tmp_path / "memory")
    mem.save(NOTE_NAME, NOTE_BODY, "context", source="user")

    assert relevant_notes(mem, "How do I turn on dark mode?") == []


def test_a_real_content_word_still_recalls_the_note(tmp_path) -> None:
    mem = MemoryStore(tmp_path / "memory")
    mem.save(NOTE_NAME, NOTE_BODY, "context", source="user")

    hits = relevant_notes(mem, "When is the market closed for Christmas?")
    assert [note.name for note in hits] == [NOTE_NAME]
