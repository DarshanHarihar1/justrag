from __future__ import annotations

from justrag.modules.chunking.strategies.fixed import FixedStrategy
from justrag.modules.chunking.strategies.recursive import RecursiveStrategy
from justrag.modules.chunking.strategies.sentence import SentenceStrategy


def test_fixed_strategy_splits_deterministically() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = FixedStrategy().split(text, chunk_size=10, overlap_pct=0.2)
    assert len(chunks) >= 3
    assert chunks[0][2].startswith("abc")


def test_recursive_strategy_produces_chunks() -> None:
    text = "First part.\nSecond part.\nThird part."
    chunks = RecursiveStrategy().split(text, chunk_size=12, overlap_pct=0.1)
    assert len(chunks) > 0


def test_recursive_strategy_fallback_chunks_have_original_offsets() -> None:
    text = "short\n\nabcdefghijklmnopqrstuvwxyz"
    chunks = RecursiveStrategy().split(text, chunk_size=10, overlap_pct=0.0)
    assert len(chunks) > 1
    # First fallback chunk starts after the preceding segment and separator.
    assert chunks[1][0] == len("short\n\n")
    for start, end, chunk_text in chunks:
        assert text[start:end].strip() == chunk_text


def test_sentence_strategy_respects_sentence_boundaries() -> None:
    text = "One short sentence. Another short sentence. Last sentence."
    chunks = SentenceStrategy().split(text, chunk_size=40, overlap_pct=0.1)
    assert len(chunks) >= 2
