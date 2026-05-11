from __future__ import annotations

from justrag.modules.chunking.deadzone import compute_dead_zone
from justrag.modules.chunking.duplicates import find_semantic_duplicates
from justrag.modules.chunking.models import Chunk


def test_duplicate_detector_finds_normalized_duplicates() -> None:
    chunks = [
        Chunk(
            id="a",
            doc_id="d1",
            text="Hello world",
            strategy="fixed",
            chunk_size=10,
            overlap_pct=0.1,
            start_char=0,
            end_char=11,
        ),
        Chunk(
            id="b",
            doc_id="d1",
            text="hello   world",
            strategy="fixed",
            chunk_size=10,
            overlap_pct=0.1,
            start_char=12,
            end_char=24,
        ),
    ]
    pairs = find_semantic_duplicates(chunks)
    assert pairs == [("a", "b")]


def test_dead_zone_ratio() -> None:
    chunks = [
        Chunk(id="c1", doc_id="d1", text="x", strategy="fixed", chunk_size=10, overlap_pct=0.1, start_char=0, end_char=1),
        Chunk(id="c2", doc_id="d1", text="y", strategy="fixed", chunk_size=10, overlap_pct=0.1, start_char=1, end_char=2),
    ]
    dead, ratio = compute_dead_zone(chunks, {"c1"})
    assert dead == ["c2"]
    assert ratio == 0.5
