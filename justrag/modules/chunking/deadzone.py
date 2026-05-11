from __future__ import annotations

from .models import Chunk


def compute_dead_zone(chunks: list[Chunk], retrieved_chunk_ids: set[str]) -> tuple[list[str], float]:
    if not chunks:
        return [], 0.0
    dead = [chunk.id for chunk in chunks if chunk.id not in retrieved_chunk_ids]
    ratio = len(dead) / len(chunks)
    return dead, ratio
