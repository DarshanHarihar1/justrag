from __future__ import annotations

from typing import Protocol


class ChunkingStrategy(Protocol):
    name: str

    def split(self, text: str, *, chunk_size: int, overlap_pct: float) -> list[tuple[int, int, str]]:
        ...
