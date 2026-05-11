from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from justrag.core.config import VectorDBConfig

from ..base import IndexStats, QueryHit


class InMemoryVectorDB:
    provider = "inmem"
    is_local = True

    def __init__(self, cfg: VectorDBConfig) -> None:
        self.collection = cfg.collection

    async def query(
        self,
        vector: list[float],
        *,
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[QueryHit]:
        _ = vector
        _ = filter
        return [QueryHit(chunk_id=f"doc-{idx}", score=1.0 - (idx * 0.1)) for idx in range(top_k)]

    async def get_index_stats(self) -> IndexStats:
        return IndexStats(collection=self.collection, vectors_count=100, dimension=4)

    async def fetch_vectors_paginated(self) -> AsyncIterator[tuple[str, list[float]]]:
        for idx in range(5):
            yield (f"doc-{idx}", [float(idx)] * 4)

    def supports_ef_sweep(self) -> bool:
        return True

    async def get_ef_search(self) -> int:
        return 64

    async def set_ef_search(self, ef: int) -> None:
        _ = ef

    async def close(self) -> None:
        return None
