from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from pydantic import BaseModel, Field


class QueryHit(BaseModel):
    chunk_id: str
    score: float
    metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        # Backward-compatible accessor for older call sites.
        return self.chunk_id


class IndexStats(BaseModel):
    collection: str
    vectors_count: int
    dimension: int | None = None


class EmbedderConnector(Protocol):
    provider: str
    model: str
    is_local: bool

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        ...

    async def embed_query(self, text: str) -> list[float]:
        ...


class RerankerConnector(Protocol):
    provider: str
    model: str | None
    is_local: bool

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        ...

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float:
        ...


class VectorDBConnector(Protocol):
    provider: str
    collection: str
    is_local: bool

    async def query(
        self,
        vector: list[float],
        *,
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[QueryHit]:
        ...

    async def fetch_vectors_paginated(self) -> AsyncIterator[tuple[str, list[float]]]:
        ...

    def supports_ef_sweep(self) -> bool:
        ...

    async def get_ef_search(self) -> int:
        ...

    async def set_ef_search(self, ef: int) -> None:
        ...

    async def get_index_stats(self) -> IndexStats:
        ...

    async def close(self) -> None:
        ...
