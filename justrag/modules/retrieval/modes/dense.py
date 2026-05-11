from __future__ import annotations

from justrag.connectors.base import EmbedderConnector, VectorDBConnector

from ..budget import LatencyStopwatch
from ..models import RetrievedChunk


class DenseRetriever:
    def __init__(
        self,
        *,
        embedder: EmbedderConnector,
        vectordb: VectorDBConnector,
        chunk_lookup: dict[str, object],
        source_lookup: dict[str, str],
    ) -> None:
        self._embedder = embedder
        self._vectordb = vectordb
        self._chunks = chunk_lookup
        self._sources = source_lookup

    async def search(self, query_text: str, *, top_k: int, stopwatch: LatencyStopwatch) -> list[RetrievedChunk]:
        with stopwatch.step("embed_query"):
            query_vector = await self._embedder.embed_query(query_text)
        with stopwatch.step("vector_search"):
            hits = await self._vectordb.query(query_vector, top_k=top_k)
        with stopwatch.step("fetch_assemble"):
            rows: list[RetrievedChunk] = []
            for rank, hit in enumerate(hits, start=1):
                chunk = self._chunks.get(hit.chunk_id)
                text = getattr(chunk, "text", "")
                rows.append(
                    RetrievedChunk(
                        chunk_id=hit.chunk_id,
                        score=float(hit.score),
                        rank=rank,
                        text=text[:500],
                        source=self._sources.get(getattr(chunk, "doc_id", ""), getattr(chunk, "doc_id", "unknown")),
                    )
                )
            return rows
