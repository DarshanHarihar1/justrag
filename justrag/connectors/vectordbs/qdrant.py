from __future__ import annotations

import httpx
from collections.abc import AsyncIterator
from typing import Any

from justrag.core.config import VectorDBConfig
from justrag.core.errors import ConnectorError

from ..base import IndexStats, QueryHit
from ..retry import with_retry


class QdrantConnector:
    provider = "qdrant"

    def __init__(self, cfg: VectorDBConfig) -> None:
        self.collection = cfg.collection
        self._base_url = cfg.url or "http://localhost:6333"
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=20.0)
        self._ef_search = 64
        self.is_local = "localhost" in self._base_url or "127.0.0.1" in self._base_url
        self.is_self_hosted = self.is_local

    async def query(
        self,
        vector: list[float],
        *,
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[QueryHit]:
        async def request_once() -> list[QueryHit]:
            payload: dict[str, Any] = {"vector": vector, "limit": top_k}
            if self._ef_search > 0:
                # Apply sweep-controlled ANN setting to real Qdrant queries.
                payload["params"] = {"hnsw_ef": self._ef_search}
            if filter is not None:
                payload["filter"] = filter
            response = await self._client.post(
                f"/collections/{self.collection}/points/search",
                json=payload,
            )
            if response.status_code >= 400:
                raise ConnectorError(
                    f"Qdrant query failed: {response.status_code}",
                    code="connector.qdrant.query_failed",
                    remediation=response.text,
                )
            payload = response.json()
            return [
                QueryHit(
                    chunk_id=str(point["id"]),
                    score=float(point.get("score", 0.0)),
                    metadata={k: str(v) for k, v in point.get("payload", {}).items()},
                )
                for point in payload.get("result", [])
            ]

        return await with_retry(request_once)

    async def get_index_stats(self) -> IndexStats:
        async def request_once() -> IndexStats:
            response = await self._client.get(f"/collections/{self.collection}")
            if response.status_code >= 400:
                raise ConnectorError(
                    f"Qdrant stats failed: {response.status_code}",
                    code="connector.qdrant.stats_failed",
                    remediation=response.text,
                )
            result = response.json().get("result", {})
            vectors_count = int(result.get("vectors_count") or 0)
            dimension = None
            config = result.get("config", {})
            params = config.get("params", {}) if isinstance(config, dict) else {}
            if isinstance(params, dict) and params.get("vectors"):
                vectors_cfg = params["vectors"]
                if isinstance(vectors_cfg, dict):
                    size = vectors_cfg.get("size")
                    if isinstance(size, int):
                        dimension = size
            return IndexStats(collection=self.collection, vectors_count=vectors_count, dimension=dimension)

        return await with_retry(request_once)

    async def fetch_vectors_paginated(self) -> AsyncIterator[tuple[str, list[float]]]:
        offset: str | int | None = None
        while True:
            body: dict[str, Any] = {"with_vectors": True, "limit": 64}
            if offset is not None:
                body["offset"] = offset
            response = await self._client.post(
                f"/collections/{self.collection}/points/scroll",
                json=body,
            )
            if response.status_code >= 400:
                raise ConnectorError(
                    f"Qdrant vector fetch failed: {response.status_code}",
                    code="connector.qdrant.fetch_failed",
                    remediation=response.text,
                )
            result = response.json().get("result", {})
            points = result.get("points", [])
            for point in points:
                vector = point.get("vector") or []
                if isinstance(vector, list):
                    yield (str(point.get("id")), [float(x) for x in vector])
            offset = result.get("next_page_offset")
            if offset is None or not points:
                break

    def supports_ef_sweep(self) -> bool:
        return self.is_local

    async def get_ef_search(self) -> int:
        return self._ef_search

    async def set_ef_search(self, ef: int) -> None:
        self._ef_search = ef

    async def close(self) -> None:
        await self._client.aclose()
