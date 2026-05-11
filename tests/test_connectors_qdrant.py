from __future__ import annotations

import asyncio

import respx
from httpx import Response

from justrag.connectors.vectordbs.qdrant import QdrantConnector
from justrag.core.config import VectorDBConfig


@respx.mock
def test_qdrant_query_and_stats() -> None:
    base = "http://localhost:6333"
    search_route = respx.post(f"{base}/collections/test_collection/points/search").mock(
        return_value=Response(
            200,
            json={"result": [{"id": "doc-1", "score": 0.9, "payload": {"source": "fixture"}}]},
        )
    )
    respx.get(f"{base}/collections/test_collection").mock(
        return_value=Response(
            200,
            json={"result": {"vectors_count": 12, "config": {"params": {"vectors": {"size": 3}}}}},
        )
    )

    connector = QdrantConnector(VectorDBConfig(provider="qdrant", url=base, collection="test_collection"))
    asyncio.run(connector.set_ef_search(128))
    hits = asyncio.run(connector.query([0.1, 0.2, 0.3], top_k=5))
    stats = asyncio.run(connector.get_index_stats())
    assert len(hits) == 1
    assert hits[0].chunk_id == "doc-1"
    assert stats.vectors_count == 12
    assert stats.dimension == 3
    assert connector.supports_ef_sweep() is True
    sent_body = search_route.calls[0].request.read().decode("utf-8")
    assert '"hnsw_ef":128' in sent_body


@respx.mock
def test_qdrant_remote_not_local() -> None:
    connector = QdrantConnector(
        VectorDBConfig(provider="qdrant", url="https://managed-qdrant.example.com", collection="test_collection")
    )
    assert connector.is_local is False


@respx.mock
def test_qdrant_fetch_vectors_paginated_and_close() -> None:
    async def _run() -> None:
        base = "http://localhost:6333"
        route = respx.post(f"{base}/collections/test_collection/points/scroll").mock(
            side_effect=[
                Response(
                    200,
                    json={
                        "result": {
                            "points": [{"id": "p1", "vector": [0.1, 0.2]}],
                            "next_page_offset": "p1",
                        }
                    },
                ),
                Response(
                    200,
                    json={
                        "result": {
                            "points": [{"id": "p2", "vector": [0.3, 0.4]}],
                            "next_page_offset": None,
                        }
                    },
                ),
            ]
        )
        connector = QdrantConnector(VectorDBConfig(provider="qdrant", url=base, collection="test_collection"))
        rows = [row async for row in connector.fetch_vectors_paginated()]
        assert rows == [("p1", [0.1, 0.2]), ("p2", [0.3, 0.4])]
        assert len(route.calls) == 2
        assert await connector.get_ef_search() == 64
        await connector.set_ef_search(80)
        assert await connector.get_ef_search() == 80
        await connector.close()

    asyncio.run(_run())
