from __future__ import annotations

import asyncio

from justrag.connectors.embeddings.inmem import InMemoryEmbedder
from justrag.connectors.vectordbs.inmem import InMemoryVectorDB
from justrag.core.config import EmbeddingConfig, VectorDBConfig


def test_inmemory_embedder_deterministic() -> None:
    connector = InMemoryEmbedder(EmbeddingConfig(provider="bge", model="fixture-model"))
    vectors = asyncio.run(connector.embed_passages(["a", "b"]))
    assert vectors == [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]


def test_inmemory_vectordb_behaviour() -> None:
    connector = InMemoryVectorDB(VectorDBConfig(provider="qdrant", collection="fixture"))
    hits = asyncio.run(connector.query([0.1], top_k=2))
    stats = asyncio.run(connector.get_index_stats())
    assert len(hits) == 2
    assert stats.collection == "fixture"
