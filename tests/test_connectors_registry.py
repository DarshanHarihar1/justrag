from __future__ import annotations

from justrag.connectors import registry
from justrag.core.config import EmbeddingConfig, VectorDBConfig


def test_registry_builds_default_connectors() -> None:
    embedder = registry.make_embedder(EmbeddingConfig(provider="bge", model="bge-small-en-v1.5"))
    vectordb = registry.make_vectordb(VectorDBConfig(provider="qdrant", collection="test"))
    assert embedder.provider == "bge"
    assert vectordb.provider == "qdrant"


def test_registry_raises_for_unknown_provider() -> None:
    cfg = EmbeddingConfig.model_construct(provider="missing-provider", model="x")
    try:
        registry.make_embedder(cfg)
        assert False, "Expected missing provider to raise"
    except KeyError:
        assert True
