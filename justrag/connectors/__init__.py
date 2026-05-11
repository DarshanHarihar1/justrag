"""External provider connectors package."""

from justrag.connectors.embeddings.bge import BGEEmbedderStub
from justrag.connectors.embeddings.inmem import InMemoryEmbedder
from justrag.connectors.embeddings.openai import OpenAIEmbedder
from justrag.connectors.rerankers.bge import BGERerankerStub
from justrag.connectors.rerankers.cohere import CohereReranker
from justrag.connectors.rerankers.inmem import InMemoryReranker
from justrag.connectors.registry import registry
from justrag.connectors.vectordbs.inmem import InMemoryVectorDB
from justrag.connectors.vectordbs.qdrant import QdrantConnector

registry.register_embedder("openai", OpenAIEmbedder)
registry.register_embedder("bge", BGEEmbedderStub)
registry.register_embedder("inmem", InMemoryEmbedder)

registry.register_vectordb("qdrant", QdrantConnector)
registry.register_vectordb("inmem", InMemoryVectorDB)
registry.register_reranker("cohere", CohereReranker)
registry.register_reranker("bge", BGERerankerStub)
registry.register_reranker("none", InMemoryReranker)

__all__ = [
    "registry",
]
