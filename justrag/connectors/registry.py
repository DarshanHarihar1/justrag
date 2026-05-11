from __future__ import annotations

from collections.abc import Callable

from justrag.core.config import EmbeddingConfig, RerankerConfig, VectorDBConfig

from .base import EmbedderConnector, RerankerConnector, VectorDBConnector

EmbedderFactory = Callable[[EmbeddingConfig], EmbedderConnector]
RerankerFactory = Callable[[RerankerConfig], RerankerConnector]
VectorDBFactory = Callable[[VectorDBConfig], VectorDBConnector]


class ConnectorRegistry:
    def __init__(self) -> None:
        self._embedders: dict[str, EmbedderFactory] = {}
        self._rerankers: dict[str, RerankerFactory] = {}
        self._vectordbs: dict[str, VectorDBFactory] = {}

    def register_embedder(self, provider: str, factory: EmbedderFactory) -> None:
        self._embedders[provider] = factory

    def register_vectordb(self, provider: str, factory: VectorDBFactory) -> None:
        self._vectordbs[provider] = factory

    def register_reranker(self, provider: str, factory: RerankerFactory) -> None:
        self._rerankers[provider] = factory

    def make_embedder(self, cfg: EmbeddingConfig) -> EmbedderConnector:
        try:
            factory = self._embedders[cfg.provider]
        except KeyError as exc:
            raise KeyError(f"No embedder registered for provider '{cfg.provider}'.") from exc
        return factory(cfg)

    def make_vectordb(self, cfg: VectorDBConfig) -> VectorDBConnector:
        try:
            factory = self._vectordbs[cfg.provider]
        except KeyError as exc:
            raise KeyError(f"No vector DB connector registered for provider '{cfg.provider}'.") from exc
        return factory(cfg)

    def make_reranker(self, cfg: RerankerConfig) -> RerankerConnector:
        try:
            factory = self._rerankers[cfg.provider]
        except KeyError as exc:
            raise KeyError(f"No reranker registered for provider '{cfg.provider}'.") from exc
        return factory(cfg)


registry = ConnectorRegistry()
