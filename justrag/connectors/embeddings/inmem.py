from __future__ import annotations

from justrag.core.config import EmbeddingConfig


class InMemoryEmbedder:
    provider = "inmem"
    is_local = True

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.model = cfg.model
        self.last_cost_event = None

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[float(i + 1)] * 4 for i, _ in enumerate(texts)]

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_passages([text])
        return vectors[0] if vectors else []
