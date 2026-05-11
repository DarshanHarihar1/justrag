from __future__ import annotations

import hashlib

from justrag.core.config import EmbeddingConfig


class BGEEmbedderStub:
    provider = "bge"
    is_local = True

    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.model = cfg.model
        self.last_cost_event = None

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([byte / 255.0 for byte in digest[:16]])
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_passages([text])
        return vectors[0] if vectors else []
