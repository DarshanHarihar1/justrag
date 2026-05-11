from __future__ import annotations

import hashlib

from justrag.core.config import RerankerConfig


class BGERerankerStub:
    provider = "bge"
    is_local = True

    def __init__(self, cfg: RerankerConfig) -> None:
        self.model = cfg.model or "bge-reranker-base"

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        for passage in passages:
            key = f"{self.model}:{query}:{passage}".encode("utf-8")
            digest = hashlib.sha1(key).hexdigest()
            scores.append(int(digest[:8], 16) / 0xFFFFFFFF)
        return scores

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float:
        _ = n_pairs
        _ = avg_passage_tokens
        return 0.0
