from __future__ import annotations

from justrag.core.config import RerankerConfig


class InMemoryReranker:
    provider = "none"
    model = None
    is_local = True

    def __init__(self, cfg: RerankerConfig) -> None:
        _ = cfg

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        q = query.lower()
        scores: list[float] = []
        for idx, passage in enumerate(passages):
            overlap = len(set(q.split()) & set(passage.lower().split()))
            scores.append(float(overlap + (1.0 / (idx + 1))))
        return scores

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float:
        _ = n_pairs
        _ = avg_passage_tokens
        return 0.0
