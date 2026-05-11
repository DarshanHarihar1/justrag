from __future__ import annotations

import asyncio

from justrag.modules.reranker.compare import compute_deltas, pick_best_quality, pick_best_value
from justrag.modules.reranker.models import RerankerKey, RerankerMetrics, RerankerRunResult
from justrag.modules.reranker.score import rerank_one


def _run(key: RerankerKey, nd: float, rc: float, rr: float, lat: float) -> RerankerRunResult:
    return RerankerRunResult(
        reranker=key,
        metrics=RerankerMetrics(ndcg_at_5=nd, recall_at_10=rc, mrr=rr),
        latency_avg_ms=lat,
        latency_p95_ms=lat * 1.2,
        latency_p99_ms=lat * 1.4,
        cost_usd=0.0,
        cost_per_1k_pairs=0.0,
        n_pairs_scored=10,
    )


def test_compute_deltas_and_picks() -> None:
    baseline = _run(RerankerKey(provider="none", model=None), 0.4, 0.5, 0.3, 0.0)
    c1 = _run(RerankerKey(provider="bge", model="a"), 0.6, 0.5, 0.4, 30.0)
    c2 = _run(RerankerKey(provider="bge", model="b"), 0.55, 0.5, 0.38, 10.0)
    deltas = compute_deltas(baseline, [c1, c2])
    assert abs(deltas["bge/a"]["ndcg_at_5"] - 0.2) < 1e-9
    assert pick_best_quality([c1, c2], baseline).reranker.model == "a"
    assert pick_best_value([c1, c2], baseline).reranker.model == "b"


def test_rerank_one_reorders_by_score() -> None:
    class _Connector:
        async def rerank(self, query: str, passages: list[str]) -> list[float]:
            _ = query
            _ = passages
            return [0.1, 0.9, 0.2]

    rows, _ = asyncio.run(
        rerank_one(
            _Connector(),
            "q",
            [
                {"chunk_id": "a", "text": "a"},
                {"chunk_id": "b", "text": "b"},
                {"chunk_id": "c", "text": "c"},
            ],
            top_n=2,
        )
    )
    assert [row["chunk_id"] for row in rows] == ["b", "c"]
