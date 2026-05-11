from __future__ import annotations

from .models import EmbeddingRunResult


def select_best(runs: list[EmbeddingRunResult]) -> EmbeddingRunResult:
    return sorted(runs, key=lambda r: (-r.ndcg_at_5, -r.recall_at_10, -r.mrr))[0]


def select_best_value(runs: list[EmbeddingRunResult], *, epsilon: float = 0.03) -> EmbeddingRunResult:
    best = select_best(runs)
    floor = best.ndcg_at_5 - epsilon
    in_band = [run for run in runs if run.ndcg_at_5 >= floor]
    if not in_band:
        in_band = [best]
    return sorted(in_band, key=lambda r: (r.cost_usd, -r.ndcg_at_5, -r.recall_at_10, -r.mrr))[0]
