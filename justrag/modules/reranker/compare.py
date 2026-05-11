from __future__ import annotations

from .models import RerankerRunResult


def compute_deltas(baseline: RerankerRunResult, candidates: list[RerankerRunResult]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in candidates:
        out[row.reranker.slug] = {
            "ndcg_at_5": row.metrics.ndcg_at_5 - baseline.metrics.ndcg_at_5,
            "recall_at_10": row.metrics.recall_at_10 - baseline.metrics.recall_at_10,
            "mrr": row.metrics.mrr - baseline.metrics.mrr,
        }
    return out


def pick_best_quality(candidates: list[RerankerRunResult], baseline: RerankerRunResult) -> RerankerRunResult:
    if not candidates:
        return baseline
    return sorted(candidates, key=lambda row: row.metrics.ndcg_at_5, reverse=True)[0]


def pick_best_value(candidates: list[RerankerRunResult], baseline: RerankerRunResult) -> RerankerRunResult:
    if not candidates:
        return baseline
    return sorted(
        candidates,
        key=lambda row: (row.metrics.ndcg_at_5 / max(row.latency_avg_ms, 1e-9)),
        reverse=True,
    )[0]


def pick_sla(candidates: list[RerankerRunResult], sla_p95_ms: float | None) -> RerankerRunResult | None:
    if sla_p95_ms is None:
        return None
    eligible = [row for row in candidates if row.latency_p95_ms <= sla_p95_ms]
    if not eligible:
        return None
    return sorted(eligible, key=lambda row: row.metrics.ndcg_at_5, reverse=True)[0]
