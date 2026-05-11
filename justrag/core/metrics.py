from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    window = _dedupe_preserve_order(retrieved)[:k]
    if not window:
        return 0.0
    hits = sum(1 for doc_id in window if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    hits = sum(1 for doc_id in _dedupe_preserve_order(retrieved)[:k] if doc_id in relevant)
    return hits / len(relevant)


def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return 1.0 if any(doc_id in relevant for doc_id in _dedupe_preserve_order(retrieved)[:k]) else 0.0


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for idx, doc_id in enumerate(_dedupe_preserve_order(retrieved), start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str] | dict[str, int], k: int) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    deduped = _dedupe_preserve_order(retrieved)
    if isinstance(relevant, set):
        grades = {doc_id: 1 for doc_id in relevant}
    else:
        grades = {doc_id: max(0, int(score)) for doc_id, score in relevant.items()}
    if not grades:
        return 0.0

    def gain(rank: int, rel_score: int) -> float:
        return (2**rel_score - 1) / math.log2(rank + 1)

    dcg = 0.0
    for rank, doc_id in enumerate(deduped[:k], start=1):
        dcg += gain(rank, grades.get(doc_id, 0))

    ideal_scores = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(gain(rank, rel) for rank, rel in enumerate(ideal_scores, start=1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


@dataclass(frozen=True)
class MetricBundle:
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    hit_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    mrr: float


def aggregate(per_query_results: Iterable[dict[str, float]], k_values: list[int]) -> MetricBundle:
    counts = 0
    precision_totals: dict[int, float] = defaultdict(float)
    recall_totals: dict[int, float] = defaultdict(float)
    hit_totals: dict[int, float] = defaultdict(float)
    ndcg_totals: dict[int, float] = defaultdict(float)
    mrr_total = 0.0

    for row in per_query_results:
        counts += 1
        mrr_total += float(row.get("mrr", 0.0))
        for k in k_values:
            precision_totals[k] += float(row.get(f"precision_at_{k}", 0.0))
            recall_totals[k] += float(row.get(f"recall_at_{k}", 0.0))
            hit_totals[k] += float(row.get(f"hit_at_{k}", 0.0))
            ndcg_totals[k] += float(row.get(f"ndcg_at_{k}", 0.0))

    if counts == 0:
        zeroes = {k: 0.0 for k in k_values}
        return MetricBundle(
            precision_at_k=zeroes,
            recall_at_k=zeroes,
            hit_at_k=zeroes,
            ndcg_at_k=zeroes,
            mrr=0.0,
        )

    return MetricBundle(
        precision_at_k={k: precision_totals[k] / counts for k in k_values},
        recall_at_k={k: recall_totals[k] / counts for k in k_values},
        hit_at_k={k: hit_totals[k] / counts for k in k_values},
        ndcg_at_k={k: ndcg_totals[k] / counts for k in k_values},
        mrr=mrr_total / counts,
    )
