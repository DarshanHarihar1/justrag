from __future__ import annotations

import time

from justrag.core.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


async def rerank_one(connector, query: str, candidates: list[dict], top_n: int) -> tuple[list[dict], float]:
    passages = [row["text"] for row in candidates]
    started = time.perf_counter_ns()
    scores = await connector.rerank(query, passages)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    paired = []
    for idx, row in enumerate(candidates):
        score = float(scores[idx]) if idx < len(scores) else 0.0
        paired.append({**row, "score": score})
    paired.sort(key=lambda item: item["score"], reverse=True)
    for rank, row in enumerate(paired, start=1):
        row["rank"] = rank
    return paired[:top_n], elapsed_ms


def summarize_metrics(per_query_rows: list[dict]) -> dict[str, float]:
    if not per_query_rows:
        return {"ndcg_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0}
    nd = sum(row["ndcg_at_5"] for row in per_query_rows) / len(per_query_rows)
    rc = sum(row["recall_at_10"] for row in per_query_rows) / len(per_query_rows)
    rr = sum(row["mrr"] for row in per_query_rows) / len(per_query_rows)
    return {"ndcg_at_5": nd, "recall_at_10": rc, "mrr": rr}


def per_query_metrics(retrieved_ids: list[str], relevant_ids: set[str]) -> dict[str, float]:
    return {
        "ndcg_at_5": ndcg_at_k(retrieved_ids, relevant_ids, 5),
        "recall_at_10": recall_at_k(retrieved_ids, relevant_ids, 10),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
    }
