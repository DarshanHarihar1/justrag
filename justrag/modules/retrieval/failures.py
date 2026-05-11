from __future__ import annotations

import re

from .models import FailureCluster, QueryTrace

SUGGESTED_ACTIONS = {
    "numeric": "Enable hybrid BM25 for exact number matching.",
    "temporal": "Enable hybrid BM25 and date-aware tokenization.",
    "oov": "Try a domain-tuned embedding model.",
    "paraphrase": "Increase top_k or apply reranking.",
    "other": "Inspect failing queries in visual query debugger.",
}


def _pattern(query_text: str) -> str:
    if re.search(r"\b\d{2,}\b", query_text):
        return "numeric"
    if re.search(r"\b(20\d{2}|q[1-4]|fy\d{2,4}|january|february|march)\b", query_text, re.I):
        return "temporal"
    if len(query_text.split()) > 12:
        return "paraphrase"
    if re.search(r"[A-Z]{3,}", query_text):
        return "oov"
    return "other"


def diagnose_zero_recall(traces: list[QueryTrace]) -> list[FailureCluster]:
    failing = [trace for trace in traces if trace.metrics.get("recall_at_10", 0.0) == 0.0]
    if not failing:
        return []

    buckets: dict[str, list[QueryTrace]] = {}
    for trace in failing:
        key = _pattern(trace.query_text)
        buckets.setdefault(key, []).append(trace)

    clusters: list[FailureCluster] = []
    for key, rows in buckets.items():
        if len(rows) >= 5 or (len(rows) / len(failing)) > 0.3:
            clusters.append(
                FailureCluster(
                    pattern=key,
                    n_queries=len(rows),
                    sample_query_ids=[row.query_id for row in rows[:5]],
                    suggested_action=SUGGESTED_ACTIONS.get(key, SUGGESTED_ACTIONS["other"]),
                )
            )
            for row in rows:
                row.diagnosis = key
    if not clusters:
        clusters.append(
            FailureCluster(
                pattern="other",
                n_queries=len(failing),
                sample_query_ids=[row.query_id for row in failing[:5]],
                suggested_action=SUGGESTED_ACTIONS["other"],
            )
        )
    return clusters
