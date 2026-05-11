from __future__ import annotations

from .models import CrossrefReport, JudgeQueryResult


def compute(judge_results: list[JudgeQueryResult], retrieval_metrics: dict[str, dict[str, float]]) -> CrossrefReport:
    pairs: list[tuple[float, float]] = []
    low_recall_hall = 0
    total_hall = 0
    for row in judge_results:
        faith = row.faithfulness.score if row.faithfulness else None
        recall = retrieval_metrics.get(row.query_id, {}).get("recall_at_10")
        if faith is not None and recall is not None:
            pairs.append((float(recall), float(faith)))
        if row.is_hallucination:
            total_hall += 1
            if recall is not None and recall < 0.7:
                low_recall_hall += 1
    if total_hall > 0 and low_recall_hall / total_hall >= 0.5:
        headline = "Hallucination correlates with low retrieval recall - fix retrieval first."
    elif pairs:
        headline = "Hallucinations are not strongly tied to retrieval recall."
    else:
        headline = "Cross-reference unavailable: missing retrieval traces."
    return CrossrefReport(
        correlation_recall_vs_faithfulness=None,
        n_queries=len(pairs),
        headline=headline,
    )
