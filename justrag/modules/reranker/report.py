from __future__ import annotations

from justrag.core.results import Recommendation


def recommendation_for(
    *,
    current_slug: str,
    baseline_ndcg: float,
    sla_recommended,
    best_value,
) -> Recommendation | None:
    if sla_recommended is not None and sla_recommended.reranker.slug != current_slug:
        return Recommendation(
            module="reranker",
            summary=f"Switch reranker to {sla_recommended.reranker.slug}",
            rationale="Best quality candidate within configured latency SLA.",
            config_patch={
                "/reranker/provider": sla_recommended.reranker.provider,
                "/reranker/model": sla_recommended.reranker.model,
            },
            expected_delta={"ndcg_at_5": sla_recommended.metrics.ndcg_at_5 - baseline_ndcg},
            confidence=0.9,
            requires_full_rerun=False,
        )
    if best_value is not None and best_value.reranker.slug != current_slug:
        delta = best_value.metrics.ndcg_at_5 - baseline_ndcg
        if delta > 0.03:
            return Recommendation(
                module="reranker",
                summary=f"Switch reranker to {best_value.reranker.slug}",
                rationale="Best quality-per-latency reranker candidate.",
                config_patch={
                    "/reranker/provider": best_value.reranker.provider,
                    "/reranker/model": best_value.reranker.model,
                },
                expected_delta={"ndcg_at_5": delta},
                confidence=0.8,
                requires_full_rerun=False,
            )
    return None
