from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from justrag.connectors import registry
from justrag.core.results import ModuleResult, Verdict, Warning, WarningLevel
from justrag.core.verdict import verdict_for

from .candidates import BASELINE, resolve_candidates
from .compare import compute_deltas, pick_best_quality, pick_best_value, pick_sla
from .models import RerankerArtefacts, RerankerKey, RerankerMetrics, RerankerRunResult
from .report import recommendation_for
from .score import per_query_metrics, rerank_one, summarize_metrics


class RerankerImpactAnalyzer:
    name = "reranker"

    def supports(self, ctx) -> bool:
        return True

    def estimate_cost_usd(self, ctx) -> float:
        n_queries = min(len(ctx.queries), ctx.config.modules.reranker.n_eval_queries)
        n_pairs = n_queries * ctx.config.modules.reranker.candidate_set_top_n
        total = 0.0
        for candidate in resolve_candidates(ctx):
            if candidate.provider in {"bge", "none"}:
                continue
            connector = registry.make_reranker(
                ctx.config.reranker.model_copy(update={"provider": candidate.provider, "model": candidate.model})
            )
            total += connector.estimate_cost_usd(n_pairs=n_pairs, avg_passage_tokens=120)
        return total

    async def run(self, ctx) -> ModuleResult[RerankerArtefacts]:
        started_at = datetime.now(timezone.utc)
        warnings: list[Warning] = []
        traces = ctx.scratch.get("retrieval_traces")
        if traces is None:
            traces = _quick_retrieve(ctx, top_n=ctx.config.modules.reranker.candidate_set_top_n)
            warnings.append(
                Warning(
                    level=WarningLevel.INFO,
                    source="reranker",
                    message="No retrieval traces found; using quick retrieval fallback.",
                )
            )

        baseline_rows = []
        for trace in traces:
            retrieved_ids = [row["chunk_id"] for row in trace["retrieved"][: ctx.config.reranker.top_n]]
            relevant = set(trace.get("relevant_chunk_ids", []))
            baseline_rows.append(per_query_metrics(retrieved_ids, relevant))
        baseline_metrics = summarize_metrics(baseline_rows)
        baseline = RerankerRunResult(
            reranker=BASELINE,
            metrics=RerankerMetrics(**baseline_metrics),
            latency_avg_ms=0.0,
            latency_p95_ms=0.0,
            latency_p99_ms=0.0,
            cost_usd=0.0,
            cost_per_1k_pairs=0.0,
            n_pairs_scored=0,
        )

        candidate_results: list[RerankerRunResult] = []
        for candidate in resolve_candidates(ctx):
            if candidate.provider == "none":
                continue
            cfg = ctx.config.reranker.model_copy(update={"provider": candidate.provider, "model": candidate.model})
            connector = registry.make_reranker(cfg)
            per_query = []
            latencies: list[float] = []
            n_pairs = 0
            for trace in traces[: ctx.config.modules.reranker.n_eval_queries]:
                candidates = trace["retrieved"][: ctx.config.modules.reranker.candidate_set_top_n]
                reranked, latency_ms = await rerank_one(
                    connector,
                    trace["query_text"],
                    candidates,
                    ctx.config.reranker.top_n,
                )
                n_pairs += len(candidates)
                latencies.append(latency_ms)
                _record_rerank_latency(ctx, latency_ms)
                retrieved_ids = [row["chunk_id"] for row in reranked]
                relevant = set(trace.get("relevant_chunk_ids", []))
                per_query.append(per_query_metrics(retrieved_ids, relevant))
            metrics = summarize_metrics(per_query)
            arr = np.array(latencies, dtype="float64") if latencies else np.array([0.0], dtype="float64")
            total_cost = connector.estimate_cost_usd(n_pairs=n_pairs, avg_passage_tokens=120)
            candidate_results.append(
                RerankerRunResult(
                    reranker=RerankerKey(provider=candidate.provider, model=candidate.model),
                    metrics=RerankerMetrics(**metrics),
                    latency_avg_ms=float(np.mean(arr)),
                    latency_p95_ms=float(np.percentile(arr, 95)),
                    latency_p99_ms=float(np.percentile(arr, 99)),
                    cost_usd=total_cost,
                    cost_per_1k_pairs=(total_cost / n_pairs * 1000.0) if n_pairs else 0.0,
                    n_pairs_scored=n_pairs,
                )
            )

        if not candidate_results:
            warnings.append(
                Warning(
                    level=WarningLevel.CRITICAL,
                    source="reranker",
                    message="All reranker candidates failed to run.",
                )
            )
            artefacts = RerankerArtefacts(
                baseline=baseline,
                best_quality=baseline,
                best_value=baseline,
                sla_recommended=None,
                latency_budget_p95_ms_target=ctx.config.modules.reranker.sla_p95_ms,
            )
            verdict = verdict_for("mrr", baseline.metrics.mrr, ctx.config.thresholds)
            return ModuleResult(
                module=self.name,
                started_at=started_at,
                duration_ms=0,
                verdict=Verdict(level=verdict.level, headline="reranker all candidates failed"),
                metrics={"mrr": baseline.metrics.mrr, "ndcg_at_5": baseline.metrics.ndcg_at_5, "recall_at_10": baseline.metrics.recall_at_10},
                artefacts=artefacts,
                warnings=warnings,
                recommendations=[],
                cost_usd=0.0,
            )

        deltas = compute_deltas(baseline, candidate_results)
        best_quality = pick_best_quality(candidate_results, baseline)
        best_value = pick_best_value(candidate_results, baseline)
        sla_rec = pick_sla(candidate_results, ctx.config.modules.reranker.sla_p95_ms)
        recommendation = recommendation_for(
            current_slug=_current_slug(ctx),
            baseline_ndcg=baseline.metrics.ndcg_at_5,
            sla_recommended=sla_rec,
            best_value=best_value,
        )
        artefacts = RerankerArtefacts(
            baseline=baseline,
            candidates=candidate_results,
            deltas=deltas,
            best_quality=best_quality,
            best_value=best_value,
            sla_recommended=sla_rec,
            latency_budget_p95_ms_target=ctx.config.modules.reranker.sla_p95_ms,
        )
        verdict = verdict_for("mrr", best_quality.metrics.mrr, ctx.config.thresholds)
        return ModuleResult(
            module=self.name,
            started_at=started_at,
            duration_ms=int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000),
            verdict=Verdict(level=verdict.level, headline=f"reranker best mrr={best_quality.metrics.mrr:.3f}"),
            metrics={
                "mrr": best_quality.metrics.mrr,
                "ndcg_at_5": best_quality.metrics.ndcg_at_5,
                "recall_at_10": best_quality.metrics.recall_at_10,
            },
            artefacts=artefacts,
            warnings=warnings,
            recommendations=[recommendation] if recommendation else [],
            cost_usd=sum(row.cost_usd for row in candidate_results),
        )


def _current_slug(ctx) -> str:
    if ctx.config.reranker.provider == "none":
        return "baseline"
    return f"{ctx.config.reranker.provider}/{ctx.config.reranker.model}"


def _zero_run(key: RerankerKey) -> RerankerRunResult:
    return RerankerRunResult(
        reranker=key,
        metrics=RerankerMetrics(ndcg_at_5=0.0, recall_at_10=0.0, mrr=0.0),
        latency_avg_ms=0.0,
        latency_p95_ms=0.0,
        latency_p99_ms=0.0,
        cost_usd=0.0,
        cost_per_1k_pairs=0.0,
        n_pairs_scored=0,
    )


def _quick_retrieve(ctx, *, top_n: int) -> list[dict]:
    chunks = list(ctx.chunk_store.values())
    traces: list[dict] = []
    for query in ctx.queries[: ctx.config.modules.reranker.n_eval_queries]:
        q_terms = set(query.text.lower().split())
        ranked = []
        for chunk in chunks:
            text = getattr(chunk, "text", "")
            score = float(len(q_terms & set(text.lower().split())))
            ranked.append({"chunk_id": chunk.id, "text": text, "score": score})
        ranked.sort(key=lambda row: row["score"], reverse=True)
        gt = ctx.ground_truth.entries.get(query.id) if ctx.ground_truth else None
        traces.append(
            {
                "query_id": query.id,
                "query_text": query.text,
                "retrieved": ranked[:top_n],
                "relevant_chunk_ids": list(gt.relevant_chunk_ids if gt else []),
            }
        )
    return traces


def _record_rerank_latency(ctx, latency_ms: float) -> None:
    bucket = ctx.scratch.setdefault("latency_step_samples", {})
    samples = bucket.setdefault("rerank", [])
    samples.append(float(latency_ms))
