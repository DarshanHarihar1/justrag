from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from justrag.connectors import registry
from justrag.core.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from justrag.core.results import ModuleResult, Recommendation, Verdict, Warning, WarningLevel
from justrag.core.verdict import verdict_for

from .budget import LatencyStopwatch
from .failures import diagnose_zero_recall
from .models import ModeMetrics, QueryTrace, RetrievalArtefacts, RetrievalMode
from .modes import DenseRetriever, HybridRetriever, SparseRetriever
from .report import best_mode
from .trace import persist_traces


class RetrievalScorer:
    name = "retrieval"

    def supports(self, ctx) -> bool:
        return bool(ctx.queries and ctx.ground_truth and ctx.chunk_store)

    def estimate_cost_usd(self, ctx) -> float:
        _ = ctx
        return 0.0

    async def run(self, ctx) -> ModuleResult[RetrievalArtefacts]:
        started_at = datetime.now(timezone.utc)
        warnings: list[Warning] = []
        recommendations: list[Recommendation] = []
        top_k = ctx.config.retrieval.top_k
        primary_mode = RetrievalMode(ctx.config.retrieval.mode)
        configured_modes = [RetrievalMode(mode) for mode in ctx.config.modules.retrieval.compare_modes]
        query_subset = ctx.queries[: min(len(ctx.queries), ctx.config.modules.retrieval.n_eval_queries)]

        embedder = registry.make_embedder(ctx.config.embedding)
        vectordb = registry.make_vectordb(ctx.config.vectordb)
        chunk_lookup = dict(ctx.chunk_store)
        source_lookup = {
            doc.id: str(getattr(doc, "source_path", doc.id))
            for doc in getattr(ctx.corpus, "documents", [])
        }
        dense = DenseRetriever(
            embedder=embedder,
            vectordb=vectordb,
            chunk_lookup=chunk_lookup,
            source_lookup=source_lookup,
        )
        sparse = SparseRetriever(chunk_lookup, source_lookup)
        hybrid = HybridRetriever(
            fusion_weight=ctx.config.modules.retrieval.fusion_weight_dense,
            rrf_k=ctx.config.modules.retrieval.rrf_k,
        )

        per_mode_metrics: dict[RetrievalMode, ModeMetrics] = {}
        traces_by_mode: dict[RetrievalMode, list[QueryTrace]] = {}
        stopwatches: dict[RetrievalMode, LatencyStopwatch] = {}
        dense_cache: dict[str, list] = {}
        sparse_cache: dict[str, list] = {}
        dense_boundary_cache: dict[str, list] = {}
        sparse_boundary_cache: dict[str, list] = {}

        try:
            dense_watch = LatencyStopwatch()
            sparse_watch = LatencyStopwatch()
            boundary_k = max(top_k + 10, top_k * 2)
            for query in query_subset:
                dense_rows = await dense.search(query.text, top_k=top_k, stopwatch=dense_watch)
                sparse_rows = await sparse.search(query.text, top_k=top_k, stopwatch=sparse_watch)
                dense_cache[query.id] = dense_rows
                sparse_cache[query.id] = sparse_rows
                dense_boundary_cache[query.id] = await dense.search(query.text, top_k=boundary_k, stopwatch=dense_watch)
                sparse_boundary_cache[query.id] = await sparse.search(query.text, top_k=boundary_k, stopwatch=sparse_watch)

            for mode in configured_modes:
                stopwatch = LatencyStopwatch()
                stopwatches[mode] = stopwatch
                traces: list[QueryTrace] = []
                ndcgs: list[float] = []
                recalls: list[float] = []
                rrs: list[float] = []
                for query in query_subset:
                    if mode == RetrievalMode.DENSE:
                        rows = dense_cache[query.id]
                    elif mode == RetrievalMode.SPARSE:
                        rows = sparse_cache[query.id]
                    else:
                        with stopwatch.step("fuse"):
                            rows = hybrid.fuse(dense_cache[query.id], sparse_cache[query.id], top_k=top_k)
                    retrieved = [row.chunk_id for row in rows]
                    gt = ctx.ground_truth.entries.get(query.id) if ctx.ground_truth else None
                    relevant = set(gt.relevant_chunk_ids if gt else [])
                    nd = ndcg_at_k(retrieved, relevant, 5)
                    rc = recall_at_k(retrieved, relevant, 10)
                    rr = reciprocal_rank(retrieved, relevant)
                    ndcgs.append(nd)
                    recalls.append(rc)
                    rrs.append(rr)
                    relevant_text = {
                        chunk_id: chunk_lookup[chunk_id].text[:500]
                        for chunk_id in relevant
                        if chunk_id in chunk_lookup
                    }
                    traces.append(
                        QueryTrace(
                            query_id=query.id,
                            query_text=query.text,
                            mode=mode,
                            retrieved=rows,
                            relevant_chunk_ids=sorted(relevant),
                            relevant_chunk_text=relevant_text,
                            metrics={"ndcg_at_5": nd, "recall_at_10": rc, "rr": rr},
                            latency=(
                                dense_watch.latest()
                                if mode == RetrievalMode.DENSE
                                else sparse_watch.latest()
                                if mode == RetrievalMode.SPARSE
                                else stopwatch.latest()
                            ),
                        )
                    )

                per_mode_metrics[mode] = ModeMetrics(
                    ndcg_at_5=(sum(ndcgs) / len(ndcgs)) if ndcgs else 0.0,
                    recall_at_10=(sum(recalls) / len(recalls)) if recalls else 0.0,
                    rr=(sum(rrs) / len(rrs)) if rrs else 0.0,
                )
                traces_by_mode[mode] = traces

            best = best_mode(per_mode_metrics)
            primary_metrics = per_mode_metrics[primary_mode]
            primary_traces = traces_by_mode[primary_mode]
            failure_clusters = diagnose_zero_recall(primary_traces)
            n_zero_recall = sum(1 for trace in primary_traces if trace.metrics["recall_at_10"] == 0.0)
            latency_breakdown = (
                dense_watch.to_breakdown()
                if primary_mode == RetrievalMode.DENSE
                else sparse_watch.to_breakdown()
                if primary_mode == RetrievalMode.SPARSE
                else stopwatches[RetrievalMode.HYBRID].to_breakdown()
            )
            ctx.scratch["retrieval_traces"] = [trace.model_dump(mode="json") for trace in primary_traces]

            if (
                best != primary_mode
                and per_mode_metrics[best].ndcg_at_5 - primary_metrics.ndcg_at_5 > 0.03
            ):
                recommendations.append(
                    Recommendation(
                        module=self.name,
                        summary=f"Switch retrieval mode to {best.value}",
                        rationale="Mode comparison shows better retrieval quality on evaluation queries.",
                        config_patch={"/retrieval/mode": best.value},
                        expected_delta={
                            "ndcg_at_5": per_mode_metrics[best].ndcg_at_5 - primary_metrics.ndcg_at_5
                        },
                        confidence=0.85,
                        requires_full_rerun=False,
                    )
                )

            boundary_hits = 0
            failed = [trace for trace in primary_traces if trace.metrics["recall_at_10"] == 0.0]
            for trace in failed:
                gt = set(trace.relevant_chunk_ids)
                if primary_mode == RetrievalMode.DENSE:
                    boundary_rows = dense_boundary_cache.get(trace.query_id, [])
                elif primary_mode == RetrievalMode.SPARSE:
                    boundary_rows = sparse_boundary_cache.get(trace.query_id, [])
                else:
                    boundary_rows = hybrid.fuse(
                        dense_boundary_cache.get(trace.query_id, []),
                        sparse_boundary_cache.get(trace.query_id, []),
                        top_k=boundary_k,
                    )
                beyond = [row.chunk_id for row in boundary_rows[top_k:]]
                if any(chunk_id in gt for chunk_id in beyond):
                    boundary_hits += 1
            if failed and boundary_hits >= max(2, int(0.3 * len(failed))):
                recommended_top_k = top_k + max(5, top_k // 2)
                recommendations.append(
                    Recommendation(
                        module=self.name,
                        summary=f"Increase retrieval top_k to {recommended_top_k}",
                        rationale="Many zero-recall queries have relevant chunks just beyond the current cutoff.",
                        config_patch={"/retrieval/top_k": recommended_top_k},
                        expected_delta={"recall_at_10": boundary_hits / max(1, len(query_subset))},
                        confidence=0.75,
                        requires_full_rerun=False,
                    )
                )

            trace_path = (
                Path(ctx.cache_dir) / "runs" / ctx.run_id / "artefacts" / "retrieval" / "traces.jsonl"
            )
            if ctx.config.modules.retrieval.persist_traces:
                try:
                    persist_traces(trace_path, primary_traces)
                except Exception as exc:
                    warnings.append(
                        Warning(
                            level=WarningLevel.WARNING,
                            source="retrieval",
                            message=f"Failed to persist traces: {exc}",
                        )
                    )

            verdict = verdict_for("ndcg_at_5", primary_metrics.ndcg_at_5, ctx.config.thresholds)
            artefacts = RetrievalArtefacts(
                primary_mode=primary_mode,
                per_mode_metrics=per_mode_metrics,
                latency_breakdown=latency_breakdown,
                n_zero_recall=n_zero_recall,
                failure_clusters=failure_clusters,
                traces=primary_traces,
                best_mode=best,
            )
            return ModuleResult(
                module=self.name,
                started_at=started_at,
                duration_ms=int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000),
                verdict=Verdict(level=verdict.level, headline=f"retrieval ndcg_at_5={primary_metrics.ndcg_at_5:.3f}"),
                metrics={
                    "ndcg_at_5": primary_metrics.ndcg_at_5,
                    "recall_at_10": primary_metrics.recall_at_10,
                    "rr": primary_metrics.rr,
                },
                artefacts=artefacts,
                warnings=warnings,
                recommendations=recommendations,
                cost_usd=0.0,
            )
        finally:
            await vectordb.close()
