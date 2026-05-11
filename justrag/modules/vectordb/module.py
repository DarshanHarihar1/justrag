from __future__ import annotations

from datetime import datetime, timezone

from justrag.connectors import registry
from justrag.core.results import ModuleResult, Recommendation, Verdict, VerdictLevel, Warning, WarningLevel
from justrag.core.verdict import verdict_for

from .ann import ann_recall, exact_neighbors_for_queries, fetch_index_vectors
from .ef_sweep import run_ef_sweep
from .latency import measure_latency
from .models import AnnAccuracy, VectorDBArtefacts, WarmColdProfile
from .report import combine_verdicts


class VectorDBProfiler:
    name = "vectordb"

    def supports(self, ctx) -> bool:
        return bool(ctx.queries)

    def estimate_cost_usd(self, ctx) -> float:
        _ = ctx
        return 0.0

    async def run(self, ctx) -> ModuleResult[VectorDBArtefacts]:
        started_at = datetime.now(timezone.utc)
        connector = registry.make_vectordb(ctx.config.vectordb)
        embedder = registry.make_embedder(ctx.config.embedding)
        warnings: list[Warning] = []
        recommendations: list[Recommendation] = []
        top_k = ctx.config.retrieval.top_k
        is_self_hosted = bool(
            getattr(connector, "is_self_hosted", getattr(connector, "is_local", False))
        )

        try:
            stats = await connector.get_index_stats()
            if stats.vectors_count == 0:
                empty_artefacts = VectorDBArtefacts(
                    profile=WarmColdProfile(warm=await measure_latency(lambda _v: connector.query([], top_k=top_k), [], warmup=0)),
                    ann=AnnAccuracy(n_queries=0, top_k=top_k, ann_recall=0.0),
                    db_provider=connector.provider,
                    collection_name=connector.collection,
                    is_self_hosted=is_self_hosted,
                )
                return ModuleResult(
                    module=self.name,
                    started_at=started_at,
                    duration_ms=0,
                    verdict=Verdict(level=VerdictLevel.CRITICAL, headline="vectordb collection is empty"),
                    metrics={"p95_warm_ms": 0.0, "ann_recall": 0.0},
                    artefacts=empty_artefacts,
                    warnings=warnings,
                    recommendations=[],
                    cost_usd=0.0,
                )

            max_n = min(ctx.config.modules.vectordb.n_latency_queries, len(ctx.queries))
            workload = ctx.queries[:max_n]
            query_vectors = [await embedder.embed_query(query.text) for query in workload]

            profile = WarmColdProfile(
                warm=await measure_latency(
                    lambda vector: connector.query(vector, top_k=top_k),
                    query_vectors,
                    warmup=ctx.config.modules.vectordb.warmup_queries,
                )
            )

            ann_query_count = min(ctx.config.modules.vectordb.n_ann_queries, len(query_vectors))
            ann_query_vectors = query_vectors[:ann_query_count]

            try:
                ids, index_vectors = await fetch_index_vectors(connector)
            except Exception:
                ids = []
                index_vectors = None

            if index_vectors is None or index_vectors.size == 0:
                if ctx.chunk_store:
                    chunk_items = list(ctx.chunk_store.values())
                    ids = [chunk.id for chunk in chunk_items]
                    vectors = await embedder.embed_passages([chunk.text for chunk in chunk_items])
                    import numpy as np

                    matrix = np.array(vectors, dtype="float32")
                    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                    norms[norms == 0] = 1.0
                    index_vectors = matrix / norms
                    warnings.append(
                        Warning(
                            level=WarningLevel.WARNING,
                            source="vectordb",
                            message="Vector fetch unsupported; used local chunk embeddings for exact baseline.",
                        )
                    )
                else:
                    warnings.append(
                        Warning(
                            level=WarningLevel.WARNING,
                            source="vectordb",
                            message="Vector fetch unsupported and no chunk store available; ANN recall defaulted to zero.",
                        )
                    )
                    index_vectors = None

            exact_neighbors = (
                exact_neighbors_for_queries(ann_query_vectors, ids, index_vectors, top_k=top_k)
                if index_vectors is not None
                else {}
            )
            recalls = await ann_recall(connector, ann_query_vectors, exact_neighbors, top_k=top_k)
            ann = AnnAccuracy(
                n_queries=len(ann_query_vectors),
                top_k=top_k,
                ann_recall=float(sum(recalls) / len(recalls)) if recalls else 0.0,
                per_query_recall=recalls,
            )

            ef_rows: list = []
            recommended_ef = None
            current_ef = None
            if ctx.config.modules.vectordb.ef_sweep.enabled and connector.supports_ef_sweep():
                ef_rows, recommended_ef, current_ef = await run_ef_sweep(
                    connector,
                    ann_query_vectors,
                    exact_neighbors,
                    top_k=top_k,
                    warmup_queries=ctx.config.modules.vectordb.warmup_queries,
                    grid=ctx.config.modules.vectordb.ef_sweep.grid,
                )
                if recommended_ef is not None and current_ef is not None and recommended_ef != current_ef:
                    recommended_row = next((row for row in ef_rows if row.ef_search == recommended_ef), None)
                    recommendations.append(
                        Recommendation(
                            module=self.name,
                            summary=f"Set ef_search to {recommended_ef}",
                            rationale="Improves ANN recall/latency tradeoff based on sweep.",
                            config_patch={"/vectordb/extra/ef_search": recommended_ef},
                            expected_delta={
                                "ann_recall": max(
                                    0.0,
                                    (recommended_row.ann_recall - ann.ann_recall)
                                    if recommended_row is not None
                                    else 0.0,
                                )
                            },
                            confidence=0.9,
                            requires_full_rerun=False,
                        )
                    )

            v_latency = verdict_for("p95_warm_ms", profile.warm.p95_ms, ctx.config.thresholds)
            v_recall = verdict_for("ann_recall", ann.ann_recall, ctx.config.thresholds)
            final_verdict = combine_verdicts(v_latency, v_recall)

            artefacts = VectorDBArtefacts(
                profile=profile,
                ann=ann,
                ef_sweep=ef_rows,
                recommended_ef=recommended_ef,
                db_provider=connector.provider,
                collection_name=connector.collection,
                is_self_hosted=is_self_hosted,
            )
            return ModuleResult(
                module=self.name,
                started_at=started_at,
                duration_ms=int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000),
                verdict=final_verdict,
                metrics={"p95_warm_ms": profile.warm.p95_ms, "ann_recall": ann.ann_recall},
                artefacts=artefacts,
                warnings=warnings,
                recommendations=recommendations,
                cost_usd=0.0,
            )
        finally:
            await connector.close()
