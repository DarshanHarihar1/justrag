from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from justrag.connectors import registry
from justrag.core.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from justrag.core.results import ModuleResult, Recommendation, Verdict, VerdictLevel

from .cost import budget_exceeded, estimate_preflight_cost_usd
from .health import intra_cosine_stats, outliers, query_doc_alignment
from .models import EmbeddingArtefacts, EmbeddingHealth, EmbeddingRunResult, ModelKey
from .report import select_best, select_best_value
from .templates import apply_template, is_templated_model
from .sampler import representative_sample


class EmbeddingBenchmarker:
    name = "embedding"

    def supports(self, ctx) -> bool:
        return bool(ctx.chunk_store and ctx.queries and ctx.ground_truth)

    def estimate_cost_usd(self, ctx) -> float:
        candidates = _candidate_roster(ctx)
        chunks = list(ctx.chunk_store.values())
        sampled = representative_sample(chunks, ctx.config.embedding.sample_size)
        return estimate_preflight_cost_usd(ctx.config, candidates, len(sampled) + len(ctx.queries))

    async def run(self, ctx) -> ModuleResult[EmbeddingArtefacts]:
        started_at = datetime.now(timezone.utc)
        chunks = list(ctx.chunk_store.values())
        candidates = _candidate_roster(ctx)
        current_model = ModelKey(provider=ctx.config.embedding.provider, model=ctx.config.embedding.model)

        sample_vectors = await _sample_vectors_for_kmeans(ctx, chunks, current_model)
        sampled = representative_sample(chunks, ctx.config.embedding.sample_size, vectors=sample_vectors)

        preflight = estimate_preflight_cost_usd(ctx.config, candidates, len(sampled) + len(ctx.queries))
        if budget_exceeded(ctx.config, preflight):
            artefacts = EmbeddingArtefacts(runs=[], best=_zero_run(), best_value=_zero_run(), sample_chunk_ids=[])
            return ModuleResult(
                module=self.name,
                started_at=started_at,
                duration_ms=0,
                verdict=Verdict(level=VerdictLevel.SKIPPED, headline="embedding benchmark skipped: budget exceeded"),
                metrics={"ndcg_at_5": 0.0, "recall_at_10": 0.0, "mrr": 0.0},
                artefacts=artefacts,
                recommendations=[],
                cost_usd=0.0,
            )

        runs: list[EmbeddingRunResult] = []
        template_gaps: dict[str, float] = {}
        sample_ids = [chunk.id for chunk in sampled]
        budget_limit = ctx.config.runtime.cost_budget_usd
        spent_usd = 0.0
        budget_hit = False
        for candidate in candidates:
            run = await _evaluate_candidate(ctx, sampled, candidate, use_template=False)
            runs.append(run)
            spent_usd += run.cost_usd

            if is_templated_model(candidate):
                templated = await _evaluate_candidate(ctx, sampled, candidate, use_template=True)
                spent_usd += templated.cost_usd
                template_key = f"{candidate.provider}:{candidate.model}"
                template_gap = templated.ndcg_at_5 - run.ndcg_at_5
                template_gaps[template_key] = template_gap
                templated.raw_ndcg_at_5 = run.ndcg_at_5
                templated.template_gap_ndcg_at_5 = template_gap
                runs.append(templated)

            if budget_limit is not None and spent_usd > budget_limit:
                budget_hit = True
                break

        if not runs:
            runs = [_zero_run()]

        best = select_best(runs)
        best_value = select_best_value(runs)
        current = next(
            (run for run in runs if run.model.provider == ctx.config.embedding.provider and run.model.model == ctx.config.embedding.model),
            best,
        )
        recommendation: list[Recommendation] = []
        if best.model.provider != ctx.config.embedding.provider or best.model.model != ctx.config.embedding.model:
            recommendation.append(
                Recommendation(
                    module="embedding",
                    summary=f"Switch embedding model to {best.model.provider}/{best.model.model}",
                    rationale="Selected model improves ranking quality on sampled chunk/query benchmark.",
                    config_patch={
                        "/embedding/provider": best.model.provider,
                        "/embedding/model": best.model.model,
                    },
                    expected_delta={
                        "ndcg_at_5": best.ndcg_at_5 - current.ndcg_at_5,
                        "recall_at_10": best.recall_at_10 - current.recall_at_10,
                    },
                    confidence=min(1.0, 0.5 + len(runs) * 0.1),
                    requires_full_rerun=True,
                )
            )

        artefacts = EmbeddingArtefacts(
            runs=runs,
            best=best,
            best_value=best_value,
            sample_chunk_ids=sample_ids,
            template_gaps=template_gaps,
        )
        verdict_level = VerdictLevel.GOOD if best.ndcg_at_5 >= 0.8 else VerdictLevel.WARNING if best.ndcg_at_5 >= 0.6 else VerdictLevel.CRITICAL
        if budget_hit:
            verdict_level = VerdictLevel.WARNING
        headline = f"best embedding ndcg_at_5={best.ndcg_at_5:.3f}"
        if budget_hit:
            headline = f"{headline} (partial: budget exceeded mid-run)"
        return ModuleResult(
            module=self.name,
            started_at=started_at,
            duration_ms=int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000),
            verdict=Verdict(level=verdict_level, headline=headline),
            metrics={"ndcg_at_5": best.ndcg_at_5, "recall_at_10": best.recall_at_10, "mrr": best.mrr},
            artefacts=artefacts,
            recommendations=recommendation,
            cost_usd=spent_usd,
        )


def _candidate_roster(ctx) -> list[ModelKey]:
    current = ModelKey(provider=ctx.config.embedding.provider, model=ctx.config.embedding.model)
    roster = [
        current,
        ModelKey(provider="openai", model="text-embedding-3-small"),
        ModelKey(provider="openai", model="text-embedding-3-large"),
        ModelKey(provider="bge", model="bge-small-en-v1.5"),
    ]
    seen: set[tuple[str, str]] = set()
    deduped: list[ModelKey] = []
    for item in roster:
        key = (item.provider, item.model)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


async def _evaluate_candidate(ctx, sampled_chunks, candidate: ModelKey, *, use_template: bool) -> EmbeddingRunResult:
    started = time.perf_counter()
    cfg = ctx.config.embedding.model_copy(update={"provider": candidate.provider, "model": candidate.model})
    embedder = registry.make_embedder(cfg)
    chunk_texts = [
        apply_template(candidate, "passage", chunk.text) if use_template else chunk.text
        for chunk in sampled_chunks
    ]
    chunk_vectors = np.array(await embedder.embed_passages(chunk_texts), dtype="float32")
    query_vectors = np.array(
        [
            await embedder.embed_query(apply_template(candidate, "query", query.text) if use_template else query.text)
            for query in ctx.queries
        ],
        dtype="float32",
    )

    retrieved_by_query: list[list[str]] = []
    for q_vec in query_vectors:
        sims = chunk_vectors @ q_vec
        order = np.argsort(-sims)[:10]
        retrieved_by_query.append([sampled_chunks[i].id for i in order])

    ndcg_scores: list[float] = []
    recall_scores: list[float] = []
    rr_scores: list[float] = []
    for query, retrieved in zip(ctx.queries, retrieved_by_query):
        gt = ctx.ground_truth.entries.get(query.id) if ctx.ground_truth else None
        relevant = set(gt.relevant_chunk_ids if gt else [])
        ndcg_scores.append(ndcg_at_k(retrieved, relevant, 5))
        recall_scores.append(recall_at_k(retrieved, relevant, 10))
        rr_scores.append(reciprocal_rank(retrieved, relevant))

    intra_mean, intra_std = intra_cosine_stats(chunk_vectors)
    outlier_ids = outliers(chunk_vectors, [chunk.id for chunk in sampled_chunks])
    vector_by_chunk_id = {chunk.id: chunk_vectors[idx] for idx, chunk in enumerate(sampled_chunks)}
    relevant_doc_vectors: list[np.ndarray] = []
    for query in ctx.queries:
        gt = ctx.ground_truth.entries.get(query.id) if ctx.ground_truth else None
        rel_ids = gt.relevant_chunk_ids if gt else []
        rel_vectors = [vector_by_chunk_id[chunk_id] for chunk_id in rel_ids if chunk_id in vector_by_chunk_id]
        if rel_vectors:
            relevant_doc_vectors.append(np.array(rel_vectors, dtype="float32"))
        else:
            relevant_doc_vectors.append(np.zeros((0, chunk_vectors.shape[1]), dtype="float32"))
    alignment = query_doc_alignment(query_vectors, relevant_doc_vectors)
    health = EmbeddingHealth(
        intra_cosine_mean=intra_mean,
        intra_cosine_std=intra_std,
        outlier_count=len(outlier_ids),
        outlier_chunk_ids=outlier_ids,
        query_doc_alignment_mean=alignment,
        n_chunks_evaluated=len(sampled_chunks),
    )

    cost_event = getattr(embedder, "last_cost_event", None)
    cost_usd = float(cost_event.usd) if cost_event else 0.0
    return EmbeddingRunResult(
        model=candidate,
        ndcg_at_5=float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        recall_at_10=float(np.mean(recall_scores)) if recall_scores else 0.0,
        mrr=float(np.mean(rr_scores)) if rr_scores else 0.0,
        avg_latency_ms=(time.perf_counter() - started) * 1000.0,
        cost_usd=cost_usd,
        is_local=getattr(embedder, "is_local", False),
        prompt_template_used=use_template,
        health=health,
    )


async def _sample_vectors_for_kmeans(ctx, chunks, model: ModelKey) -> np.ndarray | None:
    if not chunks:
        return None
    cfg = ctx.config.embedding.model_copy(update={"provider": model.provider, "model": model.model})
    embedder = registry.make_embedder(cfg)
    vectors = await embedder.embed_passages([chunk.text for chunk in chunks])
    if not vectors:
        return None
    return np.array(vectors, dtype="float32")


def _zero_run() -> EmbeddingRunResult:
    return EmbeddingRunResult(
        model=ModelKey(provider="none", model="none"),
        ndcg_at_5=0.0,
        recall_at_10=0.0,
        mrr=0.0,
        avg_latency_ms=0.0,
        cost_usd=0.0,
        is_local=True,
        prompt_template_used=False,
        health=EmbeddingHealth(
            intra_cosine_mean=0.0,
            intra_cosine_std=0.0,
            outlier_count=0,
            outlier_chunk_ids=[],
            query_doc_alignment_mean=0.0,
            n_chunks_evaluated=0,
        ),
    )
