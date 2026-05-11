from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.chunking import sweep as chunk_sweep
from justrag.modules.chunking.module import ChunkingAnalyzer
from justrag.modules.embedding import module as embedding_module
from justrag.modules.embedding.models import EmbeddingHealth, EmbeddingRunResult
from justrag.modules.embedding.models import ModelKey
from justrag.modules.embedding.module import EmbeddingBenchmarker


class _FakeIndexFlatIP:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors = None

    def add(self, matrix) -> None:
        self.vectors = matrix

    def search(self, query, k: int):
        sims = self.vectors @ query[0]
        order = sims.argsort()[::-1][:k]
        return sims[order][None, :], order[None, :]


class _FakeFaiss:
    IndexFlatIP = _FakeIndexFlatIP


def _build_context():
    root = Path("tests/fixtures/phase5").resolve()
    cfg = load_config(root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries)
    gt = load_ground_truth(cfg.evaluation.ground_truth)
    return ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="phase6-e2e",
        started_at=datetime.now(timezone.utc),
    )


def test_embedding_ranking_stability(monkeypatch) -> None:
    monkeypatch.setattr(chunk_sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(chunk_sweep, "HAS_FAISS", True)
    monkeypatch.setattr(
        embedding_module,
        "_candidate_roster",
        lambda ctx: [ModelKey(provider="bge", model="bge-small-en-v1.5")],
    )

    async def _run_once():
        ctx = _build_context()
        await ChunkingAnalyzer().run(ctx)
        result = await EmbeddingBenchmarker().run(ctx)
        return result.artefacts.best.model.provider, result.artefacts.best.model.model

    first = asyncio.run(_run_once())
    second = asyncio.run(_run_once())
    assert first == second


def test_embedding_budget_midrun_keeps_partial_results(monkeypatch) -> None:
    monkeypatch.setattr(chunk_sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(chunk_sweep, "HAS_FAISS", True)
    monkeypatch.setattr(
        embedding_module,
        "_candidate_roster",
        lambda ctx: [
            ModelKey(provider="x", model="m1"),
            ModelKey(provider="x", model="m2"),
            ModelKey(provider="x", model="m3"),
        ],
    )
    async def fake_sample_vectors(ctx, chunks, model):
        return None

    monkeypatch.setattr(embedding_module, "_sample_vectors_for_kmeans", fake_sample_vectors)
    monkeypatch.setattr(embedding_module, "is_templated_model", lambda model: False)

    async def fake_eval(ctx, sampled_chunks, candidate, *, use_template):
        return EmbeddingRunResult(
            model=candidate,
            ndcg_at_5={"m1": 0.80, "m2": 0.79, "m3": 0.78}[candidate.model],
            recall_at_10=0.8,
            mrr=0.8,
            avg_latency_ms=1.0,
            cost_usd=0.06,
            is_local=True,
            prompt_template_used=use_template,
            health=EmbeddingHealth(
                intra_cosine_mean=0.0,
                intra_cosine_std=0.0,
                outlier_count=0,
                outlier_chunk_ids=[],
                query_doc_alignment_mean=0.0,
                n_chunks_evaluated=len(sampled_chunks),
            ),
        )

    monkeypatch.setattr(embedding_module, "_evaluate_candidate", fake_eval)

    async def _run_once():
        ctx = _build_context()
        ctx.config.runtime.cost_budget_usd = 0.10
        await ChunkingAnalyzer().run(ctx)
        result = await EmbeddingBenchmarker().run(ctx)
        return result

    result = asyncio.run(_run_once())
    assert len(result.artefacts.runs) == 2
    assert "partial" in result.verdict.headline
