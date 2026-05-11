from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.orchestrator import build_run_state, run_scan_dry
from justrag.core.results import ModuleResult, ScanContext, Verdict, VerdictLevel
from justrag.modules.retrieval.models import (
    FailureCluster,
    LatencyBreakdown,
    ModeMetrics,
    RetrievalArtefacts,
    RetrievalMode,
)
from justrag.modules.reranker.models import (
    RerankerArtefacts,
    RerankerKey,
    RerankerMetrics,
    RerankerRunResult,
)
from justrag.modules.vectordb.models import AnnAccuracy, LatencyMeasurement, VectorDBArtefacts, WarmColdProfile


def test_run_scan_dry_produces_stub_module_results(monkeypatch) -> None:
    monkeypatch.setattr("justrag.core.orchestrator.VectorDBProfiler.supports", lambda self, ctx: False)
    monkeypatch.setattr("justrag.core.orchestrator.RerankerImpactAnalyzer.supports", lambda self, ctx: False)
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    context = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="test-run",
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context)
    assert list(result.module_results.keys()) == ["chunking", "embedding", "vectordb", "retrieval", "reranker"]
    assert result.total_duration_ms > 0
    assert result.total_cost_usd == 0.0


def test_build_run_state_copies_effective_config() -> None:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    state = build_run_state(cfg)
    assert state.effective_config.chunking.chunk_size == cfg.chunking.chunk_size
    assert state.effective_config.embedding.model == cfg.embedding.model


def test_run_scan_dry_executes_vectordb_module(monkeypatch) -> None:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    async def _fake_run(self, ctx):
        _ = self
        _ = ctx
        return ModuleResult(
            module="vectordb",
            started_at=datetime.now(timezone.utc),
            duration_ms=1,
            verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
            metrics={"p95_warm_ms": 10.0, "ann_recall": 0.99},
            artefacts=VectorDBArtefacts(
                profile=WarmColdProfile(warm=LatencyMeasurement(p50_ms=1.0, p95_ms=10.0, p99_ms=12.0, mean_ms=5.0, n_queries=1)),
                ann=AnnAccuracy(n_queries=1, top_k=1, ann_recall=0.99, per_query_recall=[0.99]),
                db_provider="qdrant",
                collection_name="x",
                is_self_hosted=True,
            ),
            recommendations=[],
            cost_usd=0.0,
        )

    monkeypatch.setattr("justrag.core.orchestrator.VectorDBProfiler.supports", lambda self, ctx: True)
    monkeypatch.setattr("justrag.core.orchestrator.VectorDBProfiler.run", _fake_run)

    context = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="test-run",
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context, modules=["vectordb"])
    assert result.module_results["vectordb"].module == "vectordb"
    assert result.module_results["vectordb"].metrics["ann_recall"] == 0.99


def test_run_scan_dry_executes_retrieval_module(monkeypatch) -> None:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    async def _fake_run(self, ctx):
        _ = self
        _ = ctx
        return ModuleResult(
            module="retrieval",
            started_at=datetime.now(timezone.utc),
            duration_ms=1,
            verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
            metrics={"ndcg_at_5": 0.8, "recall_at_10": 0.8, "rr": 0.8},
            artefacts=RetrievalArtefacts(
                primary_mode=RetrievalMode.DENSE,
                per_mode_metrics={
                    RetrievalMode.DENSE: ModeMetrics(ndcg_at_5=0.8, recall_at_10=0.8, rr=0.8)
                },
                latency_breakdown=LatencyBreakdown(total_avg_ms=10.0, steps=[]),
                n_zero_recall=0,
                failure_clusters=[FailureCluster(pattern="other", n_queries=0, sample_query_ids=[], suggested_action="")],
                traces=[],
                best_mode=RetrievalMode.DENSE,
            ),
            recommendations=[],
            cost_usd=0.0,
        )

    monkeypatch.setattr("justrag.core.orchestrator.RetrievalScorer.supports", lambda self, ctx: True)
    monkeypatch.setattr("justrag.core.orchestrator.RetrievalScorer.run", _fake_run)

    context = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="test-run",
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context, modules=["retrieval"])
    assert result.module_results["retrieval"].module == "retrieval"
    assert result.module_results["retrieval"].metrics["ndcg_at_5"] == 0.8


def test_run_scan_dry_executes_reranker_module(monkeypatch) -> None:
    fixture_root = Path("tests/fixtures/phase3").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    async def _fake_run(self, ctx):
        _ = self
        _ = ctx
        base = RerankerRunResult(
            reranker=RerankerKey(provider="none", model=None),
            metrics=RerankerMetrics(ndcg_at_5=0.5, recall_at_10=0.5, mrr=0.5),
            latency_avg_ms=0.0,
            latency_p95_ms=0.0,
            latency_p99_ms=0.0,
            cost_usd=0.0,
            cost_per_1k_pairs=0.0,
            n_pairs_scored=0,
        )
        return ModuleResult(
            module="reranker",
            started_at=datetime.now(timezone.utc),
            duration_ms=1,
            verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
            metrics={"mrr": 0.5, "ndcg_at_5": 0.5, "recall_at_10": 0.5},
            artefacts=RerankerArtefacts(
                baseline=base,
                candidates=[base],
                deltas={},
                best_quality=base,
                best_value=base,
                sla_recommended=None,
                latency_budget_p95_ms_target=None,
            ),
            recommendations=[],
            cost_usd=0.0,
        )

    monkeypatch.setattr("justrag.core.orchestrator.RerankerImpactAnalyzer.supports", lambda self, ctx: True)
    monkeypatch.setattr("justrag.core.orchestrator.RerankerImpactAnalyzer.run", _fake_run)

    context = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="test-run",
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context, modules=["reranker"])
    assert result.module_results["reranker"].module == "reranker"
    assert result.module_results["reranker"].metrics["mrr"] == 0.5


def test_run_scan_dry_executes_judge_module(monkeypatch) -> None:
    fixture_root = Path("tests/fixtures/phase13").resolve()
    cfg = load_config(fixture_root / "justrag_answers_file.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    class _JudgeArtefactStub(BaseModel):
        aggregate: dict[str, float] = {"faithfulness": 0.9}

    async def _fake_run(self, ctx):
        _ = self
        _ = ctx
        return ModuleResult(
            module="judge",
            started_at=datetime.now(timezone.utc),
            duration_ms=1,
            verdict=Verdict(level=VerdictLevel.GOOD, headline="ok"),
            metrics={"faithfulness": 0.9, "hallucination_rate": 0.0},
            artefacts=_JudgeArtefactStub(),
            recommendations=[],
            cost_usd=0.0,
        )

    monkeypatch.setattr("justrag.core.orchestrator.JudgeEvaluator.supports", lambda self, ctx: True)
    monkeypatch.setattr("justrag.core.orchestrator.JudgeEvaluator.run", _fake_run)

    context = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="test-run",
        started_at=datetime.now(timezone.utc),
    )
    result = run_scan_dry(context, modules=["judge"])
    assert result.module_results["judge"].module == "judge"
