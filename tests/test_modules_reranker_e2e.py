from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from justrag.connectors import registry
from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.reranker.module import RerankerImpactAnalyzer


class _FakeReranker:
    provider = "bge"
    model = "bge-reranker-base"
    is_local = True

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        if "baseline" in query.lower():
            return [0.9, 0.1, 0.2]
        return [0.2, 0.9, 0.1]

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float:
        _ = n_pairs
        _ = avg_passage_tokens
        return 0.0


def _build_context():
    root = Path("tests/fixtures/phase9").resolve()
    cfg = load_config(root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries)
    gt = load_ground_truth(cfg.evaluation.ground_truth)
    ctx = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="phase9-e2e",
        started_at=datetime.now(timezone.utc),
    )
    object.__setattr__(
        ctx,
        "scratch",
        {
            "retrieval_traces": [
                {
                    "query_id": "q1",
                    "query_text": "baseline query",
                    "retrieved": [
                        {"chunk_id": "doc-1", "text": "wrong"},
                        {"chunk_id": "doc-0", "text": "right"},
                        {"chunk_id": "doc-2", "text": "other"},
                    ],
                    "relevant_chunk_ids": ["doc-0"],
                },
                {
                    "query_id": "q2",
                    "query_text": "second query",
                    "retrieved": [
                        {"chunk_id": "doc-0", "text": "wrong"},
                        {"chunk_id": "doc-1", "text": "right"},
                        {"chunk_id": "doc-2", "text": "other"},
                    ],
                    "relevant_chunk_ids": ["doc-1"],
                },
            ]
        },
    )
    return ctx


def test_reranker_analyzer_consumes_traces_and_emits_metrics(monkeypatch) -> None:
    monkeypatch.setattr(registry, "make_reranker", lambda cfg: _FakeReranker())
    ctx = _build_context()
    result = asyncio.run(RerankerImpactAnalyzer().run(ctx))
    assert result.module == "reranker"
    assert "mrr" in result.metrics
    assert result.artefacts.candidates
    assert all(row.reranker.provider != "none" for row in result.artefacts.candidates)
    assert ctx.scratch.get("latency_step_samples", {}).get("rerank")


def test_reranker_standalone_fallback_runs_without_traces(monkeypatch) -> None:
    monkeypatch.setattr(registry, "make_reranker", lambda cfg: _FakeReranker())
    ctx = _build_context()
    object.__setattr__(ctx, "scratch", {})
    object.__setattr__(
        ctx,
        "chunk_store",
        {
            "doc-0": type("Chunk", (), {"id": "doc-0", "text": "baseline right answer"})(),
            "doc-1": type("Chunk", (), {"id": "doc-1", "text": "other distractor"})(),
        },
    )
    result = asyncio.run(RerankerImpactAnalyzer().run(ctx))
    assert result.module == "reranker"
    assert result.metrics["mrr"] >= 0.0
    assert any("quick retrieval fallback" in warning.message.lower() for warning in result.warnings)
