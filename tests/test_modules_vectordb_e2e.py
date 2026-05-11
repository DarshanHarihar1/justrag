from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from justrag.connectors import registry
from justrag.connectors.base import IndexStats, QueryHit
from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.chunking import sweep as chunk_sweep
from justrag.modules.chunking.module import ChunkingAnalyzer
from justrag.modules.vectordb.models import EfSweepRow
from justrag.modules.vectordb.module import VectorDBProfiler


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


class _FakeEmbedder:
    provider = "bge"
    model = "bge-small-en-v1.5"
    is_local = True

    async def embed_passages(self, texts):
        return [[1.0, 0.0] if "warm latency" in text.lower() else [0.0, 1.0] for text in texts]

    async def embed_query(self, text):
        if "profile" in text.lower():
            return [1.0, 0.0]
        return [0.0, 1.0]


class _FakeVectorDB:
    provider = "qdrant"
    collection = "phase7_fixture"
    is_local = True

    def __init__(self) -> None:
        self._ef = 64
        self._vectors = {
            "doc-0": [1.0, 0.0],
            "doc-1": [0.0, 1.0],
        }
        self.is_self_hosted = True

    async def query(self, vector, *, top_k, filter=None):
        _ = filter
        if vector[0] >= vector[1]:
            return [QueryHit(chunk_id="doc-0", score=0.99)]
        return [QueryHit(chunk_id="doc-1", score=0.99)]

    async def get_index_stats(self):
        return IndexStats(collection=self.collection, vectors_count=2, dimension=2)

    async def fetch_vectors_paginated(self):
        for k, v in self._vectors.items():
            yield (k, v)

    def supports_ef_sweep(self):
        return True

    async def get_ef_search(self):
        return self._ef

    async def set_ef_search(self, ef):
        self._ef = ef

    async def close(self):
        return None


def _build_context():
    root = Path("tests/fixtures/phase7").resolve()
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
        run_id="phase7-e2e",
        started_at=datetime.now(timezone.utc),
    )


def test_vectordb_profiler_generates_metrics_and_recommendation(monkeypatch) -> None:
    monkeypatch.setattr(chunk_sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(chunk_sweep, "HAS_FAISS", True)
    monkeypatch.setattr(registry, "make_embedder", lambda cfg: _FakeEmbedder())
    monkeypatch.setattr(registry, "make_vectordb", lambda cfg: _FakeVectorDB())

    async def _run():
        ctx = _build_context()
        await ChunkingAnalyzer().run(ctx)
        return await VectorDBProfiler().run(ctx)

    result = asyncio.run(_run())
    assert result.module == "vectordb"
    assert "p95_warm_ms" in result.metrics
    assert "ann_recall" in result.metrics
    assert result.artefacts.db_provider == "qdrant"
    assert result.artefacts.recommended_ef in {32, 64}
    assert result.artefacts.is_self_hosted is True


def test_vectordb_recommendation_delta_uses_recommended_row(monkeypatch) -> None:
    class _TopologyMismatchVectorDB(_FakeVectorDB):
        is_local = True

        def __init__(self) -> None:
            super().__init__()
            self.is_self_hosted = False

    monkeypatch.setattr(chunk_sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(chunk_sweep, "HAS_FAISS", True)
    monkeypatch.setattr(registry, "make_embedder", lambda cfg: _FakeEmbedder())
    monkeypatch.setattr(registry, "make_vectordb", lambda cfg: _TopologyMismatchVectorDB())
    async def _fake_sweep(connector, query_vectors, exact_neighbors, **kwargs):
        _ = connector
        _ = query_vectors
        _ = exact_neighbors
        _ = kwargs
        return (
            [
                EfSweepRow(ef_search=32, ann_recall=0.85, p95_ms=8.0, p50_ms=4.0),
                EfSweepRow(ef_search=64, ann_recall=0.99, p95_ms=9.0, p50_ms=5.0),
            ],
            32,
            64,
        )

    monkeypatch.setattr("justrag.modules.vectordb.module.run_ef_sweep", _fake_sweep)

    async def _run():
        ctx = _build_context()
        await ChunkingAnalyzer().run(ctx)
        return await VectorDBProfiler().run(ctx)

    result = asyncio.run(_run())
    assert result.artefacts.is_self_hosted is False
    assert result.recommendations
    delta = result.recommendations[0].expected_delta["ann_recall"]
    recommended_row_delta = max(0.0, 0.85 - result.metrics["ann_recall"])
    last_row_delta = max(0.0, 0.99 - result.metrics["ann_recall"])
    assert abs(delta - recommended_row_delta) < 1e-9
    assert abs(delta - last_row_delta) > 1e-9
