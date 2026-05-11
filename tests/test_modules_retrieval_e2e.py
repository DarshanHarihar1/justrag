from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

from justrag.connectors import registry
from justrag.connectors.base import QueryHit
from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.chunking import sweep as chunk_sweep
from justrag.modules.chunking.module import ChunkingAnalyzer
from justrag.modules.retrieval.module import RetrievalScorer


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

    async def embed_query(self, text):
        if "sparse" in text.lower():
            return [0.0, 1.0]
        return [1.0, 0.0]

    async def embed_passages(self, texts):
        return [[1.0, 0.0] if "dense" in t.lower() else [0.0, 1.0] for t in texts]


class _FakeVectorDB:
    provider = "qdrant"
    collection = "phase8_fixture"
    is_local = True
    query_calls = 0

    async def query(self, vector, *, top_k, filter=None):
        _ = filter
        self.query_calls += 1
        if vector[0] >= vector[1]:
            return [QueryHit(chunk_id="doc-0", score=0.9), QueryHit(chunk_id="doc-1", score=0.8)][:top_k]
        return [QueryHit(chunk_id="doc-1", score=0.9), QueryHit(chunk_id="doc-0", score=0.8)][:top_k]

    async def close(self):
        return None


def _build_context():
    root = Path("tests/fixtures/phase8").resolve()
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
        run_id="phase8-e2e",
        started_at=datetime.now(timezone.utc),
    )


def test_retrieval_scorer_outputs_metrics_and_traces(monkeypatch) -> None:
    monkeypatch.setattr(chunk_sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(chunk_sweep, "HAS_FAISS", True)
    monkeypatch.setattr(registry, "make_embedder", lambda cfg: _FakeEmbedder())
    vectordb = _FakeVectorDB()
    monkeypatch.setattr(registry, "make_vectordb", lambda cfg: vectordb)

    async def _run():
        ctx = _build_context()
        await ChunkingAnalyzer().run(ctx)
        doc_id = ctx.corpus.documents[0].id
        object.__setattr__(
            ctx,
            "chunk_store",
            {
                "doc-0": type("Chunk", (), {"id": "doc-0", "doc_id": doc_id, "text": "dense retrieval mode"})(),
                "doc-1": type("Chunk", (), {"id": "doc-1", "doc_id": doc_id, "text": "sparse retrieval mode"})(),
            },
        )
        result = await RetrievalScorer().run(ctx)
        return result, ctx

    result, ctx = asyncio.run(_run())
    assert result.module == "retrieval"
    assert "ndcg_at_5" in result.metrics
    assert result.artefacts.primary_mode.value == "dense"
    assert ctx.scratch.get("retrieval_traces")
    assert result.artefacts.traces[0].retrieved[0].source.endswith("doc1.txt")
    assert vectordb.query_calls == 4
