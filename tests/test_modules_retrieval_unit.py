from __future__ import annotations

from justrag.modules.retrieval.failures import diagnose_zero_recall
from justrag.modules.retrieval.models import QueryTrace, RetrievedChunk, RetrievalMode
from justrag.modules.retrieval.modes.hybrid import reciprocal_rank_fusion
from justrag.modules.retrieval.modes.sparse import SparseRetriever


def test_sparse_retriever_orders_term_matches() -> None:
    chunk_lookup = {
        "c1": type("Chunk", (), {"id": "c1", "doc_id": "d1", "text": "alpha beta gamma"})(),
        "c2": type("Chunk", (), {"id": "c2", "doc_id": "d2", "text": "alpha alpha"})(),
    }
    retriever = SparseRetriever(chunk_lookup, {"d1": "doc/a.txt", "d2": "doc/b.txt"})
    stopwatch = type("S", (), {"step": lambda self, name: __import__("contextlib").nullcontext()})()
    rows = __import__("asyncio").run(retriever.search("alpha alpha", top_k=2, stopwatch=stopwatch))
    assert rows[0].chunk_id == "c2"
    assert rows[0].source == "doc/b.txt"


def test_rrf_fusion_is_deterministic() -> None:
    dense = [
        RetrievedChunk(chunk_id="a", score=1.0, rank=1, text="a", source="d1"),
        RetrievedChunk(chunk_id="b", score=0.8, rank=2, text="b", source="d2"),
    ]
    sparse = [
        RetrievedChunk(chunk_id="b", score=2.0, rank=1, text="b", source="d2"),
        RetrievedChunk(chunk_id="c", score=1.0, rank=2, text="c", source="d3"),
    ]
    fused = reciprocal_rank_fusion(dense, sparse, top_k=3)
    assert [row.chunk_id for row in fused] == ["b", "a", "c"]


def test_failure_diagnosis_clusters_zero_recall() -> None:
    traces = [
        QueryTrace(
            query_id="q1",
            query_text="FY2024 revenue 1200?",
            mode=RetrievalMode.DENSE,
            retrieved=[],
            relevant_chunk_ids=[],
            metrics={"ndcg_at_5": 0.0, "recall_at_10": 0.0, "rr": 0.0},
            latency={},
        ),
        QueryTrace(
            query_id="q2",
            query_text="FY2025 forecast 1300?",
            mode=RetrievalMode.DENSE,
            retrieved=[],
            relevant_chunk_ids=[],
            metrics={"ndcg_at_5": 0.0, "recall_at_10": 0.0, "rr": 0.0},
            latency={},
        ),
    ]
    clusters = diagnose_zero_recall(traces)
    assert clusters
