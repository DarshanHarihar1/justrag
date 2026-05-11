from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.chunking.module import ChunkingAnalyzer
from justrag.modules.chunking import sweep


class _FakeIndexFlatIP:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._matrix: np.ndarray | None = None

    def add(self, matrix: np.ndarray) -> None:
        self._matrix = matrix

    def search(self, query: np.ndarray, k: int):
        assert self._matrix is not None
        sims = np.dot(self._matrix, query[0])
        order = np.argsort(-sims)[:k]
        scores = sims[order]
        return np.array([scores]), np.array([order])


class _FakeFaiss:
    IndexFlatIP = _FakeIndexFlatIP


def test_chunking_analyzer_e2e_fixture(monkeypatch) -> None:
    monkeypatch.setattr(sweep, "faiss", _FakeFaiss)
    monkeypatch.setattr(sweep, "HAS_FAISS", True)

    root = Path("tests/fixtures/phase5").resolve()
    cfg = load_config(root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None

    ctx = ScanContext(
        config=cfg,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="phase5-test",
        started_at=datetime.now(timezone.utc),
    )

    result = asyncio.run(ChunkingAnalyzer().run(ctx))
    assert result.module == "chunking"
    assert "ndcg_at_5" in result.metrics
    assert result.artefacts.best.params.strategy in {"fixed", "recursive", "sentence"}
    assert result.recommendations[0].config_patch["/chunking/chunk_size"] > 0
    assert result.recommendations[0].requires_full_rerun is True
