from __future__ import annotations

import asyncio

import numpy as np

from justrag.modules.vectordb.ann import ann_recall, exact_neighbors_for_queries
from justrag.modules.vectordb.ef_sweep import pick_recommended
from justrag.modules.vectordb.latency import measure_latency
from justrag.modules.vectordb.models import EfSweepRow


def test_measure_latency_returns_percentiles() -> None:
    calls: list[int] = []

    async def _fn(vector: list[float]) -> None:
        calls.append(int(vector[0]))

    measurement = asyncio.run(measure_latency(_fn, [[1.0], [2.0], [3.0]], warmup=1))
    assert measurement.n_queries == 3
    assert measurement.p50_ms >= 0.0
    assert measurement.p95_ms >= measurement.p50_ms


def test_exact_neighbors_and_ann_recall() -> None:
    ids = ["a", "b", "c"]
    matrix = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]], dtype="float32")
    queries = [[1.0, 0.0], [0.0, 1.0]]
    exact = exact_neighbors_for_queries(queries, ids, matrix, top_k=1)

    class _Connector:
        async def query(self, vector, *, top_k, filter=None):
            _ = filter
            if vector[0] > vector[1]:
                return [type("Hit", (), {"chunk_id": "a"})()]
            return [type("Hit", (), {"chunk_id": "c"})()]

    recalls = asyncio.run(ann_recall(_Connector(), queries, exact, top_k=1))
    assert recalls == [1.0, 1.0]


def test_pick_recommended_prefers_fastest_above_target() -> None:
    rows = [
        EfSweepRow(ef_search=32, ann_recall=0.93, p95_ms=20.0, p50_ms=10.0),
        EfSweepRow(ef_search=64, ann_recall=0.96, p95_ms=18.0, p50_ms=9.0),
        EfSweepRow(ef_search=128, ann_recall=0.98, p95_ms=25.0, p50_ms=12.0),
    ]
    assert pick_recommended(rows, target_recall=0.95) == 64
