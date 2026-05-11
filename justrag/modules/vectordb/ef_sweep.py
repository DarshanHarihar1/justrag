from __future__ import annotations

from justrag.connectors.base import VectorDBConnector

from .ann import ann_recall
from .latency import measure_latency
from .models import EfSweepRow

DEFAULT_GRID = [32, 64, 128, 256]


def pick_recommended(rows: list[EfSweepRow], target_recall: float = 0.95) -> int | None:
    if not rows:
        return None
    candidates = [row for row in rows if row.ann_recall >= target_recall]
    if not candidates:
        return rows[-1].ef_search
    return sorted(candidates, key=lambda row: (row.p95_ms, row.p50_ms))[0].ef_search


async def run_ef_sweep(
    connector: VectorDBConnector,
    query_vectors: list[list[float]],
    exact_neighbors: dict[int, set[str]],
    *,
    top_k: int,
    warmup_queries: int,
    grid: list[int] | None = None,
) -> tuple[list[EfSweepRow], int | None, int | None]:
    if not connector.supports_ef_sweep():
        return [], None, None

    rows: list[EfSweepRow] = []
    original_ef = await connector.get_ef_search()
    values = grid or list(DEFAULT_GRID)
    try:
        for ef in values:
            await connector.set_ef_search(ef)
            lat = await measure_latency(
                lambda vector: connector.query(vector, top_k=top_k),
                query_vectors,
                warmup=warmup_queries,
            )
            recalls = await ann_recall(connector, query_vectors, exact_neighbors, top_k=top_k)
            rows.append(
                EfSweepRow(
                    ef_search=ef,
                    ann_recall=float(sum(recalls) / len(recalls)) if recalls else 0.0,
                    p95_ms=lat.p95_ms,
                    p50_ms=lat.p50_ms,
                )
            )
    finally:
        await connector.set_ef_search(original_ef)

    return rows, pick_recommended(rows), original_ef
