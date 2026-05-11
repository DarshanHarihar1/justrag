from __future__ import annotations

import numpy as np

from justrag.connectors.base import VectorDBConnector


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


async def fetch_index_vectors(connector: VectorDBConnector) -> tuple[list[str], np.ndarray]:
    ids: list[str] = []
    vectors: list[list[float]] = []
    async for chunk_id, vector in connector.fetch_vectors_paginated():
        ids.append(chunk_id)
        vectors.append(vector)
    if not vectors:
        return [], np.zeros((0, 0), dtype="float32")
    matrix = np.array(vectors, dtype="float32")
    return ids, _normalize(matrix)


def exact_neighbors_for_queries(
    query_vectors: list[list[float]],
    ids: list[str],
    index_vectors: np.ndarray,
    *,
    top_k: int,
) -> dict[int, set[str]]:
    if not query_vectors or index_vectors.size == 0:
        return {}
    query_matrix = _normalize(np.array(query_vectors, dtype="float32"))
    sim = query_matrix @ index_vectors.T
    order = np.argsort(-sim, axis=1)[:, :top_k]
    return {idx: {ids[int(col)] for col in row} for idx, row in enumerate(order)}


async def ann_recall(
    connector: VectorDBConnector,
    query_vectors: list[list[float]],
    exact_neighbors: dict[int, set[str]],
    *,
    top_k: int,
) -> list[float]:
    recalls: list[float] = []
    for idx, query_vector in enumerate(query_vectors):
        exact = exact_neighbors.get(idx, set())
        if not exact:
            recalls.append(0.0)
            continue
        hits = await connector.query(query_vector, top_k=top_k)
        ann_ids = {hit.chunk_id for hit in hits}
        recalls.append(len(ann_ids & exact) / max(1, top_k))
    return recalls
