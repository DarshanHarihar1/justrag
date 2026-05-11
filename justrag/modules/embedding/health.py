from __future__ import annotations

import numpy as np


def intra_cosine_stats(vectors: np.ndarray) -> tuple[float, float]:
    if vectors.size == 0 or len(vectors) < 2:
        return 0.0, 0.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    sim = unit @ unit.T
    tri = sim[np.triu_indices(sim.shape[0], k=1)]
    if tri.size == 0:
        return 0.0, 0.0
    return float(np.mean(tri)), float(np.std(tri))


def outliers(vectors: np.ndarray, chunk_ids: list[str], sigma: float = 2.5) -> list[str]:
    if vectors.size == 0:
        return []
    centroid = np.mean(vectors, axis=0)
    dists = np.linalg.norm(vectors - centroid, axis=1)
    mu = float(np.mean(dists))
    sd = float(np.std(dists))
    if sd == 0:
        return []
    return [chunk_ids[i] for i, d in enumerate(dists) if d > mu + sigma * sd]


def query_doc_alignment(query_vectors: np.ndarray, relevant_doc_vectors: list[np.ndarray]) -> float:
    if query_vectors.size == 0 or not relevant_doc_vectors:
        return 0.0
    q = query_vectors / np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-12)
    scores: list[float] = []
    for idx, q_vec in enumerate(q):
        if idx >= len(relevant_doc_vectors):
            scores.append(0.0)
            continue
        docs = relevant_doc_vectors[idx]
        if docs.size == 0:
            scores.append(0.0)
            continue
        d = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
        sim = d @ q_vec
        scores.append(float(np.max(sim)))
    return float(np.mean(scores)) if scores else 0.0
