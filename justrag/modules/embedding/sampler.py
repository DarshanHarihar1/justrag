from __future__ import annotations

import numpy as np

from justrag.modules.chunking.models import Chunk


def representative_sample(
    chunks: list[Chunk],
    sample_size: int | None,
    vectors: np.ndarray | None = None,
    *,
    seed: int = 42,
    max_iters: int = 10,
) -> list[Chunk]:
    if sample_size is None or sample_size >= len(chunks):
        return list(chunks)
    if sample_size <= 0:
        return []
    if vectors is None or vectors.size == 0 or vectors.shape[0] != len(chunks):
        step = max(1, len(chunks) // sample_size)
        sampled = [chunks[idx] for idx in range(0, len(chunks), step)]
        return sampled[:sample_size]

    n = len(chunks)
    k = min(sample_size, n)
    matrix = vectors.astype("float32", copy=False)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    rng = np.random.default_rng(seed)
    centroids = matrix[rng.choice(n, size=k, replace=False)].copy()
    assignments = np.zeros(n, dtype=np.int64)

    for _ in range(max_iters):
        sims = matrix @ centroids.T
        new_assignments = np.argmax(sims, axis=1)
        if np.array_equal(new_assignments, assignments):
            break
        assignments = new_assignments
        for idx in range(k):
            members = matrix[assignments == idx]
            if members.size == 0:
                centroids[idx] = matrix[rng.integers(0, n)]
                continue
            center = np.mean(members, axis=0)
            denom = float(np.linalg.norm(center))
            centroids[idx] = center if denom == 0 else (center / denom)

    picked: list[int] = []
    used: set[int] = set()
    for idx in range(k):
        member_indices = np.where(assignments == idx)[0]
        if member_indices.size == 0:
            continue
        member_vectors = matrix[member_indices]
        centroid = centroids[idx]
        local = int(np.argmax(member_vectors @ centroid))
        chosen = int(member_indices[local])
        if chosen not in used:
            used.add(chosen)
            picked.append(chosen)

    if len(picked) < k:
        sims = matrix @ centroids.T
        priority = np.max(sims, axis=1)
        for idx in np.argsort(priority)[::-1]:
            i = int(idx)
            if i in used:
                continue
            used.add(i)
            picked.append(i)
            if len(picked) == k:
                break

    return [chunks[idx] for idx in picked[:k]]
