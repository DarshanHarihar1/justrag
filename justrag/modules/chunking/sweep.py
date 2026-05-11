from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from justrag.connectors import registry
from justrag.core.metrics import ndcg_at_k, recall_at_k

from .deadzone import compute_dead_zone
from .duplicates import find_semantic_duplicates
from .models import Chunk, ChunkingParams, ChunkingRunResult
from .strategies.fixed import FixedStrategy
from .strategies.recursive import RecursiveStrategy
from .strategies.sentence import SentenceStrategy

try:  # strict FAISS-only path
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None  # type: ignore


DEFAULT_GRID: list[ChunkingParams] = [
    ChunkingParams(strategy="fixed", chunk_size=128, overlap_pct=0.05),
    ChunkingParams(strategy="fixed", chunk_size=256, overlap_pct=0.05),
    ChunkingParams(strategy="fixed", chunk_size=512, overlap_pct=0.10),
    ChunkingParams(strategy="recursive", chunk_size=128, overlap_pct=0.05),
    ChunkingParams(strategy="recursive", chunk_size=256, overlap_pct=0.10),
    ChunkingParams(strategy="recursive", chunk_size=384, overlap_pct=0.10),
    ChunkingParams(strategy="recursive", chunk_size=512, overlap_pct=0.15),
    ChunkingParams(strategy="sentence", chunk_size=192, overlap_pct=0.05),
    ChunkingParams(strategy="sentence", chunk_size=256, overlap_pct=0.10),
    ChunkingParams(strategy="sentence", chunk_size=384, overlap_pct=0.10),
    ChunkingParams(strategy="sentence", chunk_size=512, overlap_pct=0.15),
]


def _strategy_for(name: str):
    if name == "fixed":
        return FixedStrategy()
    if name == "recursive":
        return RecursiveStrategy()
    if name == "sentence":
        return SentenceStrategy()
    raise KeyError(name)


def materialize_chunks(corpus, params: ChunkingParams) -> list[Chunk]:
    strategy = _strategy_for(params.strategy)
    chunks: list[Chunk] = []
    for doc in corpus.documents:
        pieces = strategy.split(doc.text, chunk_size=params.chunk_size, overlap_pct=params.overlap_pct)
        for idx, (start, end, text) in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{doc.id}:{idx}",
                    doc_id=doc.id,
                    text=text,
                    strategy=params.strategy,
                    chunk_size=params.chunk_size,
                    overlap_pct=params.overlap_pct,
                    start_char=start,
                    end_char=end,
                )
            )
    return chunks


HAS_FAISS = faiss is not None


async def evaluate_grid(
    context,
    grid: list[ChunkingParams] | None = None,
) -> tuple[
    list[ChunkingRunResult],
    dict[str, list[Chunk]],
    dict[str, list[tuple[str, str]]],
    dict[str, list[str]],
]:
    if not HAS_FAISS:
        raise RuntimeError("FAISS is required for Phase 5 chunking sweep.")
    embedder = registry.make_embedder(context.config.embedding)
    runs: list[ChunkingRunResult] = []
    chunks_by_key: dict[str, list[Chunk]] = {}
    dup_by_key: dict[str, list[tuple[str, str]]] = {}
    dead_by_key: dict[str, list[str]] = {}

    for params in (grid or DEFAULT_GRID):
        started = time.perf_counter()
        chunks = materialize_chunks(context.corpus, params)
        key = f"{params.strategy}:{params.chunk_size}:{params.overlap_pct}"
        chunks_by_key[key] = chunks
        duplicates = find_semantic_duplicates(chunks)
        dup_by_key[key] = duplicates
        if not chunks or not context.queries:
            runs.append(
                ChunkingRunResult(
                    params=params,
                    ndcg_at_5=0.0,
                    recall_at_10=0.0,
                    dead_zone_ratio=1.0 if chunks else 0.0,
                    dead_zone_count=len(chunks),
                    duplicate_pairs_count=len(duplicates),
                    n_chunks=len(chunks),
                    duration_ms=int((time.perf_counter() - started) * 1000),
                    chunk_ids=[c.id for c in chunks],
                )
            )
            dead_by_key[key] = [c.id for c in chunks]
            continue

        chunk_vectors = await embedder.embed_passages([c.text for c in chunks])
        mat = np.array(chunk_vectors, dtype="float32")
        index = faiss.IndexFlatIP(mat.shape[1])
        index.add(mat)

        ndcg_scores: list[float] = []
        recall_scores: list[float] = []
        retrieved_set: set[str] = set()
        for query in context.queries:
            q_vec = np.array([await embedder.embed_query(query.text)], dtype="float32")
            _scores, ids = index.search(q_vec, 10)
            retrieved = [chunks[i].id for i in ids[0] if i >= 0 and i < len(chunks)]
            retrieved_set.update(retrieved)
            gt_entry = context.ground_truth.entries.get(query.id) if context.ground_truth else None
            relevant = set(gt_entry.relevant_chunk_ids if gt_entry else [])
            ndcg_scores.append(ndcg_at_k(retrieved, relevant, 5))
            recall_scores.append(recall_at_k(retrieved, relevant, 10))

        dead_chunks, dead_ratio = compute_dead_zone(chunks, retrieved_set)
        dead_by_key[key] = dead_chunks
        runs.append(
            ChunkingRunResult(
                params=params,
                ndcg_at_5=float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
                recall_at_10=float(np.mean(recall_scores)) if recall_scores else 0.0,
                dead_zone_ratio=dead_ratio,
                dead_zone_count=len(dead_chunks),
                duplicate_pairs_count=len(duplicates),
                n_chunks=len(chunks),
                duration_ms=int((time.perf_counter() - started) * 1000),
                chunk_ids=[c.id for c in chunks],
            )
        )
    return runs, chunks_by_key, dup_by_key, dead_by_key


def select_best(runs: list[ChunkingRunResult]) -> ChunkingRunResult:
    return sorted(
        runs,
        key=lambda r: (-r.ndcg_at_5, r.dead_zone_ratio, -r.recall_at_10),
    )[0]


def impact_maps(runs: list[ChunkingRunResult]) -> tuple[dict[str, float], dict[str, float]]:
    overlap_bucket: dict[float, list[float]] = defaultdict(list)
    size_bucket: dict[int, list[float]] = defaultdict(list)
    for run in runs:
        overlap_bucket[run.params.overlap_pct].append(run.ndcg_at_5)
        size_bucket[run.params.chunk_size].append(run.ndcg_at_5)
    overlap = {str(k): float(np.mean(v)) for k, v in overlap_bucket.items()}
    size = {str(k): float(np.mean(v)) for k, v in size_bucket.items()}
    return overlap, size
