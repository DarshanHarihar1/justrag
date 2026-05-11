from __future__ import annotations

from ..models import RetrievedChunk


def reciprocal_rank_fusion(
    dense: list[RetrievedChunk],
    sparse: list[RetrievedChunk],
    *,
    k: int = 60,
    weight_dense: float = 0.5,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    score_map: dict[str, float] = {}
    exemplar: dict[str, RetrievedChunk] = {}
    for row in dense:
        score_map[row.chunk_id] = score_map.get(row.chunk_id, 0.0) + weight_dense * (1.0 / (k + row.rank))
        exemplar[row.chunk_id] = row
    for row in sparse:
        score_map[row.chunk_id] = score_map.get(row.chunk_id, 0.0) + (1 - weight_dense) * (1.0 / (k + row.rank))
        exemplar.setdefault(row.chunk_id, row)

    ordered = sorted(score_map.items(), key=lambda item: item[1], reverse=True)[:top_k]
    out: list[RetrievedChunk] = []
    for rank, (chunk_id, fused_score) in enumerate(ordered, start=1):
        row = exemplar[chunk_id]
        out.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                score=float(fused_score),
                rank=rank,
                text=row.text,
                source=row.source,
                page=row.page,
            )
        )
    return out


class HybridRetriever:
    def __init__(self, *, fusion_weight: float, rrf_k: int) -> None:
        self._weight = fusion_weight
        self._rrf_k = rrf_k

    def fuse(
        self,
        dense_rows: list[RetrievedChunk],
        sparse_rows: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        return reciprocal_rank_fusion(
            dense_rows,
            sparse_rows,
            k=self._rrf_k,
            weight_dense=self._weight,
            top_k=top_k,
        )
