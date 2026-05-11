from __future__ import annotations

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    doc_id: str
    text: str
    strategy: str
    chunk_size: int
    overlap_pct: float
    start_char: int
    end_char: int


class ChunkingParams(BaseModel):
    strategy: str
    chunk_size: int
    overlap_pct: float


class ChunkingRunResult(BaseModel):
    params: ChunkingParams
    ndcg_at_5: float
    recall_at_10: float
    dead_zone_ratio: float
    dead_zone_count: int
    duplicate_pairs_count: int
    n_chunks: int
    duration_ms: int
    chunk_ids: list[str] = Field(default_factory=list)


class ChunkingArtefacts(BaseModel):
    grid_results: list[ChunkingRunResult]
    best: ChunkingRunResult
    overlap_impact: dict[str, float] = Field(default_factory=dict)
    size_impact: dict[str, float] = Field(default_factory=dict)
    dead_zone_chunks: list[str] = Field(default_factory=list)
    duplicate_pairs: list[tuple[str, str]] = Field(default_factory=list)
