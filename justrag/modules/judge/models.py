from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrievedChunkLite(BaseModel):
    chunk_id: str
    text: str
    source: str | None = None


class GeneratedAnswer(BaseModel):
    query_id: str
    query_text: str
    answer: str
    retrieved_chunks: list[RetrievedChunkLite] = Field(default_factory=list)
    ground_truth_answer: str | None = None


class Claim(BaseModel):
    text: str
    grounded: bool
    source_chunk_id: str | None = None


class FaithfulnessResult(BaseModel):
    query_id: str
    claims: list[Claim] = Field(default_factory=list)
    score: float


class CorrectnessResult(BaseModel):
    query_id: str
    score: float
    rationale: str


class UtilizationResult(BaseModel):
    query_id: str
    n_chunks_referenced: int
    n_chunks_provided: int
    score: float
    referenced_chunk_ids: list[str] = Field(default_factory=list)


class JudgeQueryResult(BaseModel):
    query_id: str
    faithfulness: FaithfulnessResult | None
    correctness: CorrectnessResult | None
    utilization: UtilizationResult | None
    is_hallucination: bool
    judge_model: str
    judge_cost_usd: float
    judge_latency_ms: int


class HallucinationExample(BaseModel):
    query_id: str
    query_text: str
    answer: str
    ground_truth_answer: str | None = None
    ungrounded_claims: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    related_recall_at_10: float | None = None


class CrossrefReport(BaseModel):
    correlation_recall_vs_faithfulness: float | None = None
    n_queries: int
    headline: str


class JudgeArtefacts(BaseModel):
    per_query: list[JudgeQueryResult]
    aggregate: dict[str, float]
    hallucination_examples: list[HallucinationExample] = Field(default_factory=list)
    crossref: CrossrefReport
    answers_source: Literal["generated", "user_supplied"]
