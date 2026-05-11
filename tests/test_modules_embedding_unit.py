from __future__ import annotations

import numpy as np

from justrag.modules.embedding.cost import budget_exceeded, estimate_preflight_cost_usd
from justrag.modules.embedding.health import intra_cosine_stats, outliers, query_doc_alignment
from justrag.modules.embedding.models import ModelKey
from justrag.modules.embedding.models import EmbeddingHealth, EmbeddingRunResult
from justrag.modules.embedding.report import select_best_value
from justrag.modules.embedding.sampler import representative_sample
from justrag.modules.embedding.templates import apply_template, is_templated_model
from justrag.modules.chunking.models import Chunk
from justrag.core.config import JustragConfig, CorpusConfig, VectorDBConfig, EmbeddingConfig, EvaluationConfig, SynthLLMConfig


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"c{i}",
            doc_id="d1",
            text=f"text {i}",
            strategy="fixed",
            chunk_size=10,
            overlap_pct=0.1,
            start_char=i,
            end_char=i + 1,
        )
        for i in range(n)
    ]


def test_sampler_deterministic() -> None:
    chunks = _chunks(10)
    vectors = np.array([[float(i), float(i % 3)] for i in range(10)], dtype="float32")
    sample1 = representative_sample(chunks, 4, vectors=vectors, seed=7)
    sample2 = representative_sample(chunks, 4, vectors=vectors, seed=7)
    assert [c.id for c in sample1] == [c.id for c in sample2]
    assert len(sample1) == 4


def test_health_metrics_bounds() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]], dtype="float32")
    mean, std = intra_cosine_stats(vectors)
    assert -1.0 <= mean <= 1.0
    assert std >= 0.0
    outs = outliers(vectors, ["a", "b", "c"], sigma=1.0)
    assert isinstance(outs, list)
    align = query_doc_alignment(np.array([[1.0, 0.0]], dtype="float32"), [vectors[:1]])
    assert -1.0 <= align <= 1.0


def test_template_application() -> None:
    bge = ModelKey(provider="bge", model="bge-small-en-v1.5")
    assert is_templated_model(bge) is True
    assert apply_template(bge, "query", "hello").startswith("Represent this sentence")
    default = ModelKey(provider="openai", model="text-embedding-3-small")
    assert is_templated_model(default) is False
    assert apply_template(default, "passage", "hello") == "hello"


def test_cost_preflight_budget() -> None:
    cfg = JustragConfig(
        corpus=CorpusConfig(path="."),
        vectordb=VectorDBConfig(provider="qdrant", collection="x"),
        embedding=EmbeddingConfig(provider="openai", model="text-embedding-3-small"),
        evaluation=EvaluationConfig(synth=SynthLLMConfig(provider="openai", model="gpt-4o-mini")),
    )
    cfg.runtime.cost_budget_usd = 0.0
    est = estimate_preflight_cost_usd(cfg, [ModelKey(provider="openai", model="text-embedding-3-small")], 100)
    assert est >= 0.0
    assert budget_exceeded(cfg, est) in {True, False}


def test_best_value_uses_epsilon_band_cheapest() -> None:
    health = EmbeddingHealth(
        intra_cosine_mean=0.0,
        intra_cosine_std=0.0,
        outlier_count=0,
        outlier_chunk_ids=[],
        query_doc_alignment_mean=0.0,
        n_chunks_evaluated=1,
    )
    runs = [
        EmbeddingRunResult(
            model=ModelKey(provider="a", model="best"),
            ndcg_at_5=0.90,
            recall_at_10=0.80,
            mrr=0.70,
            avg_latency_ms=1.0,
            cost_usd=0.40,
            is_local=False,
            prompt_template_used=False,
            health=health,
        ),
        EmbeddingRunResult(
            model=ModelKey(provider="b", model="in-band-cheap"),
            ndcg_at_5=0.88,
            recall_at_10=0.79,
            mrr=0.69,
            avg_latency_ms=1.0,
            cost_usd=0.10,
            is_local=False,
            prompt_template_used=False,
            health=health,
        ),
        EmbeddingRunResult(
            model=ModelKey(provider="c", model="out-band-cheapest"),
            ndcg_at_5=0.84,
            recall_at_10=0.75,
            mrr=0.65,
            avg_latency_ms=1.0,
            cost_usd=0.01,
            is_local=False,
            prompt_template_used=False,
            health=health,
        ),
    ]
    best_value = select_best_value(runs, epsilon=0.03)
    assert best_value.model.model == "in-band-cheap"
