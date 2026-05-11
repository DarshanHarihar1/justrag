from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from justrag.core.config import load_config
from justrag.core.dataset import Corpus, Document, load_corpus, load_ground_truth, load_queries
from justrag.core.errors import CostBudgetError
from justrag.core.synth import _sample_docs, generate


class _FakeEmbedder:
    async def embed_query(self, text: str):
        bucket = sum(ord(ch) for ch in text) % 7
        vec = [0.0] * 8
        vec[bucket] = 1.0
        vec[(bucket + 3) % 8] = 0.2
        return vec


def test_generate_synth_outputs_queries_and_gt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_root = Path("tests/fixtures/phase10").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)

    async def fake_completion(*, model: str, api_key: str, prompt: str, seed: int) -> str:
        return (
            '{"qa_pairs": ['
            '{"question":"What codename is listed in the fixture text?","answer":"Atlas"},'
            '{"question":"Is this a yes/no question?","answer":"no"},'
            '{"question":"What launch year appears in the fixture text?","answer":"2026"}'
            "]}"
        )

    monkeypatch.setattr("justrag.core.synth._llm_completion", fake_completion)
    monkeypatch.setattr("justrag.core.synth._estimate_cost_usd", lambda **_: 0.0)
    monkeypatch.setattr("justrag.core.synth.registry.make_embedder", lambda _cfg: _FakeEmbedder())

    out_queries = tmp_path / "queries.json"
    out_gt = tmp_path / "gt.json"
    queries, gt = asyncio.run(generate(corpus, cfg, out_queries=out_queries, out_gt=out_gt, n=2))

    assert len(queries) == 2
    assert out_queries.exists()
    assert out_gt.exists()
    persisted_queries = load_queries(out_queries)
    persisted_gt = load_ground_truth(out_gt)
    assert len(persisted_queries) == 2
    assert set(persisted_gt.entries.keys()) == {"q1", "q2"}

    doc_ids = {doc.id for doc in corpus.documents}
    for entry in gt.entries.values():
        assert len(entry.relevant_chunk_ids) == 1
        chunk_id = entry.relevant_chunk_ids[0]
        doc_part, idx_part = chunk_id.rsplit(":", 1)
        assert doc_part in doc_ids
        assert idx_part.isdigit()
        assert entry.relevance_grades[chunk_id] == 1


def test_generate_synth_budget_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_root = Path("tests/fixtures/phase10").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    cfg = cfg.model_copy(update={"runtime": cfg.runtime.model_copy(update={"cost_budget_usd": 0.01})})
    corpus = load_corpus(cfg.corpus)

    monkeypatch.setattr("justrag.core.synth._estimate_cost_usd", lambda **_: 0.02)
    monkeypatch.setattr("justrag.core.synth.registry.make_embedder", lambda _cfg: _FakeEmbedder())

    async def fake_completion(*, model: str, api_key: str, prompt: str, seed: int) -> str:
        return '{"qa_pairs":[{"question":"What is the codename in this corpus text?","answer":"Atlas"}]}'

    monkeypatch.setattr("justrag.core.synth._llm_completion", fake_completion)

    with pytest.raises(CostBudgetError):
        asyncio.run(
            generate(
                corpus,
                cfg,
                out_queries=tmp_path / "queries.json",
                out_gt=tmp_path / "gt.json",
                n=1,
            )
        )


def test_generate_synth_semantic_duplicate_filter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_root = Path("tests/fixtures/phase10").resolve()
    cfg = load_config(fixture_root / "justrag.yaml")
    corpus = load_corpus(cfg.corpus)

    async def fake_completion(*, model: str, api_key: str, prompt: str, seed: int) -> str:
        return (
            '{"qa_pairs": ['
            '{"question":"What codename appears in the fixture text exactly?","answer":"Atlas"},'
            '{"question":"What codename appears in this fixture text exactly","answer":"Atlas"}'
            "]}"
        )

    class _DuplicateEmbedder:
        async def embed_query(self, text: str):
            return [1.0, 1.0, 1.0]

    monkeypatch.setattr("justrag.core.synth._llm_completion", fake_completion)
    monkeypatch.setattr("justrag.core.synth._estimate_cost_usd", lambda **_: 0.0)
    monkeypatch.setattr("justrag.core.synth.registry.make_embedder", lambda _cfg: _DuplicateEmbedder())

    queries, _gt = asyncio.run(
        generate(
            corpus,
            cfg,
            out_queries=tmp_path / "queries.json",
            out_gt=tmp_path / "gt.json",
            n=2,
        )
    )
    assert len(queries) == 1


def test_sample_docs_uses_proportional_source_allocation(tmp_path: Path) -> None:
    src_a = tmp_path / "a.txt"
    src_b = tmp_path / "b.txt"
    corpus = Corpus(
        documents=[
            Document(id="a1", source_path=src_a, text=("a " * 200).strip()),
            Document(id="b1", source_path=src_b, text=("b " * 50).strip()),
        ],
        source_root=tmp_path,
        total_chars=250,
    )
    sampled = _sample_docs(corpus, 8)
    doc_ids = [doc_id for doc_id, _chunk_idx, _chunk_text in sampled]
    assert doc_ids.count("a1") > doc_ids.count("b1")
