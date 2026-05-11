from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from justrag.core.config import load_config
from justrag.core.dataset import load_corpus, load_ground_truth, load_queries
from justrag.core.results import ScanContext
from justrag.modules.chunking.sweep import materialize_chunks
from justrag.modules.judge.module import JudgeEvaluator


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _ctx_from_fixture(config_name: str) -> ScanContext:
    fixture_root = Path("tests/fixtures/phase13").resolve()
    cfg = load_config(fixture_root / config_name)
    corpus = load_corpus(cfg.corpus)
    queries = load_queries(cfg.evaluation.queries) if cfg.evaluation.queries else []
    gt = load_ground_truth(cfg.evaluation.ground_truth) if cfg.evaluation.ground_truth else None
    chunks = materialize_chunks(corpus, cfg.chunking)
    chunk_store = {chunk.id: chunk for chunk in chunks}
    traces = []
    for query in queries:
        traces.append(
            {
                "query_id": query.id,
                "query_text": query.text,
                "retrieved": [
                    {
                        "chunk_id": chunks[0].id,
                        "text": chunks[0].text,
                        "source": chunks[0].doc_id,
                    }
                ],
                "metrics": {"recall_at_10": 0.5},
            }
        )
    return ScanContext(
        config=cfg,
        config_path=fixture_root / config_name,
        corpus=corpus,
        queries=queries,
        ground_truth=gt,
        detected_language="en",
        cache_dir=cfg.runtime.cache_dir,
        run_id="judge-e2e",
        started_at=datetime.now(timezone.utc),
        chunk_store=chunk_store,
        scratch={"retrieval_traces": traces},
    )


@pytest.mark.anyio
async def test_judge_module_answers_file_mode() -> None:
    ctx = _ctx_from_fixture("justrag_answers_file.yaml")
    module = JudgeEvaluator()
    assert module.supports(ctx) is True
    result = await module.run(ctx)
    assert result.module == "judge"
    assert result.artefacts.answers_source == "user_supplied"
    assert "faithfulness" in result.metrics


@pytest.mark.anyio
async def test_judge_module_generation_mode() -> None:
    ctx = _ctx_from_fixture("justrag_generation.yaml")
    module = JudgeEvaluator()
    result = await module.run(ctx)
    assert result.artefacts.answers_source == "generated"
    assert "hallucination_rate" in result.metrics
