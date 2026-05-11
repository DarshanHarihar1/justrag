from __future__ import annotations

from justrag.modules.judge.correctness import score_correctness
from justrag.modules.judge.crossref import compute as crossref_compute
from justrag.modules.judge.faithfulness import score_faithfulness
from justrag.modules.judge.generation import generate_answers
from justrag.modules.judge.hallucination import is_hallucination
from justrag.modules.judge.models import GeneratedAnswer, JudgeQueryResult
from justrag.modules.judge.report import aggregate_scores
from justrag.modules.judge.utilization import score_utilization


def test_faithfulness_and_hallucination_threshold() -> None:
    answer = GeneratedAnswer(
        query_id="q1",
        query_text="What is revenue?",
        answer="Revenue in 2023 was 12.5M USD.",
        retrieved_chunks=[{"chunk_id": "c1", "text": "Revenue in 2023 was 12.5M USD."}],
    )
    faith = score_faithfulness(answer)
    assert faith.score == 1.0
    assert is_hallucination(faith, threshold=0.5) is False


def test_correctness_and_utilization_scores() -> None:
    answer = GeneratedAnswer(
        query_id="q1",
        query_text="What is revenue?",
        answer="Revenue in 2023 was 12.5M USD.",
        ground_truth_answer="Revenue in 2023 was 12.5M USD.",
        retrieved_chunks=[{"chunk_id": "c1", "text": "Revenue in 2023 was 12.5M USD."}],
    )
    correctness = score_correctness(answer)
    utilization = score_utilization(answer)
    assert correctness.score == 1.0
    assert utilization.score == 1.0


def test_crossref_headline_and_aggregate() -> None:
    answers = generate_answers(
        queries=[type("Q", (), {"id": "q1", "text": "What is revenue?"})()],
        retrieval_traces=[{"query_id": "q1", "query_text": "What is revenue?", "retrieved": [{"chunk_id": "c1", "text": "Revenue in 2023 was 12.5M USD."}], "metrics": {"recall_at_10": 0.2}}],
    )
    faith = score_faithfulness(answers[0])
    row = JudgeQueryResult(
        query_id="q1",
        faithfulness=faith.model_copy(update={"score": 0.2}),
        correctness=None,
        utilization=None,
        is_hallucination=True,
        judge_model="gpt",
        judge_cost_usd=0.0,
        judge_latency_ms=0,
    )
    cross = crossref_compute([row], {"q1": {"recall_at_10": 0.2}})
    agg = aggregate_scores([row])
    assert "low retrieval recall" in cross.headline.lower()
    assert agg["hallucination_rate"] == 1.0
