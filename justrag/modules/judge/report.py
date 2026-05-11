from __future__ import annotations

from .models import GeneratedAnswer, HallucinationExample, JudgeQueryResult


def aggregate_scores(per_query: list[JudgeQueryResult]) -> dict[str, float]:
    def _mean(values: list[float]) -> float:
        return (sum(values) / len(values)) if values else 0.0

    faith = [row.faithfulness.score for row in per_query if row.faithfulness is not None]
    corr = [row.correctness.score for row in per_query if row.correctness is not None]
    util = [row.utilization.score for row in per_query if row.utilization is not None]
    hall_rate = (sum(1 for row in per_query if row.is_hallucination) / len(per_query)) if per_query else 0.0
    return {
        "faithfulness": _mean(faith),
        "answer_correctness": _mean(corr),
        "context_utilization": _mean(util),
        "hallucination_rate": hall_rate,
    }


def select_examples(per_query: list[JudgeQueryResult], answers: list[GeneratedAnswer], *, k: int = 5) -> list[HallucinationExample]:
    by_id = {answer.query_id: answer for answer in answers}
    rows: list[tuple[int, HallucinationExample]] = []
    for row in per_query:
        if not row.is_hallucination or row.faithfulness is None:
            continue
        ans = by_id.get(row.query_id)
        if ans is None:
            continue
        ungrounded = [claim.text for claim in row.faithfulness.claims if not claim.grounded]
        rows.append(
            (
                len(ungrounded),
                HallucinationExample(
                    query_id=row.query_id,
                    query_text=ans.query_text,
                    answer=ans.answer,
                    ground_truth_answer=ans.ground_truth_answer,
                    ungrounded_claims=ungrounded,
                    retrieved_chunk_ids=[chunk.chunk_id for chunk in ans.retrieved_chunks],
                ),
            )
        )
    rows.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in rows[:k]]
