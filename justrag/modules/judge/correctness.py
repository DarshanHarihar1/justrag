from __future__ import annotations

from .models import CorrectnessResult, GeneratedAnswer


def score_correctness(answer: GeneratedAnswer) -> CorrectnessResult:
    gt = (answer.ground_truth_answer or "").strip().lower()
    got = (answer.answer or "").strip().lower()
    if not gt:
        return CorrectnessResult(query_id=answer.query_id, score=0.0, rationale="ground truth unavailable")
    if got == gt:
        likert = 5
    elif got and (got in gt or gt in got):
        likert = 4
    elif got and any(token in gt for token in got.split()[:4]):
        likert = 3
    else:
        likert = 1
    return CorrectnessResult(
        query_id=answer.query_id,
        score=likert / 5.0,
        rationale=f"heuristic correctness mapped from likert={likert}",
    )
