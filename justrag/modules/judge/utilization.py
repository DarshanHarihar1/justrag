from __future__ import annotations

from .models import GeneratedAnswer, UtilizationResult


def score_utilization(answer: GeneratedAnswer) -> UtilizationResult:
    referenced: list[str] = []
    answer_text = answer.answer.lower()
    for chunk in answer.retrieved_chunks:
        probe = chunk.text.lower().strip()
        if probe and (probe[:40] in answer_text or any(token in answer_text for token in probe.split()[:6])):
            referenced.append(chunk.chunk_id)
    n_provided = len(answer.retrieved_chunks)
    n_referenced = len(set(referenced))
    score = (n_referenced / n_provided) if n_provided else 0.0
    return UtilizationResult(
        query_id=answer.query_id,
        n_chunks_referenced=n_referenced,
        n_chunks_provided=n_provided,
        score=score,
        referenced_chunk_ids=sorted(set(referenced)),
    )
