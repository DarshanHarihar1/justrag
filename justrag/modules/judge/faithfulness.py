from __future__ import annotations

from .models import Claim, FaithfulnessResult, GeneratedAnswer


def score_faithfulness(answer: GeneratedAnswer) -> FaithfulnessResult:
    text = answer.answer.strip()
    if not text:
        return FaithfulnessResult(query_id=answer.query_id, claims=[], score=1.0)
    sentences = [part.strip() for part in text.replace("\n", " ").split(".") if part.strip()]
    claims: list[Claim] = []
    for sentence in sentences:
        grounded = any(sentence.lower() in chunk.text.lower() for chunk in answer.retrieved_chunks if chunk.text)
        source_id = next((chunk.chunk_id for chunk in answer.retrieved_chunks if sentence.lower() in chunk.text.lower()), None)
        claims.append(Claim(text=sentence, grounded=grounded, source_chunk_id=source_id))
    grounded = sum(1 for claim in claims if claim.grounded)
    score = (grounded / len(claims)) if claims else 1.0
    return FaithfulnessResult(query_id=answer.query_id, claims=claims, score=score)
