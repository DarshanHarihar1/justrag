from __future__ import annotations

from .models import FaithfulnessResult


def is_hallucination(faithfulness: FaithfulnessResult | None, *, threshold: float = 0.5) -> bool:
    if faithfulness is None:
        return False
    return faithfulness.score < threshold
