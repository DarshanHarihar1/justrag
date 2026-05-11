from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.retrieval.module import RetrievalScorer


def __getattr__(name: str):
    if name == "RetrievalScorer":
        from justrag.modules.retrieval.module import RetrievalScorer

        return RetrievalScorer
    raise AttributeError(name)


__all__ = ["RetrievalScorer"]
