from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.reranker.module import RerankerImpactAnalyzer


def __getattr__(name: str):
    if name == "RerankerImpactAnalyzer":
        from justrag.modules.reranker.module import RerankerImpactAnalyzer

        return RerankerImpactAnalyzer
    raise AttributeError(name)


__all__ = ["RerankerImpactAnalyzer"]
