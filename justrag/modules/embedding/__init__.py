from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.embedding.module import EmbeddingBenchmarker


def __getattr__(name: str):
    if name == "EmbeddingBenchmarker":
        from justrag.modules.embedding.module import EmbeddingBenchmarker

        return EmbeddingBenchmarker
    raise AttributeError(name)

__all__ = ["EmbeddingBenchmarker"]
