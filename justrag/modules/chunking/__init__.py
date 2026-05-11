from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.chunking.module import ChunkingAnalyzer


def __getattr__(name: str):
    if name == "ChunkingAnalyzer":
        from justrag.modules.chunking.module import ChunkingAnalyzer

        return ChunkingAnalyzer
    raise AttributeError(name)

__all__ = ["ChunkingAnalyzer"]
