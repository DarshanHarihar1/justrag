from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from justrag.modules.vectordb.module import VectorDBProfiler


def __getattr__(name: str):
    if name == "VectorDBProfiler":
        from justrag.modules.vectordb.module import VectorDBProfiler

        return VectorDBProfiler
    raise AttributeError(name)


__all__ = ["VectorDBProfiler"]
