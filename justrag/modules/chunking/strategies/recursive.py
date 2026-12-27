from __future__ import annotations

from .fixed import FixedStrategy


class RecursiveStrategy:
    name = "recursive"

    def split(self, text: str, *, chunk_size: int, overlap_pct: float) -> list[tuple[int, int, str]]:
        if not text:
            return []
        if len(text) <= chunk_size:
            return [(0, len(text), text.strip())] if text.strip() else []
        for sep in ["\n\n", "\n", ". ", " "]:
            if sep in text:
                segments = text.split(sep)
                chunks: list[tuple[int, int, str]] = []
                cursor = 0
                for segment in segments:
                    segment = segment.strip()
                    if not segment:
                        cursor += len(sep)
                        continue
                    if len(segment) <= chunk_size:
                        chunks.append((cursor, cursor + len(segment), segment))
                    else:
                        fallback = FixedStrategy().split(
                            segment, chunk_size=chunk_size, overlap_pct=overlap_pct
                        )
                        chunks.extend(
                            (cursor + start, cursor + end, chunk_text)
                            for start, end, chunk_text in fallback
                        )
                    cursor += len(segment) + len(sep)
                if chunks:
                    return chunks
        return FixedStrategy().split(text, chunk_size=chunk_size, overlap_pct=overlap_pct)
