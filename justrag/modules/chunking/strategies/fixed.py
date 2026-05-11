from __future__ import annotations


class FixedStrategy:
    name = "fixed"

    def split(self, text: str, *, chunk_size: int, overlap_pct: float) -> list[tuple[int, int, str]]:
        if not text:
            return []
        step = max(1, int(chunk_size * (1.0 - overlap_pct)))
        chunks: list[tuple[int, int, str]] = []
        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append((start, end, chunk_text))
            if end == len(text):
                break
            start += step
        return chunks
