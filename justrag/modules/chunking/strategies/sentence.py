from __future__ import annotations

import re


class SentenceStrategy:
    name = "sentence"

    _sentence_break = re.compile(r"(?<=[.!?])\s+")

    def split(self, text: str, *, chunk_size: int, overlap_pct: float) -> list[tuple[int, int, str]]:
        if not text:
            return []
        sentences = [s.strip() for s in self._sentence_break.split(text) if s.strip()]
        chunks: list[tuple[int, int, str]] = []
        cursor = 0
        buffer = ""
        buffer_start = 0
        for sentence in sentences:
            if not buffer:
                buffer_start = cursor
            candidate = (buffer + " " + sentence).strip()
            if len(candidate) <= chunk_size or not buffer:
                buffer = candidate
            else:
                end = buffer_start + len(buffer)
                chunks.append((buffer_start, end, buffer))
                overlap_chars = int(len(buffer) * overlap_pct)
                buffer = (buffer[-overlap_chars:] + " " + sentence).strip() if overlap_chars > 0 else sentence
                buffer_start = max(0, end - overlap_chars)
            cursor += len(sentence) + 1
        if buffer:
            chunks.append((buffer_start, min(len(text), buffer_start + len(buffer)), buffer))
        return chunks
