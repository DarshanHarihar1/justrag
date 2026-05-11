from __future__ import annotations

import math
import re
from collections import Counter

from ..budget import LatencyStopwatch
from ..models import RetrievedChunk


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SparseRetriever:
    def __init__(self, chunk_lookup: dict[str, object], source_lookup: dict[str, str]) -> None:
        self._chunks = chunk_lookup
        self._sources = source_lookup
        self._doc_tokens: dict[str, list[str]] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()
        for chunk_id, chunk in self._chunks.items():
            tokens = _tokenize(getattr(chunk, "text", ""))
            self._doc_tokens[chunk_id] = tokens
            tf = Counter(tokens)
            self._doc_tf[chunk_id] = tf
            for token in tf:
                self._df[token] += 1
        self._n_docs = max(1, len(self._chunks))
        self._avgdl = (
            sum(len(tokens) for tokens in self._doc_tokens.values()) / self._n_docs
            if self._doc_tokens
            else 1.0
        )

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1 + (self._n_docs - df + 0.5) / (df + 0.5))

    def _bm25(self, terms: list[str], doc_id: str, *, k1: float = 1.5, b: float = 0.75) -> float:
        tf = self._doc_tf[doc_id]
        dl = max(1, len(self._doc_tokens[doc_id]))
        score = 0.0
        for term in terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf(term)
            denom = freq + k1 * (1 - b + b * dl / max(self._avgdl, 1e-9))
            score += idf * ((freq * (k1 + 1)) / denom)
        return score

    async def search(self, query_text: str, *, top_k: int, stopwatch: LatencyStopwatch) -> list[RetrievedChunk]:
        terms = _tokenize(query_text)
        with stopwatch.step("sparse_search"):
            scored = [
                (chunk_id, self._bm25(terms, chunk_id))
                for chunk_id in self._chunks
            ]
            scored.sort(key=lambda item: item[1], reverse=True)
            rows: list[RetrievedChunk] = []
            for rank, (chunk_id, score) in enumerate(scored[:top_k], start=1):
                chunk = self._chunks[chunk_id]
                rows.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        score=float(score),
                        rank=rank,
                        text=getattr(chunk, "text", "")[:500],
                        source=self._sources.get(getattr(chunk, "doc_id", ""), getattr(chunk, "doc_id", "unknown")),
                    )
                )
            return rows
