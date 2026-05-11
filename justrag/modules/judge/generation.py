from __future__ import annotations

import json
from pathlib import Path

from justrag.core.results import Warning, WarningLevel

from .models import GeneratedAnswer, RetrievedChunkLite


def load_answers_jsonl(path: Path, *, retrieval_traces: list[dict], chunk_store: dict) -> tuple[list[GeneratedAnswer], list[Warning]]:
    warnings: list[Warning] = []
    traces_by_id = {trace.get("query_id"): trace for trace in retrieval_traces}
    rows: list[GeneratedAnswer] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            query_id = str(item["query_id"])
            trace = traces_by_id.get(query_id, {})
            retrieved_chunks: list[RetrievedChunkLite] = []
            chunk_ids = item.get("retrieved_chunk_ids") or [r.get("chunk_id") for r in trace.get("retrieved", [])]
            for chunk_id in chunk_ids:
                if chunk_id in chunk_store:
                    chunk = chunk_store[chunk_id]
                    retrieved_chunks.append(
                        RetrievedChunkLite(
                            chunk_id=chunk_id,
                            text=getattr(chunk, "text", ""),
                            source=getattr(chunk, "doc_id", None),
                        )
                    )
                else:
                    warnings.append(
                        Warning(
                            level=WarningLevel.WARNING,
                            source="judge",
                            message=f"judge.missing_chunks: {chunk_id}",
                        )
                    )
            rows.append(
                GeneratedAnswer(
                    query_id=query_id,
                    query_text=str(item.get("query_text") or trace.get("query_text") or ""),
                    answer=str(item.get("answer") or ""),
                    retrieved_chunks=retrieved_chunks,
                )
            )
    return rows, warnings


def generate_answers(queries, retrieval_traces: list[dict]) -> list[GeneratedAnswer]:
    traces_by_id = {trace.get("query_id"): trace for trace in retrieval_traces}
    answers: list[GeneratedAnswer] = []
    for query in queries:
        trace = traces_by_id.get(query.id, {})
        retrieved_chunks = [
            RetrievedChunkLite(
                chunk_id=str(row.get("chunk_id")),
                text=str(row.get("text") or ""),
                source=str(row.get("source") or ""),
            )
            for row in trace.get("retrieved", [])
        ]
        # Deterministic, cheap v1 fallback generation.
        answer = retrieved_chunks[0].text[:240] if retrieved_chunks else "I don't know."
        answers.append(
            GeneratedAnswer(
                query_id=query.id,
                query_text=query.text,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
            )
        )
    return answers
