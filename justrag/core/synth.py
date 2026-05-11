from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from justrag.connectors import registry
from justrag.core.config import JustragConfig
from justrag.core.dataset import Corpus, GroundTruth, GroundTruthEntry, Query, save_ground_truth, save_queries
from justrag.core.errors import ConfigError, ConnectorError, CostBudgetError

QA_GEN_PROMPT = """\
You are creating evaluation questions for a retrieval system.

Document chunk:
\"\"\"
{chunk_text}
\"\"\"

Generate {n} retrieval-style questions that:
- Can be answered using ONLY this chunk
- Reference specific facts (numbers, names, dates) from the chunk
- Are NOT yes/no questions
- Are NOT generic ("what is the topic?")

Return JSON only, no commentary:
{{"qa_pairs": [{{"question": "...", "answer": "..."}}, ...]}}
"""


def _token_count(text: str) -> int:
    return max(1, math.ceil(len(text.split()) * 1.25))


def _split_fixed(text: str, *, words_per_chunk: int = 384) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), words_per_chunk)]


def _sample_docs(corpus: Corpus, n: int) -> list[Any]:
    by_source: dict[Path, list[Any]] = {}
    for doc in corpus.documents:
        by_source.setdefault(doc.source_path, []).append(doc)

    target = max(1, n)
    source_paths = list(by_source.keys())
    source_chars = {src: sum(len(doc.text) for doc in by_source[src]) for src in source_paths}
    total_chars = max(1, sum(source_chars.values()))

    # Base pass: at least one candidate per source file.
    alloc = {src: 1 for src in source_paths}
    remaining = max(0, target - len(source_paths))
    if remaining:
        fractional: list[tuple[float, Path]] = []
        for src in source_paths:
            exact_extra = remaining * (source_chars[src] / total_chars)
            floored = int(math.floor(exact_extra))
            alloc[src] += floored
            fractional.append((exact_extra - floored, src))
        assigned = sum(alloc.values())
        for _frac, src in sorted(fractional, reverse=True):
            if assigned >= target:
                break
            alloc[src] += 1
            assigned += 1

    out: list[Any] = []
    for src in source_paths:
        docs = sorted(by_source[src], key=lambda d: len(d.text), reverse=True)
        quota = alloc[src]
        for i in range(quota):
            doc = docs[i % len(docs)]
            for chunk_idx, chunk in enumerate(_split_fixed(doc.text)):
                out.append((doc.id, chunk_idx, chunk))
    return out


def _questions_for_chunk(text: str) -> int:
    n_words = len(text.split())
    if n_words <= 256:
        return 2
    if n_words <= 512:
        return 3
    return 4


def _is_yes_no(question: str) -> bool:
    starters = ("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ", "should ", "has ", "have ")
    lowered = question.lower().strip()
    return lowered.startswith(starters)


def _normalize_q(text: str) -> str:
    return " ".join(text.lower().split())


def _is_semantic_duplicate(question_vec: np.ndarray, previous_vectors: list[np.ndarray], *, threshold: float = 0.92) -> bool:
    if not previous_vectors:
        return False
    for vec in previous_vectors:
        denom = (np.linalg.norm(question_vec) * np.linalg.norm(vec)) or 1.0
        cosine = float(np.dot(question_vec, vec) / denom)
        if cosine > threshold:
            return True
    return False


def _parse_pairs(raw: str) -> list[tuple[str, str]]:
    payload = json.loads(raw)
    pairs = payload.get("qa_pairs", []) if isinstance(payload, dict) else []
    out: list[tuple[str, str]] = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        q = str(pair.get("question") or "").strip()
        a = str(pair.get("answer") or "").strip()
        if not q or not a:
            continue
        q_tokens = len(q.split())
        a_tokens = len(a.split())
        if q_tokens < 5 or q_tokens > 30:
            continue
        if a_tokens > 200:
            continue
        if _is_yes_no(q):
            continue
        out.append((q, a))
    return out


async def _llm_completion(*, model: str, api_key: str, prompt: str, seed: int) -> str:
    try:
        litellm = importlib.import_module("litellm")
    except Exception as exc:  # pragma: no cover
        raise ConfigError(
            "litellm is required for synthetic query generation.",
            code="synth.litellm_missing",
            remediation="Install litellm in runtime dependencies.",
        ) from exc
    acompletion = getattr(litellm, "acompletion", None)
    if acompletion is None:  # pragma: no cover
        raise ConfigError(
            "litellm is missing acompletion support.",
            code="synth.litellm_invalid",
            remediation="Upgrade litellm to a version exposing acompletion.",
        )

    response = await acompletion(
        model=model,
        api_key=api_key,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        seed=seed,
    )
    try:
        return str(response.choices[0].message.content)
    except Exception as exc:  # pragma: no cover
        raise ConnectorError(
            "Synthetic generation returned an invalid provider payload.",
            code="synth.invalid_provider_payload",
            remediation=str(exc),
        ) from exc


def _estimate_cost_usd(*, model: str, prompt: str) -> float:
    try:
        litellm = importlib.import_module("litellm")
    except Exception:  # pragma: no cover
        return 0.0
    completion_cost = getattr(litellm, "completion_cost", None)
    if completion_cost is None:
        return 0.0
    try:
        return float(completion_cost(model=model, prompt=prompt, completion=""))
    except Exception:  # pragma: no cover
        return 0.0


async def generate(
    corpus: Corpus,
    cfg: JustragConfig,
    *,
    out_queries: Path,
    out_gt: Path,
    n: int | None = None,
) -> tuple[list[Query], GroundTruth]:
    synth_cfg = cfg.evaluation.synth
    if synth_cfg is None:
        raise ConfigError(
            "evaluation.synth is required for synthetic generation.",
            code="synth.config.missing",
            remediation="Set evaluation.synth in justrag.yaml or provide evaluation.queries.",
        )
    if not synth_cfg.api_key:
        raise ConfigError(
            "Missing API key for synthetic generation.",
            code="synth.auth.missing_key",
            remediation="Set evaluation.synth.api_key via environment variable expansion.",
        )

    target_n = max(1, n or cfg.evaluation.n_synth_queries)
    candidates = _sample_docs(corpus, math.ceil(target_n * 1.3))
    cache_dir = cfg.runtime.cache_dir / "synth_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    queries: list[Query] = []
    entries: dict[str, GroundTruthEntry] = {}
    seen_questions: set[str] = set()
    seen_question_vectors: list[np.ndarray] = []
    spent_estimate = 0.0
    embedder = registry.make_embedder(cfg.embedding)

    for doc_id, chunk_idx, chunk_text in candidates:
        if len(queries) >= target_n:
            break
        per_chunk_n = _questions_for_chunk(chunk_text)
        prompt = QA_GEN_PROMPT.format(chunk_text=chunk_text, n=per_chunk_n)
        cache_key = hashlib.sha1(f"{synth_cfg.model}|{prompt}".encode("utf-8")).hexdigest()
        cache_path = cache_dir / f"{cache_key}.json"

        est = _estimate_cost_usd(model=synth_cfg.model, prompt=prompt)
        budget = cfg.runtime.cost_budget_usd
        if budget is not None and spent_estimate + est > budget:
            raise CostBudgetError(
                "Synthetic generation would exceed the configured cost budget.",
                code="synth.cost_budget_exceeded",
                remediation="Increase runtime.cost_budget_usd or reduce evaluation.n_synth_queries.",
            )

        if cache_path.exists():
            raw = cache_path.read_text(encoding="utf-8")
        else:
            raw = await _llm_completion(
                model=synth_cfg.model,
                api_key=synth_cfg.api_key,
                prompt=prompt,
                seed=cfg.runtime.seed,
            )
            cache_path.write_text(raw, encoding="utf-8")
        spent_estimate += est

        for question, answer in _parse_pairs(raw):
            normalized = _normalize_q(question)
            if normalized in seen_questions:
                continue
            question_vec = np.array(await embedder.embed_query(question), dtype=np.float32)
            if _is_semantic_duplicate(question_vec, seen_question_vectors):
                continue
            seen_questions.add(normalized)
            seen_question_vectors.append(question_vec)
            q_id = f"q{len(queries) + 1}"
            queries.append(Query(id=q_id, text=question))
            relevant_chunk_id = f"{doc_id}:{chunk_idx}"
            entries[q_id] = GroundTruthEntry(
                query_id=q_id,
                relevant_chunk_ids=[relevant_chunk_id],
                relevant_doc_ids=[doc_id],
                answer=answer,
                relevance_grades={relevant_chunk_id: 1},
            )
            if len(queries) >= target_n:
                break

    gt = GroundTruth(entries=entries)
    out_queries.parent.mkdir(parents=True, exist_ok=True)
    out_gt.parent.mkdir(parents=True, exist_ok=True)
    save_queries(queries, out_queries)
    save_ground_truth(gt, out_gt)
    return queries, gt
