from __future__ import annotations

from .models import RerankerKey

BASELINE = RerankerKey(provider="none", model=None)
DEFAULT_CANDIDATES = [
    RerankerKey(provider="cohere", model="rerank-english-v3.0"),
    RerankerKey(provider="bge", model="bge-reranker-large"),
    RerankerKey(provider="bge", model="bge-reranker-base"),
]

MULTILINGUAL_VARIANTS = {
    ("cohere", "rerank-english-v3.0"): RerankerKey(provider="cohere", model="rerank-multilingual-v3.0"),
    ("bge", "bge-reranker-large"): RerankerKey(provider="bge", model="bge-reranker-v2-m3"),
}


def resolve_candidates(ctx) -> list[RerankerKey]:
    raw = ctx.config.modules.reranker.candidates
    if raw:
        roster = [RerankerKey(provider=item.provider, model=item.model) for item in raw]
    else:
        roster = list(DEFAULT_CANDIDATES)
    if getattr(ctx, "detected_language", "en") != "en":
        out: list[RerankerKey] = []
        for item in roster:
            out.append(MULTILINGUAL_VARIANTS.get((item.provider, item.model), item))
        roster = out
    seen: set[tuple[str, str | None]] = set()
    deduped: list[RerankerKey] = []
    for item in roster:
        key = (item.provider, item.model)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped
