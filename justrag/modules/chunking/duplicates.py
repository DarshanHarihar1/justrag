from __future__ import annotations

import hashlib

from .models import Chunk


def find_semantic_duplicates(chunks: list[Chunk]) -> list[tuple[str, str]]:
    by_hash: dict[str, str] = {}
    duplicates: list[tuple[str, str]] = []
    for chunk in chunks:
        normalized = " ".join(chunk.text.lower().split())
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        if digest in by_hash:
            duplicates.append((by_hash[digest], chunk.id))
        else:
            by_hash[digest] = chunk.id
    return duplicates
