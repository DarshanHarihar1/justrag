from __future__ import annotations

from collections.abc import Sequence

from justrag.core.dataset import Document


def detect_language(documents: Sequence[Document], *, min_confidence: float = 0.70) -> str:
    """Best-effort language detection for scan wiring.

    Returns ISO-639-1 when confidently detected, otherwise ``und``.
    """
    text = " ".join(doc.text for doc in documents[:50]).strip()
    if not text:
        return "und"

    try:
        from langdetect import detect_langs  # type: ignore
    except Exception:
        return "und"

    try:
        candidates = detect_langs(text)
    except Exception:
        return "und"
    if not candidates:
        return "und"
    top = candidates[0]
    if getattr(top, "prob", 0.0) < min_confidence:
        return "und"
    return str(getattr(top, "lang", "und"))
