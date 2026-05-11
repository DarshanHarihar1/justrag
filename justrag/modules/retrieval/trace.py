from __future__ import annotations

import json
from pathlib import Path

from .models import QueryTrace


def persist_traces(path: Path, traces: list[QueryTrace]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace.model_dump(mode="json"), ensure_ascii=True) + "\n")
