from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from justrag.core.config import CorpusConfig
from justrag.core.errors import CorpusError


class Document(BaseModel):
    id: str
    source_path: Path
    page: int | None = None
    section: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Corpus(BaseModel):
    documents: list[Document]
    source_root: Path
    total_chars: int

    @property
    def n_docs(self) -> int:
        return len(self.documents)


class Query(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GroundTruthEntry(BaseModel):
    query_id: str
    relevant_chunk_ids: list[str]
    relevant_doc_ids: list[str] = Field(default_factory=list)
    answer: str | None = None
    relevance_grades: dict[str, int] = Field(default_factory=dict)


class GroundTruth(BaseModel):
    entries: dict[str, GroundTruthEntry]


class CorpusLoader(Protocol):
    suffix: tuple[str, ...]

    def load(self, path: Path, cfg: CorpusConfig, source_root: Path) -> list[Document]:
        ...


def _make_doc_id(path: Path, source_root: Path, *, page: int | None, section: str | None) -> str:
    rel = path.resolve().relative_to(source_root.resolve()).as_posix()
    key = f"{rel}:{page or ''}:{section or ''}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


class TextLoader:
    suffix = (".txt", ".md")

    def load(self, path: Path, cfg: CorpusConfig, source_root: Path) -> list[Document]:
        text = path.read_text(encoding=cfg.encoding).strip()
        if not text:
            return []
        return [
            Document(
                id=_make_doc_id(path, source_root, page=None, section=None),
                source_path=path,
                text=text,
            )
        ]


class JSONLoader:
    suffix = (".json",)

    def load(self, path: Path, cfg: CorpusConfig, source_root: Path) -> list[Document]:
        payload = json.loads(path.read_text(encoding=cfg.encoding))
        docs: list[Document] = []
        if isinstance(payload, dict):
            payload = [payload]
        if not isinstance(payload, list):
            raise CorpusError(
                f"Unsupported JSON structure in {path}",
                code="corpus.json.invalid",
                remediation="Use a JSON object or list of objects with text fields.",
            )
        for idx, item in enumerate(payload):
            if isinstance(item, str):
                text = item
                metadata: dict[str, Any] = {}
            elif isinstance(item, dict):
                text = str(item.get("text") or item.get("content") or "").strip()
                metadata = {k: v for k, v in item.items() if k not in {"text", "content"}}
            else:
                continue
            if not text:
                continue
            docs.append(
                Document(
                    id=_make_doc_id(path, source_root, page=idx, section=None),
                    source_path=path,
                    page=idx,
                    text=text,
                    metadata=metadata,
                )
            )
        return docs


class CSVLoader:
    suffix = (".csv",)

    def load(self, path: Path, cfg: CorpusConfig, source_root: Path) -> list[Document]:
        docs: list[Document] = []
        with path.open("r", encoding=cfg.encoding, newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                text = str(row.get("text") or row.get("content") or "").strip()
                if not text:
                    continue
                metadata = {k: v for k, v in row.items() if k not in {"text", "content"}}
                docs.append(
                    Document(
                        id=_make_doc_id(path, source_root, page=idx, section=None),
                        source_path=path,
                        page=idx,
                        text=text,
                        metadata=metadata,
                    )
                )
        return docs


class PDFLoader:
    suffix = (".pdf",)

    def load(self, path: Path, cfg: CorpusConfig, source_root: Path) -> list[Document]:
        raise CorpusError(
            f"PDF parsing dependency is not installed for {path}",
            code="corpus.pdf.unsupported",
            remediation="Install a PDF parser dependency before using corpus.format=pdf.",
        )


_LOADERS: list[CorpusLoader] = [TextLoader(), JSONLoader(), CSVLoader(), PDFLoader()]


def _iter_paths(cfg: CorpusConfig) -> list[Path]:
    root = cfg.path
    if root.is_file():
        return [root]
    if not root.exists():
        raise CorpusError(
            f"Corpus path does not exist: {root}",
            code="corpus.path.missing",
            remediation="Provide a valid file or directory for corpus.path.",
        )
    if cfg.glob:
        candidates = list(root.rglob(cfg.glob))
    elif cfg.format == "auto":
        candidates = [p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md", ".json", ".csv", ".pdf"}]
    else:
        candidates = list(root.rglob(f"*.{cfg.format}"))
    candidates = [p for p in candidates if p.is_file()]
    if cfg.max_files is not None:
        candidates = candidates[: cfg.max_files]
    return candidates


def _loader_for_path(path: Path, cfg: CorpusConfig) -> CorpusLoader:
    suffix = path.suffix.lower()
    for loader in _LOADERS:
        if suffix in loader.suffix:
            return loader
    raise CorpusError(
        f"Unsupported corpus file: {path}",
        code="corpus.file.unsupported",
        remediation="Use txt, json, csv, or pdf files.",
    )


def load_corpus(cfg: CorpusConfig) -> Corpus:
    source_root = cfg.path if cfg.path.is_dir() else cfg.path.parent
    paths = _iter_paths(cfg)

    def load_one(path: Path) -> list[Document]:
        loader = _loader_for_path(path, cfg)
        try:
            return loader.load(path, cfg, source_root)
        except CorpusError:
            raise
        except Exception as exc:  # pragma: no cover - defensive wrapper
            raise CorpusError(
                f"Failed to load corpus file: {path}",
                code="corpus.file.read_error",
                remediation=str(exc),
            ) from exc

    documents: list[Document] = []
    with ThreadPoolExecutor() as executor:
        for file_docs in executor.map(load_one, paths):
            documents.extend(file_docs)

    if not documents:
        raise CorpusError(
            "No documents were loaded from corpus inputs.",
            code="corpus.empty",
            remediation="Check corpus format/glob settings and source file contents.",
        )
    total_chars = sum(len(doc.text) for doc in documents)
    return Corpus(documents=documents, source_root=source_root.resolve(), total_chars=total_chars)


def load_ground_truth(path: Path) -> GroundTruth:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CorpusError(
            f"Failed to parse ground truth file: {path}",
            code="ground_truth.invalid_json",
            remediation=str(exc),
        ) from exc

    if not isinstance(data, dict):
        raise CorpusError(
            "Ground truth schema is invalid.",
            code="ground_truth.invalid_schema",
            remediation="Use a JSON object keyed by query_id.",
        )

    entries: dict[str, GroundTruthEntry] = {}
    for query_id, payload in data.items():
        if not isinstance(payload, dict):
            raise CorpusError(
                "Ground truth entry must be an object.",
                code="ground_truth.invalid_entry",
                remediation=f"Entry for query_id '{query_id}' is not an object.",
            )
        merged = {"query_id": query_id, **payload}
        entry = GroundTruthEntry.model_validate(merged)
        entries[query_id] = entry
    return GroundTruth(entries=entries)


def save_ground_truth(gt: GroundTruth, path: Path) -> None:
    payload = {
        query_id: {
            k: v
            for k, v in entry.model_dump(mode="json").items()
            if k != "query_id"
        }
        for query_id, entry in gt.entries.items()
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_queries(path: Path) -> list[Query]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CorpusError(
            f"Failed to parse queries file: {path}",
            code="queries.invalid_json",
            remediation=str(exc),
        ) from exc

    if not isinstance(data, list):
        raise CorpusError(
            "Queries schema is invalid.",
            code="queries.invalid_schema",
            remediation="Use a JSON list of query objects.",
        )
    queries: list[Query] = []
    for idx, entry in enumerate(data):
        if isinstance(entry, str):
            queries.append(Query(id=f"q{idx + 1}", text=entry))
            continue
        if isinstance(entry, dict):
            query_id = str(entry.get("id") or f"q{idx + 1}")
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            metadata = {k: v for k, v in entry.items() if k not in {"id", "text"}}
            queries.append(Query(id=query_id, text=text, metadata=metadata))
            continue
        raise CorpusError(
            "Query entry is invalid.",
            code="queries.invalid_entry",
            remediation=f"Entry at index {idx} must be a string or object.",
        )
    return queries


def save_queries(queries: list[Query], path: Path) -> None:
    payload = [query.model_dump(mode="json") for query in queries]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
