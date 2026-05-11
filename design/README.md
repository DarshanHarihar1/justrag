# justrag — Low Level Design (LLD)

This folder contains the module-wise Low Level Design for justrag. Each document refines the corresponding section of [`HLD.md`](../HLD.md) into concrete classes, function signatures, data models, and algorithms that an engineer can implement directly.

## Index

| # | Document | Scope |
|---|---|---|
| 00 | [Overall LLD](./00-overall-lld.md) | System-wide design, package layout, cross-cutting concerns (logging, errors, observability), end-to-end sequence diagrams |
| 01 | [Core Engine](./01-core-engine-lld.md) | `core/`: config schema, dataset loader, synthetic Q&A, language detection, metrics, verdict engine |
| 02 | [CLI](./02-cli-lld.md) | `cli/`: `scan`, `bench`, `fix`, `report` Typer commands |
| 03 | [Module 1 — Chunking Analyzer](./03-module-chunking-lld.md) | 2D parameter sweep, dead-zone detection, strategy comparison |
| 04 | [Module 2 — Embedding Benchmarker](./04-module-embedding-lld.md) | Cost estimator, embedding-space health, model comparison, UMAP |
| 05 | [Module 3 — Vector DB Profiler](./05-module-vectordb-lld.md) | Warm/cold latency, ANN-vs-exact, ef_search sweep |
| 06 | [Module 4 — Retrieval Scorer](./06-module-retrieval-lld.md) | End-to-end retrieval scoring, latency budget, failure analysis |
| 07 | [Module 5 — Reranker Analyzer](./07-module-reranker-lld.md) | Quality-vs-latency trade-off across rerankers |
| 08 | [Module 6 — LLM-as-a-Judge](./08-module-judge-lld.md) | Faithfulness, correctness, hallucination, context-utilization |
| 09 | [Auto-Fix Engine](./09-auto-fix-engine-lld.md) | `fix_engine.py`, config rewriter, before/after validation |
| 10 | [Connectors](./10-connectors-lld.md) | Vector DB, embedding, reranker provider abstractions |
| 11 | [Reporters](./11-reporters-lld.md) | Terminal (Rich), HTML (Jinja2 + Chart.js), JSON, Visual Query Debugger |

## Implementation roadmap

Ordered build plan for engineers: **[IMPLEMENTATION-PHASES.md](./IMPLEMENTATION-PHASES.md)** (phases 0–15 + v1.1 backlog).

## How to read

1. Start with **[00 — Overall LLD](./00-overall-lld.md)** for the package map, common types, and cross-cutting concerns.
2. Read **[01 — Core Engine](./01-core-engine-lld.md)** next — every module depends on it.
3. Module LLDs (03–08) are independently readable but assume Core types.
4. **[09 — Auto-Fix](./09-auto-fix-engine-lld.md)** ties together outputs of modules 1–5.
5. **[10 — Connectors](./10-connectors-lld.md)** and **[11 — Reporters](./11-reporters-lld.md)** are infrastructure layers consumed by all modules.

## Conventions used in these documents

- **Type hints** follow Python 3.11+ (`list[str]`, `X | None`, etc.).
- **Pydantic v2** is used for all config and data-transfer models.
- **Async** is used for I/O-bound operations (LLM calls, vector DB queries, embedding batches).
- **Mermaid** diagrams render natively on GitHub for sequence/flow charts.
- Function bodies in this LLD are pseudocode — not implementations — unless explicitly marked otherwise.
- Every module produces a `ModuleResult` (defined in [01 — Core Engine](./01-core-engine-lld.md)) consumed by reporters and the fix engine.
- **BYOK only:** users supply all API keys / credentials for hosted providers; justrag does not bundle keys or fall back to free shared models. See [00 — Overall LLD](./00-overall-lld.md) (§5.10) and [01 — Core Engine](./01-core-engine-lld.md) (§1.1).
