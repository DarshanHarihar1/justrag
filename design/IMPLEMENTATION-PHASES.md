# justrag — Phased implementation plan

This document splits implementation into **ordered phases** so each milestone is shippable, testable, and aligned with the LLDs. Treat phases as **merge boundaries** (each phase should leave `main` runnable with tests).

**References:** [HLD.md](../HLD.md), [00 — Overall LLD](./00-overall-lld.md), [01 — Core Engine](./01-core-engine-lld.md), modules `03`–`11`, [BYOK policy](./00-overall-lld.md#510-bring-your-own-api-keys-byok).

**Principles**

1. **Vertical slice first:** config → load corpus → one diagnostic → `ScanResult` → JSON/terminal output before HTML polish.
2. **BYOK only:** no bundled API keys; fail fast with clear remediation ([01 §1.1](./01-core-engine-lld.md#11-bring-your-own-api-keys-byok)).
3. **v1 scope vs v1.1:** defer semantic chunking, full-grid chunk sweep, UMAP, Pearson judge crossref, EventBus streaming, OS cold-cache — per module LLDs.

---

## Phase 0 — Project structure and existing tasks

**Goal:** Set up the full project structure and wire the existing top-level tasks/commands so the repo is ready for phased implementation.

**Deliverables**

- `pyproject.toml`: `justrag` package, `[project.scripts] justrag = ...`, required dev tooling (`pytest`, `ruff`).
- Package layout per [00 §2](./00-overall-lld.md#2-package-layout): `justrag/cli/`, `justrag/core/`, `modules/`, `connectors/`, `fix/`, `reporters/` with `__init__.py`.
- CLI root and existing commands are present and wired: `scan`, `bench`, `fix`, `report`.
- `justrag --version` and `justrag --help` work.

**Exit criteria:** package imports cleanly, command routing works for all existing tasks (`scan/bench/fix/report`), and baseline test command runs.

---

## Phase 1 — Core: config, errors, logging, DTOs

**Goal:** Single source of truth for `justrag.yaml` and shared types.

**Deliverables**

- `core/config.py`: `JustragConfig`, nested models including `chunking`, `embedding`, `evaluation` + **`evaluation.synth`** ([01 §2](./01-core-engine-lld.md#2-config-schema-coreconfigpy)).
- Env expansion `${VAR}` / `${VAR:-default}`; strict `extra="forbid"`.
- `core/errors.py`: `JustragError` hierarchy ([00 §5.3](./00-overall-lld.md#53-error-taxonomy)).
- `core/logging.py`: Rich / JSON lines ([00 §5.2](./00-overall-lld.md#52-logging)).
- `core/results.py` (or equivalent): `Verdict`, `Warning`, `Recommendation`, `ModuleResult`, `ScanContext`, `ScanResult` ([00 §4](./00-overall-lld.md#4-shared-data-types)).

**Exit criteria:** Load canonical YAML fixture; unknown keys fail; snapshot of redacted config for reports.

---

## Phase 2 — Core: dataset, metrics, verdict

**Goal:** Load corpus + ground truth; score retrieval; threshold verdicts.

**Deliverables**

- `core/dataset.py`: `Corpus`, `Document`, `Query`, `GroundTruth` loaders ([01 §3](./01-core-engine-lld.md#3-dataset-coredatasetpy)).
- `core/metrics.py`: `ndcg_at_k`, `recall_at_k`, `mrr`, etc. + property tests ([01 §7](./01-core-engine-lld.md#7-metrics-coremetricspy)).
- `core/verdict.py`: threshold table + `verdict_for` ([01 §8](./01-core-engine-lld.md#8-verdict-engine-coreverdictpy)).

**Exit criteria:** Unit tests on metrics invariants; small fixture corpus loads.

---

## Phase 3 — Orchestrator shell + CLI `scan` (dry)

**Goal:** End-to-end wiring without real providers.

**Deliverables**

- `RunState` / effective config merge ([00 §4.6](./00-overall-lld.md#46-orchestrator-runstate-explicit-mutable-state)).
- Orchestrator: ordered module list, persists `ModuleResult`, builds `ScanResult`.
- `cli/scan.py`: `load_config` → `load_corpus` → optional langdetect → **skip synth** initially or use pre-generated fixture queries.
- `ScanContext.chunk_store` / `scratch` contract ([00 §4.3](./00-overall-lld.md#43-moduleresult--scancontext)).

**Exit criteria:** `justrag scan -c fixture.yaml` completes with mocked modules returning stub `ModuleResult`.

---

## Phase 4 — Connectors: embed + vector DB (minimal)

**Goal:** Real I/O boundaries for M1–M3.

**Deliverables**

- `connectors/registry.py` + `EmbedderConnector` + one hosted embedder (e.g. OpenAI) + local BGE path stub ([10](./10-connectors-lld.md)).
- `VectorDBConnector` + one provider (e.g. Qdrant local) for `query`, `get_index_stats` ([10 §6](./10-connectors-lld.md#6-vector-db-connectors)).
- BYOK resolution + rate limit + `CostEvent` emission ([10 §5](./10-connectors-lld.md#5-cross-cutting-connector-concerns)).

**Exit criteria:** Connector interfaces compile and pass tests with HTTP mocks (`respx`) and fixture-based stubs.

---

## Phase 5 — Module 1: Chunking (v1 grid)

**Goal:** In-memory FAISS sweep; dead zones; recommendation.

**Deliverables**

- `modules/chunking/`: fixed + recursive + sentence strategies; **11-combo** default policy; no semantic / no full-grid ([03](./03-module-chunking-lld.md)).
- Duplicate pre-pass ([03 §6](./03-module-chunking-lld.md#6-module-algorithm)).
- `config_patch` for `/chunking/*` aligned with core schema.

**Exit criteria:** Deterministic ranking on tiny fixture; `ModuleResult` schema validated.

---

## Phase 6 — Module 2: Embedding benchmark (v1, no UMAP)

**Goal:** Multi-model comparison on representative sample.

**Deliverables**

- Sampler, health metrics, template vs raw gap; **omit UMAP** in v1 ([04](./04-module-embedding-lld.md)).
- Cost pre-flight + budget cancellation ([04 §11](./04-module-embedding-lld.md#11-cost--budget-enforcement)).

**Exit criteria:** Rankings stable with mocked embedders.

---

## Phase 7 — Module 3: Vector DB profiler (v1 warm + ANN recall)

**Goal:** Warm latency + ANN vs exact + optional `ef_search` sweep.

**Deliverables**

- Warm path + ANN recall; **no OS cold-cache** ([05](./05-module-vectordb-lld.md)).
- Self-hosted vs managed capability matrix.

**Exit criteria:** Qdrant docker fixture or mocked connector passes module tests.

---

## Phase 8 — Module 4: Retrieval scorer

**Goal:** Dense/sparse/hybrid; traces; failure clusters.

**Deliverables**

- Modes + shared latency stopwatch; `traces.jsonl` artefact ([06](./06-module-retrieval-lld.md)).
- Publish `retrieval_traces` into `ScanContext.scratch` for M5/M6 ([06](./06-module-retrieval-lld.md#8-module-algorithm)).

**Exit criteria:** End-to-end retrieval metrics on fixture queries match hand-calculated expectations.

---

## Phase 9 — Module 5: Reranker analyzer

**Goal:** Baseline vs candidates; deltas; recommendations.

**Deliverables**

- Consume `scratch["retrieval_traces"]`; standalone bench path ([07](./07-module-reranker-lld.md)).

**Exit criteria:** Mocked reranker ranks change NDCG/MRR as expected.

---

## Phase 10 — Synthetic Q&A + user queries path

**Goal:** Auto labels when `evaluation.queries` is null.

**Deliverables**

- `core/synth.py`: LiteLLM + `evaluation.synth` BYOK ([01 §4](./01-core-engine-lld.md#4-synthetic-qa-coresynthpy)).
- Wire CLI branch: load queries vs `synth.generate` ([02 §5](./02-cli-lld.md#5-justrag-scan)).
- Persist `queries.json` / `gt.json` paths per config.

**Exit criteria:** Mocked LLM returns parseable QA JSON; ground truth joins to chunk ids.

---

## Phase 11 — Reporters: JSON + terminal

**Goal:** CI and human-readable output without HTML complexity.

**Deliverables**

- `reporters/json_out.py`: stable schema + `ci.json` ([11 §7](./11-reporters-lld.md#7-json-reporter-json_outpy)).
- `reporters/terminal.py`: summary + progress callbacks (v1, no EventBus) ([11 §4](./11-reporters-lld.md#4-terminal-reporter-terminalpy)).

**Exit criteria:** `scan_result.json` validates against shipped JSON Schema; `NO_COLOR` tests.

---

## Phase 12 — Reporters: HTML + Visual Query Debugger (v1)

**Goal:** Single-file offline report; debugger section.

**Deliverables**

- Jinja templates, inline static assets; `--redact-text` ([11 §5–6](./11-reporters-lld.md#5-html-reporter-htmlpy)).
- **Defer UMAP section** to v1.1 per [04](./04-module-embedding-lld.md) / [11](./11-reporters-lld.md).

**Exit criteria:** Playwright or manual checklist: offline open, filters work on fixture traces.

---

## Phase 13 — Module 6: Judge (optional)

**Goal:** Skip when `judge` null; full path when configured.

**Deliverables**

- `supports()` gating; prompts; aggregates; **rule-based crossref** in v1 ([08](./08-module-judge-lld.md)).
- Pearson / richer crossref → v1.1.

**Exit criteria:** Mocked judge JSON; optional module omitted from CI when disabled.

---

## Phase 14 — Auto-fix engine + `justrag fix`

**Goal:** Persist recommendations; apply patches; validate.

**Deliverables**

- `fix/engine.py`, `rewriter.py`, `diff.py`, `store.py` ([09](./09-auto-fix-engine-lld.md)).
- CLI `fix` flow + exit codes ([02 §7](./02-cli-lld.md#7-justrag-fix)).

**Exit criteria:** Dry-run diff; apply + FAISS validation on fixture config.

---

## Phase 15 — Hardening

**Goal:** Production readiness.

**Deliverables**

- `justrag bench` subcommands per [02 §6](./02-cli-lld.md#6-justrag-bench).
- Concurrency limits, SIGINT partial persist, cache eviction ([00 §5](./00-overall-lld.md#5-cross-cutting-concerns)).
- Documentation: operator runbook, env var matrix, security notes.

**Exit criteria:** Full `scan` on reference corpus under cost budget; CI green on Windows/Linux.

---

## v1.1 backlog (post–Phase 15)

Track explicitly; do not block v1 release:

| Item | Doc |
|------|-----|
| Semantic chunking + full grid sweep | [03](./03-module-chunking-lld.md) |
| UMAP projection + HTML embedding space | [04](./04-module-embedding-lld.md), [11](./11-reporters-lld.md) |
| OS-level cold-cache probes | [05](./05-module-vectordb-lld.md) |
| Pearson judge ↔ retrieval crossref | [08](./08-module-judge-lld.md) |
| EventBus streaming / remote telemetry | [02 §9](./02-cli-lld.md#9-cross-command-behaviour), [11](./11-reporters-lld.md) |
| Visual debugger polish | [11](./11-reporters-lld.md) |

---

## Definition of “v1 done”

- `justrag scan` runs M1–M5 on a real stack with BYOK keys.
- `judge` optional path works when configured.
- JSON + terminal + HTML (without UMAP) reports ship.
- `justrag fix` applies at least chunking + embedding patches with validation.
- v1.1 items are ticketed, not half-implemented in `main`.
