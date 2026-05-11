# 00 — Overall LLD

> System-wide low-level design for justrag. Defines package layout, dependency graph, shared types, cross-cutting concerns, and end-to-end sequence flows. All module LLDs build on the contracts defined here.

---

## 1. Goals

1. Provide a single authoritative layout of the Python package and its inter-module contracts.
2. Define **shared data types** (`ModuleResult`, `Verdict`, `Recommendation`, `LatencyBreakdown`, `Warning`) that flow between modules and reporters.
3. Specify **cross-cutting concerns**: configuration loading, logging, error taxonomy, telemetry, caching, async runtime, and concurrency limits.
4. Document the **end-to-end runtime flow** for `scan`, `fix`, `bench`, and `report` as sequence diagrams.
5. Establish **non-functional requirements** (performance budgets, cost guardrails, offline operation, CI/CD compatibility).

---

## 2. Package Layout

```
justrag/                              # importable package root
├── __init__.py                        # public API: justrag.scan(), justrag.fix()
├── _version.py                        # single source of truth for version
│
├── cli/                               # Typer entrypoints (see 02-cli-lld.md)
│   ├── __init__.py
│   ├── app.py                         # root Typer app, wires sub-commands
│   ├── scan.py
│   ├── bench.py
│   ├── fix.py
│   ├── report.py
│   └── _common.py                     # shared CLI options/decorators
│
├── core/                              # shared engine (see 01-core-engine-lld.md)
│   ├── __init__.py
│   ├── config.py                      # Pydantic v2 schema for justrag.yaml
│   ├── dataset.py                     # corpus loading + ground truth I/O
│   ├── synth.py                       # synthetic Q&A generation (LiteLLM)
│   ├── langdetect.py                  # language detection + model guard
│   ├── metrics.py                     # NDCG, MRR, Precision, Recall, Hit
│   ├── verdict.py                     # threshold engine
│   ├── results.py                     # ModuleResult / Recommendation / Warning DTOs
│   ├── cache.py                       # disk cache (embeddings, judge calls)
│   ├── runtime.py                     # async runtime, concurrency limiter
│   ├── errors.py                      # exception taxonomy
│   └── logging.py                     # Rich-aware logger setup
│
├── fix/                               # Auto-Fix Engine (see 09-auto-fix-engine-lld.md)
│   ├── __init__.py
│   ├── engine.py                      # FixEngine class, store/apply/validate
│   ├── rewriter.py                    # YAML round-trip writer (preserves comments)
│   └── diff.py                        # before/after metric comparator
│
├── modules/                           # diagnostic modules (see 03-08)
│   ├── __init__.py
│   ├── base.py                        # AbstractModule protocol
│   ├── chunking/
│   ├── embedding/
│   ├── vectordb/
│   ├── retrieval/
│   ├── reranker/
│   └── judge/
│
├── connectors/                        # provider adapters (see 10-connectors-lld.md)
│   ├── __init__.py
│   ├── base.py                        # VectorDBConnector / EmbedderConnector / RerankerConnector
│   ├── registry.py                    # provider name → factory
│   ├── vectordbs/
│   │   ├── pinecone.py
│   │   ├── qdrant.py
│   │   ├── weaviate.py
│   │   ├── chroma.py
│   │   └── milvus.py
│   ├── embeddings/
│   │   ├── openai.py
│   │   ├── cohere.py
│   │   ├── bge.py
│   │   ├── e5.py
│   │   └── huggingface.py
│   └── rerankers/
│       ├── cohere.py
│       └── bge.py
│
└── reporters/                         # output formats (see 11-reporters-lld.md)
    ├── __init__.py
    ├── base.py                        # Reporter protocol
    ├── terminal.py                    # Rich tables + colors
    ├── html.py                        # Jinja2 + Chart.js
    ├── json_out.py                    # CI-friendly JSON
    ├── templates/                     # Jinja2 *.html.j2
    └── static/                        # vendored chart.js, umap viewer
```

### 2.1 Public Python API

In addition to the CLI, justrag exposes a programmatic API:

```python
import justrag

result = justrag.scan(config_path="justrag.yaml")     # ScanResult
justrag.fix(scan_result=result, dry_run=False)         # FixResult
justrag.bench("embeddings", config="justrag.yaml")    # ModuleResult
```

The CLI is a thin Typer wrapper over these functions; integration tests target the API directly.

---

## 3. Dependency Graph

```mermaid
flowchart TD
    CLI["cli/*"]
    Core["core/*"]
    Modules["modules/*"]
    Fix["fix/*"]
    Connectors["connectors/*"]
    Reporters["reporters/*"]

    CLI --> Core
    CLI --> Modules
    CLI --> Fix
    CLI --> Reporters

    Modules --> Core
    Modules --> Connectors
    Modules --> Fix

    Fix --> Core

    Reporters --> Core
```

**Rules:**

- `core/` depends only on third-party libs and the standard library.
- `connectors/` depends on `core/` (for `errors`, `logging`, `cache`).
- `modules/` may import `core/` and `connectors/` but **not** other `modules/*` siblings.
- Cross-module data exchange goes through orchestrator-owned **`RunState`** (see §4.6), never direct imports.
- `fix/` consumes `ModuleResult` objects only — it never executes modules.
- `reporters/` consume `ScanResult` only — they never call modules.

---

## 4. Shared Data Types

All shared DTOs live in `core/results.py` and are immutable Pydantic v2 models with `model_config = ConfigDict(frozen=True)`.

### 4.1 Verdict

```python
class VerdictLevel(str, Enum):
    GOOD = "good"
    WARNING = "warning"
    CRITICAL = "critical"
    SKIPPED = "skipped"     # e.g. ef_sweep on managed DB

class Verdict(BaseModel):
    level: VerdictLevel
    headline: str                        # one-line summary, e.g. "ndcg_at_5: 0.61"
    detail: str | None = None            # longer explanation
    metric: str | None = None            # which metric drove the verdict
    value: float | None = None
    threshold: float | None = None
```

### 4.2 Recommendation

```python
class Recommendation(BaseModel):
    module: str                          # "chunking" | "embedding" | ...
    summary: str                         # human-readable headline
    rationale: str                       # *why* this fixes the issue
    # RFC 6901 JSON Pointer map: {"/embedding/model": "bge-large-en-v1.5"}
    # Keys MUST be absolute JSON Pointers (start with "/"), no dotted paths.
    config_patch: dict[str, Any]
    expected_delta: dict[str, float]     # e.g. {"ndcg_at_5": 0.15}
    # Shared confidence contract (0..1), computed by core.confidence.compute():
    # confidence = clamp01(sample_factor * variance_factor * support_factor)
    confidence: float
    requires_full_rerun: bool = False    # true if change invalidates other modules' caches
```

### 4.3 ModuleResult & ScanContext

```python
TArtefact = TypeVar("TArtefact", bound=BaseModel)

class ModuleResult(GenericModel, Generic[TArtefact]):
    module: str                          # "chunking" | "embedding" | ...
    started_at: datetime
    duration_ms: int
    verdict: Verdict
    metrics: dict[str, float]            # canonical metric → value
    artefacts: TArtefact                 # typed module artefacts model
    warnings: list[Warning] = []
    recommendations: list[Recommendation] = []
    cost_usd: float = 0.0                # API cost incurred by this module
    cache_hit_ratio: float | None = None

class ScanContext(BaseModel):
    config: JustragConfig
    corpus: Corpus                       # loaded once, shared by all modules
    queries: list[Query]
    ground_truth: GroundTruth
    detected_language: str               # ISO 639-1
    cache_dir: Path
    run_id: str                          # ULID, used for run isolation in cache
    started_at: datetime
    chunk_store: dict[str, Chunk] = {}  # canonical chunk map from active chunking config
    chunking_best: ChunkingParams | None = None
    scratch: dict[str, Any] = {}         # cross-module ephemeral data (e.g., retrieval_traces)

    model_config = ConfigDict(arbitrary_types_allowed=True)

class ScanResult(BaseModel):
    run_id: str
    config_snapshot: JustragConfig      # config as-loaded, for reproducibility
    context_summary: dict[str, Any]      # corpus stats, query count, etc.
    module_results: dict[str, ModuleResult]
    overall_warnings: list[Warning] = [] # from langdetect, etc.
    total_cost_usd: float
    total_duration_ms: int
    ci_status: Literal["pass", "fail"] | None = None
    failed_thresholds: list[str] = []
```

Typed artefact models are defined per module (`ChunkingArtefacts`, `EmbeddingArtefacts`, etc.) and reporters consume only those typed contracts.

### 4.6 Orchestrator `RunState` (explicit mutable state)

`ScanContext` remains immutable input context. The orchestrator maintains mutable derived state between module runs:

```python
class EffectiveConfig(BaseModel):
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig

class RunState(BaseModel):
    effective_config: EffectiveConfig
    best_by_module: dict[str, Recommendation] = {}
    shared: dict[str, Any] = {}  # mirrors ctx.scratch for orchestrator-owned writes
```

Execution policy for v1 is **pipeline-on-best**:

1. Module `i` runs with `RunState.effective_config`.
2. Orchestrator reads `ModuleResult.recommendations`.
3. If recommendation has `requires_full_rerun=False`, orchestrator applies the patch to `RunState.effective_config` for downstream modules in the same scan.
4. If `requires_full_rerun=True`, recommendation is stored for `justrag fix`; current scan continues with current effective config.

This keeps module inputs immutable while still enabling controlled forward propagation.

### 4.7 Orchestrator Lifecycle Contract

1. Build initial `ScanContext` from config/corpus/queries/ground truth.
2. Run Module 1 and set `ctx.chunk_store` + `ctx.chunking_best` from the selected run.
3. Apply non-rerun recommendations into `RunState.effective_config` only.
4. Publish cross-module artefacts to `ctx.scratch` with stable keys:
   - `retrieval_traces`
   - `latency_breakdown`
   - `judge_answers`
5. Persist each `ModuleResult` immediately, then build final `ScanResult`.

### 4.4 Warning

```python
class WarningLevel(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

class Warning(BaseModel):
    level: WarningLevel
    source: str                          # "langdetect" | "embedding.health" | ...
    message: str
    remediation: str | None = None
```

### 4.5 LatencyBreakdown

Used by Modules 3, 4, 5 to report a unified per-query budget:

```python
class LatencyStep(BaseModel):
    name: str                            # "embed_query" | "vector_search" | "rerank" | ...
    avg_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float

class LatencyBreakdown(BaseModel):
    steps: list[LatencyStep]
    total_avg_ms: float
    total_p95_ms: float
    n_queries: int

    @property
    def step_share(self) -> dict[str, float]:
        """Returns {step_name: fraction_of_total_avg}."""
```

---

## 5. Cross-Cutting Concerns

### 5.1 Configuration Loading

`core/config.py` exposes a single entrypoint:

```python
def load_config(path: Path | str) -> JustragConfig:
    """
    1. Read YAML with `ruamel.yaml` (round-trip preserving for fix engine).
    2. Expand env vars: `${OPENAI_API_KEY}` → os.environ["OPENAI_API_KEY"].
    3. Validate with Pydantic; raise ConfigError with field-level messages.
    4. Resolve relative paths against the config file's directory.
    """
```

Schema details: see [01 — Core Engine §2](./01-core-engine-lld.md#2-config-schema).

### 5.2 Logging

`core/logging.py` configures a single logger tree under `justrag.*`:

```python
def setup_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """
    - When stdout is a TTY → RichHandler (colored, structured).
    - When `--json-logs` or non-TTY → JSON lines to stderr.
    - Module loggers use `logging.getLogger(f"justrag.{module}")`.
    """
```

Log levels:

| Level | Used for |
|---|---|
| `DEBUG` | Per-query traces, cache hits/misses, retry attempts |
| `INFO` | Module start/end, cost estimates, verdicts |
| `WARNING` | Recoverable provider errors, language mismatches |
| `ERROR` | Unrecoverable per-module failures (module continues with skipped verdict) |
| `CRITICAL` | Unrecoverable scan failures (process exits non-zero) |

### 5.3 Error Taxonomy

`core/errors.py`:

```python
class JustragError(Exception):
    """Base class. Always carries a structured `code` and `remediation`."""
    code: str
    remediation: str | None = None

class ConfigError(JustragError):       """Invalid justrag.yaml."""
class CorpusError(JustragError):       """Cannot load/parse documents."""
class ConnectorError(JustragError):    """Provider call failed."""
class ProviderAuthError(ConnectorError):"""401/403 from provider."""
class ProviderQuotaError(ConnectorError):"""429 / quota exceeded."""
class CostBudgetError(JustragError):   """Estimated cost exceeded user budget."""
class ModuleError(JustragError):       """Module-level failure."""
class FixApplyError(JustragError):     """Could not safely rewrite justrag.yaml."""
```

**Rule:** Module errors are caught by the orchestrator (`scan.run`) and converted to a `Verdict(level=CRITICAL, headline=str(err))` with `module_results[module] = ModuleResult(...)` so the run can continue and produce a partial report.

### 5.4 Async Runtime & Concurrency

```python
# core/runtime.py
class ConcurrencyLimits(BaseModel):
    embedding_concurrency: int = 8       # parallel embedding API calls
    judge_concurrency: int = 4           # parallel LLM judge calls
    vectordb_concurrency: int = 16
    cpu_workers: int = max(1, os.cpu_count() - 1)

async def gather_with_limit[T](
    tasks: Iterable[Awaitable[T]], *, limit: int, progress: Progress | None = None
) -> list[T]:
    """Bounded asyncio.gather with optional Rich progress bar."""
```

All provider calls are async. CPU-bound work that shares large in-memory objects (FAISS index build/search, BM25 arrays) runs via `asyncio.to_thread` / thread pools to avoid process-serialization overhead. `ProcessPoolExecutor` is reserved for isolated CPU work with small payload transfer (for example, independent UMAP fits on small matrices). The CLI uses `asyncio.run(main())`.

### 5.5 Caching

`core/cache.py` provides a content-addressed disk cache under `~/.justrag/cache/<run_id_or_global>/`.

```python
class Cache:
    def __init__(self, root: Path, *, namespace: str): ...
    def key(self, *parts: Any) -> str:    # SHA-256 of canonicalised parts
    async def get_or_set[T](
        self, key: str, factory: Callable[[], Awaitable[T]], *, ttl: timedelta | None = None
    ) -> T: ...
```

```python
class CachePolicy(BaseModel):
    max_cache_size_gb: float = 20.0
    prune_watermark: float = 0.9   # prune when size exceeds 90% of max
```

Cache namespaces:

| Namespace | What | Eviction |
|---|---|---|
| `embeddings/<provider>/<model>` | `chunk_hash → vector` | LRU, bounded by `runtime.max_cache_size_gb` |
| `judge/<provider>/<model>` | `(prompt_hash, query_id) → response` | 30-day TTL |
| `vectordb_meta` | DB index stats | Per-run |

Cache layout is documented in [01 — Core Engine §6](./01-core-engine-lld.md#6-caching-layout).

### 5.6 Telemetry & Cost Tracking

Every connector call emits a `CostEvent`:

```python
class CostEvent(BaseModel):
    provider: str
    model: str
    operation: Literal["embed", "rerank", "judge", "generate"]
    input_tokens: int = 0
    output_tokens: int = 0
    n_items: int = 0          # for rerankers, n_pairs scored
    usd: float
    latency_ms: int
    cached: bool = False
```

Events are aggregated per module → `ModuleResult.cost_usd`, and globally → `ScanResult.total_cost_usd`. A `--cost-budget USD` flag aborts the run if cumulative cost exceeds the budget (raises `CostBudgetError`).

### 5.7 Determinism & Reproducibility

- All sampling uses a single seed: `config.runtime.seed` (default `42`).
- `run_id` is a ULID — sortable, time-based, unique.
- The full resolved config (with secrets redacted) is embedded in `ScanResult` and the HTML report.
- LLM-judge calls use `temperature=0` and `seed=config.runtime.seed` where the provider supports it.

### 5.8 Offline Mode

`--offline` flag: short-circuits any connector that requires network (raises `ConnectorError("offline_mode")`) except those marked `local=True` (FAISS, BGE local, langdetect). Useful for CI on air-gapped runners.

### 5.9 Security & Privacy Baseline (v1)

- API keys are loaded from env vars and redacted in logs/reports/config snapshots.
- Reporters support `--redact-text` in v1 to hash query/answer/chunk text for sensitive corpora.
- `ScanResult.config_snapshot` stores redacted secrets only.
- Paths and corpus metadata are persisted for reproducibility; raw corpus files are never copied into cache.

### 5.10 Bring your own API keys (BYOK)

justrag is **BYOK-only**:

- No bundled vendor API keys, no shared “house” keys, and **no automatic fallback** to free or promotional models when credentials are missing.
- Every network call to a paid or hosted provider (embeddings, rerankers, vector DBs where applicable, LLM judge, answer generation, **synthetic query generation**) requires credentials the user supplies, usually via `api_key: ${ENV_VAR}` in `justrag.yaml` after env expansion.
- Synthetic Q&A (`core/synth.py`) uses the dedicated **`evaluation.synth`** block (`provider`, `model`, `api_key`); if `evaluation.queries` is `None`, that block **must** be present and resolvable or config load fails.
- **Local** models (e.g. BGE/E5 embeddings on the user’s hardware) need no cloud key but still run on the user’s resources.

---

## 6. End-to-End Sequence Flows

### 6.1 `justrag scan`

```mermaid
sequenceDiagram
    participant User
    participant CLI as cli.scan
    participant Cfg as core.config
    participant DS as core.dataset
    participant Lang as core.langdetect
    participant Synth as core.synth
    participant Orch as scan orchestrator
    participant M1 as Chunking
    participant M2 as Embedding
    participant M3 as VectorDB
    participant M4 as Retrieval
    participant M5 as Reranker
    participant M6 as Judge
    participant Fix as fix.engine
    participant Rep as reporters

    User->>CLI: justrag scan --config justrag.yaml
    CLI->>Cfg: load_config()
    Cfg-->>CLI: JustragConfig
    CLI->>DS: load_corpus()
    DS-->>CLI: Corpus
    CLI->>Lang: check_language_compatibility(corpus, config)
    Lang-->>CLI: list[Warning]
    alt no queries.json provided
        CLI->>Synth: generate(corpus, config)
        Synth-->>CLI: queries + ground_truth
    end
    CLI->>Orch: run_modules(ScanContext)

    Orch->>M1: run(ctx)
    M1-->>Orch: ModuleResult + Recommendation → Fix.store()
    Orch->>M2: run(ctx)
    M2-->>Orch: ModuleResult
    Orch->>M3: run(ctx)
    M3-->>Orch: ModuleResult
    Orch->>M4: run(ctx)
    M4-->>Orch: ModuleResult
    Orch->>M5: run(ctx)
    M5-->>Orch: ModuleResult
    alt config.judge is set
        Orch->>M6: run(ctx)
        M6-->>Orch: ModuleResult
    else judge disabled
        Orch-->>CLI: Judge marked SKIPPED
    end

    Orch-->>CLI: ScanResult
    CLI->>Rep: render_terminal(ScanResult)
    CLI->>Rep: render_html(ScanResult)
    CLI->>Rep: render_json(ScanResult)
    Rep-->>User: report.html, stdout, ci.json
```

**Module ordering rationale:**

1. `Chunking` first — its output (best chunking) feeds every downstream module.
2. `Embedding` next — uses best chunking; identifies best model.
3. `VectorDB` — independent of model choice (profiles user's running DB).
4. `Retrieval` — uses best chunking + best embedding + user's DB to score the actual pipeline.
5. `Reranker` — operates on Retrieval's top-k candidates.
6. `Judge` — optional; runs only when `config.judge` is configured.

The orchestrator passes a *frozen* `ScanContext` to every module; modules cannot mutate corpus/queries/GT. Cross-module adaptation happens only through orchestrator-owned `RunState` updates between module invocations.

When `judge` is disabled:
- `module_results["judge"]` is omitted (or emitted as `SKIPPED`, depending on reporter mode).
- CI status evaluates only executed modules.
- HTML/terminal omit judge-specific sections.

### 6.2 `justrag fix`

```mermaid
sequenceDiagram
    participant User
    participant CLI as cli.fix
    participant Fix as fix.engine
    participant YAML as fix.rewriter
    participant Val as validator (FAISS rerun)
    participant Rep as reporters

    User->>CLI: justrag fix
    CLI->>Fix: load_pending(run_id=latest)
    Fix-->>CLI: list[Recommendation]
    CLI-->>User: show diff, prompt y/N
    User-->>CLI: y
    CLI->>YAML: write(config_patches)
    YAML-->>CLI: justrag.yaml updated, justrag.yaml.bak created
    CLI->>Val: rerun_modules(modified_modules)
    Val-->>CLI: after_metrics
    CLI->>Rep: render_before_after(before, after)
    Rep-->>User: terminal table + HTML chart
```

### 6.3 `justrag bench <module>`

A trimmed `scan` flow that runs a single module with finer-grained options (e.g., `--full-corpus`, `--models openai,bge-large`). Reuses the orchestrator with a single-module subset.

---

## 7. Non-Functional Requirements

| Concern | Target |
|---|---|
| **Cold-start time** | < 3 s before first module begins (config + corpus load + langdetect) |
| **Default scan budget** | < $0.10 on a 1k-chunk sample with default models |
| **Default scan duration** | < 5 min on a 5k-chunk corpus, 200 queries, M2-class hardware |
| **Memory ceiling** | < 4 GB RSS for default settings (FAISS in-memory; UMAP added in v1.1) |
| **CI exit code** | `0` = pass, `1` = threshold failure, `2` = config/corpus error, `3` = provider error |
| **Offline operation** | Full HTML report renders without network (Chart.js vendored; UMAP viewer in v1.1) |
| **Python support** | 3.11, 3.12; tested on Linux, macOS, Windows |

---

## 8. Canonical `justrag.yaml` (v1)

```yaml
version: 1

corpus:
  path: ./docs
  format: auto
  glob: null
  encoding: utf-8
  max_files: null

vectordb:
  provider: qdrant
  url: http://localhost:6333
  api_key: ${QDRANT_API_KEY:-}
  collection: rag_docs
  namespace: null
  extra:
    ef_search: "128"

chunking:
  strategy: recursive
  chunk_size: 512
  overlap_pct: 0.10

embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: ${OPENAI_API_KEY}
  sample_size: 1000
  batch_size: 64
  dimensions: null

retrieval:
  mode: hybrid
  top_k: 10
  sparse_weight: 0.5
  bm25_tokenizer: english

reranker:
  provider: none
  model: null
  api_key: null
  top_n: 5

judge: null

evaluation:
  queries: null
  ground_truth: null
  k_values: [1, 3, 5, 10]
  n_synth_queries: 200
  synth:                          # required when queries/ground_truth are absent (BYOK)
    provider: openai
    model: gpt-4o-mini
    api_key: ${OPENAI_API_KEY}

thresholds:
  ndcg_at_5_good: 0.80
  ndcg_at_5_warning: 0.60
  recall_at_10_good: 0.80
  recall_at_10_warning: 0.60
  hallucination_rate_good: 0.05
  hallucination_rate_warning: 0.10
  dead_zone_good: 0.20
  dead_zone_warning: 0.30
  ann_recall_good: 0.95
  ann_recall_warning: 0.90

runtime:
  seed: 42
  cache_dir: null
  max_cache_size_gb: 20.0
  cost_budget_usd: null
  offline: false
  log_level: INFO
  embedding_concurrency: 8
  judge_concurrency: 4
  vectordb_concurrency: 16
  langdetect_min_confidence: 0.70
```

---

## 9. Versioning & Stability

- The package follows **SemVer**.
- The Python API surface (`justrag.scan`, `justrag.fix`, `justrag.bench`, `ScanResult`, `ModuleResult`) is **stable** within a major version.
- The CLI flag surface is **stable** within a major version; new flags may be added.
- `justrag.yaml` schema is **versioned** via a top-level `version: 1` field; loader auto-migrates to current.
- Connector internals, prompt templates, and module algorithms are **internal** — may change in minor releases.

---

## 10. Testing Strategy (system-wide)

| Layer | Tooling | Coverage target |
|---|---|---|
| Unit (per-function, deterministic) | `pytest` | 90% |
| Module integration (real FAISS, mocked providers) | `pytest` + `respx` for HTTP | 80% |
| Connector contract tests (live, opt-in) | `pytest -m live` with `justrag_LIVE=1` | smoke per provider |
| End-to-end CLI | `typer.testing.CliRunner` against a fixtures corpus | every CLI subcommand |
| Snapshot tests | `syrupy` for HTML report and JSON schema | yes |
| Performance regression | `pytest-benchmark` on `core.metrics` and `modules.chunking` | tracked over time |

Per-module testing details are in each module's LLD §9.

---

## 11. Open Questions / Future Work

1. **Telemetry opt-in.** Should a future release ship anonymous usage telemetry (module verdict distributions, no corpus data)? Default `false`, env-var opt-in.
2. **Distributed scan.** For corpora > 1M chunks, do we shard `Module 1`'s 2D sweep across workers? Out of scope for v1.
3. **Custom modules.** Plugin interface (`importlib.metadata` entry-points) so users can register `modules/*` and `connectors/*` from third-party packages.
4. **Streaming reports / EventBus.** Remote or richer real-time event streaming is deferred to v1.1; v1 keeps local progress rendering only.
