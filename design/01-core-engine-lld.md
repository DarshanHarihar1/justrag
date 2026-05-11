# 01 — Core Engine LLD

> Detailed design for `justrag/core/`. Contains the shared types, config schema, dataset I/O, synthetic Q&A generation, language detection, metrics, verdict engine, cache, async runtime, and error taxonomy. Every module depends on this package.

---

## 1. Goals

1. Provide a single, validated source of truth for runtime configuration (`justrag.yaml`).
2. Load corpora from heterogeneous sources (PDF, TXT, JSON, CSV) into a normalised `Corpus` object.
3. Auto-generate evaluation queries and ground-truth chunk IDs when the user has none.
4. Expose deterministic, tested implementations of standard IR metrics (NDCG, MRR, Precision, Recall, Hit).
5. Centralise threshold-driven verdict logic so module thresholds stay user-configurable.
6. Provide caching, logging, and error primitives reused by every module.

### 1.1 Bring your own API keys (BYOK)

justrag is **BYOK-only** for every paid or hosted capability:

- **Embeddings**, **vector DBs**, **rerankers**, **LLM judge**, **answer generation**, and **synthetic query generation** each require credentials the user supplies (typically via `api_key: ${ENV_VAR}` in `justrag.yaml` or convention-based env vars documented per connector).
- The product **does not embed vendor API keys**, **does not silently substitute free tiers**, and **does not default to shared keys** (e.g. OpenRouter or other aggregators) for synth or embeddings.
- **Local** connectors (e.g. BGE/E5 on CPU/GPU) incur **$0** API cost but still run on the user’s machine.

Missing or unresolved credentials for a code path that needs them → **`ConfigError`** or **`ProviderAuthError`** at startup or before the first call, with remediation text pointing to the required env var or config field.

---

## 2. Config Schema (`core/config.py`)

### 2.1 Pydantic Model Tree

```python
# justrag/core/config.py
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator
from platformdirs import user_cache_dir

class CorpusConfig(BaseModel):
    path: Path
    format: Literal["pdf", "txt", "json", "csv", "auto"] = "auto"
    glob: str | None = None              # override default *.{format}
    encoding: str = "utf-8"
    max_files: int | None = None         # cap for huge corpora during dev

class VectorDBConfig(BaseModel):
    provider: Literal["pinecone", "qdrant", "weaviate", "chroma", "milvus"]
    url: str | None = None
    api_key: str | None = None           # supports ${ENV_VAR}
    collection: str
    namespace: str | None = None         # pinecone-specific
    extra: dict[str, str] = {}           # provider-specific knobs

class EmbeddingConfig(BaseModel):
    provider: Literal["openai", "cohere", "huggingface", "bge", "e5"]
    model: str
    api_key: str | None = None
    sample_size: int | None = 1000       # None = full corpus
    batch_size: int = 64
    dimensions: int | None = None        # explicit override (matryoshka)

    @field_validator("sample_size")
    @classmethod
    def _validate_sample_size(cls, v: int | None) -> int | None:
        if v is not None and v <= 0:
            raise ValueError("embedding.sample_size must be > 0, or null for full corpus")
        return v

class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence"] = "recursive"
    chunk_size: int = 512
    overlap_pct: float = 0.10

class RetrievalConfig(BaseModel):
    mode: Literal["dense", "sparse", "hybrid"] = "dense"
    top_k: int = 10
    sparse_weight: float = 0.5           # used when mode="hybrid"
    bm25_tokenizer: str = "english"      # see Module 4

class RerankerConfig(BaseModel):
    provider: Literal["cohere", "bge", "none"] = "none"
    model: str | None = None
    api_key: str | None = None
    top_n: int = 5

class GenerationConfig(BaseModel):
    provider: str
    model: str
    api_key: str | None = None
    prompt_template: Path | None = None  # default uses bundled template
    max_tokens: int = 1024
    temperature: float = 0.0

class JudgeConfig(BaseModel):
    provider: str
    model: str
    api_key: str | None = None
    metrics: list[Literal[
        "faithfulness", "correctness", "hallucination", "context_utilization"
    ]] = ["faithfulness", "correctness", "hallucination"]
    generation: GenerationConfig | None = None
    answers_file: Path | None = None     # mutually exclusive with generation

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if self.generation and self.answers_file:
            raise ValueError("judge.generation and judge.answers_file are mutually exclusive")
        return self

class SynthLLMConfig(BaseModel):
    """
    LLM used only for synthetic Q&A when `evaluation.queries` is None.
    BYOK: user must supply credentials; justrag ships no API keys and does not
    fall back to free or shared third-party models.
    """
    provider: str                        # LiteLLM routing id, e.g. "openai"
    model: str
    api_key: str | None = None             # supports ${ENV_VAR}; MUST resolve when synth runs

class EvaluationConfig(BaseModel):
    queries: Path | None = None
    ground_truth: Path | None = None
    k_values: list[int] = [1, 3, 5, 10]
    n_synth_queries: int = 200           # used when queries is None
    synth: SynthLLMConfig | None = None    # required when queries is None (see model_validator below)

    @model_validator(mode="after")
    def _synth_byok_when_auto_queries(self):
        if self.queries is None:
            if self.synth is None:
                raise ValueError("evaluation.synth is required when evaluation.queries is None")
            # For hosted LLM providers, `api_key` must resolve after env expansion; local routes
            # may omit it. Missing keys fail at call time with `ProviderAuthError`, not silent fallback.
        return self

class ThresholdsConfig(BaseModel):
    """Override the default Verdict thresholds per metric."""
    ndcg_at_5_good: float = 0.80
    ndcg_at_5_warning: float = 0.60
    recall_at_10_good: float = 0.80
    recall_at_10_warning: float = 0.60
    hallucination_rate_good: float = 0.05
    hallucination_rate_warning: float = 0.10
    dead_zone_good: float = 0.20
    dead_zone_warning: float = 0.30
    ann_recall_good: float = 0.95
    ann_recall_warning: float = 0.90
    # ... full table in §5

class RuntimeConfig(BaseModel):
    seed: int = 42
    cache_dir: Path = Path(user_cache_dir("justrag"))
    max_cache_size_gb: float = 20.0
    cost_budget_usd: float | None = None
    offline: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    embedding_concurrency: int = 8       # lower this if provider 429s (token/RPM limits)
    judge_concurrency: int = 4
    vectordb_concurrency: int = 16
    langdetect_min_confidence: float = 0.70

class JustragConfig(BaseModel):
    version: Literal[1] = 1
    corpus: CorpusConfig
    vectordb: VectorDBConfig
    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    judge: JudgeConfig | None = None
    evaluation: EvaluationConfig = EvaluationConfig()
    thresholds: ThresholdsConfig = ThresholdsConfig()
    runtime: RuntimeConfig = RuntimeConfig()

    model_config = ConfigDict(extra="forbid")  # typos in YAML fail loudly
```

`Recommendation.config_patch` paths in all modules MUST target this schema using absolute JSON pointers (for example: `/chunking/chunk_size`, `/embedding/model`, `/retrieval/top_k`).

### 2.2 Loader

```python
def load_config(path: Path | str) -> JustragConfig:
    MIN_SUPPORTED_CONFIG_VERSION = 1
    CURRENT_CONFIG_VERSION = 1
    path = Path(path).resolve()
    raw_text = path.read_text(encoding="utf-8")
    expanded = _expand_env(raw_text)              # ${VAR} → os.environ["VAR"]
    data = ruamel.yaml.YAML(typ="safe").load(expanded)
    version = int(data.get("version", 1))
    if version < MIN_SUPPORTED_CONFIG_VERSION:
        raise ConfigError(
            code="config.version_too_old",
            remediation="Run `justrag migrate` to update config schema.",
        )
    if version > CURRENT_CONFIG_VERSION:
        raise ConfigError(
            code="config.version_too_new",
            remediation="Upgrade justrag to a version that supports this config.",
        )
    cfg = JustragConfig.model_validate(data)
    cfg = _resolve_paths(cfg, base=path.parent)   # make all Path fields absolute
    return cfg

def _expand_env(text: str) -> str:
    """Replace ${VAR} and ${VAR:-default}; raise ConfigError if VAR missing."""

def _resolve_paths(cfg: JustragConfig, *, base: Path) -> JustragConfig:
    """Walk the model, make every Path absolute relative to `base`."""
```

**Round-trip writer** lives in `fix/rewriter.py` (see [09 — Auto-Fix](./09-auto-fix-engine-lld.md)) — it preserves comments and YAML formatting on patch.

---

## 3. Dataset (`core/dataset.py`)

### 3.1 Models

```python
class Document(BaseModel):
    id: str                              # stable hash of (path, page, section)
    source_path: Path
    page: int | None = None              # PDF page, or chunk-row for csv/json
    section: str | None = None
    text: str
    metadata: dict[str, Any] = {}        # {"title": ..., "author": ..., free-form}

class Corpus(BaseModel):
    documents: list[Document]
    source_root: Path
    total_chars: int

    @property
    def n_docs(self) -> int: ...

class Query(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = {}        # {"category": "numeric", ...}

class GroundTruthEntry(BaseModel):
    query_id: str
    relevant_chunk_ids: list[str]        # primary
    relevant_doc_ids: list[str] = []     # fallback granularity
    answer: str | None = None            # ground-truth answer for Module 6
    relevance_grades: dict[str, int] = {} # graded NDCG: chunk_id → 0..3

class GroundTruth(BaseModel):
    entries: dict[str, GroundTruthEntry]  # keyed by query_id
```

### 3.2 Loaders

```python
class CorpusLoader(Protocol):
    suffix: tuple[str, ...]
    def load(self, path: Path, cfg: CorpusConfig) -> list[Document]: ...

# Concrete loaders:
class PDFLoader(CorpusLoader):       # pypdfium2; one Document per page
class TextLoader(CorpusLoader):      # *.txt; one Document per file
class JSONLoader(CorpusLoader):      # JSONL, fields: id, text, metadata
class CSVLoader(CorpusLoader):       # configurable text/id columns

def load_corpus(cfg: CorpusConfig) -> Corpus:
    """
    1. Resolve glob (default = {format}/*.{ext}); raise CorpusError if empty.
    2. Choose loader by extension when format='auto'.
    3. Load files in parallel (ThreadPoolExecutor for I/O).
    4. Compute stable doc.id = sha1(
           f"{path_relative_to_corpus_root}:{page}:{section}"
       )[:16], where `path_relative_to_corpus_root` is relative to
       resolved `cfg.path` (not cwd, not config dir).
    5. Return Corpus.
    """
```

### 3.3 Ground-Truth I/O

```python
def load_ground_truth(path: Path) -> GroundTruth: ...

def save_ground_truth(gt: GroundTruth, path: Path) -> None: ...
```

JSON schema (validated on load):

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "patternProperties": {
    "^q[0-9a-f]+$": {
      "type": "object",
      "required": ["query_id", "relevant_chunk_ids"],
      "properties": {
        "query_id": {"type": "string"},
        "relevant_chunk_ids": {"type": "array", "items": {"type": "string"}},
        "relevant_doc_ids": {"type": "array", "items": {"type": "string"}},
        "answer": {"type": "string"},
        "relevance_grades": {"type": "object", "additionalProperties": {"type": "integer"}}
      }
    }
  }
}
```

---

## 4. Synthetic Q&A (`core/synth.py`)

### 4.1 Goal

Generate `(query, relevant_chunk_ids, answer)` triples from raw documents using LiteLLM, so users with no labelled data can still run justrag.

Synth calls use **`evaluation.synth`** (`provider`, `model`, `api_key`) exclusively — same BYOK rules as the rest of the stack; there is no alternate “free model” path when keys are absent.

### 4.2 Algorithm

```
INPUT: corpus, n_synth_queries, llm_model
─────────────────────────────────────────
1. Stratified-sample documents by source file:
     - Base pass: 1 chunk candidate per source file.
     - If #source_files < n_synth_queries, allocate additional candidates
       proportionally to file character length until target coverage is reached.
2. For each sampled doc, chunk locally at 512 tokens (fixed-pass, no overlap)
   using a baseline RecursiveCharacterTextSplitter — these chunks become
   *candidate gold passages*.
3. For each candidate chunk c:
     a. Set questions_per_chunk:
          - 2 for chunk <= 256 tokens
          - 3 for 257..512 tokens
          - 4 for > 512 tokens
        Call LLM with QA_GEN_PROMPT(c, n=questions_per_chunk) → JSON list.
     b. Filter:
        - question length 5..30 tokens
        - answer length ≤ 200 tokens
        - reject yes/no/single-word questions
        - reject if cosine(embed(question), embed(other_question_in_batch)) > 0.92
     c. Tag the gold chunk_id = sha1(c.text)[:16].
     d. Populate `relevance_grades = {chunk_id: 1}` (binary grades in graded schema).
4. Stop once n_synth_queries are accepted (with 30% buffer to allow for filter rejects).
5. Persist to ./queries.json and ./gt.json next to the config (or --out path).
```

### 4.3 Prompt

```python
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
```

`temperature=0.4`, `seed=cfg.runtime.seed`. Each call is cached on `sha1(prompt+model)`.

### 4.4 Public API

```python
async def generate(
    corpus: Corpus,
    cfg: JustragConfig,
    *,
    out_queries: Path,
    out_gt: Path,
    n: int | None = None,
) -> tuple[list[Query], GroundTruth]: ...
```

### 4.5 Cost guard

Before calling the LLM, `synth.generate` estimates cost via LiteLLM's `completion_cost` helper and raises `CostBudgetError` if it would exceed the configured budget — same flow as in connectors.

---

## 5. Language Detection (`core/langdetect.py`)

### 5.1 Goal

Catch English-only embedding models being applied to non-English corpora — a common silent failure.

### 5.2 Implementation

```python
ENGLISH_ONLY_MODELS = {
    ("openai", "text-embedding-ada-002"),
    ("bge", "bge-small-en-v1.5"),
    ("bge", "bge-large-en-v1.5"),
    ("e5", "e5-small"), ("e5", "e5-base"), ("e5", "e5-large"),
}

def detect_corpus_language(documents: list[Document], *, sample_size: int = 50) -> str:
    """
    1. RNG-pick min(sample_size, len(documents)) docs (seeded).
    2. Concatenate first 500 chars of each.
    3. Call `langdetect.detect_langs(concatenated_text)` once.
    4. Return top iso-639-1 code; "und" if confidence < cfg.runtime.langdetect_min_confidence.
    """

def check_language_compatibility(
    corpus: Corpus, cfg: JustragConfig
) -> list[Warning]:
    lang = detect_corpus_language(corpus.documents)
    out: list[Warning] = []
    if lang != "en" and lang != "und":
        if (cfg.embedding.provider, cfg.embedding.model) in ENGLISH_ONLY_MODELS:
            out.append(Warning(
                level=WarningLevel.CRITICAL,
                source="langdetect",
                message=f"Non-English corpus ({lang}) with English-only model "
                        f"{cfg.embedding.model}.",
                remediation="Use multilingual-e5-large or "
                            "paraphrase-multilingual-mpnet-base-v2.",
            ))
        if cfg.retrieval.mode in ("sparse", "hybrid") and cfg.retrieval.bm25_tokenizer == "english":
            out.append(Warning(
                level=WarningLevel.WARNING,
                source="langdetect",
                message=f"BM25 using English tokenizer on {lang} corpus.",
                remediation=f"Set retrieval.bm25_tokenizer to '{lang}'.",
            ))
    return out
```

---

## 6. Caching Layout

Disk layout under `cache_dir`:

```
~/.justrag/cache/
├── embeddings/
│   ├── openai__text-embedding-3-small/
│   │   └── <chunk_sha1>.bin           # raw float32 vector, no header
│   ├── bge__bge-large-en-v1.5/
│   │   └── ...
├── judge/
│   ├── openai__gpt-4o/
│   │   └── <prompt_sha1>.json         # {"response": ..., "ts": ...}
└── runs/
    └── <run_id>/
        ├── scan_result.json           # ScanResult dump
        ├── module_results/<m>.json
        └── artefacts/                 # large blobs (UMAP coords, dead-zone exports)
```

`Cache.get_or_set` uses an `asyncio.Lock` per key to prevent thundering-herd duplicate work in concurrent scenarios.

---

## 7. Metrics (`core/metrics.py`)

### 7.1 Public Functions

```python
def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """|retrieved[:k] ∩ relevant| / k"""

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """|retrieved[:k] ∩ relevant| / |relevant|; 0 if relevant empty"""

def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """1.0 if any of retrieved[:k] ∈ relevant else 0.0"""

def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank_of_first_relevant; 0 if none."""

def ndcg_at_k(
    retrieved: list[str],
    grades: dict[str, int] | set[str],
    k: int,
) -> float:
    """
    If `grades` is a set: binary relevance (grade=1 for members).
    If dict: graded relevance.
    DCG = sum((2^grade - 1) / log2(rank + 1))
    IDCG normalises by best possible ordering.
    """
```

### 7.2 Aggregation

```python
class MetricBundle(BaseModel):
    precision_at_k: dict[int, float]     # k → mean over queries
    recall_at_k: dict[int, float]
    hit_at_k: dict[int, float]
    ndcg_at_k: dict[int, float]
    mrr: float
    n_queries: int
    n_zero_recall: int                   # queries where recall@max(k)=0

def aggregate(
    per_query_results: list[PerQueryResult], k_values: list[int]
) -> MetricBundle: ...
```

### 7.3 Properties (tested as invariants)

- `precision_at_k(R, rel, k) ≤ 1.0`
- `recall_at_k(R, rel, k) ≤ 1.0`
- `ndcg_at_k(R, rel, k) ∈ [0, 1]`
- `hit_at_k ≥ ⌈precision_at_k × k⌉ / k` (sanity)
- Empty `relevant` → all metrics return `0.0` (not `NaN`).
- Empty `retrieved` → all metrics return `0.0`.

These are property-tested with `hypothesis`.

---

## 8. Verdict Engine (`core/verdict.py`)

### 8.1 Default Threshold Table

| Metric (canonical name) | Good threshold | Warning threshold | Critical condition | Direction | Source |
|---|---|---|---|---|---|
| `ndcg_at_5` | 0.80 | 0.60 | 0.60 | higher-better | M1, M2, M4 |
| `recall_at_10` | 0.80 | 0.60 | 0.60 | higher-better | M1, M2, M4 |
| `mrr` | 0.70 | 0.50 | 0.50 | higher-better | M4, M5 |
| `dead_zone_ratio` | ≤ 0.20 | ≤ 0.30 | > 0.30 | lower-better | M1 |
| `intra_cosine_mean` | ≤ 0.55 | ≤ 0.65 | > 0.65 | lower-better | M2 |
| `query_doc_alignment` | 0.70 | 0.55 | 0.55 | higher-better | M2 |
| `p95_warm_ms` | ≤ 100 | ≤ 250 | > 250 | lower-better | M3 |
| `ann_recall` | 0.95 | 0.90 | 0.90 | higher-better | M3 |
| `faithfulness` | 0.90 | 0.75 | 0.75 | higher-better | M6 |
| `hallucination_rate` | ≤ 0.05 | ≤ 0.10 | > 0.10 | lower-better | M6 |
| `context_utilization` | 0.65 | 0.45 | 0.45 | higher-better | M6 |
| `answer_correctness` | 0.85 | 0.65 | 0.65 | higher-better | M6 |

### 8.2 API

```python
class Direction(str, Enum):
    HIGHER_BETTER = "higher_better"
    LOWER_BETTER = "lower_better"

class ThresholdSpec(BaseModel):
    metric: str
    good: float
    warning: float
    direction: Direction

def verdict_for(
    metric: str, value: float, thresholds: ThresholdsConfig
) -> Verdict:
    spec = _spec_for(metric, thresholds)
    if spec.direction is Direction.HIGHER_BETTER:
        if value >= spec.good:    level = VerdictLevel.GOOD
        elif value >= spec.warning: level = VerdictLevel.WARNING
        else:                       level = VerdictLevel.CRITICAL
    else:
        if value <= spec.good:    level = VerdictLevel.GOOD
        elif value <= spec.warning: level = VerdictLevel.WARNING
        else:                       level = VerdictLevel.CRITICAL
    return Verdict(
        level=level, headline=f"{metric}: {value:.2f}",
        metric=metric, value=value, threshold=spec.good,
    )
```

### 8.3 CI Threshold Override

```python
def parse_cli_thresholds(spec: str) -> dict[str, float]:
    """
    "ndcg_at_5=0.65,hallucination_rate=0.10" → {...}
    Used by `justrag scan --threshold ...`.
    """

def evaluate_ci(
    result: ScanResult, *, fail_on: Literal["critical", "warning"],
    overrides: dict[str, float],
) -> tuple[Literal["pass", "fail"], list[str]]: ...
```

---

## 9. Module Base Protocol (`modules/base.py`)

Even though it's under `modules/`, this contract is owned by Core because it crosses package boundaries:

```python
from typing import Protocol

class Module(Protocol):
    name: str                            # "chunking" | "embedding" | ...

    async def run(self, ctx: ScanContext) -> ModuleResult: ...

    def supports(self, ctx: ScanContext) -> bool:
        """Return False to skip (e.g. ef_sweep on managed DB)."""

    def estimate_cost_usd(self, ctx: ScanContext) -> float:
        """Pre-flight estimate for budget check; called before run()."""
```

The orchestrator iterates `[Chunking, Embedding, VectorDB, Retrieval, Reranker, Judge]` and calls these three methods in order, persisting `ModuleResult` to disk after each.

---

## 10. Error Handling Conventions

- Each public Core function declares explicit exceptions in its docstring.
- All `JustragError` subclasses include `code: str` (e.g., `"corpus.empty"`, `"langdetect.low_confidence"`) for stable machine matching by reporters and CI tooling.
- Internal helpers raise generic `ValueError` / `TypeError`; only `JustragError` crosses package boundaries.
- The orchestrator catches `ModuleError` from `Module.run` and converts to a `Verdict(CRITICAL)` so the run continues.

---

## 11. Testing Strategy

| Component | Tests |
|---|---|
| `config.py` | Round-trip load → validate → dump; env-var expansion; missing-var error; unknown-key error; per-field migration once `version: 2` exists |
| `dataset.py` | Each loader against fixtures (3-page PDF, multi-line CSV, JSONL with metadata); doc.id stability across runs |
| `synth.py` | Mocked LiteLLM with `respx`; assert filter rejects yes/no & duplicates; cost-budget abort path |
| `langdetect.py` | Spanish, German, Japanese, mixed-language corpora; English-only model warning fires; `und` handling |
| `metrics.py` | Hand-computed expected values for 5 canonical retrieval scenarios; property tests via `hypothesis` |
| `verdict.py` | Boundary values around `good`/`warning` for every metric in §8.1 in both directions |
| `cache.py` | Concurrent `get_or_set` doesn't double-compute; TTL expiry; corruption recovery |

---

## 12. Open Questions

1. **Graded vs binary relevance.** v1 now writes binary grades (`{chunk_id: 1}`) into `relevance_grades` so graded code paths are exercised. Future option: ask LLM for 0/1/2/3 grades (adds ~30% cost).
2. **Per-document weighting** in stratified sampling — currently uniform; should we weight by char-length so giant PDFs don't dominate?
3. **Config migration policy.** Keep explicit `justrag migrate`; loader rejects unsupported versions using `MIN_SUPPORTED_CONFIG_VERSION` and `CURRENT_CONFIG_VERSION`.
