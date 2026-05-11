# 10 — Connectors LLD

> Detailed design for `justrag/connectors/`. Defines provider-agnostic protocols for vector DBs, embedding models, and rerankers, plus per-provider implementations and the shared registry.

---

## 1. Goals

1. Provide three stable Python protocols — `VectorDBConnector`, `EmbedderConnector`, `RerankerConnector` — used by every module.
2. Centralise **rate limiting**, **retry/backoff**, **cost tracking**, **caching**, and **auth** so no module repeats this logic.
3. Allow new providers to be added by writing a single ~150-line file plus a registry entry.
4. Support **local** (no-network) implementations for BGE / E5 / FAISS so `--offline` works end-to-end.
5. Be testable: every connector ships an `inmem` mock variant for fast tests.

---

## 2. Module Layout

```
connectors/
├── __init__.py
├── base.py                 # Protocols + base classes (VectorDBConnector, ...)
├── registry.py             # provider name → factory
├── retry.py                # tenacity-based retry/backoff helpers
├── ratelimit.py            # token-bucket per (provider, model)
├── cost.py                 # CostEvent emission + per-provider rate cards
├── auth.py                 # API key resolution from env, .env, OS keychain
├── vectordbs/
│   ├── base.py             # VectorDBConnector ABC
│   ├── pinecone.py
│   ├── qdrant.py
│   ├── weaviate.py
│   ├── chroma.py
│   ├── milvus.py
│   └── inmem.py            # in-memory FAISS-backed mock for tests + scan validation
├── embeddings/
│   ├── base.py             # EmbedderConnector ABC
│   ├── openai.py
│   ├── cohere.py
│   ├── bge.py              # local sentence-transformers
│   ├── e5.py               # local sentence-transformers
│   ├── huggingface.py      # HF Inference API + Text Embeddings Inference
│   └── inmem.py            # deterministic hash-based mock
└── rerankers/
    ├── base.py             # RerankerConnector ABC
    ├── cohere.py
    ├── bge.py              # local cross-encoder via sentence-transformers
    └── inmem.py
```

---

## 3. Protocols (`base.py`)

### 3.1 EmbedderConnector

```python
class EmbedderConnector(Protocol):
    name: str                                # "openai/text-embedding-3-small"
    provider: str
    model: str
    dim: int                                 # output dimension
    is_local: bool                           # True for BGE/E5

    async def embed_passages(self, texts: list[str]) -> np.ndarray:
        """(N, dim) float32, L2-normalised. Auto-batches at provider limit."""

    async def embed_query(self, text: str) -> np.ndarray: ...

    def estimate_cost_usd(self, *, n_tokens: int) -> float: ...

    def token_count(self, text: str) -> int:
        """Provider-correct tokenizer (tiktoken for OpenAI, etc.)."""
```

### 3.2 VectorDBConnector

```python
class QueryHit(BaseModel):
    chunk_id: str
    score: float                             # cosine or provider-native
    metadata: dict[str, Any] = {}

class IndexStats(BaseModel):
    n_vectors: int
    dim: int
    index_type: str                          # "hnsw" | "ivfpq" | "flat" | ...
    ef_construction: int | None = None
    ef_search: int | None = None

class VectorDBConnector(Protocol):
    name: str
    provider: str
    is_self_hosted: bool

    async def query(self, vector: np.ndarray, top_k: int, *, filter: dict[str, Any] | None = None) -> list[QueryHit]: ...
    async def get_index_stats(self) -> IndexStats: ...
    async def fetch_vectors_paginated(self) -> AsyncIterator[tuple[str, np.ndarray]]: ...

    def supports_ef_sweep(self) -> bool: ...
    async def get_ef_search(self) -> int: ...
    async def set_ef_search(self, ef: int) -> None: ...

    async def close(self) -> None: ...
```

### 3.3 RerankerConnector

```python
class RerankerConnector(Protocol):
    name: str
    provider: str
    model: str
    is_local: bool

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Returns one score per passage (higher = more relevant)."""

    def estimate_cost_usd(self, *, n_pairs: int, avg_passage_tokens: int) -> float: ...
```

---

## 4. Registry (`registry.py`)

```python
class ConnectorRegistry:
    _embedders: dict[str, type[EmbedderConnector]] = {}
    _vectordbs: dict[str, type[VectorDBConnector]] = {}
    _rerankers: dict[str, type[RerankerConnector]] = {}

    @classmethod
    def register_embedder(cls, provider: str): ...   # decorator
    @classmethod
    def register_vectordb(cls, provider: str): ...
    @classmethod
    def register_reranker(cls, provider: str): ...

    @classmethod
    def make_embedder(cls, cfg: EmbeddingConfig) -> EmbedderConnector: ...
    @classmethod
    def make_vectordb(cls, cfg: VectorDBConfig) -> VectorDBConnector: ...
    @classmethod
    def make_reranker(cls, cfg: RerankerConfig) -> RerankerConnector: ...

# Each provider file calls e.g.:
@ConnectorRegistry.register_embedder("openai")
class OpenAIEmbedder(BaseEmbedder): ...
```

A future plugin entry-point (`justrag.connectors`) lets third-party packages register additional providers without modifying core code.

---

## 5. Cross-Cutting Behaviour

### 5.1 Retry & Backoff (`retry.py`)

```python
RETRYABLE = (httpx.ConnectError, httpx.ReadTimeout, ProviderQuotaError)

retry_provider = tenacity.AsyncRetrying(
    retry=retry_if_exception_type(RETRYABLE),
    wait=wait_random_exponential(min=0.5, max=8),
    stop=stop_after_attempt(5),
    reraise=True,
)

# usage:
async for attempt in retry_provider:
    with attempt:
        resp = await client.post(...)
```

429s with `Retry-After` headers honour the header (tenacity hook).

### 5.2 Rate Limiting (`ratelimit.py`)

Per-provider token-bucket so we never exceed published RPM/TPM:

```python
class TokenBucket:
    def __init__(self, rate_per_min: float, capacity: float | None = None): ...
    async def acquire(self, cost: float = 1.0) -> None: ...
```

Defaults are conservative (e.g., OpenAI: 3000 RPM; Cohere: 600 RPM). Users can override via:

```yaml
runtime:
  rate_limits:
    openai: { rpm: 3000, tpm: 1000000 }
```

### 5.3 Cost Tracking (`cost.py`)

```python
@dataclass
class RateCard:
    input_per_1k: float
    output_per_1k: float = 0.0      # for completions; 0 for embeddings/rerankers
    rerank_per_1k_pairs: float = 0.0

RATE_CARDS: dict[tuple[str, str], RateCard] = {
    ("openai", "text-embedding-3-small"):  RateCard(input_per_1k=0.00002),
    ("openai", "text-embedding-3-large"):  RateCard(input_per_1k=0.00013),
    ("openai", "gpt-4o"):                  RateCard(input_per_1k=0.0025, output_per_1k=0.01),
    ("openai", "gpt-4o-mini"):             RateCard(input_per_1k=0.00015, output_per_1k=0.0006),
    ("cohere", "rerank-english-v3.0"):     RateCard(rerank_per_1k_pairs=2.0),
    ("anthropic", "claude-3-5-sonnet"):    RateCard(input_per_1k=0.003, output_per_1k=0.015),
    # local models:
    ("bge", "*"):                          RateCard(0.0),
    ("e5",  "*"):                          RateCard(0.0),
}
```

Rate cards are versioned in source — they may shift; users can override with a YAML `runtime.rate_cards_override` block.

A `CostEvent` is emitted on every call (cached or not) and aggregated by the orchestrator. Caches set `cached=True` and `usd=0.0` so users see exact savings.

### 5.4 Auth (`auth.py`)

**BYOK-only policy:** justrag never ships embedded API keys and never substitutes a default “free” or shared key when a credential is missing. A missing or invalid key for a connector that needs one fails fast with `ProviderAuthError` / `ConfigError` and remediation text.

API keys resolution order:

```
explicit cfg field  >  ${ENV_VAR} substitution in YAML  >  process env var by convention
                                                            (OPENAI_API_KEY, COHERE_API_KEY, ...)
```

Optional integration with the OS keychain (`keyring` library) is lazy-loaded — users opt in via:

```yaml
runtime:
  auth_backend: keyring         # default: "env"
```

---

## 6. Vector DB Connectors

Each implementation is ~150–250 lines: client init, `query`, `get_index_stats`, optional `set_ef_search`. They share a common base:

```python
class BaseVectorDB(VectorDBConnector):
    def __init__(self, cfg: VectorDBConfig): ...

    async def query(self, vector, top_k, filter=None) -> list[QueryHit]:
        await self._ratelimiter.acquire()
        async with retry_provider:
            with self._stopwatch.step("vector_search"):
                return await self._raw_query(vector, top_k, filter=filter)

    @abstractmethod
    async def _raw_query(self, vector, top_k, filter) -> list[QueryHit]: ...
```

### 6.1 Provider Notes

| Provider | Score normalisation | `set_ef_search` | Notes |
|---|---|---|---|
| **Qdrant** | Dot product → cosine since vectors are normalised | `client.update_collection(hnsw_config=HnswConfigDiff(ef=ef))` | Self-hosted detection: URL `localhost`/private IP |
| **Pinecone** | cosine native | not supported | `serverless` vs `pod` distinction; both = `is_self_hosted=False` |
| **Weaviate** | cosine native | only on self-hosted (`vectorIndexConfig.efSearch`) | Cloud → `is_self_hosted=False` |
| **Chroma** | cosine native | `collection.modify(metadata={"hnsw:search_ef": ef})` | Default local |
| **Milvus** | IP/cosine selectable | `client.set_search_params({"params": {"ef": ef}})` | Self-hosted by default |

### 6.2 `inmem.py`

A FAISS-backed in-memory implementation that mirrors the protocol:

```python
class InMemoryVectorDB(BaseVectorDB):
    """For tests, scan validation rerun, and offline mode."""
    def upsert(self, ids: list[str], vectors: np.ndarray) -> None: ...
```

---

## 7. Embedding Connectors

### 7.1 OpenAI / Cohere (API)

```python
class OpenAIEmbedder(BaseEmbedder):
    async def _embed_batch(self, texts: list[str]) -> np.ndarray:
        await self._ratelimiter.acquire(cost=sum(map(self.token_count, texts)))
        async with retry_provider:
            resp = await self._client.embeddings.create(model=self.model, input=texts)
            return np.asarray([d.embedding for d in resp.data], dtype=np.float32)
```

Chunk batches at provider limits:
- OpenAI: 2048 inputs / 8192 tokens combined per request → we chunk at 100 inputs per request.
- Cohere: 96 inputs per request.

L2-normalisation is applied after the call so all downstream code can use dot product as cosine.

### 7.2 Local (BGE / E5)

```python
class BGEEmbedder(BaseEmbedder):
    is_local = True
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        self.st = SentenceTransformer(cfg.model, device=_resolve_device())

    async def _embed_batch(self, texts):
        # run in default ThreadPoolExecutor; sentence-transformers is CPU/GPU sync
        return await asyncio.to_thread(self.st.encode, texts, normalize_embeddings=True)
```

`_resolve_device()` checks `cuda > mps > cpu` automatically; user can override via `embedding.extra.device`.

### 7.3 Tokenisation

| Provider | Tokenizer |
|---|---|
| OpenAI | `tiktoken.get_encoding("cl100k_base")` |
| Cohere | `cohere.Tokenizer(model=...)` (cached) |
| BGE / E5 | `AutoTokenizer.from_pretrained(model)` |
| HuggingFace | `AutoTokenizer.from_pretrained(model)` |

Tokenizers are loaded lazily on first `token_count` call and cached at module level.

---

## 8. Reranker Connectors

### 8.1 Cohere

```python
class CohereReranker(BaseReranker):
    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        await self._ratelimiter.acquire()
        async with retry_provider:
            resp = await self._client.rerank(
                model=self.model, query=query, documents=passages,
                top_n=len(passages),    # we want all scores for downstream Pareto math
            )
        # Cohere returns `(index, relevance_score)` — we map back to input order
        scores = [0.0] * len(passages)
        for r in resp.results:
            scores[r.index] = r.relevance_score
        return scores
```

### 8.2 BGE Local Cross-Encoder

```python
class BGEReranker(BaseReranker):
    is_local = True
    def __init__(self, cfg):
        from sentence_transformers import CrossEncoder
        self.ce = CrossEncoder(cfg.model, device=_resolve_device())

    async def rerank(self, query, passages):
        pairs = [(query, p) for p in passages]
        return await asyncio.to_thread(self.ce.predict, pairs, convert_to_numpy=True).tolist()
```

---

## 9. Mock / Test Implementations

All three `inmem` connectors are deterministic and free:

- **InMemoryVectorDB**: FAISS-backed; honours `set_ef_search` no-op.
- **InMemoryEmbedder**: maps text → SHA-256-derived deterministic vector. Useful for ranking-stable unit tests.
- **InMemoryReranker**: scores = inverse position; verifies pipelines without LLMs.

Activated via `--connector-mock` CLI flag or `justrag_CONNECTOR_MOCK=1`.

---

## 10. Configuration Mapping

```yaml
embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: ${OPENAI_API_KEY}        # core/config.py expands
  batch_size: 100
  extra:                            # provider-specific
    timeout: 30
    max_retries: 5

vectordb:
  provider: qdrant
  url: http://localhost:6333
  collection: my_collection
  api_key: ${QDRANT_API_KEY}
  extra:
    prefer_grpc: true
    ef_search: 64

reranker:
  provider: cohere
  model: rerank-english-v3.0
  api_key: ${COHERE_API_KEY}
  top_n: 5
```

The connector base class accepts only known fields; `extra` is a `dict[str, Any]` whitelisted per provider in their constructors.

---

## 11. Observability

Every connector emits structured log lines:

```json
{"event":"connector.call","provider":"openai","model":"text-embedding-3-small","op":"embed",
 "n":100,"latency_ms":312,"input_tokens":18234,"usd":0.000365,"cached":false,"attempt":1}
```

Aggregated counters (per scan run):

```python
class ConnectorStats(BaseModel):
    provider: str
    model: str
    n_calls: int
    n_cached: int
    n_retries: int
    total_input_tokens: int
    total_output_tokens: int
    total_usd: float
    total_latency_ms: int
```

Rendered in HTML report's "Connector Activity" appendix.

---

## 12. Error Handling

| Source | Translates to |
|---|---|
| HTTP 401 / 403 | `ProviderAuthError` (CRITICAL — abort module) |
| HTTP 429 | `ProviderQuotaError` → retry; on exhaust, raise `ConnectorError` |
| HTTP 5xx | retry with backoff |
| Network timeout | retry with backoff |
| Local model load failure | `ConnectorError("local.load_failed", remediation="Install torch + sentence-transformers")` |
| Vector dim mismatch | `ConnectorError("dim.mismatch")` with details |

All `ConnectorError` subclasses include `provider` and `model` for the user.

---

## 13. Testing Strategy

| Layer | Tests |
|---|---|
| Protocol conformance | Each connector class statically checked against `Protocol` via `runtime_checkable` + a per-provider parameterised test suite |
| HTTP mocking | `respx` against OpenAI/Cohere fixtures; assert request bodies + auth headers |
| Retry/rate limit | Inject 429 → assert backoff; injection 5×fail → assert raises; rate limiter throttling honours `rpm` |
| Cost emission | Every call produces a CostEvent with correct `usd` per rate card; cached calls have `usd=0` |
| Local connectors | `bge-small` smoke test on 3 sentences; ensure no network egress (custom transport that asserts no external calls) |
| Live `-m live` | Optional, gated on `justrag_LIVE=1`; runs a single embed + query + rerank against real providers |
| `inmem` | Deterministic outputs; supports test harness for module-level integration tests |

---

## 14. Open Questions

1. **gRPC vs HTTP** for Qdrant/Milvus. We default to HTTP for portability; gRPC opt-in via `extra.prefer_grpc: true`. Should we auto-detect and prefer gRPC in self-hosted mode?
2. **Vector type optimisation.** Some providers support int8/binary embeddings. Adding a `dtype` field to `embedding` config (`float32` default) is worth a v1.1 pass — it changes both connector behaviour and ANN recall trade-offs (Module 3).
3. **Streaming embeddings.** Worth supporting for very large corpora to avoid materialising `np.ndarray` of all chunks. Defer to v1.1 with a streaming variant of `embed_passages`.
4. **Rate-card freshness.** Provider prices change. We should checksum rate cards and warn users on `justrag scan` if their installed rate card is older than 90 days.
