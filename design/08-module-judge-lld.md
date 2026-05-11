# 08 — Module 6: LLM-as-a-Judge Evaluator LLD

> Detailed design for `justrag/modules/judge/`. Evaluates the *generated answer* of the RAG pipeline along faithfulness, correctness, hallucination rate, and context utilization — and cross-references results with Module 4 retrieval scores.

---

## 1. Goals

1. Score generated answers across four orthogonal axes: **Faithfulness**, **Answer Correctness**, **Hallucination Rate**, **Context Utilization**.
2. Use **separately scoped prompts** per metric to avoid compound grading errors.
3. Support both flows from HLD §Module 6:
   - **A.** justrag generates answers using the configured generation endpoint.
   - **B.** User supplies pre-generated answers via JSONL.
4. Cross-reference per-query hallucinations with Module 4 retrieval scores; simple rule-based messaging in v1, Pearson correlation in v1.1.
5. Surface representative hallucination examples in the HTML report's "Hallucination Examples" section.

---

## 2. Module Layout

```
modules/judge/
├── __init__.py
├── module.py                # JudgeEvaluator
├── generation.py            # answer-generation flow (Option A)
├── prompts.py               # FAITHFULNESS_PROMPT, CORRECTNESS_PROMPT, ...
├── parsers.py               # robust JSON parsers for judge responses
├── faithfulness.py          # faithfulness scorer
├── correctness.py           # correctness scorer
├── hallucination.py         # hallucination detector
├── utilization.py           # context utilization scorer
├── crossref.py              # cross-reference with Module 4 retrieval scores
└── report.py                # artefacts builder
```

---

## 3. Data Models

```python
class GeneratedAnswer(BaseModel):
    query_id: str
    query_text: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]      # what was passed to the LLM
    ground_truth_answer: str | None = None

class Claim(BaseModel):
    text: str
    grounded: bool
    source_chunk_id: str | None = None

class FaithfulnessResult(BaseModel):
    query_id: str
    claims: list[Claim]
    score: float                                 # grounded / total; 1.0 if no claims

class CorrectnessResult(BaseModel):
    query_id: str
    score: float                                 # 0..1, mapped from 1..5 likert / 5
    rationale: str

class UtilizationResult(BaseModel):
    query_id: str
    n_chunks_referenced: int
    n_chunks_provided: int
    score: float                                 # referenced / provided
    referenced_chunk_ids: list[str]

class JudgeQueryResult(BaseModel):
    query_id: str
    faithfulness: FaithfulnessResult | None
    correctness: CorrectnessResult | None
    utilization: UtilizationResult | None
    is_hallucination: bool                       # faithfulness.score < 0.5
    judge_model: str
    judge_cost_usd: float
    judge_latency_ms: int

class JudgeArtefacts(BaseModel):
    per_query: list[JudgeQueryResult]
    aggregate: dict[str, float]                  # canonical metric → mean
    hallucination_examples: list[HallucinationExample]
    crossref: CrossrefReport
    answers_source: Literal["generated", "user_supplied"]

class HallucinationExample(BaseModel):
    query_id: str
    query_text: str
    answer: str
    ground_truth_answer: str | None
    ungrounded_claims: list[str]
    retrieved_chunk_ids: list[str]
    related_recall_at_10: float | None           # from crossref

class CrossrefReport(BaseModel):
    correlation_recall_vs_faithfulness: float | None = None    # Pearson r in v1.1
    n_queries: int
    headline: str                                # "Hallucination correlates with low recall"
```

---

## 4. Answer Sourcing

### 4.1 Option A — justrag Generates

```python
async def generate_answers(
    queries: list[Query],
    retrieval_traces: list[QueryTrace],          # from Module 4
    cfg: GenerationConfig,
) -> list[GeneratedAnswer]:
    """
    For each query:
      1. ctx = "\n\n".join(c.text for c in trace.retrieved[:cfg.top_n_for_gen])
      2. prompt = render(template, query=q.text, context=ctx)
      3. resp = await litellm.acompletion(model=cfg.model, messages=[{"role":"user","content":prompt}],
                                          temperature=0.0, seed=cfg.runtime.seed)
      4. record CostEvent
    """
```

Default prompt template (`prompt_template` in YAML overrides this):

```
Use the context below to answer the question. If the context does not contain
the answer, reply "I don't know."

Context:
{context}

Question:
{query}

Answer:
```

Generation is **never** done implicitly — it's only triggered when the user has explicitly configured `judge.generation` (see HLD §Module 6 Key Design Constraint).

### 4.2 Option B — User-Supplied Answers

JSONL schema for `judge.answers_file`:

```jsonl
{"query_id": "q1a2b3", "query_text": "...", "answer": "...", "retrieved_chunk_ids": ["c1","c2"]}
{"query_id": "q4c5d6", "query_text": "...", "answer": "...", "retrieved_chunk_ids": ["c3","c4"]}
```

The loader joins this with the in-memory chunk store (built from Module 1's best chunking) to populate `retrieved_chunks`. Missing chunks → `WARNING("judge.missing_chunks")`.

### 4.3 Validation

Exactly one of `judge.generation` or `judge.answers_file` must be configured. Enforced at config-load time (Core LLD §2.1).

---

## 5. Prompts (`prompts.py`)

All prompts request **strict JSON** output and are kept short to bound input tokens.

### 5.1 Faithfulness

```python
FAITHFULNESS_PROMPT = """\
You are evaluating whether an AI-generated answer is grounded in the provided context.

Context (numbered chunks):
{numbered_chunks}

Answer:
{answer}

For each factual claim in the Answer, decide if it is explicitly supported by the Context.
Respond with JSON only — no commentary, no markdown:

{{"claims":[{{"claim":"...","grounded":true,"source_chunk_id":"<id>"}}]}}

Rules:
- Each claim must be a single atomic factual statement.
- "grounded" is true ONLY if the Context explicitly says it.
- If grounded is false, set "source_chunk_id" to null.
- If the answer contains no factual claims (e.g. "I don't know."), return {{"claims":[]}}.
"""
```

### 5.2 Correctness

```python
CORRECTNESS_PROMPT = """\
You are evaluating whether an AI-generated answer is correct relative to a ground-truth answer.

Question: {query}
Ground-truth answer: {ground_truth}
Generated answer: {answer}

Rate the generated answer on a 1–5 scale where:
  1 = wrong or unrelated
  2 = partially related but missing key information
  3 = mostly correct with minor errors or omissions
  4 = correct, with minor wording differences
  5 = exactly correct

Respond with JSON only:
{{"score":<int 1-5>,"rationale":"<one sentence>"}}
"""
```

### 5.3 Utilization

```python
UTILIZATION_PROMPT = """\
You are determining which retrieved chunks were actually used to compose an answer.

Retrieved chunks (numbered):
{numbered_chunks}

Answer:
{answer}

Return the IDs of chunks whose content is reflected in the Answer.
Respond with JSON only:
{{"referenced_chunk_ids":["<id>", ...]}}
"""
```

### 5.4 Hallucination

Hallucination is a **derived** metric, not a separate LLM call:

```python
def is_hallucination(faithfulness: FaithfulnessResult, threshold: float = 0.5) -> bool:
    return faithfulness.score < threshold
```

This avoids paying for two correlated judgments and matches the HLD's design ("Flag answers where faithfulness < 0.5").

---

## 6. Parsing & Robustness (`parsers.py`)

LLM judges occasionally produce malformed JSON. The parser:

```python
def parse_strict_json(text: str, schema: type[BaseModel]) -> BaseModel:
    """
    1. Strip code fences ```json ... ```
    2. Extract first balanced { ... } region
    3. json.loads → schema.model_validate
    4. On failure: raise JudgeParseError(text=...)
    """
```

On `JudgeParseError`:
- Retry once with `temperature=0` and an appended `"Respond with valid JSON only."`
- If still failing → record `score=None`, log WARNING, exclude from aggregate.

Per-query pricing for retries is tracked separately so users see retry cost in the report.

---

## 7. Module Algorithm

```
JudgeEvaluator.run(ctx) → ModuleResult
───────────────────────────────────────
0. supports():
     return cfg.judge is not None

   If False, orchestrator marks judge as SKIPPED and does not emit judge-specific artefacts.

1. Source answers:
     If cfg.judge.generation:
         answers = await generate_answers(ctx.queries, ctx.retrieval_traces, cfg.judge.generation)
     Else (cfg.judge.answers_file):
         answers = load_answers_jsonl(cfg.judge.answers_file)

2. Cost pre-flight:
     est = sum(per-metric per-query token estimates × judge_rate)
     If exceeds budget AND not --yes → raise CostBudgetError.

3. For each answer (parallel, limit = cfg.runtime.judge_concurrency):
     If "faithfulness" in cfg.judge.metrics:
         f = await score_faithfulness(answer, judge)
     If "correctness" in cfg.judge.metrics AND ground_truth available:
         c = await score_correctness(answer, judge)
     If "context_utilization" in cfg.judge.metrics:
         u = await score_utilization(answer, judge)
     hallucination = f.score < threshold if f else False
     emit JudgeQueryResult.

4. Aggregate:
     faithfulness         = mean over queries with f != None
     answer_correctness   = mean over queries with c != None
     hallucination_rate   = sum(is_hallucination) / n
     context_utilization  = mean over queries with u != None

5. Cross-reference (crossref.py):
     If ctx.scratch["retrieval_traces"] available:
         For each query, pair (recall_at_10, faithfulness.score).
         In v1: if low recall_at_10 queries dominate hallucinations, emit retrieval-first headline.
         In v1.1: compute Pearson r between the two arrays.
         If r < -0.4 AND hallucination_rate > 0.10:
             headline = "Hallucination correlates with low retrieval recall — fix retrieval first."
         Else:
             headline = "Hallucinations not strongly tied to retrieval recall."

6. Verdict:
     v_f = verdict_for("faithfulness", aggregate.faithfulness, thresholds)
     v_h = verdict_for("hallucination_rate", aggregate.hallucination_rate, thresholds)
     v_c = verdict_for("answer_correctness", aggregate.answer_correctness, thresholds)
     v_u = verdict_for("context_utilization", aggregate.context_utilization, thresholds)
     final = max-level among configured metrics

7. Recommendation:
     If crossref.correlation < -0.4 AND aggregate.hallucination_rate > 0.10:
         emit Recommendation pointing user to Modules 1/4 fixes
         (no config_patch — text-only recommendation).
     If aggregate.context_utilization < 0.5:
         emit Recommendation: "Reduce top_k or improve reranking — most retrieved
         chunks are unused."

8. Persist artefacts; return ModuleResult.
```

### 7.1 Hallucination Examples Selection

```python
def select_examples(
    per_query: list[JudgeQueryResult], answers: list[GeneratedAnswer], k: int = 5,
) -> list[HallucinationExample]:
    """
    1. Filter to is_hallucination=True.
    2. Sort by (n_ungrounded_claims desc, recall_at_10 asc) — show worst, retrieval-related first.
    3. Take first k.
    """
```

These appear inline in the terminal output (top-1) and HTML report (top-5).

---

## 8. Cross-Reference (`crossref.py`)

```python
def compute(
    judge_results: list[JudgeQueryResult],
    retrieval_metrics: dict[str, dict[str, float]],   # query_id → {"recall_at_10": 0.0}
) -> CrossrefReport:
    """
    1. Build paired arrays (recall_at_10[q], faithfulness[q]) over queries with both.
    2. v1: emit rule-based headline from bucketed failures (no correlation coefficient).
    3. v1.1: optionally compute Pearson r via scipy.stats.pearsonr (or numpy fallback).
    """
```

The crossref headline becomes the **first line** of the Module 6 verdict block in terminal output.

---

## 9. Sample Output Mapping

| HLD line | Field path |
|---|---|
| `Faithfulness 0.83 ⚠ Warning (17% ungrounded)` | `aggregate.faithfulness` + verdict |
| `Hallucination Rate 11.5% ✗ Critical` | `aggregate.hallucination_rate` |
| `Context Utilization 0.61 ⚠ Warning` | `aggregate.context_utilization` |
| Hallucination example block | `hallucination_examples[0]` |
| `Root cause: retrieval gap (Module 4 Recall@10 was 0.71)` | `crossref.headline` + ScanResult.module_results["retrieval"].metrics |

---

## 10. Configuration Block

```yaml
judge:
  provider: openai
  model: gpt-4o
  metrics: [faithfulness, correctness, hallucination, context_utilization]
  generation:                      # Option A
    provider: openai
    model: gpt-4o-mini
    prompt_template: ./prompt.txt
  # answers_file: ./generated_answers.jsonl   # Option B (mutex)

modules:
  judge:
    n_eval_queries: 200
    hallucination_threshold: 0.5
    max_retries_on_parse_error: 1
    n_hallucination_examples: 5
```

---

## 11. Cost Model

```
Per query, per metric:
  faithfulness    ≈ tokens(numbered_chunks) + tokens(answer) + 200 (output)
  correctness     ≈ tokens(query) + tokens(gt) + tokens(answer) + 80
  utilization     ≈ tokens(numbered_chunks) + tokens(answer) + 80
  generation      ≈ tokens(prompt) + tokens(context) + cfg.max_tokens
```

Totals are surfaced in the cost pre-flight table; aborts on `CostBudgetError`.

---

## 12. Error Handling

| Failure | Behaviour |
|---|---|
| Generation API fails for some queries | Record `answer=None`; those queries excluded from aggregate; WARNING |
| Judge JSON parse failure (after 1 retry) | `score=None` for that query/metric; logged WARNING; aggregate computed over non-None |
| `answers_file` missing query_ids that exist in `ctx.queries` | WARNING listing missing IDs; aggregate over present subset |
| All queries fail | `ModuleError("judge.no_valid_answers")` → CRITICAL |
| Crossref unavailable (no retrieval_traces in ctx) | Skip crossref; aggregate-only verdict; INFO log |

---

## 13. Privacy & Logging

- Generated answers and retrieved-chunk text are **not** logged at INFO level.
- DEBUG level may include them; users can disable with `cfg.runtime.log_level=INFO`.
- The HTML report renders text inline — users with sensitive corpora can pass `--no-html` and use the JSON output (which still contains text — that's by design for the visual debugger).
- A `judge.redact_in_report: true` flag (v1.1 candidate) replaces query/answer/chunk text with hashes in the report.

---

## 14. Testing Strategy

| Layer | Tests |
|---|---|
| `parsers.parse_strict_json` | Code-fenced JSON, leading/trailing prose, malformed JSON → fallback path |
| `faithfulness.score_faithfulness` | Mocked judge with hand-crafted claims → expected score |
| `correctness.score_correctness` | Mocked judge returning {"score": 4} → 0.8 |
| `utilization.score_utilization` | Mocked judge → expected referenced count and ratio |
| `hallucination.is_hallucination` | Boundary at threshold |
| `crossref.compute` | Synthetic correlated/uncorrelated arrays → expected r and headline |
| End-to-end (mocked) | 5 queries × 4 metrics → aggregate matches hand-computed; hallucination examples selection deterministic |
| Cost budget | Inject overrun before judging; assert partial reporting |

---

## 15. Open Questions

1. **Pairwise correctness.** Some users want side-by-side preferences (this answer vs another) instead of absolute correctness. Worth a `correctness_mode: pairwise` v1.1 option.
2. **Multi-judge ensembling.** Cohere + GPT-4o + Claude as judges, take majority vote. Costly but more robust. Defer to v1.2 with explicit opt-in.
3. **Reference-free correctness.** When ground-truth answers don't exist, fall back to "is the answer plausible given the context"? Risky — may mask hallucinations. Out of scope for v1.
