from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from platformdirs import user_cache_dir
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from ruamel.yaml import YAML

from justrag.core.errors import ConfigError

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


class CorpusConfig(BaseModel):
    path: Path
    format: Literal["pdf", "txt", "json", "csv", "auto"] = "auto"
    glob: str | None = None
    encoding: str = "utf-8"
    max_files: int | None = None


class VectorDBConfig(BaseModel):
    provider: Literal["pinecone", "qdrant", "weaviate", "chroma", "milvus"]
    url: str | None = None
    api_key: str | None = None
    collection: str
    namespace: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class EmbeddingConfig(BaseModel):
    provider: Literal["openai", "cohere", "huggingface", "bge", "e5"]
    model: str
    api_key: str | None = None
    sample_size: int | None = 1000
    batch_size: int = 64
    dimensions: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("sample_size")
    @classmethod
    def _validate_sample_size(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("embedding.sample_size must be > 0, or null for full corpus")
        return value


class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence"] = "recursive"
    chunk_size: int = 512
    overlap_pct: float = 0.10


class RetrievalConfig(BaseModel):
    mode: Literal["dense", "sparse", "hybrid"] = "dense"
    top_k: int = 10
    sparse_weight: float = 0.5
    bm25_tokenizer: str = "english"


class RerankerConfig(BaseModel):
    provider: Literal["cohere", "bge", "none"] = "none"
    model: str | None = None
    api_key: str | None = None
    top_n: int = 5


class GenerationConfig(BaseModel):
    provider: str
    model: str
    api_key: str | None = None
    prompt_template: Path | None = None
    max_tokens: int = 1024
    temperature: float = 0.0


class JudgeConfig(BaseModel):
    provider: str
    model: str
    api_key: str | None = None
    metrics: list[Literal["faithfulness", "correctness", "hallucination", "context_utilization"]] = (
        ["faithfulness", "correctness", "hallucination"]
    )
    generation: GenerationConfig | None = None
    answers_file: Path | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "JudgeConfig":
        if bool(self.generation) == bool(self.answers_file):
            raise ValueError("Exactly one of judge.generation or judge.answers_file must be set")
        return self


class SynthLLMConfig(BaseModel):
    provider: str
    model: str
    api_key: str | None = None


class EvaluationConfig(BaseModel):
    queries: Path | None = None
    ground_truth: Path | None = None
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    n_synth_queries: int = 200
    synth: SynthLLMConfig | None = None

    @model_validator(mode="after")
    def _synth_byok_when_auto_queries(self) -> "EvaluationConfig":
        if self.queries is None and self.synth is None:
            raise ValueError("evaluation.synth is required when evaluation.queries is None")
        return self


class ThresholdsConfig(BaseModel):
    ndcg_at_5_good: float = 0.80
    ndcg_at_5_warning: float = 0.60
    recall_at_10_good: float = 0.80
    recall_at_10_warning: float = 0.60
    mrr_good: float = 0.70
    mrr_warning: float = 0.50
    p95_warm_ms_good: float = 100.0
    p95_warm_ms_warning: float = 250.0
    faithfulness_good: float = 0.90
    faithfulness_warning: float = 0.75
    context_utilization_good: float = 0.65
    context_utilization_warning: float = 0.45
    answer_correctness_good: float = 0.85
    answer_correctness_warning: float = 0.65
    hallucination_rate_good: float = 0.05
    hallucination_rate_warning: float = 0.10
    dead_zone_good: float = 0.20
    dead_zone_warning: float = 0.30
    ann_recall_good: float = 0.95
    ann_recall_warning: float = 0.90


class RuntimeConfig(BaseModel):
    seed: int = 42
    cache_dir: Path = Path(user_cache_dir("justrag"))
    max_cache_size_gb: float = 20.0
    cost_budget_usd: float | None = None
    offline: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    embedding_concurrency: int = 8
    judge_concurrency: int = 4
    vectordb_concurrency: int = 16
    langdetect_min_confidence: float = 0.70
    rate_limit_rpm: int = 60
    retry_attempts: int = 2
    rate_cards_override: dict[str, float] = Field(default_factory=dict)


class EfSweepConfig(BaseModel):
    enabled: bool = True
    grid: list[int] = Field(default_factory=lambda: [32, 64, 128, 256])
    target_recall: float = 0.95


class VectorDBModuleConfig(BaseModel):
    n_latency_queries: int = 200
    n_ann_queries: int = 500
    warmup_queries: int = 20
    ef_sweep: EfSweepConfig = Field(default_factory=EfSweepConfig)


class RetrievalModuleConfig(BaseModel):
    compare_modes: list[Literal["dense", "sparse", "hybrid"]] = Field(
        default_factory=lambda: ["dense", "sparse", "hybrid"]
    )
    n_eval_queries: int = 200
    bm25_tokenizer: str = "english"
    rrf_k: int = 60
    fusion_weight_dense: float = 0.5
    persist_traces: bool = True


class RerankerCandidateConfig(BaseModel):
    provider: Literal["cohere", "bge", "none"]
    model: str | None = None


class RerankerModuleConfig(BaseModel):
    candidates: list[RerankerCandidateConfig] = Field(default_factory=list)
    sla_p95_ms: float | None = None
    candidate_set_top_n: int = 50
    n_eval_queries: int = 200


class ModulesConfig(BaseModel):
    vectordb: VectorDBModuleConfig = Field(default_factory=VectorDBModuleConfig)
    retrieval: RetrievalModuleConfig = Field(default_factory=RetrievalModuleConfig)
    reranker: RerankerModuleConfig = Field(default_factory=RerankerModuleConfig)


class JustragConfig(BaseModel):
    version: Literal[1] = 1
    corpus: CorpusConfig
    vectordb: VectorDBConfig
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    judge: JudgeConfig | None = None
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    modules: ModulesConfig = Field(default_factory=ModulesConfig)

    model_config = ConfigDict(extra="forbid")


def load_config(path: Path | str) -> JustragConfig:
    min_supported_config_version = 1
    current_config_version = 1
    config_path = Path(path).resolve()
    raw_text = config_path.read_text(encoding="utf-8")
    expanded = _expand_env(raw_text)
    data = YAML(typ="safe").load(expanded) or {}
    version = int(data.get("version", 1))
    if version < min_supported_config_version:
        raise ConfigError(
            "Config version is too old.",
            code="config.version_too_old",
            remediation="Run `justrag migrate` to update config schema.",
        )
    if version > current_config_version:
        raise ConfigError(
            "Config version is too new.",
            code="config.version_too_new",
            remediation="Upgrade justrag to a version that supports this config.",
        )
    try:
        cfg = JustragConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(
            "Invalid justrag.yaml configuration.",
            code="config.invalid",
            remediation=str(exc),
        ) from exc
    return _resolve_paths(cfg, base=config_path.parent)


def _expand_env(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        value = os.getenv(name)
        if value is not None:
            return value
        if default is not None:
            return default
        raise ConfigError(
            f"Environment variable {name} is not set.",
            code="config.missing_env_var",
            remediation=f"Set {name} or provide a default like ${{{name}:-value}}.",
        )

    return _ENV_PATTERN.sub(repl, text)


def _resolve_paths(cfg: JustragConfig, *, base: Path) -> JustragConfig:
    data = cfg.model_dump(mode="python")
    for section, key in (
        ("corpus", "path"),
        ("evaluation", "queries"),
        ("evaluation", "ground_truth"),
        ("judge", "answers_file"),
        ("runtime", "cache_dir"),
    ):
        section_data = data.get(section)
        if not isinstance(section_data, dict):
            continue
        value = section_data.get(key)
        if value is None:
            continue
        path_value = Path(value)
        if not path_value.is_absolute():
            section_data[key] = (base / path_value).resolve()
    judge = data.get("judge")
    if isinstance(judge, dict):
        generation = judge.get("generation")
        if isinstance(generation, dict):
            template = generation.get("prompt_template")
            if template is not None:
                template_path = Path(template)
                if not template_path.is_absolute():
                    generation["prompt_template"] = (base / template_path).resolve()
    return JustragConfig.model_validate(data)


def redacted_config_snapshot(cfg: JustragConfig) -> dict[str, Any]:
    snapshot = cfg.model_dump(mode="python")
    for section in ("vectordb", "embedding"):
        sec = snapshot.get(section)
        if isinstance(sec, dict) and sec.get("api_key"):
            sec["api_key"] = "***REDACTED***"
    judge = snapshot.get("judge")
    if isinstance(judge, dict) and judge.get("api_key"):
        judge["api_key"] = "***REDACTED***"
    if isinstance(judge, dict):
        generation = judge.get("generation")
        if isinstance(generation, dict) and generation.get("api_key"):
            generation["api_key"] = "***REDACTED***"
    evaluation = snapshot.get("evaluation")
    if isinstance(evaluation, dict):
        synth = evaluation.get("synth")
        if isinstance(synth, dict) and synth.get("api_key"):
            synth["api_key"] = "***REDACTED***"
    return snapshot
