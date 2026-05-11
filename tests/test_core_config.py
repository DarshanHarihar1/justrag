from __future__ import annotations

from pathlib import Path

import pytest

from justrag.core.config import load_config, redacted_config_snapshot
from justrag.core.errors import ConfigError


def _write_config(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_config_expands_env_and_resolves_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config_path = _write_config(
        tmp_path / "justrag.yaml",
        """
version: 1
corpus:
  path: ./corpus
vectordb:
  provider: qdrant
  collection: docs
  api_key: ${OPENAI_API_KEY}
embedding:
  provider: openai
  model: text-embedding-3-small
evaluation:
  queries: ./queries.json
  ground_truth: ./gt.json
runtime:
  cache_dir: ./.cache
""",
    )

    cfg = load_config(config_path)

    assert cfg.vectordb.api_key == "test-key"
    assert cfg.corpus.path.is_absolute()
    assert cfg.evaluation.queries and cfg.evaluation.queries.is_absolute()
    assert cfg.runtime.cache_dir.is_absolute()


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path / "justrag.yaml",
        """
version: 1
corpus:
  path: ./corpus
vectordb:
  provider: qdrant
  collection: docs
embedding:
  provider: openai
  model: text-embedding-3-small
evaluation:
  synth:
    provider: openai
    model: gpt-4o-mini
unknown_field: true
""",
    )

    with pytest.raises(ConfigError):
        load_config(config_path)


def test_redacted_snapshot_masks_api_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_KEY", "judge-secret")
    config_path = _write_config(
        tmp_path / "justrag.yaml",
        """
version: 1
corpus:
  path: ./corpus
vectordb:
  provider: qdrant
  collection: docs
  api_key: hard-coded-key
embedding:
  provider: openai
  model: text-embedding-3-small
  api_key: embed-secret
judge:
  provider: openai
  model: gpt-4o-mini
  api_key: ${JUDGE_KEY}
  generation:
    provider: openai
    model: gpt-4o-mini
evaluation:
  synth:
    provider: openai
    model: gpt-4o-mini
""",
    )
    cfg = load_config(config_path)
    snapshot = redacted_config_snapshot(cfg)

    assert snapshot["vectordb"]["api_key"] == "***REDACTED***"
    assert snapshot["embedding"]["api_key"] == "***REDACTED***"
    assert snapshot["judge"]["api_key"] == "***REDACTED***"


def test_judge_requires_exactly_one_source(tmp_path: Path) -> None:
    bad_none = _write_config(
        tmp_path / "justrag_none.yaml",
        """
version: 1
corpus:
  path: ./corpus
vectordb:
  provider: qdrant
  collection: docs
embedding:
  provider: bge
  model: bge-small-en-v1.5
evaluation:
  synth:
    provider: openai
    model: gpt-4o-mini
judge:
  provider: openai
  model: gpt-4o-mini
""",
    )
    with pytest.raises(ConfigError):
        load_config(bad_none)

    bad_both = _write_config(
        tmp_path / "justrag_both.yaml",
        """
version: 1
corpus:
  path: ./corpus
vectordb:
  provider: qdrant
  collection: docs
embedding:
  provider: bge
  model: bge-small-en-v1.5
evaluation:
  synth:
    provider: openai
    model: gpt-4o-mini
judge:
  provider: openai
  model: gpt-4o-mini
  answers_file: ./answers.jsonl
  generation:
    provider: openai
    model: gpt-4o-mini
""",
    )
    with pytest.raises(ConfigError):
        load_config(bad_both)
