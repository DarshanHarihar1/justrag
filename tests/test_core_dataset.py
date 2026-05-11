from __future__ import annotations

import json
from pathlib import Path

import pytest

from justrag.core.config import CorpusConfig
from justrag.core.dataset import load_corpus, load_ground_truth, save_ground_truth
from justrag.core.errors import CorpusError


def test_load_corpus_from_txt_json_csv(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello from txt", encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([{"text": "hello json"}]), encoding="utf-8")
    (tmp_path / "c.csv").write_text("text,title\nhello csv,row1\n", encoding="utf-8")

    cfg = CorpusConfig(path=tmp_path, format="auto")
    corpus = load_corpus(cfg)

    assert corpus.n_docs == 3
    assert corpus.total_chars > 0


def test_load_corpus_empty_raises(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    cfg = CorpusConfig(path=tmp_path, format="txt")
    with pytest.raises(CorpusError):
        load_corpus(cfg)


def test_doc_id_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "same.txt").write_text("same content", encoding="utf-8")
    cfg = CorpusConfig(path=tmp_path, format="txt")
    corpus1 = load_corpus(cfg)
    corpus2 = load_corpus(cfg)
    assert corpus1.documents[0].id == corpus2.documents[0].id


def test_ground_truth_roundtrip(tmp_path: Path) -> None:
    gt_file = tmp_path / "gt.json"
    gt_file.write_text(
        json.dumps(
            {
                "q1": {
                    "relevant_chunk_ids": ["c1"],
                    "relevant_doc_ids": ["d1"],
                }
            }
        ),
        encoding="utf-8",
    )
    gt = load_ground_truth(gt_file)
    out = tmp_path / "out_gt.json"
    save_ground_truth(gt, out)
    loaded = load_ground_truth(out)
    assert "q1" in loaded.entries


def test_ground_truth_rejects_non_mapping_schema(tmp_path: Path) -> None:
    gt_file = tmp_path / "gt_bad.json"
    gt_file.write_text(json.dumps([{"query_id": "q1", "relevant_chunk_ids": ["c1"]}]), encoding="utf-8")
    with pytest.raises(CorpusError):
        load_ground_truth(gt_file)
