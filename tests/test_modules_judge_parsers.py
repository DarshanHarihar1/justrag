from __future__ import annotations

import pytest
from pydantic import BaseModel

from justrag.modules.judge.parsers import JudgeParseError, parse_strict_json


class _ScoreModel(BaseModel):
    score: int


class _ScoreReasonModel(BaseModel):
    score: int
    reason: str


def test_parse_strict_json_accepts_fenced_payload() -> None:
    text = """```json\n{\"score\": 4}\n```"""
    parsed = parse_strict_json(text, _ScoreModel)
    assert parsed.score == 4


def test_parse_strict_json_accepts_prose_wrapped_payload() -> None:
    text = "Here is the result: {\"score\": 3} thanks."
    parsed = parse_strict_json(text, _ScoreModel)
    assert parsed.score == 3


def test_parse_strict_json_handles_lone_braces_inside_string() -> None:
    text = '{"score": 4, "reason": "closing brace } and opening brace { appear mid-string"}'
    parsed = parse_strict_json(text, _ScoreReasonModel)
    assert parsed.score == 4
    assert parsed.reason == "closing brace } and opening brace { appear mid-string"


def test_parse_strict_json_handles_escaped_quote_before_brace_in_string() -> None:
    text = '{"score": 2, "reason": "she said \\"watch the } here\\""}'
    parsed = parse_strict_json(text, _ScoreReasonModel)
    assert parsed.score == 2
    assert parsed.reason == 'she said "watch the } here"'


def test_parse_strict_json_raises_on_malformed_json() -> None:
    with pytest.raises(JudgeParseError):
        parse_strict_json("{\"score\":", _ScoreModel)
