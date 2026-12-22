from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError


class JudgeParseError(ValueError):
    pass


T = TypeVar("T", bound=BaseModel)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped


def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        raise JudgeParseError("No JSON object found")
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise JudgeParseError("Unbalanced JSON object")


def parse_strict_json(text: str, schema: type[T]) -> T:
    try:
        candidate = _first_json_object(_strip_code_fence(text))
        parsed = json.loads(candidate)
        return schema.model_validate(parsed)
    except (ValidationError, json.JSONDecodeError, JudgeParseError) as exc:
        raise JudgeParseError(str(exc)) from exc
