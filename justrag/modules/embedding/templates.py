from __future__ import annotations

from typing import Literal

from .models import ModelKey

PROMPT_TEMPLATES: dict[str, dict[str, str]] = {
    "e5-instruct": {
        "query": "Instruct: Represent this query for retrieval\nQuery: {text}",
        "passage": "Instruct: Represent this passage for retrieval\nPassage: {text}",
    },
    "bge-small-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: {text}",
        "passage": "{text}",
    },
    "default": {
        "query": "{text}",
        "passage": "{text}",
    },
}


def template_for(model: ModelKey) -> dict[str, str]:
    return PROMPT_TEMPLATES.get(model.model, PROMPT_TEMPLATES["default"])


def is_templated_model(model: ModelKey) -> bool:
    return template_for(model) != PROMPT_TEMPLATES["default"]


def apply_template(model: ModelKey, kind: Literal["query", "passage"], text: str) -> str:
    return template_for(model)[kind].format(text=text)
