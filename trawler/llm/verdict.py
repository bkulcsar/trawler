"""The verdict of an LLM: one fixed format for every provider."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ValidationError

log = logging.getLogger("trawler")

CATEGORIES = ("phishing", "lookalike", "gambling", "other_scam", "benign", "parked", "unsure")
HARMFUL = ("phishing", "lookalike", "gambling", "other_scam")
ASKED_FOR = ("password", "card", "bank_login", "personal_data", "payment", "nothing")
Category = Literal["phishing", "lookalike", "gambling", "other_scam", "benign", "parked", "unsure"]
AskedFor = Literal["password", "card", "bank_login", "personal_data", "payment", "nothing"]


class Verdict(BaseModel):
    reasons: list[str]
    category: Category
    brand: str
    asks_for: list[AskedFor]
    confidence: Literal["high", "medium", "low"]


# The model writes the fields in this order. The reasons come first, so the category follows
# from the reasons and does not come before them.
SCHEMA = {
    "type": "object",
    "properties": {
        "reasons": {"type": "array", "items": {"type": "string"}},
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "brand": {"type": "string"},
        "asks_for": {"type": "array", "items": {"type": "string", "enum": list(ASKED_FOR)}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["reasons", "category", "brand", "asks_for", "confidence"],
    "additionalProperties": False,
}

# USD for 1 million tokens: (input, output, cache read, cache write). Anthropic prices of
# 3 Nov 2026. Other models: set the prices in the config (llm.prices), else the cost shows 0.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
}
_unknown_logged: set[str] = set()


def price(model: str) -> tuple[float, float, float, float]:
    if model not in PRICES and model not in _unknown_logged:
        _unknown_logged.add(model)
        log.warning("no price for model %s: its cost shows 0 (set llm.prices in the config)", model)
    return PRICES.get(model, (0.0, 0.0, 0.0, 0.0))


@dataclass
class Result:
    verdict: Verdict | None
    error: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    seconds: float = 0.0

    @property
    def category(self) -> str:
        return self.verdict.category if self.verdict else "unsure"

    @property
    def harmful(self) -> bool:
        return self.category in HARMFUL

    def cost(self, model: str) -> float:
        p_in, p_out, p_read, p_write = price(model)
        return (self.input_tokens * p_in + self.output_tokens * p_out
                + self.cache_read_tokens * p_read + self.cache_write_tokens * p_write) / 1_000_000


def parse_verdict(text: str, result: Result) -> Result:
    """Fill result.verdict from the JSON text of the answer, or result.error."""
    text = (text or "").strip()
    if "</think>" in text:       # a thinking model writes its reasoning before the answer
        text = text.rsplit("</think>", 1)[1].strip()
    if text.startswith("```"):   # some models put the JSON in a code block
        text = text.strip("`").removeprefix("json").strip()
    try:
        result.verdict = Verdict.model_validate_json(text)
    except ValidationError as e:
        result.error = f"bad json: {e.errors()[0]['msg']}"[:200]
    return result
