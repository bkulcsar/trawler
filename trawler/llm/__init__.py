"""LLM adapters. `get("anthropic", model=...)` or `get("mypackage.myllm:MyLLM", model=...)`."""

from __future__ import annotations

import importlib

from .base import LLM, LLMRequest, LLMUnavailable
from .verdict import CATEGORIES, HARMFUL, SCHEMA, Result, Verdict

BUILT_IN = {
    "anthropic": "trawler.llm.anthropic_llm:AnthropicLLM",
    "openai-compatible": "trawler.llm.openai_compat:OpenAICompatibleLLM",
    "replay": "trawler.llm.replay:ReplayLLM",
}


def get(provider: str, **options) -> LLM:
    path = BUILT_IN.get(provider, provider)
    module, sep, cls = path.partition(":")
    if not sep:
        raise ValueError(f"unknown LLM provider {provider!r}: use one of {sorted(BUILT_IN)} or 'module.path:ClassName'")
    return getattr(importlib.import_module(module), cls)(**options)


__all__ = ["BUILT_IN", "CATEGORIES", "HARMFUL", "LLM", "LLMRequest", "LLMUnavailable", "Result", "SCHEMA",
           "Verdict", "get"]
