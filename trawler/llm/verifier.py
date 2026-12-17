"""Verify step: an LLM reads the evidence of one page and gives a verdict.

The LLM gives a verdict only. The guards decide on publication. The prompt, the verdict format
and the provider adapters are in trawler.llm; this module keeps the old interface of the
collector and the labeler (Verifier.verify(evidence)) until they move into the trawler pipeline.
"""

from __future__ import annotations

import os

from .. import llm as llm_mod
from .base import LLMRequest
from .prompt import system_prompt, user_text
from .verdict import Result

from ..evidence import Evidence
from ..pack import Pack
from .. import paths

DEFAULT_MODEL = "claude-haiku-5-5"


def load_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    key_file = paths.data("anthropic.key")
    if not key and key_file.exists():
        key = key_file.read_text(encoding="utf-8").strip()
    return key or None


class Verifier:
    """The verify prompt of one pack, sent to one model of one provider."""

    def __init__(self, pack: Pack, model: str = DEFAULT_MODEL, effort: str = "medium", provider: str = "anthropic", **options) -> None:
        if provider == "anthropic":
            options.setdefault("api_key", load_key())
            options["effort"] = effort
        self.llm = llm_mod.get(provider, model=model, **options)
        self.model, self.effort = model, effort
        self.system = system_prompt(pack)

    def request(self, evidence_text: str, rid: str = "", image: bytes | None = None) -> LLMRequest:
        return LLMRequest(id=rid, system=self.system, text=user_text(evidence_text), image=image)

    def verify(self, ev: Evidence) -> Result:
        return self.llm.verify(self.request(ev.render(), image=ev.screenshot))
