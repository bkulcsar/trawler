"""LLM adapter for Anthropic (Claude), with the official SDK.

Direct requests and the Message Batches API (half price). The system prompt uses the prompt
cache, and the answer uses structured output with the JSON schema of the verdict.
"""

from __future__ import annotations

import base64
import os
import time

import anthropic

from .base import LLMRequest, LLMUnavailable
from .verdict import SCHEMA, Result, parse_verdict

MAX_TOKENS = 4000


def _usage(message) -> Result:
    u = message.usage
    return Result(None, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                  cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                  cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0)


def parse(message) -> Result:
    """The Result of one answer (direct or from a batch)."""
    res = _usage(message)
    if message.stop_reason in ("refusal", "max_tokens"):
        res.error = message.stop_reason
        return res
    return parse_verdict(next((b.text for b in message.content if b.type == "text"), ""), res)


def entry_result(entry) -> Result:
    """The Result of one entry of the batch results."""
    r = entry.result
    if r.type == "succeeded":
        return parse(r.message)
    if r.type == "errored":
        kind = getattr(getattr(r.error, "error", None), "type", "") or getattr(r.error, "type", "")
        # An invalid request fails again in the next batch; other errors can be sent again.
        return Result(None, error="bad request" if kind == "invalid_request_error" else f"batch {kind or 'error'}")
    return Result(None, error=f"batch {r.type}")  # canceled or expired: send again


class AnthropicLLM:
    name = "anthropic"
    supports_batch = True
    batch_price = 0.5

    def __init__(self, model: str, api_key: str | None = None, api_key_env: str = "ANTHROPIC_API_KEY",
                 effort: str = "medium", max_tokens: int = MAX_TOKENS, client=None) -> None:
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        if client is None:
            key = api_key or os.environ.get(api_key_env, "").strip()
            if not key:
                raise LLMUnavailable(f"no Anthropic API key: set {api_key_env}")
            client = anthropic.Anthropic(api_key=key, max_retries=4)
        self.client = client

    def params(self, req: LLMRequest) -> dict:
        content: list[dict] = []
        if req.image:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.standard_b64encode(req.image).decode("ascii")}})
        content.append({"type": "text", "text": req.text})
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The pack text is the same in each request, so it can use the prompt cache.
            "system": [{"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        }

    def verify(self, req: LLMRequest) -> Result:
        start = time.monotonic()
        try:
            message = self.client.messages.create(**self.params(req))
        except anthropic.APIStatusError as e:
            return Result(None, error=f"api {e.status_code}: {e.message}"[:200], seconds=time.monotonic() - start)
        except anthropic.APIConnectionError as e:
            return Result(None, error=f"connection: {e}"[:200], seconds=time.monotonic() - start)
        res = parse(message)
        res.seconds = time.monotonic() - start
        return res

    def submit(self, reqs: list[LLMRequest]) -> str:
        try:
            batch = self.client.messages.batches.create(
                requests=[{"custom_id": r.id, "params": self.params(r)} for r in reqs])
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            raise LLMUnavailable(str(e)[:200]) from e
        return batch.id

    def results(self, batch_id: str) -> dict[str, Result] | None:
        try:
            if self.client.messages.batches.retrieve(batch_id).processing_status != "ended":
                return None
            return {e.custom_id: entry_result(e) for e in self.client.messages.batches.results(batch_id)}
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            raise LLMUnavailable(str(e)[:200]) from e
