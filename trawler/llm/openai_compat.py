"""LLM adapter for any server with the OpenAI chat completions API.

This one format covers OpenAI, Azure OpenAI, and local servers such as llama.cpp (llama-server),
Ollama, vLLM and LM Studio, also with quantized models. It uses plain HTTP(S) with no extra
package and answers each request directly (no batch).

    llm:
      provider: openai-compatible
      first: gpt-5-mini
      api_key_env: OPENAI_API_KEY
      options:
        base_url: https://api.openai.com/v1
        prices: {gpt-5-mini: [0.25, 2.0, 0.025, 0.0]}   # USD per 1M tokens, for the cost limit

A local model on a GPU computer in your network (no API key):

    llm:
      provider: openai-compatible
      api_key_env: ""                          # no key: plain http is then permitted
      first: qwen-27b-q4                       # the model name that the server knows
      second: qwen-27b-q4
      batch: false
      workers: 2                               # parallel requests: the slots of the server
      options:
        base_url: http://192.168.1.20:8080/v1
        json: schema                           # object, if the server has no JSON schema support
        timeout_s: 600                         # a local model can be slow
        extra: {temperature: 0, chat_template_kwargs: {enable_thinking: false}}

Rules: a request with an API key must use https, except to this computer (localhost), so that
the key never goes over the network as plain text. A thinking block (<think>...</think>) before
the answer is removed. The server must have a context of at least 8,192 tokens: the prompt has
about 7,000. The prompts are tested with Claude; with another model, measure the label quality
with the human review before you trust it.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .base import LLMRequest
from .verdict import PRICES, SCHEMA, Result, parse_verdict

MAX_TOKENS = 4000
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OpenAICompatibleLLM:
    name = "openai-compatible"
    supports_batch = False
    batch_price = 1.0

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY", json: str = "schema", max_tokens: int = MAX_TOKENS,
                 timeout_s: float = 180, prices: dict | None = None, extra: dict | None = None,
                 **_ignored) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"base_url must be an http or https address: {base_url}")
        self.key = api_key or (os.environ.get(api_key_env, "").strip() if api_key_env else "") or None
        # A key must not go over plain HTTP to another computer. Without a key, nothing secret goes.
        if parts.scheme != "https" and self.key and parts.hostname not in LOCAL_HOSTS:
            raise ValueError(f"an API key needs https (plain http only for localhost): {base_url}")
        if json not in ("schema", "object"):
            raise ValueError("llm.json must be 'schema' or 'object'")
        reserved = {"model", "messages", "response_format"} & set(extra or {})
        if reserved:
            raise ValueError(f"llm.options.extra cannot change {sorted(reserved)}")
        self.model, self.base_url, self.json_mode = model, base_url.rstrip("/"), json
        self.max_tokens, self.timeout_s, self.extra = max_tokens, timeout_s, dict(extra or {})
        for m, p in (prices or {}).items():
            PRICES[m] = tuple(float(x) for x in (list(p) + [0, 0, 0, 0])[:4])

    def body(self, req: LLMRequest) -> dict:
        # Plain text when there is no image: some local servers accept no list of parts.
        user: str | list[dict] = req.text
        if req.image:
            url = "data:image/png;base64," + base64.standard_b64encode(req.image).decode("ascii")
            user = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": req.text}]
        if self.json_mode == "schema":
            fmt = {"type": "json_schema", "json_schema": {"name": "verdict", "schema": SCHEMA, "strict": True}}
            system = req.system
        else:
            # Without JSON schema support, the schema goes into the prompt.
            fmt = {"type": "json_object"}
            system = req.system + "\n\nAnswer with one JSON object that matches this schema:\n" + json.dumps(SCHEMA)
        return {"max_tokens": self.max_tokens, **self.extra, "model": self.model, "response_format": fmt,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}

    def _post(self, body: dict) -> tuple[int, dict | None, str]:
        headers = {"Content-Type": "application/json", "User-Agent": "trawler"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        status, error = 0, ""
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8")), ""
            except urllib.error.HTTPError as e:
                status, error = e.code, e.read().decode("utf-8", errors="replace")[:200]
                if e.code in (429, 500, 502, 503, 529):
                    time.sleep(10 * (attempt + 1))
                    continue
                return status, None, error
            except (urllib.error.URLError, TimeoutError) as e:
                status, error = 0, str(getattr(e, "reason", e))[:200]
                time.sleep(5 * (attempt + 1))
            except ValueError as e:
                return 200, None, f"bad response: {e}"[:200]
        return status, None, error

    def verify(self, req: LLMRequest) -> Result:
        start = time.monotonic()
        status, data, error = self._post(self.body(req))
        if data is None:
            return Result(None, error=f"api {status}: {error}"[:200], seconds=time.monotonic() - start)
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        res = Result(None, input_tokens=(usage.get("prompt_tokens") or 0) - cached,
                     output_tokens=usage.get("completion_tokens") or 0, cache_read_tokens=cached,
                     seconds=time.monotonic() - start)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        if message.get("refusal"):
            res.error = "refusal"
        elif choice.get("finish_reason") == "length":
            res.error = "max_tokens"
        elif choice.get("finish_reason") == "content_filter":
            res.error = "refusal"
        else:
            parse_verdict(message.get("content") or "", res)
        return res

    def submit(self, reqs: list[LLMRequest]) -> str:
        raise NotImplementedError("this adapter has no batch: set batch: false for this layer")

    def results(self, batch_id: str) -> dict[str, Result] | None:
        raise NotImplementedError("this adapter has no batch")
