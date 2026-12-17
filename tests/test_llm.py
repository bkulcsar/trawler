"""Tests of the LLM interface and the two adapters (no network)."""

import json
from types import SimpleNamespace

import pytest

from trawler.pack import load
from trawler import llm
from trawler.llm import LLMRequest
from trawler.llm.anthropic_llm import AnthropicLLM
from trawler.llm.openai_compat import OpenAICompatibleLLM
from trawler.llm.prompt import system_prompt, user_text
from trawler.llm.verdict import PRICES, Result, parse_verdict

GOOD = '{"reasons": ["r"], "category": "phishing", "brand": "otp", "asks_for": ["password"], "confidence": "high"}'


def req(image=None):
    return LLMRequest(id="job-1", system="SYSTEM", text=user_text("hostname: a.example"), image=image)


def test_prompt_is_local_and_marks_the_evidence_as_data():
    s = system_prompt(load("hu"))
    assert "Hungary" in s and "<page_evidence>" in s
    assert user_text("x").startswith("<page_evidence>\nx\n</page_evidence>")


def test_parse_verdict():
    assert parse_verdict(GOOD, Result(None)).verdict.brand == "otp"
    assert parse_verdict("```json\n" + GOOD + "\n```", Result(None)).verdict.category == "phishing"
    bad = parse_verdict('{"category": "evil"}', Result(None))
    assert bad.verdict is None and bad.error.startswith("bad json")


def test_anthropic_adapter_request_and_answer():
    calls = []

    def create(**params):
        calls.append(params)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=GOOD)],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                                     cache_read_input_tokens=500, cache_creation_input_tokens=0))

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    a = AnthropicLLM("claude-haiku-5-5", client=client)
    res = a.verify(req(image=b"\x89PNG"))
    p = calls[0]
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert [c["type"] for c in p["messages"][0]["content"]] == ["image", "text"]
    assert res.verdict.category == "phishing" and res.cache_read_tokens == 500
    assert abs(res.cost("claude-haiku-5-5") - (1000 * 0.10 + 100 * 0.50 + 500 * 0.01) / 1e6) < 1e-12
    client.messages.create = lambda **p: SimpleNamespace(stop_reason="refusal", content=[],
                                                         usage=SimpleNamespace(input_tokens=1, output_tokens=0))
    assert a.verify(req()).error == "refusal"


def answer(content=GOOD, finish="stop", refusal=None, cached=0):
    return {"choices": [{"message": {"content": content, "refusal": refusal}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


def test_openai_compatible_adapter(monkeypatch):
    with pytest.raises(SystemExit):        # a key must not go over plain HTTP to another computer
        OpenAICompatibleLLM("m", base_url="http://llm.example/v1", api_key="k")
    lan = OpenAICompatibleLLM("m", base_url="http://192.168.1.20:8080/v1", api_key_env="")   # no key: permitted
    assert lan.key is None
    local = OpenAICompatibleLLM("llama", base_url="http://localhost:11434/v1", prices={"llama": [1, 2]})
    assert PRICES["llama"] == (1.0, 2.0, 0.0, 0.0)
    body = local.body(req(image=b"\x89PNG"))
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["messages"][1]["content"][0]["type"] == "image_url"
    assert isinstance(local.body(req())["messages"][1]["content"], str)     # plain text without an image
    plain = OpenAICompatibleLLM("m", base_url="http://127.0.0.1:8000/v1", json="object")
    b = plain.body(req())
    assert b["response_format"] == {"type": "json_object"} and '"category"' in b["messages"][0]["content"]

    sent = []
    monkeypatch.setattr(local, "_post", lambda body: (sent.append(body), (200, answer(cached=400), ""))[1])
    res = local.verify(req())
    assert res.verdict.brand == "otp" and res.input_tokens == 600 and res.cache_read_tokens == 400
    assert json.dumps(sent[0])  # the body is plain JSON
    monkeypatch.setattr(local, "_post", lambda body: (200, answer(finish="length"), ""))
    assert local.verify(req()).error == "max_tokens"
    monkeypatch.setattr(local, "_post", lambda body: (200, answer(content=None, refusal="no"), ""))
    assert local.verify(req()).error == "refusal"
    monkeypatch.setattr(local, "_post", lambda body: (401, None, "bad key"))
    assert local.verify(req()).error == "api 401: bad key"
    assert not local.supports_batch
    with pytest.raises(NotImplementedError):
        local.submit([req()])


def test_providers_by_name_or_path_and_unknown_prices():
    assert isinstance(llm.get("anthropic", model="claude-haiku-5-5", client=object()), AnthropicLLM)
    o = llm.get("trawler.llm.openai_compat:OpenAICompatibleLLM", model="m", base_url="https://x.example/v1")
    assert isinstance(o, OpenAICompatibleLLM)
    with pytest.raises(ValueError):
        llm.get("nosuchprovider", model="m")
    assert Result(None, input_tokens=10**6).cost("unknown-model") == 0.0


def test_a_local_model_server(monkeypatch):
    qwen = OpenAICompatibleLLM("qwen-27b-q4", base_url="http://192.168.1.20:8080/v1", api_key_env="",
                               timeout_s=600, extra={"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    b = qwen.body(req())
    assert b["temperature"] == 0 and b["chat_template_kwargs"] == {"enable_thinking": False} and b["model"] == "qwen-27b-q4"
    with pytest.raises(SystemExit):
        OpenAICompatibleLLM("m", base_url="http://localhost:1/v1", extra={"model": "other"})
    # A thinking model writes its reasoning first: it is removed before the JSON.
    monkeypatch.setattr(qwen, "_post", lambda body: (200, answer(content="<think>the domain is new</think>\n" + GOOD), ""))
    res = qwen.verify(req())
    assert res.verdict.category == "phishing" and not res.error
    assert parse_verdict("<think>x</think>```json\n" + GOOD + "\n```", Result(None)).verdict.brand == "otp"
