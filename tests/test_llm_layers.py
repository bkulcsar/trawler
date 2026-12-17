"""Tests of the LLM layers: the routing rules, and a run with 3 layers (2 direct, 1 batch)."""

import json
import re
from types import SimpleNamespace

from trawler import store
from trawler.llm import LLMRequest
from trawler.llm.anthropic_llm import AnthropicLLM, entry_result
from trawler.llm.verdict import Result, Verdict
from trawler.sources.urlscan import prune_result
from trawler.stages.llm import (Layer, LLMContext, LLMStage, go_deeper, result_from_json, result_to_json, retry,
                                sampled, state_of)


def res(category: str, confidence: str = "high", error: str = "") -> Result:
    if error:
        return Result(None, error=error)
    return Result(Verdict(reasons=["r"], category=category, brand="", asks_for=["nothing"], confidence=confidence),
                  input_tokens=1000, output_tokens=100)


def uuid_with(in_sample: bool, salt: str, rate: float = 0.10) -> str:
    return next(f"u{i}" for i in range(2000) if sampled(f"u{i}", rate, salt) == in_sample)


def test_sample_is_fixed_and_near_the_rate():
    ids = [f"uuid-{i}" for i in range(20000)]
    chosen = [u for u in ids if sampled(u, 0.10, "sample:sonnet")]
    assert 1800 < len(chosen) < 2200
    assert chosen == [u for u in ids if sampled(u, 0.10, "sample:sonnet")]
    assert not any(sampled(u, 0.0, "x") for u in ids[:100])
    assert len({u for u in ids if sampled(u, 0.10, "filter")} & set(chosen)) < 400


def test_state_retry_and_json():
    assert state_of(res("gambling")) == "scam" and state_of(res("parked")) == "benign"
    assert state_of(res("unsure", "low")) == "unsure" and state_of(res("x", error="refusal")) == "unsure"
    assert retry(res("x", error="api 500")) and not retry(res("x", error="refusal"))
    r = res("phishing", "medium")
    r.cache_read_tokens = 50
    back = result_from_json(json.loads(json.dumps(result_to_json(r))))
    assert back.verdict.confidence == "medium" and back.cache_read_tokens == 50


def ctx_of(n: int, sample: float = 0.10, pass_on=("harmful", "unsure")) -> LLMContext:
    layers = [Layer(name=f"l{i}", verifier=SimpleNamespace(model="m"), sample=sample if i > 1 else 0.0)
              for i in range(1, n + 1)]
    return LLMContext(layers=layers, pass_on=pass_on)


def test_go_deeper_rules():
    c = ctx_of(3)
    out, inside = uuid_with(False, "sample:l2"), uuid_with(True, "sample:l2")
    assert go_deeper(res("phishing"), out, 1, "", c) == (True, "")                # harmful: deeper
    assert go_deeper(res("unsure", "low"), out, 1, "", c) == (True, "")           # unsure: deeper
    assert go_deeper(res("benign"), out, 1, "", c) == (False, "")                 # benign: stops
    assert go_deeper(res("benign"), inside, 1, "", c) == (True, "sample_l2")      # ... except the sample
    assert go_deeper(res("unsure", "low"), inside, 1, "", c) == (True, "sample_l2")   # the sample comes first
    assert go_deeper(res("phishing"), out, 3, "", c) == (False, "")               # the last layer
    assert go_deeper(res("x", error="api 500"), out, 1, "", c) == (False, "")
    # The casino rule: a sure casino verdict stops, except the casino sample.
    c_out, c_in = uuid_with(False, "casino"), uuid_with(True, "casino")
    assert go_deeper(res("gambling", "high"), c_out, 1, "", c) == (False, "")
    assert go_deeper(res("gambling", "high"), c_in, 1, "", c) == (True, "casino_sample")
    assert go_deeper(res("gambling", "medium"), c_out, 1, "", c) == (True, "")
    assert go_deeper(res("gambling", "high"), c_in, 1, "filter_sample", c) == (True, "filter_sample")
    # pass_on only harmful: an unsure verdict stops.
    strict = ctx_of(2, sample=0.0, pass_on=("harmful",))
    assert go_deeper(res("unsure", "low"), out, 1, "", strict) == (False, "")


def test_prune_result_keeps_features_not_bodies():
    d = {"task": {"time": "t"}, "page": {"domain": "a.hu"}, "lists": {"hashes": ["h1"]},
         "data": {"requests": [{"request": {"request": {"method": "POST", "url": "https://x.io/a",
                                                        "headers": {"cookie": "secret"}}},
                                "response": {"hash": "h1", "dataLength": 10,
                                             "response": {"status": 200, "mimeType": "text/html",
                                                          "headers": {"set-cookie": "s"}}}}]}}
    out = prune_result(d)
    r = out["requests"][0]
    assert r["method"] == "POST" and r["hash"] == "h1" and r["status"] == 200
    assert "headers" not in str(out) and "secret" not in str(out)
    assert "verdicts" not in prune_result({"task": {}, "verdicts": {"community": {"score": 5}}, "data": {"requests": []}})


# --- A run with 3 layers ---

def host_of(text: str) -> str:
    return re.search(r"hostname: (\S+)", text).group(1)


class FakeDirect:
    """A direct layer (for example a local model): answers from a table by hostname."""
    supports_batch, batch_price, name = False, 1.0, "fake"

    def __init__(self, model, answers):
        self.model, self.answers, self.calls = model, answers, []
        self.llm = self

    def request(self, text, rid):
        return LLMRequest(id=rid, system="S", text=text)

    def verify(self, req):
        host = host_of(req.text)
        self.calls.append(host)
        cat, conf = self.answers.get(host, ("benign", "high"))
        return res(cat, conf) if cat != "error" else res("x", error="api 500")


def message(category, confidence="high"):
    text = json.dumps({"reasons": ["r"], "category": category, "brand": "", "asks_for": ["nothing"],
                       "confidence": confidence})
    return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                                 cache_read_input_tokens=0, cache_creation_input_tokens=0))


class FakeBatches:
    """The batch API of Anthropic: a batch ends when the test says so."""

    def __init__(self, answers):
        self.answers, self.sent, self.ended = answers, {}, set()

    def create(self, requests):
        bid = f"b{len(self.sent) + 1}"
        self.sent[bid] = [(r["custom_id"], host_of(r["params"]["messages"][0]["content"][-1]["text"])) for r in requests]
        return SimpleNamespace(id=bid)

    def retrieve(self, bid):
        return SimpleNamespace(processing_status="ended" if bid in self.ended else "in_progress")

    def results(self, bid):
        return iter(SimpleNamespace(custom_id=cid, result=SimpleNamespace(type="succeeded", message=message(*self.answers[h])))
                    for cid, h in self.sent[bid])


class BatchVerifier:
    def __init__(self, model, batches):
        self.model = model
        self.llm = AnthropicLLM(model, client=SimpleNamespace(messages=SimpleNamespace(batches=batches)))

    def request(self, text, rid):
        return LLMRequest(id=rid, system="S", text=text)


def test_three_layers_only_positive_pages_go_to_the_bottom(tmp_path):
    db = store.connect(tmp_path / "t.db")
    for host in ("a.example", "b.example", "c.example", "d.example"):
        db.execute("INSERT INTO sites (hostname, uuid, state, first_scan) VALUES (?, ?, 'pending', '2026-11-01')",
                   (host, f"uuid-{host}"))
    db.commit()
    local = FakeDirect("local-27b", {"a.example": ("phishing", "high"), "b.example": ("benign", "high"),
                                     "c.example": ("unsure", "low"), "d.example": ("error", "")})
    haiku = FakeDirect("claude-haiku-5-5", {"a.example": ("phishing", "high"), "c.example": ("benign", "medium")})
    batches = FakeBatches({"a.example": ("lookalike", "high")})
    ctx = LLMContext(layers=[Layer("local", local, batch=False, workers=2),
                             Layer("haiku", haiku, batch=False),
                             Layer("sonnet", BatchVerifier("claude-sonnet-5-5", batches), batch=True)],
                     filter_sample=0.0)
    s1 = LLMStage(db, ctx, budget_usd=10).run(since="2026-01-01")
    # Layer 1 reads all; only a (phishing) and c (unsure) go to layer 2; only a goes on to the batch layer.
    assert sorted(local.calls) == ["a.example", "b.example", "c.example", "d.example"]
    assert sorted(haiku.calls) == ["a.example", "c.example"]
    assert [h for _, h in batches.sent["b1"]] == ["a.example"]
    assert s1["sent"] == 1 and s1["labelled"] == 2 and s1["retry"] == 1
    labels = {r[0]: tuple(r[1:]) for r in db.execute("SELECT hostname, category, source, depth, total FROM labels")}
    assert labels == {"b.example": ("benign", "local", 1, 3), "c.example": ("benign", "haiku", 2, 3)}
    assert db.execute("SELECT state FROM sites WHERE hostname = 'd.example'").fetchone()[0] == "pending"  # API error: again
    # The next cycle: the batch has ended.
    batches.ended.add("b1")
    LLMStage(db, ctx, budget_usd=10).run(since="2026-01-01")
    row = db.execute("SELECT category, source, depth, total, layers, haiku_category, sonnet_category FROM labels "
                     "WHERE hostname = 'a.example'").fetchone()
    assert tuple(row[:4]) == ("lookalike", "sonnet", 3, 3)
    assert [x["layer"] for x in json.loads(row[4])] == ["local", "haiku", "sonnet"]
    assert (row[5], row[6]) == ("phishing", "phishing")       # the first two layers, in the old columns
    assert store.reached_bottom("sonnet", 3, 3) and not store.reached_bottom("haiku", 2, 3)
    levels = sorted(r[0] for r in db.execute("SELECT level FROM verdicts WHERE hostname = 'a.example'"))
    assert levels == [1, 2, 3]
    cost = db.execute("SELECT cost_usd FROM verdicts WHERE level = 3").fetchone()[0]
    assert abs(cost - (1000 * 2.0 + 100 * 10.0) / 1e6 * 0.5) < 1e-12   # Sonnet price, batch half price


def test_old_store_labels_count_as_two_layers():
    assert store.label_depth("sonnet", None, None) == (2, 2) and store.reached_bottom("sonnet", None, None)
    assert store.label_depth("haiku", None, None) == (1, 2) and not store.reached_bottom("haiku", None, None)
    assert store.reached_bottom("only", 1, 1)                 # one layer: every label is at the bottom


def test_batch_error_entries():
    assert entry_result(SimpleNamespace(result=SimpleNamespace(type="expired"))).error == "batch expired"
    err = SimpleNamespace(type="error", error=SimpleNamespace(type="invalid_request_error"))
    bad = entry_result(SimpleNamespace(result=SimpleNamespace(type="errored", error=err)))
    assert bad.error == "bad request" and not retry(bad)
