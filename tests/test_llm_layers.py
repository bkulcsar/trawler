"""Tests of the LLM layers: the routing rules, and a run with 3 layers (2 direct, 1 batch)."""

import json
import re
from types import SimpleNamespace

from trawler import store
from trawler.llm import LLMRequest
from trawler.llm.anthropic_llm import AnthropicLLM, entry_result
from trawler.llm.openai_compat import OpenAICompatibleLLM
from trawler.llm.verdict import Result, Verdict
from trawler.sources.urlscan import prune_result
from trawler.stages.llm import (Layer, LLMContext, LLMStage, blocking, final_class_of, go_deeper, result_from_json,
                                page_evidence, result_to_json, retry, sampled)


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


def test_final_class_retry_and_json():
    assert final_class_of(res("gambling")) == "gambling" and final_class_of(res("parked")) == "legit"
    assert final_class_of(res("lookalike")) == "scam" and final_class_of(res("x", error="refusal")) == "unsure"
    assert final_class_of(res("unsure", "low")) == "unsure"
    assert retry(res("x", error="api 500")) and not retry(res("x", error="refusal"))
    assert blocking("api 400: Your credit balance is too low") and blocking("api 401: authentication_error")
    assert not blocking("api 529: overloaded") and not blocking("")
    r = res("phishing", "medium")
    r.cache_read_tokens = 50
    back = result_from_json(json.loads(json.dumps(result_to_json(r))))
    assert back.verdict.confidence == "medium" and back.cache_read_tokens == 50


def ctx_of(n: int, sample: float = 0.10, pass_on=("harmful", "unsure")) -> LLMContext:
    layers = [Layer(name=f"l{i}", verifier=SimpleNamespace(model="m"), sample=sample if i > 1 else 0.0)
              for i in range(1, n + 1)]
    return LLMContext(layers=layers, pass_on=pass_on, casino_sample=0.10)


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
        db.execute("INSERT INTO sites (hostname, uuid, state, first_scan) VALUES (?, ?, 'llm_wait', '2026-11-01')",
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
    s1 = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    # Layer 1 reads all; only a (phishing) and c (unsure) go to layer 2; only a goes on to the batch layer.
    assert sorted(local.calls) == ["a.example", "b.example", "c.example", "d.example"]
    assert sorted(haiku.calls) == ["a.example", "c.example"]
    assert [h for _, h in batches.sent["b1"]] == ["a.example"]
    assert s1["sent"] == 7 and s1["labelled"] == 2 and s1["retry"] == 1      # 4 + 2 direct requests, 1 in a batch
    labels = {r[0]: tuple(r[1:]) for r in db.execute("SELECT hostname, category, source, depth, total FROM labels")}
    assert labels == {"b.example": ("benign", "local", 1, 3), "c.example": ("benign", "haiku", 2, 3)}
    states = {r[0]: tuple(r[1:]) for r in db.execute("SELECT hostname, state, final_class, final_source, llm_attempts "
                                                       "FROM sites")}
    assert states["b.example"][:3] == ("done", "legit", "llm") and states["c.example"][:3] == ("done", "legit", "llm")
    assert states["d.example"][0] == "llm_wait" and states["d.example"][3] == 1       # API error: again later
    assert states["a.example"][0] == "llm_running"                                    # in the batch
    # The next cycle: the batch has ended. Layer 1 is not asked again for a.
    batches.ended.add("b1")
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert local.calls.count("a.example") == 1 and local.calls.count("d.example") == 2
    assert db.execute("SELECT state, final_class, category FROM sites WHERE hostname = 'a.example'").fetchone()[:] == \
        ("done", "scam", "lookalike")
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


# --- Cost and failure controls ---

def stage_db(tmp_path, hosts):
    db = store.connect(tmp_path / "t.db")
    for host in hosts:
        db.execute("INSERT INTO sites (hostname, uuid, state, first_scan) VALUES (?, ?, 'llm_wait', '2026-11-01')",
                   (host, f"uuid-{host}"))
    db.commit()
    return db


def one_layer(answers, workers=1):
    llm = FakeDirect("claude-haiku-5-5", answers)
    return llm, LLMContext(layers=[Layer("haiku", llm, workers=workers)], max_attempts=2, credit_pause_minutes=30)


def test_budget_stops_requests_and_pages_wait(tmp_path):
    db = stage_db(tmp_path, [f"h{i}.example" for i in range(6)])
    llm, ctx = one_layer({})
    layer = ctx.layers[0]
    ev = page_evidence(db, dict(db.execute("SELECT * FROM sites LIMIT 1").fetchone()))
    budget = layer.estimate(layer.verifier.request(ev.render(), "")) + 0.00005
    LLMStage(db, ctx, budget, 100).run(since="2026-01-01")
    assert len(llm.calls) == 1
    waiting = db.execute("SELECT COUNT(*) FROM sites WHERE state IN ('llm_wait', 'llm_running')").fetchone()[0]
    assert waiting == 5
    LLMStage(db, ctx, budget, 100).run(since="2026-01-01")
    assert len(llm.calls) == 1
    assert store.health(db)["llm"]["status"] == "degraded"


def test_batch_dispatch_reserves_monthly_budget_until_collection(tmp_path):
    hosts = ["a.example", "b.example", "c.example"]
    db = stage_db(tmp_path, hosts)
    batches = FakeBatches(dict.fromkeys(hosts, ("benign", "high")))
    layer = Layer("sonnet", BatchVerifier("claude-sonnet-5-5", batches), batch=True)
    ctx = LLMContext(layers=[layer])
    ev = page_evidence(db, dict(db.execute("SELECT * FROM sites LIMIT 1").fetchone()))
    estimate = layer.estimate(layer.verifier.request(ev.render(), ""))
    budget = estimate + 0.002
    first = LLMStage(db, ctx, 100, budget).run(since="2026-01-01")
    assert first["sent"] == 1
    assert db.execute("SELECT reserved_usd FROM jobs WHERE batch_id = 'b1'").fetchone()[0] == estimate
    second = LLMStage(db, ctx, 100, budget).run(since="2026-01-01")
    assert second["sent"] == 0
    db.execute("UPDATE jobs SET reserved_usd = NULL WHERE batch_id = 'b1'")
    db.commit()
    legacy = LLMStage(db, ctx, 100, budget).run(since="2026-01-01")
    assert legacy["sent"] == 0
    batches.ended.add("b1")
    third = LLMStage(db, ctx, 100, budget).run(since="2026-01-01")
    assert third["labelled"] == third["sent"] == 1


def test_retry_of_deeper_layer_reuses_the_paid_first_verdict(tmp_path):
    host = "a.example"
    db = stage_db(tmp_path, [host])
    first = FakeDirect("claude-haiku-5-5", {host: ("phishing", "high")})
    second = FakeDirect("claude-sonnet-5-5", {host: ("error", "")})
    ctx = LLMContext(layers=[Layer("haiku", first), Layer("sonnet", second)])
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert db.execute("SELECT state FROM sites").fetchone()[0] == "llm_wait"
    second.answers[host] = ("lookalike", "high")
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert first.calls == [host] and second.calls == [host, host]
    assert db.execute("SELECT category, depth, haiku_category FROM labels").fetchone()[:] == (
        "lookalike", 2, "phishing")


def test_missing_batch_result_keeps_its_reservation(tmp_path):
    db = stage_db(tmp_path, ["a.example"])
    batches = FakeBatches({"a.example": ("benign", "high")})
    layer = Layer("sonnet", BatchVerifier("claude-sonnet-5-5", batches), batch=True)
    ctx = LLMContext(layers=[layer])
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    batches.ended.add("b1")
    entries, batches.sent["b1"] = batches.sent["b1"], []
    stats = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert stats["sent"] == 0 and stats["open"] == 1
    assert db.execute("SELECT reserved_usd FROM jobs WHERE batch_id = 'b1' AND done IS NULL").fetchone()[0] > 0
    health = store.health(db)["llm"]
    assert health["status"] == "degraded" and "batch results missing" in health["detail"]
    batches.sent["b1"] = entries
    stats = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert stats["labelled"] == 1 and stats["open"] == 0
    assert store.health(db)["llm"]["status"] == "ok"


def test_unpriced_anthropic_model_stays_queued(tmp_path):
    db = stage_db(tmp_path, ["a.example"])
    batches = FakeBatches({})
    ctx = LLMContext(layers=[Layer("new", BatchVerifier("unknown-claude", batches), batch=True)])
    stats = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert stats["sent"] == 0 and stats["open"] == 1 and not batches.sent
    assert "llm.prices" in store.health(db)["llm"]["detail"]


def test_unpriced_openai_compatible_requires_prices_only_on_public_host(tmp_path):
    db = stage_db(tmp_path, ["a.example"])
    verifier = FakeDirect("unpriced-local-model", {})
    layer = Layer("compatible", verifier)
    ctx = LLMContext(layers=[layer])
    verifier.llm = OpenAICompatibleLLM(verifier.model, base_url="https://api.example.com/v1", api_key_env="")
    verifier.llm.verify = verifier.verify
    stats = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert stats["sent"] == 0 and not verifier.calls
    verifier.llm = OpenAICompatibleLLM(verifier.model, base_url="http://192.168.1.80:8080/v1", api_key_env="")
    verifier.llm.verify = verifier.verify
    stats = LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert stats["sent"] == stats["labelled"] == 1 and stats["cost_usd"] == 0


def test_credit_error_pauses_and_keeps_paid_answers(tmp_path):
    db = stage_db(tmp_path, ["a.example", "b.example", "c.example"])
    llm, ctx = one_layer({})
    answers = iter([res("phishing"), Result(None, error="api 400: Your credit balance is too low"), res("benign")])
    llm.verify = lambda req: (llm.calls.append(host_of(req.text)), next(answers))[1]
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    h = store.health(db)["llm"]
    assert h["status"] == "error" and h["until"] and "credit" in h["detail"]
    got = {r[0]: r[1] for r in db.execute("SELECT hostname, state FROM sites")}
    assert got["a.example"] == "done"                             # the answer before the error is stored
    assert got["b.example"] == "llm_wait"                         # waits for the end of the pause
    assert db.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0] == 2


def test_attempt_limit_and_no_second_request_for_a_label(tmp_path):
    db = stage_db(tmp_path, ["x.example", "y.example"])
    llm, ctx = one_layer({"x.example": ("error", "")})
    for _ in range(4):
        LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert llm.calls.count("x.example") == 2                      # max_attempts = 2, then a person decides
    assert db.execute("SELECT llm_attempts FROM sites WHERE hostname = 'x.example'").fetchone()[0] == 2
    # A page with a label already (the process stopped after the answer) is finished without a request.
    db.execute("UPDATE sites SET state = 'llm_wait' WHERE hostname = 'y.example'")
    db.commit()
    before = llm.calls.count("y.example")
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    assert llm.calls.count("y.example") == before
    assert db.execute("SELECT state FROM sites WHERE hostname = 'y.example'").fetchone()[0] == "done"


def test_human_verdict_stays_final(tmp_path):
    db = stage_db(tmp_path, ["z.example"])
    store.review(db, "z.example", "phishing", "seen it")
    llm, ctx = one_layer({"z.example": ("benign", "high")})
    db.execute("UPDATE sites SET state = 'llm_wait' WHERE hostname = 'z.example'")
    db.commit()
    LLMStage(db, ctx, 10, 100).run(since="2026-01-01")
    row = db.execute("SELECT final_class, final_source, machine_class, machine_source FROM sites").fetchone()
    assert tuple(row) == ("scam", "human", "legit", "llm")
    store.review(db, "z.example", "revert")
    row = db.execute("SELECT final_class, final_source FROM sites").fetchone()
    assert tuple(row) == ("legit", "llm")
    assert db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2
