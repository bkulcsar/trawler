"""Tests of the research collector (collect.py): fake source, fake batch LLM, no network, no keys.

    PYTHONPATH=. research/.venv/Scripts/python -m pytest research/bert/test_collect.py -q
"""

import gzip
import json
import sqlite3
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[2] / "tests"))
import collect as C  # noqa: E402
from test_pipeline import FakeSource, page  # noqa: E402

from trawler import config, paths, store  # noqa: E402
from trawler.llm import LLMRequest  # noqa: E402
from trawler.llm.verdict import Result, Verdict  # noqa: E402
from trawler.pipeline import Pipeline  # noqa: E402
from trawler.sources.base import Discovery  # noqa: E402
from trawler.stages.llm import Layer, LLMContext  # noqa: E402


@pytest.fixture(autouse=True)
def keep_data_dir():
    before = paths.DATA
    yield
    paths.set_data(before)


class BatchLLM:
    """A batch layer: submit() keeps the requests, results() answers them at the next collect."""
    supports_batch, batch_price = True, 0.5

    def __init__(self, model, cost):
        self.model, self.cost_each, self.batches, self.sent = model, cost, {}, 0
        self.llm = self

    def request(self, text, rid):
        return LLMRequest(id=rid, system="S", text=text)

    def submit(self, reqs):
        bid = f"b{len(self.batches)}"
        self.batches[bid] = [r.id for r in reqs]
        self.sent += len(reqs)
        return bid

    def results(self, bid):
        out = {}
        for rid in self.batches.pop(bid, []):
            r = Result(Verdict(reasons=["r"], category="phishing", brand="", asks_for=["password"], confidence="high"),
                       input_tokens=1000, output_tokens=100)
            r.cost = lambda model, c=self.cost_each: c / 0.5        # the stage multiplies by batch_price
            out[rid] = r
        return out


class Src(FakeSource):
    """run_query gives the pages of the fake source; the scan time of a page decides the holdout."""

    def __init__(self, pages):
        super().__init__(pages)
        self.queries = []

    def run_query(self, query, via, budget):
        self.queries.append(query)
        cands = []
        for c, _ in self.pages:
            c.via = via
            cands.append(c)
        return Discovery(candidates=cands, searches=1)


def make(tmp_path, pages, monkeypatch, haiku=0.0008, sonnet=0.011):
    monkeypatch.setattr("trawler.sources.urlscan.search",
                        lambda q, key, size=1, search_after=None: {"status": 200, "body": {"total": 3, "results": []}})
    monkeypatch.setattr("trawler.sources.urlscan.PAUSE_S", 0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    cfg = config.load(overrides={"data_dir": str(tmp_path / "data-research"), "profile": "bootstrap",
                                 "llm": {"filter_sample": 0.0}, "filter": {"use_tranco": False}})
    h, s = BatchLLM("claude-haiku-5-5", haiku), BatchLLM("claude-sonnet-5-5", sonnet)
    ctx = LLMContext(layers=[Layer("haiku", h, batch=True), Layer("sonnet", s, batch=True)], casino_sample=0.0,
                     filter_sample=0.0)
    p = Pipeline(cfg, source=Src(pages), ctx=ctx)
    p.db.executescript(C.SCHEMA)
    return cfg, p, h, s


def args(**kw):
    base = dict(cap=None, raise_cap=False, no_llm=False, discover_only=False, loop=False)
    return Namespace(**{**base, **kw})


EMPTY = {"hosts": set(), "domains": set(), "titles": set()}
REL = {"official": [], "third_party": []}


def scam_pages(n, seen="2026-11-01T10:00:00Z"):
    out = []
    for i in range(n):
        c, s = page(f"otp-belepes{i}.example", f"OTP Bank belépés {i}", ref=f"u{i}")
        c.seen_at = seen
        out.append((c, s))
    return out


def test_holdout_results_are_dropped_and_queries_end_before_holdout(tmp_path, monkeypatch):
    pages = scam_pages(2) + scam_pages(1, seen="2026-12-08T00:00:00Z")
    pages[-1][0].hostname, pages[-1][0].ref = "late.example", "late"
    cfg, p, *_ = make(tmp_path, pages, monkeypatch)
    C.ensure_plan(p.db, p.pack, REL)
    assert p.db.execute("SELECT MAX(end_at) FROM research_plan").fetchone()[0] <= C.HOLDOUT_START
    d = C.discover(p.db, p.source, None, budget=100, max_queries=1)
    assert d["holdout_dropped"] == 1
    assert p.db.execute("SELECT COUNT(*) FROM sites WHERE first_scan >= ?", (C.HOLDOUT_START,)).fetchone()[0] == 0
    assert all("date:[" in q and "TO 2026-12-08T00:00:00Z}" in q for q in p.source.queries)


@pytest.mark.parametrize("seen,kept", [("2026-12-07T23:59:59.999Z", True), ("2026-12-08T00:00:00Z", False),
                                       ("2026-12-08T00:00:00.000Z", False), ("2026-12-08T00:00:00.400Z", False),
                                       ("", False), ("not a time", False)])
def test_scan_at_the_cutoff_is_holdout(tmp_path, monkeypatch, seen, kept):
    pages = scam_pages(1, seen=seen)
    cfg, p, *_ = make(tmp_path, pages, monkeypatch)
    C.ensure_plan(p.db, p.pack, REL)
    C.discover(p.db, p.source, None, budget=100, max_queries=1)
    assert (p.db.execute("SELECT COUNT(*) FROM sites").fetchone()[0] == 1) is kept
    assert C.before_holdout(seen) is kept


def test_discover_only_has_no_llm_layer(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(f"profile: bootstrap\ndata_dir: {(tmp_path / 'data-research').as_posix()}\n", encoding="utf-8")
    cfg, p = C.open_pipeline(Namespace(config=str(f), discover_only=True))
    assert p.ctx.layers == []


def test_known_pages_never_reach_the_llm(tmp_path, monkeypatch):
    pages = scam_pages(3)
    cfg, p, h, s = make(tmp_path, pages, monkeypatch)
    excl = {"hosts": {C.sha("otp-belepes0.example")}, "domains": {C.sha("otp-belepes1.example")}, "titles": set()}
    out = C.one_cycle(p, cfg, args(), REL, excl)
    assert out["dedup"]["known_host"] == 1 and out["dedup"]["known_domain"] == 1 and out["dedup"]["new"] == 1
    states = dict(p.db.execute("SELECT hostname, state FROM sites"))
    assert states["otp-belepes0.example"] == "known" and states["otp-belepes1.example"] == "known"
    assert h.sent == 1
    elig = dict(p.db.execute("SELECT hostname, production_eligible FROM research_pages"))
    assert elig["otp-belepes2.example"] == 1 and elig["otp-belepes0.example"] is None


def test_cap_holds_across_restarts(tmp_path, monkeypatch):
    """The worst case each request (above the reserve would be a bug); the cap must still hold."""
    pages = scam_pages(40)
    cfg, p, h, s = make(tmp_path, pages, monkeypatch, haiku=0.0010, sonnet=0.0120)
    monkeypatch.setattr(C, "PER_DOMAIN", 99)
    monkeypatch.setattr(C, "PER_TITLE", 99)
    cap = 0.10                                     # room for 7 pages at 0.013 each
    C.one_cycle(p, cfg, args(cap=cap), REL, EMPTY)
    assert h.sent == 7
    # A restart: a new Pipeline on the same store, a higher --cap without --raise-cap.
    for _ in range(6):
        p2 = Pipeline(cfg, source=p.source, ctx=p.ctx)
        p2.db.executescript(C.SCHEMA)
        C.one_cycle(p2, cfg, args(cap=1.0), REL, EMPTY)
        assert C.spent(p2.db) + C.reserved(p2.db) <= cap + 1e-9
    assert C.spent(p2.db) <= cap
    assert C.cap_of(p2.db, None) == cap
    assert C.spent(p2.db) > 0.08                   # it used the room
    # --raise-cap is the only way up
    assert C.cap_of(p2.db, 0.2, raise_cap=True) == 0.2


def test_brand_sign_pages_go_to_the_second_layer(tmp_path, monkeypatch):
    cfg, p, h, s = make(tmp_path, scam_pages(1), monkeypatch)
    C.one_cycle(p, cfg, args(), REL, EMPTY)          # queue and send to haiku
    C.one_cycle(p, cfg, args(), REL, EMPTY)          # haiku result -> sonnet
    C.one_cycle(p, cfg, args(), REL, EMPTY)          # sonnet result -> label
    lab = p.db.execute("SELECT source, sample FROM labels").fetchone()
    assert s.sent == 1 and lab["source"] == "sonnet"


def test_group_caps(tmp_path, monkeypatch):
    pages = []
    for i in range(5):
        c, sn = page(f"x{i}.same.example", "OTP Bank belépés kit", ref=f"g{i}")
        pages.append((c, sn))
    cfg, p, h, s = make(tmp_path, pages, monkeypatch)
    monkeypatch.setattr(C, "PER_DOMAIN", 99)
    out = C.one_cycle(p, cfg, args(no_llm=True), REL, EMPTY)
    assert out["held"]["held_title"] == 5 - C.PER_TITLE


def test_official_controls_get_no_llm(tmp_path, monkeypatch):
    c, sn = page("netbank.official.example", "Belépés", ref="o1")
    cfg, p, h, s = make(tmp_path, [(c, sn)], monkeypatch)
    rel = {"official": [{"n": 0, "brand": "otp", "domain": "official.example", "source": "x", "verified_on": "2026-12-09",
                         "verified_by": "x"}], "third_party": []}
    monkeypatch.setattr(C, "brand_plan", lambda pack, rel: [("r2", "otp", "official", "page.apexDomain:(official.example)")])
    out = C.one_cycle(p, cfg, args(), rel, EMPTY)
    assert out["controls"]["login"] == 1 and h.sent == 0
    lab = p.db.execute("SELECT category, source FROM labels").fetchone()
    assert tuple(lab) == ("benign", "official_domain")


def test_relationships_need_a_full_record(tmp_path):
    f = tmp_path / "r.yaml"
    f.write_text("official:\n  - {brand: otp, domain: a.example, source: '', verified_on: 2026-12-09, verified_by: x}\n"
                 "third_party:\n  - {brand: otp, third_party_domain: pay.example, scope: 'pay.example/checkout/*', "
                 "source: s, verified_on: 2026-12-09, verified_by: x, expires: 2027-06-01}\n"
                 "  - {brand: otp, third_party_domain: old.example, source: s, verified_on: 2026-01-01, verified_by: x, "
                 "expires: 2026-06-01}\n", encoding="utf-8")
    rel = C.relationships(f)
    assert rel["official"] == [] and [e["third_party_domain"] for e in rel["third_party"]] == ["pay.example"]
    assert C.relation_of("pay.example", "https://pay.example/checkout/1", rel)[0] == "verified:0"
    assert C.relation_of("pay.example", "https://pay.example/other", rel)[0] == "unknown"


def test_exclude_file_has_only_hashes_and_no_holdout(tmp_path):
    db = store.connect(tmp_path / "s.db")
    db.execute("INSERT INTO sites (hostname, registered_domain, title, first_scan, state) VALUES "
               "('a.example', 'a.example', 'Kit title one', '2026-11-01T00:00:00Z', 'scam'), "
               "('h.example', 'h.example', 'Holdout kit', '2026-12-09T00:00:00Z', 'scam')")
    db.execute("INSERT INTO labels (uuid, hostname, category) VALUES ('1', 'a.example', 'phishing'), "
               "('2', 'h.example', 'phishing')")
    db.commit()
    db.close()
    C.build_exclude([tmp_path / "s.db"], tmp_path / "e.json.gz")
    raw = gzip.open(tmp_path / "e.json.gz", "rt").read()
    assert "a.example" not in raw
    e = C.load_exclude(tmp_path / "e.json.gz")
    assert C.sha("a.example") in e["hosts"] and C.sha("h.example") not in e["hosts"]
    assert C.sha("kit title one") in e["titles"]


def test_production_folder_is_refused(tmp_path, monkeypatch):
    f = tmp_path / "c.yaml"
    f.write_text(f"data_dir: {(tmp_path / 'data').as_posix()}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        C.open_pipeline(Namespace(config=str(f)))


def test_status_prints_no_hostnames(tmp_path, monkeypatch, capsys):
    cfg, p, *_ = make(tmp_path, scam_pages(2), monkeypatch)
    C.one_cycle(p, cfg, args(no_llm=True), REL, EMPTY)
    C.status(p.db)
    assert "example" not in capsys.readouterr().out
    _ = json, sqlite3


def test_report_after_step_b(tmp_path, monkeypatch):
    """A full fake Step B: a login page (legit), a shop that only loads a provider asset, a phishing
    page, an official control; then the report separates them."""
    shop_c, shop_s = page("shop.example", "Webshop", form=False, age=4000, ref="s1")
    login_c, login_s = page("portal.example", "Ugyfelportal", ref="l1")
    ph_c, ph_s = page("otp-login.example", "OTP Bank belépés", ref="p1")
    ctl_c, ctl_s = page("netbank.official.example", "Belépés", ref="o1")
    pages = [(shop_c, shop_s), (login_c, login_s), (ph_c, ph_s), (ctl_c, ctl_s)]
    for c, _ in pages:
        c.seen_at = "2026-11-02T10:00:00Z"
    cfg, p, h, s = make(tmp_path, pages, monkeypatch)
    verdict = {"portal.example": "benign", "shop.example": "benign"}
    for llm in (h, s):
        orig = llm.results

        def results(bid, orig=orig, llm=llm):
            out = orig(bid)
            for rid, r in out.items():
                job = p.db.execute("SELECT hostname FROM jobs WHERE id = ?", (int(rid[4:]),)).fetchone()
                if job and job[0] in verdict:
                    r.verdict.category = verdict[job[0]]
                    r.verdict.asks_for = ["nothing"]
            return out
        llm.results = results
    rel = {"official": [{"n": 0, "brand": "otp", "domain": "official.example", "source": "x",
                         "verified_on": "2026-12-09", "verified_by": "x"}], "third_party": []}
    plan = [("r1", "otp", "host", "q1"), ("r3", "barion", "resource", "q3"), ("r2", "otp", "official", "q2")]
    monkeypatch.setattr(C, "brand_plan", lambda pack, rel: plan)
    monkeypatch.setattr("trawler.stages.filter.OLD_DAYS", 30, raising=False)

    def by_query(query, via, budget):
        pick = {"q1": [ph_c], "q3": [shop_c, login_c], "q2": [ctl_c]}[query.split(" AND ")[0]]
        for c in pick:
            c.via = via
        return Discovery(candidates=pick, searches=1)
    p.source.run_query = by_query
    for _ in range(4):
        C.one_cycle(p, cfg, args(cap=2.0), rel, EMPTY)
    out = C.report(tmp_path / "data-research" / "trawler.db", rel)
    r1, r2, r3 = (out["streams"][k] for k in ("r1", "r2", "r3"))
    assert r2["official_controls"]["pages"] == 1 and r2["official_controls"]["production_eligible"] == 0
    assert r1["suspected_campaigns"]["campaigns"] == 1
    assert r3["page_kind"].get("login") == 1
    assert r3["production_eligible_legit"]["login_or_payment_pages"] == 1
    assert out["cost"]["total_usd"] <= 2.0 and out["cost"]["cap_usd"] == 2.0
