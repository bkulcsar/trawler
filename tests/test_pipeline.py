"""Tests of the whole pipeline with a fake source, a fake hybrid model and a fake LLM (no network,
no keys, no model files)."""

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from trawler import campaigns, config, export, importer, paths, pipeline, store
from trawler.hybrid import Hybrid
from trawler.llm import LLMRequest
from trawler.llm.verdict import Result, Verdict
from trawler.snapshot import Candidate, Snapshot
from trawler.sources.base import Discovery
from trawler.stages.llm import Layer, LLMContext

TEXT = ("Kedves ügyfelünk a csomagja a raktárban várakozik kérjük fizesse ki a szállítási díjat "
        "a gyors kézbesítés érdekében adja meg a kártya adatait most ") * 3
BODY = "<div><p>{t}</p><span>x</span><a href='#'>y</a></div>" * 15
CUTOFF = 0.99
LEGIT, CASINO, SCAM = [0.998, 0.001, 0.001], [0.001, 0.998, 0.001], [0.001, 0.001, 0.998]
UNSURE = [0.4, 0.1, 0.5]


def page(host, title, *, age=2, form=True, files=("f1", "f2", "f3", "f4"), text=TEXT, ref=None,
         seen="2026-11-01T10:00:00Z"):
    html = ("<html><head><title>" + title + "</title></head><body>" + BODY.format(t=text[:40])
            + ("<form action='/p'><input name=user><input type=password name=pw></form>" if form else "")
            + "<p>" + text + "</p></body></html>")
    ref = ref or f"uuid-{host}"
    c = Candidate(source="fake", ref=ref, hostname=host, title=title, language="hu", seen_at=seen,
                  apex_age_days=str(age), via="language")
    s = Snapshot(ref=ref, html=html, title=title, apex_age_days=age, scan_method="api", files=list(files))
    return c, s


class FakeSource:
    name = "fake"

    def __init__(self, pages):
        self.pages = pages
        self.screens = 0

    def discover(self, pack, since, until, budget):
        return Discovery(candidates=[c for c, _ in self.pages], searches=1)

    def similar(self, title, since, until, budget):
        return Discovery()

    def snapshot(self, c):
        return next((s for x, s in self.pages if x.ref == c.ref), None)

    def screenshot(self, c):
        self.screens += 1
        return b"\x89PNG-fake"


class FakeHybrid(Hybrid):
    """The real routing rule (Hybrid.decide) with probabilities from a table: hostname -> p."""

    def __init__(self, table):
        super().__init__(Path("."), {"name": "fake-hybrid", "routing": {"cutoff": CUTOFF}}, None, None, "fp32")
        self.table, self.calls = table, []

    def classify(self, features, text, plain):
        host = re.match(r"url: ([^/\s]+)", plain).group(1)
        self.calls.append(host)
        p = np.array(self.table.get(host, LEGIT))
        return self.decide(p, p)


class FakeVerifier:
    """A direct LLM layer that answers from a table: hostname -> (category, confidence)."""
    supports_batch, batch_price, name = False, 1.0, "fake"

    def __init__(self, model, answers):
        self.model, self.answers, self.calls = model, answers, []
        self.llm = self

    def request(self, text, rid):
        return LLMRequest(id=rid, system="S", text=text)

    def verify(self, req):
        host = req.text.split("hostname: ", 1)[1].split()[0]
        self.calls.append(host)
        cat, conf = self.answers.get(host, ("benign", "high"))
        return Result(Verdict(reasons=["r"], category=cat, brand="", asks_for=["nothing"], confidence=conf),
                      input_tokens=100, output_tokens=10)


@pytest.fixture(autouse=True)
def keep_data_dir():
    before = paths.DATA
    yield
    paths.set_data(before)


def make(tmp_path, pages, answers, table=None, hybrid=True, **overrides):
    cfg = config.load(overrides={"data_dir": str(tmp_path / "data"), "source": {"type": "offline"}, **overrides})
    first, second = FakeVerifier("claude-haiku-5-5", answers), FakeVerifier("claude-sonnet-5-5", answers)
    ctx = LLMContext(layers=[Layer("haiku", first, batch=False), Layer("sonnet", second, batch=False)],
                     casino_sample=0.0, filter_sample=0.0)
    src = FakeSource(pages)
    h = FakeHybrid(table or {}) if hybrid else None
    p = pipeline.Pipeline(cfg, source=src, ctx=ctx, hybrid=h, hybrid_error="" if hybrid else "no model files")
    return p, src, first, second, h


def sites(db):
    return {r[0]: tuple(r[1:]) for r in db.execute("SELECT hostname, state, final_class, final_source FROM sites")}


def test_cycle_filter_hybrid_and_llm_only_on_referral(tmp_path):
    pages = [page("otp-belepes.example", "OTP Bank belépés"),
             page("regi-bolt.example", "Régi bolt", age=3000, form=False),
             page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False),
             page("bizonytalan.example", "Csomag értesítő")]
    p, src, first, second, h = make(tmp_path, pages, {"bizonytalan.example": ("phishing", "high")},
                                    table={"otp-belepes.example": SCAM, "kovacs-gumi.example": LEGIT,
                                           "bizonytalan.example": UNSURE})
    out = p.cycle()
    s = sites(p.db)
    assert s["regi-bolt.example"] == ("filtered", "legit", "filter")
    assert s["otp-belepes.example"] == ("done", "scam", "hybrid")
    assert s["kovacs-gumi.example"] == ("done", "legit", "hybrid")
    assert s["bizonytalan.example"] == ("done", "scam", "llm")
    assert first.calls == ["bizonytalan.example"] and second.calls == ["bizonytalan.example"]   # only the referral
    assert sorted(h.calls) == ["bizonytalan.example", "kovacs-gumi.example", "otp-belepes.example"]
    routes = dict(p.db.execute("SELECT hostname, route FROM classifications").fetchall())
    assert routes == {"otp-belepes.example": "local", "kovacs-gumi.example": "local", "bizonytalan.example": "llm"}
    assert out["classify"]["local"] == 2 and out["classify"]["llm"] == 1
    run = p.db.execute("SELECT searches, found, new_sites, classified, referred FROM runs").fetchone()
    assert tuple(run) == (1, 4, 4, 3, 1)
    stages = [r[0] for r in p.db.execute("SELECT stage FROM events WHERE hostname = 'bizonytalan.example' ORDER BY id")]
    assert stages[:3] == ["discover", "filter", "hybrid"] and stages[-1] == "final"
    assert {r["hostname"]: r["decided_by"] for r in export.rows(p.db)} == {
        "otp-belepes.example": "hybrid", "bizonytalan.example": "llm"}
    assert store.health(p.db)["classifier"]["status"] == "ok"


def test_hybrid_unavailable_pages_wait_and_resume(tmp_path):
    pages = [page("a.example", "Csomag"), page("b.example", "Bolt", form=False)]
    p, src, first, _, _ = make(tmp_path, pages, {}, hybrid=False)
    p.cycle()
    s = sites(p.db)
    assert s["a.example"][0] == "pending" and s["b.example"][0] == "pending"
    assert first.calls == []                                   # no LLM cost because a local model is down
    assert "no model files" in p.db.execute("SELECT error FROM sites WHERE hostname = 'a.example'").fetchone()[0]
    assert store.health(p.db)["classifier"]["status"] == "error"
    # The model is back: the next cycle decides the waiting pages, without a new discovery of them.
    p.hybrid, p.hybrid_error, src.pages = FakeHybrid({"a.example": SCAM}), "", []
    p.cycle()
    s = sites(p.db)
    assert s["a.example"] == ("done", "scam", "hybrid") and s["b.example"] == ("done", "legit", "hybrid")
    assert p.db.execute("SELECT error FROM sites WHERE hostname = 'a.example'").fetchone()[0] == ""


def test_kit_memory_lists_a_copy_of_a_confirmed_scam_without_the_models(tmp_path):
    a = page("posta-a.example", "Csomag értesítő")
    p, src, first, second, h = make(tmp_path, [a], {"posta-a.example": ("phishing", "high")},
                                    table={"posta-a.example": UNSURE})
    p.cycle()
    assert sites(p.db)["posta-a.example"] == ("done", "scam", "llm")     # both layers: a confirmed page
    src.pages = [page("posta-b.example", "Csomag értesítő")]
    p.cycle()
    assert sites(p.db)["posta-b.example"] == ("done", "scam", "kit")
    assert "posta-b.example" not in h.calls and "posta-b.example" not in first.calls
    row = p.db.execute("SELECT stage, decision, kit_ref FROM decisions WHERE hostname = 'posta-b.example'").fetchone()
    assert tuple(row) == ("kits", "scam", "uuid-posta-a.example")
    assert p.db.execute("SELECT category FROM sites WHERE hostname = 'posta-b.example'").fetchone()[0] == "phishing"
    # The two sites form one campaign (the same kit and the same title).
    got = campaigns.rebuild(p.db)
    assert got["campaigns"] == 1
    ids = {r[0] for r in p.db.execute("SELECT campaign_id FROM sites WHERE hostname LIKE 'posta-%'")}
    assert len(ids) == 1 and None not in ids


def test_holdout_window_pages_are_marked(tmp_path):
    pages = [page("early.example", "Bolt", seen="2026-12-07T23:59:59Z"), page("late.example", "Bolt", seen="2026-12-08T00:00:00Z")]
    p, *_ = make(tmp_path, pages, {})
    p.cycle()
    got = dict(p.db.execute("SELECT hostname, holdout_window FROM sites").fetchall())
    assert got == {"early.example": 0, "late.example": 1}


def test_retention_keeps_harmful_and_human_evidence(tmp_path):
    paths.set_data(tmp_path / "data")
    cfg = config.load(overrides={"data_dir": str(tmp_path / "data"), "store": {"keep_raw_days": 30}})
    db = store.connect(tmp_path / "data" / "t.db")
    for uuid, fc, src in (("u1", "legit", "hybrid"), ("u2", "scam", "hybrid"), ("u3", "legit", "human")):
        db.execute("INSERT INTO sites (hostname, uuid, state, final_class, final_source) VALUES (?, ?, 'done', ?, ?)",
                   (uuid, uuid, fc, src))
        db.execute("INSERT INTO snapshots (uuid, hostname, saved_at, dom_gz, screenshot) VALUES (?, ?, '2020-01-01', x'00', '')",
                   (uuid, uuid))
    db.execute("INSERT INTO events (hostname, stage, status, at) VALUES ('u1', 'x', 'ok', '2020-01-01')")
    assert pipeline.prune(db, cfg) == 1
    assert dict(db.execute("SELECT uuid, dom_gz IS NOT NULL FROM snapshots").fetchall()) == {"u1": 0, "u2": 1, "u3": 1}
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_backfill_searches_windows_until_the_target(tmp_path):
    p, src, first, _, _ = make(tmp_path, [page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)], {})
    p.backfill_cycle(days=10, minutes=60, count=5, seed=1, target=1)
    done = p.db.execute("SELECT COUNT(*) FROM windows WHERE done IS NOT NULL").fetchone()[0]
    assert done == 1 and p.db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 5
    assert sites(p.db)["kovacs-gumi.example"] == ("done", "legit", "hybrid")


def test_backfill_plan_of_a_fixed_period_takes_all_windows():
    from datetime import datetime, timezone
    from trawler import backfill
    t0, t1 = datetime(2026, 11, 23, 2, tzinfo=timezone.utc), datetime(2026, 11, 24, tzinfo=timezone.utc)
    plan = backfill.plan_period(t0, t1, 60, 0, seed=1)
    assert len(plan) == 22 and len(set(plan)) == 22
    assert min(plan)[0] == "2026-11-23T02:00:00Z" and max(plan)[1] == "2026-11-24T00:00:00Z"
    assert plan != sorted(plan)                                    # a random order


def test_a_running_owner_keeps_the_lock(tmp_path):
    lock = tmp_path / "trawler.lock"
    assert pipeline.take_lock(lock)
    lock.write_text("999999", encoding="utf-8")       # another process
    on_linux = os.path.isdir("/proc")
    assert pipeline.take_lock(lock) == on_linux         # Linux: the process does not run; Windows: a recent lock
    lock.write_text("999999", encoding="utf-8")
    old = time.time() - 2 * pipeline.LOCK_STALE_S
    os.utime(lock, (old, old))
    assert pipeline.take_lock(lock)                     # a stale lock of a process that does not run


def test_failed_discovery_searches_the_same_time_again(tmp_path):
    from trawler.stages.discover import live_window
    p, src, *_ = make(tmp_path, [], {})
    p.cycle()
    first_until = p.db.execute("SELECT window_until FROM runs").fetchone()[0]
    assert first_until
    src.discover = lambda *a: Discovery(searches=1, complete=False, note="rate limit")
    p.db.execute("UPDATE runs SET window_until = '2026-12-01T00:00:00Z'")
    p.cycle()                                            # stopped: the start of the window does not move
    since, _ = live_window(p.db)
    assert since <= "2026-12-01T00:00:00Z" or since.startswith(time.strftime("%Y"))  # at most 24 h back
    assert p.db.execute("SELECT COUNT(*) FROM runs WHERE window_until IS NOT NULL").fetchone()[0] == 1


def test_export_guards_and_formats(tmp_path):
    db = store.connect(tmp_path / "t.db")
    rows = (("1.2.3.4", "a", "scam", "llm", ""), ("popular.example", "b", "scam", "llm", "500"),
            ("bad.example", "c", "scam", "llm", ""), ("casino.example", "d", "gambling", "hybrid", ""),
            ("fine.example", "e", "legit", "llm", ""))
    for host, uuid, fc, src, rank in rows:
        db.execute("INSERT INTO sites (hostname, uuid, state, final_class, final_source, category, tranco_rank, "
                   "first_scan) VALUES (?, ?, 'done', ?, ?, ?, ?, ?)", (host, uuid, fc, src,
                                                                    "phishing" if fc == "scam" else fc, rank, uuid))
    assert [r["hostname"] for r in export.rows(db)] == ["bad.example", "casino.example"]
    assert [r["hostname"] for r in export.rows(db, ("llm",))] == ["bad.example"]
    assert export.export(db, "csv").splitlines()[1].startswith("bad.example,scam,phishing")
    store.review(db, "bad.example", "benign", "a test page")
    assert [r["hostname"] for r in export.rows(db)] == ["casino.example"]
    rev = [json.loads(x) for x in export.export_reviews(db).splitlines()]
    assert rev[0]["before_class"] == "scam" and rev[0]["category"] == "benign" and rev[0]["machine_class"] is None


def test_review_export_leaves_out_the_holdout_window(tmp_path):
    db = store.connect(tmp_path / "t.db")
    db.execute("INSERT INTO sites (hostname, uuid, state, final_class, final_source, holdout_window) "
               "VALUES ('h.example', 'h', 'done', 'scam', 'llm', 1)")
    store.review(db, "h.example", "benign")
    assert export.export_reviews(db) == ""
    assert json.loads(export.export_reviews(db, include_holdout=True))["holdout_window"] == 1


def test_import_pages_skips_the_holdout_and_writes_replay(tmp_path):
    old = store.connect(tmp_path / "old.db")
    for host, scan, state in (("a.example", "2026-11-30T10:00:00Z", "benign"), ("b.example", "2026-12-08T01:00:00Z", "scam"),
                              ("c.example", "2026-11-30T11:00:00Z", "filtered")):
        old.execute("INSERT INTO sites (hostname, uuid, first_scan, state, filter_reason) VALUES (?, ?, ?, ?, ?)",
                    (host, "u-" + host, scan, state, "old_no_risk" if state == "filtered" else None))
        old.execute("INSERT INTO verdicts (hostname, model, category, confidence, brand, asks_for, reasons, error, "
                    "input_tokens, output_tokens) VALUES (?, 'claude-haiku-5-5', 'benign', 'high', '', '[\"nothing\"]', "
                    "'[\"r\"]', '', 10, 2)", (host,))
    old.commit()
    old.close()
    db = store.connect(tmp_path / "new.db")
    out = importer.import_pages(db, tmp_path / "old.db", "2026-12-08T00:00:00Z", tmp_path / "replay.jsonl")
    assert out["skipped_holdout"] == 1 and out["new"] == 1 and out["filtered"] == 1
    assert sites(db) == {"a.example": ("new", None, None), "c.example": ("filtered", "legit", "filter")}
    lines = [json.loads(x) for x in (tmp_path / "replay.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {x["hostname"] for x in lines} == {"a.example", "c.example"}      # never the holdout page
    from trawler.llm.replay import ReplayLLM
    r = ReplayLLM("claude-haiku-5-5", str(tmp_path / "replay.jsonl"))
    got = r.verify(LLMRequest(id="1", system="S", text="hostname: a.example\nx"))
    assert got.verdict.category == "benign" and got.input_tokens == 10
    assert r.verify(LLMRequest(id="2", system="S", text="hostname: z.example")).error.startswith("bad replay")
    # A second import adds nothing (idempotent).
    assert importer.import_pages(db, tmp_path / "old.db", "2026-12-08T00:00:00Z")["skipped_existing"] == 2


def test_command_line_init_and_status(tmp_path, monkeypatch, capsys):
    from trawler import cli
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "--source", "offline"])
    assert config.load(tmp_path / "trawler.yaml").source.type == "offline"
    with pytest.raises(SystemExit):
        cli.main(["init"])                                # never overwrites
    store.connect(tmp_path / "data" / "trawler.db").close()
    cli.main(["status"])
    assert "LLM requests 0" in capsys.readouterr().out
    cli.main(["backup", "--out", str(tmp_path / "b.db")])
    assert (tmp_path / "b.db").stat().st_size > 0
    with pytest.raises(SystemExit):
        cli.main(["--config", "missing.yaml", "status"])


def test_normalize_brands_maps_pack_ids_to_names(tmp_path):
    db = store.connect(tmp_path / "s.db")
    for host, brand in (("a.example", "mybank"), ("b.example", "MYBANK"), ("c.example", "Other Org"), ("d.example", None)):
        db.execute("INSERT INTO sites (hostname, brand) VALUES (?, ?)", (host, brand))
    assert store.normalize_brands(db, {"mybank": "My Bank", "x": "x"}) == 2
    got = dict(db.execute("SELECT hostname, brand FROM sites").fetchall())
    assert got == {"a.example": "My Bank", "b.example": "My Bank", "c.example": "Other Org", "d.example": None}
    assert store.normalize_brands(db, {"mybank": "My Bank"}) == 0


@pytest.mark.parametrize("failure", ["missing", "blank", "parse", "exception"])
def test_unreadable_evidence_retries_then_finishes_unsure(tmp_path, monkeypatch, failure):
    from trawler import evidence

    candidate, snapshot = page("old.example", "Bolt", age=3000, form=False)
    p, src, first, second, h = make(tmp_path, [(candidate, snapshot)], {})
    if failure == "missing":
        src.pages = [(candidate, None)]
    elif failure == "blank":
        snapshot.html = "  "
    elif failure == "parse":
        monkeypatch.setattr(evidence, "parse_page", lambda *args: None)
    else:
        def fail(_):
            raise OSError("archive unavailable")
        src.snapshot = fail

    for attempt in range(1, 4):
        assert p.cycle()["filter"]["no_evidence"] == 1
        row = p.db.execute("SELECT state, evidence_attempts, filter_reason, error FROM sites").fetchone()
        assert tuple(row[:3]) == ("new" if attempt < 3 else "done", attempt, "no_evidence")
        assert "no readable archived page" in row["error"]
        assert store.health(p.db)["filter"]["status"] == "degraded"
    assert sites(p.db)["old.example"] == ("done", "unsure", "filter")
    assert p.cycle()["filter"]["no_evidence"] == 0
    assert h.calls == first.calls == second.calls == []


def test_evidence_retry_recovers(tmp_path):
    candidate, snapshot = page("retry.example", "Bolt", age=3000, form=False)
    p, src, *_ = make(tmp_path, [(candidate, None)], {})
    p.cycle()
    src.pages = [(candidate, snapshot)]
    p.cycle()
    assert sites(p.db)["retry.example"] == ("filtered", "legit", "filter")
    assert p.db.execute("SELECT error FROM sites").fetchone()[0] == ""


def test_changed_scan_reopens_and_query_only_scan_advances_ordering(tmp_path):
    host = "retry.example"
    original = page(host, "Bolt", ref="one", seen="2026-12-07T10:00:00Z")
    original[0].url = f"https://{host}/store"
    p, src, first, *_ = make(tmp_path, [original], {}, table={host: UNSURE})
    p.cycle()
    assert first.calls == [host]

    same = page(host, "Bolt", ref="three", seen="2026-12-07T12:00:00Z")
    same[0].url = f"https://{host}/store?tracking=abc"
    stale = page(host, "Different", ref="two", seen="2026-12-07T11:00:00Z")
    src.pages = [same]
    p.cycle()
    src.pages = [stale]
    p.cycle()
    assert first.calls == [host]
    assert p.db.execute("SELECT uuid FROM sites").fetchone()[0] == "one"

    changed = page(host, "Bolt", ref="four", seen="2026-12-08T10:00:00Z")
    changed[0].url = f"https://{host}/checkout"
    src.pages = [changed]
    p.cycle()
    assert first.calls == [host, host]
    assert tuple(p.db.execute("SELECT uuid, first_scan, scan_at, holdout_window FROM sites").fetchone()) == (
        "four", original[0].seen_at, changed[0].seen_at, 1)
    title = page(host, "Új cím", ref="five", seen="2026-12-08T11:00:00Z")
    title[0].url = changed[0].url
    src.pages = [title]
    p.cycle()
    assert first.calls == [host, host, host]

    store.review(p.db, host, "benign")
    src.pages = [page(host, "Newer title", ref="six", seen="2026-12-09T10:00:00Z")]
    p.cycle()
    assert tuple(p.db.execute("SELECT uuid, final_source, holdout_window FROM sites").fetchone()) == (
        "five", "human", 1)


def test_backfill_pauses_on_incomplete_window(tmp_path):
    p, src, *_ = make(tmp_path, [], {})
    searched = []

    def incomplete(pack, since, until, budget):
        searched.append((since, until))
        return Discovery(searches=1, complete=False, note="incomplete")

    src.discover = incomplete
    for _ in range(2):
        p.backfill_cycle(days=10, minutes=60, count=3, seed=1, target=10)
    assert len(searched) == 2 and searched[0] == searched[1]
    assert p.db.execute("SELECT COUNT(*) FROM windows WHERE done IS NOT NULL").fetchone()[0] == 0


def test_classifier_does_not_use_title_only_after_parse_failure(tmp_path, monkeypatch):
    from trawler.stages import classify

    p, _, first, second, h = make(tmp_path, [page("retry.example", "Bolt")], {})
    monkeypatch.setattr(classify, "parse_page", lambda *args: None)
    for _ in range(3):
        p.cycle()
    assert sites(p.db)["retry.example"] == ("done", "unsure", "hybrid")
    assert h.calls == first.calls == second.calls == []


def test_initial_live_watermark_survives_retry(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from trawler.stages import discover

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 1, 13, 30, tzinfo=timezone.utc)

    monkeypatch.setattr(discover, "datetime", Clock)
    db = store.connect(tmp_path / "live.db")
    db.execute("INSERT INTO runs (started, note) VALUES ('2026-12-01T10:00:00Z', 'backfill')")
    db.execute("INSERT INTO runs (started) VALUES ('2026-12-01T12:00:00Z')")
    db.execute("INSERT INTO runs (started) VALUES ('2026-12-01T13:00:00Z')")
    assert discover.live_window(db) == ("2026-12-01T11:00:00Z", "2026-12-01T13:30:00Z")


def test_changed_scan_can_return_after_pending_work_finishes(tmp_path):
    from trawler.stages.discover import store_all

    host = "retry.example"
    original, _ = page(host, "First page", ref="one", seen="2026-12-07T10:00:00Z")
    changed, _ = page(host, "Second page", ref="two", seen="2026-12-07T10:00:00.500Z")
    db = store.connect(tmp_path / "scans.db")
    store_all(db, [original])
    db.execute("UPDATE sites SET state = 'pending'")
    store_all(db, [changed])
    assert db.execute("SELECT uuid FROM sites").fetchone()[0] == "one"
    store.finish_site(db, host, "legit", "hybrid")
    store_all(db, [changed])
    assert tuple(db.execute("SELECT uuid, state FROM sites").fetchone()) == ("two", "new")


def test_import_excludes_refreshed_holdout_scans_from_all_outputs(tmp_path):
    old_path = tmp_path / "source.db"
    old = store.connect(old_path)
    for name, scan_at, flag in (("selected", "2026-12-08T10:00:00Z", 0),
                                ("flagged", "2026-12-07T10:00:00Z", 1),
                                ("allowed", "2026-12-07T10:00:00Z", 0)):
        host = f"{name}.example"
        candidate, snapshot = page(host, "Store")
        old.execute("INSERT INTO sites (hostname, uuid, first_scan, scan_at, holdout_window) "
                    "VALUES (?, ?, '2026-12-06T10:00:00Z', ?, ?)", (host, candidate.ref, scan_at, flag))
        old.execute("INSERT INTO verdicts (hostname, model, category) VALUES (?, 'mock', 'benign')", (host,))
        old.execute("INSERT INTO labels (uuid, hostname, human_verdict) VALUES (?, ?, 'benign')",
                    (candidate.ref, host))
        store.save_snapshot(old, host, snapshot)
    old.commit()
    old.close()

    db = store.connect(tmp_path / "destination.db")
    cutoff = "2026-12-08T00:00:00Z"
    replay = tmp_path / "replay.jsonl"
    assert importer.import_pages(db, old_path, cutoff, replay)["skipped_holdout"] == 2
    assert [tuple(r) for r in db.execute("SELECT hostname, scan_at FROM sites")] == [
        ("allowed.example", "2026-12-07T10:00:00Z")]
    assert [json.loads(line)["hostname"] for line in replay.read_text().splitlines()] == ["allowed.example"]
    assert importer.import_kit_refs(db, old_path, cutoff)["skipped_holdout"] == 2
    assert [r["hostname"] for r in db.execute("SELECT hostname FROM kit_refs")] == ["allowed.example"]
