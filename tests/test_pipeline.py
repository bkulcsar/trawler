"""Tests of the whole pipeline with a fake source and a fake LLM (no network, no keys)."""

import os
import time
from types import SimpleNamespace

import pytest

from trawler import config, export, paths, pipeline, store
from trawler.llm.verdict import Result, Verdict
from trawler.snapshot import Candidate, Snapshot
from trawler.sources.base import Discovery
from trawler.stages import funnel as funnel_mod
from trawler.llm import LLMRequest
from trawler.stages.llm import Layer, LLMContext

TEXT = ("Kedves ügyfelünk a csomagja a raktárban várakozik kérjük fizesse ki a szállítási díjat "
        "a gyors kézbesítés érdekében adja meg a kártya adatait most ") * 3
BODY = "<div><p>{t}</p><span>x</span><a href='#'>y</a></div>" * 15


def page(host, title, *, age=2, form=True, files=("f1", "f2", "f3", "f4"), text=TEXT, ref=None):
    html = ("<html><head><title>" + title + "</title></head><body>" + BODY.format(t=text[:40])
            + ("<form action='/p'><input name=user><input type=password name=pw></form>" if form else "")
            + "<p>" + text + "</p></body></html>")
    ref = ref or f"uuid-{host}"
    c = Candidate(source="fake", ref=ref, hostname=host, title=title, language="hu", seen_at="2026-11-01T10:00:00Z",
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


def make(tmp_path, pages, answers, **overrides):
    cfg = config.load(overrides={"data_dir": str(tmp_path / "data"), "profile": overrides.pop("profile", "bootstrap"),
                                 "llm": {"filter_sample": 0.0}, **overrides})
    first, second = FakeVerifier("claude-haiku-5-5", answers), FakeVerifier("claude-sonnet-5-5", answers)
    ctx = LLMContext(layers=[Layer("haiku", first, batch=False), Layer("sonnet", second, batch=False)],
                     casino_sample=0.0, filter_sample=0.0)
    src = FakeSource(pages)
    p = pipeline.Pipeline(cfg, source=src, ctx=ctx)
    return p, src, first, second


def states(db):
    return {r[0]: r[1] for r in db.execute("SELECT hostname, state FROM sites")}


def test_bootstrap_cycle_labels_every_page_that_passes_the_filter(tmp_path):
    pages = [page("otp-belepes.example", "OTP Bank belépés"),
             page("regi-bolt.example", "Régi bolt", age=3000, form=False),
             page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)]
    p, src, first, second = make(tmp_path, pages, {"otp-belepes.example": ("phishing", "high")})
    p.cycle()
    s = states(p.db)
    assert s == {"otp-belepes.example": "scam", "regi-bolt.example": "filtered", "kovacs-gumi.example": "benign"}
    assert sorted(first.calls) == ["kovacs-gumi.example", "otp-belepes.example"]
    assert second.calls == ["otp-belepes.example"]                    # a scam verdict: the second model reads it
    # A training row for each page that passed the filter; the snapshot and the screenshot are saved.
    assert p.db.execute("SELECT COUNT(*) FROM rows").fetchone()[0] == 2
    assert p.db.execute("SELECT COUNT(*) FROM snapshots WHERE screenshot != ''").fetchone()[0] == 2
    assert store.load_snapshot(p.db, "uuid-otp-belepes.example").html.startswith("<html>")
    out = export.rows(p.db)
    assert [(r["hostname"], r["category"], r["decided_by"]) for r in out] == [("otp-belepes.example", "phishing", "llm")]
    run = p.db.execute("SELECT searches, found, new_sites, verified FROM runs").fetchone()
    assert tuple(run) == (1, 3, 3, 2)


class StubModel:
    def __init__(self, p_legit):
        self.p = p_legit

    def predict_proba(self, rows, texts):
        import numpy as np
        return np.array([[self.p, 0.0, 1 - self.p]] * len(rows))


def test_active_classifier_drops_sure_pages_but_not_brand_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(funnel_mod, "load_model", lambda path: {"model": StubModel(0.99), "thresholds": {"drop": 0.9, "casino": 0.9}, "card": {"name": "stub"}})
    pages = [page("otp-belepes.example", "OTP Bank belépés"), page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)]
    p, src, first, _ = make(tmp_path, pages, {"otp-belepes.example": ("phishing", "high")}, profile="learning",
                            classifier={"model": "stub"}, audit={"dropped": 0.0, "casino": 0.0})
    p.cycle()
    assert states(p.db) == {"otp-belepes.example": "scam", "kovacs-gumi.example": "dropped"}
    assert first.calls == ["otp-belepes.example"]                      # the dropped page costs no LLM call
    d = dict(p.db.execute("SELECT hostname, decision FROM decisions").fetchall())
    assert d == {"otp-belepes.example": "llm", "kovacs-gumi.example": "drop"}
    assert [r["hostname"] for r in export.rows(p.db)] == ["otp-belepes.example"]


def test_audit_sends_a_dropped_page_to_the_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(funnel_mod, "load_model", lambda path: {"model": StubModel(0.99), "thresholds": {"drop": 0.9, "casino": 0.9}, "card": {"name": "stub"}})
    pages = [page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)]
    p, _, first, _ = make(tmp_path, pages, {}, profile="learning", classifier={"model": "stub"},
                          audit={"dropped": 1.0, "casino": 1.0})
    p.cycle()
    assert first.calls == ["kovacs-gumi.example"]
    assert p.db.execute("SELECT sample FROM labels").fetchone()[0] == "audit_drop"
    assert p.db.execute("SELECT audit FROM decisions").fetchone()[0] == 1


def test_shadow_mode_records_and_the_llm_still_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(funnel_mod, "load_model", lambda path: {"model": StubModel(0.99), "thresholds": {"drop": 0.9, "casino": 0.9}, "card": {"name": "stub"}})
    p, _, first, _ = make(tmp_path, [page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)], {},
                          classifier={"mode": "shadow", "model": "stub"})
    p.cycle()
    assert first.calls == ["kovacs-gumi.example"]
    assert tuple(p.db.execute("SELECT decision, mode FROM decisions").fetchone()) == ("drop", "shadow")
    assert states(p.db)["kovacs-gumi.example"] == "benign"


def test_kit_memory_lists_a_copy_of_a_confirmed_scam_without_the_llm(tmp_path):
    a = page("posta-a.example", "Csomag értesítő")
    p, src, first, second = make(tmp_path, [a], {"posta-a.example": ("phishing", "high")},
                                 profile="learning", audit={"dropped": 0.0, "casino": 0.0})
    p.cycle()
    assert states(p.db)["posta-a.example"] == "scam"
    # The next cycle: a copy of the kit on another domain.
    src.pages = [page("posta-b.example", "Csomag értesítő")]
    p.db.execute("UPDATE runs SET started = '2026-01-01T00:00:00.00Z'")
    p.cycle()
    assert states(p.db)["posta-b.example"] == "scam"
    assert "posta-b.example" not in first.calls
    row = p.db.execute("SELECT stage, decision, kit_ref FROM decisions WHERE hostname = 'posta-b.example'").fetchone()
    assert tuple(row) == ("kits", "scam", "uuid-posta-a.example")
    assert p.db.execute("SELECT category FROM sites WHERE hostname = 'posta-b.example'").fetchone()[0] == "phishing"
    assert {r["hostname"]: r["decided_by"] for r in export.rows(p.db)} == {"posta-a.example": "llm", "posta-b.example": "kits"}


def test_snapshots_scams_keeps_only_the_evidence_of_scams(tmp_path):
    pages = [page("otp-belepes.example", "OTP Bank belépés"), page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)]
    p, _, _, _ = make(tmp_path, pages, {"otp-belepes.example": ("phishing", "high")}, profile="production",
                      training={"mode": "manual"}, classifier={"mode": "off"}, kits={"mode": "off"})
    p.cycle()
    kept = dict(p.db.execute("SELECT hostname, dom_gz IS NOT NULL FROM snapshots").fetchall())
    assert kept == {"otp-belepes.example": 1, "kovacs-gumi.example": 0}
    assert p.db.execute("SELECT COUNT(*) FROM rows").fetchone()[0] == 2       # the training rows stay


def test_prune_keeps_scams_and_human_verdicts(tmp_path):
    paths.set_data(tmp_path / "data")
    db = store.connect(tmp_path / "data" / "t.db")
    for uuid, cat, human in (("u1", "benign", None), ("u2", "phishing", None), ("u3", "benign", "benign")):
        db.execute("INSERT INTO snapshots (uuid, hostname, saved_at, dom_gz, screenshot) VALUES (?, ?, '2020-01-01', x'00', '')",
                   (uuid, uuid))
        db.execute("INSERT INTO labels (uuid, hostname, category, human_verdict) VALUES (?, ?, ?, ?)", (uuid, uuid, cat, human))
    assert pipeline.prune(db, 365) == 1
    assert dict(db.execute("SELECT uuid, dom_gz IS NOT NULL FROM snapshots").fetchall()) == {"u1": 0, "u2": 1, "u3": 1}


def test_backfill_searches_windows_until_the_target(tmp_path):
    p, src, first, _ = make(tmp_path, [page("kovacs-gumi.example", "Kovács Gumiszerviz", form=False)], {})
    p.backfill_cycle(days=10, minutes=60, count=5, seed=1, target=1)
    done = p.db.execute("SELECT COUNT(*) FROM windows WHERE done IS NOT NULL").fetchone()[0]
    assert done == 1 and p.db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] == 5
    assert first.calls == ["kovacs-gumi.example"]


def test_backfill_plan_of_a_fixed_period_takes_all_windows():
    from datetime import datetime, timezone
    from trawler import backfill
    t0, t1 = datetime(2026, 11, 23, 2, tzinfo=timezone.utc), datetime(2026, 11, 24, tzinfo=timezone.utc)
    plan = backfill.plan_period(t0, t1, 60, 0, seed=1)
    assert len(plan) == 22 and len(set(plan)) == 22
    assert min(plan)[0] == "2026-11-23T02:00:00Z" and max(plan)[1] == "2026-11-24T00:00:00Z"
    assert plan != sorted(plan)                                    # a random order
    assert len(backfill.plan_period(t0, t1, 60, 5, seed=1)) == 5
    assert backfill.parse_time("2026-11-23T02:00:00Z") == t0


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


def test_export_guards_and_formats(tmp_path):
    db = store.connect(tmp_path / "t.db")
    db.execute("INSERT INTO sites (hostname, uuid, state, category, tranco_rank) VALUES ('1.2.3.4', 'a', 'scam', 'phishing', '')")
    db.execute("INSERT INTO sites (hostname, uuid, state, category, tranco_rank) VALUES ('popular.example', 'b', 'scam', 'phishing', '500')")
    db.execute("INSERT INTO sites (hostname, uuid, state, category, tranco_rank) VALUES ('bad.example', 'c', 'scam', 'phishing', '')")
    for uuid in "abc":
        db.execute("INSERT INTO labels (uuid, hostname, category, confidence, source) SELECT uuid, hostname, category, "
                   "'high', 'sonnet' FROM sites WHERE uuid = ?", (uuid,))
    db.execute("INSERT INTO sites (hostname, uuid, state, category) VALUES ('rejected.example', 'd', 'scam', 'phishing')")
    db.execute("INSERT INTO labels (uuid, hostname, category, confidence, source, human_verdict) "
               "VALUES ('d', 'rejected.example', 'phishing', 'high', 'sonnet', 'benign')")
    assert [r["hostname"] for r in export.rows(db)] == ["bad.example"]
    assert export.export(db, "csv").splitlines()[1].startswith("bad.example,phishing")
    assert '"decided_by": "llm"' in export.export(db, "json")


def test_command_line_init_and_status(tmp_path, monkeypatch, capsys):
    from trawler import cli
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "--profile", "bootstrap"])
    assert config.load(tmp_path / "trawler.yaml").profile == "bootstrap"
    with pytest.raises(SystemExit):
        cli.main(["init"])                                # never overwrites
    store.connect(tmp_path / "data" / "trawler.db").close()
    cli.main(["status"])
    assert "training rows 0" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--config", "missing.yaml", "status"])
    assert SimpleNamespace  # (imported for readability of the fakes)
