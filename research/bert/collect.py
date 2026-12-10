"""Research-only targeted collection (COLLECTION-PLAN.md). Off by default; nothing here runs by itself.

It uses the Trawler pipeline parts, but it changes no file of `trawler/`. The normal collection
and the production routing do not change. It writes only to its own data folder (the config
`research/bert/pi/trawler-research.yaml`: `data-research/trawler.db`). That store publishes nothing.

Three streams, kept apart (column `research_hits.stream`, the prefix of `sites.source`):
  r1  brand campaigns       title phrases and hostname tokens of the pack brands, not on official domains
  r2  official controls     login or payment pages on VERIFIED official domains (relationships.yaml);
                            no LLM label: the label comes from the verified domain
  r3  third-party flows     Hungarian pages that load a resource from an official brand domain;
                            relation = a verified entry of relationships.yaml, or "unknown"

Rules:
  - Holdout: only scans before HOLDOUT_START. Each query ends at or before it, and each search
    result with a later scan time is dropped before it is stored.
  - Dedup before paid labels: a page whose hostname, registered domain or kit title (scam and
    casino pages) is in the existing data (`exclude` file, SHA-256 only) gets the state 'known'.
    Of the new pages, at most PER_DOMAIN pages of one registered domain and PER_TITLE pages of
    one kit title go to the LLM; the others get the state 'held'.
  - Cost cap (`--cap`, default 15 USD), on the research store only, also after a restart:
      committed = SUM(verdicts.cost_usd) + RESERVE for each open LLM job
    A new page goes to the LLM only if committed + RESERVE_PAGE <= cap. RESERVE_PAGE covers
    the worst case: the first layer plus the second layer, each above the highest cost of one
    request measured on 12,000 Haiku and 4,600 Sonnet requests. The cap is saved in the store
    at the first plan; a later run can lower it, but only --raise-cap raises it.
  - Searches: the research store counts its own searches (source.searches_per_day in the
    research config, 300). The normal collection keeps the rest of the daily quota.

Commands (from the repository root; PYTHONPATH=.):
  exclude   (Dev Box) the hashed existing data:   collect.py exclude --out data/research/bert/exclude.json.gz
  plan      make the query plan (no network)
  discover  search the plan: search API only, no page fetch, no LLM, no cost. Then status gives
            the candidate counts.
  run       discover, filter (fetches the scan result and the page: free), controls, LLM with the
            cap. --no-llm stops before the LLM. --loop repeats until the plan and the jobs end.
  status    the counts of each stream; no hostnames
  report    (Dev Box, on a copy of the store) aggregates for the README; no hostnames
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta, timezone
from fnmatch import fnmatch
from pathlib import Path

import yaml

log = logging.getLogger("trawler.research")

HOLDOUT_START = "2026-12-08T00:00:00Z"       # HOLDOUT.md; the same value as common.HOLDOUT_START
PLAN_START = "2026-09-10T00:00:00Z"
HISTORY_DAYS = 89                            # urlscan.io search history (trawler/backfill.py)
FMT = "%Y-%m-%dT%H:%M:%SZ"
STREAMS = ("r1", "r2", "r3")
STREAM_NAMES = {"r1": "brand campaigns", "r2": "official controls", "r3": "third-party flows"}
STREAM_CAP = {"r1": 1500, "r2": 500, "r3": 2000}     # pages for each stream (labels or controls)
CONTROLS_PER_BRAND = 25
PER_DOMAIN = 2
PER_TITLE = 3
DEFAULT_CAP_USD = 15.0
# The highest cost of one batch request in data/gap.db and data/backfill.db (12 Dec 2026 check):
# Haiku 0.00077 USD, Sonnet 0.0108 USD. The reserve is above both.
RESERVE_LAYER = {1: 0.0010, 2: 0.0120}
RESERVE_PAGE = RESERVE_LAYER[1] + RESERVE_LAYER[2]
BRAND_SIGNS = {"brand_in_host", "brand_in_title", "intl_brand"}     # names of filter Signals
SPLIT_LIMIT = 500                            # one query reads at most 5 pages of 100 results

SCHEMA = """
CREATE TABLE IF NOT EXISTS research_meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS research_plan (
    id INTEGER PRIMARY KEY, stream TEXT, brand TEXT, kind TEXT, query TEXT, start_at TEXT, end_at TEXT,
    done TEXT, total INTEGER, searches INTEGER DEFAULT 0, found INTEGER DEFAULT 0, new_sites INTEGER DEFAULT 0,
    note TEXT);
CREATE TABLE IF NOT EXISTS research_hits (
    hostname TEXT, plan_id INTEGER, stream TEXT, brand TEXT, PRIMARY KEY (hostname, plan_id));
CREATE TABLE IF NOT EXISTS research_pages (
    hostname TEXT PRIMARY KEY, stream TEXT, brand TEXT, registered_domain TEXT, kit_title TEXT,
    dedup TEXT,                 -- '', known_host, known_domain, known_title, held_domain, held_title, held_stream
    relation TEXT,              -- r3: verified:<n> or unknown; r2: official:<n>
    production_eligible INTEGER,  -- 1: the production filter passes the page to S3 (state pending)
    control TEXT,               -- r2: login, payment, no_form
    at TEXT);
"""


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


CUTOFF = datetime(2026, 12, 8, tzinfo=timezone.utc)          # = HOLDOUT_START


def scan_time(ts: str | None) -> datetime | None:
    """A urlscan.io time ("2026-12-07T23:59:59.999Z") as an aware datetime, or None."""
    try:
        t = datetime.fromisoformat((ts or "").strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.astimezone(timezone.utc) if t.tzinfo else None


def before_holdout(ts: str | None) -> bool:
    """True only for a known scan time strictly before the cutoff. A scan at the cutoff (also
    "2026-12-08T00:00:00.000Z") or with no readable time belongs to the holdout side."""
    t = scan_time(ts)
    return t is not None and t < CUTOFF


def search_dates(start: str, end: str) -> str:
    """The date clause: start included, end EXCLUDED (Lucene "[a TO b}")."""
    return f"date:[{start} TO {end}}}"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --- The relationship file ---

def relationships(path: Path, today: date | None = None) -> dict:
    """The verified entries only. An entry is verified when source, verified_on and verified_by
    are filled (a third party also needs an `expires` date on or after today)."""
    today = today or utc_now().date()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
    raw = raw or {}
    ok = lambda e: all(str(e.get(k) or "").strip() for k in ("source", "verified_on", "verified_by"))
    official = [dict(e, n=i) for i, e in enumerate(raw.get("official") or []) if ok(e) and e.get("domain")]
    third = []
    for i, e in enumerate(raw.get("third_party") or []):
        exp = str(e.get("expires") or "")
        if ok(e) and e.get("third_party_domain") and exp and date.fromisoformat(exp) >= today:
            third.append(dict(e, n=i))
    return {"official": official, "third_party": third}


def relation_of(host: str, url: str, rel: dict) -> tuple[str, dict | None]:
    """The verified third-party entry of a page: its domain, and its scope (a glob on host + path)."""
    host = host.lower()
    hp = host + "/" + url.split("://", 1)[-1].split("/", 1)[1] if "://" in url and "/" in url.split("://", 1)[1] \
        else host + "/"
    for e in rel["third_party"]:
        d = str(e["third_party_domain"]).lower()
        if host == d or host.endswith("." + d):
            scope = str(e.get("scope") or "").strip()
            if not scope or fnmatch(hp, scope) or fnmatch(host, scope):
                return f"verified:{e['n']}", e
    return "unknown", None


# --- The plan ---

def brand_plan(pack, rel: dict) -> list[tuple[str, str, str, str]]:
    """(stream, brand, kind, query without the date) of the three streams."""
    from trawler.sources.urlscan import quote
    langs = " OR ".join(f"page.language:{lang}" for lang in pack.languages)
    out = []
    for b in pack.watchlist.brands:
        not_own = f" AND NOT page.apexDomain:({' OR '.join(b.domains)})" if b.domains else ""
        national = b.scope != "international"
        phrases = pack.title_phrases.get(b.id, [])
        tokens = [t for t in dict.fromkeys((*b.long_tokens, *b.short_tokens)) if len(t) >= 4 and t.isalnum()]
        parts = (("title", "page.title", [quote(p) for p in phrases], [national and len(p) > 3 for p in phrases]),
                 ("host", "page.domain", [f"*{t}*" for t in tokens], [national and t in b.long_tokens for t in tokens]))
        for kind, field, terms, free in parts:
            for any_language in (True, False):
                chosen = [t for t, f in zip(terms, free) if f == any_language]
                if chosen:
                    q = f"{field}:({' OR '.join(chosen)})" + ("" if any_language else f" AND ({langs})")
                    out.append(("r1", b.id, kind, q + not_own))
        if b.domains:
            out.append(("r3", b.id, "resource",
                        f"domain:({' OR '.join(b.domains)}) AND ({langs}){not_own}"))
    for e in rel["official"]:
        out.append(("r2", str(e.get("brand") or ""), "official", f"page.apexDomain:({e['domain']})"))
    return out


def ensure_plan(db: sqlite3.Connection, pack, rel: dict, start: str = PLAN_START, end: str = HOLDOUT_START) -> int:
    """Add the queries that are not in the plan yet (a restart keeps the plan). The end is never
    after the holdout start."""
    end = min(end, HOLDOUT_START)
    have = {(r[0], r[1]) for r in db.execute("SELECT stream, query FROM research_plan")}
    add = [(s, b, k, q, start, end) for s, b, k, q in brand_plan(pack, rel) if (s, q) not in have]
    db.executemany("INSERT INTO research_plan (stream, brand, kind, query, start_at, end_at) VALUES (?, ?, ?, ?, ?, ?)",
                   add)
    db.commit()
    return len(add)


# --- The cost cap ---

def cap_of(db: sqlite3.Connection, asked: float | None, raise_cap: bool = False) -> float:
    """The cap saved in the store. A first run saves `asked` (or the default). A later run can lower it;
    only raise_cap raises it."""
    row = db.execute("SELECT value FROM research_meta WHERE key = 'cap_usd'").fetchone()
    if row is None:
        cap = DEFAULT_CAP_USD if asked is None else asked
    else:
        cap = float(row[0])
        if asked is not None and (asked < cap or raise_cap):
            cap = asked
        elif asked is not None and asked > cap:
            log.warning("the saved cap is %.2f USD; use --raise-cap to raise it to %.2f", cap, asked)
    db.execute("INSERT OR REPLACE INTO research_meta (key, value) VALUES ('cap_usd', ?)", (str(cap),))
    db.commit()
    return cap


def spent(db: sqlite3.Connection) -> float:
    return float(db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM verdicts").fetchone()[0])


def reserved(db: sqlite3.Connection) -> float:
    """The reserve of the open jobs: a first-layer job can still go to the second layer."""
    r = 0.0
    for level, n in db.execute("SELECT level, COUNT(*) FROM jobs WHERE done IS NULL GROUP BY level"):
        r += n * (RESERVE_PAGE if level == 1 else RESERVE_LAYER.get(level, RESERVE_LAYER[2]))
    return r


def room(db: sqlite3.Connection, cap: float) -> int:
    """How many more pages can go to the LLM."""
    left = cap - spent(db) - reserved(db)
    return max(0, math.floor(left / RESERVE_PAGE + 1e-9))


def capped_stage(db: sqlite3.Connection, ctx, cap: float):
    """The LLM stage of the pipeline with the total cap and with every brand-sign page sent to
    the second layer (COLLECTION-PLAN.md)."""
    from trawler.stages.llm import LLMStage, _store_verdict, retry, result_to_json

    class CappedStage(LLMStage):
        def queue(self, since: str, limit: int) -> int:
            n = room(self.db, cap)
            if n <= 0:
                log.warning("research cap: %.2f USD spent, %.2f USD reserved, cap %.2f USD; no new pages",
                            spent(self.db), reserved(self.db), cap)
                return 0
            return super().queue(since, min(limit, n))

        def apply(self, job: dict, level: int, res) -> None:
            if level == 1 and len(self.ctx.layers) > 1 and not retry(res) and not res.error and \
                    BRAND_SIGNS & set((job.get("filter_reason") or "").split(",")):
                self.stats["cost_usd"] += _store_verdict(self.db, job["hostname"], 1, self.ctx.layers[0], res)
                self.stats["deeper"] += 1
                self.db.execute("UPDATE jobs SET level = 2, sample = ?, first_json = ?, batch_id = NULL WHERE id = ?",
                                (job["sample"] or "brand_sign", json.dumps([[1, result_to_json(res)]]), job["id"]))
                return
            super().apply(job, level, res)

    st = CappedStage(db, ctx, budget_usd=cap)
    st.spent = lambda: spent(db)          # the total of the research store, not only today
    return st


# --- Dedup ---

def build_exclude(stores: list[Path], out: Path) -> dict:
    """SHA-256 of hostnames, registered domains and kit titles (scam and casino labels) of all
    pages before the holdout start in the given stores. The holdout stays sealed: no page at or
    after HOLDOUT_START is read."""
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title
    hosts, domains, titles = set(), set(), set()
    for s in stores:
        db = sqlite3.connect(f"file:{s.as_posix()}?mode=ro", uri=True)
        cols = {r[1] for r in db.execute("PRAGMA table_info(sites)")}
        reg = "registered_domain" if "registered_domain" in cols else "hostname"
        has_labels = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'labels'").fetchone()
        cat = "COALESCE(l.category, s.category)" if has_labels else ("s.category" if "category" in cols else "NULL")
        join = "LEFT JOIN labels l USING (hostname)" if has_labels else ""
        for host, rd, title, cat, fs in db.execute(
                f"SELECT s.hostname, s.{reg}, s.title, {cat}, s.first_scan FROM sites s {join}"):
            if not before_holdout(fs):
                continue
            hosts.add(sha(host.lower()))
            domains.add(sha((rd or host).lower()))
            t = kit_title(title)
            if cat and cat not in ("benign", "legit", "unsure") and len(t) >= KIT_TITLE_MIN:
                titles.add(sha(t))
        db.close()
    res = {"made": utc_now().strftime(FMT), "stores": [p.name for p in stores], "before": HOLDOUT_START,
           "hosts": sorted(hosts), "domains": sorted(domains), "titles": sorted(titles)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as h:
        json.dump(res, h)
    return {k: len(v) if isinstance(v, list) else v for k, v in res.items()}


def load_exclude(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as h:
        d = json.load(h)
    return {k: set(d[k]) for k in ("hosts", "domains", "titles")}


def classify_new(db: sqlite3.Connection, matcher, excl: dict) -> dict:
    """Give each new research page its registered domain, kit title and dedup result. A known
    page gets the state 'known' and never goes to the filter or the LLM."""
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title
    from trawler.store import now
    stats = {"known_host": 0, "known_domain": 0, "known_title": 0, "new": 0}
    # A host that more than one stream found: r2 (official) first, then r1, then r3.
    rows = db.execute("SELECT s.hostname, s.title, h.stream, h.brand FROM sites s JOIN research_hits h USING (hostname) "
                      "WHERE s.hostname NOT IN (SELECT hostname FROM research_pages) "
                      "ORDER BY s.hostname, CASE h.stream WHEN 'r2' THEN 0 WHEN 'r1' THEN 1 ELSE 2 END, h.plan_id"
                      ).fetchall()
    first: dict[str, tuple] = {}
    for host, title, stream, brand in rows:
        first.setdefault(host, (title, stream, brand))
    for host, (title, stream, brand) in first.items():
        m = matcher.match(host)
        rd = (m.registered_domain or host).lower()
        kt = kit_title(title)
        dedup = ""
        if stream != "r2":                    # controls share the official domain: no domain dedup
            if sha(host.lower()) in excl["hosts"]:
                dedup = "known_host"
            elif sha(rd) in excl["domains"]:
                dedup = "known_domain"
            elif len(kt) >= KIT_TITLE_MIN and sha(kt) in excl["titles"]:
                dedup = "known_title"
        stats[dedup or "new"] += 1
        db.execute("INSERT INTO research_pages (hostname, stream, brand, registered_domain, kit_title, dedup, at) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)", (host, stream, brand, rd, kt, dedup, now()))
        if dedup:
            db.execute("UPDATE sites SET state = 'known', filter_reason = ?, updated_at = ? WHERE hostname = ? "
                       "AND state = 'new'", (dedup, now(), host))
    db.commit()
    return stats


def hold_groups(db: sqlite3.Connection) -> dict:
    """Of the pending pages: at most PER_DOMAIN of one registered domain, PER_TITLE of one kit
    title and STREAM_CAP of one stream go to the LLM (counted with the pages already sent)."""
    from trawler.classifier.dataset import KIT_TITLE_MIN
    from trawler.store import now
    sent = "s.state NOT IN ('new', 'pending', 'known', 'held', 'filtered')"
    count = lambda col: dict(db.execute(f"SELECT p.{col}, COUNT(*) FROM research_pages p JOIN sites s USING (hostname) "
                                        f"WHERE {sent} GROUP BY 1").fetchall())
    by_dom, by_title, by_stream = count("registered_domain"), count("kit_title"), count("stream")
    held = {"held_domain": 0, "held_title": 0, "held_stream": 0}
    for host, stream, rd, kt in db.execute(
            "SELECT p.hostname, p.stream, p.registered_domain, p.kit_title FROM research_pages p JOIN sites s "
            "USING (hostname) WHERE s.state = 'pending' ORDER BY s.first_scan").fetchall():
        why = ""
        if by_stream.get(stream, 0) >= STREAM_CAP[stream]:
            why = "held_stream"
        elif by_dom.get(rd, 0) >= PER_DOMAIN:
            why = "held_domain"
        elif len(kt) >= KIT_TITLE_MIN and by_title.get(kt, 0) >= PER_TITLE:
            why = "held_title"
        if why:
            held[why] += 1
            db.execute("UPDATE sites SET state = 'held', updated_at = ? WHERE hostname = ?", (now(), host))
            db.execute("UPDATE research_pages SET dedup = ? WHERE hostname = ?", (why, host))
            continue
        by_stream[stream] = by_stream.get(stream, 0) + 1
        by_dom[rd] = by_dom.get(rd, 0) + 1
        if len(kt) >= KIT_TITLE_MIN:
            by_title[kt] = by_title.get(kt, 0) + 1
    db.commit()
    return held


def mark_eligible(db: sqlite3.Connection) -> None:
    """production_eligible: the production filter passed the page (state pending or later)."""
    db.execute("UPDATE research_pages SET production_eligible = CASE WHEN (SELECT s.state FROM sites s "
               "WHERE s.hostname = research_pages.hostname) IN ('filtered', 'known', 'new', 'control', 'control_no_form') "
               "THEN 0 ELSE 1 END WHERE dedup = '' OR dedup LIKE 'held%'")
    db.commit()


def relate(db: sqlite3.Connection, rel: dict) -> None:
    for host, url in db.execute("SELECT p.hostname, s.url FROM research_pages p JOIN sites s USING (hostname) "
                                "WHERE p.stream = 'r3'").fetchall():
        db.execute("UPDATE research_pages SET relation = ? WHERE hostname = ?",
                   (relation_of(host, url or "", rel)[0], host))
    db.commit()


# --- Stream 2: the official controls ---

def run_controls(db: sqlite3.Connection, pack, rel: dict, snapshot_of) -> dict:
    """The new r2 pages: on a verified official domain, with a password or card field (login,
    payment). These get the label legit from the verified domain, with no LLM."""
    from trawler import evidence as evidence_mod, store
    from trawler.stages.filter import CARD_FIELD
    from trawler.store import now
    stats = {"login": 0, "payment": 0, "no_form": 0, "not_official": 0, "brand_cap": 0, "no_evidence": 0}
    official = {str(e["domain"]).lower(): e for e in rel["official"]}
    per_brand = dict(db.execute("SELECT brand, COUNT(*) FROM research_pages WHERE control IN ('login', 'payment') "
                                "GROUP BY 1").fetchall())
    rows = [dict(r) for r in db.execute(
        "SELECT s.*, p.brand AS rbrand, p.registered_domain AS rd FROM sites s JOIN research_pages p USING (hostname) "
        "WHERE p.stream = 'r2' AND s.state = 'new'")]
    for row in rows:
        host = row["hostname"]
        e = next((v for d, v in official.items() if host == d or host.endswith("." + d)), None)
        if e is None or str(e.get("brand") or "") != row["rbrand"]:
            kind = "not_official"
        elif per_brand.get(row["rbrand"], 0) >= CONTROLS_PER_BRAND:
            kind = "brand_cap"
        else:
            snap = snapshot_of(row)
            if snap is None or not snap.html:
                kind = "no_evidence"
            else:
                ev = evidence_mod.build(row, row["rd"], False, snap.html)
                kind = ("payment" if any(CARD_FIELD.search(i) for i in ev.inputs) else
                        "login" if any(i.startswith("password") for i in ev.inputs) else "no_form")
                if kind != "no_form":
                    store.save_snapshot(db, host, snap)
                    per_brand[row["rbrand"]] = per_brand.get(row["rbrand"], 0) + 1
                    db.execute("INSERT OR REPLACE INTO labels (uuid, hostname, category, confidence, brand, source, "
                               "sample, filter_reason, labelled_at) VALUES (?, ?, 'benign', 'high', ?, "
                               "'official_domain', 'control', ?, ?)",
                               (row["uuid"] or host, host, row["rbrand"], f"official:{e['n']}", now()))
        stats[kind] += 1
        state = "control" if kind in ("login", "payment") else "control_no_form"
        db.execute("UPDATE sites SET state = ?, filter_reason = ?, updated_at = ? WHERE hostname = ?",
                   (state, kind, now(), host))
        db.execute("UPDATE research_pages SET control = ?, relation = ? WHERE hostname = ?",
                   (kind, f"official:{e['n']}" if e else "", host))
    db.commit()
    return stats


# --- Discovery ---

def discover(db: sqlite3.Connection, source, key: str | None, budget: int, max_queries: int = 40) -> dict:
    """Search the next open queries of the plan. A query with more than SPLIT_LIMIT results is cut
    into two date halves (r2: no split, the first results are enough). Results at or after the
    holdout start are dropped."""
    from trawler.sources.urlscan import PAUSE_S, search
    from trawler.stages.discover import upsert
    from trawler.store import now
    st = {"queries": 0, "searches": 0, "found": 0, "new": 0, "holdout_dropped": 0, "stopped": ""}
    oldest = (utc_now() - timedelta(days=HISTORY_DAYS)).strftime(FMT)
    for row in db.execute("SELECT * FROM research_plan WHERE done IS NULL ORDER BY id").fetchall():
        if st["queries"] >= max_queries:
            break
        start, end = max(row["start_at"], oldest), min(row["end_at"], HOLDOUT_START)
        if end <= start:
            db.execute("UPDATE research_plan SET done = ?, note = 'expired' WHERE id = ?", (now(), row["id"]))
            db.commit()
            continue
        if budget - st["searches"] < 6:
            st["stopped"] = "search budget"
            break
        q = f"{row['query']} AND {search_dates(start, end)}"
        r = search(q, key, size=1)
        time.sleep(PAUSE_S)
        st["searches"] += 1
        if r["status"] != 200:
            st["stopped"] = f"HTTP {r['status']}"
            log.warning("count search failed (HTTP %s); plan row %d stays open", r["status"], row["id"])
            break
        total = r["body"].get("total") or 0
        t0, t1 = (datetime.strptime(x, FMT) for x in (start, end))
        if total >= SPLIT_LIMIT and row["stream"] != "r2" and t1 - t0 > timedelta(hours=1):
            mid = (t0 + (t1 - t0) / 2).replace(minute=0, second=0)
            mid = (mid if mid > t0 else t0 + timedelta(hours=1)).strftime(FMT)
            db.executemany("INSERT INTO research_plan (stream, brand, kind, query, start_at, end_at) "
                           "VALUES (?, ?, ?, ?, ?, ?)",
                           [(row["stream"], row["brand"], row["kind"], row["query"], start, mid),
                            (row["stream"], row["brand"], row["kind"], row["query"], mid, end)])
            db.execute("UPDATE research_plan SET done = ?, total = ?, searches = 1, note = 'split' WHERE id = ?",
                       (now(), total, row["id"]))
            db.commit()
            continue
        d = source.run_query(q, f"{row['stream']}_{row['kind']}", budget - st["searches"]) if total else None
        cands = d.candidates if d else []
        keep = [c for c in cands if before_holdout(c.seen_at)]
        st["holdout_dropped"] += len(cands) - len(keep)
        new = sum(upsert(db, c) for c in keep)
        db.executemany("INSERT OR IGNORE INTO research_hits (hostname, plan_id, stream, brand) VALUES (?, ?, ?, ?)",
                       [(c.hostname.lower().strip("."), row["id"], row["stream"], row["brand"]) for c in keep])
        done_ok = d is None or d.complete
        note = "" if done_ok else (d.note or "incomplete")
        db.execute("UPDATE research_plan SET done = ?, total = ?, searches = ?, found = ?, new_sites = ?, note = ? "
                   "WHERE id = ?", (now() if done_ok else None, total, 1 + (d.searches if d else 0), len(keep), new,
                                    note, row["id"]))
        db.commit()
        st["queries"] += 1
        st["searches"] += d.searches if d else 0
        st["found"] += len(keep)
        st["new"] += new
        if not done_ok:
            st["stopped"] = note
            break
    return st


# --- Commands ---

def open_pipeline(args):
    from trawler import config, paths
    from trawler.pipeline import Pipeline
    cfg = config.load(args.config)
    if cfg.classifier.mode == "active" or cfg.kits.mode == "active":
        sys.exit("the research config must not use an active classifier or kit memory")
    if "research" not in Path(cfg.data_dir).name:
        sys.exit(f"refused: data_dir {cfg.data_dir!r} is not a research folder (its name must contain 'research')")
    if getattr(args, "discover_only", False):
        from trawler.stages.llm import LLMContext
        p = Pipeline(cfg, ctx=LLMContext(layers=[]))   # no LLM layer exists: nothing can be paid
    else:
        p = Pipeline(cfg)
    p.db.executescript(SCHEMA)
    _ = paths
    return cfg, p


def one_cycle(p, cfg, args, rel: dict, excl: dict) -> dict:
    from trawler.pipeline import LOCK_FILE, take_lock
    from trawler.stages.filter import run_filter
    from trawler.stages.funnel import Funnel, run_funnel
    from trawler import paths
    lock = paths.data(LOCK_FILE)
    if not take_lock(lock):
        return {"skipped": "another cycle runs"}
    try:
        db = p.db
        cap = cap_of(db, args.cap, args.raise_cap)
        ensure_plan(db, p.pack, rel)
        rid = p._start_run()
        d = discover(db, p.source, cfg.key("source"), p.budget())
        out = {"discover": d, "dedup": classify_new(db, p.filter.matcher, excl)}
        if not args.discover_only:
            out["controls"] = run_controls(db, p.pack, rel, p.snapshot_of)
            out["filter"] = run_filter(db, p.pack, p.snapshot_of, cfg.filter.old_days, cfg.filter.use_tranco, 0.0)
            out["funnel"] = run_funnel(db, Funnel(db, p.pack, cfg, p.filter))
            mark_eligible(db)
            relate(db, rel)
            out["held"] = hold_groups(db)
            if not args.no_llm:
                since = (utc_now() - timedelta(hours=6)).strftime(FMT)
                out["label"] = capped_stage(db, p.ctx, cap).run(since)
        out["cap_usd"], out["spent_usd"], out["reserved_usd"] = cap, round(spent(db), 4), round(reserved(db), 4)
        p._end_run(rid, d["searches"], d["found"], d["new"], out, note="research")
        return out
    finally:
        lock.unlink(missing_ok=True)


def finished(db: sqlite3.Connection, no_llm: bool) -> bool:
    open_plan = db.execute("SELECT COUNT(*) FROM research_plan WHERE done IS NULL").fetchone()[0]
    waiting = db.execute("SELECT COUNT(*) FROM sites WHERE state IN ('new', 'pending', 'labelling')").fetchone()[0]
    jobs = db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0]
    return open_plan == 0 and (no_llm or (waiting == 0 and jobs == 0))


def cmd_run(args) -> None:
    cfg, p = open_pipeline(args)
    rel = relationships(Path(args.relationships))
    excl = load_exclude(Path(args.exclude))
    while True:
        out = one_cycle(p, cfg, args, rel, excl)
        log.info("research cycle: %s", json.dumps(out, default=str)[:2000])
        if not args.loop or finished(p.db, args.no_llm or args.discover_only):
            break
        cap = cap_of(p.db, None)
        stuck = room(p.db, cap) == 0 and not p.db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0]
        if stuck:
            log.warning("research cap reached and no open job: stop")
            break
        time.sleep(max(60, cfg.source.every_minutes * 60))
    status(p.db)


def status(db: sqlite3.Connection) -> dict:
    """Counts for each stream; no hostnames."""
    db.row_factory = sqlite3.Row
    cap = db.execute("SELECT value FROM research_meta WHERE key = 'cap_usd'").fetchone()
    res = {"cap_usd": float(cap[0]) if cap else None, "spent_usd": round(spent(db), 4),
           "reserved_usd": round(reserved(db), 4),
           "open_jobs": db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0],
           "searches": db.execute("SELECT COALESCE(SUM(searches), 0) FROM runs").fetchone()[0], "streams": {}}
    for s in STREAMS:
        plan = db.execute("SELECT COUNT(*), SUM(done IS NOT NULL), SUM(note = 'split'), SUM(note = 'expired'), "
                          "COALESCE(SUM(found), 0) FROM research_plan WHERE stream = ?", (s,)).fetchone()
        pages = db.execute("SELECT COUNT(*), SUM(dedup = ''), SUM(dedup LIKE 'known%'), SUM(dedup LIKE 'held%'), "
                           "COUNT(DISTINCT CASE WHEN dedup = '' THEN registered_domain END), "
                           "COUNT(DISTINCT CASE WHEN dedup = '' AND length(kit_title) >= 8 THEN kit_title END), "
                           "SUM(production_eligible = 1 AND dedup = '') FROM research_pages WHERE stream = ?",
                           (s,)).fetchone()
        states = dict(db.execute("SELECT s.state, COUNT(*) FROM research_pages p JOIN sites s USING (hostname) "
                                 "WHERE p.stream = ? GROUP BY 1", (s,)).fetchall())
        cats = dict(db.execute("SELECT l.category, COUNT(*) FROM research_pages p JOIN labels l USING (hostname) "
                               "WHERE p.stream = ? GROUP BY 1", (s,)).fetchall())
        extra = {}
        if s == "r2":
            extra["controls"] = dict(db.execute("SELECT control, COUNT(*) FROM research_pages WHERE stream = 'r2' "
                                                "GROUP BY 1").fetchall())
        if s == "r3":
            extra["relation"] = dict(db.execute(
                "SELECT CASE WHEN relation LIKE 'verified%' THEN 'verified' ELSE COALESCE(relation, '') END, COUNT(*) "
                "FROM research_pages WHERE stream = 'r3' AND dedup = '' GROUP BY 1").fetchall())
        res["streams"][s] = {
            "name": STREAM_NAMES[s], "queries": plan[0], "queries_done": plan[1] or 0, "splits": plan[2] or 0,
            "expired": plan[3] or 0, "results": plan[4], "hosts": pages[0], "new_hosts": pages[1] or 0,
            "known": pages[2] or 0, "held": pages[3] or 0, "new_registered_domains": pages[4],
            "new_kit_titles": pages[5], "production_eligible_new": pages[6] or 0, "states": states,
            "labels": cats, **extra}
    print(json.dumps(res, indent=1))
    return res


def open_store(args):
    """The research store and the pack, with no source and no LLM (no key needed)."""
    from trawler import config, paths, store
    from trawler.pack import load as load_pack
    from trawler.pipeline import STORE_FILE
    cfg = config.load(args.config)
    if "research" not in Path(cfg.data_dir).name:
        sys.exit(f"refused: data_dir {cfg.data_dir!r} is not a research folder (its name must contain 'research')")
    paths.set_data(cfg.data_dir)
    db = store.connect(paths.data(STORE_FILE))
    db.executescript(SCHEMA)
    return cfg, db, load_pack(cfg.pack)


def cmd_status(args) -> None:
    _, db, _ = open_store(args)
    status(db)


def cmd_plan(args) -> None:
    _, db, pack = open_store(args)
    rel = relationships(Path(args.relationships))
    cap = cap_of(db, args.cap, args.raise_cap)
    n = ensure_plan(db, pack, rel)
    by = dict(db.execute("SELECT stream, COUNT(*) FROM research_plan GROUP BY 1").fetchall())
    print(json.dumps({"added": n, "queries": by, "cap_usd": cap, "verified_official": len(rel["official"]),
                      "verified_third_party": len(rel["third_party"]), "start": PLAN_START, "end": HOLDOUT_START}))
    if args.show:
        for s, b, k, q in brand_plan(pack, rel):
            print(s, b, k, q)


def counts(db: sqlite3.Connection) -> dict:
    """The Step A counts (search only): raw hits and unique candidates after dedup, by stream, brand
    and query type; distinct domains; concentration; open, failed and split queries. No hostnames."""
    qt = "p.kind || CASE WHEN p.query LIKE '%page.language%' THEN '+hu' ELSE '' END"
    res = {"cutoff_exclusive": HOLDOUT_START, "streams": {}}
    for s in STREAMS:
        raw = db.execute("SELECT COUNT(*), COUNT(DISTINCT hostname) FROM research_hits WHERE stream = ?", (s,)).fetchone()
        rp = db.execute("SELECT COUNT(*), SUM(dedup = ''), SUM(dedup = 'known_host'), SUM(dedup = 'known_domain'), "
                        "SUM(dedup = 'known_title'), COUNT(DISTINCT CASE WHEN dedup = '' THEN registered_domain END), "
                        "COUNT(DISTINCT CASE WHEN dedup = '' AND length(kit_title) >= 8 THEN kit_title END) "
                        "FROM research_pages WHERE stream = ?", (s,)).fetchone()
        by_brand = [dict(zip(("brand", "raw_hits", "candidate_hosts", "new_hosts", "new_domains"), r)) for r in db.execute(
            "SELECT h.brand, COUNT(*), COUNT(DISTINCT h.hostname), "
            "(SELECT COUNT(*) FROM research_pages r WHERE r.stream = ? AND r.brand = h.brand AND r.dedup = ''), "
            "(SELECT COUNT(DISTINCT registered_domain) FROM research_pages r WHERE r.stream = ? AND r.brand = h.brand "
            "AND r.dedup = '') FROM research_hits h WHERE h.stream = ? GROUP BY h.brand ORDER BY 4 DESC, 2 DESC",
            (s, s, s))]
        by_type = [dict(zip(("query_type", "queries", "raw_hits", "new_hosts"), r)) for r in db.execute(
            f"SELECT {qt}, COUNT(DISTINCT p.query), COALESCE(SUM(p.found), 0), "
            f"(SELECT COUNT(*) FROM research_pages r JOIN research_hits h USING (hostname) JOIN research_plan q "
            f"ON q.id = h.plan_id WHERE r.stream = ? AND r.dedup = '' AND h.stream = ? "
            f"AND q.kind || CASE WHEN q.query LIKE '%page.language%' THEN '+hu' ELSE '' END = {qt}) "
            f"FROM research_plan p WHERE p.stream = ? GROUP BY 1", (s, s, s))]
        new = rp[1] or 0
        top = by_brand[0]["new_hosts"] if by_brand else 0
        plan = db.execute("SELECT COUNT(DISTINCT query), SUM(done IS NULL), SUM(note = 'split'), SUM(note = 'expired'), "
                          "SUM(note NOT IN ('', 'split', 'expired') AND note IS NOT NULL), "
                          "SUM(note = '' AND total >= 500) FROM research_plan WHERE stream = ?", (s,)).fetchone()
        res["streams"][s] = {
            "name": STREAM_NAMES[s], "queries": plan[0], "rows_open": plan[1] or 0, "rows_split": plan[2] or 0,
            "rows_expired": plan[3] or 0, "rows_failed_or_incomplete": plan[4] or 0,
            "raw_hits": raw[0], "distinct_hosts_found": raw[1], "hosts_assigned_to_stream": rp[0],
            "known_host": rp[2] or 0, "known_domain": rp[3] or 0, "known_title": rp[4] or 0,
            "unique_new_candidates": new, "new_registered_domains": rp[5], "new_kit_titles": rp[6],
            "largest_brand_share_of_new": round(top / new, 3) if new else None,
            "by_brand": by_brand, "by_query_type": by_type}
    res["failed_rows"] = [dict(zip(("stream", "brand", "kind", "note"), r)) for r in db.execute(
        "SELECT stream, brand, kind, note FROM research_plan WHERE note NOT IN ('', 'split', 'expired') "
        "OR (done IS NULL AND searches > 0)")]
    return res


def cmd_counts(args) -> None:
    _, db, _ = open_store(args)
    out = counts(db)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def cmd_exclude(args) -> None:
    print(json.dumps(build_exclude([Path(s) for s in args.store], Path(args.out))))


SCAM_RAW = ("phishing", "lookalike", "other_scam")


def page_kind(stream: str, filter_reason: str, control: str | None) -> str:
    """login / payment from the fields that the filter saw on the fetched page (or the control check);
    asset_only = an r3 page with no password or card field (it only loads a resource of the brand or
    provider); no_fields = r1 page with neither; not_fetched = the filter removed it before a fetch."""
    if control in ("login", "payment"):
        return control
    signs = set((filter_reason or "").split(","))
    if "card_field" in signs:
        return "payment"
    if "password_field" in signs:
        return "login"
    if filter_reason == "legitimate":
        return "not_fetched"
    return "asset_only" if stream == "r3" else "no_fields"


def flow_matches(record: dict, kind: str) -> bool:
    flow = str(record.get("flow") or "").lower()
    if "tracking" in flow:
        return True
    if "payment" in flow:
        return kind == "payment"
    if "login" in flow:
        return kind == "login"
    return False


def form_targets(store: Path, uuid: str, host: str, provider_domains: list[str]) -> dict:
    """Where the forms of a saved page post: to a known provider or official domain, to another
    host, or to the same site. Also the password field names (a sign of the shop engine)."""
    import re
    from trawler.classifier import dataset
    html = dataset.load_snapshot(store, uuid).html or ""
    actions = re.findall(r'<form[^>]*action=["\']([^"\']*)', html, re.I)
    prov = [a for a in actions if any(d in a.lower() for d in provider_domains)]
    other = [a for a in actions if a.lower().startswith("http") and host not in a.lower() and a not in prov]
    names = re.findall(r'<input[^>]*type=["\']password["\'][^>]*name=["\']([^"\']*)', html, re.I)
    names += re.findall(r'<input[^>]*name=["\']([^"\']*)["\'][^>]*type=["\']password', html, re.I)
    return {"to_provider": bool(prov), "to_other_host": bool(other), "password_names": sorted(set(names))}


def report(store: Path, rel: dict) -> dict:
    """Aggregates of a copied research store after Step B (Dev Box). No hostnames."""
    from collections import Counter
    from trawler.classifier.dataset import assign_groups, load
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    late = db.execute("SELECT COUNT(*) FROM sites WHERE substr(first_scan, 1, 19) >= '2026-12-08T00:00:00'").fetchone()[0]
    if late:
        sys.exit(f"the store has {late} scans at or after {HOLDOUT_START}: stop (holdout)")
    meta = {r["hostname"]: dict(r) for r in db.execute(
        "SELECT p.*, s.state, s.filter_reason, s.url, s.first_scan FROM research_pages p JOIN sites s USING (hostname)")}
    lab = {r["hostname"]: dict(r) for r in db.execute("SELECT * FROM labels")}
    pages = [x for x in load([store], with_content=False) if x.hostname in meta and before_holdout(x.site.get("first_scan"))]
    assign_groups(pages)
    group = {x.hostname: x.group for x in pages}
    uuid = {x.hostname: x.uuid for x in pages}
    provider_domains = sorted({str(e.get("domain", "")).lower() for k in ("official", "third_party") for e in rel.get(k, [])
                               if e.get("domain")} | {"barion.com", "simplepay.hu", "otpmobil", "cib.hu", "paypal.com",
                                                     "stripe.com", "revolut.com"})
    label = {x.hostname: x.label for x in pages}
    raw = {x.hostname: x.raw_category for x in pages}
    out = {"cutoff_exclusive": HOLDOUT_START, "streams": {}}
    for s in STREAMS:
        m = {h: v for h, v in meta.items() if v["stream"] == s}
        new = {h: v for h, v in m.items() if v["dedup"] == ""}
        kinds = {h: page_kind(s, v["filter_reason"], v["control"]) for h, v in new.items()}
        by_brand = Counter(v["brand"] for v in new.values())
        st = {"new_candidates": len(new), "states": dict(Counter(v["state"] for v in new.values())),
              "page_kind": dict(Counter(kinds.values())),
              "largest_brand_share_of_new": round(by_brand.most_common(1)[0][1] / len(new), 3) if new else None,
              "brands_with_new": len(by_brand)}
        labelled = [h for h in new if h in lab]
        st["labels"] = dict(Counter(f"{lab[h]['category']}" for h in labelled))
        st["label_provenance"] = dict(Counter(f"{lab[h]['source']}/{lab[h]['sample'] or 'none'}" for h in labelled))
        sus = [h for h in labelled if raw.get(h) in SCAM_RAW]
        st["suspected_campaigns"] = {
            "pages": len(sus), "registered_domains": len({new[h]["registered_domain"] for h in sus}),
            "campaigns": len({group[h] for h in sus if h in group}),
            "by_type": {t: len({group[h] for h in sus if raw.get(h) == t and h in group}) for t in SCAM_RAW},
            "sonnet_confidence": dict(Counter(lab[h]["sonnet_confidence"] or "none" for h in sus))}
        if s == "r2":
            ctl = [h for h in new if kinds[h] in ("login", "payment")]
            st["official_controls"] = {"pages": len(ctl), "registered_domains": len({new[h]["registered_domain"] for h in ctl}),
                                       "by_kind": dict(Counter(kinds[h] for h in ctl)),
                                       "production_eligible": 0,
                                       "note": "on verified official domains; label legit from the record, no LLM"}
        else:
            leg = [h for h in labelled if label.get(h) == "legit" and new[h]["production_eligible"] == 1]
            lp = [h for h in leg if kinds[h] in ("login", "payment")]
            st["production_eligible_legit"] = {
                "pages": len(leg), "registered_domains": len({new[h]["registered_domain"] for h in leg}),
                "login_or_payment_pages": len(lp),
                "login_or_payment_domains": len({new[h]["registered_domain"] for h in lp}),
                "by_kind": dict(Counter(kinds[h] for h in leg)),
                "largest_brand_share_login_or_payment": (round(Counter(new[h]["brand"] for h in lp).most_common(1)[0][1]
                                                               / len(lp), 3) if lp else None)}
            ft = {h: form_targets(store, uuid[h], h, provider_domains) for h in lp if h in uuid}
            engine = Counter(n for v in ft.values() for n in v["password_names"])
            st["production_eligible_legit"]["login_or_payment_form_target"] = {
                "provider_flow (form posts to a provider or official domain)": sum(v["to_provider"] for v in ft.values()),
                "other host": sum(v["to_other_host"] and not v["to_provider"] for v in ft.values()),
                "own site (the shop's own account login or checkout)": sum(not v["to_provider"] and not v["to_other_host"]
                                                                           for v in ft.values()),
                "largest_shared_password_field_name_share": (round(engine.most_common(1)[0][1] / len(ft), 3)
                                                             if engine and ft else None)}
            if s == "r3":
                sup = Counter()
                for h, v in new.items():
                    r, e = relation_of(h, v["url"] or "", rel)
                    if e is None:
                        sup["unknown"] += 1
                    elif flow_matches(e, kinds[h]):
                        sup["supported (domain, scope and flow)"] += 1
                    else:
                        sup["domain only, flow not shown on the page"] += 1
                st["relationship"] = dict(sup)
        out["streams"][s] = st
    cost = [dict(r) for r in db.execute("SELECT model, COUNT(*) n, ROUND(SUM(cost_usd), 4) usd FROM verdicts GROUP BY model")]
    cap = db.execute("SELECT value FROM research_meta WHERE key = 'cap_usd'").fetchone()
    out["cost"] = {"by_model": cost, "total_usd": round(spent(db), 4), "cap_usd": float(cap[0]) if cap else None,
                   "open_jobs": db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0],
                   "llm_errors": db.execute("SELECT COUNT(*) FROM verdicts WHERE COALESCE(error, '') != ''").fetchone()[0]}
    out["relationships_verified"] = {k: len(v) for k, v in rel.items()}
    return out


def cmd_report(args) -> None:
    out = report(Path(args.store), relationships(Path(args.relationships)))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="research/bert/pi/trawler-research.yaml")
    ap.add_argument("--relationships", default="research/bert/relationships.yaml")
    ap.add_argument("--exclude", default="data-research/exclude.json.gz")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exclude")
    e.add_argument("--store", action="append", required=True)
    e.add_argument("--out", required=True)
    for name in ("plan", "run"):
        x = sub.add_parser(name)
        x.add_argument("--cap", type=float, help=f"total LLM cost cap, USD (first run: default {DEFAULT_CAP_USD})")
        x.add_argument("--raise-cap", action="store_true")
        if name == "plan":
            x.add_argument("--show", action="store_true", help="print the queries")
        else:
            x.add_argument("--loop", action="store_true")
            x.add_argument("--no-llm", action="store_true", help="stop before the LLM (no cost)")
            x.add_argument("--discover-only", action="store_true", help="search only: no page fetch, no LLM")
    sub.add_parser("status")
    cn = sub.add_parser("counts", help="Step A counts by stream, brand and query type (no hostnames)")
    cn.add_argument("--out")
    r = sub.add_parser("report")
    r.add_argument("--store", required=True)
    r.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    {"exclude": cmd_exclude, "plan": cmd_plan, "run": cmd_run, "status": cmd_status, "report": cmd_report,
     "counts": cmd_counts}[args.cmd](args)


if __name__ == "__main__":
    main()
