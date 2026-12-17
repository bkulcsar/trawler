"""The store: one SQLite file (WAL). Each step reads its input from the store and writes its
output in one transaction, so a restart continues where the last step stopped.

Tables:
  sites            one row for each hostname: the search fields, the state, the final verdict
  snapshots        the evidence of a scan: the saved page (gzip), the neutral snapshot, the screenshot
  rows             the features and kit fingerprints of a scan (small, kept)
  classifications  the hybrid result of a scan: both models, the mean, the route and its reason
  decisions        the kit memory decisions (S2)
  jobs             the LLM requests: open, sent (batch) or done
  verdicts         each LLM answer, with tokens and cost
  labels           the final LLM label of a scan (the deepest layer)
  reviews          the human corrections; the model and LLM verdicts stay unchanged
  events           the processing history of each site
  health           the state of each component (collector, filter, classifier, llm, worker)
  campaigns        groups of related harmful sites
  kit_refs         imported fingerprints of confirmed pages (kit memory references)
  runs             each cycle: counts, cost, time
  windows          the backfill: the random past time windows

Site states:
  new          found by the source, not filtered yet
  filtered     removed by the free filter: final, legitimate
  pending      passed the filter; waits for the kit memory and the hybrid (also when a model is down)
  llm_wait     the hybrid referred it; waits for the LLM (budget, credit, errors keep it here)
  llm_running  in an open LLM job
  done         it has a final verdict (final_class, final_source)

final_class: scam | gambling | legit | unsure.  final_source: filter | kit | hybrid | llm | human.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS sites (
    hostname          TEXT PRIMARY KEY,
    registered_domain TEXT,
    shared_host       INTEGER DEFAULT 0,
    source            TEXT,      -- language, title, pivot
    query             TEXT,
    first_scan        TEXT,      -- time of the first urlscan.io scan that we know
    discovered_at     TEXT,      -- time when the collector found the site
    uuid              TEXT,      -- urlscan.io scan that the evidence comes from
    url               TEXT,
    first_hop         TEXT,      -- the first hostname of a redirect chain, if different
    title             TEXT,
    language          TEXT,
    apex_age_days     TEXT,
    tls_issuer        TEXT,
    tls_valid_from    TEXT,
    ip                TEXT,
    asn               TEXT,
    country           TEXT,
    tranco_rank       TEXT,
    screenshot        TEXT,
    scans             INTEGER DEFAULT 1,
    state             TEXT DEFAULT 'new',
    filter_reason     TEXT,
    category          TEXT,      -- final category
    brand             TEXT,
    confidence        TEXT,
    shadow_publish    INTEGER,   -- 1 if the cheaper rule would publish (see verify step)
    verified_at       TEXT,
    published_at      TEXT,
    human_verdict     TEXT,      -- the category of the latest human review (store.review)
    updated_at        TEXT
);
CREATE INDEX IF NOT EXISTS sites_state ON sites(state);

CREATE TABLE IF NOT EXISTS verdicts (
    id            INTEGER PRIMARY KEY,
    hostname      TEXT,
    level         INTEGER,     -- 1 = first model, 2 = second look
    model         TEXT,
    category      TEXT,
    confidence    TEXT,
    brand         TEXT,
    asks_for      TEXT,
    reasons       TEXT,
    error         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    seconds       REAL,
    at            TEXT
);
CREATE INDEX IF NOT EXISTS verdicts_host ON verdicts(hostname);

CREATE TABLE IF NOT EXISTS checks (
    hostname   TEXT,
    stage      TEXT,           -- publish, 24h, 7d
    at         TEXT,
    virustotal TEXT,           -- malicious:N, clean, unknown, error
    gsb        INTEGER,        -- 1 if Google Safe Browsing flags it on VirusTotal
    engines    TEXT,
    PRIMARY KEY (hostname, stage)
);

CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY,
    started     TEXT,
    finished    TEXT,
    searches    INTEGER DEFAULT 0,
    found       INTEGER DEFAULT 0,
    new_sites   INTEGER DEFAULT 0,
    verified    INTEGER DEFAULT 0,
    published   INTEGER DEFAULT 0,
    cost_usd    REAL DEFAULT 0,
    note        TEXT
);

CREATE TABLE IF NOT EXISTS labels (
    uuid              TEXT PRIMARY KEY,   -- the urlscan.io scan that the evidence comes from
    hostname          TEXT,
    category          TEXT,               -- final label
    confidence        TEXT,
    brand             TEXT,
    source            TEXT,               -- the LLM layer that gave the final label (first version: haiku, sonnet)
    sample            TEXT,               -- '', sonnet_sample, filter_sample
    filter_reason     TEXT,
    haiku_category    TEXT,
    haiku_confidence  TEXT,
    sonnet_category   TEXT,
    sonnet_confidence TEXT,
    human_verdict     TEXT,               -- filled later by the review
    labelled_at       TEXT
);
CREATE INDEX IF NOT EXISTS labels_host ON labels(hostname);

CREATE TABLE IF NOT EXISTS snapshots (
    uuid        TEXT PRIMARY KEY,
    hostname    TEXT,
    saved_at    TEXT,
    dom_gz      BLOB,                     -- the saved page (gzip), NULL if urlscan.io has none
    result_gz   BLOB,                     -- the urlscan.io result JSON without response bodies (gzip)
    screenshot  TEXT                      -- path under data/labeler/shots, '' if none
);

CREATE TABLE IF NOT EXISTS jobs (
    id            INTEGER PRIMARY KEY,    -- the custom_id of the batch request is job-<id>
    uuid          TEXT,
    hostname      TEXT,
    filter_reason TEXT,
    sample        TEXT,
    level         INTEGER,                -- 1 = Haiku request, 2 = Sonnet request
    evidence      TEXT,                   -- the rendered page evidence (the same text for both models)
    first_json    TEXT,                   -- the Haiku result, when the Sonnet request waits
    batch_id      TEXT,                   -- NULL until the request is sent
    created       TEXT,
    done          TEXT                    -- NULL while the job is open
);
CREATE INDEX IF NOT EXISTS jobs_open ON jobs(done, batch_id);

CREATE TABLE IF NOT EXISTS windows (
    id         INTEGER PRIMARY KEY,       -- the processing order (a random order)
    start_at   TEXT,                      -- UTC, YYYY-MM-DDTHH:MM:SSZ
    end_at     TEXT,
    done       TEXT,                      -- NULL until searched
    searches   INTEGER DEFAULT 0,
    found      INTEGER DEFAULT 0,
    new_sites  INTEGER DEFAULT 0,
    note       TEXT                       -- '', expired (older than the search history), truncated
);

CREATE TABLE IF NOT EXISTS brand_queries (
    id         INTEGER PRIMARY KEY,       -- the processing order
    source     TEXT,                      -- brand_title or brand_host
    query      TEXT,                      -- the query without the date clause
    start_at   TEXT,                      -- UTC, YYYY-MM-DDTHH:MM:SSZ
    end_at     TEXT,
    done       TEXT,                      -- NULL until searched
    total      INTEGER,                   -- the result count that urlscan.io gave
    searches   INTEGER DEFAULT 0,
    found      INTEGER DEFAULT 0,
    new_sites  INTEGER DEFAULT 0,
    note       TEXT                       -- '', split (too many results: two halves added), expired, truncated
);

CREATE TABLE IF NOT EXISTS decisions (
    uuid        TEXT PRIMARY KEY,         -- the scan
    hostname    TEXT,
    stage       TEXT,                     -- kits (S2) or classifier (S3)
    decision    TEXT,                     -- drop, casino, scam (kit copy) or llm
    mode        TEXT,                     -- shadow (the LLM still reads the page) or active
    audit       INTEGER DEFAULT 0,        -- 1: an active decision that the LLM checks anyway (sample)
    p_legit     REAL,
    p_casino    REAL,
    p_scam      REAL,
    kit_ref     TEXT,                     -- the confirmed page that the kit memory matched
    model       TEXT,                     -- the classifier model file
    at          TEXT
);

CREATE TABLE IF NOT EXISTS candidate_decisions (
    uuid        TEXT,                     -- the decisions of a candidate model in shadow mode
    model       TEXT,
    decision    TEXT,                     -- drop, casino or llm
    p_legit     REAL,
    p_casino    REAL,
    p_scam      REAL,
    at          TEXT,
    PRIMARY KEY (uuid, model)
);

CREATE TABLE IF NOT EXISTS rows (
    uuid            TEXT PRIMARY KEY,     -- the training row of a scan: small, kept forever
    hostname        TEXT,
    feature_version INTEGER,
    features        TEXT,                 -- JSON: the classifier features
    text            TEXT,                 -- the text for the text model
    kit_version     INTEGER,
    prints          TEXT,                 -- JSON: the kit memory fingerprints
    created         TEXT
);
"""

# Columns added after the first version: a store of an older version gets them on connect.
MIGRATIONS = (("snapshots", "snapshot_gz", "BLOB"),   # the neutral Snapshot JSON (gzip), without the HTML
              ("labels", "depth", "INTEGER"),          # the number of LLM layers that read the page
              ("labels", "total", "INTEGER"),          # the number of LLM layers in the funnel
              ("labels", "layers", "TEXT"),            # JSON: the verdict of each layer
              ("labels", "human_note", "TEXT"),        # the note of the person in the review
              ("jobs", "reserved_usd", "REAL"),        # estimated cost of an outstanding batch request
              # Version 2 (the prototype): the final verdict and the processing state of each site
              ("sites", "final_class", "TEXT"),        # scam | gambling | legit | unsure
              ("sites", "final_source", "TEXT"),       # filter | kit | hybrid | llm | human
              ("sites", "brand_hint", "TEXT"),         # the pack brand that the matcher found, if any
              ("sites", "error", "TEXT"),              # the last processing error ('' when none)
              ("sites", "scan_at", "TEXT"),          # time of the current UUID, distinct from first_scan
              ("sites", "latest_scan_at", "TEXT"),   # last observed scan, even if the current UUID was kept
              ("sites", "evidence_attempts", "INTEGER DEFAULT 0"),
              ("sites", "llm_attempts", "INTEGER DEFAULT 0"),
              ("sites", "campaign_id", "INTEGER"),
              ("sites", "holdout_window", "INTEGER DEFAULT 0"),   # first_scan at or after the holdout start
              ("sites", "origin", "TEXT DEFAULT ''"),  # '' = found by the source; import:<store> = imported
              ("verdicts", "uuid", "TEXT"),
              ("verdicts", "layer", "TEXT"),
              ("verdicts", "provider", "TEXT"),
              ("verdicts", "cache_read_tokens", "INTEGER DEFAULT 0"),
              ("verdicts", "cache_write_tokens", "INTEGER DEFAULT 0"),
              ("runs", "classified", "INTEGER DEFAULT 0"),
              ("runs", "referred", "INTEGER DEFAULT 0"),
              ("runs", "errors", "INTEGER DEFAULT 0"),
              ("runs", "seconds", "REAL"),
              ("runs", "window_until", "TEXT"),
              # The last machine verdict: it stays when a person corrects the final verdict.
              ("sites", "machine_class", "TEXT"),
              ("sites", "machine_source", "TEXT"),
              ("sites", "machine_category", "TEXT"))        # the end of the time window that was searched completely

SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS classifications (
    uuid        TEXT PRIMARY KEY,
    hostname    TEXT,
    model       TEXT,                      -- the artifact name
    variant     TEXT,                      -- fp32 | int8
    s3_legit REAL, s3_casino REAL, s3_scam REAL,
    bert_legit REAL, bert_casino REAL, bert_scam REAL,
    p_legit REAL, p_casino REAL, p_scam REAL,
    top         REAL,
    local_class TEXT,                      -- legit | casino | scam (argmax of the mean)
    route       TEXT,                      -- local | llm
    reason      TEXT,
    audit       INTEGER DEFAULT 0,         -- 1: a local decision that the LLM checks anyway
    ms_s3       REAL,
    ms_bert     REAL,
    at          TEXT
);
CREATE INDEX IF NOT EXISTS classifications_host ON classifications(hostname);
CREATE INDEX IF NOT EXISTS classifications_at ON classifications(at);

CREATE TABLE IF NOT EXISTS reviews (
    id              INTEGER PRIMARY KEY,
    hostname        TEXT,
    uuid            TEXT,
    category        TEXT,                  -- the corrected category (phishing ... parked), or 'revert'
    final_class     TEXT,
    note            TEXT,
    before_class    TEXT,                  -- the verdict before the correction, and where it came from
    before_category TEXT,
    before_source   TEXT,
    holdout_window  INTEGER DEFAULT 0,     -- 1: the page is in the research holdout window
    at              TEXT
);
CREATE INDEX IF NOT EXISTS reviews_host ON reviews(hostname);

CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY,
    hostname  TEXT,
    uuid      TEXT,
    stage     TEXT,                        -- discover, filter, kit, hybrid, llm, final, review, error
    status    TEXT,                        -- ok, refer, wait, error, info
    detail    TEXT,
    at        TEXT
);
CREATE INDEX IF NOT EXISTS events_host ON events(hostname);
CREATE INDEX IF NOT EXISTS events_at ON events(at);

CREATE TABLE IF NOT EXISTS health (
    component TEXT PRIMARY KEY,            -- collector, filter, classifier, llm, worker
    status    TEXT,                        -- ok, degraded, error, off
    detail    TEXT,
    since     TEXT,                        -- when the status changed
    at        TEXT,                        -- the last update
    until     TEXT                         -- for a pause (credit errors): no work before this time
);

CREATE TABLE IF NOT EXISTS campaigns (
    id          INTEGER PRIMARY KEY,
    key         TEXT UNIQUE,               -- a stable key: the first hostname of the group
    final_class TEXT,
    categories  TEXT,                      -- JSON {category: count}
    brands      TEXT,                      -- JSON {brand: count}
    sites       INTEGER,
    domains     INTEGER,
    first_seen  TEXT,
    last_seen   TEXT,
    links       TEXT,                      -- JSON: why the sites are in one group
    updated     TEXT
);

CREATE TABLE IF NOT EXISTS kit_refs (
    uuid      TEXT PRIMARY KEY,
    hostname  TEXT,
    class     TEXT,                        -- legit | casino | scam, NULL: only for the common values
    category  TEXT,
    brand     TEXT,
    prints    TEXT,                        -- JSON: the kit fingerprints
    origin    TEXT
);

CREATE INDEX IF NOT EXISTS sites_campaign ON sites(campaign_id);
CREATE INDEX IF NOT EXISTS sites_discovered ON sites(discovered_at);
CREATE INDEX IF NOT EXISTS sites_first_scan ON sites(first_scan);
CREATE INDEX IF NOT EXISTS sites_final ON sites(final_class);
CREATE INDEX IF NOT EXISTS jobs_uuid ON jobs(uuid);
CREATE INDEX IF NOT EXISTS verdicts_at ON verdicts(at);
"""

SCHEMA_VERSION = 2
DONE_STATES_V1 = ("benign", "unsure", "scam", "dropped")
FINAL_CLASS = {"benign": "legit", "parked": "legit", "gambling": "gambling", "phishing": "scam",
               "lookalike": "scam", "other_scam": "scam", "unsure": "unsure"}
CATEGORIES = ("phishing", "lookalike", "other_scam", "gambling", "benign", "parked", "unsure")


def label_depth(source: str | None, depth: int | None, total: int | None) -> tuple[int, int]:
    """(layers that read the page, layers in the funnel). Stores of the first version had two
    fixed layers: Haiku, then Sonnet."""
    if depth:
        return int(depth), int(total or depth)
    return (2, 2) if source == "sonnet" else (1, 2)


def reached_bottom(source: str | None, depth: int | None, total: int | None) -> bool:
    """True if the page went through all LLM layers: each layer sent it on."""
    d, t = label_depth(source, depth, total)
    return d >= t


def db_path(name: str = "labels.db") -> Path:
    return paths.data(name)


def save_snapshot(db: sqlite3.Connection, hostname: str, snap) -> None:
    """Save the evidence of a scan once (trawler.snapshot.Snapshot): the HTML and the facts."""
    if not snap or not snap.ref:
        return
    if db.execute("SELECT 1 FROM snapshots WHERE uuid = ?", (snap.ref,)).fetchone():
        return
    html = gzip.compress(snap.html.encode("utf-8")) if snap.html else None
    facts = gzip.compress(json.dumps(snap.to_json()).encode("utf-8"))
    db.execute("INSERT INTO snapshots (uuid, hostname, saved_at, dom_gz, result_gz, screenshot, snapshot_gz) "
               "VALUES (?, ?, ?, ?, NULL, '', ?)", (snap.ref, hostname, now(), html, facts))


def load_snapshot(db: sqlite3.Connection, uuid: str):
    """The saved Snapshot of a scan, or None. Stores of the first version have the urlscan.io result."""
    from .snapshot import Snapshot
    from .sources.urlscan import to_snapshot
    try:
        row = db.execute("SELECT dom_gz, result_gz, snapshot_gz FROM snapshots WHERE uuid = ?", (uuid,)).fetchone()
    except sqlite3.OperationalError:   # a store of the first version (read-only): no snapshot_gz column
        row = db.execute("SELECT dom_gz, result_gz, NULL FROM snapshots WHERE uuid = ?", (uuid,)).fetchone()
    if row is None:
        return None
    html = gzip.decompress(row[0]).decode("utf-8", errors="replace") if row[0] else None
    if row[2]:
        return Snapshot.from_json(json.loads(gzip.decompress(row[2])), html)
    result = json.loads(gzip.decompress(row[1])) if row[1] else None
    return to_snapshot(result, html, uuid)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def connect(path: Path | None = None, readonly: bool = False) -> sqlite3.Connection:
    path = Path(path) if path else db_path()
    if readonly:
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=30, check_same_thread=False)
        db.row_factory = sqlite3.Row
        return db
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")      # WAL + NORMAL: safe after a crash, fewer disk writes
    db.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        if column not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    db.executescript(SCHEMA_V2)
    if db.execute("PRAGMA user_version").fetchone()[0] < 2:
        migrate_v2(db)
    db.commit()
    return db


def migrate_v2(db: sqlite3.Connection) -> None:
    """Version 1 states (benign, unsure, scam, dropped, labelling) -> the version 2 states."""
    final = ("CASE category WHEN 'gambling' THEN 'gambling' WHEN 'benign' THEN 'legit' WHEN 'parked' THEN 'legit' "
             "WHEN 'phishing' THEN 'scam' WHEN 'lookalike' THEN 'scam' WHEN 'other_scam' THEN 'scam' "
             "ELSE 'unsure' END")
    for state in DONE_STATES_V1:
        source = "hybrid" if state == "dropped" else "llm"
        db.execute(f"UPDATE sites SET machine_class = {final}, machine_source = ?, machine_category = category, "
                   f"final_class = {final}, final_source = ?, state = 'done' WHERE state = ?", (source, source, state))
    db.execute("UPDATE sites SET final_class = CASE human_verdict WHEN 'gambling' THEN 'gambling' "
               "WHEN 'benign' THEN 'legit' WHEN 'parked' THEN 'legit' ELSE 'scam' END, final_source = 'human' "
               "WHERE human_verdict IS NOT NULL AND human_verdict != ''")
    db.execute("UPDATE sites SET state = 'llm_running' WHERE state = 'labelling'")
    db.execute("UPDATE sites SET final_class = 'legit', final_source = 'filter', machine_class = 'legit', "
               "machine_source = 'filter' WHERE state = 'filtered' AND final_class IS NULL")
    db.execute("PRAGMA user_version = 2")


def event(db: sqlite3.Connection, hostname: str, uuid: str | None, stage: str, status: str, detail: str = "") -> None:
    db.execute("INSERT INTO events (hostname, uuid, stage, status, detail, at) VALUES (?, ?, ?, ?, ?, ?)",
               (hostname, uuid or "", stage, status, (detail or "")[:500], now()))


def set_health(db: sqlite3.Connection, component: str, status: str, detail: str = "", until: str | None = None) -> None:
    """Record the state of a component. 'since' changes only when the status changes."""
    row = db.execute("SELECT status FROM health WHERE component = ?", (component,)).fetchone()
    t = now()
    if row is None:
        db.execute("INSERT INTO health (component, status, detail, since, at, until) VALUES (?, ?, ?, ?, ?, ?)",
                   (component, status, detail[:500], t, t, until))
    elif row[0] != status:
        db.execute("UPDATE health SET status = ?, detail = ?, since = ?, at = ?, until = ? WHERE component = ?",
                   (status, detail[:500], t, t, until, component))
    else:
        db.execute("UPDATE health SET detail = ?, at = ?, until = ? WHERE component = ?",
                   (detail[:500], t, until, component))
    db.commit()


def health(db: sqlite3.Connection) -> dict[str, dict]:
    return {r["component"]: dict(r) for r in db.execute("SELECT * FROM health")}


def finish_site(db: sqlite3.Connection, host: str, final_class: str, source: str, category: str = "",
                brand: str | None = None, confidence: str = "") -> None:
    """Give a site its machine verdict. It becomes the final verdict, except when a person corrected
    the site: the human verdict stays final, and the machine verdict is kept next to it."""
    db.execute("UPDATE sites SET state = 'done', machine_class = ?, machine_source = ?, machine_category = ?, "
               "error = '', updated_at = ? WHERE hostname = ?", (final_class, source, category, now(), host))
    db.execute("UPDATE sites SET final_class = ?, final_source = ?, category = ?, brand = COALESCE(?, brand), "
               "confidence = ?, verified_at = ? WHERE hostname = ? AND COALESCE(final_source, '') != 'human'",
               (final_class, source, category, brand, confidence, now(), host))


def normalize_brands(db: sqlite3.Connection, names: dict[str, str]) -> int:
    """The LLM gives a pack brand as its id (for example 'mybank'); the web app shows the brand name.
    Replace the ids with the names of the pack. Idempotent; a free-text brand stays as it is."""
    n = 0
    for bid, name in names.items():
        if bid and name and bid != name:
            n += db.execute("UPDATE sites SET brand = ? WHERE brand = ? COLLATE NOCASE AND brand != ?",
                            (name, bid, name)).rowcount
    db.commit()
    return n


def review(db: sqlite3.Connection, host: str, category: str, note: str = "") -> dict:
    """A person's correction. `category` is one of CATEGORIES, or 'revert' (the machine verdict is final
    again). The earlier final verdict goes into the reviews table: nothing is lost."""
    if category not in CATEGORIES and category != "revert":
        raise ValueError(f"unknown category {category!r}")
    row = db.execute("SELECT uuid, final_class, final_source, category, machine_class, machine_source, "
                     "machine_category, holdout_window FROM sites WHERE hostname = ?", (host,)).fetchone()
    if row is None:
        raise KeyError(host)
    if category == "revert":
        if row["final_source"] != "human":
            raise ValueError("the site has no human verdict")
        new_class = row["machine_class"]
        db.execute("UPDATE sites SET final_class = machine_class, final_source = machine_source, "
                   "category = COALESCE(machine_category, ''), human_verdict = NULL, "
                   "updated_at = ? WHERE hostname = ?", (now(), host))
    else:
        new_class = FINAL_CLASS[category]
        db.execute("UPDATE sites SET final_class = ?, final_source = 'human', category = ?, human_verdict = ?, "
                   "updated_at = ? WHERE hostname = ?", (new_class, category, category, now(), host))
    db.execute("INSERT INTO reviews (hostname, uuid, category, final_class, note, before_class, before_category, "
               "before_source, holdout_window, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
               (host, row["uuid"], category, new_class, note[:1000], row["final_class"], row["category"],
                row["final_source"], row["holdout_window"] or 0, now()))
    event(db, host, row["uuid"], "review", "ok", f"human verdict: {category}" + (f" ({note[:80]})" if note else ""))
    db.commit()
    return {"hostname": host, "final_class": new_class, "category": category}


def today_total(db: sqlite3.Connection, column: str) -> float:
    """Sum of a runs column since 00:00 UTC today."""
    day = now()[:10]
    row = db.execute(f"SELECT COALESCE(SUM({column}), 0) FROM runs WHERE started >= ?", (day,)).fetchone()
    return float(row[0])
