"""The store: one SQLite file. Each step reads and writes it, so each step can run again alone.

Tables:
  sites      one row for each hostname: the search fields, the state, the final verdict
  verdicts   each LLM verdict (level 1 = first model, level 2 = second model), with its cost
  runs       each cycle: searches, results, labels, cost
  labels     one row for each labelled scan (uuid): the final label and the two model verdicts
  snapshots  the evidence of each labelled scan: the saved page, the source result, the screenshot
  jobs       the LLM requests of the batch mode: sent, waiting for a result, or done
  windows    the backfill: the random past time windows and their search counts
  checks, brand_queries  older research tables, kept so that older stores still open

Site states:
  new        found by a source, not filtered yet
  filtered   removed by the free filter (the reason is in filter_reason)
  pending    passed the filter, waits for the LLM
  labelling  in an open batch job
  benign     the final label is benign or parked
  unsure     the final label is unsure, or the model gave no verdict
  scam       the final label is phishing, lookalike, gambling or other_scam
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
    human_verdict     TEXT,      -- yes / no / unsure from the review page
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
              ("labels", "human_note", "TEXT"))        # the note of the person in the review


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
    row = db.execute("SELECT dom_gz, result_gz, snapshot_gz FROM snapshots WHERE uuid = ?", (uuid,)).fetchone()
    if row is None:
        return None
    html = gzip.decompress(row[0]).decode("utf-8", errors="replace") if row[0] else None
    if row[2]:
        return Snapshot.from_json(json.loads(gzip.decompress(row[2])), html)
    result = json.loads(gzip.decompress(row[1])) if row[1] else None
    return to_snapshot(result, html, uuid)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path) if path else db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    for table, column, kind in MIGRATIONS:
        if column not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
    return db


def today_total(db: sqlite3.Connection, column: str) -> float:
    """Sum of a runs column since 00:00 UTC today."""
    day = now()[:10]
    row = db.execute(f"SELECT COALESCE(SUM({column}), 0) FROM runs WHERE started >= ?", (day,)).fetchone()
    return float(row[0])
