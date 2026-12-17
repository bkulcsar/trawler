"""Import data of older Trawler stores (the labeler, the backfill, the gap store) into the
application store. The old stores are opened read-only and never change.

  pages     the sites and their saved evidence. A page that the old filter removed stays removed
            (its evidence was never saved). Every other page enters as 'new', so the whole pipeline
            (filter, kit memory, hybrid, LLM) decides it again. The old labels are NOT copied: the
            application makes its own verdicts.
  replay    with --replay, the recorded LLM verdicts of the old store go to a JSON-lines file for
            the replay provider (no network, no cost, the recorded token counts).
  kit refs  the fingerprints of the confirmed pages (a human verdict, or a high-confidence verdict
            of a page that went through all LLM layers) as kit memory references, and the
            fingerprints of all other pages for the common values. Only fingerprints, class,
            category, brand and hostname: no page content.

Research holdout pages are excluded by their first or selected scan date or their holdout flag.
"""

from __future__ import annotations

import gzip
import json
import logging
import sqlite3
from pathlib import Path

from . import store
from .classifier import features, kits
from .store import now
from .stages.discover import in_holdout_window

log = logging.getLogger("trawler")

CLASS_OF = {"benign": "legit", "parked": "legit", "gambling": "casino", "phishing": "scam", "lookalike": "scam",
            "other_scam": "scam"}
SITE_COLUMNS = ("hostname", "registered_domain", "shared_host", "source", "query", "first_scan", "discovered_at", "uuid",
                "url", "first_hop", "title", "language", "apex_age_days", "tls_issuer", "tls_valid_from", "ip", "asn",
                "country", "tranco_rank", "scans", "filter_reason")


def open_ro(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def _cols(db: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in db.execute(f"PRAGMA table_info({table})")}


def _holdout_hosts(db: sqlite3.Connection, holdout_start: str) -> set[str]:
    cols = _cols(db, "sites")
    scan_at = "scan_at" if "scan_at" in cols else "NULL"
    flag = "holdout_window" if "holdout_window" in cols else "0"
    return {host for host, first, selected, excluded in
            db.execute(f"SELECT hostname, first_scan, {scan_at}, {flag} FROM sites")
            if excluded or in_holdout_window(first, holdout_start) or in_holdout_window(selected, holdout_start)}


def import_pages(db: sqlite3.Connection, src: Path, holdout_start: str, replay_out: Path | None = None,
                 limit: int | None = None) -> dict:
    s = open_ro(src)
    origin = f"import:{Path(src).name}"
    snap_cols = _cols(s, "snapshots")
    stats = {"sites": 0, "filtered": 0, "new": 0, "skipped_existing": 0, "skipped_holdout": 0, "snapshots": 0,
             "replay_verdicts": 0}
    have = {r[0] for r in db.execute("SELECT hostname FROM sites")}
    excluded = _holdout_hosts(s, holdout_start)
    columns = SITE_COLUMNS + (("scan_at",) if "scan_at" in _cols(s, "sites") else ())
    rows = s.execute(f"SELECT {', '.join(columns)}, state FROM sites ORDER BY first_scan").fetchall()
    for r in rows[:limit] if limit else rows:
        r = dict(r)
        if r["hostname"] in excluded:
            stats["skipped_holdout"] += 1
            continue
        if r["hostname"] in have:
            stats["skipped_existing"] += 1
            continue
        filtered = r["state"] == "filtered"
        state = "filtered" if filtered else "new"
        vals = {k: r[k] for k in columns}
        if not filtered:
            vals["filter_reason"] = None
        cols = list(vals) + ["state", "updated_at", "origin", "holdout_window"]
        db.execute(f"INSERT INTO sites ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                   (*vals.values(), state, now(), origin, 0))
        if filtered:
            db.execute("UPDATE sites SET final_class = 'legit', final_source = 'filter', category = '', verified_at = ? "
                       "WHERE hostname = ?", (now(), r["hostname"]))
            stats["filtered"] += 1
        else:
            stats["new"] += 1
        store.event(db, r["hostname"], r["uuid"], "discover", "info", f"imported from {Path(src).name}"
                    + (f" (removed by the old filter: {r['filter_reason']})" if filtered else ""))
        if r["uuid"]:
            sn = s.execute("SELECT * FROM snapshots WHERE uuid = ?", (r["uuid"],)).fetchone()
            if sn is not None:
                sn = dict(sn)
                db.execute("INSERT OR IGNORE INTO snapshots (uuid, hostname, saved_at, dom_gz, result_gz, screenshot, "
                           "snapshot_gz) VALUES (?, ?, ?, ?, ?, '', ?)",
                           (sn["uuid"], sn["hostname"], sn["saved_at"], sn["dom_gz"], sn.get("result_gz"),
                            sn.get("snapshot_gz") if "snapshot_gz" in snap_cols else None))
                stats["snapshots"] += 1
        stats["sites"] += 1
        if stats["sites"] % 500 == 0:
            db.commit()
    db.commit()
    if replay_out is not None:
        stats["replay_verdicts"] = write_replay(s, replay_out, holdout_start)
    s.close()
    return stats


def write_replay(s: sqlite3.Connection, out: Path, holdout_start: str) -> int:
    """The recorded verdicts of an old store, one JSON line for each (hostname, model). Appends to the file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    allowed = {r[0] for r in s.execute("SELECT hostname FROM sites")} - _holdout_hosts(s, holdout_start)
    n = 0
    with open(out, "a", encoding="utf-8") as fh:
        for v in s.execute("SELECT hostname, model, category, confidence, brand, asks_for, reasons, error, "
                           "input_tokens, output_tokens, seconds FROM verdicts ORDER BY id"):
            if v["hostname"] not in allowed:
                continue
            verdict = None
            if not v["error"] and v["category"]:
                try:
                    asks = json.loads(v["asks_for"] or "[]")
                except ValueError:
                    asks = []
                reasons = v["reasons"] or ""
                try:
                    parsed = json.loads(reasons)
                    reasons_list = parsed if isinstance(parsed, list) else [reasons]
                except ValueError:
                    reasons_list = [reasons] if reasons else []
                verdict = {"reasons": reasons_list, "category": v["category"], "brand": v["brand"] or "",
                           "asks_for": asks, "confidence": v["confidence"] or "low"}
            fh.write(json.dumps({"hostname": v["hostname"], "model": v["model"], "verdict": verdict,
                                 "error": v["error"] or "", "input_tokens": v["input_tokens"] or 0,
                                 "output_tokens": v["output_tokens"] or 0, "seconds": v["seconds"] or 0},
                                ensure_ascii=False) + "\n")
            n += 1
    return n


def _confirmed(lab: sqlite3.Row) -> str | None:
    """The category of a confirmed page, or None."""
    human = lab["human_verdict"]
    if human in CLASS_OF:
        return human
    deep = store.reached_bottom(lab["source"], lab["depth"] if "depth" in lab.keys() else None,
                                lab["total"] if "total" in lab.keys() else None)
    if deep and lab["confidence"] == "high" and lab["category"] in CLASS_OF:
        return lab["category"]
    return None


def import_kit_refs(db: sqlite3.Connection, src: Path, holdout_start: str) -> dict:
    s = open_ro(src)
    origin = Path(src).name
    stats = {"pages": 0, "references": 0, "skipped_holdout": 0, "no_snapshot": 0}
    have = {r[0] for r in db.execute("SELECT uuid FROM kit_refs")}
    excluded = _holdout_hosts(s, holdout_start)
    for lab in s.execute("SELECT * FROM labels"):
        if lab["uuid"] in have:
            continue
        if lab["hostname"] in excluded:
            stats["skipped_holdout"] += 1
            continue
        snap_row = s.execute("SELECT uuid FROM snapshots WHERE uuid = ?", (lab["uuid"],)).fetchone()
        if snap_row is None:
            stats["no_snapshot"] += 1
            continue
        snap = store.load_snapshot(s, lab["uuid"])
        if snap is None:
            stats["no_snapshot"] += 1
            continue
        fields = features.page_fields(snap.html, lab["hostname"])
        prints = kits.fingerprints(snap, fields, lab["hostname"])
        cat = _confirmed(lab)
        db.execute("INSERT OR IGNORE INTO kit_refs (uuid, hostname, class, category, brand, prints, origin) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (lab["uuid"], lab["hostname"], CLASS_OF.get(cat) if cat else None, cat or "",
                    (lab["brand"] or "") if cat else "", json.dumps(prints.to_json()), origin))
        stats["pages"] += 1
        stats["references"] += cat is not None
        if stats["pages"] % 500 == 0:
            db.commit()
    db.commit()
    s.close()
    return stats


def export_kit_refs(db: sqlite3.Connection, out: Path) -> int:
    """The kit references as one gzip JSON-lines file (to move them to another computer)."""
    n = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for r in db.execute("SELECT uuid, hostname, class, category, brand, prints, origin FROM kit_refs"):
            fh.write(json.dumps(dict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def load_kit_refs_file(db: sqlite3.Connection, path: Path) -> int:
    n = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            kits.Prints.from_json(json.loads(r["prints"]))   # a broken line stops the import here
            n += db.execute("INSERT OR IGNORE INTO kit_refs (uuid, hostname, class, category, brand, prints, origin) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)", (r["uuid"], r["hostname"], r["class"], r["category"],
                                                             r["brand"], r["prints"], r["origin"])).rowcount
    db.commit()
    return n
