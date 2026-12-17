"""Discover: store the candidates that the source found.

A hostname is stored once. A later scan with a different title or URL path means that the page changed
(a decoy page can become a payment page): the site is checked again, unless a person decided.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone

from .. import paths
from ..evidence import path_of
from ..snapshot import Candidate
from ..store import event, now

HOLDOUT_START = "2026-12-08T00:00:00Z"   # research/bert/HOLDOUT.md; the config can move it (research.holdout_start)


def in_holdout_window(first_scan: str | None, start: str | None = None) -> bool:
    """True for a scan at or after the holdout start (string compare of the first 19 characters)."""
    return bool(first_scan) and first_scan[:19] >= (start or HOLDOUT_START)[:19]

log = logging.getLogger("trawler")

FMT = "%Y-%m-%dT%H:%M:%SZ"
_tranco: dict[str, str] | None = None


def tranco_rank(apex: str) -> str:
    """The rank in the Tranco top list (data/top-1m.csv, optional), or ''."""
    global _tranco
    if _tranco is None:
        _tranco = {}
        f = paths.data("top-1m.csv")
        if f.exists():
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    rank, _, dom = line.strip().partition(",")
                    _tranco[dom] = rank
    return _tranco.get(apex, "")


def _scan_order(seen_at: str) -> str:
    # Search timestamps are UTC; trim Z so an integer second precedes fractional seconds.
    return seen_at.removesuffix("Z")


def upsert(db: sqlite3.Connection, c: Candidate) -> bool:
    """Add one candidate to the store. Return True for a new hostname."""
    host = c.hostname.lower().strip(".")
    if not host:
        return False
    fields = dict(uuid=c.ref, scan_at=c.seen_at, url=c.url, title=(c.title or "")[:300], language=c.language,
                  apex_age_days=c.apex_age_days, tls_issuer=c.tls_issuer, tls_valid_from=c.tls_valid_from,
                  ip=c.ip, asn=c.asn, country=c.country, first_hop=c.first_hop)
    row = db.execute("SELECT * FROM sites WHERE hostname = ?", (host,)).fetchone()
    if row is None:
        db.execute(
            f"INSERT INTO sites (hostname, source, query, first_scan, discovered_at, state, updated_at, holdout_window, "
            f"{', '.join(fields)}) VALUES (?, ?, ?, ?, ?, 'new', ?, ?, {', '.join('?' * len(fields))})",
            (host, c.via, c.query, c.seen_at, now(), now(), int(in_holdout_window(c.seen_at)), *fields.values()))
        event(db, host, c.ref, "discover", "ok", f"found by {c.via or 'the source'}")
        return True
    first_scan = min(filter(None, [row["first_scan"], c.seen_at]), default=c.seen_at, key=_scan_order)
    previous = row["latest_scan_at"] or row["scan_at"] or row["first_scan"] or ""
    newer = bool(c.ref) and _scan_order(c.seen_at) > _scan_order(previous)
    changed = (fields["title"] != (row["title"] or "")
               or (path_of(c.url) or "/") != (path_of(row["url"] or "") or "/"))
    awaiting = row["state"] == "new"
    completed = row["state"] in ("done", "filtered") and row["final_class"] in ("legit", "unsure")
    retry_evidence = row["filter_reason"] == "no_evidence"
    # Leave changed scans eligible for an overlapping search once active work finishes.
    busy = row["state"] not in ("new", "done", "filtered")
    latest = c.seen_at if newer and not (busy and changed) else previous
    db.execute("UPDATE sites SET scans = scans + 1, first_scan = ?, latest_scan_at = ?, updated_at = ? "
               "WHERE hostname = ?", (first_scan, latest, now(), host))
    if (newer and c.ref != row["uuid"] and (awaiting or completed)
            and (changed or retry_evidence) and row["final_source"] != "human"):
        db.execute("UPDATE sites SET state = 'new', filter_reason = NULL, error = '', llm_attempts = 0, "
                   "evidence_attempts = ?, final_class = NULL, final_source = NULL, category = NULL, "
                   "machine_class = NULL, machine_source = NULL, machine_category = NULL, verified_at = NULL, "
                   "brand = NULL, brand_hint = NULL, confidence = NULL, screenshot = NULL, holdout_window = ?, "
                   f"{', '.join(f'{k} = ?' for k in fields)} WHERE hostname = ?",
                   (row["evidence_attempts"] if awaiting and not changed else 0,
                    int(bool(row["holdout_window"]) or in_holdout_window(c.seen_at)), *fields.values(), host))
        event(db, host, c.ref, "discover", "info", "new scan: check the page again")
        log.info("page changed, check again: %s", host)
    return False


def store_all(db: sqlite3.Connection, candidates: list[Candidate]) -> int:
    # Several queries (and split windows) can return scans of the same host.
    new = sum(upsert(db, c) for c in sorted(candidates, key=lambda c: _scan_order(c.seen_at), reverse=True))
    db.commit()
    return new


def live_window(db: sqlite3.Connection, default_minutes: int = 60) -> tuple[str, str]:
    """(since, until): from the end of the last completely searched window (minus a margin) to now.
    A failed or stopped search (network, rate limit) does not move the start, so the next cycle
    searches that time again. At most 24 hours back (the source keeps its history longer, but a
    longer window costs many searches at once)."""
    end = datetime.now(timezone.utc).replace(microsecond=0)
    row = db.execute("SELECT MAX(window_until) FROM runs").fetchone()
    last = row[0] if row and row[0] else None
    if last is None:
        # No successful live window yet. Keep the start of the first attempt across retries.
        first = db.execute("SELECT MIN(started) FROM runs WHERE COALESCE(note, '') != 'backfill'").fetchone()[0]
        if first:
            t = datetime.strptime(first[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            return max(t - timedelta(minutes=default_minutes), end - timedelta(days=1)).strftime(FMT), end.strftime(FMT)
    if last:
        t = datetime.strptime(last[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        return max(t - timedelta(minutes=10), end - timedelta(days=1)).strftime(FMT), end.strftime(FMT)
    return (end - timedelta(minutes=default_minutes)).strftime(FMT), end.strftime(FMT)
