"""Discover: store the candidates that the source found.

A hostname is stored once. A later scan with a different title means that the page changed
(a decoy page can become a payment page): the site is checked again, unless a person decided.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone

from .. import paths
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


def upsert(db: sqlite3.Connection, c: Candidate) -> bool:
    """Add one candidate to the store. Return True for a new hostname."""
    host = c.hostname.lower().strip(".")
    if not host:
        return False
    fields = dict(uuid=c.ref, url=c.url, title=(c.title or "")[:300], language=c.language,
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
    first_scan = min(filter(None, [row["first_scan"], c.seen_at]), default=c.seen_at)
    db.execute("UPDATE sites SET scans = scans + 1, first_scan = ?, updated_at = ? WHERE hostname = ?",
               (first_scan, now(), host))
    newer = c.seen_at > (row["verified_at"] or "")
    if (newer and c.ref and fields["title"] != (row["title"] or "") and row["state"] in ("done", "filtered")
            and (row["final_class"] or "") in ("legit", "unsure") and (row["final_source"] or "") != "human"):
        db.execute(f"UPDATE sites SET state = 'new', filter_reason = NULL, error = '', llm_attempts = 0, "
                   f"{', '.join(f'{k} = ?' for k in fields)} WHERE hostname = ?", (*fields.values(), host))
        event(db, host, c.ref, "discover", "info", "the page changed (new title): checked again")
        log.info("page changed, check again: %s", host)
    return False


def store_all(db: sqlite3.Connection, candidates: list[Candidate]) -> int:
    new = sum(upsert(db, c) for c in candidates)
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
        r = db.execute("SELECT started FROM runs WHERE finished IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
        last = r["started"] if r else None
    minutes = default_minutes
    if last:
        t = datetime.strptime(last[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        minutes = int((end - t).total_seconds() // 60) + 10
    minutes = max(20, min(minutes, 24 * 60))
    return (end - timedelta(minutes=minutes)).strftime(FMT), end.strftime(FMT)
