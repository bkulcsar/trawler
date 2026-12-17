"""Backfill: the same pipeline on random past time windows, to collect labels fast.

A live run waits for new scans. A backfill searches past scans, so the LLM budget sets the
speed. It divides the last `days` days into windows of `minutes` minutes and takes `count` of
them at random with a fixed seed (or, with `start` and `end`, the windows of that fixed period;
`count` 0 takes all of them). It searches them in a random order, so a stop at any time
leaves a sample that is spread over the whole period. A restart continues the same plan.

The search history of the source limits `days` (urlscan.io: about 90 days in practice). A
window that becomes older than the history is marked 'expired'. The domain age in a past
scan is the age on the scan day, so the evidence is the same as in live use.
"""

from __future__ import annotations

import logging
import random
import sqlite3
from datetime import datetime, timedelta, timezone

from .store import now

log = logging.getLogger("trawler")

FMT = "%Y-%m-%dT%H:%M:%SZ"
RECENT_GAP_DAYS = 2      # leave out the last days: the live run has them


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def plan_windows(end: datetime, days: int, minutes: int, count: int, seed: int) -> list[tuple[str, str]]:
    """`count` random windows of `minutes` minutes in the `days` days before `end`, in a random order."""
    slots = days * 24 * 60 // minutes
    first = end - timedelta(minutes=slots * minutes)
    chosen = random.Random(seed).sample(range(slots), min(count, slots))
    return [((first + timedelta(minutes=i * minutes)).strftime(FMT),
             (first + timedelta(minutes=(i + 1) * minutes)).strftime(FMT)) for i in chosen]


def plan_period(start: datetime, end: datetime, minutes: int, count: int, seed: int) -> list[tuple[str, str]]:
    """`count` random windows of `minutes` minutes from `start` to `end` (0: all), in a random order.
    The last window ends at or before `end`."""
    slots = int((end - start).total_seconds() // 60) // minutes
    if slots <= 0:
        raise ValueError(f"no {minutes}-minute window fits from {start:{FMT}} to {end:{FMT}}")
    chosen = random.Random(seed).sample(range(slots), slots if count <= 0 else min(count, slots))
    return [((start + timedelta(minutes=i * minutes)).strftime(FMT),
             (start + timedelta(minutes=(i + 1) * minutes)).strftime(FMT)) for i in chosen]


def parse_time(text: str) -> datetime:
    """An ISO 8601 time in UTC, such as 2026-11-23T02:00:00Z."""
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"{text}: give the time in UTC, with Z")
    return t.astimezone(timezone.utc)


def ensure_windows(db: sqlite3.Connection, days: int, minutes: int, count: int, seed: int,
                   history_days: int = 89, start: str | None = None, end: str | None = None) -> int:
    """Make the window plan once. A restart continues the same plan."""
    n = db.execute("SELECT COUNT(*) FROM windows").fetchone()[0]
    if n:
        return n
    if start or end:
        if not (start and end):
            raise ValueError("a fixed period needs both start and end")
        t0, t1 = parse_time(start), parse_time(end)
        oldest = _utc_now() - timedelta(days=history_days)
        if t0 < oldest:
            raise ValueError(f"start {start} is older than the search history ({history_days} days)")
        if t1 > _utc_now():
            raise ValueError(f"end {end} is in the future")
        plan = plan_period(t0, t1, minutes, count, seed)
        db.executemany("INSERT INTO windows (start_at, end_at) VALUES (?, ?)", plan)
        db.commit()
        log.info("backfill plan: %d windows of %d minutes from %s to %s (seed %d)",
                 len(plan), minutes, t0.strftime(FMT), t1.strftime(FMT), seed)
        return len(plan)
    end_t = _utc_now().replace(minute=0, second=0) - timedelta(days=RECENT_GAP_DAYS)
    days = min(days, history_days - RECENT_GAP_DAYS)
    plan = plan_windows(end_t, days, minutes, count, seed)
    db.executemany("INSERT INTO windows (start_at, end_at) VALUES (?, ?)", plan)
    db.commit()
    log.info("backfill plan: %d windows of %d minutes in the %d days before %s (seed %d)",
             len(plan), minutes, days, end_t.strftime(FMT), seed)
    return len(plan)


def open_windows(db: sqlite3.Connection, history_days: int = 89) -> list[sqlite3.Row]:
    """The windows to search, in the plan order. Windows older than the history become 'expired'."""
    oldest = (_utc_now() - timedelta(days=history_days)).strftime(FMT)
    db.execute("UPDATE windows SET done = NULL WHERE done IS NOT NULL AND note = 'truncated'")
    db.execute("UPDATE windows SET done = ?, note = 'expired' WHERE done IS NULL AND start_at < ?", (now(), oldest))
    db.commit()
    return db.execute("SELECT * FROM windows WHERE done IS NULL ORDER BY id").fetchall()


def close_window(db: sqlite3.Connection, wid: int, searches: int, found: int, new: int, complete: bool) -> None:
    db.execute("UPDATE windows SET done = ?, searches = ?, found = ?, new_sites = ?, note = ? WHERE id = ?",
               (now() if complete else None, searches, found, new, "" if complete else "truncated", wid))
    db.commit()


def waiting(db: sqlite3.Connection) -> int:
    """Pages that wait for a stage: new (not filtered yet), pending or labelling."""
    return db.execute("SELECT COUNT(*) FROM sites WHERE state IN ('new', 'pending', 'labelling')").fetchone()[0]


def labelled(db: sqlite3.Connection) -> int:
    return db.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
