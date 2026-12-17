"""Filter: free rules that remove pages before the paid LLM step.

1. legitimate  The registered domain belongs to a brand of the pack, or to a licensed
               gambling operator. Always removed.
2. old         The domain is older than 2 years, or it is in the Tranco top 1 million.
               Removed only if the page shows no risk sign. Criminals put phishing
               on hacked old sites (section 2.7 of the design document).
               Risk signs: a pack brand in the hostname or title, an international brand
               (intl_brands) on a pack-language page, a password or card field, a lure or
               casino word in the title.
All other pages go to the verify step.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass

from trawler.match.matcher import Matcher

from .. import evidence as evidence_mod
from ..pack import Pack
from .. import store
from ..store import now

log = logging.getLogger("trawler")

OLD_DAYS = 730
MAX_EVIDENCE_ATTEMPTS = 3
CARD_FIELD = re.compile(r"card|kartya|kártya|cvv|cvc|cc-?num|lejarat|lejárat|expir", re.IGNORECASE)


@dataclass
class Signals:
    brand_in_host: bool = False
    brand_in_title: bool = False
    password_field: bool = False
    card_field: bool = False
    lure_in_title: bool = False
    gambling_in_title: bool = False
    intl_brand: bool = False      # an international brand in the title or hostname of a pack-language page

    @property
    def risk(self) -> bool:
        return any(vars(self).values())

    def names(self) -> str:
        return ",".join(k for k, v in vars(self).items() if v)


class Filter:
    def __init__(self, pack: Pack) -> None:
        self.pack = pack
        self.matcher = Matcher(pack.watchlist, country_tokens=pack.country_tokens)
        phrases = [p for items in pack.title_phrases.values() for p in items]
        # Short phrases (NAV, OTP, One) are common parts of other words: exact case, whole word.
        long_p = [re.escape(p) for p in phrases if len(p) > 3]
        short_p = [re.escape(p) for p in phrases if len(p) <= 3]
        self.brand_long = re.compile(r"(?i)(" + "|".join(long_p) + ")") if long_p else None
        self.brand_short = re.compile(r"\b(" + "|".join(short_p) + r")\b") if short_p else None
        words = [re.escape(w) for w in pack.lure_words]
        self.lure = re.compile(r"(?i)(" + "|".join(words) + ")") if words else None
        gwords = [re.escape(w) for w in pack.gambling_words]
        self.gambling = re.compile(r"(?i)(" + "|".join(gwords) + ")") if gwords else None
        iwords = [re.escape(w) for w in pack.intl_brands]
        self.intl = re.compile(r"(?i)\b(" + "|".join(iwords) + r")\b") if iwords else None

    def legitimate(self, host: str) -> bool:
        labels = host.split(".")
        return any(".".join(labels[i:]) in self.pack.legitimate_domains for i in range(len(labels)))

    def signals(self, row: dict, ev: evidence_mod.Evidence, match) -> Signals:
        title = row.get("title") or ""
        s = Signals()
        s.brand_in_host = bool(match.queued)
        s.brand_in_title = bool((self.brand_long and self.brand_long.search(title))
                                or (self.brand_short and self.brand_short.search(title)))
        s.password_field = any(i.startswith("password") for i in ev.inputs)
        s.card_field = any(CARD_FIELD.search(i) for i in ev.inputs)
        s.lure_in_title = bool(self.lure and self.lure.search(title))
        s.gambling_in_title = bool(self.gambling and self.gambling.search(title))
        # International brands are common on foreign pages: only a pack-language page counts.
        if self.intl and (row.get("language") or "") in self.pack.languages:
            s.intl_brand = bool(self.intl.search(f"{title} {row.get('hostname') or ''}"))
        return s


def _age(row: dict) -> float | None:
    try:
        return float(row.get("apex_age_days") or "")
    except ValueError:
        return None


def record_evidence_failure(db: sqlite3.Connection, row: dict, stage: str) -> None:
    """Keep the current stage available for retry until its evidence budget runs out."""
    host = row["hostname"]
    attempts = row["evidence_attempts"] + 1
    detail = f"no readable archived page (attempt {attempts}/{MAX_EVIDENCE_ATTEMPTS})"
    exhausted = attempts >= MAX_EVIDENCE_ATTEMPTS
    if exhausted:
        store.finish_site(db, host, "unsure", stage, "unsure")
    reason = "no_evidence" if stage == "filter" or exhausted else row["filter_reason"]
    db.execute("UPDATE sites SET filter_reason = ?, evidence_attempts = ?, error = ?, updated_at = ? "
               "WHERE hostname = ?", (reason, attempts, detail, now(), host))
    store.event(db, host, row.get("uuid"), stage, "error", detail)


def run_filter(db: sqlite3.Connection, pack: Pack, snapshot_of, old_days: int = OLD_DAYS,
               use_tranco: bool = True, filter_rate: float = 0.0, limit: int = 2000) -> dict:
    """Filter the new sites. `snapshot_of(row)` gives the Snapshot of the scan (or None): the
    source adapter downloads it once. The snapshot of each page that passes is saved, and of the
    filter sample (`filter_rate` of the old pages that the filter removes): the LLM reads these."""
    from .discover import tranco_rank
    from .llm import sampled
    f = Filter(pack)
    stats = {"legitimate": 0, "old_no_risk": 0, "pending": 0, "no_evidence": 0}
    rows = [dict(r) for r in db.execute("SELECT * FROM sites WHERE state = 'new' ORDER BY first_scan LIMIT ?",
                                        (limit,))]
    for row in rows:
        host = row["hostname"]
        match = f.matcher.match(host)
        registered = match.registered_domain or host
        if use_tranco and not row.get("tranco_rank"):
            row["tranco_rank"] = tranco_rank(registered)
        snap = None
        if f.legitimate(host):
            state, reason = "filtered", "legitimate"
        else:
            try:
                snap = snapshot_of(row)
                ev = evidence_mod.build(row, registered, match.shared_host, snap.html if snap else None)
            except Exception:
                log.exception("cannot read archived page for %s", host)
                ev = None
            # A failed download or parse cannot establish that a page has no risky forms.
            if ev is None or not ev.dom_available:
                stats["no_evidence"] += 1
                record_evidence_failure(db, row, "filter")
                db.commit()
                continue
            age = _age(row)
            old = (age is not None and age > old_days) or (use_tranco and bool(row.get("tranco_rank")))
            sig = f.signals(row, ev, match)
            if old and not sig.risk:
                state, reason = "filtered", "old_no_risk"
            else:
                state, reason = "pending", sig.names()
        stats["pending" if state == "pending" else reason] += 1
        if snap is not None and (state == "pending" or sampled(row.get("uuid") or host, filter_rate, "filter")):
            store.save_snapshot(db, host, snap)
        db.execute(
            "UPDATE sites SET state = ?, filter_reason = ?, error = '', evidence_attempts = 0, registered_domain = ?, shared_host = ?, "
            "tranco_rank = ?, updated_at = ? WHERE hostname = ?",
            (state, reason, registered, int(match.shared_host), row.get("tranco_rank") or "", now(), host),
        )
        if state == "filtered":
            db.execute("UPDATE sites SET final_class = 'legit', final_source = 'filter', category = '', "
                       "verified_at = ? WHERE hostname = ? AND COALESCE(final_source, '') != 'human'", (now(), host))
            store.event(db, host, row.get("uuid"), "filter", "ok", f"removed: {reason}")
        else:
            store.event(db, host, row.get("uuid"), "filter", "ok",
                        f"passed: {reason or 'no risk sign, not old'}")
        db.commit()   # each page in its own transaction: a stop loses at most one page of work
    if rows:
        log.info("filter: %s", stats)
    return stats
