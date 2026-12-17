"""Export the found sites: CSV or JSON. Trawler does not report or publish anything itself.

A site is in the export when one of these decided it:
  human       a person in the review (the strongest)
  llm         a verdict with high confidence of a page that went through all LLM layers; for
              casino pages also an earlier layer with high confidence (the casino rule)
  kits        a copy of a confirmed scam page (S2, active mode)
  classifier  a sure casino page (S3, active mode)
A person's "benign" or "parked" verdict removes a site.

Guards: an IP address (one address can serve many sites) and a domain in the Tranco top 100,000
are never exported. The export has hostnames only, never paths or queries: a link from an SMS
can contain personal data.
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import sqlite3

from .store import reached_bottom

HARMFUL = ("phishing", "lookalike", "gambling", "other_scam")
TRANCO_GUARD = 100_000
FIELDS = ["hostname", "category", "brand", "decided_by", "confidence", "first_scan", "registered_domain", "source_ref"]


def guard(row: dict) -> str:
    """The reason why a site must not be exported, or ''."""
    host = row["hostname"]
    try:
        ipaddress.ip_address(host)
        return "ip_address"
    except ValueError:
        pass
    rank = str(row.get("tranco_rank") or "")
    if rank.isdigit() and int(rank) <= TRANCO_GUARD:
        return f"tranco_{rank}"
    return ""


def decided_by(row: dict) -> str:
    """Who decided that the site is a scam, or '' if nobody did with enough confidence."""
    human = row.get("human_verdict") or ""
    if human:
        return "human" if human in HARMFUL else ""
    if row.get("state") != "scam" or (row.get("category") or "") not in HARMFUL:
        return ""
    if row.get("stage") == "kits" and row.get("mode") == "active":
        return "kits"
    if row.get("stage") == "classifier" and row.get("mode") == "active" and row["category"] == "gambling":
        return "classifier"
    deep = reached_bottom(row.get("source"), row.get("depth"), row.get("total"))
    if row.get("confidence") == "high" and (deep or row["category"] == "gambling"):
        return "llm"
    return ""


def rows(db: sqlite3.Connection) -> list[dict]:
    out = []
    for r in db.execute(
            "SELECT s.hostname, s.state, s.registered_domain, s.first_scan, s.tranco_rank, s.uuid, "
            "COALESCE(l.human_verdict, '') AS human_verdict, COALESCE(l.human_verdict, l.category, s.category) AS category, "
            "COALESCE(l.brand, s.brand) AS brand, COALESCE(l.confidence, s.confidence) AS confidence, l.source, "
            "l.depth, l.total, "
            "d.stage, d.mode FROM sites s LEFT JOIN labels l ON l.uuid = s.uuid "
            "LEFT JOIN decisions d ON d.uuid = s.uuid AND d.audit = 0 ORDER BY s.first_scan"):
        r = dict(r)
        who = decided_by(r)
        if who and not guard(r):
            out.append({**r, "decided_by": who, "source_ref": r.get("uuid") or ""})
    return out


def export(db: sqlite3.Connection, fmt: str = "csv", categories: tuple[str, ...] = HARMFUL) -> str:
    items = [{k: r.get(k) or "" for k in FIELDS} for r in rows(db) if r["category"] in categories]
    if fmt == "json":
        return json.dumps(items, ensure_ascii=False, indent=1)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return buf.getvalue()
