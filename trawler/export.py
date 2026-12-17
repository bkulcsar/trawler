"""Export: the harmful sites (CSV or JSON), and the human reviews (JSON lines, for future datasets).
Trawler does not report or publish anything itself.

Sites: a site is in the export when its final class is scam or gambling. The column decided_by
says who decided it: human, llm, kit or hybrid. The export can require some deciders only.
Guards: an IP address (one address can serve many sites) and a domain in the Tranco top 100,000
are never exported. The export has hostnames only, never paths or queries: a link from an SMS
can contain personal data.

Reviews: each correction with the earlier verdict, the machine verdict, the model probabilities
and the time. The reviews of pages in the research holdout window are left out by default, so
that they cannot go into a training set by mistake.
"""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import sqlite3

HARMFUL_CLASSES = ("scam", "gambling")
DECIDERS = ("human", "llm", "kit", "hybrid")
TRANCO_GUARD = 100_000
FIELDS = ["hostname", "final_class", "category", "brand", "decided_by", "confidence", "first_scan",
          "registered_domain", "campaign_id", "source_ref"]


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


def rows(db: sqlite3.Connection, deciders: tuple[str, ...] = DECIDERS,
         classes: tuple[str, ...] = HARMFUL_CLASSES) -> list[dict]:
    out = []
    marks_c, marks_d = ",".join("?" * len(classes)), ",".join("?" * len(deciders))
    for r in db.execute(
            "SELECT hostname, final_class, COALESCE(category, '') AS category, COALESCE(brand, brand_hint, '') AS brand, "
            f"final_source AS decided_by, confidence, first_scan, registered_domain, campaign_id, uuid AS source_ref, "
            f"tranco_rank FROM sites WHERE final_class IN ({marks_c}) AND final_source IN ({marks_d}) "
            "ORDER BY first_scan", (*classes, *deciders)):
        r = dict(r)
        if not guard(r):
            out.append(r)
    return out


def export(db: sqlite3.Connection, fmt: str = "csv", deciders: tuple[str, ...] = DECIDERS,
           classes: tuple[str, ...] = HARMFUL_CLASSES) -> str:
    items = [{k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS} for r in rows(db, deciders, classes)]
    if fmt == "json":
        return json.dumps(items, ensure_ascii=False, indent=1)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return buf.getvalue()


def export_reviews(db: sqlite3.Connection, include_holdout: bool = False) -> str:
    out = []
    for r in db.execute(
            "SELECT r.*, s.machine_class, s.machine_source, s.machine_category, s.first_scan, "
            "c.model, c.variant, c.p_legit, c.p_casino, c.p_scam, c.route FROM reviews r "
            "LEFT JOIN sites s ON s.hostname = r.hostname LEFT JOIN classifications c ON c.uuid = r.uuid "
            "ORDER BY r.id"):
        r = dict(r)
        if r["holdout_window"] and not include_holdout:
            continue
        out.append(json.dumps(r, ensure_ascii=False))
    return "\n".join(out) + ("\n" if out else "")
