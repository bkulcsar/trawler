"""Training data for the funnel classifier, from the labeler stores.

Classes (the review decision of 27 Nov 2026: phishing and lookalike are one class):
    scam    phishing, lookalike, other_scam
    casino  gambling
    legit   benign, parked
Pages with no usable label ("unsure", or a human "cannot_tell") are not used.

The label source order is: human verdict, then Sonnet, then Haiku (labels.category is already
Sonnet when Sonnet read the page). The pages of the filter sample are not used: the filter
removed them, so the classifier never sees such pages in live use.

Groups: one group for each registered domain. Scam and casino pages with the same title on
different domains (copies of one kit) are joined into one group, so that a kit is never in
the training set and the test set at the same time.
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ..snapshot import Snapshot
from ..store import reached_bottom
from ..sources.urlscan import to_snapshot

CLASSES = ("legit", "casino", "scam")
CLASS_OF = {"benign": "legit", "parked": "legit", "gambling": "casino",
            "phishing": "scam", "lookalike": "scam", "other_scam": "scam"}
WEIGHT = {"human": 3.0, "deep": 1.5, "first": 1.0}   # deep: the page went through all LLM layers
KIT_TITLE_MIN = 10

# Only search fields of the site: its verdict columns (category, human_verdict) are not features.
SITE_COLUMNS = ("registered_domain", "shared_host", "source", "first_scan", "url", "first_hop", "title",
                "language", "apex_age_days", "tls_issuer", "tls_valid_from", "ip", "asn", "country",
                "tranco_rank")
PAGE_SQL = f"""
SELECT l.uuid, l.hostname, l.category, l.confidence, l.source AS label_source, l.sample,
       l.human_verdict, {{depth}}, {", ".join("s." + c for c in SITE_COLUMNS)}, n.dom_gz, n.result_gz, {{snapshot}}
FROM labels l JOIN sites s ON s.hostname = l.hostname LEFT JOIN snapshots n ON n.uuid = l.uuid
"""


@dataclass
class Page:
    uuid: str
    site: dict                 # the sites row: the urlscan.io search fields
    label: str                 # one of CLASSES
    label_source: str          # human, deep (all LLM layers) or first (fewer layers)
    raw_category: str          # the category before the merge (human verdict if any)
    weight: float
    store: str
    snapshot: Snapshot = field(default_factory=lambda: Snapshot(ref=""))   # the evidence of the scan
    group: int = -1

    @property
    def hostname(self) -> str:
        return self.site["hostname"]

    @property
    def dom(self) -> str | None:
        return self.snapshot.html

    @property
    def random(self) -> bool:
        """From the random language search, not from a brand query: an unbiased sample."""
        return self.site.get("source") == "language"


def label_of(row: dict) -> tuple[str, str, str] | None:
    """(class, label source, raw category), or None if the page has no usable label."""
    if row.get("human_verdict"):
        raw, source = row["human_verdict"], "human"
    else:
        deep = reached_bottom(row["label_source"], row.get("depth"), row.get("total"))
        raw, source = row["category"], ("deep" if deep else "first")
    cls = CLASS_OF.get(raw)
    return (cls, source, raw) if cls else None


def _unzip(blob: bytes | None) -> bytes | None:
    if not blob:
        return None
    try:
        return gzip.decompress(blob)
    except OSError:
        return None


def load(dbs: list[Path], with_content: bool = True) -> list[Page]:
    """The labelled pages of the stores. A host in more than one store: the first store wins."""
    pages: list[Page] = []
    seen: set[str] = set()
    for path in dbs:
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        has_snap = "snapshot_gz" in {r[1] for r in db.execute("PRAGMA table_info(snapshots)")}
        has_depth = "depth" in {r[1] for r in db.execute("PRAGMA table_info(labels)")}
        sql = PAGE_SQL.replace("{snapshot}", "n.snapshot_gz" if has_snap else "NULL AS snapshot_gz")
        sql = sql.replace("{depth}", "l.depth, l.total" if has_depth else "NULL AS depth, NULL AS total")
        if not with_content:   # the saved pages are large: read them only when they are needed
            sql = sql.replace("n.dom_gz, n.result_gz, n.snapshot_gz", "NULL AS dom_gz, NULL AS result_gz, NULL AS snapshot_gz")
            sql = sql.replace("n.dom_gz, n.result_gz, NULL AS snapshot_gz", "NULL AS dom_gz, NULL AS result_gz, NULL AS snapshot_gz")
        for row in db.execute(sql + " ORDER BY s.first_scan, l.uuid"):
            row = dict(row)
            if row["hostname"] in seen or row.get("sample") == "filter_sample":
                continue
            lab = label_of(row)
            if not lab:
                continue
            seen.add(row["hostname"])
            dom_b, res_b, snap_b = (_unzip(row.pop(k)) for k in ("dom_gz", "result_gz", "snapshot_gz"))
            html = dom_b.decode("utf-8", errors="replace") if dom_b else None
            try:
                if snap_b:   # a store of the trawler pipeline: the neutral snapshot
                    snap = Snapshot.from_json(json.loads(snap_b), html)
                else:        # a store of the first version: the urlscan.io result
                    snap = to_snapshot(json.loads(res_b) if res_b else {}, html, row["uuid"])
            except ValueError:
                snap = Snapshot(ref=row["uuid"], html=html)
            pages.append(Page(uuid=row["uuid"], site=row, label=lab[0], label_source=lab[1],
                              raw_category=lab[2], weight=WEIGHT[lab[1]], store=path.name, snapshot=snap))
        db.close()
    assign_groups(pages)
    return pages


def kit_title(title: str | None) -> str:
    t = re.sub(r"\d+", "0", (title or "").lower())
    return " ".join(t.split())


def assign_groups(pages: list[Page]) -> None:
    """Union of the registered domain and, for scam and casino pages, the kit title."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for p in pages:
        dom = "d:" + (p.site.get("registered_domain") or p.hostname)
        find(dom)
        title = kit_title(p.site.get("title"))
        if p.label != "legit" and len(title) >= KIT_TITLE_MIN:
            union(dom, "t:" + title)
    ids: dict[str, int] = {}
    for p in pages:
        root = find("d:" + (p.site.get("registered_domain") or p.hostname))
        p.group = ids.setdefault(root, len(ids))


def load_snapshot(path: Path, uuid: str) -> Snapshot:
    """The saved snapshot of one scan of a store (read-only), or an empty one."""
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        cols = {r[1] for r in db.execute("PRAGMA table_info(snapshots)")}
        row = db.execute(f"SELECT dom_gz, result_gz, {'snapshot_gz' if 'snapshot_gz' in cols else 'NULL'} "
                         "FROM snapshots WHERE uuid = ?", (uuid,)).fetchone()
    finally:
        db.close()
    if not row:
        return Snapshot(ref=uuid)
    dom_b, res_b, snap_b = (_unzip(x) for x in row)
    html = dom_b.decode("utf-8", errors="replace") if dom_b else None
    try:
        if snap_b:
            return Snapshot.from_json(json.loads(snap_b), html)
        return to_snapshot(json.loads(res_b) if res_b else {}, html, uuid)
    except ValueError:
        return Snapshot(ref=uuid, html=html)
