"""Campaigns: groups of related harmful sites (scam or gambling).

Two harmful sites are in one campaign when they share one of these links:
  domain   the same registered domain (not on a shared hosting platform: there, many unrelated
           people have sites under one domain)
  title    the same normalized title of at least 10 characters (digits become 0), as in the
           research grouping (classifier.dataset.assign_groups)
  kit      the kit memory matched both to the same confirmed page, or one to the other
A campaign needs at least 2 sites. The groups are made again after each cycle (a few
milliseconds for thousands of sites), so a reclassified site leaves its group at once.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter

from .store import now

TITLE_MIN = 10


def kit_title(title: str | None) -> str:
    t = re.sub(r"\d+", "0", (title or "").lower())
    return " ".join(t.split())


def rebuild(db: sqlite3.Connection) -> dict:
    rows = [dict(r) for r in db.execute(
        "SELECT s.hostname, s.uuid, s.registered_domain, s.shared_host, s.title, s.final_class, s.category, s.brand, "
        "s.brand_hint, s.discovered_at, s.first_scan, d.kit_ref FROM sites s "
        "LEFT JOIN decisions d ON d.uuid = s.uuid AND d.stage = 'kits' "
        "WHERE s.final_class IN ('scam', 'gambling')")]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    uuid_host = {r["uuid"]: r["hostname"] for r in rows if r["uuid"]}
    for r in rows:
        node = "h:" + r["hostname"]
        find(node)
        if r["registered_domain"] and not r["shared_host"]:
            union(node, "d:" + r["registered_domain"])
        t = kit_title(r["title"])
        if len(t) >= TITLE_MIN:
            union(node, "t:" + t)
        if r["kit_ref"]:
            ref = uuid_host.get(r["kit_ref"])
            union(node, "h:" + ref if ref else "k:" + r["kit_ref"])
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(find("h:" + r["hostname"]), []).append(r)
    db.execute("UPDATE sites SET campaign_id = NULL WHERE campaign_id IS NOT NULL")
    keep = set()
    for root, members in groups.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m["first_scan"] or "", m["hostname"]))
        key = members[0]["hostname"]
        doms = Counter(m["registered_domain"] for m in members if m["registered_domain"] and not m["shared_host"])
        titles = Counter(t for t in (kit_title(m["title"]) for m in members) if len(t) >= TITLE_MIN)
        shown = {}   # the normalized title -> the real title of the first member (for the web app)
        for m in members:
            shown.setdefault(kit_title(m["title"]), " ".join((m["title"] or "").split()))
        links = ([f"same domain ({d})" for d, n in doms.items() if n > 1][:3]
                 + [f"same title ({shown[t][:60]})" for t, n in titles.items() if n > 1][:3]
                 + (["kit copy"] if any(m["kit_ref"] for m in members) else []))
        classes = Counter(m["final_class"] for m in members)
        cats = Counter(m["category"] for m in members if m["category"])
        brands = Counter((m["brand"] or m["brand_hint"]) for m in members if (m["brand"] or m["brand_hint"]))
        seen = [m["first_scan"] or m["discovered_at"] or "" for m in members]
        row = (classes.most_common(1)[0][0], json.dumps(dict(cats)), json.dumps(dict(brands), ensure_ascii=False),
               len(members), len({m["registered_domain"] or m["hostname"] for m in members}), min(seen), max(seen),
               json.dumps(links), now(), key)
        cur = db.execute("UPDATE campaigns SET final_class = ?, categories = ?, brands = ?, sites = ?, domains = ?, "
                         "first_seen = ?, last_seen = ?, links = ?, updated = ? WHERE key = ?", row)
        if cur.rowcount == 0:
            db.execute("INSERT INTO campaigns (final_class, categories, brands, sites, domains, first_seen, last_seen, "
                       "links, updated, key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row)
        cid = db.execute("SELECT id FROM campaigns WHERE key = ?", (key,)).fetchone()[0]
        keep.add(cid)
        db.executemany("UPDATE sites SET campaign_id = ? WHERE hostname = ?", [(cid, m["hostname"]) for m in members])
    if keep:
        db.execute(f"DELETE FROM campaigns WHERE id NOT IN ({','.join(str(i) for i in keep)})")
    else:
        db.execute("DELETE FROM campaigns")
    db.commit()
    return {"campaigns": len(keep), "harmful_sites": len(rows)}
