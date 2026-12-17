"""The read queries of the web app. Each function takes a read-only connection and returns plain
data (dicts, lists) for JSON. Collected content (titles, text, hostnames) is returned as data;
the browser shows it only as text."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone

from .. import store

SEEN = "COALESCE(s.first_scan, s.discovered_at)"   # the scan time of the page (backfill: not the search time)
OPEN_STATES = ("new", "pending", "llm_wait", "llm_running")
FINAL_STATES = ("done", "filtered")
SORTABLE = {"seen": SEEN, "hostname": "s.hostname", "class": "s.final_class", "category": "s.category",
            "brand": "COALESCE(s.brand, s.brand_hint)", "confidence": "c.top", "source": "s.final_source",
            "state": "s.state", "campaign": "s.campaign_id"}


def day_range(start: str | None, end: str | None, days: int = 7) -> tuple[str, str]:
    """[start, end) as ISO strings. start and end are YYYY-MM-DD days (end included)."""
    today = datetime.now(timezone.utc).date()
    try:
        e = datetime.strptime(end, "%Y-%m-%d").date() if end else today
    except ValueError:
        e = today
    try:
        s = datetime.strptime(start, "%Y-%m-%d").date() if start else e - timedelta(days=days - 1)
    except ValueError:
        s = e - timedelta(days=days - 1)
    if s > e:
        s, e = e, s
    return s.isoformat(), (e + timedelta(days=1)).isoformat()


def _q(db: sqlite3.Connection, sql: str, args=()) -> list[dict]:
    return [dict(r) for r in db.execute(sql, args)]


def _one(db: sqlite3.Connection, sql: str, args=()):
    return db.execute(sql, args).fetchone()


def overview(db: sqlite3.Connection, start: str, end: str, cfg, worker_state: dict | None) -> dict:
    r = _one(db, f"""SELECT COUNT(*) AS discovered,
        SUM(s.state IN ('done', 'filtered')) AS processed,
        SUM(s.final_class = 'scam') AS scam,
        SUM(s.category IN ('phishing', 'lookalike')) AS phishing_lookalike,
        SUM(s.final_class = 'scam' AND s.category NOT IN ('phishing', 'lookalike')) AS other_scam,
        SUM(s.final_class = 'gambling') AS gambling,
        SUM(s.final_class = 'legit') AS legit,
        SUM(s.final_class = 'unsure' AND s.state = 'done') AS unsure,
        SUM(s.state IN ('new', 'pending', 'llm_wait', 'llm_running') AND COALESCE(s.error, '') = '') AS pending,
        SUM(s.state IN ('new', 'pending', 'llm_wait', 'llm_running') AND COALESCE(s.error, '') != '') AS failed,
        SUM(s.final_source = 'filter') AS by_filter, SUM(s.final_source = 'kit') AS by_kit,
        SUM(s.final_source = 'hybrid') AS by_hybrid, SUM(s.final_source = 'llm') AS by_llm,
        SUM(s.final_source = 'human') AS by_human, SUM(s.holdout_window = 1) AS holdout_window
        FROM sites s WHERE {SEEN} >= ? AND {SEEN} < ?""", (start, end))
    totals = {k: (r[k] or 0) for k in r.keys()}
    c = _one(db, f"""SELECT COUNT(*) AS n, SUM(c.route = 'local') AS local, SUM(c.route = 'llm') AS llm,
        SUM(c.audit) AS audit, AVG(c.ms_s3) AS ms_s3, AVG(c.ms_bert) AS ms_bert
        FROM classifications c JOIN sites s ON s.uuid = c.uuid WHERE {SEEN} >= ? AND {SEEN} < ?""", (start, end))
    hybrid = {"pages": c["n"] or 0, "local": c["local"] or 0, "referred": c["llm"] or 0, "audit": c["audit"] or 0,
              "ms_s3": round(c["ms_s3"] or 0, 1), "ms_bert": round(c["ms_bert"] or 0, 1)}
    hybrid["local_share"] = hybrid["local"] / hybrid["pages"] if hybrid["pages"] else None
    hybrid["referral_share"] = hybrid["referred"] / hybrid["pages"] if hybrid["pages"] else None
    decided = totals["by_filter"] + totals["by_kit"] + totals["by_hybrid"] + totals["by_llm"]
    totals["without_llm_share"] = ((totals["by_filter"] + totals["by_kit"] + totals["by_hybrid"]) / decided
                                   if decided else None)
    usage = _q(db, """SELECT provider, model, COUNT(*) AS requests, SUM(error != '') AS errors,
        SUM(input_tokens) AS input_tokens, SUM(output_tokens) AS output_tokens,
        SUM(COALESCE(cache_read_tokens, 0)) AS cache_read_tokens, ROUND(SUM(cost_usd), 4) AS cost_usd
        FROM verdicts WHERE at >= ? AND at < ? GROUP BY provider, model ORDER BY cost_usd DESC""", (start, end))
    days = _q(db, f"""SELECT substr({SEEN}, 1, 10) AS day, COUNT(*) AS discovered,
        SUM(s.final_class = 'scam') AS scam, SUM(s.final_class = 'gambling') AS gambling,
        SUM(s.final_class = 'legit') AS legit, SUM(s.final_class = 'unsure' AND s.state = 'done') AS unsure,
        SUM(s.state NOT IN ('done', 'filtered')) AS open
        FROM sites s WHERE {SEEN} >= ? AND {SEEN} < ? GROUP BY 1 ORDER BY 1""", (start, end))
    referred = {r["day"]: r for r in _q(db, f"""SELECT substr({SEEN}, 1, 10) AS day, COUNT(*) AS hybrid,
        SUM(c.route = 'llm') AS referred FROM classifications c JOIN sites s ON s.uuid = c.uuid
        WHERE {SEEN} >= ? AND {SEEN} < ? GROUP BY 1""", (start, end))}
    cost = {r["day"]: r["cost"] for r in _q(db, """SELECT substr(at, 1, 10) AS day, ROUND(SUM(cost_usd), 4) AS cost
        FROM verdicts WHERE at >= ? AND at < ? GROUP BY 1""", (start, end))}
    trend = _fill_days(start, end, days, referred, cost)
    brands = _q(db, f"""SELECT COALESCE(NULLIF(s.brand, ''), NULLIF(s.brand_hint, ''), '(no brand)') AS brand,
        COUNT(*) AS sites FROM sites s WHERE s.final_class = 'scam' AND {SEEN} >= ? AND {SEEN} < ?
        GROUP BY 1 ORDER BY 2 DESC LIMIT 8""", (start, end))
    camps = _q(db, f"""SELECT cp.id, cp.final_class, cp.sites, cp.brands, cp.last_seen, COUNT(s.hostname) AS in_range
        FROM campaigns cp JOIN sites s ON s.campaign_id = cp.id WHERE {SEEN} >= ? AND {SEEN} < ?
        GROUP BY cp.id ORDER BY in_range DESC, cp.sites DESC LIMIT 6""", (start, end))
    for cp in camps:
        cp["brands"] = _top_key(cp["brands"])
    latest = _q(db, f"""SELECT s.hostname, s.final_class, s.category, COALESCE(NULLIF(s.brand, ''), s.brand_hint) AS brand,
        s.final_source, {SEEN} AS seen FROM sites s WHERE s.final_class IN ('scam', 'gambling')
        ORDER BY s.verified_at DESC LIMIT 8""")
    return {"range": {"start": start, "end": end}, "totals": totals, "hybrid": hybrid, "usage": usage,
            "budget": budget(db, cfg), "trend": trend, "brands": brands, "campaigns": camps, "latest": latest,
            "health": health(db, worker_state)}


def _top_key(js: str | None) -> str:
    try:
        d = json.loads(js or "{}")
    except ValueError:
        return ""
    return max(d, key=d.get) if d else ""


def _fill_days(start: str, end: str, days: list[dict], referred: dict, cost: dict) -> list[dict]:
    by = {d["day"]: d for d in days}
    out = []
    d0 = datetime.strptime(start, "%Y-%m-%d").date()
    d1 = datetime.strptime(end, "%Y-%m-%d").date()
    while d0 < d1:
        k = d0.isoformat()
        row = by.get(k, {"day": k, "discovered": 0, "scam": 0, "gambling": 0, "legit": 0, "unsure": 0, "open": 0})
        row = {key: (v or 0) if key != "day" else v for key, v in row.items()}
        ref = referred.get(k, {})
        row["hybrid"], row["referred"] = ref.get("hybrid") or 0, ref.get("referred") or 0
        row["cost_usd"] = cost.get(k) or 0.0
        out.append(row)
        d0 += timedelta(days=1)
    return out


def budget(db: sqlite3.Connection, cfg) -> dict:
    now = datetime.now(timezone.utc)
    day, month = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-01")
    spent = lambda since: float(_one(db, "SELECT COALESCE(SUM(cost_usd), 0) FROM verdicts WHERE at >= ?", (since,))[0])  # noqa: E731
    searches = float(_one(db, "SELECT COALESCE(SUM(searches), 0) FROM runs WHERE started >= ?", (day,))[0])
    real = _one(db, "SELECT COUNT(*) FROM verdicts WHERE provider NOT IN ('replay', '')")[0]
    return {"llm_enabled": cfg.llm.enabled, "day_usd": round(spent(day), 4), "day_limit_usd": cfg.llm.daily_budget_usd,
            "month_usd": round(spent(month), 4), "month_limit_usd": cfg.llm.monthly_budget_usd,
            "searches_today": int(searches), "searches_limit": cfg.source.searches_per_day,
            "replay_only": real == 0}


def health(db: sqlite3.Connection, worker_state: dict | None) -> dict:
    h = store.health(db)
    for comp in ("collector", "filter", "classifier", "llm", "worker"):
        h.setdefault(comp, {"component": comp, "status": "unknown", "detail": "no report yet", "since": None,
                            "at": None, "until": None})
    return {"components": h, "worker": worker_state}


def sites(db: sqlite3.Connection, p: dict) -> dict:
    where, args = [], []
    if p.get("q"):
        where.append("(s.hostname LIKE ? OR s.title LIKE ? OR s.registered_domain LIKE ?)")
        like = f"%{p['q'][:100]}%"
        args += [like, like, like]
    for key, col in (("class", "s.final_class"), ("category", "s.category"), ("state", "s.state"),
                     ("decided_by", "s.final_source"), ("source", "s.source")):
        if p.get(key):
            vals = p[key].split(",")[:10]
            where.append(f"{col} IN ({','.join('?' * len(vals))})")
            args += vals
    if p.get("brand"):
        where.append("COALESCE(NULLIF(s.brand, ''), s.brand_hint) = ?")
        args.append(p["brand"])
    if p.get("campaign"):
        where.append("s.campaign_id = ?")
        args.append(int(p["campaign"]))
    if p.get("route"):
        where.append("c.route = ?")
        args.append(p["route"])
    if p.get("failed") == "1":
        where.append("s.state IN ('new', 'pending', 'llm_wait', 'llm_running') AND COALESCE(s.error, '') != ''")
    if p.get("reviewed") == "1":
        where.append("s.final_source = 'human'")
    if p.get("start") or p.get("end"):
        start, end = day_range(p.get("start"), p.get("end"), 3650)
        where.append(f"{SEEN} >= ? AND {SEEN} < ?")
        args += [start, end]
    sql_where = ("WHERE " + " AND ".join(where)) if where else ""
    sort = SORTABLE.get(p.get("sort") or "seen", SEEN)
    direction = "ASC" if p.get("dir") == "asc" else "DESC"
    size = max(10, min(int(p.get("size") or 50), 200))
    page = max(1, int(p.get("page") or 1))
    base = f"FROM sites s LEFT JOIN classifications c ON c.uuid = s.uuid LEFT JOIN campaigns cp ON cp.id = s.campaign_id {sql_where}"
    total = _one(db, f"SELECT COUNT(*) {base}", args)[0]
    rows = _q(db, f"""SELECT s.hostname, {SEEN} AS seen, s.state, s.final_class, s.category, s.final_source,
        COALESCE(NULLIF(s.brand, ''), s.brand_hint, '') AS brand, s.confidence, c.top, c.route, c.p_scam, c.p_casino,
        s.source, s.campaign_id, cp.sites AS campaign_sites, s.error, s.title, s.machine_class, s.holdout_window
        {base} ORDER BY {sort} {direction} NULLS LAST, s.hostname LIMIT ? OFFSET ?""",
                  args + [size, (page - 1) * size])
    return {"total": total, "page": page, "size": size, "rows": rows}


def facets(db: sqlite3.Connection) -> dict:
    return {
        "brands": [r[0] for r in db.execute(
            "SELECT b FROM (SELECT COALESCE(NULLIF(brand, ''), brand_hint) AS b, COUNT(*) AS n FROM sites "
            "WHERE final_class IN ('scam', 'gambling') GROUP BY 1) WHERE b IS NOT NULL AND b != '' "
            "ORDER BY n DESC LIMIT 200")],
        "sources": [r[0] for r in db.execute("SELECT DISTINCT source FROM sites WHERE source IS NOT NULL AND source != '' "
                                             "ORDER BY 1 LIMIT 50")],
        "categories": list(store.CATEGORIES)}


def site(db: sqlite3.Connection, host: str, evidence_of) -> dict | None:
    row = _one(db, "SELECT * FROM sites WHERE hostname = ?", (host,))
    if row is None:
        return None
    s = dict(row)
    uuid = s.get("uuid") or ""
    out = {"site": s}
    c = _one(db, "SELECT * FROM classifications WHERE uuid = ?", (uuid,))
    out["classification"] = dict(c) if c else None
    out["kit"] = [dict(r) | {"ref_host": (_one(db, "SELECT hostname FROM kit_refs WHERE uuid = ?", (r["kit_ref"],)) or
                                           _one(db, "SELECT hostname FROM sites WHERE uuid = ?", (r["kit_ref"],)) or [""])[0]}
                  for r in db.execute("SELECT * FROM decisions WHERE uuid = ? AND stage = 'kits'", (uuid,))]
    out["verdicts"] = _q(db, "SELECT layer, provider, model, level, category, confidence, brand, asks_for, reasons, "
                             "error, input_tokens, output_tokens, cost_usd, seconds, at FROM verdicts "
                             "WHERE hostname = ? ORDER BY id", (host,))
    for v in out["verdicts"]:
        for k in ("reasons", "asks_for"):
            try:
                v[k] = json.loads(v[k]) if v[k] else []
            except ValueError:
                v[k] = [v[k]]
    lab = _one(db, "SELECT * FROM labels WHERE uuid = ?", (uuid or host,))
    out["label"] = dict(lab) if lab else None
    out["events"] = _q(db, "SELECT stage, status, detail, at FROM events WHERE hostname = ? ORDER BY id", (host,))
    out["reviews"] = _q(db, "SELECT category, final_class, note, before_class, before_category, before_source, at "
                            "FROM reviews WHERE hostname = ? ORDER BY id DESC", (host,))
    camp = _one(db, "SELECT * FROM campaigns WHERE id = ?", (s.get("campaign_id"),)) if s.get("campaign_id") else None
    out["campaign"] = dict(camp) if camp else None
    if camp:
        out["campaign"]["members"] = _q(db, "SELECT hostname, final_class FROM sites WHERE campaign_id = ? "
                                            "AND hostname != ? ORDER BY first_scan LIMIT 12", (camp["id"], host))
    feats = _one(db, "SELECT features FROM rows WHERE uuid = ?", (uuid,)) if uuid else None
    out["features"] = json.loads(feats[0]) if feats and feats[0] else None
    snap_row = _one(db, "SELECT screenshot, saved_at, dom_gz IS NOT NULL AS has_dom FROM snapshots WHERE uuid = ?",
                    (uuid,)) if uuid else None
    out["screenshot"] = bool(snap_row and snap_row["screenshot"])
    out["evidence"] = evidence_of(db, s) if snap_row and snap_row["has_dom"] else None
    return out


def campaigns(db: sqlite3.Connection, p: dict) -> dict:
    where, args = [], []
    if p.get("class"):
        where.append("final_class = ?")
        args.append(p["class"])
    if p.get("q"):
        where.append("(brands LIKE ? OR key LIKE ? OR links LIKE ?)")
        args += [f"%{p['q'][:100]}%"] * 3
    sort = {"sites": "sites", "last_seen": "last_seen", "first_seen": "first_seen", "domains": "domains"}.get(
        p.get("sort") or "sites", "sites")
    rows = _q(db, f"SELECT * FROM campaigns {'WHERE ' + ' AND '.join(where) if where else ''} "
                  f"ORDER BY {sort} {'ASC' if p.get('dir') == 'asc' else 'DESC'}, id LIMIT 500", args)
    for r in rows:
        for k in ("categories", "brands", "links"):
            try:
                r[k] = json.loads(r[k] or "null")
            except ValueError:
                r[k] = None
    return {"rows": rows}


def campaign(db: sqlite3.Connection, cid: int) -> dict | None:
    r = _one(db, "SELECT * FROM campaigns WHERE id = ?", (cid,))
    if r is None:
        return None
    out = dict(r)
    for k in ("categories", "brands", "links"):
        out[k] = json.loads(out[k] or "null")
    out["members"] = _q(db, f"""SELECT s.hostname, {SEEN} AS seen, s.final_class, s.category, s.final_source,
        COALESCE(NULLIF(s.brand, ''), s.brand_hint, '') AS brand, s.registered_domain, s.title, s.ip, s.asn,
        s.country, d.kit_ref IS NOT NULL AS kit_copy FROM sites s
        LEFT JOIN decisions d ON d.uuid = s.uuid AND d.stage = 'kits'
        WHERE s.campaign_id = ? ORDER BY s.first_scan""", (cid,))
    return out


def reviews(db: sqlite3.Connection, limit: int = 200) -> dict:
    rows = _q(db, """SELECT r.id, r.hostname, r.category, r.final_class, r.note, r.before_class, r.before_category,
        r.before_source, r.at, s.machine_class, s.machine_source FROM reviews r LEFT JOIN sites s
        ON s.hostname = r.hostname ORDER BY r.id DESC LIMIT ?""", (limit,))
    queue = _q(db, f"""SELECT s.hostname, {SEEN} AS seen, s.final_class, s.category, s.final_source,
        COALESCE(NULLIF(s.brand, ''), s.brand_hint, '') AS brand, c.top, s.title FROM sites s
        LEFT JOIN classifications c ON c.uuid = s.uuid
        WHERE s.state = 'done' AND COALESCE(s.final_source, '') != 'human' AND (s.final_class = 'unsure'
        OR (s.final_class IN ('scam', 'gambling') AND s.final_source IN ('hybrid', 'kit')))
        ORDER BY s.final_class = 'unsure' DESC, {SEEN} DESC LIMIT 100""")
    return {"reviews": rows, "suggested": queue}


def system(db: sqlite3.Connection, cfg, worker_state: dict | None) -> dict:
    queue = {r["state"]: r["n"] for r in _q(db, "SELECT state, COUNT(*) AS n FROM sites GROUP BY state")}
    errors = _q(db, """SELECT hostname, state, error, llm_attempts, updated_at FROM sites
        WHERE COALESCE(error, '') != '' AND state NOT IN ('done', 'filtered') ORDER BY updated_at DESC LIMIT 50""")
    stuck = _one(db, "SELECT COUNT(*) FROM sites WHERE state = 'llm_wait' AND COALESCE(llm_attempts, 0) >= ?",
                 (cfg.llm.max_attempts,))[0]
    events = _q(db, "SELECT hostname, stage, status, detail, at FROM events WHERE status IN ('error', 'wait') "
                    "ORDER BY id DESC LIMIT 50")
    runs = _q(db, "SELECT id, started, finished, searches, found, new_sites, classified, referred, verified, "
                  "errors, cost_usd, seconds, note FROM runs ORDER BY id DESC LIMIT 30")
    since = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
    perf = _one(db, """SELECT COUNT(*) AS pages, AVG(ms_s3) AS s3, AVG(ms_bert) AS bert, MAX(ms_bert) AS bert_max
        FROM classifications WHERE at >= ?""", (since,))
    hourly = _q(db, """SELECT substr(at, 1, 13) AS hour, COUNT(*) AS pages, ROUND(AVG(ms_s3 + ms_bert), 1) AS ms
        FROM classifications WHERE at >= ? GROUP BY 1 ORDER BY 1""", (since,))
    return {"queue": queue, "stuck_llm": stuck, "errors": errors, "error_events": events, "runs": runs,
            "performance": {"pages_24h": perf["pages"] or 0, "ms_s3": round(perf["s3"] or 0, 1),
                            "ms_bert": round(perf["bert"] or 0, 1), "ms_bert_max": round(perf["bert_max"] or 0, 1),
                            "hourly": hourly},
            "budget": budget(db, cfg), "health": health(db, worker_state)}
