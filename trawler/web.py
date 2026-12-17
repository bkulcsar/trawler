"""The local web app: dashboard, review and settings (`trawler web`).

Safety:
- It listens on 127.0.0.1 only and refuses requests with another Host or Origin header (a check
  against DNS rebinding and against other web sites in the same browser).
- Each API request needs the secret token that `trawler web` prints. The page reads it from the
  address (#token=...) and sends it in a header; a screenshot address has it as a parameter.
- The page writes all data with textContent, and shows the URLs of pages as text, never as links.
  The headers forbid other scripts, frames and form targets (Content-Security-Policy).
- The settings that it can change are only the safe ones of trawler.settings.
Do not make it available on a network: it has no user accounts.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import models, paths, review, settings, store
from .config import Config
from .pack import load as load_pack
from .store import reached_bottom

PAGE = Path(__file__).with_name("web.html")
HARMFUL = ("phishing", "lookalike", "gambling", "other_scam")
CLASS = {"benign": "legit", "parked": "legit", "gambling": "casino", "phishing": "scam", "lookalike": "scam",
         "other_scam": "scam"}


def _day(ts: str | None) -> str:
    return (ts or "")[:10]


def store_path() -> Path:
    from .pipeline import STORE_FILE
    return paths.data(STORE_FILE)


def _log_lines(limit: int = 8) -> list[str]:
    """The last warnings and errors of the log."""
    try:
        with open(paths.data("trawler.log"), encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-400:]
    except OSError:
        return []
    return [line.rstrip()[:300] for line in lines if " WARNING " in line or " ERROR " in line][-limit:]


def overview(db: sqlite3.Connection, cfg: Config, days: int = 14) -> dict:
    now = datetime.now(timezone.utc)
    first = (now - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    today = now.strftime("%Y-%m-%d")
    dates = [(now - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days - 1, -1, -1)]
    per = {d: {"date": d, "found": 0, "new": 0, "filtered": 0, "passed": 0, "free": {}, "audit": 0, "layers": {},
               "cost": 0.0, "labels": {"legit": 0, "casino": 0, "scam": 0, "unsure": 0}} for d in dates}

    for day, found, new, cost in db.execute(
            "SELECT substr(started, 1, 10), SUM(found), SUM(new_sites), SUM(cost_usd) FROM runs "
            "WHERE started >= ? GROUP BY 1", (first,)):
        if day in per:
            per[day].update(found=found or 0, new=new or 0)
    for day, state, n in db.execute("SELECT substr(discovered_at, 1, 10), state = 'filtered', COUNT(*) FROM sites "
                                    "WHERE discovered_at >= ? GROUP BY 1, 2", (first,)):
        if day in per:
            per[day]["filtered" if state else "passed"] += n
    for day, stage, decision, mode, audit, n in db.execute(
            "SELECT substr(at, 1, 10), stage, decision, mode, audit, COUNT(*) FROM decisions WHERE at >= ? "
            "GROUP BY 1, 2, 3, 4, 5", (first,)):
        if day in per:
            key = f"{stage}:{decision}:{mode}"
            per[day]["free"][key] = per[day]["free"].get(key, 0) + n
            per[day]["audit"] += n if audit else 0
    for day, level, n, cost in db.execute("SELECT substr(at, 1, 10), level, COUNT(*), SUM(cost_usd) FROM verdicts "
                                          "WHERE at >= ? GROUP BY 1, 2", (first,)):
        if day in per:
            per[day]["layers"][str(level)] = n
            per[day]["cost"] += cost or 0.0
    for day, cat, n in db.execute("SELECT substr(labelled_at, 1, 10), category, COUNT(*) FROM labels "
                                  "WHERE labelled_at >= ? GROUP BY 1, 2", (first,)):
        if day in per:
            per[day]["labels"][CLASS.get(cat, "unsure")] += n

    last = db.execute("SELECT started, finished, note FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    lock = paths.data("trawler.lock")
    lock_age = (now.timestamp() - lock.stat().st_mtime) if lock.exists() else None
    service = {"last_started": last[0] if last else None, "last_finished": last[1] if last else None,
               "last_note": last[2] if last else None, "every_minutes": cfg.source.every_minutes,
               "running_cycle_s": round(lock_age) if lock_age is not None else None,
               "paused": settings.paused(), "problems": _log_lines()}

    by_class: dict[str, int] = {}
    by_source = {"human": 0, "deep": 0, "first": 0}
    refs = 0
    for cat, conf, src, human, depth, total in db.execute(
            "SELECT category, confidence, source, human_verdict, depth, total FROM labels"):
        c = CLASS.get(human or cat, "unsure")
        by_class[c] = by_class.get(c, 0) + 1
        deep = reached_bottom(src, depth, total)
        by_source["human" if human else "deep" if deep else "first"] += 1
        refs += bool(human and human in CLASS) or (deep and conf == "high" and cat in CLASS)
    human_recent = db.execute("SELECT COUNT(*) FROM labels WHERE human_verdict IS NOT NULL AND labelled_at >= ?",
                              ((now - timedelta(days=30)).strftime("%Y-%m-%d"),)).fetchone()[0]
    data = {"labels": by_class, "sources": by_source, "kit_references": refs,
            "rows": db.execute("SELECT COUNT(*) FROM rows").fetchone()[0],
            "open_jobs": db.execute("SELECT COUNT(*) FROM jobs WHERE done IS NULL").fetchone()[0],
            "sites": dict(db.execute("SELECT state, COUNT(*) FROM sites GROUP BY 1").fetchall())}

    state = models.get_state()
    active = state.get("active") or cfg.classifier.model
    model_info = {"active": active or "", "candidate": state.get("candidate", ""),
                  "candidate_since": state.get("candidate_since", ""), "local": models.local_models(),
                  "store": [{k: m.get(k, "") for k in ("name", "pack", "summary")} for m in models.index().get("models", [])],
                  "card": None, "compare": None}
    if active:
        try:
            from .classifier.modelfile import read_card
            card = read_card(models.resolve(active)[0])
            cv = card.get("cross_validation", {})
            model_info["card"] = {"name": card.get("name"), "created": card.get("created"), "data": card.get("data"),
                                  "funnel": cv.get("funnel_random") or cv.get("funnel_all")}
        except Exception as e:   # a missing or unreadable model file
            model_info["card"] = {"error": str(e)[:200]}
    if state.get("candidate"):
        from .training import better, compare
        result = compare(db, state["candidate"], state.get("candidate_since", ""))
        ok, why = better(result, cfg.classifier.max_scam_loss)
        model_info["compare"] = {"result": result, "better": ok, "why": why}

    t = per[today]
    warnings = []
    if cfg.audit.dropped == 0 and cfg.classifier.mode == "active":
        warnings.append("The quality is not measured: the classifier decides alone and no audit sample checks it "
                        "(audit.dropped is 0).")
    if human_recent == 0:
        warnings.append("No human review in the last 30 days: the label quality is not measured.")
    if cfg.classifier.mode != "off" and not active:
        warnings.append("The classifier has no model, so the LLM reads all pages. Train one or use a store model.")
    if cfg.llm.daily_budget_usd and t["cost"] >= 0.9 * cfg.llm.daily_budget_usd:
        warnings.append(f"The LLM cost today is {t['cost']:.2f} USD of the budget of {cfg.llm.daily_budget_usd:.2f} USD.")
    if service["last_finished"] and _day(service["last_finished"]) < (now - timedelta(days=1)).strftime("%Y-%m-%d"):
        warnings.append("No cycle finished in the last day. Is the service running?")

    recent = [dict(zip(("hostname", "category", "brand", "by", "at"), r)) for r in db.execute(
        "SELECT hostname, category, brand, 'llm', labelled_at FROM labels WHERE category IN "
        "('phishing', 'lookalike', 'gambling', 'other_scam') UNION ALL "
        "SELECT d.hostname, s.category, s.brand, d.stage, d.at FROM decisions d JOIN sites s ON s.hostname = d.hostname "
        "WHERE d.mode = 'active' AND d.audit = 0 AND d.decision IN ('scam', 'casino') ORDER BY 5 DESC LIMIT 30")]
    return {
        "config": {"pack": cfg.pack, "profile": cfg.profile, "kits": cfg.kits.mode, "classifier": cfg.classifier.mode,
                   "training": cfg.training.mode, "audit": {"dropped": cfg.audit.dropped, "casino": cfg.audit.casino},
                   "budget": cfg.llm.daily_budget_usd, "pass_on": cfg.llm.pass_on,
                   "layers": [{"name": x.name, "provider": x.provider, "model": x.model, "batch": x.batch}
                              for x in cfg.llm.layers]},
        "settings": {"overlay": settings.load(), "safe": {k: [v[0], list(v[1]) if v[1] else None]
                                                         for k, v in settings.SAFE.items()},
                     "history": settings.history()},
        "service": service, "today": t, "days": [per[d] for d in dates], "data": data, "models": model_info,
        "warnings": warnings, "recent": recent,
    }


def review_items(cfg: Config) -> list[dict]:
    """The review groups of the live store (trawler.review), with the human verdicts."""
    items = review.select([store_path()], load_pack(cfg.pack), 30, 20, 1)
    for it in items:
        it["has_screenshot"] = bool(it.pop("screenshot", ""))
    return items


def make_server(cfg: Config, config_path: str | None, port: int = 8765, token: str | None = None):
    """The web server and its token."""
    token = token or secrets.token_urlsafe(24)
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):   # no request log: the addresses carry the token
            pass

        def _origin_ok(self) -> bool:
            port_s = str(self.server.server_address[1])
            ok = {f"127.0.0.1:{port_s}", f"localhost:{port_s}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in ok and (origin is None or origin.removeprefix("http://") in ok)

        def _token_ok(self, query: dict) -> bool:
            given = self.headers.get("X-Trawler-Token") or (query.get("t") or [""])[0]
            return hmac.compare_digest(given.encode(), token.encode())

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))),
                         ("X-Content-Type-Options", "nosniff"), ("Cache-Control", "no-store"),
                         ("Referrer-Policy", "no-referrer"), ("X-Frame-Options", "DENY"),
                         ("Content-Security-Policy", "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; "
                          "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; "
                          "frame-ancestors 'none'")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _db(self) -> sqlite3.Connection:
            return store.connect(store_path())

        def do_GET(self):  # noqa: N802
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            if not self._origin_ok():
                return self._send(403, b"forbidden", "text/plain")
            if url.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if not self._token_ok(query):
                return self._send(401, b"token needed", "text/plain")
            if url.path == "/api/overview":
                db = self._db()
                try:
                    return self._json(overview(db, settings.effective(config_path)))
                finally:
                    db.close()
            if url.path == "/api/review":
                return self._json({"items": review_items(settings.effective(config_path)),
                                   "verdicts": list(review.VERDICTS)})
            m = re.fullmatch(r"/shot/([0-9A-Za-z-]{8,64})\.png", url.path)
            if m:
                db = self._db()
                try:
                    row = db.execute("SELECT screenshot FROM snapshots WHERE uuid = ?", (m.group(1),)).fetchone()
                finally:
                    db.close()
                if row and row[0]:
                    f = (paths.DATA.parent / row[0]).resolve()
                    if paths.DATA in f.parents and f.is_file():
                        return self._send(200, f.read_bytes(), "image/png")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            url = urlsplit(self.path)
            if not self._origin_ok() or not self._token_ok({}):
                return self._send(403, b"forbidden", "text/plain")
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, b"json only", "text/plain")
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 20_000)) or b"{}")
            except ValueError:
                return self._json({"error": "bad request"}, 400)
            if url.path == "/api/verdict":
                verdict, note = body.get("verdict") or None, str(body.get("note") or "")[:500]
                if verdict is not None and verdict not in review.VERDICTS:
                    return self._json({"error": "unknown verdict"}, 400)
                db = self._db()
                try:
                    n = db.execute("UPDATE labels SET human_verdict = ?, human_note = ? WHERE uuid = ?",
                                   (verdict, note or None, str(body.get("uuid") or ""))).rowcount
                    db.commit()
                finally:
                    db.close()
                return self._json({"ok": True} if n else {"error": "unknown page"}, 200 if n else 404)
            if url.path == "/api/settings":
                try:
                    new = settings.change(config_path, dict(body.get("changes") or {}))
                except settings.SettingsError as e:
                    return self._json({"error": str(e)}, 400)
                return self._json({"ok": True, "overlay": new})
            if url.path == "/api/model/promote":
                try:
                    return self._json({"ok": True, "active": models.promote()})
                except models.ModelError as e:
                    return self._json({"error": str(e)}, 400)
            return self._send(404, b"not found", "text/plain")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler), token
