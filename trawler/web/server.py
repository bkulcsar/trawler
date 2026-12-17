"""The web app and the service process: one HTTP server (a thread for each request) and the worker.

Safety:
- Login with one password from the environment (web.password_env, TRAWLER_WEB_PASSWORD). Without a
  password the app listens only on 127.0.0.1 (a development computer).
- The session cookie is HttpOnly and SameSite=Strict. Each POST must have the X-Trawler header
  and, if the browser sends one, an Origin of this server (no cross-site requests).
- Five wrong passwords from one address in 10 minutes: that address waits 10 minutes.
- Strict Content-Security-Policy: only the scripts and styles of this app; no inline script, no
  frames, no external resources. The collected content is shown only as text (textContent).
  Screenshots are PNG files from the data folder, never a URL of a collected page.
- The API never gives keys, environment values or file paths of secrets (Config.public()).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
import signal
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .. import __version__, evidence as evidence_mod, paths, settings, store, sysinfo
from ..config import Config
from . import queries

log = logging.getLogger("trawler")

STATIC = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/app.css": ("app.css", "text/css; charset=utf-8"), "/favicon.svg": ("favicon.svg", "image/svg+xml")}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
       "font-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
COOKIE = "trawler_session"
MAX_BODY = 64 * 1024
LOGIN_WINDOW_S, LOGIN_MAX = 600, 5
HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]{1,253}$")
LOOPBACK = ("127.0.0.1", "::1", "localhost")


class App:
    """The state that the request threads share."""

    def __init__(self, cfg: Config, config_path: str | None, worker=None) -> None:
        self.cfg, self.config_path, self.worker = cfg, config_path, worker
        self.worker_thread: threading.Thread | None = None
        self.password = os.environ.get(cfg.web.password_env, "")
        self.sessions: dict[str, float] = {}
        self.failures: dict[str, list[float]] = {}
        self.lock = threading.Lock()
        self.started = time.time()
        self.db_path = paths.data("trawler.db")

    def config(self) -> Config:
        try:
            self.cfg = settings.effective(self.config_path)
        except Exception as e:   # keep the last good config
            log.warning("web: the config is not read again: %s", e)
        return self.cfg

    def ro(self) -> sqlite3.Connection:
        return store.connect(self.db_path, readonly=True)

    def rw(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    # --- sessions ---
    def new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        with self.lock:
            now = time.time()
            self.sessions = {t: exp for t, exp in self.sessions.items() if exp > now}
            self.sessions[token] = now + self.cfg.web.session_hours * 3600
        return token

    def valid(self, token: str | None) -> bool:
        if not self.password:
            return True
        if not token:
            return False
        with self.lock:
            exp = self.sessions.get(token)
            return bool(exp and exp > time.time())

    def end_session(self, token: str | None) -> None:
        with self.lock:
            self.sessions.pop(token or "", None)

    def login_blocked(self, ip: str) -> bool:
        with self.lock:
            now = time.time()
            recent = [t for t in self.failures.get(ip, []) if now - t < LOGIN_WINDOW_S]
            self.failures[ip] = recent
            return len(recent) >= LOGIN_MAX

    def login_failed(self, ip: str) -> None:
        with self.lock:
            self.failures.setdefault(ip, []).append(time.time())

    def worker_state(self) -> dict | None:
        if self.worker is None:
            return {"running": False, "mode": "web only (no worker in this process)"}
        st = dict(self.worker.state)
        st["paused"] = settings.paused()
        st["model_loaded"] = self.worker.hybrid is not None
        st["model_error"] = self.worker.hybrid_error
        return st

    def model_info(self) -> dict:
        from .. import hybrid
        cfg = self.cfg
        out = {"folder_name": cfg.model_folder().name, "variant": cfg.hybrid.variant, "threads": cfg.hybrid.threads}
        try:
            m = hybrid.read_manifest(cfg.model_folder())
            out.update({"name": m["name"], "created": m.get("created"), "classes": m.get("classes"),
                        "cutoff": m["routing"]["cutoff"], "routing": m["routing"].get("rule"),
                        "s3": {k: m["s3"].get(k) for k in ("variant", "seed", "feature_version", "sha256", "size")},
                        "bert": {"checkpoint": m["bert"].get("checkpoint"), "seed": m["bert"].get("seed"),
                                 "input_form_version": m["bert"].get("input_form_version"),
                                 "variants": {k: {"sha256": v.get("sha256"), "size": v.get("size")}
                                              for k, v in m["bert"]["variants"].items()}},
                        "runtime": m.get("runtime"), "verification": m.get("verification")})
        except Exception as e:
            out["error"] = str(e)
        if self.worker is not None and self.worker.hybrid is not None:
            out["loaded"] = self.worker.hybrid.info()
        return out


def evidence_of(db: sqlite3.Connection, site: dict) -> dict | None:
    """The page text, forms and links of the saved page, and the facts of the scan. Only data."""
    snap = store.load_snapshot(db, site.get("uuid") or "")
    if snap is None:
        return None
    ev = evidence_mod.build(site, site.get("registered_domain") or site["hostname"], bool(site.get("shared_host")),
                            snap.html)
    return {"dom_available": ev.dom_available, "text": ev.text[:6000], "description": ev.description,
            "inputs": ev.inputs[:40], "form_hosts": ev.form_hosts[:20], "link_hosts": ev.link_hosts[:40],
            "url_path": ev.url_path, "proxied_origin": ev.proxied_origin,
            "scan": {"url": snap.url, "first_url": snap.first_url, "redirected": snap.redirected,
                     "status": snap.status, "mime": snap.mime, "server": snap.server, "ip": snap.ip, "asn": snap.asn,
                     "country": snap.country, "scan_time": snap.scan_time, "tls_issuer": snap.tls_issuer,
                     "tls_valid_from": snap.tls_valid_from, "tls_age_days": snap.tls_age_days,
                     "tls_valid_days": snap.tls_valid_days, "domain_age_days": snap.domain_age_days,
                     "apex_age_days": snap.apex_age_days, "requests": snap.urls, "links": snap.total_links,
                     "secure_share": snap.secure_share, "domains": snap.domains[:40],
                     "countries": sorted(set(snap.countries))[:20]}}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Trawler"
        sys_version = ""
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # the access log only for errors
            pass

        # --- responses ---
        def _headers(self, code: int, ctype: str, length: int, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self._headers(code, ctype, len(body), {"Cache-Control": "no-store", **(extra or {})})
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, code: int = 200, extra: dict | None = None) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8", extra)

        def _error(self, code: int, msg: str) -> None:
            self._json({"error": msg}, code)

        def _token(self) -> str | None:
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE:
                    return v
            return None

        def _authed(self) -> bool:
            return app.valid(self._token())

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            host = self.headers.get("Host") or ""
            return urlsplit(origin).netloc == host

        def _body(self) -> dict | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return None
            raw = self.rfile.read(n) if n else b"{}"
            try:
                d = json.loads(raw or b"{}")
            except ValueError:
                return None
            return d if isinstance(d, dict) else None

        # --- GET ---
        def do_HEAD(self):  # noqa: N802
            self.do_GET()

        def do_GET(self):  # noqa: N802
            u = urlsplit(self.path)
            path = u.path
            try:
                if path in FILES:
                    name, ctype = FILES[path]
                    body = (STATIC / name).read_bytes()
                    self._headers(200, ctype, len(body), {"Cache-Control": "no-cache"})
                    if self.command != "HEAD":
                        self.wfile.write(body)
                    return
                if path == "/healthz":
                    return self._json({"ok": True, "version": __version__,
                                       "uptime_s": round(time.time() - app.started)})
                if path == "/readyz":
                    worker = app.worker
                    ready = (worker is not None and app.worker_thread is not None
                             and app.worker_thread.is_alive() and not worker.stopping.is_set()
                             and not settings.paused() and not worker.state["loading_model"]
                             and worker.hybrid is not None and not worker.hybrid_error)
                    return self._json({"ok": ready}, 200 if ready else 503)
                if not path.startswith("/api/"):
                    return self._error(404, "not found")
                if path == "/api/session":
                    return self._json({"authenticated": self._authed(), "password_set": bool(app.password),
                                       "version": __version__})
                if not self._authed():
                    return self._error(401, "login required")
                q = {k: v[-1] for k, v in parse_qs(u.query).items()}
                self._get_api(path, q)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.exception("web GET %s", path)
                self._error(500, f"server error: {type(e).__name__}")

        def _get_api(self, path: str, q: dict) -> None:
            cfg = app.config()
            if path == "/api/overview":
                start, end = queries.day_range(q.get("start"), q.get("end"), int(q.get("days") or 7))
                with app.ro() as db:
                    return self._json(queries.overview(db, start, end, cfg, app.worker_state()))
            if path == "/api/sites":
                with app.ro() as db:
                    return self._json(queries.sites(db, q))
            if path == "/api/facets":
                with app.ro() as db:
                    return self._json(queries.facets(db))
            if path.startswith("/api/site/"):
                rest = unquote(path[len("/api/site/"):])
                host, _, sub = rest.partition("/")
                if not HOST_RE.match(host):
                    return self._error(400, "bad hostname")
                if sub == "screenshot":
                    return self._screenshot(host)
                with app.ro() as db:
                    d = queries.site(db, host, evidence_of)
                return self._json(d) if d else self._error(404, "no such site")
            if path == "/api/campaigns":
                with app.ro() as db:
                    return self._json(queries.campaigns(db, q))
            if path.startswith("/api/campaign/"):
                try:
                    cid = int(path.rsplit("/", 1)[1])
                except ValueError:
                    return self._error(400, "bad campaign id")
                with app.ro() as db:
                    d = queries.campaign(db, cid)
                return self._json(d) if d else self._error(404, "no such campaign")
            if path == "/api/reviews":
                with app.ro() as db:
                    return self._json(queries.reviews(db))
            if path == "/api/system":
                with app.ro() as db:
                    d = queries.system(db, cfg, app.worker_state())
                d["model"] = app.model_info()
                d["resources"] = sysinfo.snapshot(paths.DATA)
                d["resources"]["store_mb"] = round(sum(p.stat().st_size for p in paths.DATA.glob("trawler.db*")) / 2 ** 20, 1)
                d["resources"]["screenshots_mb"] = sysinfo.folder_size_mb(paths.data("shots"))
                d["config"] = cfg.public()
                d["settings"] = {"safe": {k: {"kind": v[0], "allowed": v[1]} for k, v in settings.SAFE.items()},
                                 "overlay": settings.load(), "history": settings.history(30)}
                d["log"] = tail_log(80)
                d["version"] = __version__
                return self._json(d)
            if path == "/api/export/reviews":
                from ..export import export_reviews
                with app.ro() as db:
                    body = export_reviews(db).encode("utf-8")
                return self._send(200, body, "application/x-ndjson; charset=utf-8",
                                  {"Content-Disposition": 'attachment; filename="trawler-reviews.jsonl"'})
            return self._error(404, "unknown endpoint")

        def _screenshot(self, host: str) -> None:
            with app.ro() as db:
                r = db.execute("SELECT n.screenshot FROM sites s JOIN snapshots n ON n.uuid = s.uuid "
                               "WHERE s.hostname = ?", (host,)).fetchone()
            if not r or not r[0]:
                return self._error(404, "no screenshot")
            p = (paths.DATA / r[0]).resolve()
            base = paths.DATA.resolve()
            if base not in p.parents or not p.is_file() or p.suffix != ".png":
                return self._error(404, "no screenshot")
            body = p.read_bytes()
            if not body.startswith(b"\x89PNG"):
                return self._error(404, "no screenshot")
            self._send(200, body, "image/png", {"Cache-Control": "private, max-age=3600"})

        # --- POST ---
        def do_POST(self):  # noqa: N802
            path = urlsplit(self.path).path
            try:
                if not self._same_origin() or self.headers.get("X-Trawler") != "1":
                    return self._error(403, "cross-site request refused")
                body = self._body()
                if body is None:
                    return self._error(400, "bad request body")
                if path == "/api/login":
                    return self._login(body)
                if path == "/api/logout":
                    app.end_session(self._token())
                    return self._json({"ok": True}, extra={"Set-Cookie": f"{COOKIE}=; Max-Age=0; Path=/; HttpOnly; "
                                                                         "SameSite=Strict"})
                if not self._authed():
                    return self._error(401, "login required")
                self._post_api(path, body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.exception("web POST %s", path)
                self._error(500, f"server error: {type(e).__name__}")

        def _login(self, body: dict) -> None:
            ip = self.client_address[0]
            if not app.password:
                return self._json({"ok": True})
            if app.login_blocked(ip):
                return self._error(429, "too many wrong passwords: wait 10 minutes")
            given = str(body.get("password") or "")
            if not hmac.compare_digest(given.encode("utf-8"), app.password.encode("utf-8")):
                app.login_failed(ip)
                log.warning("web: wrong password from %s", ip)
                return self._error(401, "wrong password")
            token = app.new_session()
            max_age = int(app.cfg.web.session_hours * 3600)
            self._json({"ok": True}, extra={"Set-Cookie": f"{COOKIE}={token}; Max-Age={max_age}; Path=/; HttpOnly; "
                                                          "SameSite=Strict"})

        def _post_api(self, path: str, body: dict) -> None:
            if path == "/api/review":
                host = str(body.get("hostname") or "")
                if not HOST_RE.match(host):
                    return self._error(400, "bad hostname")
                db = app.rw()
                try:
                    out = store.review(db, host, str(body.get("category") or ""), str(body.get("note") or ""))
                except KeyError:
                    return self._error(404, "no such site")
                except ValueError as e:
                    return self._error(400, str(e))
                finally:
                    db.close()
                log.info("review: %s -> %s", host, out["category"])
                return self._json(out)
            if path == "/api/control":
                return self._json(control(app, str(body.get("action") or "")))
            if path == "/api/settings":
                changes = body.get("changes")
                if not isinstance(changes, dict) or not changes:
                    return self._error(400, "give changes: {setting: value}")
                try:
                    new = settings.change(app.config_path, changes, who=f"web {self.client_address[0]}")
                except settings.SettingsError as e:
                    return self._error(400, str(e))
                app.config()
                return self._json({"ok": True, "overlay": new})
            return self._error(404, "unknown endpoint")

    return Handler


def control(app: App, action: str) -> dict:
    """pause, resume, run_now, retry_failed (the pages that wait after an error), resume_llm
    (end a credit pause; the LLM step tries again in the next cycle)."""
    if action == "pause":
        settings.change(app.config_path, {"paused": True}, who="web")
        return {"ok": True, "detail": "paused: the current cycle ends, then no new cycle starts"}
    if action == "resume":
        settings.change(app.config_path, {"paused": None}, who="web")
        if app.worker is not None:
            app.worker.request_run()
        return {"ok": True, "detail": "resumed"}
    if action == "run_now":
        if app.worker is None:
            return {"ok": False, "detail": "no worker in this process"}
        if settings.paused():
            return {"ok": False, "detail": "the worker is paused: resume it first"}
        app.worker.request_run()
        return {"ok": True, "detail": "a cycle starts now (or after the current one)"}
    db = app.rw()
    try:
        if action == "retry_failed":
            n1 = db.execute("UPDATE sites SET error = '', updated_at = ? WHERE state IN ('new', 'pending') "
                            "AND COALESCE(error, '') != ''", (store.now(),)).rowcount
            n2 = db.execute("UPDATE sites SET llm_attempts = 0, error = '', updated_at = ? WHERE state = 'llm_wait'",
                            (store.now(),)).rowcount
            db.commit()
            if app.worker is not None:
                app.worker.hybrid_key = None if app.worker.hybrid is None else app.worker.hybrid_key
                app.worker.request_run()
            return {"ok": True, "detail": f"{n1} pages for the classifier and {n2} pages for the LLM try again"}
        if action == "resume_llm":
            db.execute("UPDATE health SET until = NULL, status = 'degraded', detail = 'pause ended in the web app' "
                       "WHERE component = 'llm'")
            db.commit()
            if app.worker is not None:
                app.worker.request_run()
            return {"ok": True, "detail": "the LLM step tries again in the next cycle"}
    finally:
        db.close()
    return {"ok": False, "detail": f"unknown action {action!r}"}


def tail_log(n: int) -> list[dict]:
    p = paths.data("trawler.log.jsonl")
    try:
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            lines = fh.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            d = json.loads(line)
            d.pop("exc", None)
            out.append(d)
        except ValueError:
            pass
    return list(reversed(out))


def serve(cfg: Config, config_path: str | None, host: str | None = None, port: int | None = None,
          worker: bool = True) -> None:
    from ..pipeline import Worker
    host = host or cfg.web.host
    port = port or cfg.web.port
    password = os.environ.get(cfg.web.password_env, "")
    if not password and host not in LOOPBACK:
        log.warning("no web password (%s): the web app listens only on 127.0.0.1", cfg.web.password_env)
        host = "127.0.0.1"
    store.connect(paths.data("trawler.db")).close()      # create or migrate the store before the threads start
    w = Worker(config_path, cfg) if worker else None
    app = App(cfg, config_path, w)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    if w is not None:
        app.worker_thread = threading.Thread(target=w.run_forever, name="worker", daemon=True)
        app.worker_thread.start()

    def stop(*_):
        log.info("stopping")
        if w is not None:
            w.stop()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    log.info("Trawler %s: web app on http://%s:%d/ (worker %s)", __version__, host, port, "on" if w else "off")
    try:
        httpd.serve_forever(poll_interval=1.0)
    except KeyboardInterrupt:
        stop()
    finally:
        httpd.server_close()
