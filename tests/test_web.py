"""Tests of the web app: login, sessions, cross-site protection, the API and no secrets in answers."""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from trawler import config, paths, settings, store
from trawler.pipeline import Worker
from trawler.web import server

PASSWORD = "correct horse battery"
SECRET = "sk-test-not-a-real-key-123"


@pytest.fixture()
def web(tmp_path, monkeypatch):
    before = paths.DATA
    paths.set_data(tmp_path / "data")
    monkeypatch.setenv("TRAWLER_WEB_PASSWORD", PASSWORD)
    monkeypatch.setenv("URLSCAN_API_KEY", SECRET)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    cfg = config.load(overrides={"data_dir": str(tmp_path / "data"), "source": {"type": "offline"}})
    db = store.connect(paths.data("trawler.db"))
    db.execute("INSERT INTO sites (hostname, uuid, state, final_class, final_source, category, first_scan, title) "
               "VALUES ('bad.example', 'u1', 'done', 'scam', 'hybrid', '', '2026-11-30T10:00:00Z', '<script>x</script>')")
    db.execute("INSERT INTO classifications (uuid, hostname, model, variant, p_legit, p_casino, p_scam, top, "
               "local_class, route, reason, at) VALUES ('u1', 'bad.example', 'm', 'fp32', 0.001, 0.001, 0.998, 0.998, "
               "'scam', 'local', 'confident', '2026-11-30T10:00:01Z')")
    db.commit()
    db.close()
    app = server.App(cfg, None, worker=None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], app
    httpd.shutdown()
    httpd.server_close()
    paths.set_data(before)


def call(port, method, path, body=None, cookie=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Content-Type": "application/json", **(headers or {})}
    if cookie:
        h["Cookie"] = cookie
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, dict(r.getheaders()), data


def login(port):
    st, h, _ = call(port, "POST", "/api/login", {"password": PASSWORD}, headers={"X-Trawler": "1"})
    assert st == 200
    cookie = h["Set-Cookie"].split(";")[0]
    assert "HttpOnly" in h["Set-Cookie"] and "SameSite=Strict" in h["Set-Cookie"]
    return cookie


def test_readiness_requires_a_live_worker_and_a_loaded_model(web, monkeypatch):
    port, app = web

    def check(code, ready):
        status, _, body = call(port, "GET", "/readyz")
        assert status == code
        assert json.loads(body) == {"ok": ready}
        assert call(port, "HEAD", "/healthz")[0] == 200

    check(503, False)
    worker = app.worker = Worker(None, app.cfg)
    done = threading.Event()
    app.worker_thread = threading.Thread(target=done.wait, daemon=True)
    app.worker_thread.start()
    try:
        check(503, False)
        worker.hybrid_error = "private model failure"
        check(503, False)
        worker.hybrid, worker.hybrid_error = object(), ""
        worker.state["loading_model"] = True
        check(503, False)
        worker.state["loading_model"] = False
        check(200, True)
        with monkeypatch.context() as patch:
            patch.setattr(settings, "paused", lambda: True)
            check(503, False)
        worker.stop()
        check(503, False)
        worker.stopping.clear()
    finally:
        done.set()
        app.worker_thread.join()
    check(503, False)


def test_static_files_have_a_strict_policy(web):
    port, _ = web
    st, h, body = call(port, "GET", "/")
    assert st == 200 and b"app.js" in body
    csp = h["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert h["X-Content-Type-Options"] == "nosniff"
    st, _, _ = call(port, "GET", "/../trawler.db")
    assert st == 404


def test_the_api_needs_a_login(web):
    port, _ = web
    assert call(port, "GET", "/api/overview")[0] == 401
    assert json.loads(call(port, "GET", "/api/session")[2])["authenticated"] is False
    assert call(port, "POST", "/api/login", {"password": "wrong"}, headers={"X-Trawler": "1"})[0] == 401
    cookie = login(port)
    assert call(port, "GET", "/api/overview?days=30", cookie=cookie)[0] == 200
    assert call(port, "GET", "/api/overview", cookie="trawler_session=forged")[0] == 401
    call(port, "POST", "/api/logout", {}, cookie=cookie, headers={"X-Trawler": "1"})
    assert call(port, "GET", "/api/overview", cookie=cookie)[0] == 401


def test_wrong_passwords_are_limited(web):
    port, _ = web
    for _ in range(server.LOGIN_MAX):
        call(port, "POST", "/api/login", {"password": "x"}, headers={"X-Trawler": "1"})
    st, _, _ = call(port, "POST", "/api/login", {"password": PASSWORD}, headers={"X-Trawler": "1"})
    assert st == 429


def test_cross_site_posts_are_refused(web):
    port, _ = web
    cookie = login(port)
    body = {"hostname": "bad.example", "category": "benign"}
    assert call(port, "POST", "/api/review", body, cookie=cookie)[0] == 403                     # no X-Trawler header
    assert call(port, "POST", "/api/review", body, cookie=cookie,
                headers={"X-Trawler": "1", "Origin": "http://evil.example"})[0] == 403
    st, _, data = call(port, "POST", "/api/review", body, cookie=cookie,
                       headers={"X-Trawler": "1", "Origin": f"http://127.0.0.1:{port}"})
    assert st == 200 and json.loads(data)["final_class"] == "legit"


def test_site_detail_review_and_no_secrets(web):
    port, _ = web
    cookie = login(port)
    st, _, data = call(port, "GET", "/api/site/bad.example", cookie=cookie)
    d = json.loads(data)
    assert st == 200 and d["classification"]["route"] == "local"
    assert d["site"]["title"] == "<script>x</script>"          # data only: the browser sets it as text
    assert call(port, "GET", "/api/site/..%2F..%2Fetc", cookie=cookie)[0] in (400, 404)
    assert call(port, "GET", "/api/site/bad.example/screenshot", cookie=cookie)[0] == 404
    st, _, _ = call(port, "POST", "/api/review", {"hostname": "bad.example", "category": "nonsense"}, cookie=cookie,
                    headers={"X-Trawler": "1"})
    assert st == 400
    for path in ("/api/system", "/api/overview", "/api/sites", "/api/reviews", "/api/campaigns"):
        st, _, data = call(port, "GET", path, cookie=cookie)
        assert st == 200, path
        assert SECRET.encode() not in data and PASSWORD.encode() not in data, path


def test_settings_and_controls(web):
    port, _ = web
    cookie = login(port)
    hdr = {"X-Trawler": "1"}
    st, _, data = call(port, "POST", "/api/settings", {"changes": {"llm.daily_budget_usd": 0.25}}, cookie=cookie, headers=hdr)
    assert st == 200 and json.loads(data)["overlay"]["llm.daily_budget_usd"] == 0.25
    st, _, data = call(port, "POST", "/api/settings", {"changes": {"source.api_key_env": "X"}}, cookie=cookie, headers=hdr)
    assert st == 400
    st, _, data = call(port, "POST", "/api/control", {"action": "pause"}, cookie=cookie, headers=hdr)
    assert st == 200 and json.loads(data)["ok"]
    sysinfo = json.loads(call(port, "GET", "/api/system", cookie=cookie)[2])
    assert sysinfo["health"]["worker"]["mode"].startswith("web only") and sysinfo["settings"]["overlay"]["paused"] is True
    st, _, data = call(port, "POST", "/api/control", {"action": "retry_failed"}, cookie=cookie, headers=hdr)
    assert st == 200 and json.loads(data)["ok"]
