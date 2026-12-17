"""Tests of the web app: the settings overlay, the pause, and the server security and API."""

import json
import threading
import urllib.error
import urllib.request

import pytest
import yaml

from trawler import config, paths, pipeline, settings, store, web


@pytest.fixture
def data_dir(tmp_path):
    before = paths.DATA
    paths.set_data(tmp_path / "data")
    yield tmp_path / "data"
    paths.set_data(before)


def test_settings_overlay_checks_and_logs(data_dir, tmp_path):
    cfg_file = tmp_path / "trawler.yaml"
    cfg_file.write_text(yaml.safe_dump({"profile": "learning", "classifier": {"mode": "shadow"}}), encoding="utf-8")
    assert settings.effective(cfg_file).classifier.mode == "shadow"
    settings.change(cfg_file, {"classifier.mode": "active", "audit.dropped": 0.1, "paused": True})
    c = settings.effective(cfg_file)
    assert c.classifier.mode == "active" and c.audit.dropped == 0.1 and settings.paused()
    assert c.kits.mode == "active"                                # the rest of the file and profile stays
    for bad, msg in (({"llm.layers": []}, "cannot be changed"), ({"kits.mode": "on"}, "not one of"),
                     ({"audit.casino": 5}, "between"), ({"paused": "yes"}, "true or false"),
                     ({"profile": "production", "training.mode": "candidate"}, "needs store.snapshots")):   # production + candidate training
        with pytest.raises(settings.SettingsError, match=msg):
            settings.change(cfg_file, bad)
    settings.change(cfg_file, {"classifier.mode": None})            # reset: the value of the file again
    assert settings.effective(cfg_file).classifier.mode == "shadow"
    log = settings.history()
    assert log[0]["setting"] == "classifier.mode" and log[0]["new"] is None and len(log) == 4


def test_a_paused_service_runs_no_cycle(data_dir, monkeypatch):
    settings.change(None, {"paused": True})
    monkeypatch.setattr(pipeline, "Pipeline", lambda cfg: pytest.fail("no cycle while paused"))
    pipeline.run(config.load(overrides={"data_dir": str(data_dir)}), once=True, config_path=None)


def demo_store(data_dir):
    db = store.connect(data_dir / "trawler.db")
    db.execute("INSERT INTO runs (started, finished, found, new_sites, cost_usd) VALUES "
               "(strftime('%Y-%m-%dT%H:%M:%SZ','now'), strftime('%Y-%m-%dT%H:%M:%SZ','now'), 20, 18, 0.05)")
    for i, (host, cat) in enumerate((("posta-csomag.example", "phishing"), ("gumi.example", "benign"))):
        db.execute("INSERT INTO sites (hostname, uuid, state, discovered_at, language, url, title) VALUES "
                   "(?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ','now'), 'hu', ?, ?)",
                   (host, f"demo-uuid-{i}", "scam" if cat == "phishing" else "benign", f"https://{host}/", "<b>x</b>"))
        db.execute("INSERT INTO labels (uuid, hostname, category, confidence, source, depth, total, labelled_at) "
                   "VALUES (?, ?, ?, 'high', 'sonnet', 2, 2, strftime('%Y-%m-%dT%H:%M:%SZ','now'))", (f"demo-uuid-{i}", host, cat))
        db.execute("INSERT INTO verdicts (hostname, level, cost_usd, at) VALUES (?, 1, 0.01, strftime('%Y-%m-%dT%H:%M:%SZ','now'))", (host,))
        db.execute("INSERT INTO snapshots (uuid, hostname, screenshot) VALUES (?, ?, ?)",
                   (f"demo-uuid-{i}", host, "data/shots/demo-uuid-0.png" if i == 0 else "../../outside.png"))
    db.commit()
    (data_dir / "shots").mkdir()
    (data_dir / "shots" / "demo-uuid-0.png").write_bytes(b"\x89PNG-demo")
    (data_dir.parent / "outside.png").write_bytes(b"secret")
    db.close()


def call(base, path, token=None, body=None, headers=None):
    h = dict(headers or {})
    if token:
        h["X-Trawler-Token"] = token
    if body is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_web_server_security_and_api(data_dir):
    data_dir.mkdir(parents=True)
    demo_store(data_dir)
    cfg = config.load(overrides={"data_dir": str(data_dir)})
    server, token = web.make_server(cfg, None, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        code, page = call(base, "/")
        assert code == 200 and b"textContent" in page                       # the page needs no token
        assert call(base, "/api/overview")[0] == 401                          # the data needs the token
        assert call(base, "/api/overview", "wrong")[0] == 401
        assert call(base, "/api/overview", token, headers={"Host": "evil.example"})[0] == 403
        code, body = call(base, "/api/overview", token)
        o = json.loads(body)
        assert code == 200 and o["today"]["found"] == 20 and o["data"]["labels"]["scam"] == 1
        assert [x["hostname"] for x in o["recent"]] == ["posta-csomag.example"]
        assert any("human review" in w for w in o["warnings"])
        # Screenshots: with the token as a parameter, and never a file outside the data folder.
        assert call(base, f"/shot/demo-uuid-0.png?t={token}") == (200, b"\x89PNG-demo")
        assert call(base, "/shot/demo-uuid-0.png")[0] == 401
        assert call(base, f"/shot/demo-uuid-1.png?t={token}")[0] == 404
        # Review and verdicts
        code, body = call(base, "/api/review", token)
        assert code == 200 and "verdicts" in json.loads(body)
        assert call(base, "/api/verdict", token, {"uuid": "demo-uuid-0", "verdict": "lookalike", "note": "copy"})[0] == 200
        assert call(base, "/api/verdict", token, {"uuid": "demo-uuid-0", "verdict": "drop table"})[0] == 400
        assert call(base, "/api/verdict", token, {"uuid": "nope", "verdict": "benign"})[0] == 404
        assert call(base, "/api/verdict", token, {"uuid": "demo-uuid-0", "verdict": "benign"},
                    headers={"Origin": "https://evil.example"})[0] == 403
        db = store.connect(data_dir / "trawler.db")
        assert tuple(db.execute("SELECT human_verdict, human_note FROM labels WHERE uuid = 'demo-uuid-0'").fetchone()) == ("lookalike", "copy")
        db.close()
        # Settings and models
        assert call(base, "/api/settings", token, {"changes": {"kits.mode": "shadow"}})[0] == 200
        assert settings.load() == {"kits.mode": "shadow"}
        assert call(base, "/api/settings", token, {"changes": {"llm.layers": []}})[0] == 400
        assert call(base, "/api/model/promote", token, {})[0] == 400       # no candidate
        assert call(base, "/api/settings", None, {"changes": {"paused": True}})[0] == 403
    finally:
        server.shutdown()
        server.server_close()
