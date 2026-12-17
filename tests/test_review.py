"""Tests of the human review: the package, the review server and the import."""

import json
import threading
import urllib.error
import urllib.request
import zipfile

import pytest

from trawler.pack import load
from trawler import review
from trawler import store as label_store

PNG = b"\x89PNG\r\n\x1a\nfake"


def add(db, host, uuid, category, *, source="language", language="hu", brand="", sonnet="",
        filter_reason="", shot=""):
    db.execute("INSERT INTO sites (hostname, uuid, source, language, title, url, state) "
               "VALUES (?, ?, ?, ?, ?, ?, 'scam')", (host, uuid, source, language, f"<b>{host}</b>", f"https://{host}/"))
    db.execute("INSERT INTO labels (uuid, hostname, category, confidence, brand, source, sample, filter_reason, "
               "haiku_category, sonnet_category) VALUES (?, ?, ?, 'medium', ?, 'sonnet', '', ?, ?, ?)",
               (uuid, host, category, brand, filter_reason, category, sonnet or None))
    db.execute("INSERT INTO verdicts (hostname, level, category, asks_for, reasons) VALUES (?, 2, ?, ?, ?)",
               (host, category, '["password"]', f"reason for {host}"))
    db.execute("INSERT INTO snapshots (uuid, hostname, screenshot) VALUES (?, ?, ?)", (uuid, host, shot))


@pytest.fixture
def stores(tmp_path):
    (tmp_path / "shots").mkdir()
    (tmp_path / "shots" / "aaaa1111.png").write_bytes(PNG)
    main = label_store.connect(tmp_path / "backfill.db")
    add(main, "random.example", "aaaa1111", "phishing", shot="shots/aaaa1111.png")          # brand_random
    add(main, "otp-lookalike.example", "bbbb2222", "lookalike", source="brand_host",
        language="", brand="otp")                                                             # brand_local (no language)
    add(main, "jofogas-pay.example", "baba2223", "phishing", source="brand_pivot",
        language="en", brand="jofogas")                                                       # brand_local (Hungarian brand)
    add(main, "unicredit-it.example", "bcbc2224", "phishing", source="brand_host",
        language="it", brand="unicredit")                                                     # another country: not reviewed
    add(main, "amazon-de.example", "cccc3333", "phishing", source="brand_pivot",
        language="de", brand="Amazon")                                                        # foreign: not reviewed
    for i in range(4):
        add(main, f"unsure{i}.example", f"dddd000{i}", "unsure", source="brand_young")      # unsure sample
    add(main, "login.example", "eeee5555", "benign", sonnet="benign",
        filter_reason="password_field")                                                       # benign_sign
    add(main, "plain.example", "ffff6666", "benign", sonnet="benign")                       # no sign: not reviewed
    add(main, "casino.example", "abab7777", "gambling")                                      # not reviewed
    main.commit()
    live = label_store.connect(tmp_path / "labels.db")
    add(live, "random.example", "acac8888", "phishing")                                       # duplicate host: skipped
    add(live, "live.example", "adad9999", "lookalike")                                        # brand_random (live)
    live.commit()
    main.close(), live.close()
    return tmp_path


def test_package_selects_the_groups_and_has_no_page_content(stores):
    out = review.build_package([stores / "backfill.db", stores / "labels.db"], load("hu"),
                               stores / "review.zip", unsure=2, benign=20, root=stores)
    assert out["groups"] == {"brand_random": 2, "brand_local": 2, "unsure": 2, "benign_sign": 1}
    assert out["screenshots"] == 1
    with zipfile.ZipFile(stores / "review.zip") as z:
        assert sorted(z.namelist()) == ["review.json", "shots/aaaa1111.png"]
        meta = json.loads(z.read("review.json"))
    hosts = {i["hostname"]: i for i in meta["items"]}
    for host in ("amazon-de.example", "unicredit-it.example", "plain.example", "casino.example"):
        assert host not in hosts
    assert hosts["random.example"]["db"] == "backfill.db"          # the first store wins
    assert hosts["random.example"]["sonnet_reasons"] == "reason for random.example"
    assert not any("dom" in k for k in hosts["random.example"])
    # The samples and the order are fixed by the seed.
    again = review.select([stores / "backfill.db", stores / "labels.db"], load("hu"), 2, 20, 1)
    assert [i["uuid"] for i in again] == [i["uuid"] for i in meta["items"]]


def _call(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_saves_each_verdict_and_refuses_other_sites(stores):
    pkg = stores / "review.zip"
    review.build_package([stores / "backfill.db"], load("hu"), pkg, root=stores)
    server = review.make_server(pkg, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        code, body = _call(base + "/api/items")
        assert code == 200 and len(json.loads(body)["items"]) == 8
        code, page = _call(base + "/")
        assert code == 200 and b"textContent" in page
        assert _call(base + "/shot/aaaa1111.png") == (200, PNG)
        assert _call(base + "/shot/00000000.png")[0] == 404

        post = {"Content-Type": "application/json"}
        vote = json.dumps({"uuid": "aaaa1111", "verdict": "phishing", "note": "bank login"}).encode()
        assert _call(base + "/api/verdict", vote, post)[0] == 200
        saved = json.loads(review.verdicts_path(pkg).read_text(encoding="utf-8"))["verdicts"]
        assert saved["aaaa1111"]["verdict"] == "phishing" and saved["aaaa1111"]["note"] == "bank login"
        # An unknown verdict, another site and a wrong Host header are refused.
        bad = json.dumps({"uuid": "aaaa1111", "verdict": "delete"}).encode()
        assert _call(base + "/api/verdict", bad, post)[0] == 400
        assert _call(base + "/api/verdict", vote, {**post, "Origin": "https://evil.example"})[0] == 403
        assert _call(base + "/api/items", headers={"Host": "evil.example"})[0] == 403
        # An empty verdict removes the verdict.
        clear = json.dumps({"uuid": "aaaa1111", "verdict": ""}).encode()
        assert _call(base + "/api/verdict", clear, post)[0] == 200
        assert review.load_verdicts(review.verdicts_path(pkg)) == {}
    finally:
        server.shutdown()
        server.server_close()


def test_import_writes_the_human_verdict_to_both_stores(stores):
    f = stores / "verdicts.json"
    f.write_text(json.dumps({"verdicts": {
        "aaaa1111": {"verdict": "phishing"},          # agrees (backfill.db)
        "bbbb2222": {"verdict": "benign"},            # disagrees (backfill.db)
        "adad9999": {"verdict": "lookalike"},         # agrees (labels.db)
        "zzzz0000": {"verdict": "phishing"},          # in no store
        "dddd0000": {"verdict": "drop table"},        # not a verdict: skipped
    }}), encoding="utf-8")
    out = review.import_verdicts(f, [stores / "backfill.db", stores / "labels.db"])
    assert out["written"] == 3 and out["agree"] == 2
    assert out["disagree"] == [("otp-lookalike.example", "lookalike", "benign")]
    db = label_store.connect(stores / "labels.db")
    assert db.execute("SELECT human_verdict FROM labels WHERE uuid = 'adad9999'").fetchone()[0] == "lookalike"
    db = label_store.connect(stores / "backfill.db")
    assert db.execute("SELECT human_verdict FROM labels WHERE uuid = 'dddd0000'").fetchone()[0] is None
