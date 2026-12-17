"""Tests of the source interface and the urlscan.io adapter (no network)."""

import pytest

from trawler.pack import load
from trawler import sources
from trawler.snapshot import Candidate, Snapshot
from trawler.sources import urlscan

FULL = {
    "task": {"uuid": "u1", "time": "2026-11-01T10:00:00Z", "method": "api", "url": "https://bit.ly/x",
             "tags": ["phishing"]},
    "page": {"url": "https://posta-csomag.example/", "domain": "posta-csomag.example", "status": "200",
             "apexDomainAgeDays": 2, "tlsAgeDays": 0, "tlsValidDays": 89, "redirected": "off-domain",
             "server": "nginx/1.25", "language": "hu"},
    "lists": {"hashes": ["h1", "h2"], "domains": ["posta-csomag.example", "cdn.example"],
              "urls": ["a", "b", "c"], "linkDomains": []},
    "stats": {"securePercentage": 100, "totalLinks": 4, "malicious": 1},
    "verdicts": {"overall": {"malicious": True}},
    "data": {"requests": [{"request": {"request": {"method": "POST", "url": "https://collect.example/p"},
                                       "type": "XHR"},
                           "response": {"hash": "h1", "dataLength": 10,
                                        "response": {"status": 200, "mimeType": "application/json"}}}]},
}


def test_snapshot_from_a_full_and_a_pruned_result_is_the_same():
    a = urlscan.to_snapshot(FULL, "<p>x</p>")
    b = urlscan.to_snapshot(urlscan.prune_result(FULL), "<p>x</p>", "u1")
    assert a == b
    assert a.ref == "u1" and a.apex_age_days == 2 and a.status == 200 and a.scan_method == "api"
    assert a.requests[0].method == "POST" and a.requests[0].hash == "h1" and a.requests[0].type == "XHR"
    assert a.files == ["h1", "h2"] and a.urls == 3 and a.secure_share == 100
    # No verdicts of urlscan.io or of other people in the snapshot.
    assert "malicious" not in str(a.to_json()) and "tags" not in a.to_json()
    # The JSON form has no HTML and gives the same snapshot back.
    assert "html" not in a.to_json() and Snapshot.from_json(a.to_json(), "<p>x</p>") == a


def test_candidate_from_a_search_hit():
    hit = {"_id": "u2", "page": {"domain": "Posta-Csomag.example.", "title": "Csomag", "language": "hu",
                                 "apexDomainAgeDays": 0, "url": "https://posta-csomag.example/"},
           "task": {"time": "2026-11-01T10:00:00Z", "domain": "bit.ly"}}
    c = urlscan.candidate(hit, "language", "q")
    assert c == Candidate(source="urlscan", ref="u2", hostname="posta-csomag.example",
                          url="https://posta-csomag.example/", title="Csomag", language="hu",
                          seen_at="2026-11-01T10:00:00Z", first_hop="bit.ly", apex_age_days="0",
                          via="language", query="q")
    assert urlscan.candidate({"page": {}}) is None


def test_queries_use_the_pack_languages_and_local_brand_titles():
    plan = urlscan.queries(load("hu"), urlscan.date_clause("2026-11-01T00:00:00Z", "2026-11-01T01:00:00Z"))
    assert plan[0] == ("language", "(page.language:hu) AND date:[2026-11-01T00:00:00Z TO 2026-11-01T01:00:00Z]")
    titles = [q for via, q in plan if via == "title"]
    assert titles and all("AND NOT (page.language:hu)" in q for q in titles)
    assert all(len(q) < 1100 for q in titles)


def test_discover_pages_and_stops_at_the_budget(monkeypatch):
    calls = []

    def fake_search(query, key, size=100, search_after=None):
        calls.append(search_after)
        hits = [{"_id": f"u{len(calls)}-{i}", "page": {"domain": f"h{len(calls)}-{i}.example"},
                 "task": {}, "sort": [len(calls), i]} for i in range(size)]
        return {"status": 200, "body": {"results": hits, "total": 1000}}

    monkeypatch.setattr(urlscan, "search", fake_search)
    src = sources.get("urlscan", key=None, page_size=2, max_pages=3, pause_s=0)
    d = src.run_query("q", "language", budget=10)
    assert d.searches == 3 and len(d.candidates) == 6 and not d.complete and d.note == "page cap"
    assert calls[1] == "1,1"            # paging continues after the last sort value
    d = src.run_query("q", "language", budget=2)
    assert d.searches == 2 and not d.complete and d.note == "budget"

    monkeypatch.setattr(urlscan, "search", lambda *a, **k: {"status": 429, "body": {}})
    d = src.discover(load("hu"), "2026-11-01T00:00:00Z", "2026-11-01T01:00:00Z", budget=50)
    assert d.searches == 1 and not d.complete and d.note == "rate limit"


def test_sources_by_name_or_path():
    assert isinstance(sources.get("urlscan", key=None), urlscan.UrlscanSource)
    assert isinstance(sources.get("trawler.sources.urlscan:UrlscanSource", key=None), urlscan.UrlscanSource)
    with pytest.raises(ValueError):
        sources.get("nosuchsource")


def test_discovery_splits_only_capped_query_and_deduplicates_scan_refs(monkeypatch):
    since, middle, until = "2026-11-01T00:00:00Z", "2026-11-01T00:30:00Z", "2026-11-01T01:00:00Z"
    original = urlscan.date_clause(since, until)
    left = urlscan.date_clause(since, middle)
    right = urlscan.date_clause(middle, until)
    calls = []

    def fake_search(query, key, size=1, search_after=None):
        calls.append(query)
        language = query.startswith("(page.language:hu)")
        ref = "new" if language and query.endswith(left) else "shared"
        hit = {"_id": ref, "page": {"domain": "example.test"}}
        return {"status": 200, "body": {"results": [hit], "total": 1,
                                         "has_more": language and query.endswith(original)}}

    monkeypatch.setattr(urlscan, "search", fake_search)
    pack = load("hu")
    src = urlscan.UrlscanSource(None, page_size=1, max_pages=1, pause_s=0)
    d = src.discover(pack, since, until, budget=3)
    assert not d.complete and d.note == "budget" and d.searches == 3
    assert [c.ref for c in d.candidates] == ["shared", "new"]
    assert [q.split(" AND ")[-1] for q in calls] == [original, left, right]

    calls.clear()
    d = src.discover(pack, since, until, budget=50)
    assert d.complete
    assert calls[3:] == [q for via, q in urlscan.queries(pack, original) if via == "title"]
    assert [c.ref for c in d.candidates] == ["shared", "new"]


def test_discovery_with_missing_cursor_remains_incomplete(monkeypatch):
    hit = {"_id": "test", "page": {"domain": "example.test"}}
    monkeypatch.setattr(urlscan, "search", lambda *a, **k: {
        "status": 200, "body": {"results": [hit], "total": 1, "has_more": True},
    })
    src = urlscan.UrlscanSource(None, page_size=1, max_pages=2, pause_s=0)
    d = src.run_query("q", "language", budget=10)
    assert d.searches == 1 and not d.complete and d.note == "missing or repeated cursor"


def test_incomplete_backfill_stays_open(tmp_path):
    from trawler import backfill, store

    with store.connect(tmp_path / "test.sqlite") as db:
        backfill.ensure_windows(db, days=3, minutes=30, count=1, seed=1)
        window = backfill.open_windows(db)[0]
        backfill.close_window(db, window["id"], searches=3, found=2, new=1, complete=False)
        retry = backfill.open_windows(db)[0]
        assert retry["id"] == window["id"] and retry["note"] == "truncated"
        # Older versions recorded incomplete windows as done.
        db.execute("UPDATE windows SET done = ? WHERE id = ?", (store.now(), window["id"]))
        assert backfill.open_windows(db)[0]["id"] == window["id"]
        backfill.close_window(db, window["id"], searches=4, found=3, new=1, complete=True)
        assert not backfill.open_windows(db)


def test_fetch_dom_retries_old_transient_marker_and_blank_response(tmp_path, monkeypatch):
    marker = tmp_path / "test.missing"
    marker.write_text("502", encoding="utf-8")
    responses = iter([(500, None), (200, b""), (200, b"<p>saved</p>")])
    monkeypatch.setattr(urlscan, "http_get", lambda *a, **k: next(responses))
    monkeypatch.setattr(urlscan.time, "sleep", lambda _: None)
    assert urlscan.fetch_dom("test", None, tmp_path) is None
    assert marker.read_text(encoding="utf-8") == "502"
    assert urlscan.fetch_dom("test", None, tmp_path) is None
    assert not (tmp_path / "test.html").exists()
    assert urlscan.fetch_dom("test", None, tmp_path) == "<p>saved</p>"
    assert urlscan.fetch_dom("test", None, tmp_path) == "<p>saved</p>"
