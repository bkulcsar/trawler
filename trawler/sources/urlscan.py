"""Source adapter for urlscan.io.

Discover: the search API. One query for all pages in a pack language, and queries for brand
title phrases of the pack on pages in other languages (pages with a wrong or empty language).
Evidence: the saved page (DOM), the result JSON (pruned) and the screenshot of each scan.

Free plan (tested Nov 2026): 1,000 searches each day, 120 each minute; result and DOM downloads
have their own quota (10,000 each day). The searchable history is about 90 days in practice.
Sufficient for one country of the size of Hungary (about 500 pages in the pack language a day).

This adapter never submits scans: it reads only scans that already exist.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

from .. import paths
from ..backfill import parse_time
from ..snapshot import Candidate, Request, Snapshot
from .base import Discovery

log = logging.getLogger("trawler")

SEARCH_URL = "https://urlscan.io/api/v1/search/"
RESULT_URL = "https://urlscan.io/api/v1/result/{uuid}/"
DOM_URL = "https://urlscan.io/dom/{uuid}/"
SHOT_URL = "https://urlscan.io/screenshots/{uuid}.png"
UA = "trawler"
PAGE_SIZE = 100
MAX_PAGES = 5
PAUSE_S = 1.0
MAX_QUERY_CHARS = 900
SHOT_LIMIT = 5_000_000
# Fields of each request and response that the features can use. Bodies, headers and cookies are left out.
REQUEST_KEEP = ("method", "url", "type")
RESPONSE_KEEP = ("status", "mimeType", "remoteIPAddress", "protocol")


# --- HTTP ---

def _headers(key: str | None, accept_json: bool = False) -> dict:
    h = {"User-Agent": UA}
    if accept_json:
        h["Accept"] = "application/json"
    if key:
        h["API-Key"] = key
    return h


def http_get(url: str, key: str | None, attempts: int = 3, wait_s: float = 15) -> tuple[int, bytes | None]:
    """(HTTP status, body). Waits and tries again after 429 and 503, and after network errors."""
    req = urllib.request.Request(url, headers=_headers(key))
    status = 0
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            status = e.code
            if e.code in (429, 503):
                time.sleep(wait_s * (attempt + 1))
                continue
            return e.code, None
        except urllib.error.URLError:
            status = 0
            time.sleep(5)
    return status, None


def search(query: str, key: str | None, size: int = PAGE_SIZE, search_after: str | None = None) -> dict:
    """One search request: {"query", "status", "body" or "error", "headers"}."""
    params = {"q": query, "size": size}
    if search_after:
        params["search_after"] = search_after
    req = urllib.request.Request(SEARCH_URL + "?" + urllib.parse.urlencode(params),
                                 headers=_headers(key, accept_json=True))
    out: dict = {"query": query}
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out["status"] = resp.status
            out["headers"] = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-rate-limit")}
            out["body"] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        out["status"] = e.code
        out["headers"] = {k: v for k, v in e.headers.items() if k.lower().startswith("x-rate-limit")}
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
            out["error"] = body.get("description") or body.get("message") or raw[:200]
        except json.JSONDecodeError:
            out["error"] = raw[:200]
    except urllib.error.URLError as e:
        out["status"] = 0
        out["error"] = str(e.reason)
    return out


# --- Queries ---

def quote(phrase: str) -> str:
    return '"' + phrase.replace("\\", "\\\\").replace('"', '\\"') + '"'


def date_clause(since: str, until: str) -> str:
    # urlscan.io rejects quoted dates; the plain form works.
    return f"date:[{since} TO {until}]"


def queries(pack, date: str = "") -> list[tuple[str, str]]:
    """(via, query): all pages in a pack language, then brand title phrases on other pages."""
    langs = " OR ".join(f"page.language:{lang}" for lang in pack.languages)
    suffix = f" AND {date}" if date else ""
    out = [("language", f"({langs}){suffix}")]
    # Only phrases that are safe without a language filter. Short phrases (NAV, OTP) and
    # international brands (DHL) match too many foreign pages.
    phrases = []
    for brand_id, items in pack.title_phrases.items():
        try:
            scope = pack.watchlist.brand(brand_id).scope
        except KeyError:
            scope = "international"
        if scope == "international":
            continue
        phrases += [p for p in items if len(p) > 3]
    chunk: list[str] = []
    for p in phrases:
        part = f"page.title:{quote(p)}"
        if chunk and len(" OR ".join(chunk + [part])) > MAX_QUERY_CHARS:
            out.append(("title", f"({' OR '.join(chunk)}) AND NOT ({langs}){suffix}"))
            chunk = []
        chunk.append(part)
    if chunk:
        out.append(("title", f"({' OR '.join(chunk)}) AND NOT ({langs}){suffix}"))
    return out


def candidate(hit: dict, via: str = "", query: str = "") -> Candidate | None:
    """A Candidate from one search result."""
    p, t = hit.get("page") or {}, hit.get("task") or {}
    host = (p.get("domain") or "").lower().strip(".")
    if not host:
        return None
    first_hop = (t.get("domain") or "").lower()
    age = p.get("apexDomainAgeDays")
    return Candidate(
        source="urlscan", ref=hit.get("_id", ""), hostname=host, url=p.get("url", ""),
        title=(p.get("title") or "")[:300], language=p.get("language", "") or "", seen_at=t.get("time", ""),
        first_hop=first_hop if first_hop != host else "", apex_age_days="" if age is None else str(age),
        tls_issuer=p.get("tlsIssuer", "") or "", tls_valid_from=p.get("tlsValidFrom", "") or "",
        ip=p.get("ip", "") or "", asn=p.get("asn", "") or "", country=p.get("country", "") or "",
        via=via, query=query[:300])


# --- Evidence ---

def fetch_dom(uuid: str, key: str | None, cache: Path | None = None) -> str | None:
    """The saved page of a scan, from the cache or urlscan.io. None if urlscan.io has no copy."""
    cache = cache or paths.data("urlscan_dom")
    cache.mkdir(parents=True, exist_ok=True)
    path, missing = cache / f"{uuid}.html", cache / f"{uuid}.missing"
    if path.exists():
        html = path.read_text(encoding="utf-8", errors="replace")
        if html.strip():
            return html
    permanent = ("404", "410")
    if missing.exists() and missing.read_text(encoding="utf-8").strip() in permanent:
        return None
    status, body = http_get(DOM_URL.format(uuid=uuid), key, wait_s=10)
    if body is None:
        if str(status) in permanent:
            missing.write_text(str(status), encoding="utf-8")
        return None
    if body[:2] == b"\x1f\x8b":  # urlscan.io sends the page gzip-compressed
        import gzip
        body = gzip.decompress(body)
    html = body.decode("utf-8", errors="replace")
    if not html.strip():
        return None
    path.write_text(html, encoding="utf-8")
    time.sleep(0.6)
    return html


def prune_result(d: dict) -> dict:
    """The result JSON without response bodies, headers and cookies (they are large), and
    without the verdicts: community verdicts and later checks can change them after the scan."""
    out = {k: d.get(k) for k in ("task", "page", "lists", "stats", "meta") if k in d}
    requests = []
    for r in (d.get("data") or {}).get("requests", []):
        req = ((r.get("request") or {}).get("request")) or {}
        res = r.get("response") or {}
        resp = res.get("response") or {}
        requests.append({
            **{k: req.get(k) for k in REQUEST_KEEP},
            "type": req.get("type") or (r.get("request") or {}).get("type"),
            **{k: resp.get(k) for k in RESPONSE_KEEP},
            "hash": res.get("hash"),
            "size": res.get("dataLength"),
        })
    out["requests"] = requests
    return out


def fetch_result(uuid: str, key: str | None) -> dict | None:
    """The pruned result JSON of a scan, or None."""
    _, body = http_get(RESULT_URL.format(uuid=uuid), key)
    if not body:
        return None
    try:
        return prune_result(json.loads(body))
    except ValueError:
        return None


def _num(v) -> float | None:
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def _int(v) -> int | None:
    f = _num(v)
    return None if f is None else int(f)


def to_snapshot(result: dict | None, html: str | None, ref: str = "") -> Snapshot:
    """A Snapshot from a urlscan.io result (pruned or full) and the saved page."""
    r = result or {}
    if "data" in r and "requests" not in r:
        r = prune_result(r)
    page, task, lists, stats = (r.get(k) or {} for k in ("page", "task", "lists", "stats"))
    return Snapshot(
        ref=ref or task.get("uuid", ""), html=html,
        url=page.get("url", "") or "", domain=page.get("domain", "") or "", title=page.get("title", "") or "",
        language=page.get("language", "") or "", status=_int(page.get("status")), mime=page.get("mimeType", "") or "",
        server=page.get("server", "") or "", ip=page.get("ip", "") or "", asn=page.get("asn", "") or "",
        country=page.get("country", "") or "", redirected=page.get("redirected", "") or "",
        domain_age_days=_num(page.get("domainAgeDays")), apex_age_days=_num(page.get("apexDomainAgeDays")),
        tls_age_days=_num(page.get("tlsAgeDays")), tls_valid_days=_num(page.get("tlsValidDays")),
        tls_issuer=page.get("tlsIssuer", "") or "", tls_valid_from=page.get("tlsValidFrom", "") or "",
        scan_time=task.get("time", "") or "", scan_method=task.get("method", "") or "",
        first_url=task.get("url", "") or "",
        requests=[Request(method=q.get("method") or "", url=q.get("url") or "", type=q.get("type") or "",
                          mime=q.get("mimeType") or "", status=_int(q.get("status")), hash=q.get("hash") or "",
                          size=_int(q.get("size"))) for q in r.get("requests") or []],
        files=list(lists.get("hashes") or []), domains=list(lists.get("domains") or []),
        ips=list(lists.get("ips") or []), countries=list(lists.get("countries") or []),
        link_domains=list(lists.get("linkDomains") or []), urls=len(lists.get("urls") or []) if lists else None,
        total_links=_int(stats.get("totalLinks")), secure_share=_num(stats.get("securePercentage")))


class UrlscanSource:
    name = "urlscan"

    def __init__(self, key: str | None, cache: Path | None = None, page_size: int = PAGE_SIZE,
                 max_pages: int = MAX_PAGES, pause_s: float = PAUSE_S) -> None:
        self.key, self.cache = key, Path(cache) if cache else paths.data("urlscan_dom")
        self.page_size, self.max_pages, self.pause_s = page_size, max_pages, pause_s

    def run_query(self, query: str, via: str, budget: int) -> Discovery:
        """One query with paging (at most max_pages pages)."""
        d = Discovery()
        after = None
        received = 0
        for page in range(self.max_pages):
            if d.searches >= budget:
                d.complete, d.note = False, "budget"
                break
            r = search(query, self.key, size=self.page_size, search_after=after)
            d.searches += 1
            time.sleep(self.pause_s)
            if r["status"] == 429:
                log.warning("urlscan.io rate limit reached")
                d.complete, d.note = False, "rate limit"
                break
            if r["status"] != 200:
                log.warning("search failed (HTTP %s %s): %s", r["status"], r.get("error", ""), query[:120])
                d.complete, d.note = False, f"HTTP {r['status']}"
                break
            results = r["body"].get("results", [])
            d.candidates += [c for c in (candidate(x, via, query) for x in results) if c]
            received += len(results)
            total = r["body"].get("total")
            more = r["body"].get("has_more")
            if more is None:
                more = received < total if total is not None else len(results) >= self.page_size
            if not more:
                return d
            if page + 1 == self.max_pages:
                break
            sort = results[-1].get("sort") if results else None
            next_after = ",".join(str(v) for v in sort) if sort else None
            if not next_after or next_after == after:
                d.complete, d.note = False, "missing or repeated cursor"
                return d
            after = next_after
        if d.complete:
            d.complete, d.note = False, "page cap"
        return d

    def _run(self, plan: list[tuple[str, str]], since: str, until: str, budget: int) -> Discovery:
        out = Discovery()
        seen: set[str] = set()
        for via, q in plan:
            windows = [(since, until)]
            while windows:
                start, end = windows.pop()
                d = self.run_query(f"{q} AND {date_clause(start, end)}", via, budget - out.searches)
                out.searches += d.searches
                for c in d.candidates:
                    if not c.ref or c.ref not in seen:
                        out.candidates.append(c)
                        if c.ref:
                            seen.add(c.ref)
                if d.complete:
                    continue
                if d.note == "page cap" and budget - out.searches >= 2:
                    first, last = parse_time(start), parse_time(end)
                    if last - first >= timedelta(seconds=2):
                        middle = (first + (last - first) / 2).isoformat().replace("+00:00", "Z")
                        # Inclusive ranges overlap at the midpoint. The scan ref deduplicates results.
                        windows.extend([(middle, end), (start, middle)])
                        continue
                out.complete, out.note = False, d.note
                return out
        return out

    def discover(self, pack, since: str, until: str, budget: int) -> Discovery:
        return self._run(queries(pack), since, until, budget)

    def similar(self, title: str, since: str, until: str, budget: int) -> Discovery:
        return self._run([("pivot", f"page.title:{quote(title)}")], since, until, budget)

    def snapshot(self, c: Candidate) -> Snapshot | None:
        if not c.ref:
            return None
        result = fetch_result(c.ref, self.key)
        html = fetch_dom(c.ref, self.key, self.cache)
        if result is None and html is None:
            return None
        return to_snapshot(result, html, c.ref)

    def screenshot(self, c: Candidate) -> bytes | None:
        if not c.ref:
            return None
        _, png = http_get(SHOT_URL.format(uuid=c.ref), self.key)
        return png if png and png.startswith(b"\x89PNG") and len(png) <= SHOT_LIMIT else None
