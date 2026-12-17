"""Human review: a small package of selected pages, a local review page, and the import.

    python -m labeler review-pack [--out data/review.zip]
        On the Pi. Select the pages from data/backfill.db and data/labels.db and write a zip
        with review.json and the screenshots of the selected pages only.
    python -m labeler review-serve review.zip [--port 8765]
        On the review computer. A page on http://127.0.0.1:8765. Each verdict is written at once
        to <package>-verdicts.json next to the zip, so a stop loses nothing.
    python -m labeler review-import review-verdicts.json
        On the Pi. Write the verdicts to labels.human_verdict of both stores.

Groups (each page is in the first group that it matches):
  brand_random  phishing or lookalike from the random search (an unbiased sample): all
  brand_local   phishing or lookalike with a local target: a page in a pack language, a
                brand of the pack with the scope of this country, or any brand of the pack on
                a page with no language: all
  unsure        unsure on a pack-language page: a fixed random sample
  benign_sign   benign on a pack-language page with a brand or form sign that Sonnet read:
                a fixed random sample (brand scams that the models missed)

Safety. The package has no saved page (DOM) and no link: only the screenshot (PNG) and text
fields. The review page writes all the text with textContent, and shows the URL as text. The
server listens on 127.0.0.1 only, and it refuses requests with another Host or Origin.
"""

from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import paths
from .pack import Pack
from .store import now

PAGE = Path(__file__).with_name("review.html")
BRAND_SCAMS = ("phishing", "lookalike")
SIGNS = ("brand_in_host", "brand_in_title", "password_field", "card_field", "intl_brand")
VERDICTS = ("phishing", "lookalike", "other_scam", "gambling", "benign", "parked", "cannot_tell")
UUID = re.compile(r"^[0-9a-fA-F-]{8,64}$")

ITEM_SQL = """
SELECT l.uuid, l.hostname, l.category, l.confidence, l.brand, l.sample, l.filter_reason,
       l.haiku_category, l.haiku_confidence, l.sonnet_category, l.sonnet_confidence, l.human_verdict,
       s.source, s.url, s.title, s.language, s.apex_age_days, s.first_scan, s.country, s.tls_issuer,
       n.screenshot
FROM labels l LEFT JOIN sites s USING (hostname) LEFT JOIN snapshots n USING (uuid)
"""


def _last_verdicts(db: sqlite3.Connection) -> dict[tuple[str, int], dict]:
    out = {}
    for host, level, asks, reasons in db.execute(
            "SELECT hostname, level, asks_for, reasons FROM verdicts ORDER BY id"):
        out[(host, level)] = {"asks_for": asks or "", "reasons": reasons or ""}
    return out


def _signs(filter_reason: str | None) -> set[str]:
    return set((filter_reason or "").split(",")) - {""}


def _brands(pack: Pack) -> tuple[set[str], set[str]]:
    """(the brands of this country only, all the brands of the pack), as lower-case ids."""
    every = {b.id.lower() for b in pack.watchlist.brands}
    return {b.id.lower() for b in pack.watchlist.brands if b.scope != "international"}, every


def group_of(item: dict, pack: Pack, brands: tuple[set[str], set[str]]) -> str:
    """The review group of a page, or '' if the page is not for review."""
    language = item.get("language") or ""
    hu_page = language in pack.languages
    cat = item.get("category")
    if cat in BRAND_SCAMS:
        if item.get("source") == "language":
            return "brand_random"
        brand = (item.get("brand") or "").lower()
        # A pack brand that also works abroad (OTP, UniCredit, DHL) counts only on a page with no
        # language: the same brand on an Italian or German page has another target country.
        if hu_page or brand in brands[0] or (brand in brands[1] and not language):
            return "brand_local"
        return ""
    if not hu_page:
        return ""
    if cat == "unsure":
        return "unsure"
    if cat == "benign" and item.get("sonnet_category") and _signs(item.get("filter_reason")) & set(SIGNS):
        return "benign_sign"
    return ""


def select(dbs: list[Path], pack: Pack, unsure: int, benign: int, seed: int) -> list[dict]:
    """The pages for the review, in a fixed random order (the groups are mixed)."""
    national = _brands(pack)
    seen: set[str] = set()
    groups: dict[str, list[dict]] = {"brand_random": [], "brand_local": [], "unsure": [], "benign_sign": []}
    for path in dbs:
        db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        last = _last_verdicts(db)
        for row in db.execute(ITEM_SQL + " ORDER BY l.uuid"):
            item = dict(row)
            if item["hostname"] in seen:
                continue           # the same host in both stores: keep the first store
            seen.add(item["hostname"])
            g = group_of(item, pack, national)
            if not g:
                continue
            v2 = last.get((item["hostname"], 2), {})
            v1 = last.get((item["hostname"], 1), {})
            item.update(group=g, db=path.name, asks_for=v2.get("asks_for") or v1.get("asks_for", ""),
                        sonnet_reasons=v2.get("reasons", ""), haiku_reasons=v1.get("reasons", ""))
            groups[g].append(item)
        db.close()
    rnd = random.Random(seed)
    for g, n in (("unsure", unsure), ("benign_sign", benign)):
        if len(groups[g]) > n:
            groups[g] = rnd.sample(groups[g], n)
    items = [i for g in groups.values() for i in g]
    rnd.shuffle(items)
    return items


def build_package(dbs: list[Path], pack: Pack, out: Path, unsure: int = 30, benign: int = 20,
                  seed: int = 1, root: Path | None = None) -> dict:
    root = root or paths.DATA.parent   # the stored screenshot paths start with data/
    items = select(dbs, pack, unsure, benign, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    with zipfile.ZipFile(out, "w") as z:
        for item in items:
            counts[item["group"]] = counts.get(item["group"], 0) + 1
            shot = item.get("screenshot") or ""      # a path under the app folder, '' if none
            src = root / shot if shot else None
            item["screenshot"] = bool(src and src.is_file())
            if item["screenshot"]:
                z.write(src, f"shots/{item['uuid']}.png", compress_type=zipfile.ZIP_STORED)
        meta = {"created": now(), "pack": pack.country, "stores": [p.name for p in dbs],
                "groups": counts, "verdicts": list(VERDICTS), "items": items}
        z.writestr("review.json", json.dumps(meta, ensure_ascii=False, indent=1),
                   compress_type=zipfile.ZIP_DEFLATED)
    return {"items": len(items), "groups": counts,
            "screenshots": sum(1 for i in items if i["screenshot"]), "file": str(out)}


# --- The review page ---

def verdicts_path(package: Path) -> Path:
    return package.with_name(package.stem + "-verdicts.json")


def load_verdicts(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("verdicts", {})
    except (OSError, ValueError):
        return {}


def save_verdict(path: Path, package: str, uuid: str, verdict: str, note: str) -> dict:
    """Write one verdict at once (an empty verdict removes it). The write is atomic."""
    verdicts = load_verdicts(path)
    if verdict:
        verdicts[uuid] = {"verdict": verdict, "note": note[:500], "at": now()}
    else:
        verdicts.pop(uuid, None)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"package": package, "verdicts": verdicts}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, path)
    return verdicts


def make_server(package: Path, port: int = 8765) -> ThreadingHTTPServer:
    z = zipfile.ZipFile(package)
    meta = json.loads(z.read("review.json"))
    uuids = {i["uuid"] for i in meta["items"]}
    shots = set(z.namelist())
    out = verdicts_path(package)
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # no request log on the console
            pass

        def _allowed(self) -> bool:
            # Only this page may use the server: a check against DNS rebinding and other sites.
            port_s = str(self.server.server_address[1])
            ok_hosts = {f"127.0.0.1:{port_s}", f"localhost:{port_s}"}
            origin = self.headers.get("Origin")
            return (self.headers.get("Host") in ok_hosts
                    and (origin is None or origin.removeprefix("http://") in ok_hosts))

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):  # noqa: N802
            if not self._allowed():
                return self._send(403, b"forbidden", "text/plain")
            if self.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/items":
                return self._json({**meta, "reviewed": load_verdicts(out), "verdicts_file": out.name})
            m = re.fullmatch(r"/shot/([0-9a-fA-F-]+)\.png", self.path)
            if m and m.group(1) in uuids and f"shots/{m.group(1)}.png" in shots:
                return self._send(200, z.read(f"shots/{m.group(1)}.png"), "image/png")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            if not self._allowed() or self.path != "/api/verdict":
                return self._send(403, b"forbidden", "text/plain")
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._send(415, b"json only", "text/plain")
            try:
                body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 10_000)))
                uuid, verdict, note = body["uuid"], body.get("verdict", ""), str(body.get("note", ""))
            except (ValueError, KeyError, TypeError):
                return self._json({"error": "bad request"}, 400)
            if uuid not in uuids or (verdict and verdict not in VERDICTS):
                return self._json({"error": "unknown page or verdict"}, 400)
            done = save_verdict(out, package.name, uuid, verdict, note)
            return self._json({"ok": True, "reviewed": len(done)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


# --- Import ---

def import_verdicts(path: Path, dbs: list[Path]) -> dict:
    verdicts = json.loads(path.read_text(encoding="utf-8")).get("verdicts", {})
    stats = {"verdicts": len(verdicts), "written": 0, "agree": 0, "disagree": []}
    for p in dbs:
        db = sqlite3.connect(p, timeout=30)
        for uuid, v in verdicts.items():
            if not UUID.match(uuid) or v.get("verdict") not in VERDICTS:
                continue
            row = db.execute("SELECT category, hostname FROM labels WHERE uuid = ?", (uuid,)).fetchone()
            if not row:
                continue
            db.execute("UPDATE labels SET human_verdict = ? WHERE uuid = ?", (v["verdict"], uuid))
            stats["written"] += 1
            if row[0] == v["verdict"]:
                stats["agree"] += 1
            else:
                stats["disagree"].append((row[1], row[0], v["verdict"]))
        db.commit()
        db.close()
    return stats
