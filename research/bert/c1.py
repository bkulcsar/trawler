"""C1 input: compact evidence on the claimed brand, the registered domain and the form destination.

Built only from data that exists when a page is scored: the hostname, the registered domain of
the site record, the saved page (title, description, text, form actions) and a fixed version of
the brand pack. Nothing comes from the label, the labeler or a later scan. A missing field, or a
domain that is not in the pack, stays "unknown".

Values:
    brand claim       the first pack brand in the hostname (matcher), else in the title, else in
                      the description or the first 2,000 characters of the text; an international
                      brand name of the pack (no domains in the pack) only from the title.
    domain            official    the registered domain is a domain of the claimed brand
                      third party the registered domain is a domain of another pack brand
                      unknown     anything else (also: a brand with no domains in the pack)
    form sends to     no form / same site or not stated / official / third party / unknown
                      (the first form action host outside the registered domain decides);
                      "unknown" also when the page was not saved.

Commands:
    build       write data/research/bert/c1/c1.jsonl.gz (October pages + eligible gap pages)
                and results/c1-coverage.json
    PYTHONPATH=. research/.venv/Scripts/python research/bert/c1.py build --store data/gap.db
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, HOLDOUT_START, load  # noqa: E402

C1 = DATA / "c1"
R = DATA / "results"
PACK_FILES = [Path("trawler/packs/hu/pack.yaml"), Path("trawler/packs/hu/brands.yaml")]
# The pack version used for C1. build stops if the files change.
PACK_SHA256 = {
    "trawler/packs/hu/pack.yaml": None,
    "trawler/packs/hu/brands.yaml": None,
}
BODY_CHARS = 2000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def under(host: str, domains) -> bool:
    host = (host or "").lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in domains)


class Evidence:
    def __init__(self) -> None:
        from trawler.pack import load as load_pack
        from trawler.stages.filter import Filter

        self.pack = load_pack("hu")
        self.flt = Filter(self.pack)
        self.brands = {b.id: b for b in self.pack.watchlist.brands}
        self.phrase_brand: dict[str, str] = {}
        for bid, items in self.pack.title_phrases.items():
            for p in items:
                self.phrase_brand[p.lower()] = bid
        long_p = sorted((p for p in self.phrase_brand if len(p) > 3), key=len, reverse=True)
        short_p = sorted({p for items in self.pack.title_phrases.values() for p in items if len(p) <= 3},
                         key=len, reverse=True)
        self.long_re = re.compile("(?i)(" + "|".join(map(re.escape, long_p)) + ")")
        self.short_re = re.compile(r"\b(" + "|".join(map(re.escape, short_p)) + r")\b")
        self.intl_re = re.compile(r"(?i)\b(" + "|".join(map(re.escape, self.pack.intl_brands)) + r")\b")

    def brand_in(self, text: str) -> str | None:
        """The pack brand of the first title phrase in the text (long phrases any case, short exact)."""
        hits = [(m.start(), self.phrase_brand[m.group(1).lower()]) for m in self.long_re.finditer(text)]
        hits += [(m.start(), self.phrase_brand[m.group(1).lower()]) for m in self.short_re.finditer(text)]
        return min(hits)[1] if hits else None

    def relation(self, host: str, brand: str | None) -> str:
        if brand in self.brands and under(host, self.brands[brand].domains):
            return "official"
        if any(under(host, b.domains) for bid, b in self.brands.items() if bid != brand):
            return "third party"
        return "unknown"

    def fields(self, hostname: str, reg: str | None, title: str, description: str, text: str | None,
               inputs: list[str] | None, form_hosts: list[str] | None, saved: bool) -> dict:
        brand, source = None, "none"
        best = self.flt.matcher.match(hostname).best
        if best:
            brand, source = best.brand, "hostname"
        elif (b := self.brand_in(title or "")):
            brand, source = b, "title"
        elif (b := self.brand_in(" ".join([description or "", (text or "")[:BODY_CHARS]]))):
            brand, source = b, "text"
        elif (m := self.intl_re.search(title or "")):
            brand, source = m.group(1), "title (international, no domains in the pack)"
        name = self.brands[brand].name if brand in self.brands else (brand or "none")
        reg_known = bool(reg)
        domain = self.relation(reg, brand) if (brand and reg_known) else ("unknown" if brand else "no brand claim")
        if not saved:
            form = "unknown"
        elif not inputs and not form_hosts:
            form = "no form"
        else:
            other = [h for h in (form_hosts or []) if not (reg and under(h, [reg]))]
            form = self.relation(other[0], brand) if other else "same site or not stated"
        line = f"evidence: brand claim {name} ({source}) | domain: {domain} | form sends to: {form}"
        return {"brand": brand, "brand_source": source, "registered_domain_known": reg_known,
                "domain": domain, "form": form, "saved": saved, "line": line}


def c1_text(plain: str, line: str) -> str:
    """The `plain` input with the evidence line as the last head line (the body is unchanged)."""
    head, body = plain.split("\n---\n", 1)
    return f"{head}\n{line}\n---\n{body}"


def build(args) -> None:
    from export import DBS
    from trawler.classifier import dataset
    from trawler.evidence import page_text

    for p in PACK_FILES:
        want = PACK_SHA256[p.as_posix()]
        if want and sha256(p) != want:
            sys.exit(f"{p} changed since the C1 pack version was fixed: stop")
    store = Path(args.store)
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    if db.execute("SELECT COUNT(*) FROM sites WHERE first_scan >= ?", (HOLDOUT_START,)).fetchone()[0]:
        sys.exit("the store has holdout pages: stop")
    rows = load()
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(x) for x in h]
    want = {r["uuid"]: ("time-" + r["time"] if r["time"] != "none" else "brand-search") for r in rows}
    want.update({g["uuid"]: "gap" for g in gap})
    meta = {r["uuid"]: r for r in rows} | {g["uuid"]: g for g in gap}
    pages = {p.uuid: p for p in dataset.load(DBS + [store], with_content=False) if p.uuid in want}
    by_name = {p.name: p for p in DBS + [store]}
    ev = Evidence()
    C1.mkdir(parents=True, exist_ok=True)
    out = []
    for uuid, part in want.items():
        p = pages[uuid]
        snap = dataset.load_snapshot(by_name[p.store], uuid)
        pt = page_text(snap.html, p.hostname) if snap.html else None
        f = ev.fields(p.hostname, p.site.get("registered_domain"), p.site.get("title") or "",
                      pt.description if pt else "", pt.text if pt else None,
                      pt.inputs if pt else None, pt.form_hosts if pt else None, pt is not None)
        m = meta[uuid]
        out.append({"uuid": uuid, "part": part, "label": m["label"], "raw": m["raw"],
                    "login": bool(m.get("f", {}).get("password_field") or m.get("f", {}).get("card_field")),
                    **f})
    # The login flag of the October rows comes from the S3 feature rows (as b_counts.py).
    from trawler.classifier.records import build as rec_build
    feats = {r["uuid"]: r["f"] for r in rec_build(DBS)}
    for o in out:
        if o["part"] != "gap":
            fr = feats[o["uuid"]]
            o["login"] = bool(fr.get("password_field") or fr.get("card_field"))
    with gzip.open(C1 / "c1.jsonl.gz", "wt", encoding="utf-8") as h:
        for o in out:
            h.write(json.dumps(o, ensure_ascii=False) + "\n")
    cov = coverage(out, ev)
    (R / "c1-coverage.json").write_text(json.dumps(cov, indent=1), encoding="utf-8")
    print(json.dumps(cov["summary"], indent=1))


def coverage(out: list[dict], ev: Evidence) -> dict:
    def kind(o):
        if o["label"] == "scam":
            return o["raw"]
        if o["label"] == "casino":
            return "casino"
        return "legit login/payment" if o["login"] else "legit other"

    cells = defaultdict(list)
    for o in out:
        cells[(o["part"], kind(o))].append(o)
        cells[("all", kind(o))].append(o)
    summary = {}
    for (part, k), os_ in sorted(cells.items()):
        n = len(os_)
        summary[f"{part} | {k}"] = {
            "pages": n,
            "saved_page": sum(o["saved"] for o in os_),
            "registered_domain_known": sum(o["registered_domain_known"] for o in os_),
            "brand_claim": dict(Counter(o["brand_source"] for o in os_)),
            "domain": dict(Counter(o["domain"] for o in os_)),
            "form": dict(Counter(o["form"] for o in os_)),
        }
    pack = {p.as_posix(): sha256(p) for p in PACK_FILES}
    return {"pack": {"files_sha256": pack, "brands": len(ev.brands),
                     "brand_domains": sum(len(b.domains) for b in ev.brands.values()),
                     "title_phrases": len(ev.phrase_brand), "intl_brands": len(ev.pack.intl_brands),
                     "authorized_third_party_list": "none in the pack: 'third party' = a domain of another pack brand",
                     "status_in_file": "brands.yaml: the domain lists come from memory and are NOT verified"},
            "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--store", required=True)
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
