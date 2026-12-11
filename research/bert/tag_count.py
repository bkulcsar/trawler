"""Search-only count of a new positive source: Hungarian urlscan.io scans that their submitter tagged
as phishing or malicious (task.tags). Research only; no page, DOM, screenshot or result is fetched,
no page is opened, no LLM is called.

Our urlscan.io plan cannot search the urlscan verdict fields (`verdicts.*`, `labels`: HTTP 403), so
the submitter tags are the discovery signal. A tag is a hint, not a label: every count here is
provisional until the pages are fetched, labelled and grouped.

Steps (each one reported as the number of results that survive it):
  1. raw results of the search (dedup by scan id); each query ends before the holdout start;
  2. the holdout cut: scan time strictly before 2026-12-08T00:00:00Z (parsed, as collect.py);
  3. one row per hostname (the latest scan);
  4. the existing exclusions of collect.py (exclude.json.gz: training and gap pages): known host,
     then known registered domain, then known kit title; the evaluation (gap) part is shown too;
  5. hosts or registered domains that the research searches (Step A/B) already found;
  6. the rest: new candidates. Grouped from metadata only (registered domain + kit title; and with the
     server IP as a lower bound). Brand signs from the pack (host, title, international brand).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/tag_count.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import collect as C  # noqa: E402

DATA = Path("data/research/bert")
OUT_DIR = DATA / "tag-search"
SUMMARY = Path(__file__).parent / "summary" / "tag-count.json"
TAGS = ("phishing", "malicious", "smishing", "impersonation", '"fake shop"', "scam", "fraud", "possiblethreat")
PHISH_TAGS = {"phishing", "smishing", "impersonation", "malicious", "possiblethreat"}
GAMBLING_TAGS = {"unlicensed-gambling", "sms-casino", "gambling", "casino"}
WINDOWS = {"same_as_brand_queries": ("2026-09-10T00:00:00Z", C.HOLDOUT_START),
           "earlier": ("2026-03-01T00:00:00Z", "2026-09-10T00:00:00Z")}
SCOPES = {"language_hu": "page.language:hu",
          "tld_hu_other_language": "page.tld:hu AND NOT page.language:hu"}
MAX_PAGES = 30


def run_search(key: str) -> tuple[list[dict], list[dict]]:
    from trawler.sources.urlscan import search
    rows, log = [], []
    tag_clause = "task.tags:(" + " OR ".join(TAGS) + ")"
    for wname, (start, end) in WINDOWS.items():
        for sname, scope in SCOPES.items():
            q = f"{tag_clause} AND {scope} AND {C.search_dates(start, min(end, C.HOLDOUT_START))}"
            after, got, total, status = None, 0, None, None
            for _ in range(MAX_PAGES):
                r = search(q, key, size=100, search_after=after)
                time.sleep(1.5)
                status = r["status"]
                if status != 200:
                    break
                res = r["body"].get("results", [])
                total = r["body"].get("total")
                for x in res:
                    rows.append({"window": wname, "scope": sname, "id": x.get("_id"),
                                 "task": {k: (x.get("task") or {}).get(k) for k in ("time", "tags", "uuid")},
                                 "page": {k: (x.get("page") or {}).get(k) for k in
                                          ("domain", "apexDomain", "title", "ip", "asnname", "language", "tld")}})
                got += len(res)
                if len(res) < 100 or got >= min(total or 0, 10000):   # has_more is not reliable
                    break
                after = ",".join(str(v) for v in res[-1]["sort"])
            log.append({"window": wname, "scope": sname, "status": status, "total": total, "fetched": got,
                        "error": r.get("error"), "complete": status == 200 and (total is None or got >= min(total, 10000))})
    return rows, log


def gap_exclude() -> dict:
    """Hosts, registered domains and kit titles (scam and casino labels) of the gap EVALUATION pages
    (the exported gap pages; gap.db also holds other pages)."""
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        ev = {json.loads(line)["uuid"]: json.loads(line)["label"] for line in h}
    db = sqlite3.connect("file:data/gap.db?mode=ro", uri=True)
    out = {"hosts": set(), "domains": set(), "titles": set()}
    for host, rd, title, uuid, fs in db.execute("SELECT hostname, registered_domain, title, uuid, first_scan FROM sites"):
        if uuid not in ev or not C.before_holdout(fs):
            continue
        out["hosts"].add(C.sha(host.lower()))
        out["domains"].add(C.sha((rd or host).lower()))
        t = kit_title(title)
        if ev[uuid] != "legit" and len(t) >= KIT_TITLE_MIN:
            out["titles"].add(C.sha(t))
    out["pages"] = len(ev)
    return out


def research_found(store: Path) -> tuple[dict, dict]:
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    hosts = {h.lower(): s for h, s in db.execute(
        "SELECT h.hostname, MIN(h.stream) FROM research_hits h GROUP BY h.hostname")}
    doms = {d.lower(): s for d, s in db.execute(
        "SELECT registered_domain, MIN(stream) FROM research_pages GROUP BY registered_domain") if d}
    return hosts, doms


def groups_of(cands: list[dict], with_ip: bool) -> int:
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    from trawler.classifier.dataset import KIT_TITLE_MIN
    for c in cands:
        root = ("d", c["rd"])
        find(root)
        if len(c["kt"]) >= KIT_TITLE_MIN:
            union(root, ("t", c["kt"]))
        if with_ip and c["ip"]:
            union(root, ("ip", c["ip"]))
    roots = {find(("d", c["rd"])) for c in cands}
    for c in cands:
        c["group" + ("_ip" if with_ip else "")] = str(find(("d", c["rd"])))
    return len(roots)


# Metadata review (title, tags, group size only; no page is read). Provisional: a tag is a hint.
SIGN_T = re.compile(r"(?i)(hitelesít|verif|bejelentkez|belépés|login|sign.?in|ellenőrzés|security|biztonsági|jelszó|"
                    r"password|fiók|account|számla|fizet|payment|kártya|card|bank|hitel|credit|kölcsön|zálog|befektet|"
                    r"invest|crypto|kripto|bitcoin|wallet|tárca|csomag|szállít|parcel|delivery|nyeremény|ajándék|prize|"
                    r"files collection|dokumentum|document|shared file|megosztott)")
SIGN_TAG = {"crypto-scam", "drainer", "investment-scam-sweep", "trezor", "smishing", "impersonation", "scam", "fraud"}
CASINO_T = re.compile(r"(?i)(official site ᐉ|hivatalos oldal ᐉ|casino|kaszinó|slot|bet\b|játékterem)")
STRONG_TAG = {"crypto-scam", "drainer", "trezor", "smishing"}
STRONG_T = re.compile(r"(?i)^(hitelesítés / verification|biztonsági ellenőrzés|files collection)|bank\W+-\W+belépés")
# Titles that the review read as information pages, articles, shops or games (not phishing).
BENIGN_T = re.compile(r"(?i)(iban szám|atm-ek|valuta|bankmonitor|fiókok, atm|autó- és motorkölcsönzés|cow revolution|"
                      r"névjegykártya|hogyan különböztessük|uefa|norteneshop|banksywebshop|barevolution)")


def review(cands: list[dict]) -> dict:
    """Plausible phishing from metadata, then tiers by group over both windows together."""
    for k in cands:
        tags, t = set(k["tags"]), (k["title"] or "").strip()
        if CASINO_T.search(t) or k["kind"] == "gambling":
            k["meta"] = "gambling"
        elif k["brand_in_host"] or k["brand_in_title"] or k["intl_brand"] or tags & SIGN_TAG or SIGN_T.search(t):
            k["meta"] = "plausible_phishing"
        else:
            k["meta"] = "no_phishing_sign"
    pl = [k for k in cands if k["meta"] == "plausible_phishing"]
    groups_of(pl, False)
    for k in pl:
        t = (k["title"] or "").strip()
        k["tier"] = ("strong" if set(k["tags"]) & STRONG_TAG or STRONG_T.search(t)
                     else "likely_benign" if BENIGN_T.search(t) else "weak")
    order = ["strong", "weak", "likely_benign"]
    gt: dict = {}
    for k in pl:
        gt[k["group"]] = min(gt.get(k["group"], "likely_benign"), k["tier"], key=order.index)
    out = {"metadata_kind": {w: dict(Counter(k["meta"] for k in cands if k["window"] == w)) for w in WINDOWS}}
    for w in list(WINDOWS) + ["both"]:
        ks = [k for k in pl if w == "both" or k["window"] == w]
        strong = [k for k in ks if gt[k["group"]] == "strong"]
        out[w] = {"plausible_groups_by_tier": dict(Counter(gt[g] for g in {k["group"] for k in ks})),
                  "strong_pages": len(strong),
                  "strong_groups_hungarian_title_or_pack_brand": len({k["group"] for k in strong if k["brand_in_host"]
                      or k["brand_in_title"] or re.search(r"[áéíóöőúüű]", k["title"] or "")}),
                  "strong_groups_crypto_wallet": len({k["group"] for k in strong
                                                      if set(k["tags"]) & {"crypto-scam", "drainer", "trezor"}}),
                  "strong_groups_with_pack_brand_sign": len({k["group"] for k in strong
                                                             if k["brand_in_host"] or k["brand_in_title"]})}
    return out


def main() -> None:
    from trawler.classifier.dataset import kit_title
    from trawler.pack import load as load_pack
    from trawler.stages.filter import Filter

    ap = argparse.ArgumentParser()
    ap.add_argument("--research-store", default=str(DATA / "research-copy.db"))
    ap.add_argument("--exclude", default=str(DATA / "data-research" / "exclude.json.gz"))
    ap.add_argument("--reuse", action="store_true", help="use the saved search results, no new search")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_file = OUT_DIR / "results.json.gz"
    if args.reuse:
        with gzip.open(raw_file, "rt", encoding="utf-8") as h:
            saved = json.load(h)
        rows, log = saved["rows"], saved["log"]
    else:
        key = Path("data/urlscan.key").read_text(encoding="utf-8").strip()
        rows, log = run_search(key)
        with gzip.open(raw_file, "wt", encoding="utf-8") as h:
            json.dump({"rows": rows, "log": log}, h)

    flt = Filter(load_pack("hu"))
    excl, gap = C.load_exclude(Path(args.exclude)), gap_exclude()
    r_hosts, r_doms = research_found(Path(args.research_store))
    out = {"signal": "submitter tags (task.tags); the urlscan verdict fields are not searchable on our plan",
           "tags": TAGS, "cutoff_exclusive": C.HOLDOUT_START, "queries": log, "windows": {}}
    detail = []
    for w in WINDOWS:
        wr = [r for r in rows if r["window"] == w]
        st = {"1_raw_results": len({r["id"] for r in wr})}
        seen, kept = set(), []
        for r in wr:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            if C.before_holdout(r["task"]["time"]):
                kept.append(r)
        st["2_after_holdout_cut"] = len(kept)
        by_host: dict[str, dict] = {}
        for r in sorted(kept, key=lambda r: r["task"]["time"] or ""):
            h = (r["page"]["domain"] or "").lower()
            if h:
                by_host.setdefault(h, {"tags": set(), "scans": 0})
                by_host[h].update(last=r)
                by_host[h]["tags"] |= set(r["task"]["tags"] or [])
                by_host[h]["scans"] += 1
        st["3_unique_hosts"] = len(by_host)
        steps = Counter()
        gap_hit = Counter()
        cands = []
        for h, v in by_host.items():
            r = v["last"]
            m = flt.matcher.match(h)
            rd = (m.registered_domain or r["page"]["apexDomain"] or h).lower()
            kt = kit_title(r["page"]["title"])
            from trawler.classifier.dataset import KIT_TITLE_MIN
            why = ""
            if C.sha(h) in excl["hosts"]:
                why = "known_host"
            elif C.sha(rd) in excl["domains"]:
                why = "known_domain"
            elif len(kt) >= KIT_TITLE_MIN and C.sha(kt) in excl["titles"]:
                why = "known_title"
            if why:
                steps[why] += 1
                if (C.sha(h) in gap["hosts"] or C.sha(rd) in gap["domains"]
                        or (len(kt) >= KIT_TITLE_MIN and C.sha(kt) in gap["titles"])):
                    gap_hit[why] += 1
                continue
            if h in r_hosts or rd in r_doms:
                steps["found_by_research_searches"] += 1
                steps["found_by_" + (r_hosts.get(h) or r_doms.get(rd))] += 1
                continue
            title = r["page"]["title"] or ""
            sig = {"brand_in_host": bool(m.queued),
                   "brand_in_title": bool((flt.brand_long and flt.brand_long.search(title))
                                          or (flt.brand_short and flt.brand_short.search(title))),
                   "intl_brand": bool(flt.intl and flt.intl.search(f"{title} {h}")),
                   "gambling_in_title": bool(flt.gambling and flt.gambling.search(title)),
                   "legitimate_domain": flt.legitimate(h)}
            tags = {t.lower() for t in v["tags"]}
            kind = ("gambling" if (tags & GAMBLING_TAGS or sig["gambling_in_title"]) and not (tags & {"smishing", "impersonation"})
                    else "phishing_like" if tags & PHISH_TAGS else "other")
            cands.append({"host": h, "rd": rd, "kt": kt, "ip": r["page"]["ip"], "asn": r["page"]["asnname"],
                          "title": title, "time": r["task"]["time"], "scans": v["scans"], "tags": sorted(tags),
                          "kind": kind, **sig})
        st["4_excluded_existing"] = {k: steps[k] for k in ("known_host", "known_domain", "known_title")}
        st["4_of_which_in_gap_evaluation_groups"] = dict(gap_hit)
        st["4_after_existing_exclusions"] = len(by_host) - sum(st["4_excluded_existing"].values())
        st["5_found_by_research_searches"] = {k.removeprefix("found_by_"): n for k, n in steps.items()
                                              if k.startswith("found_by_")}
        st["6_new_candidates"] = len(cands)
        st["6_new_registered_domains"] = len({c["rd"] for c in cands})
        st["6_groups_domain_title"] = groups_of(cands, False)
        st["6_groups_domain_title_ip_lower_bound"] = groups_of(cands, True)
        pl = [c for c in cands if c["kind"] == "phishing_like" and not c["legitimate_domain"]]
        st["7_by_kind"] = dict(Counter(c["kind"] for c in cands))
        st["7_on_legitimate_or_allowlisted_domain"] = sum(c["legitimate_domain"] for c in cands)
        st["7_plausible_phishing"] = {
            "pages": len(pl), "registered_domains": len({c["rd"] for c in pl}),
            "groups_domain_title": len({c["group"] for c in pl}),
            "groups_with_ip_lower_bound": len({c["group_ip"] for c in pl}),
            "with_pack_brand_sign": len({c["group"] for c in pl if c["brand_in_host"] or c["brand_in_title"]}),
            "with_intl_brand_only": len({c["group"] for c in pl if c["intl_brand"]
                                         and not (c["brand_in_host"] or c["brand_in_title"])}),
            "no_brand_sign": len({c["group"] for c in pl if not (c["brand_in_host"] or c["brand_in_title"]
                                                               or c["intl_brand"])}),
            "groups_with_one_scan_only": len({c["group"] for c in pl}
                                             - {c["group"] for c in pl if c["scans"] > 1}),
            "months": dict(Counter((c["time"] or "")[:7] for c in pl))}
        st["7_missed_by_brand_queries"] = {
            "note": "new candidates, not found by the Step A/B brand searches",
            "with_pack_brand_sign_groups": st["7_plausible_phishing"]["with_pack_brand_sign"],
            "outside_the_pack_brands_groups": (st["7_plausible_phishing"]["with_intl_brand_only"]
                                               + st["7_plausible_phishing"]["no_brand_sign"])}
        known = PHISH_TAGS | GAMBLING_TAGS | {"fake shop", "scam", "fraud"}
        st["tag_counts_new_candidates"] = dict(Counter(t for c in cands for t in c["tags"] if t in known))
        asn = Counter(c["asn"] for c in pl)
        st["largest_asn_share_plausible"] = round(asn.most_common(1)[0][1] / len(pl), 3) if pl else None
        out["windows"][w] = st
        detail += [dict(c, window=w) for c in cands]
    out["review"] = review(detail)
    text = json.dumps(out, indent=1, ensure_ascii=False, default=list)
    if re.search(r'"[a-z0-9-]+\.(hu|com|net|org|eu|shop|online|info|site|xyz)"', text):
        sys.exit("a hostname-like string is in the summary: stop")
    SUMMARY.write_text(text, encoding="utf-8")
    (OUT_DIR / "candidates.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
