"""R4: the international PhreshPhish subset for the transfer experiment (phase 2, run 10).

PhreshPhish (Hugging Face phreshphish/phreshphish, CC BY 4.0, anti-phishing research only). Train
split only. The Hungarian rows are left out (tested in the Phase 1 pilot).

Steps (each one writes to data/research/bert/pp-intl/; nothing here trains):
  meta    the metadata columns of the train files (no HTML): file, row, sha256, url, label, target,
          date, lang, lang_score, and the row groups of each file
  select  the candidate rows: lang != hu, lang_score >= 0.9, caps per target and registered domain,
          about half phish and half benign, from a few files only (a row group is read as a whole)
  fetch   the HTML of the candidate rows, converted at once to the training input form of
          phreshphish.py (plain); the HTML itself is not kept
  check   the overlap checks against the pre-holdout Trawler data, the near-copy caps, then the
          frozen subset with its SHA-256 and the audit (class balance, languages, campaigns, removals)

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_intl.py meta|select|fetch|check
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).parent))

DATA = Path("data/research/bert")
OUT = DATA / "pp-intl"
REPO = "hf://datasets/phreshphish/phreshphish/data"
SUBSET = DATA / "phreshphish_intl.jsonl.gz"          # the frozen subset (finetune input form)
AUDIT = Path(__file__).parent / "summary" / "pp-intl-subset.json"
TARGET_ROWS = 5000          # after all checks
CANDIDATES = 7000           # before the checks (about 30% are expected to go)
PER_TARGET = 50
PER_DOMAIN = 2
MIN_LANG_SCORE = 0.9
MIN_BODY = 100
NEAR_EVAL, NEAR, MAX_COPIES = 0.8, 0.9, 2
SEED = 11
MAX_DOWNLOAD = 3.0e9  # bytes of Parquet files read for the HTML (approved: about 2 to 3 GB)


def duck():
    import duckdb
    c = duckdb.connect()
    c.sql("SET threads=2")
    return c


def retry(fn, what: str):
    for attempt in range(8):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - HTTP 429 and network errors: wait and try again
            if attempt == 7:
                raise
            print(f"  {what}: {str(e)[:80]}; wait 90 s", flush=True)
            time.sleep(90)


def train_files() -> list[str]:
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    names = retry(lambda: fs.ls("datasets/phreshphish/phreshphish/data", detail=False), "list")
    return sorted(f"hf://{n}" for n in names if n.rsplit("/", 1)[-1].startswith("train-") and n.endswith(".parquet"))


def cmd_meta(_args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "meta.jsonl.gz"
    done = set()
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as h:
            done = {json.loads(line)["file"] for line in h}
    files = train_files()
    print(f"{len(files)} train files, {len(done)} done", flush=True)
    c = duck()
    groups = {}
    gfile = OUT / "row-groups.json"
    if gfile.exists():
        groups = json.loads(gfile.read_text())
    for k, f in enumerate(files):
        if f in done:
            continue
        rows = retry(lambda: c.sql(
            f"select file_row_number, sha256, url, label, target, cast(date as varchar), lang, lang_score "
            f"from read_parquet('{f}', file_row_number=true)").fetchall(), f.rsplit("/", 1)[-1])
        rg = retry(lambda: c.sql(f"select row_group_id, row_group_num_rows, sum(total_compressed_size) "
                                 f"from parquet_metadata('{f}') group by all order by 1").fetchall(), "metadata")
        groups[f] = [[int(a), int(b), int(s)] for a, b, s in rg]
        with gzip.open(out, "at", encoding="utf-8") as h:
            for r in rows:
                h.write(json.dumps({"file": f, "row": r[0], "sha256": r[1], "url": r[2], "label": r[3],
                                    "target": r[4], "date": r[5], "lang": r[6], "lang_score": r[7]}) + "\n")
        gfile.write_text(json.dumps(groups))
        print(f"  {k + 1}/{len(files)} {f.rsplit('/', 1)[-1]}: {len(rows)} rows, {len(rg)} row groups, "
              f"{sum(x[2] for x in groups[f]) / 1e9:.2f} GB", flush=True)


def reg_domain(url: str) -> tuple[str, str]:
    import tldextract
    try:
        p = urlsplit(url if "://" in url else "https://" + url)
        host = (p.hostname or "").lower()
    except ValueError:
        return "", ""
    e = tldextract.extract(host, include_psl_private_domains=True)
    return host, (e.top_domain_under_public_suffix or host)


def read_meta() -> list[dict]:
    with gzip.open(OUT / "meta.jsonl.gz", "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def cmd_select(_args) -> None:
    """Choose the files first (a few, whose rows look like the whole train split), then the rows."""
    meta = read_meta()
    groups = json.loads((OUT / "row-groups.json").read_text())
    ok = [m for m in meta if m["lang"] and m["lang"] != "hu" and (m["lang_score"] or 0) >= MIN_LANG_SCORE
          and m["label"] in ("phish", "benign") and m["url"]]
    by_file = collections.defaultdict(list)
    for m in ok:
        by_file[m["file"]].append(m)
    rng = random.Random(SEED)
    files = sorted(by_file)
    rng.shuffle(files)
    # Files in random order until the candidate pool has enough rows of each class after the caps.
    chosen, pool = [], []
    per_target, per_dom = collections.Counter(), collections.Counter()
    for f in files:
        if sum(g[2] for x in chosen + [f] for g in groups[x]) > MAX_DOWNLOAD:
            break                                   # the approved download size
        chosen.append(f)
        rows = by_file[f]
        rng.shuffle(rows)
        for m in rows:
            host, rd = reg_domain(m["url"])
            if not rd:
                continue
            t = (m["target"] or "none").lower() if m["label"] == "phish" else "benign:" + rd
            named = m["label"] == "phish" and t not in ("none", "other", "unknown", "")
            if per_dom[rd] >= PER_DOMAIN or (named and per_target[t] >= PER_TARGET):
                continue
            per_dom[rd] += 1
            per_target[t] += 1
            pool.append(dict(m, host=host, rd=rd))
        cls = collections.Counter(m["label"] for m in pool)
        if min(cls["phish"], cls["benign"]) >= CANDIDATES // 2:
            break
    cand = []
    for lab in ("phish", "benign"):
        rows = [m for m in pool if m["label"] == lab]
        cand += rows[:CANDIDATES // 2]
    size = sum(g[2] for f in chosen for g in groups[f])
    whole = collections.Counter(m["lang"] for m in ok)
    sub = collections.Counter(m["lang"] for m in cand)
    out = {"files": chosen, "files_gb": round(size / 1e9, 2), "candidates": len(cand),
           "by_label": dict(collections.Counter(m["label"] for m in cand)),
           "lang_top_whole": whole.most_common(12), "lang_top_candidates": sub.most_common(12),
           "date_range": [min(m["date"] for m in cand), max(m["date"] for m in cand)]}
    (OUT / "candidates.json").write_text(json.dumps(cand))
    (OUT / "select.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_fetch(_args) -> None:
    from export import brand_line
    from phreshphish import _title
    from trawler.evidence import page_text
    from trawler.pack import load as load_pack
    from trawler.stages.filter import Filter

    cand = json.loads((OUT / "candidates.json").read_text())
    want = collections.defaultdict(dict)
    for m in cand:
        want[m["file"]][m["row"]] = m
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    out = OUT / "fetched.jsonl.gz"
    done = set()
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as h:
            done = {json.loads(line)["file"] for line in h}
    c = duck()
    for k, (f, rows) in enumerate(sorted(want.items())):
        if f in done:
            continue
        got = retry(lambda: c.sql(
            f"select file_row_number, html from read_parquet('{f}', file_row_number=true) "
            f"where file_row_number in ({', '.join(map(str, sorted(rows)))})").fetchall(), f.rsplit("/", 1)[-1])
        with gzip.open(out, "at", encoding="utf-8") as h:
            for row, html in got:
                m = rows[row]
                pt = page_text(html or "", m["host"]) if html else None
                inputs = (pt.inputs if pt else []) or []
                other = any(fh != m["host"] for fh in (pt.form_hosts if pt else []))
                path = urlsplit(m["url"] if "://" in m["url"] else "https://" + m["url"]).path
                head = [f"url: {m['host']}{path}", f"title: {_title(html or '')}",
                        f"description: {(pt.description if pt else '') or 'none'}",
                        brand_line(m["host"], {"brand_in_title": False}, flt, brands),
                        f"form: {', '.join(inputs[:12]) or 'none'} | posts to: "
                        f"{('other host' if other else 'same site') if inputs else 'no form'}"]
                body = (pt.text if pt else "") or ""
                h.write(json.dumps({"file": f, "row": row, "sha256": m["sha256"], "host": m["host"], "rd": m["rd"],
                                    "label": m["label"], "target": m["target"], "date": m["date"], "lang": m["lang"],
                                    "title": _title(html or ""), "body_chars": len(body),
                                    "plain": "\n".join(head + ["---", body or "(no saved page)"])},
                                   ensure_ascii=False) + "\n")
        print(f"  {k + 1}/{len(want)} {f.rsplit('/', 1)[-1]}: {len(got)} rows", flush=True)


def cmd_check(_args) -> None:
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    import collect as C
    from common import load
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title

    with gzip.open(OUT / "fetched.jsonl.gz", "rt", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    audit = {"fetched": len(rows), "removed": collections.OrderedDict()}

    def drop(name: str, keep: list[bool]) -> None:
        nonlocal rows
        audit["removed"][name] = {"rows": int(sum(not k for k in keep)),
                                  "phish": int(sum(not k and r["label"] == "phish" for k, r in zip(keep, rows)))}
        rows = [r for r, k in zip(rows, keep) if k]

    drop("empty page (less than 100 characters of text)", [r["body_chars"] >= MIN_BODY for r in rows])
    seen = set()
    keep = []
    for r in rows:
        keep.append(r["sha256"] not in seen)
        seen.add(r["sha256"])
    drop("exact duplicate (sha256)", keep)

    # Trawler pre-holdout data: training/gap/labels stores (exclude file), the research store, the
    # evaluation pages (October time test, gap pages, Step B pages). No holdout page is read.
    excl = C.load_exclude(DATA / "data-research" / "exclude.json.gz")
    import sqlite3
    db = sqlite3.connect(f"file:{(DATA / 'research-copy.db').as_posix()}?mode=ro", uri=True)
    r_hosts = {h.lower() for (h,) in db.execute("SELECT hostname FROM sites WHERE substr(first_scan,1,19) < '2026-12-08T00:00:00'")}
    r_doms = {d.lower() for (d,) in db.execute("SELECT registered_domain FROM research_pages") if d}
    drop("host or registered domain in the Trawler data",
         [not (C.sha(r["host"]) in excl["hosts"] or C.sha(r["rd"]) in excl["domains"]
               or r["host"] in r_hosts or r["rd"] in r_doms) for r in rows])

    trawler = load()
    times = np.array([t["time"] for t in trawler])
    oct_test = [t for t, tm in zip(trawler, times) if tm == "test"]
    train_pages = [t for t, tm in zip(trawler, times) if tm == "train"]
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(line) for line in h]
    stepb = []
    sb = DATA / "results" / "targeted-diagnostic.npz"
    if sb.exists():
        stepb_uuids = set(np.load(sb)["uuid"].tolist())
        stepb = [{"plain": p} for p in _stepb_plain(stepb_uuids)]
    eval_titles = set()
    for t in oct_test + gap:
        if t.get("label") not in ("legit", None) or t.get("y", 0) != 0:
            kt = kit_title(_title_of(t["plain"]))
            if len(kt) >= KIT_TITLE_MIN:
                eval_titles.add(kt)
    drop("phish kit title in a Trawler evaluation group",
         [not (r["label"] == "phish" and len(kit_title(r["title"])) >= KIT_TITLE_MIN
               and kit_title(r["title"]) in eval_titles) for r in rows])

    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=2, max_features=300_000, sublinear_tf=True)
    body = lambda s: s.split("\n---\n", 1)[-1][:4000]  # noqa: E731
    ev_text = [body(t["plain"]) for t in oct_test + gap + stepb]
    tr_text = [body(t["plain"]) for t in train_pages]
    vec.fit([body(r["plain"]) for r in rows] + ev_text + tr_text)
    X = vec.transform([body(r["plain"]) for r in rows])
    E = vec.transform(ev_text)
    near_eval = np.zeros(len(rows), dtype=bool)
    for a in range(0, len(rows), 1000):
        near_eval[a:a + 1000] = cosine_similarity(X[a:a + 1000], E).max(1) >= NEAR_EVAL
    drop(f"near copy of a Trawler evaluation page (cosine >= {NEAR_EVAL})", list(~near_eval))
    X = vec.transform([body(r["plain"]) for r in rows])
    T = vec.transform(tr_text)
    near_tr = np.zeros(len(rows), dtype=bool)
    for a in range(0, len(rows), 1000):
        near_tr[a:a + 1000] = cosine_similarity(X[a:a + 1000], T).max(1) >= NEAR
    drop(f"near copy of a Trawler training page (cosine >= {NEAR})", list(~near_tr))

    # Near copies inside the subset: clusters (cosine >= NEAR), at most MAX_COPIES rows per cluster
    # and per phish kit title.
    X = vec.transform([body(r["plain"]) for r in rows])
    ii, jj = [], []
    for a in range(0, len(rows), 500):
        blk = cosine_similarity(X[a:a + 500], X)
        r, c = np.where(blk >= NEAR)
        ii.append(r + a)
        jj.append(c)
    ii, jj = np.concatenate(ii), np.concatenate(jj)
    S = csr_matrix((np.ones(len(ii), dtype=np.int8), (ii, jj)), shape=(len(rows), len(rows)))
    _, comp = connected_components(S, directed=False)
    per_c, per_t, keep = collections.Counter(), collections.Counter(), []
    for r, cc in zip(rows, comp):
        kt = kit_title(r["title"]) if r["label"] == "phish" else ""
        ok = per_c[cc] < MAX_COPIES and (len(kt) < KIT_TITLE_MIN or per_t[kt] < MAX_COPIES)
        keep.append(ok)
        if ok:
            per_c[cc] += 1
            if len(kt) >= KIT_TITLE_MIN:
                per_t[kt] += 1
    drop(f"more than {MAX_COPIES} near copies (cosine >= {NEAR}) or rows of one phish kit title", keep)

    # Balance: equal classes, at most TARGET_ROWS rows.
    rng = random.Random(SEED)
    by = {lab: [r for r in rows if r["label"] == lab] for lab in ("phish", "benign")}
    n = min(len(by["phish"]), len(by["benign"]), TARGET_ROWS // 2)
    final = []
    for lab, rs in by.items():
        rng.shuffle(rs)
        final += rs[:n]
    audit["removed"]["class balance (random, equal classes)"] = {"rows": len(rows) - len(final),
                                                                 "phish": len(by["phish"]) - n}
    rows = sorted(final, key=lambda r: r["sha256"])
    with gzip.open(SUBSET, "wt", encoding="utf-8") as h:
        for r in rows:
            y = 2 if r["label"] == "phish" else 0
            h.write(json.dumps({"uuid": "ppi-" + r["sha256"][:16], "y": y, "label": "scam" if y else "legit",
                                "raw": r["label"], "target": r["target"], "source": "phreshphish",
                                "lang": r["lang"], "date": r["date"], "plain": r["plain"]}, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(SUBSET.read_bytes()).hexdigest()
    ph = [r for r in rows if r["label"] == "phish"]
    camp = _campaigns(ph)
    audit.update({
        "frozen_file": SUBSET.name, "frozen_sha256": digest, "rows": len(rows),
        "by_label": dict(collections.Counter(r["label"] for r in rows)),
        "languages": dict(collections.Counter(r["lang"] for r in rows).most_common()),
        "phish_languages": dict(collections.Counter(r["lang"] for r in ph).most_common(15)),
        "phish_targets_distinct": len({(r["target"] or "none").lower() for r in ph}),
        "phish_target_largest_share": round(collections.Counter((r["target"] or "none").lower() for r in ph)
                                            .most_common(1)[0][1] / max(len(ph), 1), 3),
        "phish_target_none_or_other": sum((r["target"] or "none").lower() in ("none", "other", "") for r in ph),
        "phish_registered_domains": len({r["rd"] for r in ph}),
        "phish_campaigns_domain_or_kit_title": camp,
        "benign_registered_domains": len({r["rd"] for r in rows if r["label"] == "benign"}),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        "pages_with_password_field": sum("password" in r["plain"].split("\n---\n")[0] for r in rows),
        "checks_against": {"exclude_file": "training, gap, labels and collector stores, pre-holdout",
                           "research_store": "Step A/B, pre-holdout", "october_test": len(oct_test),
                           "gap_pages": len(gap), "step_b_pages": len(stepb), "trawler_train_pages": len(train_pages),
                           "holdout": "not read"}})
    AUDIT.write_text(json.dumps(audit, indent=1, ensure_ascii=False))
    print(json.dumps(audit, indent=1, ensure_ascii=False))


def _title_of(plain: str) -> str:
    for line in plain.split("\n")[:3]:
        if line.startswith("title: "):
            return line[7:]
    return ""


def _campaigns(ph: list[dict]) -> int:
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in ph:
        find(("d", r["rd"]))
        kt = kit_title(r["title"])
        if len(kt) >= KIT_TITLE_MIN:
            parent[find(("d", r["rd"]))] = find(("t", kt))
    return len({find(("d", r["rd"])) for r in ph})


def _stepb_plain(uuids: set[str]) -> list[str]:
    from score_targeted import plain_inputs
    from trawler.classifier import records
    from trawler.classifier.records import build
    records._write_cache = lambda path, recs: None
    store = DATA / "research-copy.db"
    recs = [r for r in build([store]) if r["uuid"] in uuids]
    return list(plain_inputs(store, recs).values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("meta", "select", "fetch", "check"))
    args = ap.parse_args()
    {"meta": cmd_meta, "select": cmd_select, "fetch": cmd_fetch, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
