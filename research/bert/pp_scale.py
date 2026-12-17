"""Experiment D: a larger international PhreshPhish subset, about 20,000 rows (phase 2, run 12).

The run 10 subset (4,396 rows) is kept where it is still eligible. New rows come from the train split
of PhreshPhish (Hugging Face phreshphish/phreshphish, CC BY 4.0), never Hungarian. Diversity first:
  - at most 1 new row per registered domain (2 with the old rows), at most 100 rows per named target
  - languages are sampled in proportion to the square root of their size, so rare languages get more
  - the files are read in a fixed random order until the download budget is used
The checks are those of pp_intl.py and pp_hu.py, on the union of the old and the new rows (the old
rows go first, so a near-copy cap keeps an old row before a new one):
  empty page, exact duplicate, Trawler host or domain, kit title in an evaluation group, near copy of an
  evaluation page (0.8: October test and later, gap, Step B), near copy of a training page (0.9),
  overlap with the 75 Hungarian rows of C, more than 2 rows of one near-copy cluster or kit title.
Then equal classes (old rows first), at most 20,000 rows. Each step writes to data/research/bert/pp-scale/.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_scale.py select|extend|fetch|check
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pp_intl  # noqa: E402
from common import DATA  # noqa: E402

OUT = DATA / "pp-scale"
OLD = DATA / "pp-intl"
OLD_SUBSET = DATA / "phreshphish_intl.jsonl.gz"
HU = DATA / "phreshphish_hu_c.jsonl.gz"
SUBSET = DATA / "phreshphish_intl_d.jsonl.gz"
AUDIT = Path(__file__).parent / "summary" / "pp-intl-d-subset.json"
TARGET_ROWS = 20_000
NEW_PHISH, NEW_BENIGN = 14_000, 8_000      # new candidates (about 40% of new phish rows are expected to go)
PER_TARGET, PER_DOMAIN = 100, 2
MAX_DOWNLOAD = 14.0e9                      # bytes of new Parquet files (about half of the train split)
SEED = 12
MIN_BODY, NEAR_EVAL, NEAR, MAX_COPIES = 100, 0.8, 0.9, 2
STAGE1_SEC_PER_ROW = 93.9 * 60 / 4146      # measured in run 10 (stage 1, seed 1)
STAGE2_MIN = 152                           # measured in run 11 (arm C, mean of three seeds)


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def named(t: str) -> bool:
    return t not in ("none", "other", "unknown", "")


def cmd_select(_args) -> None:
    meta = pp_intl.read_meta()
    groups = json.loads((OLD / "row-groups.json").read_text())
    old_sel = json.loads((OLD / "select.json").read_text())
    old_cand = {c["sha256"] for c in json.loads((OLD / "candidates.json").read_text())}
    old_fetched = {r["sha256"]: r for r in read(OLD / "fetched.jsonl.gz")}
    old_rows = read(OLD_SUBSET)
    old_sha = {r["uuid"][4:] for r in old_rows}
    old_meta = [r for s, r in old_fetched.items() if s[:16] in old_sha]
    # The old rows set the starting counts of the caps.
    per_dom = collections.Counter(r["rd"] for r in old_meta)
    per_target = collections.Counter((r["target"] or "none").lower() for r in old_meta if r["label"] == "phish")

    rng = random.Random(SEED)
    files = sorted(f for f in groups if f not in set(old_sel["files"]))
    rng.shuffle(files)
    chosen, size = [], 0
    for f in files:
        s = sum(g[2] for g in groups[f])
        if size + s > MAX_DOWNLOAD:
            continue
        chosen.append(f)
        size += s
    chosen_set = set(chosen)
    ok = [m for m in meta if m["file"] in chosen_set and m["lang"] and m["lang"] != "hu"
          and (m["lang_score"] or 0) >= pp_intl.MIN_LANG_SCORE and m["label"] in ("phish", "benign")
          and m["url"] and m["sha256"] not in old_cand]
    for m in ok:
        m["host"], m["rd"] = pp_intl.reg_domain(m["url"])
    ok = [m for m in ok if m["rd"]]

    cand = []
    for lab, want in (("phish", NEW_PHISH), ("benign", NEW_BENIGN)):
        rows = [m for m in ok if m["label"] == lab]
        rng.shuffle(rows)
        by_lang = collections.defaultdict(list)
        for m in rows:
            by_lang[m["lang"]].append(m)
        # Square-root quotas; a language that has too few rows gives its rest to the others.
        quota, left, langs = {}, want, sorted(by_lang, key=lambda k: len(by_lang[k]))
        while langs:
            w = {k: math.sqrt(len(by_lang[k])) for k in langs}
            tot = sum(w.values())
            k = langs[0]
            q = min(len(by_lang[k]), round(left * w[k] / tot))
            quota[k] = q
            left -= q
            langs = langs[1:]
        got = []
        for k in sorted(by_lang):
            n = 0
            for m in by_lang[k]:
                if n >= quota[k]:
                    break
                t = (m["target"] or "none").lower()
                if per_dom[m["rd"]] >= 1 or (lab == "phish" and named(t) and per_target[t] >= PER_TARGET):
                    continue                                  # one new row per domain
                per_dom[m["rd"]] += 1
                if lab == "phish":
                    per_target[t] += 1
                got.append(m)
                n += 1
        # Second pass: the caps leave some quotas short; fill the rest from any language, same caps.
        taken = {m["sha256"] for m in got}
        for m in rows:
            if len(got) >= want:
                break
            t = (m["target"] or "none").lower()
            if m["sha256"] in taken or per_dom[m["rd"]] >= 1 or (lab == "phish" and named(t) and per_target[t] >= PER_TARGET):
                continue
            per_dom[m["rd"]] += 1
            if lab == "phish":
                per_target[t] += 1
            got.append(m)
        cand += got
    # The old benign rows that only the run 10 class balance removed (already fetched, no download).
    reuse = [r for s, r in old_fetched.items() if s[:16] not in old_sha and r["label"] == "benign"]
    out = {"files_new": len(chosen), "files_new_gb": round(size / 1e9, 2),
           "train_split_gb": round(sum(g[2] for f in groups for g in groups[f]) / 1e9, 2),
           "candidates_new": dict(collections.Counter(m["label"] for m in cand)),
           "old_fetched_benign_reused": len(reuse),
           "new_phish_languages": collections.Counter(m["lang"] for m in cand if m["label"] == "phish").most_common(20),
           "new_benign_languages": collections.Counter(m["lang"] for m in cand if m["label"] == "benign").most_common(20),
           "new_phish_named_targets": len({(m["target"] or "").lower() for m in cand
                                           if m["label"] == "phish" and named((m["target"] or "").lower())}),
           "new_registered_domains": len({m["rd"] for m in cand})}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(cand))
    (OUT / "select.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_extend(_args) -> None:
    """Round 2: the near-copy cap removed more phish rows than expected, so phish candidates also come
    from the train files that round 1 did not read (the rest of the split). Same caps; the counts of
    round 1 and of the old rows go on. The new rows are added to candidates.json, and fetch reads
    only the files that it has not read yet."""
    meta = pp_intl.read_meta()
    groups = json.loads((OLD / "row-groups.json").read_text())
    old_sel = json.loads((OLD / "select.json").read_text())
    cand = json.loads((OUT / "candidates.json").read_text())
    old_fetched = read(OLD / "fetched.jsonl.gz")
    used_files = set(old_sel["files"]) | {m["file"] for m in cand}
    files = sorted(f for f in groups if f not in used_files)
    seen = {m["sha256"] for m in cand} | {r["sha256"] for r in old_fetched}
    per_dom = collections.Counter(r["rd"] for r in old_fetched) + collections.Counter(m["rd"] for m in cand)
    per_target = collections.Counter((m["target"] or "none").lower() for m in list(old_fetched) + cand
                                     if m["label"] == "phish")
    ok = [m for m in meta if m["file"] in set(files) and m["lang"] and m["lang"] != "hu"
          and (m["lang_score"] or 0) >= pp_intl.MIN_LANG_SCORE and m["label"] == "phish"
          and m["url"] and m["sha256"] not in seen]
    rng = random.Random(SEED + 1)
    rng.shuffle(ok)
    got = []
    for m in ok:
        m["host"], m["rd"] = pp_intl.reg_domain(m["url"])
        t = (m["target"] or "none").lower()
        if not m["rd"] or per_dom[m["rd"]] >= 1 or (named(t) and per_target[t] >= PER_TARGET):
            continue
        per_dom[m["rd"]] += 1
        per_target[t] += 1
        got.append(m)
    size = sum(g[2] for f in files for g in groups[f])
    (OUT / "candidates.json").write_text(json.dumps(cand + got))
    sel = json.loads((OUT / "select.json").read_text())
    sel["round2"] = {"files": len(files), "files_gb": round(size / 1e9, 2), "phish_candidates": len(got),
                     "phish_languages": collections.Counter(m["lang"] for m in got).most_common(20)}
    (OUT / "select.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel["round2"], indent=1))


def cmd_fetch(_args) -> None:
    pp_intl.OUT = OUT                                   # the same fetch and input form as run 10
    pp_intl.cmd_fetch(None)


def cmd_check(_args) -> None:
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    import collect as C
    from clean_pp import host as hu_host
    from clean_pp import reg as hu_reg
    from common import load
    from pp_intl import _campaigns, _stepb_plain, _title_of
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title

    old_sha = {r["uuid"][4:] for r in read(OLD_SUBSET)}
    old_all = read(OLD / "fetched.jsonl.gz")
    old = [dict(r, origin="run10") for r in old_all if r["sha256"][:16] in old_sha]
    reuse = [dict(r, origin="run10_reserve") for r in old_all if r["sha256"][:16] not in old_sha and r["label"] == "benign"]
    new = [dict(r, origin="new") for r in read(OUT / "fetched.jsonl.gz")]
    rows = old + reuse + new                              # this order is the priority order
    audit = {"rows_in": {"run10_subset": len(old), "run10_benign_reserve": len(reuse), "new": len(new)},
             "removed": collections.OrderedDict()}

    def drop(name: str, keep: list[bool]) -> None:
        nonlocal rows
        audit["removed"][name] = {
            "rows": int(sum(not k for k in keep)),
            "phish": int(sum(not k and r["label"] == "phish" for k, r in zip(keep, rows))),
            "of_them_run10_subset": int(sum(not k and r["origin"] == "run10" for k, r in zip(keep, rows)))}
        rows = [r for r, k in zip(rows, keep) if k]

    drop("empty page (less than 100 characters of text)", [r["body_chars"] >= MIN_BODY for r in rows])
    seen, keep = set(), []
    for r in rows:
        keep.append(r["sha256"] not in seen)
        seen.add(r["sha256"])
    drop("exact duplicate (sha256)", keep)

    trawler = load()
    times = np.array([t["time"] for t in trawler])
    train_pages = [t for t, tm in zip(trawler, times) if tm == "train"]
    eval_pages = [t for t, tm in zip(trawler, times) if tm != "train"]
    gap = read(DATA / "gap" / "gap.jsonl.gz")
    stepb = [{"plain": p} for p in _stepb_plain(set(np.load(DATA / "results" / "targeted-diagnostic.npz")["uuid"].tolist()))]
    excl = C.load_exclude(DATA / "data-research" / "exclude.json.gz")
    import sqlite3
    db = sqlite3.connect(f"file:{(DATA / 'research-copy.db').as_posix()}?mode=ro", uri=True)
    r_hosts = {h.lower() for (h,) in db.execute(
        "SELECT hostname FROM sites WHERE substr(first_scan,1,19) < '2026-12-08T00:00:00'")}
    r_doms = {d.lower() for (d,) in db.execute("SELECT registered_domain FROM research_pages") if d}
    t_hosts = {hu_host(t) for t in trawler + gap + stepb}
    t_doms = {hu_reg(h) for h in t_hosts}
    drop("host or registered domain in the Trawler data",
         [not (C.sha(r["host"]) in excl["hosts"] or C.sha(r["rd"]) in excl["domains"] or r["host"] in r_hosts
               or r["rd"] in r_doms or r["host"] in t_hosts or r["rd"] in t_doms) for r in rows])

    eval_titles = set()
    for t in eval_pages + gap:
        if t.get("y", 0) != 0:
            kt = kit_title(_title_of(t["plain"]))
            if len(kt) >= KIT_TITLE_MIN:
                eval_titles.add(kt)
    drop("phish kit title in a Trawler evaluation group",
         [not (r["label"] == "phish" and len(kit_title(r["title"])) >= KIT_TITLE_MIN
               and kit_title(r["title"]) in eval_titles) for r in rows])

    hu = read(HU)
    first = lambda s: s.split("\n---\n", 1)[-1][:4000]  # noqa: E731
    ev_text = [first(t["plain"]) for t in eval_pages + gap + stepb]
    tr_text = [first(t["plain"]) for t in train_pages]
    hu_text = [first(t["plain"]) for t in hu]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=2, max_features=300_000, sublinear_tf=True)
    vec.fit([first(r["plain"]) for r in rows] + ev_text + tr_text + hu_text)

    def max_sim(texts: list[str]) -> np.ndarray:
        X = vec.transform([first(r["plain"]) for r in rows])
        E = vec.transform(texts)
        out = np.zeros(len(rows))
        for a in range(0, len(rows), 1000):
            out[a:a + 1000] = cosine_similarity(X[a:a + 1000], E).max(1)
        return out

    ms = max_sim(ev_text)
    audit["max_cosine_to_evaluation_before_check"] = round(float(ms.max()), 3)
    drop(f"near copy of an evaluation page (cosine >= {NEAR_EVAL})", list(ms < NEAR_EVAL))
    ms = max_sim(tr_text)
    drop(f"near copy of a Trawler training page (cosine >= {NEAR})", list(ms < NEAR))
    hu_hosts = {hu_host(t) for t in hu}
    hu_doms = {hu_reg(h) for h in hu_hosts}
    ms = max_sim(hu_text)
    audit["max_cosine_to_hungarian_rows"] = round(float(ms.max()), 3)
    drop("overlap with the 75 Hungarian rows of C (host, domain or cosine >= 0.9)",
         [not (r["host"] in hu_hosts or r["rd"] in hu_doms or s >= NEAR) for r, s in zip(rows, ms)])

    X = vec.transform([first(r["plain"]) for r in rows])
    ii, jj = [], []
    for a in range(0, len(rows), 500):
        r_, c_ = np.where(cosine_similarity(X[a:a + 500], X) >= NEAR)
        ii.append(r_ + a)
        jj.append(c_)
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

    # Equal classes, at most TARGET_ROWS; the run 10 rows go first, then new rows at random.
    rng = random.Random(SEED)
    n = min(sum(r["label"] == "phish" for r in rows), sum(r["label"] == "benign" for r in rows), TARGET_ROWS // 2)
    final = []
    for lab in ("phish", "benign"):
        rs = [r for r in rows if r["label"] == lab]
        first_rs = [r for r in rs if r["origin"] == "run10"]
        rest = [r for r in rs if r["origin"] != "run10"]
        rng.shuffle(rest)
        final += (first_rs + rest)[:n]
    audit["removed"]["class balance (equal classes, run 10 rows first)"] = {
        "rows": len(rows) - len(final), "phish": sum(r["label"] == "phish" for r in rows) - n,
        "of_them_run10_subset": sum(r["origin"] == "run10" for r in rows) - sum(r["origin"] == "run10" for r in final)}
    rows = sorted(final, key=lambda r: r["sha256"])
    with gzip.open(SUBSET, "wt", encoding="utf-8") as h:
        for r in rows:
            y = 2 if r["label"] == "phish" else 0
            h.write(json.dumps({"uuid": "ppi-" + r["sha256"][:16], "y": y, "label": "scam" if y else "legit",
                                "raw": r["label"], "target": r["target"], "source": "phreshphish",
                                "lang": r["lang"], "date": r["date"], "plain": r["plain"]}, ensure_ascii=False) + "\n")
    ph = [r for r in rows if r["label"] == "phish"]
    tg = collections.Counter((r["target"] or "none").lower() for r in ph)
    train_rows = len(rows) - 500
    audit.update({
        "frozen_file": SUBSET.name, "frozen_sha256": hashlib.sha256(SUBSET.read_bytes()).hexdigest(),
        "rows": len(rows), "by_label": dict(collections.Counter(r["label"] for r in rows)),
        "by_origin": dict(collections.Counter(r["origin"] for r in rows)),
        "languages_count": len({r["lang"] for r in rows}),
        "languages": dict(collections.Counter(r["lang"] for r in rows).most_common()),
        "phish_languages": dict(collections.Counter(r["lang"] for r in ph).most_common(20)),
        "phish_language_largest_share": round(collections.Counter(r["lang"] for r in ph).most_common(1)[0][1] / len(ph), 3),
        "phish_targets_distinct": len(tg),
        "phish_target_largest_share": round(tg.most_common(1)[0][1] / len(ph), 3),
        "phish_target_none_or_other": sum(v for k, v in tg.items() if not named(k)),
        "phish_registered_domains": len({r["rd"] for r in ph}),
        "phish_campaigns_domain_or_kit_title": _campaigns(ph),
        "benign_registered_domains": len({r["rd"] for r in rows if r["label"] == "benign"}),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        "pages_with_password_field": sum("password" in r["plain"].split("\n---\n")[0] for r in rows),
        "stage1": {"held_out_rows": 500, "train_rows": train_rows, "epochs": 1, "batch": 16, "peak_lr": 5e-5,
                   "warmup": "linear, 10% of the steps", "decay": "linear to 0 at the end of the epoch",
                   "steps": math.ceil(train_rows / 16)},
        "runtime_estimate_hours": {"stage1_per_seed": round(train_rows * STAGE1_SEC_PER_ROW / 3600, 1),
                                   "stage2_per_seed": round(STAGE2_MIN / 60, 1),
                                   "three_seeds": round(3 * (train_rows * STAGE1_SEC_PER_ROW / 3600 + STAGE2_MIN / 60), 1)},
        "checks_against": {"exclude_file": "training, gap, labels and collector stores, pre-holdout",
                           "research_store": "Step A/B, pre-holdout", "october_test_and_later": len(eval_pages),
                           "gap_pages": len(gap), "step_b_pages": len(stepb), "trawler_train_pages": len(train_pages),
                           "hungarian_rows": len(hu), "holdout": "not read"}})
    sel = json.loads((OUT / "select.json").read_text())
    r2 = sel.get("round2", {"files": 0, "files_gb": 0.0})
    audit["download"] = {"new_files": sel["files_new"] + r2["files"],
                         "new_files_gb": round(sel["files_new_gb"] + r2["files_gb"], 2),
                         "round1_gb": sel["files_new_gb"], "round2_phish_only_gb": r2["files_gb"],
                         "run10_files_gb_already_read": 2.75, "train_split_gb": sel["train_split_gb"]}
    AUDIT.write_text(json.dumps(audit, indent=1, ensure_ascii=False))
    print(json.dumps(audit, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "extend", "fetch", "check"))
    args = ap.parse_args()
    {"select": cmd_select, "extend": cmd_extend, "fetch": cmd_fetch, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
