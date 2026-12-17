"""Recheck and freeze the Hungarian PhreshPhish rows for experiment C (phase 2, run 11).

Input: data/research/bert/phreshphish_hu_clean.jsonl.gz (the 110 rows that clean_pp.py kept in Phase
1). Output: data/research/bert/phreshphish_hu_c.jsonl.gz (finetune.py --extra phreshphish_hu_c) and
research/bert/summary/pp-hu-subset.json (no hostnames).

The checks run again against all current pre-holdout data, in this order, and each one reports the
rows that it removes:
  1. empty page (less than 100 characters of page text)
  2. exact duplicate (the same page text) inside the subset
  3. host or registered domain in the Trawler data (exclude file, research store, all Trawler pages,
     gap pages)
  4. scam kit title in an evaluation group (October test, the 532 later pages, gap, Step B)
  5. near copy of an evaluation page (cosine >= 0.8)
  6. near copy of a Trawler training page (cosine >= 0.9)
  7. overlap with the international subset: the same host or registered domain, the same page text,
     or a near copy (cosine >= 0.9)
  8. more than 2 rows of one registered domain, one scam kit title or one near-copy cluster
Near copies: cosine of TF-IDF character 4-grams of the first 4,000 characters of page text (as in
pp_intl.py). No holdout page is read.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_hu.py
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, load  # noqa: E402

SRC = DATA / "phreshphish_hu_clean.jsonl.gz"
OUT = DATA / "phreshphish_hu_c.jsonl.gz"
INTL = DATA / "phreshphish_intl.jsonl.gz"
AUDIT = Path(__file__).parent / "summary" / "pp-hu-subset.json"
MIN_BODY = 100
NEAR = 0.9
NEAR_EVAL = 0.8
MAX_COPIES = 2
FOLD = 2


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def main() -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.model_selection import GroupKFold

    import collect as C
    from clean_pp import body, host, kit, reg, title
    from pp_intl import _campaigns, _stepb_plain
    from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title

    rows = read(SRC)
    for r in rows:
        r["host"], r["rd"], r["title"] = host(r), reg(host(r)), title(r)
    audit = {"input": SRC.name, "input_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
             "input_rows": len(rows), "input_by_label": dict(collections.Counter(r["label"] for r in rows)),
             "removed": collections.OrderedDict()}

    def drop(name: str, keep: list[bool]) -> None:
        nonlocal rows
        audit["removed"][name] = {"rows": int(sum(not k for k in keep)),
                                  "scam": int(sum(not k and r["y"] == 2 for k, r in zip(keep, rows)))}
        rows = [r for r, k in zip(rows, keep) if k]

    # 1, 2
    drop("empty page (less than 100 characters of text)",
         [len(body(r).strip()) >= MIN_BODY and not r["plain"].endswith("(no saved page)") for r in rows])
    seen, keep = set(), []
    for r in rows:
        d = hashlib.sha256(body(r).encode()).hexdigest()
        keep.append(d not in seen)
        seen.add(d)
    drop("exact duplicate inside the subset", keep)

    # Trawler pre-holdout data. Evaluation pages: October test, the 532 later pages, gap, Step B.
    trawler = load()
    times = np.array([t["time"] for t in trawler])
    train_pages = [t for t, tm in zip(trawler, times) if tm == "train"]
    eval_pages = [t for t, tm in zip(trawler, times) if tm != "train"]
    gap = read(DATA / "gap" / "gap.jsonl.gz")
    stepb_uuids = set(np.load(DATA / "results" / "targeted-diagnostic.npz")["uuid"].tolist())
    stepb = [{"plain": p} for p in _stepb_plain(stepb_uuids)]
    excl = C.load_exclude(DATA / "data-research" / "exclude.json.gz")
    db = sqlite3.connect(f"file:{(DATA / 'research-copy.db').as_posix()}?mode=ro", uri=True)
    r_hosts = {h.lower() for (h,) in db.execute(
        "SELECT hostname FROM sites WHERE substr(first_scan,1,19) < '2026-12-08T00:00:00'")}
    r_doms = {d.lower() for (d,) in db.execute("SELECT registered_domain FROM research_pages") if d}
    t_hosts = {host(t) for t in trawler + gap + stepb}
    t_doms = {reg(h) for h in t_hosts}
    eval_doms = {reg(host(t)) for t in eval_pages + gap + stepb}

    # 3
    hit_eval = [r["rd"] in eval_doms for r in rows]
    keep = [not (C.sha(r["host"]) in excl["hosts"] or C.sha(r["rd"]) in excl["domains"] or r["host"] in r_hosts
                 or r["rd"] in r_doms or r["host"] in t_hosts or r["rd"] in t_doms) for r in rows]
    audit["removed_host_or_domain_in_evaluation_data"] = int(sum(h and not k for h, k in zip(hit_eval, keep)))
    drop("host or registered domain in the Trawler data", keep)

    # 4
    eval_titles = set()
    for t in eval_pages + gap:
        if t.get("y", 0) != 0:
            kt = kit_title(title(t))
            if len(kt) >= KIT_TITLE_MIN:
                eval_titles.add(kt)
    drop("scam kit title in a Trawler evaluation group",
         [not (r["y"] == 2 and kit(r) and kit(r) in eval_titles) for r in rows])

    # 5, 6, 7 (near copies)
    intl = read(INTL)
    first = lambda s: body({"plain": s})[:4000]  # noqa: E731
    ev_text = [first(t["plain"]) for t in eval_pages + gap + stepb]
    tr_text = [first(t["plain"]) for t in train_pages]
    in_text = [first(t["plain"]) for t in intl]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=2, max_features=300_000, sublinear_tf=True)
    vec.fit([first(r["plain"]) for r in rows] + ev_text + tr_text + in_text)

    def max_sim(texts: list[str]) -> np.ndarray:
        X = vec.transform([first(r["plain"]) for r in rows])
        return cosine_similarity(X, vec.transform(texts)).max(1) if rows else np.zeros(0)

    ms = max_sim(ev_text)
    audit["max_cosine_to_evaluation_before_check"] = round(float(ms.max()), 3) if len(ms) else None
    drop(f"near copy of an evaluation page (cosine >= {NEAR_EVAL})", list(ms < NEAR_EVAL))
    ms = max_sim(tr_text)
    drop(f"near copy of a Trawler training page (cosine >= {NEAR})", list(ms < NEAR))
    in_hosts = {host(t) for t in intl}
    in_doms = {reg(h) for h in in_hosts}
    in_bodies = {hashlib.sha256(body(t).encode()).hexdigest() for t in intl}
    ms = max_sim(in_text)
    audit["max_cosine_to_international_subset"] = round(float(ms.max()), 3) if len(ms) else None
    drop("overlap with the international subset (host, domain, same text or cosine >= 0.9)",
         [not (r["host"] in in_hosts or r["rd"] in in_doms
               or hashlib.sha256(body(r).encode()).hexdigest() in in_bodies or s >= NEAR)
          for r, s in zip(rows, ms)])

    # 8
    X = vec.transform([first(r["plain"]) for r in rows])
    ii, jj = np.where(cosine_similarity(X, X) >= NEAR)
    S = csr_matrix((np.ones(len(ii), dtype=np.int8), (ii, jj)), shape=(len(rows), len(rows)))
    _, comp = connected_components(S, directed=False)
    per_d, per_k, per_c, keep = collections.Counter(), collections.Counter(), collections.Counter(), []
    for r, cc in zip(rows, comp):
        k = kit(r)
        ok = per_d[r["rd"]] < MAX_COPIES and per_c[cc] < MAX_COPIES and not (k and per_k[k] >= MAX_COPIES)
        keep.append(ok)
        if ok:
            per_d[r["rd"]] += 1
            per_c[cc] += 1
            if k:
                per_k[k] += 1
    drop(f"more than {MAX_COPIES} rows of one domain, kit title or near-copy cluster", keep)

    with gzip.open(OUT, "wt", encoding="utf-8") as h:
        for r in rows:
            out = {k: v for k, v in r.items() if k not in ("host", "rd", "title")}
            h.write(json.dumps(dict(out, weight=1.0), ensure_ascii=False) + "\n")
    ph = [r for r in rows if r["y"] == 2]

    # The fixed Trawler training split (fold 2), for comparison.
    y = np.array([t["y"] for t in trawler])
    g = np.array([t["group"] for t in trawler])
    tr_all = np.where(times == "train")[0]
    a, v = list(GroupKFold(5, shuffle=True, random_state=2).split(tr_all, y[tr_all], g[tr_all]))[FOLD]

    def scam_counts(idx) -> dict:
        out = {}
        for raw in ("phishing", "lookalike", "other_scam"):
            sel = [i for i in idx if trawler[i]["raw"] == raw]
            out[raw] = {"pages": len(sel), "campaigns": len({trawler[i]["group"] for i in sel})}
        return out

    audit.update({
        "frozen_file": OUT.name, "frozen_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "rows": len(rows), "by_label": dict(collections.Counter(r["label"] for r in rows)),
        "scam_registered_domains": len({r["rd"] for r in ph}),
        "scam_kit_titles": len({kit(r) for r in ph if kit(r)}),
        "scam_campaigns_domain_or_kit_title": _campaigns(ph),
        "legit_registered_domains": len({r["rd"] for r in rows if r["y"] == 0}),
        "scam_targets_distinct": len({(r.get("target") or "none").lower() for r in ph}),
        "scam_target_none_or_other": sum((r.get("target") or "none").lower() in ("none", "other", "") for r in ph),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        "pages_with_password_field": {lab: sum("password" in r["plain"].split("\n---\n")[0].lower()
                                               for r in rows if r["label"] == lab) for lab in ("scam", "legit")},
        "fold2_training_split": {"pages": int(len(a)), "scam_types": scam_counts(tr_all[a])},
        "fold2_validation_split": {"pages": int(len(v)), "scam_types": scam_counts(tr_all[v])},
        "c_training_rows": int(len(a) + len(rows)),
        "checks_against": {"exclude_file": "training, gap, labels and collector stores, pre-holdout",
                           "research_store": "Step A/B, pre-holdout", "october_test_and_later": len(eval_pages),
                           "gap_pages": len(gap), "step_b_pages": len(stepb), "trawler_train_pages": len(train_pages),
                           "international_subset": len(intl), "holdout": "not read"}})
    AUDIT.write_text(json.dumps(audit, indent=1, ensure_ascii=False))
    print(json.dumps(audit, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
