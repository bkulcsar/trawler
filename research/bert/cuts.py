"""Phase 2, run 1: production S3, the full-text character n-gram model and the hybrid on earlier time cuts.

Candidates (all fitted again for each cut, only on the pages before the cut):
    S3          the production recipe (trawler.classifier.model.FunnelModel, feature version 2):
                trees over the S3 features + the out-of-fold scores of the 1,500-character text model
    full text   the text model alone (char_wb 3-5-grams, hashed 2^20, TF-IDF, logistic regression,
                C=4, balanced), on title + description + the first 20,000 characters of the text
    hybrid      the drop decision of "full text" (its drop and drop_brand limits), then the casino
                decision of S3 (its casino limit) for the pages that are not dropped

Cuts: the 40%, 50%, 60% quantiles of first_scan (and 70% = the Phase 1 development test, as a check).
Training part: the pages with first_scan before the cut. Evaluation window: the later random pages
of groups with no page before the cut (the rule of the time test), up to the end of the export.
Thresholds: choose_thresholds on out-of-fold scores of the training part (the 5 S3 inner folds,
GroupKFold seed 2), as in live S3. They are fixed before the window is scored.

    research/.venv/Scripts/python research/bert/cuts.py run --jobs 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(Path(__file__).parent))
import phase1  # noqa: E402
import s3_ablation as abl  # noqa: E402
from common import DATA, in_holdout  # noqa: E402
from export import DBS  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, TEXT_FEATURES, choose_thresholds, route  # noqa: E402
from trawler.classifier.records import arrays, build  # noqa: E402

OUT = DATA / "s3abl"
RES = DATA / "results" / "phase2-cuts.json"
CUTS = (0.4, 0.5, 0.6, 0.7)
DEV_CUT = 0.7
BOOT = 2000
NAMES = ("S3", "full text", "hybrid")


def windows(first_scan: np.ndarray, rnd: np.ndarray, groups: np.ndarray) -> dict:
    order = np.sort(first_scan)
    out = {}
    for q in CUTS:
        cut = order[int(len(order) * q)]
        tr = np.where(first_scan < cut)[0]
        seen = set(groups[tr])
        ev = np.where((first_scan >= cut) & rnd & np.array([g not in seen for g in groups]))[0]
        out[q] = (str(cut), tr, ev)
    return out


def fit_pred(X, y, w, T, H):
    m = abl.text_head()
    m.fit(X[T], y[T], logisticregression__sample_weight=w[T])
    return m.predict_proba(X[H])


def hashed(n: int):
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=TEXT_FEATURES,
                           alternate_sign=False, dtype=np.float32)
    return hv.transform(abl.texts(n))


def score_cut(q: float, tr, ev, rows, y, w, groups, X15, Xfull, jobs: int) -> dict[str, np.ndarray]:
    """Out-of-fold scores on the training part and scores on the window, for S3 and the full-text model."""
    path = OUT / f"cut-{q}.npz"
    if path.exists():
        return dict(np.load(path))
    t0 = time.time()
    sets = abl.outer_sets(tr, ev, y, groups)
    heads = Parallel(n_jobs=jobs)(delayed(abl.fit_head)("text", X15, y, w, groups, T, H) for T, H in sets)
    full = Parallel(n_jobs=jobs)(delayed(fit_pred)(Xfull, y, w, T, H) for T, H in sets)
    s3 = np.full((len(y), 3), np.nan)
    ft = np.full((len(y), 3), np.nan)
    for k, (T, H) in enumerate(sets):
        s3[H] = abl.trees(rows, y, w, T, H, [heads[k][0]], [heads[k][1]], True)
        ft[H] = full[k]
    np.savez(path, s3=s3, full=ft)
    print(f"cut {q}: {time.time() - t0:.0f} s", flush=True)
    return {"s3": s3, "full": ft}


def hybrid_route(pf, ps, rule, tf, ts) -> np.ndarray:
    out = np.full(len(pf), "llm", dtype=object)
    dropped = (~rule & (pf[:, LEGIT] >= tf["drop"])) | (rule & (pf[:, LEGIT] >= tf["drop_brand"]))
    out[dropped] = "drop"
    out[~rule & ~dropped & (ps[:, CASINO] >= ts["casino"])] = "casino"
    return out


def stats(r, y, rule) -> dict:
    scam = y == SCAM
    return {"pages": len(y), "scams": int(scam.sum()), "brand_scams": int((scam & rule).sum()),
            "llm": round(float(np.mean(r == "llm")), 4),
            "lost": int((scam & (r == "drop")).sum()), "brand_lost": int((scam & rule & (r == "drop")).sum()),
            "scam_as_casino": int((scam & (r == "casino")).sum()),
            "false_blocks": int(((r == "casino") & (y != CASINO)).sum()),
            "casino_auto": int((r == "casino").sum()),
            "casino_pages": int((y == CASINO).sum()), "casino_dropped": int(((y == CASINO) & (r == "drop")).sum())}


def disagreements(rc, r3, y, rule, idx, recs, raw, source, ps, pf) -> dict:
    """Route changes against S3: counts by true class, and every scam or false block that differs."""
    cls = np.array(["legit", "casino", "scam"])[y]
    counts = {}
    for a in ("llm", "drop", "casino"):
        for b in ("llm", "drop", "casino"):
            if a == b:
                continue
            m = (r3 == a) & (rc == b)
            if m.any():
                counts[f"S3 {a} -> {b}"] = {c: int((m & (cls == c)).sum()) for c in ("legit", "casino", "scam") if (m & (cls == c)).any()}
    cases = []
    for j in np.where((rc != r3) & ((y == SCAM) | (((rc == "casino") | (r3 == "casino")) & (y != CASINO))))[0]:
        i = idx[j]
        cases.append({"uuid": recs[i]["uuid"], "first_scan": recs[i]["first_scan"][:10], "label": str(cls[j]),
                      "raw": str(raw[i]), "source": str(source[i]), "brand_rule": bool(rule[j]),
                      "s3": str(r3[j]), "candidate": str(rc[j]),
                      "s3_p": [round(float(x), 6) for x in ps[j]], "full_p": [round(float(x), 6) for x in pf[j]]})
    return {"counts": counts, "cases": cases}


def curve(p_drop, casino, y) -> list:
    """Threshold selected on the window: one drop limit, a fixed casino set; the lowest LLM share at k lost."""
    pl = np.sort(p_drop[y == SCAM])[::-1]
    out = []
    for k in range(6):
        lim = np.nextafter(pl[k], np.inf) if k < len(pl) else 0.0
        out.append(round(float(np.mean((p_drop < lim) & ~casino)), 4))
    return out


def boot(groups, y, routes: dict) -> dict:
    rng = np.random.default_rng(7)
    scam, notcas = y == SCAM, y != CASINO
    keys = ("llm", "lost", "false_blocks")
    diffs = {f"{n} - S3": [] for n in routes if n != "S3"}
    for _ in range(BOOT):
        i = phase1.boot_idx(groups, rng)
        v = {n: np.array([np.mean(r[i] == "llm"), (scam[i] & (r[i] == "drop")).sum(),
                          ((r[i] == "casino") & notcas[i]).sum()], dtype=float) for n, r in routes.items()}
        for n in routes:
            if n != "S3":
                diffs[f"{n} - S3"].append(v[n] - v["S3"])
    out = {}
    for k, x in diffs.items():
        lo, hi = np.percentile(np.array(x), [2.5, 97.5], axis=0)
        out[k] = {m: [round(float(lo[j]), 4), round(float(hi[j]), 4)] for j, m in enumerate(keys)}
    return out


def run(jobs: int) -> None:
    recs = build(DBS)
    recs = [r for r in recs if not in_holdout(r["first_scan"])]   # HOLDOUT.md: sealed
    rows, _, y, w, groups, rule, rnd = arrays(recs)
    d = phase1.Data()
    assert np.array_equal(y, d.y), "the record order differs from the export"
    fs = np.array([r["first_scan"] for r in recs])
    wins = windows(fs, np.asarray(rnd, bool), groups)
    assert np.array_equal(wins[DEV_CUT][1], d.tr) and np.array_equal(np.sort(wins[DEV_CUT][2]), np.sort(d.te))
    dev_cut = wins[DEV_CUT][0]
    X15, Xfull = hashed(1500), hashed(abl.FULL)
    rule = np.asarray(rule, bool)
    result = {"cuts": {}, "config": {
        "S3": "FunnelModel recipe, feature version 2, text 1,500 characters (s3_ablation.trees + fit_head)",
        "full text": f"char_wb 3-5, HashingVectorizer 2^20, TF-IDF sublinear, LR C=4 balanced, {abl.FULL} characters",
        "hybrid": "drop/drop_brand of full text, then casino of S3",
        "thresholds": "choose_thresholds(max_scam_loss 0.02, brand 0, casino error 0.005) on training OOF"}}
    for q in CUTS:
        cut, tr, ev = wins[q]
        sc = score_cut(q, tr, ev, rows, y, w, groups, X15, Xfull, jobs)
        ps_all, pf_all = sc["s3"], sc["full"]
        ts = choose_thresholds(ps_all[tr], y[tr], rule[tr])
        if q == DEV_CUT:   # the S3 repro against the production-recipe predictions (s3-v2-predictions.npz):
            # the test scores are equal; the out-of-fold scores differ by at most 5e-4; the routes are equal
            t_ref = choose_thresholds(d.s3[d.tr], y[d.tr], rule[d.tr])
            assert np.array_equal(ps_all[d.te], d.s3[d.te]) and np.abs(ps_all[d.tr] - d.s3[d.tr]).max() < 1e-3
            assert np.array_equal(route(ps_all[d.te], rule[d.te], ts), route(d.s3[d.te], rule[d.te], t_ref))
        tf = choose_thresholds(pf_all[tr], y[tr], rule[tr])
        ps, pf, ye, re_ = ps_all[ev], pf_all[ev], y[ev], rule[ev]
        routes = {"S3": route(ps, re_, ts), "full text": route(pf, re_, tf), "hybrid": hybrid_route(pf, ps, re_, tf, ts)}
        new = fs[ev] < dev_cut
        cres = {"cut": cut, "train_pages": len(tr), "train_scams": int((y[tr] == SCAM).sum()),
                "thresholds": {"S3": ts, "full text": tf, "hybrid": {"drop": tf["drop"], "drop_brand": tf["drop_brand"], "casino": ts["casino"]}},
                "fixed": {}, "fixed_before_dev_cut": {}, "fixed_from_dev_cut": {}, "selected": {}, "disagree": {}}
        for n, r in routes.items():
            cres["fixed"][n] = stats(r, ye, re_)
            cres["fixed_before_dev_cut"][n] = stats(r[new], ye[new], re_[new])
            cres["fixed_from_dev_cut"][n] = stats(r[~new], ye[~new], re_[~new])
            if n != "S3":
                cres["disagree"][n] = disagreements(r, routes["S3"], ye, re_, ev, recs, d.raw, d.source, ps, pf)
        cas_s3 = ~re_ & (ps[:, LEGIT] < ts["drop"]) & (ps[:, CASINO] >= ts["casino"])
        cas_f = ~re_ & (pf[:, LEGIT] < tf["drop"]) & (pf[:, CASINO] >= tf["casino"])
        cres["selected"] = {"S3": curve(ps[:, LEGIT], cas_s3, ye), "full text": curve(pf[:, LEGIT], cas_f, ye),
                            "hybrid": curve(pf[:, LEGIT], ~re_ & (ps[:, CASINO] >= ts["casino"]), ye),
                            "oracle_1_lost": {"S3": phase1.oracle(ps, ye, re_, 1), "full text": phase1.oracle(pf, ye, re_, 1)}}
        cres["bootstrap"] = boot(groups[ev], ye, routes)
        result["cuts"][str(q)] = cres
        print(f"== cut {q} ({cut[:10]}): train {len(tr)}, window {len(ev)}, scams {int((ye == SCAM).sum())}")
        for n in NAMES:
            f, b = cres["fixed"][n], cres["fixed_before_dev_cut"][n]
            print(f"  {n:10s} LLM {f['llm']:.3f} lost {f['lost']}/{f['scams']} (brand {f['brand_lost']}) scam->casino "
                  f"{f['scam_as_casino']} false blocks {f['false_blocks']} | before dev cut: LLM {b['llm']:.3f} lost "
                  f"{b['lost']}/{b['scams']} fb {b['false_blocks']} | selected k=0..5 {cres['selected'][n]}")
        print("  bootstrap", json.dumps(cres["bootstrap"]))
    RES.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    run(args.jobs)


if __name__ == "__main__":
    main()
