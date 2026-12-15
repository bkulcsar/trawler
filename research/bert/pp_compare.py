"""Run 11: A, B and C as standalone classifiers, with referral budgets, and routed (phase 2).

Arms (one deployable mmBERT-base per seed, the same fold-2 split, validation part and evaluation
pages):
  A  Trawler only                       (A1 = the locked rebuild-f2 checkpoint)
  B  international PhreshPhish, then Trawler
  C  international PhreshPhish, then Trawler + the frozen Hungarian PhreshPhish rows
Evaluation pages: October (the S3 time test, all campaigns new) and gap (random traffic, later).
Production S3 (hu-2026-11) is the operational baseline on the gap pages.

1. Standalone, no LLM: the decision is the argmax class. Recall per scam type, scam precision /
   recall / F1, casino precision / recall, false scam and false casino on legit pages (all and
   login pages: a password field in the form line), and the confusion matrix.
2. Referral budgets (selective classification): the pages with the lowest top probability go to the
   LLM, 1%, 5%, 10% and 20% of the pages. The reference labels ARE the stored decisions of the LLM
   pipeline, so every referred local error is corrected by construction. Shown apart:
   referred pages, referred local errors, and of these the errors with a stored Sonnet decision
   (gap: source sonnet; October: deep) or a human verdict. The remaining local errors are the
   errors on the pages that stay local.
3. Routed with the validation thresholds (trawler.classifier.model.route, brand-or-form rule), as in
   run 10: LLM calls per 1,000 pages, missed scams, false blocks.
4. Pairs (B vs A, C vs A, C vs B per seed): pages recovered and newly missed, false alarms only in
   one arm; for the standalone decision and for the routed decision.
5. Mean differences over the seeds, with a group bootstrap interval; seed spread for each arm.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_compare.py [--arms A B C]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pp_eval  # noqa: E402
from common import DATA, arrays, load, metrics  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, route  # noqa: E402

R = DATA / "results"
SUMMARY = Path(__file__).parent / "summary" / "pp-compare.json"
SEEDS = (1, 2, 3)
BUDGETS = (0.01, 0.05, 0.10, 0.20)
PHISH = ("phishing", "lookalike")
PAIRS = (("B", "A"), ("C", "A"), ("C", "B"))


def run_name(arm: str, seed: int) -> str:
    if arm == "C":
        return f"mmbert-base-plain-512+phreshphish_hu_c-ppC-s{seed}-f2"
    return pp_eval.run_name(arm, seed)


def is_login(plain: str) -> bool:
    head = plain.split("\n---\n", 1)[0]
    form = [line for line in head.split("\n") if line.startswith("form: ")]
    return bool(form) and "password" in form[0].lower()


def eval_sets() -> dict:
    rows = load()
    a = arrays(rows)
    test = np.load(R / "ft-test-index.npy")
    train_groups = {r["group"] for r in rows if r["time"] == "train"}
    gap = pp_eval.gap_pages()
    db = sqlite3.connect(f"file:{Path('data/gap.db').as_posix()}?mode=ro", uri=True)
    src = dict(db.execute("SELECT uuid, source FROM labels"))
    sets = {}
    for name, recs, idx in (("october", [rows[i] for i in test], test), ("gap", gap, None)):
        y = a["y"][idx] if idx is not None else np.array([g["y"] for g in recs])
        rule = a["rule"][idx] if idx is not None else np.array([g["rule"] for g in recs])
        source = np.array([r.get("source") or "" for r in recs]) if idx is not None \
            else np.array([src.get(g["uuid"], "") for g in recs])
        sets[name] = {
            "y": y, "rule": rule, "raw": np.array([r["raw"] or "" for r in recs]),
            "group": np.array([r["group"] for r in recs]),
            "sonnet": np.isin(source, ("deep", "sonnet")), "human": source == "human",
            "login": np.array([is_login(r["plain"]) for r in recs]),
            "unseen": np.array([r["group"] not in train_groups for r in recs])}
    return sets


def standalone(p: np.ndarray, s: dict) -> dict:
    y, raw, pred = s["y"], s["raw"], p.argmax(1)
    scam, leg = y == SCAM, y == LEGIT

    def rec(mask) -> list:
        return [int((mask & (pred == SCAM)).sum()), int(mask.sum())]
    tp = int((scam & (pred == SCAM)).sum())
    prec = tp / max(int((pred == SCAM).sum()), 1)
    recall = tp / max(int(scam.sum()), 1)
    ctp = int(((y == CASINO) & (pred == CASINO)).sum())
    cm = [[int(((y == t) & (pred == q)).sum()) for q in (LEGIT, CASINO, SCAM)] for t in (LEGIT, CASINO, SCAM)]
    ph = scam & np.isin(raw, PHISH)
    return {
        "phishing_recall": rec(scam & (raw == "phishing")), "lookalike_recall": rec(scam & (raw == "lookalike")),
        "other_scam_recall": rec(scam & ~np.isin(raw, PHISH)),
        "phish_lookalike_unseen_campaign_recall": rec(ph & s["unseen"]),
        "scam_precision": round(prec, 4), "scam_recall": round(recall, 4),
        "scam_f1": round(2 * prec * recall / max(prec + recall, 1e-9), 4),
        "casino_precision": round(ctp / max(int((pred == CASINO).sum()), 1), 4),
        "casino_recall": round(ctp / max(int((y == CASINO).sum()), 1), 4),
        "false_scam_on_legit": int((leg & (pred == SCAM)).sum()),
        "false_casino_on_legit": int((leg & (pred == CASINO)).sum()),
        "legit_login_pages": int((leg & s["login"]).sum()),
        "false_scam_on_legit_login": int((leg & s["login"] & (pred == SCAM)).sum()),
        "false_scam_on_casino": int(((y == CASINO) & (pred == SCAM)).sum()),
        "confusion_rows_true_cols_pred_legit_casino_scam": cm}


def selective(p: np.ndarray, s: dict) -> dict:
    y, raw, pred = s["y"], s["raw"], p.argmax(1)
    order = np.argsort(p.max(1), kind="stable")          # least confident first
    out = {}
    for b in BUDGETS:
        ref = np.zeros(len(y), dtype=bool)
        ref[order[:math.ceil(b * len(y))]] = True
        loc, err = ~ref, pred != y
        scam = y == SCAM
        out[f"{round(b * 100)}%"] = {
            "referred_pages": int(ref.sum()),
            "referred_scams": int((ref & scam).sum()),
            "referred_local_errors": int((ref & err).sum()),
            "referred_errors_with_sonnet_decision": int((ref & err & s["sonnet"]).sum()),
            "referred_errors_with_human_verdict": int((ref & err & s["human"]).sum()),
            "remaining_local_errors": int((loc & err).sum()),
            "remaining_missed_scams": int((loc & scam & (pred != SCAM)).sum()),
            "remaining_missed_phish_lookalike": int((loc & scam & np.isin(raw, PHISH) & (pred != SCAM)).sum()),
            "remaining_false_scam": int((loc & ~scam & (pred == SCAM)).sum()),
            "remaining_false_scam_on_legit_login": int((loc & (y == LEGIT) & s["login"] & (pred == SCAM)).sum()),
            "remaining_false_casino": int((loc & (y != CASINO) & (pred == CASINO)).sum()),
            "remaining_missed_casino": int((loc & (y == CASINO) & (pred != CASINO)).sum())}
    return out


def pair_counts(dx: np.ndarray, dy: np.ndarray, s: dict, routed: bool) -> dict:
    """x against y. Caught: standalone = argmax scam; routed = not dropped."""
    y, raw = s["y"], s["raw"]
    scam, leg = y == SCAM, y == LEGIT
    ph, oth = scam & np.isin(raw, PHISH), scam & ~np.isin(raw, PHISH)
    if routed:
        kx, ky = dx != "drop", dy != "drop"
        fx, fy = leg & (dx == "llm"), leg & (dy == "llm")
        bx, by = (dx == "casino") & (y != CASINO), (dy == "casino") & (y != CASINO)
        extra = {"legit_to_llm_only_x": int((fx & ~fy).sum()), "legit_to_llm_only_y": int((fy & ~fx).sum()),
                 "false_blocks_only_x": int((bx & ~by).sum()), "false_blocks_only_y": int((by & ~bx).sum())}
    else:
        kx, ky = dx == SCAM, dy == SCAM
        fx, fy = leg & (dx == SCAM), leg & (dy == SCAM)
        lx, ly = fx & s["login"], fy & s["login"]
        cx, cy = leg & (dx == CASINO), leg & (dy == CASINO)
        extra = {"false_scam_on_legit_only_x": int((fx & ~fy).sum()), "false_scam_on_legit_only_y": int((fy & ~fx).sum()),
                 "false_scam_on_login_only_x": int((lx & ~ly).sum()), "false_scam_on_login_only_y": int((ly & ~lx).sum()),
                 "false_casino_on_legit_only_x": int((cx & ~cy).sum()), "false_casino_on_legit_only_y": int((cy & ~cx).sum())}
    return {"phish_lookalike_recovered": int((ph & kx & ~ky).sum()), "phish_lookalike_newly_missed": int((ph & ~kx & ky).sum()),
            "phish_lookalike_unseen_recovered": int((ph & s["unseen"] & kx & ~ky).sum()),
            "phish_lookalike_unseen_newly_missed": int((ph & s["unseen"] & ~kx & ky).sum()),
            "other_scams_recovered": int((oth & kx & ~ky).sum()), "other_scams_newly_missed": int((oth & ~kx & ky).sum()),
            **extra}


def spread(vals: list[float]) -> dict:
    v = np.array(vals, dtype=float)
    return {"values": [round(float(x), 4) for x in v], "mean": round(float(v.mean()), 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "sd": round(float(v.std(ddof=1)), 4)
            if len(v) > 1 else 0.0}


def main() -> None:
    from sklearn.metrics import average_precision_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    rows = load()
    a = arrays(rows)
    gap = pp_eval.gap_pages()
    sets = eval_sets()
    out = {"note": "Standalone = argmax decision, no LLM. Reference labels are the stored LLM-pipeline decisions; "
                   "October has 14 human verdicts, the gap none.",
           "evaluation_pages": {k: {"pages": int(len(s["y"])), "legit": int((s["y"] == LEGIT).sum()),
                                    "casino": int((s["y"] == CASINO).sum()),
                                    "scam_types": dict(Counter(s["raw"][s["y"] == SCAM].tolist())),
                                    "phish_lookalike_unseen_campaign": int((s["unseen"] & (s["y"] == SCAM)
                                                                            & np.isin(s["raw"], PHISH)).sum()),
                                    "legit_login_pages": int(((s["y"] == LEGIT) & s["login"]).sum()),
                                    "sonnet_or_deep_labels": int(s["sonnet"].sum()),
                                    "human_verdicts": int(s["human"].sum())} for k, s in sets.items()},
           "models": {}}
    P, RT = {}, {}
    for arm in args.arms:
        for seed in SEEDS:
            run = run_name(arm, seed)
            res = json.loads((R / f"ft-{run}.json").read_text())
            val = np.load(R / f"ft-{run}-val-index.npy")
            t = choose_thresholds(np.load(R / f"ft-{run}-val.npy"), a["y"][val], a["rule"][val])
            p = {"october": np.load(R / f"ft-{run}-test.npy"), "gap": pp_eval.gap_proba(run, gap, args.threads)}
            m = {"run": run, "train_pages": res.get("train_pages"), "train_minutes": res.get("train_minutes"),
                 "transfer": res.get("transfer"), "thresholds": t,
                 "validation_scam_ap": round(res["validation"]["metrics"]["scam"]["avg_precision"], 4)}
            for k, s in sets.items():
                P[(arm, seed, k)] = p[k]
                routed, RT[(arm, seed, k)] = pp_eval.stats(p[k], s["y"], s["rule"], s["raw"], t)
                m[k] = {"scam_ap": round(metrics(p[k], s["y"])["scam"]["avg_precision"], 4),
                        "standalone": standalone(p[k], s), "referral": selective(p[k], s), "routed": routed}
            out["models"][f"{arm}{seed}"] = m

    # Production S3 on the gap pages.
    s3 = json.loads((R / "prod-s3-gap.json").read_text())
    ps3 = np.load(R / "prod-s3-gap-proba.npy")
    g = sets["gap"]
    rt_s3_stats, rt_s3 = pp_eval.stats(ps3, g["y"], g["rule"], g["raw"], s3["thresholds"])
    out["production_s3_gap"] = {"scam_ap": round(metrics(ps3, g["y"])["scam"]["avg_precision"], 4),
                                "standalone": standalone(ps3, g), "referral": selective(ps3, g), "routed": rt_s3_stats}

    # Seed spread and the mean over seeds of each arm.
    def gets(arm, k, f):
        return [f(out["models"][f"{arm}{s}"][k]) for s in SEEDS]
    keys = {"scam_ap": lambda m: m["scam_ap"], "scam_f1": lambda m: m["standalone"]["scam_f1"],
            "scam_precision": lambda m: m["standalone"]["scam_precision"],
            "scam_recall": lambda m: m["standalone"]["scam_recall"],
            "phish_lookalike_caught": lambda m: m["standalone"]["phishing_recall"][0] + m["standalone"]["lookalike_recall"][0],
            "phishing_caught": lambda m: m["standalone"]["phishing_recall"][0],
            "lookalike_caught": lambda m: m["standalone"]["lookalike_recall"][0],
            "other_scam_caught": lambda m: m["standalone"]["other_scam_recall"][0],
            "unseen_phish_lookalike_caught": lambda m: m["standalone"]["phish_lookalike_unseen_campaign_recall"][0],
            "casino_precision": lambda m: m["standalone"]["casino_precision"],
            "casino_recall": lambda m: m["standalone"]["casino_recall"],
            "false_scam_on_legit": lambda m: m["standalone"]["false_scam_on_legit"],
            "false_scam_on_legit_login": lambda m: m["standalone"]["false_scam_on_legit_login"],
            "false_casino_on_legit": lambda m: m["standalone"]["false_casino_on_legit"],
            "routed_llm_per_1000": lambda m: m["routed"]["llm_per_1000"],
            "routed_scams_missed": lambda m: m["routed"]["scams_missed"],
            "routed_false_blocks": lambda m: m["routed"]["false_blocks"]}
    for b in BUDGETS:
        lab = f"{round(b * 100)}%"
        keys[f"referral_{lab}_remaining_missed_scams"] = lambda m, lab=lab: m["referral"][lab]["remaining_missed_scams"]
        keys[f"referral_{lab}_remaining_false_scam"] = lambda m, lab=lab: m["referral"][lab]["remaining_false_scam"]
        keys[f"referral_{lab}_remaining_local_errors"] = lambda m, lab=lab: m["referral"][lab]["remaining_local_errors"]
    out["seed_summary"] = {arm: {k: {name: spread(gets(arm, k, f)) for name, f in keys.items()} for k in sets}
                           for arm in args.arms}

    # Pairs.
    out["pairs"] = {}
    for x, yarm in PAIRS:
        if x not in args.arms or yarm not in args.arms:
            continue
        for seed in SEEDS:
            out["pairs"][f"{x} vs {yarm}, seed {seed}"] = {
                k: {"standalone": pair_counts(P[(x, seed, k)].argmax(1), P[(yarm, seed, k)].argmax(1), s, False),
                    "routed": pair_counts(RT[(x, seed, k)], RT[(yarm, seed, k)], s, True)} for k, s in sets.items()}
    out["vs_production_s3_gap"] = {
        f"{arm}{seed}": {"standalone": pair_counts(P[(arm, seed, "gap")].argmax(1), ps3.argmax(1), g, False),
                         "routed": pair_counts(RT[(arm, seed, "gap")], rt_s3, g, True)}
        for arm in args.arms for seed in SEEDS}

    # Mean differences over the seeds (x - y), group bootstrap (groups resampled, seeds fixed).
    out["mean_difference_over_seeds"] = {}
    for x, yarm in PAIRS:
        if x not in args.arms or yarm not in args.arms:
            continue
        d = {}
        for k, s in sets.items():
            y = s["y"]

            def f_ap(idx, k=k, y=y):
                yy = y[idx] == SCAM
                return 0.0 if yy.sum() == 0 else float(np.mean(
                    [average_precision_score(yy, P[(x, sd, k)][idx, SCAM])
                     - average_precision_score(yy, P[(yarm, sd, k)][idx, SCAM]) for sd in SEEDS]))

            def f_missed(idx, k=k, y=y):
                sc = y[idx] == SCAM
                return float(np.mean([np.sum(sc & (P[(x, sd, k)][idx].argmax(1) != SCAM))
                                      - np.sum(sc & (P[(yarm, sd, k)][idx].argmax(1) != SCAM)) for sd in SEEDS]))

            def f_false(idx, k=k, y=y):
                lg = y[idx] == LEGIT
                return float(np.mean([np.sum(lg & (P[(x, sd, k)][idx].argmax(1) == SCAM))
                                      - np.sum(lg & (P[(yarm, sd, k)][idx].argmax(1) == SCAM)) for sd in SEEDS]))

            def f_llm(idx, k=k):
                return float(np.mean([1000 * (np.mean(RT[(x, sd, k)][idx] == "llm") - np.mean(RT[(yarm, sd, k)][idx] == "llm"))
                                      for sd in SEEDS]))
            allidx = np.arange(len(y))
            d[k] = {"scam_ap": [round(f_ap(allidx), 4), pp_eval.boot(f_ap, s["group"], 500)],
                    "standalone_missed_scams": [round(f_missed(allidx), 2), pp_eval.boot(f_missed, s["group"])],
                    "standalone_false_scam_on_legit": [round(f_false(allidx), 2), pp_eval.boot(f_false, s["group"])],
                    "routed_llm_per_1000": [round(f_llm(allidx), 1), pp_eval.boot(f_llm, s["group"])]}
        out["mean_difference_over_seeds"][f"{x} - {yarm}"] = d
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(f"wrote {SUMMARY}")


if __name__ == "__main__":
    main()
