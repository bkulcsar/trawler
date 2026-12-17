"""R4 evaluation: A (Trawler only) against B (PhreshPhish, then Trawler), per seed pair (run 10).

The same Trawler evaluation pages for every model:
  October  the S3 time test (1,896 pages); thresholds from the fold-2 validation part
  gap      the random-traffic gap pages (3,204); the same validation thresholds; also production S3
For each model: scam AP, and with the validation thresholds the routes (drop, LLM, casino) of
trawler.classifier.model.route with the brand-or-form rule. A scam is missed when it is dropped. A
false block is a page that is not casino and goes to the casino route (an automatic verdict).
For each pair: phishing and lookalike pages that B keeps and A dropped (recovered) and that A kept
and B drops (newly missed); the same for the other scams; legitimate pages sent to the LLM.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_eval.py [--seeds 1 2 3]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, arrays, load, metrics  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, route  # noqa: E402

R = DATA / "results"
GAP = DATA / "gap"
PHISH = ("phishing", "lookalike")
SUMMARY = Path(__file__).parent / "summary" / "pp-transfer.json"


def run_name(arm: str, seed: int) -> str:
    if arm == "A" and seed == 1:
        return "mmbert-base-plain-512-rebuild-f2"      # the locked checkpoint (same pair settings)
    return f"mmbert-base-plain-512-pp{arm}-s{seed}-f2"


def gap_pages() -> list[dict]:
    with gzip.open(GAP / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def gap_proba(run: str, gap: list[dict], threads: int) -> np.ndarray:
    out = R / f"pp-gap-{run}.npy"
    if out.exists():
        return np.load(out)
    if run.endswith("rebuild-f2"):
        z = np.load(GAP / "gap-probs.npz")
        assert list(z["uuid"]) == [g["uuid"] for g in gap]
        p = z["fold2"]
    else:
        import finetune
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads)
        path = DATA / "ckpt" / run
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
        # The saved model gives its own validation probabilities (the run's output) on 32 pages.
        rows = load()
        val = np.load(R / f"ft-{run}-val-index.npy")[:32]
        texts = [rows[i]["plain"] for i in val] + [g["plain"] for g in gap]
        ids = tok(texts, truncation=True, max_length=512)["input_ids"]
        enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
        nt = [len(x) for x in ids]
        got = finetune.predict(model, enc, np.arange(32), nt)
        diff = float(np.abs(got - np.load(R / f"ft-{run}-val.npy")[:32]).max())
        if diff > 1e-4:
            sys.exit(f"{run}: the saved model does not give its validation probabilities ({diff:.2e})")
        p = finetune.predict(model, enc, 32 + np.arange(len(gap)), nt)
    np.save(out, p)
    return p


def stats(p: np.ndarray, y: np.ndarray, rule: np.ndarray, raw: np.ndarray, t: dict) -> dict:
    rt = route(p, rule, t)
    scam, kept = y == SCAM, rt != "drop"
    ph = scam & np.isin(raw, PHISH)
    oth = scam & ~np.isin(raw, PHISH)
    return {"pages": int(len(y)), "scam_ap": round(metrics(p, y)["scam"]["avg_precision"], 4),
            "llm_per_1000": round(1000 * float(np.mean(rt == "llm")), 1),
            "scams": int(scam.sum()), "scams_missed": int((scam & ~kept).sum()),
            "phish_lookalike": int(ph.sum()), "phish_lookalike_missed": int((ph & ~kept).sum()),
            "other_scams": int(oth.sum()), "other_scams_missed": int((oth & ~kept).sum()),
            "scams_to_casino_route": int((scam & (rt == "casino")).sum()),
            "legit_to_llm": int(((y == LEGIT) & (rt == "llm")).sum()),
            "false_blocks": int(((rt == "casino") & (y != CASINO)).sum()),
            "casino_auto_correct": int(((rt == "casino") & (y == CASINO)).sum())}, rt


def pair(rt_a, rt_b, y, raw) -> dict:
    scam = y == SCAM
    ph = scam & np.isin(raw, PHISH)
    oth = scam & ~np.isin(raw, PHISH)
    ka, kb = rt_a != "drop", rt_b != "drop"
    leg = y == LEGIT
    return {"phish_lookalike_recovered_by_B": int((ph & ~ka & kb).sum()),
            "phish_lookalike_newly_missed_by_B": int((ph & ka & ~kb).sum()),
            "other_scams_recovered_by_B": int((oth & ~ka & kb).sum()),
            "other_scams_newly_missed_by_B": int((oth & ka & ~kb).sum()),
            "legit_to_llm_only_B": int((leg & (rt_a != "llm") & (rt_b == "llm")).sum()),
            "legit_to_llm_only_A": int((leg & (rt_a == "llm") & (rt_b != "llm")).sum()),
            "false_blocks_only_B": int(((rt_b == "casino") & (rt_a != "casino") & (y != CASINO)).sum()),
            "false_blocks_only_A": int(((rt_a == "casino") & (rt_b != "casino") & (y != CASINO)).sum())}


def boot(fn, groups: np.ndarray, n: int = 1000, seed: int = 0) -> list[float]:
    """Group bootstrap of a statistic fn(idx) -> float; 95% interval."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        idx = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        vals.append(fn(idx))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    rows = load()
    a = arrays(rows)
    raw_all = np.array([r["raw"] or "" for r in rows])
    test = np.load(R / "ft-test-index.npy")
    gap = gap_pages()
    gy = np.array([g["y"] for g in gap])
    grule = np.array([g["rule"] for g in gap])
    graw = np.array([g["raw"] or "" for g in gap])
    ggroup = np.array([g["group"] for g in gap])
    sets = {"october": (a["y"][test], a["rule"][test], raw_all[test], a["group"][test]),
            "gap": (gy, grule, graw, ggroup)}
    out = {"evaluation_pages": {k: int(len(v[0])) for k, v in sets.items()},
           "scams_by_type": {k: dict(Counter(v[2][v[0] == SCAM].tolist())) for k, v in sets.items()},
           "models": {}, "pairs": {}}
    probs, routes = {}, {}
    for seed in args.seeds:
        for arm in ("A", "B"):
            run = run_name(arm, seed)
            res = json.loads((R / f"ft-{run}.json").read_text())
            val = np.load(R / f"ft-{run}-val-index.npy")
            pv = np.load(R / f"ft-{run}-val.npy")
            t = choose_thresholds(pv, a["y"][val], a["rule"][val])
            p = {"october": np.load(R / f"ft-{run}-test.npy"), "gap": gap_proba(run, gap, args.threads)}
            m = {"run": run, "thresholds": t, "train_minutes": res.get("train_minutes"),
                 "transfer": res.get("transfer"), "validation_scam_ap": round(res["validation"]["metrics"]["scam"]["avg_precision"], 4)}
            for k, (y, rule, raw, _) in sets.items():
                m[k], routes[(arm, seed, k)] = stats(p[k], y, rule, raw, t)
                probs[(arm, seed, k)] = p[k]
            out["models"][f"{arm}{seed}"] = m
        out["pairs"][f"seed {seed}"] = {k: pair(routes[("A", seed, k)], routes[("B", seed, k)], sets[k][0], sets[k][2])
                                        for k in sets}
    # Mean B - A over the seeds, with a group bootstrap interval (groups resampled; seeds fixed).
    diffs = {}
    for k, (y, rule, raw, groups) in sets.items():
        def d_ap(idx, k=k, y=y):
            from sklearn.metrics import average_precision_score
            yy = (y[idx] == SCAM)
            if yy.sum() == 0:
                return 0.0
            return float(np.mean([average_precision_score(yy, probs[("B", s, k)][idx, SCAM])
                                  - average_precision_score(yy, probs[("A", s, k)][idx, SCAM]) for s in args.seeds]))

        def d_llm(idx, k=k):
            return float(np.mean([1000 * (np.mean(routes[("B", s, k)][idx] == "llm") - np.mean(routes[("A", s, k)][idx] == "llm"))
                                  for s in args.seeds]))

        def d_missed(idx, k=k, y=y):
            sc = y[idx] == SCAM
            return float(np.mean([np.sum(sc & (routes[("B", s, k)][idx] == "drop"))
                                  - np.sum(sc & (routes[("A", s, k)][idx] == "drop")) for s in args.seeds]))
        allidx = np.arange(len(y))
        diffs[k] = {"scam_ap_B_minus_A": [round(d_ap(allidx), 4), boot(d_ap, groups, 500)],
                    "llm_per_1000_B_minus_A": [round(d_llm(allidx), 1), boot(d_llm, groups)],
                    "scams_missed_B_minus_A": [round(d_missed(allidx), 2), boot(d_missed, groups)],
                    "a_seed_spread_scam_ap": [min(out["models"][f"A{s}"][k]["scam_ap"] for s in args.seeds),
                                              max(out["models"][f"A{s}"][k]["scam_ap"] for s in args.seeds)],
                    "a_seed_spread_llm_per_1000": [min(out["models"][f"A{s}"][k]["llm_per_1000"] for s in args.seeds),
                                                   max(out["models"][f"A{s}"][k]["llm_per_1000"] for s in args.seeds)]}
    out["mean_difference_over_seeds"] = diffs
    # Production S3 on the gap pages (S3 classifier stage only, its own production thresholds).
    s3 = json.loads((R / "prod-s3-gap.json").read_text())
    ps3 = np.load(R / "prod-s3-gap-proba.npy")
    out["production_s3_gap"], rt_s3 = stats(ps3, gy, grule, graw, s3["thresholds"])
    out["production_s3_gap"]["note"] = "trained on all October pages; the gap pages are new (see prod-s3-gap.json checks)"
    out["vs_production_s3_gap"] = {f"{arm}{s}": pair(rt_s3, routes[(arm, s, "gap")], gy, graw)
                                   for s in args.seeds for arm in ("A", "B")}
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
