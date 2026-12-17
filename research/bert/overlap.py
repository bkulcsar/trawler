"""Paired error overlap: the chosen S3 variant, the S3 reference and one BERT arm. Existing predictions only.

Models per evaluation set:
  gap      the chosen S3 variant (3 seeds), production S3 (hu-2026-11), BERT arm (3 seeds; D in run 13,
           C in run 14)
  october  the chosen S3 variant (3 seeds), the time-split S3 (S3-0 = s3-v2, trained on the
           time-train pages only; production S3 trained on these pages, so it is not used), BERT D
A model with seeds catches a page if 2 or more of its 3 seeds catch it (majority). The "any seed"
and "all seeds" counts are given next to it.

Decisions:
  standalone   argmax scam, no LLM
  referral     at each budget: caught if referred (lowest top probability) or argmax scam
  routed       not dropped at the model's own production-style thresholds
For each decision: the distinct scams caught by each combination of models (only by one, by two,
by all, by none), by scam type, with distinct campaigns; the same for false scams on legit pages;
the error correlation (phi) of each pair; the union and the intersection recall.

Against the reference (production S3 on the gap, the time-split S3 on October), each model also gets
its recovered pages, newly missed pages, shared misses and false alarms (run 14).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/overlap.py --s3 S3-C20k
    PYTHONPATH=. research/.venv/Scripts/python research/bert/overlap.py --s3 S3-B4k-l0.25 --bert C \
        --budgets 5,10,12.5,15,20 --out research/bert/summary/error-overlap-c.json
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pp_compare as pc  # noqa: E402
import pp_eval  # noqa: E402
import s3_pp  # noqa: E402
from common import DATA  # noqa: E402
from trawler.classifier.model import LEGIT, SCAM, route  # noqa: E402

R = DATA / "results"
OUT = Path(__file__).parent / "summary" / "error-overlap.json"
TYPES = ("phishing", "lookalike", "other_scam")


def caught_fn(mode: str):
    def f(p: np.ndarray, rule: np.ndarray, t: dict) -> np.ndarray:
        if mode == "standalone":
            return p.argmax(1) == SCAM
        if mode == "routed":
            return route(p, rule, t) != "drop"
        b = float(mode.split()[1].rstrip("%")) / 100
        return pc.referred(p, b) | (p.argmax(1) == SCAM)
    return f


def flagged_fn(mode: str):
    """A legit page that the model flags as scam without the LLM (local false scam)."""
    def f(p: np.ndarray, rule: np.ndarray, t: dict) -> np.ndarray:
        if mode == "routed":
            return np.zeros(len(p), dtype=bool)      # routed: legit pages go to the LLM, no local false scam
        if mode == "standalone":
            return p.argmax(1) == SCAM
        b = float(mode.split()[1].rstrip("%")) / 100
        return ~pc.referred(p, b) & (p.argmax(1) == SCAM)
    return f


def vote(masks: list[np.ndarray]) -> dict:
    m = np.array(masks)
    return {"majority": m.sum(0) >= 2 if len(masks) > 1 else m[0], "any": m.any(0), "all": m.all(0)}


def models_for(set_name: str, s3v: str, s: dict, bert: str = "D") -> dict:
    """name -> list of (probabilities, thresholds) per seed."""
    out = {}
    out[s3v] = [(lambda r: (r["p"], r["thresholds"]))(s3_pp.load_run(s3v, set_name, sd)) for sd in s3_pp.SEEDS]
    if set_name == "gap":
        prod = json.loads((R / "prod-s3-gap.json").read_text())
        out["production S3"] = [(np.load(R / "prod-s3-gap-proba.npy"), prod["thresholds"])]
    else:
        out["time-split S3"] = [(lambda r: (r["p"], r["thresholds"]))(s3_pp.load_run("S3-0", "october", sd))
                                for sd in (1,)]   # seed 1 = s3-v2-predictions (checked by s3_pp verify)
    from common import arrays, load
    a = arrays(load())
    rows = []
    for sd in s3_pp.SEEDS:
        run = pc.run_name(bert, sd)
        val = np.load(R / f"ft-{run}-val-index.npy")
        t = pc.choose_thresholds(np.load(R / f"ft-{run}-val.npy"), a["y"][val], a["rule"][val])
        p = np.load(R / f"ft-{run}-test.npy") if set_name == "october" else pp_eval.gap_proba(run, pp_eval.gap_pages(), 4)
        rows.append((p, t))
    out[f"BERT {bert}"] = rows
    return out


def analyse(s: dict, M: dict, mode: str) -> dict:
    y, raw, grp = s["y"], s["raw"], s["group"]
    scam, leg = y == SCAM, y == LEGIT
    names = list(M)
    caught = {n: vote([caught_fn(mode)(p, s["rule"], t) for p, t in M[n]]) for n in names}
    flag = {n: vote([flagged_fn(mode)(p, s["rule"], t) for p, t in M[n]]) for n in names}
    out = {"models": names, "scams": int(scam.sum()), "scams_by_type": {k: int((scam & (raw == k)).sum()) for k in TYPES}}
    for agg in ("majority", "any", "all"):
        C = {n: caught[n][agg] & scam for n in names}
        F = {n: flag[n][agg] & leg for n in names}
        cells = {}
        for k in range(len(names) + 1):
            for combo in combinations(names, k):
                mask = scam.copy()
                for n in names:
                    mask &= C[n] if n in combo else ~C[n]
                label = " + ".join(combo) if combo else "none"
                cells[label] = {"pages": int(mask.sum()), "campaigns": len(set(grp[mask])),
                                **{t: int((mask & (raw == t)).sum()) for t in TYPES}}
        fcells = {}
        for k in range(1, len(names) + 1):
            for combo in combinations(names, k):
                mask = leg.copy()
                for n in names:
                    mask &= F[n] if n in combo else ~F[n]
                fcells[" + ".join(combo)] = int(mask.sum())
        miss = {n: scam & ~C[n] for n in names}
        phi = {}
        for a, b in combinations(names, 2):
            ea, eb = (miss[a] | F[a])[scam | leg], (miss[b] | F[b])[scam | leg]
            phi[f"{a} | {b}"] = round(float(np.corrcoef(ea, eb)[0, 1]), 3) if ea.std() > 0 and eb.std() > 0 else None
        out[agg] = {"scams_caught_by_combination": cells, "false_scam_on_legit_by_combination": fcells,
                    "caught": {n: int(C[n].sum()) for n in names},
                    "union_caught": int(np.any([C[n] for n in names], 0).sum()),
                    "intersection_caught": int(np.all([C[n] for n in names], 0).sum()),
                    "pairwise_union_caught": {f"{a} + {b}": int((C[a] | C[b]).sum()) for a, b in combinations(names, 2)},
                    "error_phi": phi,
                    "against_reference": against_reference(names, C, F, scam, leg, raw, grp)}
    return out


def against_reference(names: list, C: dict, F: dict, scam, leg, raw, grp) -> dict:
    """Each model against the reference model (the second name: production S3 or the time-split S3)."""
    ref = names[1]

    def cell(mask) -> dict:
        return {"pages": int(mask.sum()), "campaigns": len(set(grp[mask])), **{t: int((mask & (raw == t)).sum()) for t in TYPES}}
    out = {}
    for n in names:
        if n == ref:
            continue
        out[f"{n} vs {ref}"] = {
            "recovered": cell(scam & C[n] & ~C[ref]), "newly_missed": cell(scam & ~C[n] & C[ref]),
            "shared_misses": cell(scam & ~C[n] & ~C[ref]),
            "false_scam_only_model": int((F[n] & ~F[ref]).sum()), "false_scam_only_reference": int((F[ref] & ~F[n]).sum()),
            "false_scam_both": int((F[n] & F[ref]).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3", required=True, help="the S3 variant name, e.g. S3-C20k")
    ap.add_argument("--bert", default="D", help="the BERT arm (run 13: D, run 14: C)")
    ap.add_argument("--budgets", default="10,20", help="referral budgets in percent, comma separated")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    sets = pc.eval_sets()
    res = {"note": "Distinct pages; a model with 3 seeds catches a page if 2 or more seeds catch it ('majority'); "
                   "'any' and 'all' given too. Routed: caught = not dropped. Reference labels are the stored LLM-pipeline "
                   "decisions.", "s3_variant": args.s3, "bert": args.bert}
    modes = ["standalone"] + [f"referral {b}%" for b in args.budgets.split(",")] + ["routed"]
    for k in ("october", "gap"):
        M = models_for(k, args.s3, sets[k], args.bert)
        res[k] = {mode: analyse(sets[k], M, mode) for mode in modes}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
