"""Run 14: freeze the holdout candidates and their operating points. Training and validation data only.

Candidates (recipes frozen at commit 1d2f0d9; see HOLDOUT-PROTOCOL.md):
  S3-B4k   s3_pp variant S3-B4k-l0.25, seed 1 (the production seed, fixed before any result), gap
           protocol: trained on the 8,093 October-store pages, as production S3. Its routed thresholds
           come from its out-of-fold scores (production recipe). The fitted model is not stored: at
           holdout time it is refitted with one thread and must give the stored gap scores again.
  BERT C   the C checkpoint with the best validation scam AP (1,120 validation pages of fold 2).
  Pair     the mean of the S3-B4k and BERT C probabilities.

Referral cutoffs (uncertainty rule: a page goes to the LLM if its top probability is below the
cutoff). Each cutoff refers b% of reference pages that no model was trained on:
  BERT C        its validation pages
  S3-B4k        its out-of-fold scores on its training pages
  Pair          the validation pages of BERT C, with the S3-B4k out-of-fold score of the same page
Then the frozen cutoffs are applied to the gap pages, to show how far the real share moves away from
the target when the cutoff is fixed in advance (descriptive; the gap chose nothing here).

Output: research/bert/summary/holdout-freeze.json (no page ids).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/holdout_freeze.py
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pp_compare as pc  # noqa: E402
import pp_eval  # noqa: E402
import s3_pp  # noqa: E402
from common import DATA, arrays, load  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, route  # noqa: E402

R = DATA / "results"
OUT = Path(__file__).parent / "summary" / "holdout-freeze.json"
S3V = "S3-B4k-l0.25"
BUDGETS = (5.0, 10.0, 12.5, 15.0, 20.0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cutoff(p: np.ndarray, b: float) -> float:
    """The top-probability cutoff below which b% of these pages fall."""
    top = np.sort(p.max(1))
    k = math.ceil(b / 100 * len(top))
    return float(top[k - 1]) if k > 0 else -np.inf


def apply(p: np.ndarray, c: float, s: dict, target_missed: np.ndarray, forced: np.ndarray | None = None) -> dict:
    ref = p.max(1) <= c
    if forced is not None:
        ref |= forced
    local = p.argmax(1) == SCAM
    scam, leg = s["y"] == SCAM, s["y"] == LEGIT
    miss = scam & ~(ref | local)
    return {"referred_share": round(float(ref.mean()), 4), "missed_scams": int(miss.sum()),
            "missed_phishing_lookalike": int((miss & np.isin(s["raw"], ("phishing", "lookalike"))).sum()),
            "local_false_scam_on_legit": int((leg & ~ref & local).sum()),
            "local_false_casino_on_legit": int((leg & ~ref & (p.argmax(1) == CASINO)).sum()),
            "vs_production_recovered": int((target_missed & ~miss).sum()),
            "vs_production_newly_missed": int((~target_missed & miss).sum())}


def main() -> None:
    rows = load()
    a = arrays(rows)
    d = s3_pp.prep()
    # BERT C: the checkpoint with the best validation scam AP.
    val_ap = {}
    for sd in s3_pp.SEEDS:
        run = pc.run_name("C", sd)
        vi = np.load(R / f"ft-{run}-val-index.npy")
        val_ap[sd] = float(average_precision_score(a["y"][vi] == SCAM, np.load(R / f"ft-{run}-val.npy")[:, SCAM]))
    c_seed = max(val_ap, key=lambda k: (val_ap[k], -k))
    c_run = pc.run_name("C", c_seed)
    vi = np.load(R / f"ft-{c_run}-val-index.npy")
    pv_c = np.load(R / f"ft-{c_run}-val.npy")
    # S3-B4k seed 1: out-of-fold scores on its 8,093 training pages (prep order).
    run = s3_pp.load_run(S3V, "gap", 1)
    oof = run["oof"]   # prep order of the 8,093 October-store pages
    assert len(oof) == d["n_oct"]
    pos = {u: k for k, u in enumerate(d["uuids"][:d["n_oct"]])}
    pv_s3 = oof[[pos[rows[i]["uuid"]] for i in vi]]
    pv_pair = (pv_c + pv_s3) / 2
    cut = {"BERT C": {f"{b:g}%": cutoff(pv_c, b) for b in BUDGETS},
           "S3-B4k": {f"{b:g}%": cutoff(oof, b) for b in BUDGETS},
           "Pair": {f"{b:g}%": cutoff(pv_pair, b) for b in BUDGETS}}
    # Apply the frozen cutoffs to the gap pages (descriptive).
    sets = pc.eval_sets()
    s = sets["gap"]
    gap = pp_eval.gap_pages()
    p_c = pp_eval.gap_proba(c_run, gap, 4)
    p_s3 = run["p"]
    flags = np.load(R / "clone-signal-young.npy")
    gpos = {u: k for k, u in enumerate(d["uuids"])}
    copy_rule = np.array([bool(flags[gpos[g["uuid"]]]) for g in gap])
    prod = json.loads((R / "prod-s3-gap.json").read_text())
    p_prod = np.load(R / "prod-s3-gap-proba.npy")
    rt = route(p_prod, s["rule"], prod["thresholds"])
    target_missed = (s["y"] == SCAM) & (rt == "drop")
    on_gap = {"production S3, routed (its own thresholds)": {
        "llm_share": round(float((rt == "llm").mean()), 4), "missed_scams": int(target_missed.sum()),
        "auto_casino_on_legit": int(((s["y"] == LEGIT) & (rt == "casino")).sum())}}
    for name, p in (("BERT C", p_c), ("S3-B4k", p_s3), ("Pair", (p_c + p_s3) / 2)):
        for b in BUDGETS:
            on_gap[f"{name}, frozen {b:g}% cutoff"] = apply(p, cut[name][f"{b:g}%"], s, target_missed)
        on_gap[f"{name}, frozen 10% cutoff + copy rule"] = apply(p, cut[name]["10%"], s, target_missed, copy_rule)
    s3_routed = route(p_s3, s["rule"], run["thresholds"])
    on_gap["S3-B4k, routed (its own thresholds)"] = {"llm_share": round(float((s3_routed == "llm").mean()), 4),
                                                     "missed_scams": int(((s["y"] == SCAM) & (s3_routed == "drop")).sum())}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {
        "note": __doc__.split("\n\n")[0],
        "frozen_at_commit": commit,
        "bert_c": {"selection_rule": "best validation scam AP; tie: lowest seed", "validation_scam_ap": val_ap,
                   "chosen_seed": c_seed, "checkpoint": c_run,
                   "model_safetensors_sha256": sha256(DATA / "ckpt" / c_run / "model.safetensors"),
                   "validation_thresholds_routed": pc.choose_thresholds(pv_c, a["y"][vi], a["rule"][vi])},
        "s3_b4k": {"variant": S3V, "seed": 1, "protocol": "gap (trained on the October-store pages)",
                   "routed_thresholds": run["thresholds"],
                   "prep_sha256": sha256(s3_pp.OUT / "prep.joblib"),
                   "gap_scores_sha256": hashlib.sha256(np.ascontiguousarray(p_s3, dtype=np.float64).tobytes()).hexdigest(),
                   "refit_check": "refit with threadpool_limits(1); the gap scores must match within 1e-9"},
        "referral_cutoffs_top_probability": cut,
        "cutoff_reference_pages": {"BERT C": len(vi), "S3-B4k": len(oof), "Pair": len(vi)},
        "copy_rule": "clone_signal.py names_that_site_young_domain (secondary arm only)",
        "frozen_cutoffs_on_gap_descriptive": on_gap}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
