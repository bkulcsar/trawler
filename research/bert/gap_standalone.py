"""Standalone (no LLM) decisions on the eligible gap pages: each rebuilt fold model, the five-model
geometric mean and S3, decision = argmax. A development diagnostic for the single-model plan, not a
locked evaluation: the gap labels come from Haiku (first pass) and Sonnet (deep pass), so for most
pages "correct" means "agrees with the Trawler labeler".

Uses only the saved gap scores (gap/gap-probs.npz). Writes results/gap-standalone.json.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/gap_standalone.py
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from gap import GAP, R, read_gap
from audit_input import CASINO, LEGIT, SCAM

RUN = "mmbert-base-plain-512-rebuild"


def best_fold() -> int:
    """The fold model with the best validation scam average precision (development data only)."""
    ap = [json.loads((R / f"ft-{RUN}-f{k}.json").read_text())["validation"]["metrics"]["scam"]["avg_precision"]
          for k in range(5)]
    return int(np.argmax(ap))


def report(p: np.ndarray, y: np.ndarray, raw: np.ndarray, login: np.ndarray, group: np.ndarray) -> dict:
    pred = p.argmax(1)
    scam, legit = y == SCAM, y == LEGIT
    out = {"scams": int(scam.sum()), "scams_caught": int((scam & (pred == SCAM)).sum()),
           "scams_missed_as_legit": int((scam & (pred == LEGIT)).sum()),
           "scams_missed_as_casino": int((scam & (pred == CASINO)).sum()),
           "scam_campaigns_caught": len(set(group[scam & (pred == SCAM)])),
           "by_type": {}}
    for t in ("phishing", "lookalike", "other_scam"):
        m = scam & (raw == t)
        out["by_type"][t] = {"pages": int(m.sum()), "caught": int((m & (pred == SCAM)).sum())}
    out["false_scam_on_legit"] = int((legit & (pred == SCAM)).sum())
    out["false_scam_by_type"] = dict(Counter(raw[legit & (pred == SCAM)].tolist()))
    out["legit_login_or_payment_pages"] = int((legit & login).sum())
    out["false_scam_on_legit_login_or_payment"] = int((legit & login & (pred == SCAM)).sum())
    out["false_casino"] = int(((y != CASINO) & (pred == CASINO)).sum())
    out["casino_missed"] = int(((y == CASINO) & (pred != CASINO)).sum())
    return out


def main() -> None:
    gap = read_gap()
    z = np.load(GAP / "gap-probs.npz")
    assert list(z["uuid"]) == [g["uuid"] for g in gap]
    y = np.array([g["y"] for g in gap])
    raw = np.array([g["raw"] for g in gap])
    group = np.array([g["group"] for g in gap])
    login = np.array([bool(g["f"].get("password_field") or g["f"].get("card_field")) for g in gap])
    best = best_fold()
    out = {"pages": len(gap), "decision": "argmax, no thresholds, no LLM",
           "best_fold_by_validation_scam_ap": best, "models": {}}
    for k in range(5):
        out["models"][f"fold{k}"] = report(z[f"fold{k}"], y, raw, login, group)
    out["models"]["five_model_mean"] = report(z["bert"], y, raw, login, group)
    out["models"]["S3"] = report(z["s3"], y, raw, login, group)
    (R / "gap-standalone.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, m in out["models"].items():
        bt = m["by_type"]
        print(f"{name:16s} scams {m['scams_caught']}/{m['scams']} (phishing {bt['phishing']['caught']}/"
              f"{bt['phishing']['pages']}, lookalike {bt['lookalike']['caught']}/{bt['lookalike']['pages']}, "
              f"other {bt['other_scam']['caught']}/{bt['other_scam']['pages']}); false scam {m['false_scam_on_legit']} "
              f"(login/payment {m['false_scam_on_legit_login_or_payment']}/{m['legit_login_or_payment_pages']}); "
              f"false casino {m['false_casino']}, casino missed {m['casino_missed']}")
    print("best fold by validation scam AP:", best)


if __name__ == "__main__":
    main()
