"""Development diagnostic: uncertainty routing of one mmBERT-base model at 1%, 5% and 10% referral.

Pooled single-model development predictions (as audit_input.py): the time-train pages get the
out-of-fold probabilities (5 fold models, each page from the model that did not train on it), the
time-test pages get fold 4. Local decision = the class with the highest probability.

Referral rule: the pages with the lowest top-class probability (the least sure decisions) go to
the LLM, up to the referral rate of all development pages. For comparison, a risk rule: the pages
with the highest P(scam) among those that are not decided as scam locally.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/route_diag.py

Output: data/research/bert/results/route-diag.json (counts only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_input import CASINO, LEGIT, SCAM, decisions  # noqa: E402
from common import DATA, arrays, load  # noqa: E402

RATES = (0.01, 0.05, 0.10)


def main() -> None:
    rows = load()
    a = arrays(rows)
    p, have, best = decisions(a)
    idx = np.where(have)[0]
    p, y, rule = p[idx], a["y"][idx], a["rule"][idx]
    raw = np.array([rows[i]["raw"] for i in idx])
    pred = p.argmax(1)
    scam, phish = y == SCAM, raw == "phishing"
    missed, missed_phish = scam & (pred != SCAM), phish & (pred != SCAM)
    n = len(idx)
    rules = {"least_sure": -p.max(1),                                   # higher = refer first
             "scam_risk": np.where(pred == SCAM, -np.inf, p[:, SCAM])}
    out = {"pages": n, "time_test_model": f"fold {best}", "missed_phishing": int(missed_phish.sum()),
           "missed_scams": int(missed.sum()), "rules": {}}
    for name, score in rules.items():
        order = np.argsort(-score, kind="stable")
        rank = np.empty(n, int)
        rank[order] = np.arange(n)
        res = {}
        for rate in RATES:
            k = int(round(rate * n))
            ref = rank < k
            res[f"{rate:.0%}"] = {
                "referred_pages": k,
                "missed_phishing_referred": int((missed_phish & ref).sum()),
                "missed_phishing_still_local_legit": int((missed_phish & ~ref & (pred == LEGIT)).sum()),
                "missed_scams_referred": int((missed & ref).sum()),
                "missed_scams_still_local": int((missed & ~ref).sum()),
                "missed_brand_rule_scams_referred": int((missed & rule & ref).sum()),
                "referred_legit_pages": int((ref & (y == LEGIT)).sum()),
                "referred_casino_pages": int((ref & (y == CASINO)).sum()),
                "false_scam_on_legit_referred": int((ref & (y == LEGIT) & (pred == SCAM)).sum()),
            }
        out["rules"][name] = res
    rk = np.argsort(np.argsort(-rules["least_sure"]))
    out["missed_phishing_rank_percentile_least_sure"] = sorted(
        round(float(r / n * 100), 1) for r in rk[missed_phish])
    out["missed_phishing_top_probability"] = sorted(round(float(x), 3) for x in p[missed_phish].max(1))
    (DATA / "results" / "route-diag.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
