"""Shared code of the BERT research: the dataset, the metrics and the funnel numbers.

The funnel numbers use the same code as the S3 evaluation (trawler.classifier.model), so the
models are compared with the same measure: the share of pages for the LLM when the thresholds
lose no scam of the brand-or-form rule.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, funnel_stats

DATA = Path("data/research/bert")
DATASET = DATA / "dataset.jsonl.gz"
PP_HU = DATA / "phreshphish_hu.jsonl.gz"

# The prospective holdout (see HOLDOUT.md). Pages first scanned at or after this time are kept out
# of training, tuning, calibration, threshold choice and model choice. They are opened only for
# the final test, after the candidate, its scoring and its thresholds are locked.
HOLDOUT_START = "2026-12-08T00:00:00Z"


# For SQL guards: compare the first 19 characters. "2026-12-08T00:00:00.500Z" >= "2026-12-08T00:00:00Z"
# is False as a string ("." < "Z"), so a plain string compare misses the first second of the holdout.
HOLDOUT_SQL = "substr(first_scan, 1, 19) >= '2026-12-08T00:00:00'"


def in_holdout(first_scan: str) -> bool:
    """A page at or after HOLDOUT_START, or with no readable scan time (it is not used)."""
    from datetime import datetime, timezone
    try:
        t = datetime.fromisoformat((first_scan or "").strip().replace("Z", "+00:00"))
    except ValueError:
        return True
    if t.tzinfo is None:
        return True
    return t.astimezone(timezone.utc) >= datetime(2026, 12, 8, tzinfo=timezone.utc)


def load(path: Path = DATASET) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    return [r for r in rows if not in_holdout(r.get("first_scan", ""))]


def arrays(rows: list[dict]) -> dict:
    return {k: np.array([r[k] for r in rows]) for k in ("y", "weight", "fold", "rule", "random", "group")} | \
           {"time": np.array([r["time"] for r in rows])}


def metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for name, c in (("legit", LEGIT), ("casino", CASINO), ("scam", SCAM)):
        yy = y == c
        if yy.any() and (~yy).any():
            out[name] = {"auc": round(float(roc_auc_score(yy, proba[:, c])), 4),
                         "avg_precision": round(float(average_precision_score(yy, proba[:, c])), 4)}
    return out


def funnel(proba: np.ndarray, y: np.ndarray, rule: np.ndarray, rnd: np.ndarray | None = None,
           thresholds: dict | None = None) -> dict:
    """The funnel at the thresholds of choose_thresholds (from these probabilities if not given)."""
    t = thresholds or choose_thresholds(proba, y, rule)
    out = {"thresholds": t, "all": funnel_stats(proba, y, rule, t)}
    if rnd is not None:
        out["random"] = funnel_stats(proba[rnd], y[rnd], rule[rnd], t)
    return out


def summary_line(name: str, proba: np.ndarray, y: np.ndarray, rule: np.ndarray, rnd: np.ndarray) -> str:
    m = metrics(proba, y)
    f = funnel(proba, y, rule, rnd)
    a, r = f["all"], f["random"]
    return (f"{name:34} scam AP {m['scam']['avg_precision']:.4f} AUC {m['scam']['auc']:.4f} | "
            f"LLM share all {a['llm_share']:.3f} random {r['llm_share']:.3f} | scams lost {a['scams_lost']}"
            f"/{a['scams']} (brand rule {a['brand_scams_lost']}) | casino auto {a['casino_auto']} "
            f"wrong {a['casino_auto_wrong']}")
