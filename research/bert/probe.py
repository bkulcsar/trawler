"""R2, step 2: a logistic regression on the frozen embeddings, with the folds and the time split
of the S3 evaluation. With --stack: also S3 with the BERT probabilities as 3 extra features.

    research/.venv/Scripts/python research/bert/probe.py                  # all embedding files
    research/.venv/Scripts/python research/bert/probe.py --stack mmbert-base-plain-512

Output: one line for each model, and data/research/bert/results/probe-<name>.json with the
cross-validated probabilities and the funnel numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, arrays, funnel, load, metrics, summary_line  # noqa: E402
from trawler.classifier.model import choose_thresholds  # noqa: E402

RESULTS = DATA / "results"
C = 0.5


def head():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


def oof(X: np.ndarray, a: dict, idx: np.ndarray | None = None, folds: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold probabilities on the rows idx (default: all), with the given fold numbers."""
    idx = np.arange(len(X)) if idx is None else idx
    fold = a["fold"][idx] if folds is None else folds
    p = np.zeros((len(idx), 3))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        m = head().fit(X[idx][tr], a["y"][idx][tr], logisticregression__sample_weight=a["weight"][idx][tr])
        p[te] = m.predict_proba(X[idx][te])
    return p


def time_test(X: np.ndarray, a: dict) -> dict:
    """Train on the earlier pages; thresholds from inner folds of the earlier pages, as in S3."""
    tr, te = np.where(a["time"] == "train")[0], np.where(a["time"] == "test")[0]
    inner_folds = np.zeros(len(tr), dtype=int)
    for k, (_, f) in enumerate(GroupKFold(5, shuffle=True, random_state=2).split(tr, a["y"][tr], a["group"][tr])):
        inner_folds[f] = k
    inner = oof(X, a, tr, inner_folds)
    t = choose_thresholds(inner, a["y"][tr], a["rule"][tr])
    m = head().fit(X[tr], a["y"][tr], logisticregression__sample_weight=a["weight"][tr])
    p = m.predict_proba(X[te])
    return {"metrics": metrics(p, a["y"][te]), "funnel": funnel(p, a["y"][te], a["rule"][te], thresholds=t)}


def stack(name: str, p_bert: np.ndarray) -> np.ndarray:
    """S3 (the real FunnelModel) with the BERT out-of-fold probabilities as extra features."""
    from trawler.classifier.records import arrays as s3_arrays, build, oof_proba
    recs = build([Path("data/backfill.db"), Path("data/labels.db")])
    rows, texts, y, w, groups, rule, rnd = s3_arrays(recs)
    rows = [dict(r, bert_legit=float(p[0]), bert_casino=float(p[1]), bert_scam=float(p[2]))
            for r, p in zip(rows, p_bert)]
    return oof_proba(rows, texts, y, w, groups, 5, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="embedding files without .npy (default: all)")
    ap.add_argument("--stack", action="store_true")
    args = ap.parse_args()
    rows = load()
    a = arrays(rows)
    rnd, rule, y = a["random"], a["rule"], a["y"]
    names = args.names or sorted(p.stem for p in (DATA / "emb").glob("*.npy"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        X = np.load(DATA / "emb" / f"{name}.npy")
        p = oof(X, a)
        out = {"name": name, "cv": {"metrics": metrics(p, y), "funnel": funnel(p, y, rule, rnd)},
               "time_test": time_test(X, a)}
        print(summary_line(name, p, y, rule, rnd), flush=True)
        tt = out["time_test"]["funnel"]["all"]
        print(f"{'':34} time test: LLM share {tt['llm_share']:.3f}, scams lost {tt['scams_lost']}/{tt['scams']}, "
              f"scam AP {out['time_test']['metrics']['scam']['avg_precision']:.4f}", flush=True)
        if args.stack:
            ps = stack(name, p)
            out["stack_cv"] = {"metrics": metrics(ps, y), "funnel": funnel(ps, y, rule, rnd)}
            print(summary_line(f"S3 + {name}", ps, y, rule, rnd), flush=True)
            np.save(RESULTS / f"stack-{name}.npy", ps)
        np.save(RESULTS / f"oof-{name}.npy", p)
        (RESULTS / f"probe-{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
