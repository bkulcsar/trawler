"""The funnel classifier of the first application: research tools only (the run-time
classifier is trawler.hybrid). The research code in research/bert imports these modules.

    python -m trawler.classifier evaluate     cross-validation and a time test; writes data/classifier/report.json
    python -m trawler.classifier train        train on all pages; writes data/classifier/model.joblib

Data: data/backfill.db and data/labels.db (the labeler stores), --db to choose. The features
of each page are kept in data/classifier/features.jsonl.gz (built once; --rebuild to build again).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


from .. import paths
from . import dataset, features, kits
from .records import (OUT, arrays, build as build_records, class_metrics,
                      oof_proba)
from .model import CASINO, LEGIT, SCAM, FunnelModel, choose_thresholds, funnel_stats, route

FEATURE_VERSION = features.FEATURE_VERSION


def build(args, with_kits: bool = False) -> list[dict]:
    return build_records(stores(args), args.pack, args.rebuild, with_kits)


def stores(args) -> list[Path]:
    return [Path(p) for p in args.db] if args.db else \
        [p for p in (paths.data("trawler.db"), paths.data("backfill.db"), paths.data("labels.db")) if p.exists()]


def cmd_evaluate(args) -> None:
    recs = build(args)
    rows, texts, y, w, groups, rule, rnd = arrays(recs)
    print("cross-validation (grouped by domain and kit):")
    proba = oof_proba(rows, texts, y, w, groups, args.folds, args.seed)
    t = choose_thresholds(proba, y, rule)
    report = {"pages": len(y), "classes": {c: int((y == i).sum()) for i, c in enumerate(dataset.CLASSES)},
              "cv": {"metrics": class_metrics(proba, y), "thresholds": t,
                     "funnel_all": funnel_stats(proba, y, rule, t),
                     "funnel_random": funnel_stats(proba[rnd], y[rnd], rule[rnd], t)}}
    drop = t["drop"]
    lost = [(recs[i]["hostname"], recs[i]["raw"], round(float(proba[i, LEGIT]), 3))
            for i in np.where(~rule & (y == SCAM) & (proba[:, LEGIT] >= drop))[0]]
    report["cv"]["scams_lost"] = lost

    # Time test: train on the pages before the cut, test on the later random pages of new groups.
    order = sorted(r["first_scan"] for r in recs)
    cut = order[int(len(order) * args.train_share)]
    early = np.array([r["first_scan"] < cut for r in recs])
    seen = set(groups[early])
    late = ~early & rnd & np.array([g not in seen for g in groups])
    print(f"time test: train {early.sum()} pages before {cut[:10]}, test {late.sum()} later random pages")
    tr = np.where(early)[0]
    inner = oof_proba([rows[i] for i in tr], texts[tr], y[tr], w[tr], groups[tr], args.folds, args.seed)
    tt = choose_thresholds(inner, y[tr], rule[tr])
    m = FunnelModel(args.seed).fit([rows[i] for i in tr], texts[tr], y[tr], w[tr], groups[tr])
    te = np.where(late)[0]
    p_late = m.predict_proba([rows[i] for i in te], texts[te])
    report["time_test"] = {"cut": cut, "train": int(early.sum()), "test": int(late.sum()),
                           "thresholds": tt,
                           "metrics": class_metrics(p_late, y[te]),
                           "funnel": funnel_stats(p_late, y[te], rule[te], tt),
                           "scams_lost": [(recs[i]["hostname"], recs[i]["raw"]) for j, i in enumerate(te)
                                          if y[i] == SCAM and route(p_late[j:j + 1], rule[i:i + 1], tt)[0] == "drop"]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "predictions.npz", oof=proba, y=y, rule=rule, rnd=rnd, inner=inner, tr=tr, te=te,
             p_late=p_late, hosts=np.array([r["hostname"] for r in recs]), raw=np.array([r["raw"] for r in recs]))
    imp = permutation(m, [rows[i] for i in te], texts[te], y[te]) if args.importance else None
    if imp:
        report["time_test"]["importance"] = imp
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def permutation(m: FunnelModel, rows, texts, y) -> list:
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score
    X = m._matrix(rows, m.text.predict_proba(texts), texts)
    scorer = lambda est, X_, y_: average_precision_score(y_ == SCAM, est.predict_proba(X_)[:, SCAM]) + \
        average_precision_score(y_ == CASINO, est.predict_proba(X_)[:, CASINO])
    r = permutation_importance(m.trees, X, y, scoring=scorer, n_repeats=5, random_state=1)
    names = m.feature_names
    return sorted(((names[i], round(float(r.importances_mean[i]), 4)) for i in range(len(names))),
                  key=lambda t: -t[1])[:20]


def cmd_funnel(args) -> None:
    """The funnel with other limits, from the saved predictions of the last evaluate (no training)."""
    d = np.load(OUT / "predictions.npz", allow_pickle=False)
    y, rule, rnd, proba = d["y"], d["rule"], d["rnd"], d["oof"]
    t = choose_thresholds(proba, y, rule, args.max_scam_loss, args.max_casino_error)
    print(f"cv thresholds {t}")
    print("  all   ", funnel_stats(proba, y, rule, t))
    print("  random", funnel_stats(proba[rnd], y[rnd], rule[rnd], t))
    tr, te = d["tr"], d["te"]
    tt = choose_thresholds(d["inner"], y[tr], rule[tr], args.max_scam_loss, args.max_casino_error)
    print(f"time test thresholds {tt}")
    print("  later random", funnel_stats(d["p_late"], y[te], rule[te], tt))
    lost = [(d["hosts"][i], d["raw"][i]) for j, i in enumerate(te)
            if y[i] == SCAM and route(d["p_late"][j:j + 1], rule[i:i + 1], tt)[0] == "drop"]
    print("  lost:", lost)


def confirmed(rec: dict) -> bool:
    """A reference for the kit memory: a human verdict, or Sonnet with high confidence."""
    return rec["source"] == "human" or (rec["source"] == "deep" and rec["confidence"] == "high")


def cmd_kits(args) -> None:
    """Time simulation of the kit memory: each page can match only pages confirmed before it."""
    recs = build(args, with_kits=True)
    prints = [r["kit"] for r in recs]
    mem = kits.KitMemory(common=kits.KitMemory.common_values(prints))
    decisions: list[kits.Match | None] = [None] * len(recs)
    for i in sorted(range(len(recs)), key=lambda i: recs[i]["first_scan"]):
        r = recs[i]
        decisions[i] = mem.match(prints[i], features.brand_rule(r["f"]))
        if confirmed(r):
            mem.add(prints[i], r["label"], r["uuid"], r["hostname"])
    have = {k: sum(1 for p in prints if (getattr(p, k) not in (None, "", frozenset()))) for k in kits.KINDS}
    print(f"references at the end: {len(mem)}; pages with each fingerprint: {have}; "
          f"common values: {len(mem.common)}")

    def summary(idx: list[int]) -> dict:
        out = {}
        for lab in dataset.CLASSES:
            got = [i for i in idx if decisions[i] and decisions[i].label == lab]
            right = sum(recs[i]["label"] == lab for i in got)
            out[lab] = {"decided": len(got), "right": right,
                        "precision": round(right / len(got), 4) if got else None}
        out["pages"] = len(idx)
        out["decided_share"] = round(sum(1 for i in idx if decisions[i]) / max(1, len(idx)), 4)
        return out

    every = list(range(len(recs)))
    rnd = [i for i in every if recs[i]["random"]]
    print("all pages   ", json.dumps(summary(every)))
    print("random pages", json.dumps(summary(rnd)))
    print("kinds of the matches:", dict(Counter(k for d in decisions if d for k in d.kinds)))
    for i in every:
        d = decisions[i]
        if d and d.label != recs[i]["label"]:
            print(f"  wrong: {recs[i]['hostname']} is {recs[i]['raw']} ({recs[i]['source']}), "
                  f"memory says {d.label} like {d.hostname} [{'+'.join(d.kinds)}]")

    # The funnel with S2 before S3, from the saved cross-validation predictions of the classifier.
    pred = OUT / "predictions.npz"
    if not pred.exists():
        print("no predictions.npz: run evaluate first for the S2 + S3 funnel")
        return
    d = np.load(pred)
    pos = {h: j for j, h in enumerate(d["hosts"])}
    idx = np.array([pos.get(r["hostname"], -1) for r in recs])
    if (idx < 0).any():
        print(f"{(idx < 0).sum()} pages have no classifier prediction: run evaluate again")
        return
    proba, y = d["oof"][idx], d["y"][idx]
    rule = np.array([features.brand_rule(r["f"]) for r in recs])
    s3 = route(proba, rule, choose_thresholds(proba, y, rule))
    s23 = s3.copy()
    for i, m in enumerate(decisions):
        if m:
            s23[i] = {"legit": "drop", "casino": "casino", "scam": "kit_scam"}[m.label]
    rmask = np.array([r["random"] for r in recs])
    for name, mask in (("all", np.ones(len(recs), bool)), ("random", rmask)):
        for label, r_ in (("S3 only", s3), ("S2 + S3", s23)):
            rr, yy = r_[mask], y[mask]
            n = len(yy)
            print(f"{name:6} {label:8}: LLM {np.mean(rr == 'llm'):.1%}, dropped {np.mean(rr == 'drop'):.1%}, "
                  f"casino {np.mean(rr == 'casino'):.1%}, kit scam {np.mean(rr == 'kit_scam'):.1%} | "
                  f"scams lost {int(((yy == SCAM) & (rr == 'drop')).sum())} of {int((yy == SCAM).sum())}, "
                  f"wrong casino {int(((rr == 'casino') & (yy != CASINO)).sum())}, "
                  f"wrong kit scam {int(((rr == 'kit_scam') & (yy != SCAM)).sum())} (n={n})")
    saved = [recs[i]["hostname"] for i in range(len(recs)) if s3[i] == "drop" and s23[i] != "drop" and y[i] == SCAM]
    print("scams that S3 drops but S2 catches:", saved)


def cmd_train(args) -> None:
    """The training of the first application was removed with the prototype (docs/architecture.md):
    the run-time classifier is a frozen artifact (research/bert/package_hybrid.py)."""
    raise SystemExit("training is not part of the application; see research/bert/package_hybrid.py")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trawler classifier")
    ap.add_argument("--db", action="append", help="a labeler store (more than one: the first wins)")
    ap.add_argument("--pack", default="hu")
    ap.add_argument("--rebuild", action="store_true", help="build the feature rows again")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--train-share", type=float, default=0.7, help="the time test trains on the first share")
    e.add_argument("--importance", action="store_true", help="permutation importance on the time test")
    sub.add_parser("train")
    fn = sub.add_parser("funnel", help="the funnel from the saved predictions, with other limits")
    fn.add_argument("--max-scam-loss", type=float, default=0.02)
    fn.add_argument("--max-casino-error", type=float, default=0.005)
    sub.add_parser("kits", help="time simulation of the kit memory (S2), alone and with the classifier")
    args = ap.parse_args(argv)
    {"evaluate": cmd_evaluate, "train": cmd_train, "funnel": cmd_funnel, "kits": cmd_kits}[args.cmd](args)


if __name__ == "__main__":
    main()
