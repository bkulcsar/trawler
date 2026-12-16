"""Run 13: S3 with PhreshPhish knowledge (S3-A, S3-B, S3-C). Research only: production S3 is not changed.

The S3 model (trawler.classifier.model.FunnelModel) has two parts: a character n-gram text head
(TF-IDF + logistic regression, 3 out-of-fold scores) and gradient-boosted trees over 58 page,
host and scan features plus the 3 text scores. Most of the 58 features come from the scan
(certificate, ASN, country, redirects, requests). PhreshPhish keeps no scan data, and we kept only
the text form of its pages (the HTML was not stored). So the PhreshPhish rows never go into the
trees (see S3-PP-PLAN.md):

  S3-0    the S3 recipe, Trawler rows only (the reproduction of production S3: the check)
  S3-A    + the 75 Hungarian PhreshPhish rows of arm C, in the text head only, as ordinary rows
  S3-B    + international PhreshPhish rows in the text head only, with a controlled weight:
          for each class, the external rows together weigh lam x the Trawler rows of that class
          (the Trawler class ratio stays, no external casino rows). Subsets: 4k (the run 10
          subset, 4,396 rows) and 20k (the run 12 subset, 19,630 rows); lam 0.25, 1 or 4.
  S3-C    a separate binary phishing model, trained on PhreshPhish only (hostname character
          n-grams, page text n-grams, form flags; no URL path: see the plan); its phishing
          probability is one more tree feature. The trees learn on Trawler rows only.
  S3-AC   S3-A + S3-C.

Leakage control: the text scores of the training rows are out-of-fold (inner GroupKFold, as
FunnelModel); external rows are training rows of every text head and are never scored; the S3-C
model never sees a Trawler label, so its score needs no out-of-fold step. lam and the S3-C subset
are chosen on the time-train pages only (select). The prospective holdout is not read.

Protocols (the same as the BERT comparisons):
  october  train on the time-train pages (5,665), thresholds from their out-of-fold scores,
           score the October time test (1,896 pages)
  gap      train on all 8,093 October-store pages (as production hu-2026-11), thresholds from their
           out-of-fold scores, score the 3,204 gap pages

    PYTHONPATH=. research/.venv/Scripts/python research/bert/s3_pp.py prep
    ... s3_pp.py ppmodel --subset 4k            (and 20k)
    ... s3_pp.py run --variant S3-0 --protocol october --seed 1 --jobs 6
    ... s3_pp.py verify                           (S3-0 against s3-v2-predictions and production S3)
    ... s3_pp.py select                           (lam and the S3-C subset, time-train pages only)
    ... s3_pp.py eval --out research/bert/summary/s3-pp-compare.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, HOLDOUT_START, in_holdout, load, metrics  # noqa: E402
from trawler.classifier.features import CATEGORICAL, EMAIL_FIELD, NAME_FIELD, PHONE_FIELD  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, TEXT_FEATURES, choose_thresholds  # noqa: E402
from trawler.stages.filter import CARD_FIELD  # noqa: E402

OUT = DATA / "s3pp"
R = DATA / "results"
SUMMARY = Path(__file__).parent / "summary" / "s3-pp-compare.json"
GAP_DB = Path("data/gap.db")
EXT = {"hu": DATA / "phreshphish_hu_c.jsonl.gz",
       "4k": DATA / "phreshphish_intl.jsonl.gz",
       "20k": DATA / "phreshphish_intl_d.jsonl.gz"}
EXT_SHA = {"20k": "50616b3e8547e7a5c0c461ed130a1c52a0e90e3d652cbe49bc3b0d4959387c7d"}
LAMS = (0.25, 1.0, 4.0)
PP_C = (0.25, 1.0, 4.0)
SEEDS = (1, 2, 3)
TEXT_CHARS = 1500           # as trawler.classifier.features.TEXT_CHARS


# ---------------------------------------------------------------- the page text form (plain)

def parse_plain(plain: str) -> dict:
    """host, text (title + description + the first 1,500 characters, as S3), form inputs, posts to."""
    head, _, body = plain.partition("\n---\n")
    f = {}
    for line in head.split("\n"):
        k, _, v = line.partition(": ")
        f.setdefault(k, v)
    url = f.get("url", "")
    host = url.split("/", 1)[0].lower()
    desc = f.get("description", "")
    body = "" if body == "(no saved page)" else body
    form = f.get("form", "none | posts to: no form")
    inputs_s, _, posts = form.partition(" | posts to: ")
    inputs = [] if inputs_s in ("", "none") else inputs_s.split(", ")
    return {"host": host, "text": "\n".join([f.get("title", ""), "" if desc == "none" else desc, body[:TEXT_CHARS]]),
            "inputs": inputs, "posts_other": posts == "other host"}


def form_flags(inputs: list[str], posts_other: bool) -> list[float]:
    n = min(len(inputs), 12)                       # the text form lists at most 12 inputs
    return [float(any(i.startswith("password") for i in inputs)), float(any(CARD_FIELD.search(i) for i in inputs)),
            float(any(EMAIL_FIELD.search(i) for i in inputs)), float(any(PHONE_FIELD.search(i) for i in inputs)),
            float(any(NAME_FIELD.search(i) for i in inputs)), float(n > 0), math.log1p(n) / math.log(13),
            float(posts_other)]


def text_hasher():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=TEXT_FEATURES, alternate_sign=False,
                             dtype=np.float32)


def host_hasher():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2 ** 18, alternate_sign=False,
                             dtype=np.float32)


def read_ext(name: str) -> list[dict]:
    import hashlib
    path = EXT[name]
    if name in EXT_SHA:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == EXT_SHA[name], f"{path} is not the frozen subset"
    with gzip.open(path, "rt", encoding="utf-8") as h:
        rows = [json.loads(line) for line in h]
    assert all(r["date"] < HOLDOUT_START[:10] for r in rows)
    return rows


# ---------------------------------------------------------------- prep

def cmd_prep(_args) -> None:
    import pp_eval
    from export import DBS
    from trawler.classifier.features import brand_rule
    from trawler.classifier.records import build
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load()
    gap = pp_eval.gap_pages()
    recs = build(DBS + [GAP_DB])
    by = {r["uuid"]: r for r in recs}
    uuids = [r["uuid"] for r in ds] + [g["uuid"] for g in gap]
    assert len(set(uuids)) == len(uuids) == 8093 + 3204, len(uuids)
    rr = [by[u] for u in uuids]
    assert not any(in_holdout(r["first_scan"]) for r in rr), "a holdout page"
    from trawler.classifier.dataset import CLASSES
    y = np.array([CLASSES.index(r["label"]) for r in rr])
    assert np.array_equal(y, np.array([r["y"] for r in ds] + [g["y"] for g in gap])), "labels differ from the exports"
    z = np.load(R / "s3-v2-predictions.npz")
    tr, te = z["tr"], z["te"]
    assert np.array_equal(te, np.load(R / "ft-test-index.npy"))
    assert np.array_equal(tr, np.where(np.array([r["time"] for r in ds]) == "train")[0])
    # Groups: the October pages keep the groups of build(DBS), as in production S3 and s3-v2. A build
    # with the gap store merges clusters across the stores and gives 284 October test pages other group
    # ids (the time-train groups do not change). The gap pages are never in a training part.
    oct_recs = build(DBS)
    assert [r["uuid"] for r in oct_recs] == uuids[:len(ds)], "October build order differs"
    oct_groups = np.array([r["group"] for r in oct_recs])
    groups = np.concatenate([oct_groups, np.array([by[u]["group"] for u in uuids[len(ds):]])])
    assert np.array_equal(oct_groups[tr], np.array([by[u]["group"] for u in uuids])[tr]), "time-train groups differ"
    plain = [r["plain"] for r in ds] + [g["plain"] for g in gap]
    d = {"uuids": uuids, "n_oct": len(ds), "rows": [r["f"] for r in rr],
         "texts": np.array([r["text"] for r in rr], dtype=object), "y": y,
         "w": np.array([r["weight"] for r in rr], dtype=np.float64), "groups": groups,
         "rule": np.array([brand_rule(r["f"]) for r in rr]), "raw": np.array([r["raw"] or "" for r in rr]),
         "first_scan": [r["first_scan"] for r in rr], "tr": tr, "te": te,
         "plain": [parse_plain(p) for p in plain]}
    hv = text_hasher()
    d["Xh"] = hv.transform(d["texts"]).tocsr()
    for name in EXT:
        ext = read_ext(name)
        pe = [parse_plain(r["plain"]) for r in ext]
        d[f"ext_{name}"] = {"y": np.array([r["y"] for r in ext]), "Xh": hv.transform([p["text"] for p in pe]).tocsr(),
                            "plain": pe, "uuid": [r["uuid"] for r in ext]}
        assert set(d[f"ext_{name}"]["y"].tolist()) <= {LEGIT, SCAM}
    joblib.dump(d, OUT / "prep.joblib", compress=3)
    print(json.dumps({"trawler_rows": len(uuids), "october": len(ds), "gap": len(gap), "time_train": len(tr),
                      "october_test": len(te), "classes": dict(Counter(y.tolist())),
                      "external": {k: dict(Counter(d[f"ext_{k}"]["y"].tolist())) for k in EXT},
                      "last_first_scan": max(d["first_scan"])}))


def prep() -> dict:
    return joblib.load(OUT / "prep.joblib")


# ---------------------------------------------------------------- S3-C: the PhreshPhish phishing model

PARTS = {"all": ("text", "host", "form"), "text": ("text",), "host": ("host",), "form": ("form",),
         "host+form": ("host", "form")}


def pp_matrix(parsed: list[dict], tf_text, tf_host, fit: bool, parts=PARTS["all"]):
    """The S3-C inputs: page text n-grams (the S3 text: title, description, 1,500 characters),
    hostname n-grams, form flags. No URL path, language, brand line or ranking."""
    blocks = []
    if "text" in parts:
        Xt = text_hasher().transform([p["text"] for p in parsed])
        if fit:
            tf_text.fit(Xt)
        blocks.append(tf_text.transform(Xt))
    if "host" in parts:
        Xu = host_hasher().transform(["^" + p["host"] + "$" for p in parsed])
        if fit:
            tf_host.fit(Xu)
        blocks.append(tf_host.transform(Xu))
    if "form" in parts:
        blocks.append(sp.csr_matrix(np.array([form_flags(p["inputs"], p["posts_other"]) for p in parsed], dtype=np.float32)))
    return sp.hstack(blocks).tocsr()


def pp_fit(parsed: list[dict], y: np.ndarray, c: float, parts=PARTS["all"]):
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import LogisticRegression
    tt, th = TfidfTransformer(sublinear_tf=True), TfidfTransformer(sublinear_tf=True)
    X = pp_matrix(parsed, tt, th, True, parts)
    lr = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(X, y)
    return tt, th, lr, parts


def pp_score(model, parsed: list[dict]) -> np.ndarray:
    tt, th, lr, parts = model
    return lr.predict_proba(pp_matrix(parsed, tt, th, False, parts))[:, 1]


def cmd_ppmodel(args) -> None:
    """The S3-C model on one PhreshPhish subset. C by grouped 5-fold log loss on PhreshPhish only."""
    from pp_intl import reg_domain
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    d = prep()
    e = d[f"ext_{args.subset}"]
    parsed, y = e["plain"], (e["y"] == SCAM).astype(int)
    groups = np.array([reg_domain(p["host"])[1] or p["host"] for p in parsed])
    t0 = time.time()
    cv = {}
    for c in PP_C:
        p = np.zeros(len(y))
        for a, b in GroupKFold(5, shuffle=True, random_state=0).split(parsed, y, groups):
            m = pp_fit([parsed[i] for i in a], y[a], c)
            p[b] = pp_score(m, [parsed[i] for i in b])
        cv[c] = {"log_loss": round(float(log_loss(y, p)), 4), "auc": round(float(roc_auc_score(y, p)), 4)}
        print(f"  C {c}: {cv[c]} ({time.time() - t0:.0f} s)", flush=True)
    best = min(PP_C, key=lambda c: (cv[c]["log_loss"], c))
    tr, yy, raw = d["tr"], d["y"], d["raw"]
    leg, sc = yy[tr] == LEGIT, yy[tr] == SCAM
    ph = sc & np.isin(raw[tr], ("phishing", "lookalike"))

    def dev(score):
        """Development check only: the time-train pages (never the October test or the gap pages)."""
        return {"scam_vs_legit_auc": round(float(roc_auc_score(sc[leg | sc], score[tr][leg | sc])), 4),
                "phish_lookalike_vs_legit_auc": round(float(roc_auc_score(ph[leg | ph], score[tr][leg | ph])), 4),
                "other_scam_vs_legit_auc": round(float(roc_auc_score((sc & ~ph)[leg | (sc & ~ph)],
                                                                     score[tr][leg | (sc & ~ph)])), 4),
                "casino_vs_legit_auc": round(float(roc_auc_score((yy[tr] == CASINO)[leg | (yy[tr] == CASINO)],
                                                                 score[tr][leg | (yy[tr] == CASINO)])), 4),
                "mean_score": {k: round(float(score[tr][m].mean()), 4) for k, m in
                               (("legit", leg), ("casino", yy[tr] == CASINO), ("scam", sc))}}
    t1 = time.time()
    model = pp_fit(parsed, y, best)
    fit_s = time.time() - t1
    t2 = time.time()
    score = pp_score(model, d["plain"])
    per_page_ms = 1000 * (time.time() - t2) / len(d["plain"])
    # Input ablation at the chosen C: how much each input gives, on PhreshPhish and on Trawler pages.
    ablation = {}
    for part, cols in PARTS.items():
        if part == "all":
            ablation[part] = {"pp_cv_auc": cv[best]["auc"], "trawler_dev": dev(score)}
            continue
        p = np.zeros(len(y))
        for a, b in GroupKFold(5, shuffle=True, random_state=0).split(parsed, y, groups):
            p[b] = pp_score(pp_fit([parsed[i] for i in a], y[a], best, cols), [parsed[i] for i in b])
        m = pp_fit(parsed, y, best, cols)
        s_part = pp_score(m, d["plain"])
        if part == "text":
            np.save(OUT / f"ppC-{args.subset}-text.npy", s_part)
        ablation[part] = {"pp_cv_auc": round(float(roc_auc_score(y, p)), 4), "trawler_dev": dev(s_part)}
        print(f"  part {part}: {ablation[part]}", flush=True)
    n_w = model[2].coef_.size
    info = {"subset": args.subset, "rows": len(y), "phishing": int(y.sum()), "groups": len(set(groups)),
            "inputs": "page text n-grams (title, description, 1,500 characters) + hostname n-grams + 8 form flags; "
                      "no URL path",
            "cv_by_C": {str(k): v for k, v in cv.items()}, "chosen_C": best, "fit_seconds": round(fit_s, 1),
            "score_ms_per_page": round(per_page_ms, 3), "weights": n_w, "weights_mb_float32": round(4 * n_w / 1e6, 1),
            "dev_time_train_only": dev(score), "input_ablation": ablation}
    np.save(OUT / f"ppC-{args.subset}.npy", score)
    joblib.dump(model, OUT / f"ppC-{args.subset}.joblib", compress=3)
    (OUT / f"ppC-{args.subset}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- the S3 recipe with external text rows

def head_fit(X, y, w, ext, seed: int):
    """The S3 text head (TF-IDF + logistic regression) on Trawler rows X, plus external rows.

    ext None: exactly the S3 head (class_weight balanced). ext (Xe, ye, mode, lam): the same class
    weights from the Trawler rows only; the IDF from the Trawler rows only; external rows with
    mode 'rows' get the weight of a Trawler row (weight 1) of their class, mode 'lam' share lam x
    the Trawler weight of their class. With no external rows, both paths give the same model.
    """
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.linear_model import LogisticRegression
    tf = TfidfTransformer(sublinear_tf=True).fit(X)
    if ext is None:
        lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=seed)
        return tf, lr.fit(tf.transform(X), y, sample_weight=w)
    Xe, ye, mode, lam = ext
    cw = w.sum() / (3 * np.bincount(y, weights=w, minlength=3))   # sklearn 1.9 'balanced' (weighted counts)
    sw = w * cw[y]
    mass = np.array([sw[y == c].sum() for c in range(3)])
    ne = np.maximum(np.bincount(ye, minlength=3), 1)
    we = cw[ye] if mode == "rows" else lam * mass[ye] / ne[ye]
    lr = LogisticRegression(C=4.0, max_iter=2000, random_state=seed)
    return tf, lr.fit(sp.vstack([tf.transform(X), tf.transform(Xe)]).tocsr(), np.concatenate([y, ye]),
                      sample_weight=np.concatenate([sw, we]))


def fit_predict(T, H, d: dict, ext, extra: np.ndarray | None, seed: int) -> np.ndarray:
    """One FunnelModel fit on the training part T (+ external text rows), scores for H."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import OrdinalEncoder
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        Xh, y, w, groups = d["Xh"], d["y"], d["w"], d["groups"]
        oof = np.zeros((len(T), 3))
        for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(T, y[T], groups[T]):
            tf, lr = head_fit(Xh[T[a]], y[T[a]], w[T[a]], ext, seed)
            oof[b] = lr.predict_proba(tf.transform(Xh[T[b]]))
        tf, lr = head_fit(Xh[T], y[T], w[T], ext, seed)
        ph = lr.predict_proba(tf.transform(Xh[H]))
        num, cat = d["num"], d["cat"]
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
                             min_frequency=10, max_categories=60).fit(cat[T])
        parts_T, parts_H = [num[T], enc.transform(cat[T]), oof], [num[H], enc.transform(cat[H]), ph]
        if extra is not None:
            parts_T.append(extra[T].reshape(-1, 1))
            parts_H.append(extra[H].reshape(-1, 1))
        XT, XH = np.hstack(parts_T), np.hstack(parts_H)
        n_num, n_cat = num.shape[1], cat.shape[1]
        mask = [False] * n_num + [True] * n_cat + [False] * (XT.shape[1] - n_num - n_cat)
        trees = HistGradientBoostingClassifier(categorical_features=mask, class_weight="balanced", max_iter=300,
                                               learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                               random_state=seed)
        trees.fit(XT, y[T], sample_weight=w[T])
        return trees.predict_proba(XH)


def variant_spec(name: str) -> dict:
    """S3-0, S3-A, S3-B<4k|20k>-l<lam>, S3-C<4k|20k>, S3-AC<4k|20k>."""
    if name == "S3-0":
        return {}
    if name == "S3-A":
        return {"ext": "hu", "mode": "rows", "lam": 0.0}
    if name.startswith("S3-B"):
        sub, lam = name[4:].split("-l")
        return {"ext": sub, "mode": "lam", "lam": float(lam)}
    if name.startswith("S3-AC"):
        return {"ext": "hu", "mode": "rows", "lam": 0.0, "pp": name[5:]}
    if name.startswith("S3-C"):          # S3-C4k, S3-C20k, S3-C20k-text (the text-only PhreshPhish score)
        return {"pp": name[4:]}
    raise SystemExit(f"unknown variant {name}")


def cmd_run(args) -> None:
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold
    path = OUT / f"run-{args.variant}-{args.protocol}-s{args.seed}.npz"
    if path.exists() and not args.force:
        print(f"{path} exists")
        return
    d = prep()
    spec = variant_spec(args.variant)
    ext = None
    if "ext" in spec:
        e = d[f"ext_{spec['ext']}"]
        ext = (e["Xh"], e["y"], spec["mode"], spec["lam"])
    extra = np.load(OUT / f"ppC-{spec['pp']}.npy") if "pp" in spec else None
    n = d["n_oct"]
    T, H = (d["tr"], d["te"]) if args.protocol == "october" else (np.arange(n), n + np.arange(len(d["y"]) - n))
    y, groups = d["y"], d["groups"]
    outer = [(T[a], T[b]) for a, b in GroupKFold(5, shuffle=True, random_state=args.seed + 1).split(T, y[T], groups[T])]
    # Compact arrays for the workers (FunnelModel._matrix: numeric columns sorted by name, then CATEGORICAL).
    rows = d["rows"]
    cat_cols = list(CATEGORICAL)
    num_cols = sorted(k for k in rows[0] if k not in cat_cols)
    assert all(set(r) == set(rows[0]) for r in rows), "feature rows differ in their keys"
    data = {"Xh": d["Xh"], "y": y, "w": d["w"], "groups": groups,
            "num": np.array([[r.get(c, np.nan) for c in num_cols] for r in rows], dtype=np.float64),
            "cat": np.array([[r.get(c, "") for c in cat_cols] for r in rows], dtype=object)}
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(fit_predict)(A, B, data, ext, extra, args.seed) for A, B in outer + [(T, H)])
    oof = np.zeros((len(y), 3))
    for (_, B), p in zip(outer, res[:-1]):
        oof[B] = p
    oof = oof[T]
    t = choose_thresholds(oof, y[T], d["rule"][T])
    minutes = (time.time() - t0) / 60
    np.savez(path, oof=oof, T=T, H=H, p=res[-1], thresholds=json.dumps(t), minutes=minutes, jobs=args.jobs)
    print(f"{args.variant} {args.protocol} seed {args.seed}: {minutes:.1f} min ({args.jobs} jobs); thresholds {t}; "
          f"time-train/OOF scam AP {metrics(oof, y[T])['scam']['avg_precision']:.4f}", flush=True)


def load_run(variant: str, protocol: str, seed: int) -> dict:
    z = np.load(OUT / f"run-{variant}-{protocol}-s{seed}.npz")
    return {"oof": z["oof"], "T": z["T"], "H": z["H"], "p": z["p"], "thresholds": json.loads(str(z["thresholds"])),
            "minutes": float(z["minutes"])}


# ---------------------------------------------------------------- checks and choices

def cmd_verify(_args) -> None:
    """S3-0 seed 1 must give the production-recipe predictions: s3-v2 (October) and hu-2026-11 (gap)."""
    z = np.load(R / "s3-v2-predictions.npz")
    o, g = load_run("S3-0", "october", 1), load_run("S3-0", "gap", 1)
    prod = json.loads((R / "prod-s3-gap.json").read_text())
    checks = {
        "october_oof_max_abs_diff": float(np.abs(o["oof"] - z["inner"]).max()),
        "october_test_max_abs_diff": float(np.abs(o["p"] - z["p_late"]).max()),
        "gap_oof_max_abs_diff_vs_v2_oof": float(np.abs(g["oof"] - z["oof"]).max()),
        "gap_max_abs_diff_vs_production": float(np.abs(g["p"] - np.load(R / "prod-s3-gap-proba.npy")).max()),
        "gap_thresholds": g["thresholds"], "production_thresholds": prod["thresholds"]}
    # The final fits must be exact. The out-of-fold scores can differ in a fold with a near-tie split:
    # the thread count decides it. Checked on 16 Dec 2026: outer fold 1 of the gap protocol (124 pages)
    # and one page of the October protocol. FunnelModel with default threads gives s3-v2 exactly, and
    # with one thread it gives this run exactly. All variants run with one thread, so they compare fairly.
    checks["note"] = ("final fits exact; out-of-fold differences come from the thread count (one fold), "
                      "all variants use one thread")
    checks["valid"] = (checks["october_test_max_abs_diff"] < 1e-6 and checks["gap_max_abs_diff_vs_production"] < 1e-6
                       and all(abs(g["thresholds"][k] - prod["thresholds"][k]) < 1e-6 for k in ("drop", "drop_brand"))
                       and abs(g["thresholds"]["casino"] - prod["thresholds"]["casino"]) < 1e-3)
    print(json.dumps(checks, indent=1))
    (OUT / "verify.json").write_text(json.dumps(checks, indent=1))
    if not checks["valid"]:
        sys.exit("S3-0 does not reproduce the production recipe")


def cmd_select(_args) -> None:
    """lam for each S3-B subset and the S3-C subset: the best out-of-fold scam AP on the time-train
    pages (october protocol, seed 1). Ties: the smaller lam, the smaller subset."""
    d = prep()
    y = d["y"]

    def dev_ap(v):
        r = load_run(v, "october", 1)
        return round(metrics(r["oof"], y[r["T"]])["scam"]["avg_precision"], 4)
    out = {"criterion": "out-of-fold scam AP on the 5,665 time-train pages, october protocol, seed 1",
           "S3-0": dev_ap("S3-0"), "S3-A": dev_ap("S3-A")}
    for sub in ("4k", "20k"):
        aps = {lam: dev_ap(f"S3-B{sub}-l{lam}") for lam in LAMS}
        best = max(LAMS, key=lambda lam: (aps[lam], -lam))
        out[f"S3-B{sub}"] = {"by_lam": {str(k): v for k, v in aps.items()}, "chosen_lam": best}
    aps = {sub: dev_ap(f"S3-C{sub}") for sub in ("4k", "20k")}
    out["S3-C"] = {"by_subset": aps, "chosen_subset": max(("4k", "20k"), key=lambda s: (aps[s], s == "4k"))}
    (OUT / "selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- evaluation

def criteria(out: dict, names: dict) -> dict:
    """The pre-registered rule (P) and the two added criteria (E1, E2), all against S3-0, mean of 3 seeds.

    P   gap: routed LLM calls per 1,000 lower, bootstrap interval below 0; scams dropped not higher
        by more than 0.5; false casino blocks not higher by more than 1. October: LLM calls and scams
        dropped not worse in the same way (no reversal).
    E1  lower LLM use, comparable detection: at 2 or more of the 10%, 15% and 20% budgets, the variant
        reaches the missed-scam count of S3-0 with a referral budget at least 1 point lower (mean
        over seeds), on the gap pages, and October does not reverse (mean budget not higher).
    E2  better detection, comparable LLM use: on the gap pages, at 2 or more of the 4 budgets
        (5-20%): mean missed scams lower by 1 or more, more distinct pages recovered than newly
        missed, and local false scams on legit pages not higher by more than 1; or, routed: LLM
        calls within 10 per 1,000 of S3-0 and scams dropped lower by 0.5 or more, false blocks not
        higher by more than 1. October does not reverse (mean missed not higher at those budgets).
    """
    res = {}
    ss = out["seed_summary"]
    for x in names:
        if x == "S3-0":
            continue
        md = out["mean_difference_vs_S3-0"][x]
        fb = {k: ss[x][k]["routed_false_blocks"]["mean"] - ss["S3-0"][k]["routed_false_blocks"]["mean"] for k in ("october", "gap")}
        g, o = md["gap"], md["october"]
        p_ok = (g["routed_llm_per_1000"][0] < 0 and g["routed_llm_per_1000"][1][1] < 0 and g["routed_scams_missed"][0] <= 0.5
                and fb["gap"] <= 1 and o["routed_llm_per_1000"][0] <= 0 and o["routed_scams_missed"][0] <= 0.5)
        tg, to = out["referral_tradeoff"][f"{x} vs S3-0, gap"], out["referral_tradeoff"][f"{x} vs S3-0, october"]

        def need(t, lab):
            v = [b for b in t[lab]["budget_x_needs_for_y_missed"] if b is not None]
            return float(np.mean(v)) if len(v) == len(SEEDS) else None
        e1_hits = [lab for lab in ("10%", "15%", "20%")
                   if need(tg, lab) is not None and need(tg, lab) <= float(lab[:-1]) - 1
                   and need(to, lab) is not None and need(to, lab) <= float(lab[:-1])]
        e2_hits = []
        for lab in ("5%", "10%", "15%", "20%"):
            a, b = tg[lab], to[lab]
            if (a["missed_scams_x_y"][0] <= a["missed_scams_x_y"][1] - 1
                    and a["scams_recovered"]["distinct_pages"] > a["scams_newly_missed"]["distinct_pages"]
                    and a["local_false_scam_on_legit_x_y"][0] <= a["local_false_scam_on_legit_x_y"][1] + 1
                    and b["missed_scams_x_y"][0] <= b["missed_scams_x_y"][1]):
                e2_hits.append(lab)
        e2_routed = (abs(g["routed_llm_per_1000"][0]) <= 10 and g["routed_scams_missed"][0] <= -0.5 and fb["gap"] <= 1
                     and o["routed_scams_missed"][0] <= 0)
        res[x] = {"P_pre_registered": p_ok, "E1_lower_llm_use": len(e1_hits) >= 2, "E1_budgets": e1_hits,
                  "E2_better_detection": len(e2_hits) >= 2 or e2_routed, "E2_budgets": e2_hits, "E2_routed": e2_routed,
                  "false_blocks_diff": {k: round(v, 2) for k, v in fb.items()}}
    return res


def cmd_eval(args) -> None:
    import pp_compare as pc
    import pp_eval
    from sklearn.metrics import average_precision_score
    sel = json.loads((OUT / "selection.json").read_text())
    names = {"S3-0": "S3-0", "S3-A": "S3-A",
             "S3-B4k": f"S3-B4k-l{sel['S3-B4k']['chosen_lam']}", "S3-B20k": f"S3-B20k-l{sel['S3-B20k']['chosen_lam']}",
             "S3-C4k": "S3-C4k", "S3-C20k": "S3-C20k", "S3-AC": f"S3-AC{sel['S3-C']['chosen_subset']}",
             "S3-Ctext": f"S3-C{sel['S3-C']['chosen_subset']}-text"}   # secondary: text-only PhreshPhish score
    sets = pc.eval_sets()
    d = prep()
    n = d["n_oct"]
    assert np.array_equal(d["y"][d["te"]], sets["october"]["y"]) and np.array_equal(d["y"][n:], sets["gap"]["y"])
    out = {"note": "S3 variants, research only. Standalone = argmax, no LLM. Routed = the variant's own thresholds "
                   "from the out-of-fold scores of its training pages (production recipe).",
           "selection": sel, "variants": names, "verify": json.loads((OUT / "verify.json").read_text()),
           "pp_models": {s: json.loads((OUT / f"ppC-{s}.json").read_text()) for s in ("4k", "20k")}, "models": {}}
    P, RT = {}, {}
    for short, v in names.items():
        for seed in SEEDS:
            m = {"variant": v}
            for k, prot in (("october", "october"), ("gap", "gap")):
                r = load_run(v, prot, seed)
                s = sets[k]
                p = r["p"]
                P[(short, seed, k)] = p
                routed, RT[(short, seed, k)] = pp_eval.stats(p, s["y"], s["rule"], s["raw"], r["thresholds"])
                m[k] = {"thresholds": r["thresholds"], "train_minutes": round(r["minutes"], 1),
                        "scam_ap": round(metrics(p, s["y"])["scam"]["avg_precision"], 4),
                        "standalone": pc.standalone(p, s), "referral": pc.selective(p, s), "routed": routed,
                        "coverage_risk": pc.coverage_risk(p, s), "lookalike_tiers": pc.tier_variants(p, s)}
            out["models"][f"{short} s{seed}"] = m
    g = sets["gap"]
    ps3 = np.load(R / "prod-s3-gap-proba.npy")
    s3 = json.loads((R / "prod-s3-gap.json").read_text())
    rt_stats, rt_s3 = pp_eval.stats(ps3, g["y"], g["rule"], g["raw"], s3["thresholds"])
    out["production_s3_gap"] = {"scam_ap": round(metrics(ps3, g["y"])["scam"]["avg_precision"], 4),
                                "standalone": pc.standalone(ps3, g), "referral": pc.selective(ps3, g),
                                "routed": rt_stats, "coverage_risk": pc.coverage_risk(ps3, g)}
    keys = {"scam_ap": lambda m: m["scam_ap"], "scam_precision": lambda m: m["standalone"]["scam_precision"],
            "scam_recall": lambda m: m["standalone"]["scam_recall"], "scam_f1": lambda m: m["standalone"]["scam_f1"],
            "phishing_caught": lambda m: m["standalone"]["phishing_recall"][0],
            "lookalike_caught": lambda m: m["standalone"]["lookalike_recall"][0],
            "other_scam_caught": lambda m: m["standalone"]["other_scam_recall"][0],
            "casino_precision": lambda m: m["standalone"]["casino_precision"],
            "casino_recall": lambda m: m["standalone"]["casino_recall"],
            "false_scam_on_legit": lambda m: m["standalone"]["false_scam_on_legit"],
            "false_scam_on_legit_login_or_payment": lambda m: m["standalone"]["false_scam_on_legit_login_or_payment"],
            "aurc_50_100": lambda m: m["coverage_risk"]["aurc_50_100"],
            "routed_llm_per_1000": lambda m: m["routed"]["llm_per_1000"],
            "routed_scams_missed": lambda m: m["routed"]["scams_missed"],
            "routed_false_blocks": lambda m: m["routed"]["false_blocks"]}
    for b in pc.BUDGETS:
        lab = f"{round(b * 100)}%"
        keys[f"referral_{lab}_remaining_missed_scams"] = lambda m, lab=lab: m["referral"][lab]["remaining_missed_scams"]
        keys[f"referral_{lab}_remaining_local_errors"] = lambda m, lab=lab: m["referral"][lab]["remaining_local_errors"]
    out["seed_summary"] = {sh: {k: {name: pc.spread([f(out["models"][f"{sh} s{sd}"][k]) for sd in SEEDS])
                                    for name, f in keys.items()} for k in sets} for sh in names}
    out["pairs_unique"], out["mean_difference_vs_S3-0"] = {}, {}
    for x in names:
        for k, s in sets.items():
            if x != "S3-0":
                for mode in ("standalone", "routed"):
                    per = [pc.pair_pages(P[(x, sd, k)].argmax(1), P[("S3-0", sd, k)].argmax(1), s, False)
                           if mode == "standalone" else pc.pair_pages(RT[(x, sd, k)], RT[("S3-0", sd, k)], s, True)
                           for sd in SEEDS]
                    out["pairs_unique"][f"{x} vs S3-0, {k}, {mode}"] = pc.unique_over_seeds(per, s)
        per = [pc.pair_pages(P[(x, sd, "gap")].argmax(1), ps3.argmax(1), g, False) for sd in SEEDS]
        out["pairs_unique"][f"{x} vs production S3, gap, standalone"] = pc.unique_over_seeds(per, g)
        per = [pc.pair_pages(RT[(x, sd, "gap")], rt_s3, g, True) for sd in SEEDS]
        out["pairs_unique"][f"{x} vs production S3, gap, routed"] = pc.unique_over_seeds(per, g)
        if x == "S3-0":
            continue
        dd = {}
        for k, s in sets.items():
            yk = s["y"]

            def f_ap(idx, k=k, yk=yk, x=x):
                yy = yk[idx] == SCAM
                return float(np.mean([average_precision_score(yy, P[(x, sd, k)][idx, SCAM])
                                      - average_precision_score(yy, P[("S3-0", sd, k)][idx, SCAM]) for sd in SEEDS]))

            def f_missed(idx, k=k, yk=yk, x=x):
                sc = yk[idx] == SCAM
                return float(np.mean([np.sum(sc & (RT[(x, sd, k)][idx] == "drop"))
                                      - np.sum(sc & (RT[("S3-0", sd, k)][idx] == "drop")) for sd in SEEDS]))

            def f_llm(idx, k=k, x=x):
                return float(np.mean([1000 * (np.mean(RT[(x, sd, k)][idx] == "llm") - np.mean(RT[("S3-0", sd, k)][idx] == "llm"))
                                      for sd in SEEDS]))

            def f_false(idx, k=k, yk=yk, x=x):
                lg = yk[idx] == LEGIT
                return float(np.mean([np.sum(lg & (P[(x, sd, k)][idx].argmax(1) == SCAM))
                                      - np.sum(lg & (P[("S3-0", sd, k)][idx].argmax(1) == SCAM)) for sd in SEEDS]))
            allidx = np.arange(len(yk))
            dd[k] = {"scam_ap": [round(f_ap(allidx), 4), pp_eval.boot(f_ap, s["group"], 500)],
                     "routed_llm_per_1000": [round(f_llm(allidx), 1), pp_eval.boot(f_llm, s["group"])],
                     "routed_scams_missed": [round(f_missed(allidx), 2), pp_eval.boot(f_missed, s["group"])],
                     "standalone_false_scam_on_legit": [round(f_false(allidx), 2), pp_eval.boot(f_false, s["group"])]}
        out["mean_difference_vs_S3-0"][x] = dd

    # Referral trade-off at 5-20% (seed-paired), against S3-0, production S3 and BERT C and D.
    bert = {arm: {k: [np.load(R / f"ft-{pc.run_name(arm, sd)}-test.npy") if k == "october"
                      else pp_eval.gap_proba(pc.run_name(arm, sd), pp_eval.gap_pages(), 4) for sd in SEEDS]
                  for k in sets} for arm in ("C", "D")}
    out["referral_tradeoff"] = {}
    for x in names:
        for k, s in sets.items():
            px = [P[(x, sd, k)] for sd in SEEDS]
            if x != "S3-0":
                out["referral_tradeoff"][f"{x} vs S3-0, {k}"] = pc.tradeoff(px, [P[("S3-0", sd, k)] for sd in SEEDS], s)
            for arm in ("C", "D"):
                out["referral_tradeoff"][f"{x} vs BERT {arm}, {k}"] = pc.tradeoff(px, bert[arm][k], s)
        out["referral_tradeoff"][f"{x} vs production S3, gap"] = pc.tradeoff([P[(x, sd, "gap")] for sd in SEEDS],
                                                                             [ps3] * len(SEEDS), g)
    out["criteria"] = criteria(out, names)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {args.out}")


def low_priority() -> None:
    """Windows: below-normal priority (the worker processes inherit it), so a BERT run keeps the CPU."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def main() -> None:
    low_priority()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    p = sub.add_parser("ppmodel")
    p.add_argument("--subset", choices=("4k", "20k"), required=True)
    r = sub.add_parser("run")
    r.add_argument("--variant", required=True)
    r.add_argument("--protocol", choices=("october", "gap"), required=True)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--jobs", type=int, default=6)
    r.add_argument("--force", action="store_true")
    sub.add_parser("verify")
    sub.add_parser("select")
    e = sub.add_parser("eval")
    e.add_argument("--out", default=str(SUMMARY))
    args = ap.parse_args()
    {"prep": cmd_prep, "ppmodel": cmd_ppmodel, "run": cmd_run, "verify": cmd_verify, "select": cmd_select,
     "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
