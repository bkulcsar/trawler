"""S3 ablations (Phase 1): the text length of S3, and S3 with frozen BERT embeddings.

The same model as S3 (trawler.classifier.model.FunnelModel: gradient-boosted trees over the
numeric and categorical features plus the 3 out-of-fold scores of a character n-gram text model),
with these parts changed:

    text length     title + description + the first N characters of the visible page text,
                    N = 1,500 (S3 now), 3,000, 6,000 or "full" (cut at FULL characters). All the
                    lengths come from the same page reader (fulltext.py), so only the length differs.
    embeddings      frozen mmBERT-base embeddings (embed.py, the "plain" input, 512 tokens):
                    "emb"  a logistic regression on the embeddings gives 3 out-of-fold scores, as
                           the text model does;
                    "pca"  32 principal components of the embeddings as tree features.

Every part that learns (TF-IDF weights, scaling, PCA, the C of the embedding model, the heads, the
trees) is fitted inside the training part of each fold. The thresholds come from the out-of-fold
scores of the time-train pages (the S3 inner folds), as for live S3.

    research/.venv/Scripts/python research/bert/s3_ablation.py heads --jobs 3
    research/.venv/Scripts/python research/bert/s3_ablation.py eval
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import phase1  # noqa: E402
from common import DATA  # noqa: E402
from export import DBS  # noqa: E402
from trawler.classifier.features import CATEGORICAL  # noqa: E402
from trawler.classifier.model import TEXT_FEATURES, choose_thresholds  # noqa: E402
from trawler.classifier.records import arrays, build  # noqa: E402

OUT = DATA / "s3abl"
FULL = 20000
LENGTHS = {"1500": 1500, "3000": 3000, "6000": 6000, "full": FULL}
EMB = DATA / "emb" / "mmbert-base-plain-512.npy"


def outer_sets(tr: np.ndarray, te: np.ndarray, y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training part, scored part): the 5 S3 inner folds of the time-train pages, then the time test."""
    sets = [(tr[a], tr[b]) for a, b in GroupKFold(5, shuffle=True, random_state=2).split(tr, y[tr], groups[tr])]
    return sets + [(tr, te)]


def texts(n: int) -> list[str]:
    full = {}
    with gzip.open(DATA / "fulltext.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            full[r["uuid"]] = r["text"]
    out = []
    with gzip.open(DATA / "dataset.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            r = json.loads(line)
            head = r["plain"].split("\n---\n", 1)[0].split("\n")
            desc = head[2].removeprefix("description: ")
            out.append("\n".join([head[1].removeprefix("title: "), "" if desc == "none" else desc, full[r["uuid"]][:n]]))
    return out


def text_head():
    return make_pipeline(TfidfTransformer(sublinear_tf=True),
                         LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=1))


def emb_head(X, y, w, groups):
    """Scaling + logistic regression; C chosen by grouped 3-fold log loss inside the training part."""
    best, best_c = np.inf, 0.1
    for c in (0.01, 0.1, 1.0):
        p = np.zeros((len(y), 3))
        for a, b in GroupKFold(3, shuffle=True, random_state=1).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
            m.fit(X[a], y[a], logisticregression__sample_weight=w[a])
            p[b] = m.predict_proba(X[b])
        loss = log_loss(y, p, sample_weight=w)
        if loss < best:
            best, best_c = loss, c
    return make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=3000, class_weight="balanced"))


def fit_head(kind: str, X, y, w, groups, T: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The S3 stacking inside one training part T: out-of-fold scores on T (GroupKFold 5, seed 1,
    as text_scores_oof) and the scores of a head fitted on all of T for the scored part H."""
    def make(idx):
        return text_head() if kind == "text" else emb_head(X[idx], y[idx], w[idx], groups[idx])

    oof = np.zeros((len(T), 3))
    for a, b in GroupKFold(5, shuffle=True, random_state=1).split(T, y[T], groups[T]):
        m = make(T[a])
        m.fit(X[T[a]], y[T[a]], **{m.steps[-1][0] + "__sample_weight": w[T[a]]})
        oof[b] = m.predict_proba(X[T[b]])
    m = make(T)
    m.fit(X[T], y[T], **{m.steps[-1][0] + "__sample_weight": w[T]})
    return oof, m.predict_proba(X[H])


def heads(jobs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recs = build(DBS)
    _, _, y, w, groups, _, _ = arrays(recs)
    d = phase1.Data()
    assert np.array_equal(y, d.y)
    sets = outer_sets(d.tr, d.te, y, groups)
    todo = [("emb", np.load(EMB))] + [(f"text{n}", None) for n in LENGTHS]
    for name, X in todo:
        path = OUT / f"head-{name}.npz"
        if path.exists():
            continue
        t0 = time.time()
        if X is None:
            hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=TEXT_FEATURES,
                                   alternate_sign=False, dtype=np.float32)
            X = hv.transform(texts(LENGTHS[name[4:]]))
        kind = "text" if name.startswith("text") else "emb"
        res = Parallel(n_jobs=jobs)(delayed(fit_head)(kind, X, y, w, groups, T, H) for T, H in sets)
        np.savez(path, **{f"oof{k}": o for k, (o, _) in enumerate(res)}, **{f"pred{k}": p for k, (_, p) in enumerate(res)})
        print(f"head {name}: {time.time() - t0:.0f} s", flush=True)


def trees(rows, y, w, T, H, blocks_T: list[np.ndarray], blocks_H: list[np.ndarray], use_num: bool) -> np.ndarray:
    """The S3 trees on the chosen blocks (numeric + categorical features if use_num)."""
    cat_cols = list(CATEGORICAL)
    num_cols = sorted(k for k in rows[0] if k not in cat_cols)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
                         min_frequency=10, max_categories=60)
    cat = np.array([[r.get(c, "") for c in cat_cols] for r in rows], dtype=object)
    num = np.array([[r.get(c, np.nan) for c in num_cols] for r in rows], dtype=np.float64)
    enc.fit(cat[T])
    parts_T, parts_H, mask = [], [], []
    if use_num:
        parts_T += [num[T], enc.transform(cat[T])]
        parts_H += [num[H], enc.transform(cat[H])]
        mask += [False] * len(num_cols) + [True] * len(cat_cols)
    for bt, bh in zip(blocks_T, blocks_H):
        parts_T.append(bt)
        parts_H.append(bh)
        mask += [False] * bt.shape[1]
    m = HistGradientBoostingClassifier(categorical_features=mask if any(mask) else None, class_weight="balanced",
                                       max_iter=300, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=1)
    m.fit(np.hstack(parts_T), y[T], sample_weight=w[T])
    return m.predict_proba(np.hstack(parts_H))


def evaluate() -> None:
    recs = build(DBS)
    rows, _, y, w, groups, _, _ = arrays(recs)
    d = phase1.Data()
    sets = outer_sets(d.tr, d.te, y, groups)
    hd = {p.stem[5:]: np.load(p) for p in OUT.glob("head-*.npz")}
    emb = np.load(EMB)

    def pca_blocks(T, H):
        m = make_pipeline(StandardScaler(), PCA(32, random_state=1)).fit(emb[T])
        return m.transform(emb[T]), m.transform(emb[H])

    variants = {f"S3 text {n}": ([f"text{n}"], True, False) for n in LENGTHS}
    variants |= {"S3 without text": ([], True, False),
                 "S3 1500 + emb": (["text1500", "emb"], True, False),
                 "S3 full + emb": (["textfull", "emb"], True, False),
                 "S3 without text + emb": (["emb"], True, False),
                 "S3 1500 + PCA32": (["text1500"], True, True),
                 "S3 1500 + emb, no numeric features": (["text1500", "emb"], False, False)}
    out, cands, saved = {}, {}, {}
    for name, (blocks, use_num, pca) in variants.items():
        p = np.zeros((len(y), 3))
        for k, (T, H) in enumerate(sets):
            bT = [hd[b][f"oof{k}"] for b in blocks]
            bH = [hd[b][f"pred{k}"] for b in blocks]
            if pca:
                a, b = pca_blocks(T, H)
                bT.append(a)
                bH.append(b)
            p[H] = trees(rows, y, w, T, H, bT, bH, use_num)
        t = choose_thresholds(p[d.tr], y[d.tr], d.rule[d.tr])
        out[name] = phase1.describe(d, name, p, t)
        cands[name] = (p, t)
        saved[name] = p
    for name in ("text1500", "textfull", "emb"):   # the heads alone (no trees)
        p = np.zeros((len(y), 3))
        for k, (_, H) in enumerate(sets):
            p[H] = hd[name][f"pred{k}"]
        t = choose_thresholds(p[d.tr], y[d.tr], d.rule[d.tr])
        out[f"head {name} alone"] = phase1.describe(d, f"head {name} alone", p, t)
        saved[f"head {name} alone"] = p
    np.savez(OUT / "probs.npz", **saved)
    t3 = choose_thresholds(d.s3[d.tr], y[d.tr], d.rule[d.tr])
    cands["S3 reference"] = (d.s3, t3)
    out["S3 reference"] = phase1.describe(d, "S3 reference", d.s3, t3)
    pairs = [(n, "S3 text 1500") for n in cands if n not in ("S3 text 1500", "S3 reference")] + [("S3 text 1500", "S3 reference")]
    out["bootstrap"] = phase1.paired_boot(d, cands, pairs)
    for k, v in out["bootstrap"]["paired"].items():
        print(f"  {k}: {v}")
    (DATA / "results" / "phase1-s3-ablation.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("heads", "eval"))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    heads(args.jobs) if args.cmd == "heads" else evaluate()


if __name__ == "__main__":
    main()
