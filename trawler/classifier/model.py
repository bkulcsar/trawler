"""The funnel model: a text head and gradient-boosted trees (design section 4.11, S3).

Text head   Hashed character 3- to 5-grams (title, description, start of the text), TF-IDF
            weights and a logistic regression. It gives 3 text scores. The trees get the scores
            from cross-validation, so each training page gets a score from a head that did not
            see it. The hashing keeps no vocabulary: the model file contains no text of the
            pages, and the training needs less memory (the Raspberry Pi can train it).
Prior       Optional: a model from the model store. Its 3 scores are 3 more inputs of the trees.
            With few own labels, the new model follows the store model; with more, it learns
            where the store model is wrong. The store model is kept inside the new model.
Trees       scikit-learn HistGradientBoostingClassifier on the features and the scores.

The funnel rules (thresholds from cross-validation, see choose_thresholds):
    p(legit)  >= drop         -> dropped, no LLM (pages without a brand or form sign)
    p(legit)  >= drop_brand   -> dropped, no LLM (pages with a brand or form sign: a stricter limit)
    p(casino) >= casino       -> casino without LLM (pages without a brand or form sign)
    else                      -> LLM
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from .dataset import CLASSES
from .features import CATEGORICAL

LEGIT, CASINO, SCAM = (CLASSES.index(c) for c in ("legit", "casino", "scam"))
NEVER = 1.0 + 1e-9    # a threshold that no probability reaches
TEXT_FEATURES = 2 ** 20


def text_head(seed: int = 1):
    return make_pipeline(
        HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=TEXT_FEATURES, alternate_sign=False,
                          dtype=np.float32),
        TfidfTransformer(sublinear_tf=True),
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=seed))


def text_scores_oof(texts: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray,
                    folds: int = 5, seed: int = 1) -> np.ndarray:
    out = np.zeros((len(texts), len(CLASSES)), dtype=np.float64)
    for tr, te in GroupKFold(folds, shuffle=True, random_state=seed).split(texts, y, groups):
        head = text_head(seed).fit(texts[tr], y[tr], logisticregression__sample_weight=w[tr])
        out[te] = head.predict_proba(texts[te])
    return out


class FunnelModel:
    def __init__(self, seed: int = 1, folds: int = 5, prior: "FunnelModel | None" = None) -> None:
        self.seed = seed
        self.folds = folds
        self.prior = prior
        self.num_cols: list[str] = []
        self.cat_cols = list(CATEGORICAL)

    def _matrix(self, rows: list[dict], text: np.ndarray, texts: np.ndarray) -> np.ndarray:
        num = np.array([[r.get(c, np.nan) for c in self.num_cols] for r in rows], dtype=np.float64)
        cat = self.encoder.transform(np.array([[r.get(c, "") for c in self.cat_cols] for r in rows], dtype=object))
        parts = [num, cat, text]
        if self.prior is not None:
            parts.append(self.prior.predict_proba(rows, texts))
        return np.hstack(parts)

    def fit(self, rows: list[dict], texts: np.ndarray, y: np.ndarray, w: np.ndarray,
            groups: np.ndarray) -> "FunnelModel":
        self.num_cols = sorted(k for k in rows[0] if k not in self.cat_cols)
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                      encoded_missing_value=np.nan, min_frequency=10, max_categories=60)
        self.encoder.fit(np.array([[r.get(c, "") for c in self.cat_cols] for r in rows], dtype=object))
        oof = text_scores_oof(texts, y, w, groups, self.folds, self.seed)
        self.text = text_head(self.seed).fit(texts, y, logisticregression__sample_weight=w)
        X = self._matrix(rows, oof, texts)
        n_num, n_cat = len(self.num_cols), len(self.cat_cols)
        mask = [False] * n_num + [True] * n_cat + [False] * (X.shape[1] - n_num - n_cat)
        self.trees = HistGradientBoostingClassifier(
            categorical_features=mask, class_weight="balanced", max_iter=300, learning_rate=0.06,
            max_leaf_nodes=15, l2_regularization=1.0, random_state=self.seed)
        self.trees.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, rows: list[dict], texts: np.ndarray) -> np.ndarray:
        return self.trees.predict_proba(self._matrix(rows, self.text.predict_proba(texts), texts))

    @property
    def feature_names(self) -> list[str]:
        names = self.num_cols + self.cat_cols + [f"text_{c}" for c in CLASSES]
        return names + ([f"prior_{c}" for c in CLASSES] if self.prior is not None else [])


# --- The funnel ---

def route(proba: np.ndarray, rule: np.ndarray, t: dict) -> np.ndarray:
    """For each page: 'llm', 'drop' or 'casino'. t: the thresholds (drop, drop_brand, casino)."""
    out = np.full(len(proba), "llm", dtype=object)
    free = ~rule
    drop_brand = t.get("drop_brand", NEVER)
    dropped = (free & (proba[:, LEGIT] >= t["drop"])) | (rule & (proba[:, LEGIT] >= drop_brand))
    out[dropped] = "drop"
    out[free & ~dropped & (proba[:, CASINO] >= t["casino"])] = "casino"
    return out


def _above(values: np.ndarray, allowed: int) -> float:
    """A threshold that has at most `allowed` of the values at or above it."""
    v = np.sort(values)[::-1]
    return -np.inf if len(v) <= allowed else float(np.nextafter(v[allowed], np.inf))


def choose_thresholds(proba: np.ndarray, y: np.ndarray, rule: np.ndarray, max_scam_loss: float = 0.02,
                      max_casino_error: float = 0.005, brand_scam_loss: float = 0.0) -> dict:
    """The thresholds from cross-validated probabilities.

    drop        the lowest limit for pages without a sign that loses at most max_scam_loss of
                their scams (and of their casino pages)
    drop_brand  the same for pages with a brand or form sign, with brand_scam_loss (default: no
                scam of the training data may be lost)
    casino      the lowest limit where at most max_casino_error of the casino decisions are wrong
    The probabilities are not rounded: near 1.0 the legit and the scam pages differ only in the
    5th or 6th decimal.
    """
    free = ~rule
    n_scam, n_casino = (y == SCAM).sum(), (y == CASINO).sum()
    drop = max(_above(proba[free & (y == SCAM), LEGIT], int(max_scam_loss * n_scam)),
               _above(proba[free & (y == CASINO), LEGIT], int(max_scam_loss * n_casino)))
    drop = min(max(drop, 0.5), NEVER)
    drop_brand = max(_above(proba[rule & (y == SCAM), LEGIT], int(brand_scam_loss * (rule & (y == SCAM)).sum())),
                     _above(proba[rule & (y == CASINO), LEGIT], 0), drop)
    drop_brand = min(max(drop_brand, 0.5), NEVER)
    casino = NEVER
    cand = free & (proba[:, LEGIT] < drop)
    order = np.argsort(-proba[cand, CASINO])
    wrong = np.cumsum(y[cand][order] != CASINO)
    ok = np.where(wrong <= max_casino_error * np.arange(1, len(order) + 1))[0]
    if len(ok):
        casino = float(proba[cand, CASINO][order][ok[-1]])
    return {"drop": float(drop), "drop_brand": float(drop_brand), "casino": float(max(casino, 0.5))}


def funnel_stats(proba: np.ndarray, y: np.ndarray, rule: np.ndarray, t: dict) -> dict:
    r = route(proba, rule, t)
    n = len(y)

    def share(mask) -> float:
        return round(float(mask.sum()) / max(1, n), 4)

    scams = y == SCAM
    return {
        "pages": n,
        "llm_share": share(r == "llm"),
        "drop_share": share(r == "drop"),
        "brand_dropped": int((rule & (r == "drop")).sum()),
        "casino_share": share(r == "casino"),
        "brand_rule_share": share(rule),
        "scams": int(scams.sum()),
        "scams_lost": int((scams & (r == "drop")).sum()),
        "brand_scams_lost": int((scams & rule & (r == "drop")).sum()),
        "scams_by_rule": int((scams & rule).sum()),
        "casino_pages": int((y == CASINO).sum()),
        "casino_lost": int(((y == CASINO) & (r == "drop")).sum()),
        "casino_auto": int((r == "casino").sum()),
        "casino_auto_wrong": int(((r == "casino") & (y != CASINO)).sum()),
    }
