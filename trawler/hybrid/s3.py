"""The S3-B4k model at run time: a character n-gram text head and gradient-boosted trees.

The fitted parts come from one skops file (no pickle). Only the scikit-learn types that a fitted
model of this recipe contains may load (TRUSTED). The text hasher has no state, so its settings
are in the code; the manifest records them, and the loader refuses other settings.
"""

from __future__ import annotations

import numpy as np

from ..classifier.features import CATEGORICAL

TRUSTED = (
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
)
HASHER = {"analyzer": "char_wb", "ngram_range": [3, 5], "n_features": 2 ** 20, "alternate_sign": False,
          "dtype": "float32"}


def hasher():
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 20, alternate_sign=False,
                             dtype=np.float32)


class S3Model:
    """predict(feature rows, texts) -> (n, 3) probabilities in the class order legit, casino, scam."""

    def __init__(self, parts: dict) -> None:
        self.tfidf, self.lr = parts["tfidf"], parts["lr"]
        self.encoder, self.trees = parts["encoder"], parts["trees"]
        self.num_cols, self.cat_cols = list(parts["num_cols"]), list(parts["cat_cols"])
        if tuple(self.cat_cols) != tuple(CATEGORICAL):
            raise ValueError("the S3 model has other categorical features than this Trawler version")
        self.hasher = hasher()

    @classmethod
    def load(cls, path) -> "S3Model":
        import skops.io as sio
        data = open(path, "rb").read()
        other = set(sio.get_untrusted_types(data=data)) - set(TRUSTED)
        if other:
            raise ValueError(f"{path}: the file contains types that are not permitted: {sorted(other)}")
        return cls(sio.loads(data, trusted=list(TRUSTED)))

    def parts(self) -> dict:
        return {"tfidf": self.tfidf, "lr": self.lr, "encoder": self.encoder, "trees": self.trees,
                "num_cols": self.num_cols, "cat_cols": self.cat_cols}

    def matrix(self, rows: list[dict], texts: list[str]) -> np.ndarray:
        text = self.lr.predict_proba(self.tfidf.transform(self.hasher.transform(texts)))
        num = np.array([[r.get(c, np.nan) for c in self.num_cols] for r in rows], dtype=np.float64)
        cat = self.encoder.transform(np.array([[r.get(c, "") for c in self.cat_cols] for r in rows], dtype=object))
        return np.hstack([num, cat, text])

    def predict(self, rows: list[dict], texts: list[str]) -> np.ndarray:
        return self.trees.predict_proba(self.matrix(rows, texts))
