"""The model file: a zip with the model in the skops format and a model card. No pickle.

    model.skops   the parts of the model (encoder, text head, trees, the prior model if any)
    card.json     what the model is: pack, training data, thresholds, test results, versions

A pickle can run any code when it loads. The skops format loads only the types that the
loader permits. Trawler permits the scikit-learn and numpy types and exactly the 3 internal
types below; a file with another type does not load. A model from the model store loads only
when its SHA-256 hash is the hash in the store index (trawler.classifier.store).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import skops.io as sio

from .features import FEATURE_VERSION
from .model import FunnelModel

FORMAT = 1
# The internal types of scikit-learn that a fitted model contains and that skops does not
# permit by default. They are part of scikit-learn itself, not code of the model author.
TRUSTED = {
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
}


class ModelFileError(ValueError):
    pass


def _parts(m: FunnelModel) -> dict:
    return {"seed": m.seed, "folds": m.folds, "num_cols": list(m.num_cols), "cat_cols": list(m.cat_cols),
            "encoder": m.encoder, "text": m.text, "trees": m.trees,
            "prior": _parts(m.prior) if m.prior is not None else None}


def _model(d: dict) -> FunnelModel:
    m = FunnelModel(seed=d["seed"], folds=d["folds"], prior=_model(d["prior"]) if d.get("prior") else None)
    m.num_cols, m.cat_cols = list(d["num_cols"]), list(d["cat_cols"])
    m.encoder, m.text, m.trees = d["encoder"], d["text"], d["trees"]
    return m


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(model: FunnelModel, thresholds: dict, card: dict, path: Path) -> str:
    """Write the model file. Return its SHA-256."""
    import sklearn
    card = {**card, "format": FORMAT, "feature_version": FEATURE_VERSION, "sklearn": sklearn.__version__,
            "thresholds": thresholds}
    data = sio.dumps({"model": _parts(model), "thresholds": thresholds})
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.skops", data)
        z.writestr("card.json", json.dumps(card, indent=1, ensure_ascii=False))
    return sha256(path)


def read_card(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("card.json"))


def load(path: Path, expect_sha256: str | None = None) -> dict:
    """{"model", "thresholds", "card"}. Raise ModelFileError if the file is not safe or not usable."""
    path = Path(path)
    if expect_sha256 and sha256(path) != expect_sha256:
        raise ModelFileError(f"{path.name}: the SHA-256 hash is not the hash of the store index")
    try:
        with zipfile.ZipFile(path) as z:
            card = json.loads(z.read("card.json"))
            data = z.read("model.skops")
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        raise ModelFileError(f"{path.name}: not a Trawler model file ({e})") from e
    if card.get("format") != FORMAT:
        raise ModelFileError(f"{path.name}: model format {card.get('format')}, this Trawler reads {FORMAT}")
    if card.get("feature_version") != FEATURE_VERSION:
        raise ModelFileError(f"{path.name}: feature version {card.get('feature_version')}, this Trawler has "
                             f"{FEATURE_VERSION}: train a new model")
    other = set(sio.get_untrusted_types(data=data)) - TRUSTED
    if other:
        raise ModelFileError(f"{path.name}: the file contains types that are not permitted: {sorted(other)}")
    d = sio.loads(data, trusted=sorted(TRUSTED))
    return {"model": _model(d["model"]), "thresholds": d["thresholds"], "card": card}

