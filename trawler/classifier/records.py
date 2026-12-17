"""The training records: one for each labelled page, with its features, text, label and weight."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np

from .. import paths
from ..pack import load as load_pack
from ..stages.filter import Filter
from . import dataset, features, kits
from .features import FEATURE_VERSION
from .model import FunnelModel

OUT = paths.data("classifier")
CACHE = OUT / "features.jsonl.gz"
KIT_CACHE = OUT / "kits.jsonl.gz"


def _read_cache(path: Path, version: int) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec.get("v") == version:
                    cache[rec["uuid"]] = rec
    return cache


def _write_cache(path: Path, recs: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _store_rows(path: Path) -> dict[str, dict]:
    """The training rows of a store of the pipeline (table rows), of this feature version."""
    import sqlite3
    out: dict[str, dict] = {}
    db = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        for uuid, f, text in db.execute("SELECT uuid, features, text FROM rows WHERE feature_version = ?",
                                        (FEATURE_VERSION,)):
            out[uuid] = {"v": FEATURE_VERSION, "uuid": uuid, "f": json.loads(f), "text": text}
    except sqlite3.OperationalError:   # a store of the first version has no rows table
        pass
    db.close()
    return out


def build(dbs: list[Path], pack: str = "hu", rebuild: bool = False, with_kits: bool = False,
          audit: dict | None = None) -> list[dict]:
    """One record for each labelled page: meta data, features and text (and fingerprints).

    The features come from the training row of the store (when the saved page is deleted, the
    row is still there), else from the cache file, else from the saved snapshot. A page of the
    audit sample counts 1 / rate times: it stands for the dropped pages that the LLM did not read.
    """
    audit = audit or {}
    cache = {} if rebuild else _read_cache(CACHE, FEATURE_VERSION)
    for path in dbs:
        cache.update(_store_rows(path))
    kit_cache = ({} if rebuild else _read_cache(KIT_CACHE, kits.KIT_VERSION)) if with_kits else {}
    flt = Filter(load_pack(pack))
    pages = dataset.load(dbs, with_content=False)
    by_name = {path.name: path for path in dbs}
    out, new, new_kits = [], 0, 0
    for p in pages:
        rec = cache.get(p.uuid)
        fields = None
        if rec is None or (with_kits and p.uuid not in kit_cache):
            p.snapshot = dataset.load_snapshot(by_name[p.store], p.uuid)   # only when it is needed
        if rec is None:
            fields = features.page_fields(p.dom, p.hostname)
            rec = {"v": FEATURE_VERSION, "uuid": p.uuid, "f": features.extract(p.site, fields, p.snapshot, flt),
                   "text": features.text_of(p.site, fields)}
            new += 1
        weight = p.weight
        sample = p.site.get("sample") or ""
        if sample.startswith("audit_"):
            rate = audit.get(sample.removeprefix("audit_"), 0.0)
            weight *= min(50.0, 1.0 / rate) if rate > 0 else 1.0
        rec = dict(rec, hostname=p.hostname, label=p.label, raw=p.raw_category, source=p.label_source,
                   confidence=p.site.get("confidence") or "", weight=weight, group=p.group, random=p.random,
                   first_scan=p.site.get("first_scan") or "", sample=sample)
        if with_kits:
            k = kit_cache.get(p.uuid)
            if k is None:  # the snapshot was read above
                fields = fields or features.page_fields(p.dom, p.hostname)
                k = {"v": kits.KIT_VERSION, "uuid": p.uuid,
                     "k": kits.fingerprints(p.snapshot, fields, p.hostname).to_json()}
                kit_cache[p.uuid] = k
                new_kits += 1
            rec["kit"] = kits.Prints.from_json(k["k"])
        p.snapshot = None   # free the saved page
        out.append(rec)
    if new:
        _write_cache(CACHE, [{k: r[k] for k in ("v", "uuid", "f", "text")} for r in out])
    if new_kits:
        _write_cache(KIT_CACHE, [kit_cache[r["uuid"]] for r in out])
    print(f"{len(out)} pages ({new} new feature rows, {new_kits} new fingerprint rows)")
    return out


def arrays(recs: list[dict]):
    rows = [r["f"] for r in recs]
    texts = np.array([r["text"] for r in recs], dtype=object)
    y = np.array([dataset.CLASSES.index(r["label"]) for r in recs])
    w = np.array([r["weight"] for r in recs], dtype=np.float64)
    groups = np.array([r["group"] for r in recs])
    rule = np.array([features.brand_rule(r["f"]) for r in recs])
    rnd = np.array([r["random"] for r in recs])
    return rows, texts, y, w, groups, rule, rnd


def oof_proba(rows, texts, y, w, groups, folds: int, seed: int, prior=None) -> np.ndarray:
    """Cross-validated probabilities: each page gets a score from a model that did not see its group."""
    from sklearn.model_selection import GroupKFold
    proba = np.zeros((len(y), 3))
    for k, (tr, te) in enumerate(GroupKFold(folds, shuffle=True, random_state=seed + 1).split(texts, y, groups)):
        t = time.time()
        m = FunnelModel(seed, prior=prior).fit([rows[i] for i in tr], texts[tr], y[tr], w[tr], groups[tr])
        proba[te] = m.predict_proba([rows[i] for i in te], texts[te])
        print(f"  fold {k + 1}/{folds}: {time.time() - t:.0f} s")
    return proba


def class_metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    for c, name in enumerate(dataset.CLASSES):
        pos = y == c
        if 0 < pos.sum() < len(y):
            out[name] = {"n": int(pos.sum()), "auc": round(roc_auc_score(pos, proba[:, c]), 4),
                         "avg_precision": round(average_precision_score(pos, proba[:, c]), 4)}
    return out


