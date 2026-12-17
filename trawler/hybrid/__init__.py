"""The hybrid classifier of run 14: S3-B4k and BERT C, the mean of their probabilities, and one
referral cutoff.

    p_hybrid = (p_s3 + p_bert) / 2                 class order: legit, casino, scam
    top      = max(p_hybrid)
    top <= cutoff  -> the LLM reads the page ("refer")
    else           -> the local class (argmax) is final

The artifact folder (models/<name>/) has a manifest with the file hashes, the class order, the
cutoff and the input versions. `load()` checks all of them before the models load. A new model
is a new folder: the code does not change.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..classifier.features import FEATURE_VERSION
from .inputs import PLAIN_FORM_VERSION

log = logging.getLogger("trawler")

CLASSES = ("legit", "casino", "scam")
MANIFEST = "manifest.json"
FORMAT = 1


class ArtifactError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(folder: Path, *, country: str | None = None) -> dict:
    path = Path(folder) / MANIFEST
    if not path.is_file():
        raise ArtifactError(f"no {MANIFEST} in {folder}")
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("format") != FORMAT:
        raise ArtifactError(f"{path}: format {m.get('format')}, this Trawler reads {FORMAT}")
    if tuple(m.get("classes", ())) != CLASSES:
        raise ArtifactError(f"{path}: class order {m.get('classes')}, expected {list(CLASSES)}")
    if country is not None and "pack" in m and m["pack"] != country:
        raise ArtifactError(f"{path}: model pack {m['pack']!r} does not match configured country {country!r}")
    if m["s3"].get("feature_version") != FEATURE_VERSION:
        raise ArtifactError(f"{path}: S3 feature version {m['s3'].get('feature_version')}, this Trawler has "
                            f"{FEATURE_VERSION}")
    if m["bert"].get("input_form_version") != PLAIN_FORM_VERSION:
        raise ArtifactError(f"{path}: BERT input form {m['bert'].get('input_form_version')}, this Trawler has "
                            f"{PLAIN_FORM_VERSION}")
    return m


def check_files(folder: Path, m: dict, variant: str = "fp32") -> dict[str, str]:
    """The files that this variant needs, checked against the manifest hashes."""
    folder = Path(folder)
    needed = {"s3": m["s3"]["file"], "tokenizer": m["bert"]["tokenizer"]["file"],
              "bert": m["bert"]["variants"][variant]["file"]}
    hashes = {m["s3"]["file"]: m["s3"]["sha256"], m["bert"]["tokenizer"]["file"]: m["bert"]["tokenizer"]["sha256"],
              m["bert"]["variants"][variant]["file"]: m["bert"]["variants"][variant]["sha256"]}
    for name in needed.values():
        p = folder / name
        if not p.is_file():
            raise ArtifactError(f"missing artifact file {p}")
        got = sha256(p)
        if got != hashes[name]:
            raise ArtifactError(f"{p}: SHA-256 {got[:12]}... is not the manifest hash {hashes[name][:12]}...")
    return {k: str(folder / v) for k, v in needed.items()}


@dataclass
class HybridResult:
    p_s3: list[float]
    p_bert: list[float]
    p_hybrid: list[float]
    top: float
    local_class: str           # argmax of p_hybrid
    route: str                 # "local" or "llm"
    reason: str
    ms_s3: float = 0.0
    ms_bert: float = 0.0


@dataclass
class Hybrid:
    folder: Path
    manifest: dict
    s3: object
    bert: object
    variant: str = "fp32"
    load_seconds: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.manifest["name"]

    @property
    def cutoff(self) -> float:
        return float(self.manifest["routing"]["cutoff"])

    def decide(self, p_s3: np.ndarray, p_bert: np.ndarray) -> HybridResult:
        p = (np.asarray(p_s3, dtype=np.float64) + np.asarray(p_bert, dtype=np.float64)) / 2
        top = float(p.max())
        local = CLASSES[int(p.argmax())]
        if top <= self.cutoff:
            route = "llm"
            reason = f"uncertain: top probability {top:.5f} <= cutoff {self.cutoff:.5f}"
        else:
            route = "local"
            reason = f"confident: p({local}) {top:.5f} > cutoff {self.cutoff:.5f}"
        return HybridResult([float(x) for x in p_s3], [float(x) for x in p_bert], [float(x) for x in p], top,
                            local, route, reason)

    def classify(self, features: dict, text: str, plain: str) -> HybridResult:
        t0 = time.perf_counter()
        p_s3 = self.s3.predict([features], [text])[0]
        t1 = time.perf_counter()
        p_bert = self.bert.predict_one(plain)
        t2 = time.perf_counter()
        r = self.decide(p_s3, p_bert)
        r.ms_s3, r.ms_bert = round(1000 * (t1 - t0), 1), round(1000 * (t2 - t1), 1)
        return r

    def info(self) -> dict:
        m = self.manifest
        return {"name": m["name"], "created": m.get("created"), "variant": self.variant, "cutoff": self.cutoff,
                "s3": {k: m["s3"].get(k) for k in ("variant", "seed", "sha256")},
                "bert": {"checkpoint": m["bert"].get("checkpoint"), "seed": m["bert"].get("seed"),
                         "sha256": m["bert"]["variants"][self.variant]["sha256"]},
                "load_seconds": self.load_seconds}


def load(folder: str | Path, variant: str = "fp32", threads: int = 2, *, country: str | None = None) -> Hybrid:
    """Check the artifacts, then load both models. Raise ArtifactError if anything is wrong."""
    from .bert import BertModel
    from .s3 import S3Model
    folder = Path(folder)
    m = read_manifest(folder, country=country)
    if variant not in m["bert"]["variants"]:
        raise ArtifactError(f"{folder}: no BERT variant {variant!r} (have {sorted(m['bert']['variants'])})")
    t0 = time.monotonic()
    files = check_files(folder, m, variant)
    t1 = time.monotonic()
    try:
        s3 = S3Model.load(files["s3"])
    except Exception as e:
        raise ArtifactError(f"the S3 model does not load: {e}") from e
    t2 = time.monotonic()
    try:
        bert = BertModel(files["bert"], files["tokenizer"], threads=threads,
                         max_length=int(m["bert"]["tokenizer"].get("max_length", 512)))
    except Exception as e:
        raise ArtifactError(f"the BERT model does not load: {e}") from e
    t3 = time.monotonic()
    h = Hybrid(folder, m, s3, bert, variant,
               {"hash_check": round(t1 - t0, 2), "s3": round(t2 - t1, 2), "bert": round(t3 - t2, 2)})
    log.info("hybrid %s (%s) loaded: %s", m["name"], variant, h.load_seconds)
    return h


def self_test(h: Hybrid, tolerance: float = 1e-4) -> dict:
    """Run the golden inputs of the artifact folder (synthetic pages) and compare the results
    with the values recorded on the build machine. A different CPU may differ a little."""
    path = h.folder / h.manifest.get("golden", "golden.json")
    if not path.is_file():
        return {"ok": False, "checked": 0, "note": "no golden file"}
    golden = json.loads(path.read_text(encoding="utf-8"))
    pages = golden.get("pages")
    if not pages:
        return {"ok": False, "checked": 0, "note": "no golden pages"}
    worst, routes_differ = 0.0, 0
    for g in pages:
        r = h.classify(g["features"], g["text"], g["plain"])
        exp = g["expected"][h.variant]
        worst = max(worst, float(np.abs(np.array(r.p_hybrid) - np.array(exp["p_hybrid"])).max()))
        routes_differ += r.route != exp["route"]
    return {"ok": worst <= tolerance and routes_differ == 0, "checked": len(pages),
            "max_abs_diff": worst, "routes_differ": routes_differ}
