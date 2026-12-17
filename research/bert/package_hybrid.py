"""Build and verify the artifacts of the frozen run 14 hybrid for the application.

The application (trawler/hybrid) loads one artifact folder: the S3-B4k model (skops), the BERT C
model (ONNX), the tokenizer, a manifest with hashes and the routing cutoff, and golden inputs for a
self-test on the target machine. This script makes the folder from the frozen research artifacts
(HOLDOUT-PROTOCOL.md, summary/holdout-freeze.json) and checks that the application code gives
the frozen predictions on development data. It reads no holdout page.

Steps (each writes into the folder; `all` runs them in order):
  s3        refit S3-B4k seed 1 (gap protocol: all 8,093 October-store pages, one thread), check
            that the run-time code (trawler.hybrid.s3) gives the stored gap scores, save s3.skops
  export    export BERT C seed 3 to ONNX (fp32) and copy the tokenizer
  quantize  a dynamic INT8 copy of the ONNX model (evaluated, not the default)
  verify    tokenizer ids (tokenizers vs transformers) and ONNX probabilities on the 1,120
            validation pages and the 3,204 gap pages against the stored PyTorch probabilities;
            hybrid routing at the frozen cutoff for fp32 and INT8
  golden    synthetic pages with their expected results (for the self-test on the Pi)
  manifest  manifest.json with hashes, versions, classes and the frozen cutoff

Output: data/models/hybrid-hu-2026-12/ (not in git) and research/bert/summary/hybrid-package.json.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/package_hybrid.py all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pp_compare as pc  # noqa: E402
import pp_eval  # noqa: E402
import s3_pp  # noqa: E402
from common import DATA, load  # noqa: E402

NAME = "hybrid-hu-2026-12"
OUT = Path("data/models") / NAME
SUMMARY = Path(__file__).parent / "summary" / "hybrid-package.json"
FREEZE = Path(__file__).parent / "summary" / "holdout-freeze.json"
R = DATA / "results"
S3V, S3_SEED, C_SEED = "S3-B4k-l0.25", 1, 3
CKPT = DATA / "ckpt" / pc.run_name("C", C_SEED)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def summary() -> dict:
    return json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}


def save_summary(key: str, value) -> None:
    s = summary()
    s[key] = value
    SUMMARY.write_text(json.dumps(s, indent=1, default=float))


# ---------------------------------------------------------------- S3-B4k

def fit_s3() -> tuple[dict, np.ndarray, np.ndarray]:
    """s3_pp.fit_predict(T, H) for the gap protocol, but it returns the fitted parts."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import OrdinalEncoder
    from threadpoolctl import threadpool_limits
    from trawler.classifier.features import CATEGORICAL
    d = s3_pp.prep()
    spec = s3_pp.variant_spec(S3V)
    e = d[f"ext_{spec['ext']}"]
    ext = (e["Xh"], e["y"], spec["mode"], spec["lam"])
    n = d["n_oct"]
    T, H = np.arange(n), n + np.arange(len(d["y"]) - n)
    rows = d["rows"]
    cat_cols = list(CATEGORICAL)
    num_cols = sorted(k for k in rows[0] if k not in cat_cols)
    num = np.array([[r.get(c, np.nan) for c in num_cols] for r in rows], dtype=np.float64)
    cat = np.array([[r.get(c, "") for c in cat_cols] for r in rows], dtype=object)
    Xh, y, w, groups, seed = d["Xh"], d["y"], d["w"], d["groups"], S3_SEED
    from sklearn.model_selection import GroupKFold
    with threadpool_limits(1):
        oof = np.zeros((len(T), 3))
        for a, b in GroupKFold(5, shuffle=True, random_state=seed).split(T, y[T], groups[T]):
            tf, lr = s3_pp.head_fit(Xh[T[a]], y[T[a]], w[T[a]], ext, seed)
            oof[b] = lr.predict_proba(tf.transform(Xh[T[b]]))
        tf, lr = s3_pp.head_fit(Xh[T], y[T], w[T], ext, seed)
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan,
                             min_frequency=10, max_categories=60).fit(cat[T])
        XT = np.hstack([num[T], enc.transform(cat[T]), oof])
        mask = [False] * num.shape[1] + [True] * cat.shape[1] + [False] * 3
        trees = HistGradientBoostingClassifier(categorical_features=mask, class_weight="balanced", max_iter=300,
                                               learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                                               random_state=seed)
        trees.fit(XT, y[T], sample_weight=w[T])
    parts = {"tfidf": tf, "lr": lr, "encoder": enc, "trees": trees, "num_cols": num_cols, "cat_cols": cat_cols}
    return parts, H, d


def cmd_s3(_a) -> None:
    import skops.io as sio
    from trawler.hybrid.s3 import S3Model, TRUSTED
    t0 = time.time()
    parts, H, d = fit_s3()
    fit_min = (time.time() - t0) / 60
    stored = s3_pp.load_run(S3V, "gap", S3_SEED)["p"]
    # The run-time code, from the raw feature rows and texts (not the research matrices).
    model = S3Model(parts)
    rows = [d["rows"][i] for i in H]
    texts = [d["texts"][i] for i in H]
    with __import__("threadpoolctl").threadpool_limits(1):
        p = model.predict(rows, texts)
    diff = float(np.abs(p - stored).max())
    freeze = json.loads(FREEZE.read_text())
    frozen_hash = freeze["s3_b4k"]["gap_scores_sha256"]
    got_hash = hashlib.sha256(np.ascontiguousarray(stored, dtype=np.float64).tobytes()).hexdigest()
    assert got_hash == frozen_hash, "the stored gap scores are not the frozen ones"
    OUT.mkdir(parents=True, exist_ok=True)
    data = sio.dumps(model.parts())
    assert set(sio.get_untrusted_types(data=data)) <= set(TRUSTED), sio.get_untrusted_types(data=data)
    (OUT / "s3.skops").write_bytes(data)
    # Reload from the file, as the application does.
    p2 = S3Model.load(OUT / "s3.skops").predict(rows, texts)
    diff2 = float(np.abs(p2 - stored).max())
    res = {"refit_minutes": round(fit_min, 1), "gap_pages": len(H),
           "runtime_vs_frozen_max_abs_diff": diff, "reloaded_vs_frozen_max_abs_diff": diff2,
           "frozen_gap_scores_sha256": frozen_hash, "file_mb": round((OUT / "s3.skops").stat().st_size / 1e6, 1)}
    print(res)
    if max(diff, diff2) > 1e-9:
        sys.exit("S3-B4k: the run-time code does not reproduce the frozen gap scores")
    save_summary("s3", res)


# ---------------------------------------------------------------- BERT C: ONNX

def cmd_export(_a) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)
    m = AutoModelForSequenceClassification.from_pretrained(CKPT, dtype=torch.float32, attn_implementation="eager").eval()
    enc = tok(["url: example.hu/\ntitle: example\n---\ntext " * 40], return_tensors="pt", truncation=True, max_length=512)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "bert-c-s3.onnx"
    t0 = time.time()
    torch.onnx.export(m, (enc["input_ids"], enc["attention_mask"]), str(out), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], opset_version=18, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"},
                                    "logits": {0: "batch"}})
    shutil.copy(CKPT / "tokenizer.json", OUT / "tokenizer.json")
    res = {"export_seconds": round(time.time() - t0, 1), "opset": 18, "attention": "eager",
           "file_mb": round(out.stat().st_size / 1e6, 1), "torch": torch.__version__,
           "transformers": __import__("transformers").__version__}
    print(res)
    save_summary("export", res)


def cmd_quantize(_a) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    src, dst = OUT / "bert-c-s3.onnx", OUT / "bert-c-s3-int8.onnx"
    t0 = time.time()
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=False, reduce_range=False)
    res = {"seconds": round(time.time() - t0, 1), "file_mb": round(dst.stat().st_size / 1e6, 1),
           "method": "onnxruntime.quantization.quantize_dynamic, QInt8 weights, per tensor"}
    print(res)
    save_summary("quantize", res)


def eval_texts() -> tuple[list[str], np.ndarray, dict]:
    """The validation pages of C3 and the gap pages, with the stored PyTorch probabilities."""
    rows = load()
    run = pc.run_name("C", C_SEED)
    vi = np.load(R / f"ft-{run}-val-index.npy")
    gap = pp_eval.gap_pages()
    texts = [rows[i]["plain"] for i in vi] + [g["plain"] for g in gap]
    stored = np.vstack([np.load(R / f"ft-{run}-val.npy"), np.load(R / f"pp-gap-{run}.npy")])
    return texts, stored, {"validation": len(vi), "gap": len(gap)}


def cmd_verify(a) -> None:
    from transformers import AutoTokenizer
    from trawler.hybrid.bert import BertModel
    texts, stored, n = eval_texts()
    nv = n["validation"]
    # 1. Tokenizer: the tokenizers library (run time) against transformers (training).
    ref = AutoTokenizer.from_pretrained(CKPT)(texts, truncation=True, max_length=512)["input_ids"]
    bm = BertModel(OUT / "bert-c-s3.onnx", OUT / "tokenizer.json", threads=a.threads)
    tok_diff = sum(bm.encode(t) != r for t, r in zip(texts, ref))
    print(f"tokenizer: {tok_diff} of {len(texts)} texts differ", flush=True)
    res = {"pages": n, "tokenizer_texts_differ": tok_diff}
    # 2. Probabilities of each variant, one page at a time (as the application).
    freeze = json.loads(FREEZE.read_text())
    cutoff = freeze["referral_cutoffs_top_probability"]["Pair"]["10%"]
    s3_gap = s3_pp.load_run(S3V, "gap", S3_SEED)["p"]
    sets = pc.eval_sets()
    y_gap = sets["gap"]["y"]
    for variant, file in (("fp32", "bert-c-s3.onnx"), ("int8", "bert-c-s3-int8.onnx")):
        if not (OUT / file).exists():
            continue
        model = bm if variant == "fp32" else BertModel(OUT / file, OUT / "tokenizer.json", threads=a.threads)
        t0 = time.time()
        p = np.zeros((len(texts), 3))
        for i, t in enumerate(texts):
            p[i] = model.predict_one(t)
            if i % 500 == 0:
                print(f"  {variant}: {i}/{len(texts)} ({time.time() - t0:.0f} s)", flush=True)
        sec = (time.time() - t0) / len(texts)
        np.save(R / f"hybrid-{variant}-probs.npy", p)
        d = np.abs(p - stored)
        pair_ref = (stored[nv:] + s3_gap) / 2
        pair_new = (p[nv:] + s3_gap) / 2
        ref_llm, new_llm = pair_ref.max(1) <= cutoff, pair_new.max(1) <= cutoff
        ref_cls = np.where(ref_llm, -1, pair_ref.argmax(1))
        new_cls = np.where(new_llm, -1, pair_new.argmax(1))
        scam = y_gap == 2
        missed = lambda llm, pr: int((scam & ~llm & (pr.argmax(1) != 2)).sum())  # noqa: E731
        res[variant] = {
            "seconds_per_page_dev_box": round(sec, 3), "threads": a.threads,
            "max_abs_diff_validation": float(d[:nv].max()), "max_abs_diff_gap": float(d[nv:].max()),
            "mean_abs_diff": float(d.mean()),
            "argmax_changes_bert_alone": int((p.argmax(1) != stored.argmax(1)).sum()),
            "gap_pair_route_changes": int((ref_cls != new_cls).sum()),
            "gap_pair_llm_share": [round(float(ref_llm.mean()), 4), round(float(new_llm.mean()), 4)],
            "gap_pair_missed_scams": [missed(ref_llm, pair_ref), missed(new_llm, pair_new)]}
        print(variant, res[variant], flush=True)
    save_summary("verify", res)


# ---------------------------------------------------------------- golden pages and manifest

SYNTHETIC = [
    {"hostname": "bolt-example.hu", "url": "https://bolt-example.hu/", "title": "Kerti bútor webáruház",
     "html": "<html><head><meta name=description content='Kerti bútorok raktárról'></head><body><h1>Kerti bútor"
             "</h1><p>Szállítás 3 napon belül. Kapcsolat: info@bolt-example.hu</p><a href='/aszf'>ÁSZF</a></body></html>"},
    {"hostname": "secure-login-example.top", "url": "https://secure-login-example.top/belepes", "title": "Bejelentkezés",
     "html": "<html><body><form action='https://collect.example.net/p'><input name=user><input type=password name=pass>"
             "<button>Belépés</button></form><p>Fiókja felfüggesztésre került, azonnal lépjen be.</p></body></html>"},
    {"hostname": "nyerj-example.xyz", "url": "https://nyerj-example.xyz/", "title": "Online kaszinó bónusz",
     "html": "<html><body><h1>Kaszinó</h1><p>Ingyenes pörgetések, élő kaszinó, sportfogadás, befizetés kártyával."
             "</p></body></html>"},
    {"hostname": "parked-example.com", "url": "https://parked-example.com/", "title": "parked-example.com",
     "html": "<html><body><p>This domain is for sale.</p></body></html>"},
    {"hostname": "csomag-example.online", "url": "https://csomag-example.online/fizetes", "title": "Csomagküldés díja",
     "html": "<html><body><p>A csomagja vámkezelésre vár. Fizessen 990 Ft-ot.</p><form><input name=cardnumber>"
             "<input name=cvv><input name=expiry></form></body></html>"},
]


def synthetic_inputs() -> list[dict]:
    from trawler.classifier import features
    from trawler.hybrid.inputs import plain_text
    from trawler.pack import load as load_pack
    from trawler.snapshot import Snapshot
    from trawler.stages.filter import Filter
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    out = []
    for s in SYNTHETIC:
        site = {"hostname": s["hostname"], "url": s["url"], "title": s["title"], "language": "hu",
                "registered_domain": s["hostname"], "apex_age_days": "3", "tls_issuer": "R11", "country": "DE"}
        snap = Snapshot(ref="golden", html=s["html"], url=s["url"], domain=s["hostname"], title=s["title"],
                        language="hu", status=200, apex_age_days=3.0, domain_age_days=3.0, tls_issuer="R11")
        fields = features.page_fields(s["html"], s["hostname"])
        f = features.extract(site, fields, snap, flt)
        out.append({"hostname": s["hostname"], "features": f, "text": features.text_of(site, fields),
                    "plain": plain_text(site, fields, f, flt, brands)})
    return out


def cmd_golden(a) -> None:
    from trawler.hybrid import CLASSES, Hybrid
    from trawler.hybrid.bert import BertModel
    from trawler.hybrid.s3 import S3Model
    freeze = json.loads(FREEZE.read_text())
    cutoff = freeze["referral_cutoffs_top_probability"]["Pair"]["10%"]
    pages = synthetic_inputs()
    s3 = S3Model.load(OUT / "s3.skops")
    for variant, file in (("fp32", "bert-c-s3.onnx"), ("int8", "bert-c-s3-int8.onnx")):
        if not (OUT / file).exists():
            continue
        h = Hybrid(OUT, {"routing": {"cutoff": cutoff}}, s3, BertModel(OUT / file, OUT / "tokenizer.json", a.threads))
        for g in pages:
            r = h.classify(g["features"], g["text"], g["plain"])
            g.setdefault("expected", {})[variant] = {"p_s3": r.p_s3, "p_bert": r.p_bert, "p_hybrid": r.p_hybrid,
                                                     "route": r.route, "local_class": r.local_class}
    # JSON has no NaN: missing numeric features are written as null and read back as NaN.
    for g in pages:
        g["features"] = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in g["features"].items()}
    (OUT / "golden.json").write_text(json.dumps({"classes": list(CLASSES), "pages": pages}, indent=1,
                                                ensure_ascii=False), encoding="utf-8")
    for g in pages:
        print(g["hostname"], {k: (v["route"], v["local_class"], [round(x, 4) for x in v["p_hybrid"]])
                              for k, v in g["expected"].items()})


def cmd_manifest(_a) -> None:
    import onnxruntime
    import sklearn
    import skops
    import tokenizers
    from trawler.classifier.features import FEATURE_VERSION, TEXT_CHARS
    from trawler.hybrid import CLASSES, FORMAT
    from trawler.hybrid.inputs import PLAIN_FORM_VERSION
    from trawler.hybrid.s3 import HASHER
    freeze = json.loads(FREEZE.read_text())
    s = summary()
    variants = {"fp32": {"file": "bert-c-s3.onnx", "sha256": sha256(OUT / "bert-c-s3.onnx"),
                         "verified": s.get("verify", {}).get("fp32")}}
    if (OUT / "bert-c-s3-int8.onnx").exists():
        variants["int8"] = {"file": "bert-c-s3-int8.onnx", "sha256": sha256(OUT / "bert-c-s3-int8.onnx"),
                            "verified": s.get("verify", {}).get("int8"), "note": "evaluated; not the default"}
    m = {
        "format": FORMAT, "name": NAME, "pack": "hu",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "Run 14 frozen hybrid: mean of S3-B4k (seed 1) and mmBERT-base C (seed 3); "
                       "refer to the LLM when the top probability is at or below the cutoff.",
        "classes": list(CLASSES),
        "s3": {"file": "s3.skops", "sha256": sha256(OUT / "s3.skops"), "variant": S3V, "seed": S3_SEED,
               "protocol": "gap (trained on the 8,093 October-store pages before 2026-11-23)",
               "feature_version": FEATURE_VERSION, "text_chars": TEXT_CHARS, "hasher": HASHER,
               "frozen_gap_scores_sha256": freeze["s3_b4k"]["gap_scores_sha256"]},
        "bert": {"checkpoint": CKPT.name, "seed": C_SEED, "model": "mmBERT-base (ModernBERT), 3 classes",
                 "checkpoint_safetensors_sha256": freeze["bert_c"]["model_safetensors_sha256"],
                 "input_form_version": PLAIN_FORM_VERSION, "variants": variants,
                 "tokenizer": {"file": "tokenizer.json", "sha256": sha256(OUT / "tokenizer.json"), "max_length": 512,
                               "truncation": "right", "padding": "none (one page per pass)"}},
        "combine": "arithmetic mean of the class probabilities",
        "routing": {"rule": "refer to the LLM if max(p_hybrid) <= cutoff, else argmax(p_hybrid) is final",
                    "cutoff": freeze["referral_cutoffs_top_probability"]["Pair"]["10%"],
                    "chosen_on": "10% of the 1,120 BERT C validation pages (S3-B4k out-of-fold scores)",
                    "source": "research/bert/summary/holdout-freeze.json", "frozen_at_commit": freeze["frozen_at_commit"]},
        "golden": "golden.json",
        "runtime": {"scikit-learn": sklearn.__version__, "skops": skops.__version__, "numpy": np.__version__,
                    "onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__},
        "verification": {k: s.get(k) for k in ("s3", "verify")},
    }
    (OUT / "manifest.json").write_text(json.dumps(m, indent=1, default=float), encoding="utf-8")
    save_summary("manifest", {k: m[k] for k in ("name", "classes", "routing", "runtime")} |
                 {"sha256": {"s3": m["s3"]["sha256"], **{f"bert_{k}": v["sha256"] for k, v in variants.items()},
                             "tokenizer": m["bert"]["tokenizer"]["sha256"]}})
    print(json.dumps({k: m[k] for k in ("name", "routing", "runtime")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("s3", "export", "quantize", "verify", "golden", "manifest", "all"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    steps = {"s3": cmd_s3, "export": cmd_export, "quantize": cmd_quantize, "verify": cmd_verify,
             "golden": cmd_golden, "manifest": cmd_manifest}
    for name in (list(steps) if a.step == "all" else [a.step]):
        print(f"== {name}", flush=True)
        steps[name](a)


if __name__ == "__main__":
    main()
