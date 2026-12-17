"""Does the application reproduce the frozen run 14 hybrid on the gap development pages?

The application builds its inputs from the saved page (trawler.stages.classify: page_fields,
features.extract, features.text_of, hybrid.inputs.plain_text). This script runs that code on the
3,204 gap pages of the dev store (imported from data/gap.db by `trawler import pages`) and
compares:
  1. the BERT input text with the research export (gap.jsonl.gz "plain"): string equality
  2. the S3-B4k probabilities with the frozen ones (s3_pp run S3-B4k-l0.25 seed 1)
  3. the BERT probabilities: for an equal text, the ONNX probabilities of the verify step
     (package_hybrid.py verify); for a different text, a new ONNX prediction
  4. the hybrid routes, the LLM share and the missed scams against the frozen Pair values

    python research/bert/verify_app.py [--store data/dev/trawler.db] [--threads 4]

The output is research/bert/summary/app-verify.json (counts only, no hostnames).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pp_compare as pc  # noqa: E402
import pp_eval  # noqa: E402
import s3_pp  # noqa: E402
from common import DATA  # noqa: E402

R = DATA / "results"
OUT = DATA.parent.parent / "models" / "hybrid-hu-2026-12"
SUMMARY = Path(__file__).resolve().parent / "summary"
FREEZE = SUMMARY / "holdout-freeze.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/dev/trawler.db")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    from trawler import store
    from trawler.classifier import features
    from trawler.hybrid import CLASSES, load
    from trawler.hybrid.inputs import plain_text
    from trawler.pack import load as load_pack
    from trawler.snapshot import Snapshot
    from trawler.stages.classify import page_fields
    from trawler.stages.filter import Filter

    gap = pp_eval.gap_pages()
    db = store.connect(Path(a.store), readonly=True)
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    t0 = time.time()
    feats, texts, plains, missing = [], [], [], 0
    for g in gap:
        row = db.execute("SELECT * FROM sites WHERE uuid = ?", (g["uuid"],)).fetchone()
        if row is None:
            missing += 1
            feats.append({}), texts.append(""), plains.append(None)
            continue
        row = dict(row)
        snap = store.load_snapshot(db, g["uuid"])
        fields = page_fields(snap.html if snap else None, row["hostname"])
        snap = snap or Snapshot(ref=g["uuid"])
        f = features.extract(row, fields, snap, flt)
        feats.append(f)
        texts.append(features.text_of(row, fields))
        plains.append(plain_text(row, fields, f, flt, brands))
    print(f"inputs of {len(gap)} pages in {time.time() - t0:.0f} s; {missing} not in the store", flush=True)

    h = load(OUT, "fp32", a.threads)
    # 1. The BERT text.
    same_text = np.array([p == g["plain"] for p, g in zip(plains, gap)])
    # 2. S3.
    s3_frozen = s3_pp.load_run("S3-B4k-l0.25", "gap", 1)["p"]
    ok = np.array([p is not None for p in plains])
    s3_app = np.full((len(gap), 3), np.nan)
    idx = np.where(ok)[0]
    s3_app[idx] = h.s3.predict([feats[i] for i in idx], [texts[i] for i in idx])
    s3_diff = np.abs(s3_app[idx] - s3_frozen[idx]).max(1)
    feat_diff = sum(1 for i in idx if {k: v for k, v in feats[i].items()} != gap[i]["f"])
    # 3. BERT.
    onnx = np.load(R / "hybrid-fp32-probs.npy")
    n_val = len(onnx) - len(gap)
    bert_app = onnx[n_val:].copy()
    redo = np.where(ok & ~same_text)[0]
    for i in redo:
        bert_app[i] = h.bert.predict_one(plains[i])
    bert_frozen = np.load(R / f"pp-gap-{pc.run_name('C', 3)}.npy")
    # 4. Routes.
    cutoff = json.loads(FREEZE.read_text())["referral_cutoffs_top_probability"]["Pair"]["10%"]
    assert abs(cutoff - h.cutoff) < 1e-15, "the artifact cutoff differs from the freeze"
    y = np.array([g["y"] for g in gap])
    ref = (s3_frozen + bert_frozen) / 2
    app = (s3_app + bert_app) / 2
    ref_llm, app_llm = ref.max(1) <= cutoff, app.max(1) <= cutoff
    ref_cls = np.where(ref_llm, -1, ref.argmax(1))
    app_cls = np.where(app_llm, -1, app.argmax(1))
    scam = y == CLASSES.index("scam")
    sel = ok

    def missed(llm, p):
        return int((sel & scam & ~llm & (p.argmax(1) != 2)).sum())

    out = {
        "pages": len(gap), "not_in_store": missing,
        "bert_text_equal": int(same_text[sel].sum()), "bert_text_differs": int((~same_text[sel]).sum()),
        "s3_feature_dicts_differ": int(feat_diff),
        "s3_max_abs_diff": float(s3_diff.max()), "s3_pages_diff_over_1e-6": int((s3_diff > 1e-6).sum()),
        "bert_max_abs_diff_vs_pytorch": float(np.abs(bert_app[sel] - bert_frozen[sel]).max()),
        "hybrid_max_abs_diff": float(np.abs(app[sel] - ref[sel]).max()),
        "route_or_class_changes": int((ref_cls[sel] != app_cls[sel]).sum()),
        "llm_share": {"frozen": round(float(ref_llm[sel].mean()), 4), "app": round(float(app_llm[sel].mean()), 4)},
        "missed_scams": {"frozen": missed(ref_llm, ref), "app": missed(app_llm, app)},
        "cutoff": cutoff, "seconds": round(time.time() - t0)}
    # 5. The classifications that the pipeline itself wrote (`trawler run` on the dev store), if any.
    rows = {r["uuid"]: r for r in db.execute("SELECT uuid, p_legit, p_casino, p_scam, route, local_class "
                                              "FROM classifications")}
    have = [i for i, g in enumerate(gap) if g["uuid"] in rows]
    if have:
        pp = np.array([[rows[gap[i]["uuid"]][k] for k in ("p_legit", "p_casino", "p_scam")] for i in have])
        route_llm = np.array([rows[gap[i]["uuid"]]["route"] == "llm" for i in have])
        out["pipeline"] = {
            "gap_pages_classified": len(have),
            "kit_or_other_decided_first": len(gap) - len(have),
            "max_abs_diff_vs_frozen": float(np.abs(pp - ref[have]).max()),
            "route_changes_vs_frozen": int((route_llm != ref_llm[have]).sum()),
            "local_class_changes": int(sum(1 for j, i in enumerate(have) if not route_llm[j]
                                           and CLASSES.index(rows[gap[i]["uuid"]]["local_class"]) != ref[i].argmax())),
            "llm_share": {"frozen": round(float(ref_llm[have].mean()), 4), "pipeline": round(float(route_llm.mean()), 4)}}
    print(json.dumps(out, indent=1))
    (SUMMARY / "app-verify.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
