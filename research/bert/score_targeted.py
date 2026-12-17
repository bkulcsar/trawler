"""False-alarm diagnostic on the Step B pages: production S3 and ONE locked BERT checkpoint.

Pages (from a copy of the research store; no hostname in the output):
  A. production-eligible legitimate pages: new (not in the existing data), labelled legit by the LLM,
     and passed by the production filter (`research_pages.production_eligible = 1`); streams r1 and r3.
     Shown for all of them and for the login or payment pages only.
  B. official-domain controls (r2): login or payment pages on verified official domains. The pack
     allowlist removes them in production, so they are shown separately, as a stress test only.

For each set: n, false scam decisions of S3 (argmax) and of BERT (argmax) as numerator/denominator,
BERT casino decisions, and the production routes of S3 (drop, casino, LLM) with the production
thresholds and the brand-or-form rule. This targeted sample is a diagnostic of false alarms, not an
estimate of LLM savings: the random-traffic benchmark gives those.

Rules: the checkpoint comes from LOCKED-diagnostic-ckpt.json (locked before Step B), its file hashes
and the S3 file hash are checked before scoring; a store with a scan at or after the holdout start
is refused.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/score_targeted.py --store <copy>.db
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, HOLDOUT_SQL  # noqa: E402

LOCK = Path(__file__).parent / "LOCKED-diagnostic-ckpt.json"
CKPT = DATA / "ckpt"
MODEL = Path("data/models/hu-2026-11.zip")
OUT = DATA / "results" / "targeted-diagnostic.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plain_inputs(store: Path, recs: list[dict]) -> dict[str, str]:
    """The `plain` input of training (export.py, as in gap.py export_gap) for the given records."""
    from export import brand_line, page_text, path_of
    from trawler.classifier import dataset, features
    from trawler.pack import load as load_pack
    from trawler.stages.filter import Filter
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    pages = {p.uuid: p for p in dataset.load([store], with_content=False)}
    out = {}
    for r in recs:
        p = pages[r["uuid"]]
        snap = dataset.load_snapshot(store, p.uuid)
        pt = page_text(snap.html, p.hostname) if snap.html else None
        reg = p.site.get("registered_domain") or p.hostname
        f = dict(r["f"], **features.trust_features(pt.trust if pt else None, p.hostname, reg))
        ins = (pt.inputs if pt else []) or []
        form_to = ("other host" if f.get("form_other_host") else "same site") if ins else "no form"
        head = [f"url: {p.hostname}{path_of(p.site.get('url') or '')}", f"title: {p.site.get('title') or ''}",
                f"description: {(pt.description if pt else '') or 'none'}", brand_line(p.hostname, f, flt, brands),
                f"form: {', '.join(ins[:12]) or 'none'} | posts to: {form_to}"]
        out[r["uuid"]] = "\n".join(head + ["---", (pt.text if pt else "") or "(no saved page)"])
    return out


def bert_scores(texts: list[str], name: str, threads: int) -> np.ndarray:
    import finetune
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(threads)
    path = CKPT / name
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
    ids = tok(texts, truncation=True, max_length=512)["input_ids"]
    enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
    return finetune.predict(model, enc, np.arange(len(texts)), [len(x) for x in ids])


def frac(num: int, den: int) -> str:
    return f"{num}/{den}"


def main() -> None:
    import collect as C
    from trawler.classifier import modelfile, records
    from trawler.classifier.model import CASINO, SCAM, route
    from trawler.classifier.records import arrays, build
    records._write_cache = lambda path, recs: None    # never overwrite the shared feature cache
    from export import page_text  # noqa: F401  (fails early if the export helpers moved)

    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    store = Path(args.store)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    name = lock["chosen"]
    bad = [f for f, h in lock["checkpoint_files_sha256"].items() if sha256(CKPT / name / f) != h]
    if bad:
        sys.exit(f"the locked checkpoint files differ from the lock: {bad}")
    if sha256(MODEL) != lock["production_s3"]["file_sha256"]:
        sys.exit("the production S3 file differs from the lock")
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    if db.execute("SELECT COUNT(*) FROM sites WHERE " + HOLDOUT_SQL).fetchone()[0]:
        sys.exit("the store has scans at or after the holdout start: stop")
    db.row_factory = sqlite3.Row
    meta = {r["hostname"]: dict(r) for r in db.execute(
        "SELECT p.*, s.filter_reason FROM research_pages p JOIN sites s USING (hostname)")}

    recs = [r for r in build([store]) if r["hostname"] in meta and C.before_holdout(r["first_scan"])]
    sets: dict[str, list[int]] = {"A_all": [], "A_login_or_payment": [], "B_official_controls": []}
    for i, r in enumerate(recs):
        m = meta[r["hostname"]]
        kind = C.page_kind(m["stream"], m["filter_reason"], m["control"])
        if m["stream"] == "r2" and kind in ("login", "payment") and r["label"] == "legit":
            sets["B_official_controls"].append(i)
        elif m["stream"] != "r2" and m["dedup"] == "" and m["production_eligible"] == 1 and r["label"] == "legit":
            sets["A_all"].append(i)
            if kind in ("login", "payment"):
                sets["A_login_or_payment"].append(i)
    if not recs:
        sys.exit("no research pages with a label")
    rows, texts, y, _, _, rule, _ = arrays(recs)
    m = modelfile.load(MODEL, expect_sha256=lock["production_s3"]["file_sha256"])
    p_s3 = m["model"].predict_proba(rows, np.asarray(texts, dtype=object))
    routes = route(p_s3, rule, m["thresholds"])
    plain = plain_inputs(store, recs)
    p_bert = bert_scores([plain[r["uuid"]] for r in recs], name, args.threads)
    out = {"checkpoint": name, "locked_at": lock["locked_at"], "s3": "hu-2026-11", "thresholds": m["thresholds"],
           "note": "Targeted sample: a diagnostic of false alarms, not an estimate of LLM savings.", "sets": {}}
    for k, idx in sets.items():
        idx = np.array(idx, dtype=int)
        n = len(idx)
        s3_arg, b_arg = p_s3[idx].argmax(1) if n else np.array([]), p_bert[idx].argmax(1) if n else np.array([])
        out["sets"][k] = {
            "pages": n,
            "s3_false_scam_argmax": frac(int((s3_arg == SCAM).sum()), n),
            "s3_false_casino_argmax": frac(int((s3_arg == CASINO).sum()), n),
            "s3_production_routes": dict(Counter(routes[idx].tolist())),
            "s3_false_casino_route": frac(int((routes[idx] == "casino").sum()), n),
            "s3_routes_brand_or_form_rule": dict(Counter(routes[idx][rule[idx]].tolist())),
            "bert_false_scam_argmax": frac(int((b_arg == SCAM).sum()), n),
            "bert_false_casino_argmax": frac(int((b_arg == CASINO).sum()), n),
            "both_false_scam": frac(int(((s3_arg == SCAM) & (b_arg == SCAM)).sum()), n)}
    flagged = sorted({i for idx in sets.values() for i in idx
                      if SCAM in (p_s3[i].argmax(), p_bert[i].argmax()) or CASINO in (p_s3[i].argmax(), p_bert[i].argmax())})
    out["false_decisions"] = [{
        "stream": meta[recs[i]["hostname"]]["stream"],
        "kind": C.page_kind(meta[recs[i]["hostname"]]["stream"], meta[recs[i]["hostname"]]["filter_reason"],
                            meta[recs[i]["hostname"]]["control"]),
        "raw": recs[i]["raw"], "label_source": recs[i]["source"], "confidence": recs[i]["confidence"],
        "sample": recs[i]["sample"], "rule": bool(rule[i]), "s3_route": str(routes[i]),
        "s3_p": [round(float(x), 4) for x in p_s3[i]], "bert_p": [round(float(x), 4) for x in p_bert[i]]}
        for i in flagged]
    np.savez(OUT.with_suffix(".npz"), s3=p_s3, bert=p_bert, uuid=np.array([r["uuid"] for r in recs]))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
