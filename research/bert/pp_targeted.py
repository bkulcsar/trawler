"""False-alarm diagnostic of the PhreshPhish transfer arms on the Step B pages (run 10).

The same page sets as score_targeted.py (run 8): A_all (production-eligible legitimate pages),
A_login_or_payment, and B_official_controls (stress test only). For each of the six single models
(A1 = the locked f2 checkpoint, A2, A3, B1, B2, B3) it gives:
  - false scam and false casino decisions by argmax;
  - the routes with the thresholds that pp_eval.py chose on the validation fold (llm, casino).
Run 11 (--summary summary/pp-compare.json --out summary/pp-targeted-abc.json): also arm C, production
S3 (from the run-8 scores in targeted-diagnostic.npz) and the brand-search scam pages
(C_brand_search_scams: labelled scam, not r2, not a duplicate, production-eligible), with the
standalone catch (argmax scam) and the routed catch (not dropped).
No hostname in the output. The store must have no scan at or after the holdout start.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pp_targeted.py --store <copy>.db
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, HOLDOUT_SQL  # noqa: E402
from score_targeted import bert_scores, plain_inputs  # noqa: E402

SUMMARY = Path(__file__).parent / "summary"
OUT = SUMMARY / "pp-targeted.json"


def main() -> None:
    import collect as C
    from trawler.classifier import records
    from trawler.classifier.model import CASINO, SCAM, route
    from trawler.classifier.records import arrays, build
    records._write_cache = lambda path, recs: None    # never overwrite the shared feature cache

    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summary", default=str(SUMMARY / "pp-transfer.json"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    store = Path(args.store)
    models = json.loads(Path(args.summary).read_text(encoding="utf-8"))["models"]
    run11 = Path(args.out) != OUT

    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    if db.execute("SELECT COUNT(*) FROM sites WHERE " + HOLDOUT_SQL).fetchone()[0]:
        sys.exit("the store has scans at or after the holdout start: stop")
    db.row_factory = sqlite3.Row
    meta = {r["hostname"]: dict(r) for r in db.execute(
        "SELECT p.*, s.filter_reason FROM research_pages p JOIN sites s USING (hostname)")}

    recs = [r for r in build([store]) if r["hostname"] in meta and C.before_holdout(r["first_scan"])]
    sets: dict[str, list[int]] = {"A_all": [], "A_login_or_payment": [], "B_official_controls": []}
    if run11:
        sets["C_brand_search_scams"] = []
    for i, r in enumerate(recs):
        m = meta[r["hostname"]]
        kind = C.page_kind(m["stream"], m["filter_reason"], m["control"])
        if m["stream"] == "r2" and kind in ("login", "payment") and r["label"] == "legit":
            sets["B_official_controls"].append(i)
        elif m["stream"] != "r2" and m["dedup"] == "" and m["production_eligible"] == 1 and r["label"] == "legit":
            sets["A_all"].append(i)
            if kind in ("login", "payment"):
                sets["A_login_or_payment"].append(i)
        elif (run11 and m["stream"] != "r2" and m["dedup"] == "" and m["production_eligible"] == 1
              and r["label"] == "scam"):
            sets["C_brand_search_scams"].append(i)
    _, _, _, _, _, rule, _ = arrays(recs)
    plain = plain_inputs(store, recs)
    texts = [plain[r["uuid"]] for r in recs]

    out = {"note": "Targeted sample: a diagnostic of false alarms, not an estimate of LLM savings.",
           "pages": {k: len(v) for k, v in sets.items()}, "models": {}}
    for key, m in models.items():
        p = bert_scores(texts, m["run"], args.threads)
        routes = route(p, rule, m["thresholds"])
        arg = p.argmax(1)
        res = {}
        for k, idx in sets.items():
            idx = np.array(idx, dtype=int)
            res[k] = {"false_scam_argmax": int((arg[idx] == SCAM).sum()),
                      "false_casino_argmax": int((arg[idx] == CASINO).sum()),
                      "routes_validation_thresholds": dict(Counter(routes[idx].tolist()))}
            if k == "C_brand_search_scams":
                res[k].update({"raw": [recs[i]["raw"] for i in idx], "caught_standalone": int((arg[idx] == SCAM).sum()),
                               "caught_routed": int((routes[idx] != "drop").sum())})
        out["models"][key] = {"run": m["run"], "sets": res}
        print(key, json.dumps(res), flush=True)
    if run11:   # production S3, from the run-8 scores of the same pages
        z = np.load(DATA / "results" / "targeted-diagnostic.npz")
        if list(z["uuid"]) != [r["uuid"] for r in recs]:
            sys.exit("the run-8 S3 scores are not in the same page order: stop")
        from trawler.classifier import modelfile
        thr = modelfile.load(Path("data/models/hu-2026-11.zip"))["thresholds"]
        p = z["s3"]
        routes, arg = route(p, rule, thr), p.argmax(1)
        res = {}
        for k, idx in sets.items():
            idx = np.array(idx, dtype=int)
            res[k] = {"false_scam_argmax": int((arg[idx] == SCAM).sum()),
                      "false_casino_argmax": int((arg[idx] == CASINO).sum()),
                      "routes_production_thresholds": dict(Counter(routes[idx].tolist()))}
            if k == "C_brand_search_scams":
                res[k].update({"caught_standalone": int((arg[idx] == SCAM).sum()),
                               "caught_routed": int((routes[idx] != "drop").sum())})
        out["models"]["S3"] = {"run": "hu-2026-11", "sets": res}
        print("S3", json.dumps(res), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
