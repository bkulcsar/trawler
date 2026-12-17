"""The production S3 model (hu-2026-11) on the eligible gap pages, offline.

Checks first that the comparison is valid:
  - the model file has the SHA-256 of trawler/model_index.json;
  - its card describes the 8,093 pages of the October stores (first_scan up to 23 November);
  - the stores were last written before the model was created;
  - no gap page, hostname or group is in the October stores.
Then: the S3 classifier stage alone (no kit memory), production thresholds, the same feature rows
and texts as the trainer (trawler.classifier.records). Writes results/prod-s3-gap.json.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/prod_s3.py --store data/gap.db
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gap import GAP_START, R, read_gap, sha256  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, route  # noqa: E402

MODEL = Path("data/models/hu-2026-11.zip")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    args = ap.parse_args()
    from export import DBS
    from trawler.classifier import modelfile
    from trawler.classifier.records import arrays, build

    index = json.loads(Path("trawler/model_index.json").read_text())
    entry = next(m for m in index["models"] if m["name"] == "hu-2026-11")
    checks = {"model_sha256_matches_index": sha256(MODEL) == entry["sha256"]}
    m = modelfile.load(MODEL, expect_sha256=entry["sha256"])
    card = m["card"]
    old = build(DBS)
    old_uuids = {r["uuid"] for r in old}
    created = datetime.fromisoformat(card["created"].replace("Z", "+00:00"))
    store_mtimes = {p.name: datetime.fromtimestamp(os.path.getmtime(p), timezone.utc) for p in DBS}
    gap = read_gap()
    recs = build(DBS + [Path(args.store)])
    by_uuid = {r["uuid"]: i for i, r in enumerate(recs)}
    rows, texts, y, _, groups, rule, _ = arrays(recs)
    idx = np.array([by_uuid[g["uuid"]] for g in gap])
    old_hosts = {r.get("hostname") for r in old}
    old_groups = set(groups[[by_uuid[u] for u in old_uuids]])
    checks.update({
        "card_pages": card["data"]["pages"], "october_store_pages": len(old),
        "card_pages_equal_store_pages": card["data"]["pages"] == len(old),
        "card_last_scan": card["data"]["last_scan"], "card_last_scan_before_gap": card["data"]["last_scan"] < GAP_START,
        "model_created": card["created"],
        "stores_last_written": {k: v.isoformat() for k, v in store_mtimes.items()},
        "stores_written_before_model": all(v < created for v in store_mtimes.values()),
        "gap_uuids_in_october_stores": sum(g["uuid"] in old_uuids for g in gap),
        "gap_hostnames_in_october_stores": sum(recs[i].get("hostname") in old_hosts for i in idx),
        "gap_groups_in_october_stores": int(sum(groups[i] in old_groups for i in idx)),
        "labels_equal_gap_export": bool(np.array_equal(y[idx], [g["y"] for g in gap])),
    })
    valid = (checks["model_sha256_matches_index"] and checks["card_pages_equal_store_pages"]
             and checks["card_last_scan_before_gap"] and checks["stores_written_before_model"]
             and not checks["gap_uuids_in_october_stores"] and not checks["gap_groups_in_october_stores"]
             and checks["labels_equal_gap_export"])
    print(json.dumps(checks, indent=1))
    if not valid:
        sys.exit("the production model cannot be compared on these pages: see the checks")

    p = m["model"].predict_proba([rows[i] for i in idx], np.asarray([texts[i] for i in idx], dtype=object))
    yy, rr = y[idx], rule[idx]
    raw = np.array([g["raw"] for g in gap])
    rt = route(p, rr, m["thresholds"])
    scam = yy == SCAM
    out = {"model": "hu-2026-11", "thresholds": m["thresholds"], "checks": checks, "pages": len(gap),
           "stage": "S3 classifier only (no kit memory)",
           "llm_share": round(float(np.mean(rt == "llm")), 4),
           "scams": int(scam.sum()),
           "scams_dropped": int((scam & (rt == "drop")).sum()),
           "scams_casino": int((scam & (rt == "casino")).sum()),
           "scams_dropped_by_type": dict(Counter(raw[scam & (rt == "drop")].tolist())),
           "scams_by_type": dict(Counter(raw[scam].tolist())),
           "brand_rule_scams_dropped": int((scam & rr & (rt == "drop")).sum()),
           "casino_auto": int((rt == "casino").sum()),
           "false_casino": int(((rt == "casino") & (yy != CASINO)).sum()),
           "standalone_argmax": {
               "scams_caught": int((scam & (p.argmax(1) == SCAM)).sum()),
               "false_scam_on_legit": int(((yy == LEGIT) & (p.argmax(1) == SCAM)).sum())}}
    np.save(R / "prod-s3-gap-proba.npy", p)
    (R / "prod-s3-gap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "checks"}, indent=1))


if __name__ == "__main__":
    main()
