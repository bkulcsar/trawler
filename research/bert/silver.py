"""Silver labels (Phase 1, label review): Sonnet reads again the pages where S3 and BERT both
disagree with the label. A diagnostic only: the original labels do not change.

Disagreement pages (time-train pages: out-of-fold scores; time-test pages: test scores), where
S3 v2 and the 5-fold mmBERT-base both say:
    scam label,   P(legit) >= 0.9      the models say legit
    legit label,  P(scam)  >= 0.5      the models say scam
    casino label, P(legit) >= 0.9      the models say legit
    legit label,  P(casino) >= 0.9     the models say casino
Sonnet gets the same evidence and prompt as the labeler (trawler.evidence.build, as in
trawler.stages.llm.page_evidence, and trawler.llm.verifier), one request per page, no batch. The cost stops at MAX_USD.
Output: data/research/bert/results/silver-labels.jsonl (no hostnames) and a summary.

    research/.venv/Scripts/python research/bert/silver.py list
    research/.venv/Scripts/python research/bert/silver.py ask
"""

from __future__ import annotations

import collections
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import phase1  # noqa: E402
from common import DATA  # noqa: E402
from export import DBS  # noqa: E402
from trawler.classifier.dataset import CLASS_OF  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM  # noqa: E402
from trawler.llm.verifier import Verifier  # noqa: E402
from trawler.pack import load as load_pack  # noqa: E402
import trawler.evidence as evidence_mod  # noqa: E402
from trawler.classifier import dataset  # noqa: E402

OUT = DATA / "results" / "silver-labels.jsonl"
MODEL = "claude-sonnet-5-5"
MAX_USD = 6.0
NAMES = ("legit", "casino", "scam")


def disagreements() -> list[dict]:
    d = phase1.Data()
    oof, tests, _ = d.folds("mmbert-base-plain-512")
    bert = oof.copy()
    bert[d.te] = phase1.geo(tests)
    idx = np.concatenate([d.tr, d.te])
    out = []
    for i in idx:
        y, s, b = d.y[i], d.s3[i], bert[i]
        kind = ""
        if y == SCAM and min(s[LEGIT], b[LEGIT]) >= 0.9:
            kind = "scam label, models legit"
        elif y == LEGIT and min(s[SCAM], b[SCAM]) >= 0.5:
            kind = "legit label, models scam"
        elif y == CASINO and min(s[LEGIT], b[LEGIT]) >= 0.9:
            kind = "casino label, models legit"
        elif y == LEGIT and min(s[CASINO], b[CASINO]) >= 0.9:
            kind = "legit label, models casino"
        if kind:
            out.append({"i": int(i), "uuid": d.rows[i]["uuid"], "kind": kind, "label": NAMES[y],
                        "raw": str(d.raw[i]), "source": str(d.source[i]),
                        "part": "test" if i in set(d.te) else "train",
                        "s3": [round(float(x), 4) for x in s], "bert": [round(float(x), 4) for x in b]})
    return out


def site_row(uuid: str) -> tuple[Path, dict] | None:
    for path in DBS:
        db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        r = db.execute("SELECT s.* FROM labels l JOIN sites s ON s.hostname = l.hostname WHERE l.uuid = ?",
                       (uuid,)).fetchone()
        db.close()
        if r is not None:
            return path, dict(r) | {"uuid": uuid}
    return None


def ask() -> None:
    todo = disagreements()
    done = set()
    if OUT.exists():
        done = {json.loads(line)["uuid"] for line in OUT.read_text(encoding="utf-8").splitlines()}
    ver = Verifier(load_pack("hu"), model=MODEL)
    spent = 0.0
    with OUT.open("a", encoding="utf-8") as h:
        for p in todo:
            if p["uuid"] in done:
                continue
            if spent >= MAX_USD:
                print(f"stopped at {spent:.2f} USD")
                break
            found = site_row(p["uuid"])
            if found is None:
                continue
            path, row = found
            snap = dataset.load_snapshot(path, p["uuid"])   # the old stores: no snapshot_gz column
            ev = evidence_mod.build(row, row.get("registered_domain") or row["hostname"],
                                    bool(row.get("shared_host")), snap.html if snap else None)
            res = ver.verify(ev)
            cost = res.cost(MODEL)
            spent += cost
            cat = res.category
            rec = {k: v for k, v in p.items() if k != "i"} | {
                "sonnet_raw": cat, "sonnet_class": CLASS_OF.get(cat, cat),
                "sonnet_confidence": res.verdict.confidence if res.verdict else "", "error": res.error[:200],
                "cost_usd": round(cost, 5)}
            h.write(json.dumps(rec, ensure_ascii=False) + "\n")
            h.flush()
    print(f"spent {spent:.2f} USD")
    summary()


def summary() -> None:
    allr = [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    recs = [r for r in allr if not r["error"]]   # an API error is no answer
    out = {"pages": len(allr), "answered": len(recs), "not_answered": len(allr) - len(recs),
           "cost_usd": round(sum(r["cost_usd"] for r in allr), 2), "by_kind": {}}
    for kind in sorted({r["kind"] for r in recs}):
        rs = [r for r in recs if r["kind"] == kind]
        out["by_kind"][kind] = {
            "pages": len(rs),
            "label_sources_answered": dict(collections.Counter(f"{r['source']}: {r['sonnet_class']}" for r in rs)),
            "sonnet_keeps_label": sum(r["sonnet_class"] == r["label"] for r in rs),
            "sonnet_with_models": sum(r["sonnet_class"] == ("legit" if "models legit" in kind else
                                                            "scam" if "models scam" in kind else "casino") for r in rs),
            "sonnet_other": dict(collections.Counter(r["sonnet_class"] for r in rs)),
            "label_sources": dict(collections.Counter(r["source"] for r in rs)),
            "test_pages": sum(r["part"] == "test" for r in rs)}
    (DATA / "results" / "silver-summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "list":
        todo = disagreements()
        print(len(todo), "pages")
        print(collections.Counter(p["kind"] for p in todo))
        print(collections.Counter((p["kind"], p["source"]) for p in todo))
        print(collections.Counter((p["kind"], p["part"]) for p in todo))
    elif cmd == "ask":
        ask()
    else:
        summary()


if __name__ == "__main__":
    main()
