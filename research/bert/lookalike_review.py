"""Lookalike label review: evidence tiers for every page labelled lookalike (phase 2, run 12).

No label changes. The primary evaluation keeps the original labels. This script only reads the stored
evidence of each lookalike label and puts the page in one of three tiers, with fixed rules written
before any model result is looked at:

  L1  confirmed malicious impersonation: there is evidence of malicious intent and no evidence of a
      harmless page
  L2  suspected impersonation: the impersonation is labelled, but the intent has no direct evidence,
      or the evidence points both ways
  L3  parked page, mirror or benign copy: there is evidence of a harmless page and none of intent

Evidence of intent (any of):
  i1  an LLM layer of the label chain answered "phishing" (it saw a data or payment step)
  i2  the form line has a password or card field, or the form posts to another host
  i3  the campaign group of the page has a page labelled phishing
  i4  the final label confidence is "high"
Evidence of a harmless page (any of):
  h1  an LLM layer answered "benign" or "parked", or a human verdict is benign or parked
  h2  the page has less than 20 words of text
  h3  the page is a near copy (cosine >= 0.8) of a Trawler page labelled benign or parked
  h4  the final confidence is "low" and the reasons of the deepest layer say that the page links to
      the real or official site, or that it is a mirror or proxy of it
A human verdict "lookalike" confirms the impersonation under the label definition, which includes
decoy pages that ask for nothing. It is recorded, but it is not evidence of intent.

Outputs: data/research/bert/results/lookalike-review.json (per page: uuid, set, tier, flags; no
hostname and no reasons) and research/bert/summary/lookalike-review.json (counts only).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/lookalike_review.py
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, load  # noqa: E402

R = DATA / "results"
STORES = ("data/backfill.db", "data/labels.db", "data/gap.db")
OUT_LOCAL = R / "lookalike-review.json"
OUT = Path(__file__).parent / "summary" / "lookalike-review.json"
MIRROR = re.compile(r"(?i)(mirror|proxy|links? (?:\w+ ){0,3}(?:go|goes|point|points|lead|leads) (?:back )?to the "
                    r"(?:real|official|legitimate|original)|links to the (?:real|official|legitimate|original))")


def header(plain: str) -> str:
    return plain.split("\n---\n", 1)[0].lower()


def body(plain: str) -> str:
    return plain.split("\n---\n", 1)[-1]


def main() -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    trawler = load()
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(line) for line in h]
    sets = [(("train" if t["time"] == "train" else "october" if t["time"] == "test" else "other_pre_holdout"), t)
            for t in trawler] + [("gap", g) for g in gap]
    looks = [(s, t) for s, t in sets if t.get("raw") == "lookalike"]
    phish_groups = {(s == "gap", t["group"]) for s, t in sets if t.get("raw") == "phishing"}
    harmless = [t for _, t in sets if t.get("raw") in ("benign", "parked")]

    first = lambda t: body(t["plain"])[:4000]  # noqa: E731
    vec = TfidfVectorizer(analyzer="char", ngram_range=(4, 4), min_df=2, max_features=300_000, sublinear_tf=True)
    vec.fit([first(t) for _, t in looks] + [first(t) for t in harmless])
    sim = cosine_similarity(vec.transform([first(t) for _, t in looks]), vec.transform([first(t) for t in harmless]))
    near_harmless = sim.max(1) >= 0.8

    dbs = [sqlite3.connect(f"file:{p}?mode=ro", uri=True) for p in STORES]
    out = []
    for k, (s, t) in enumerate(looks):
        lab, db = None, None
        for c in dbs:
            lab = c.execute("SELECT hostname, confidence, haiku_category, sonnet_category, human_verdict "
                            "FROM labels WHERE uuid = ?", (t["uuid"],)).fetchone()
            if lab:
                db = c
                break
        if lab is None:
            sys.exit(f"no label row for a lookalike page ({t['uuid'][:8]}): stop")
        host, conf, haiku, sonnet, human = lab
        vs = db.execute("SELECT level, category, reasons FROM verdicts WHERE hostname = ? ORDER BY level, id",
                        (host,)).fetchall()
        cats = {c for _, c, _ in vs} | {haiku, sonnet} - {None}
        deepest = vs[-1][2] if vs else ""
        hd = header(t["plain"])
        form = next((line for line in hd.split("\n") if line.startswith("form:")), "")
        flags = {
            "i1_layer_said_phishing": "phishing" in cats,
            "i2_password_card_or_other_host_form": any(w in form for w in ("password", "card", "kártya"))
                                                   or "posts to: other host" in form,
            "i3_campaign_has_phishing_page": (s == "gap", t["group"]) in phish_groups,
            "i4_high_confidence": conf == "high",
            "h1_layer_or_human_said_benign_or_parked": bool(cats & {"benign", "parked"})
                                                       or human in ("benign", "parked"),
            "h2_under_20_words": len(body(t["plain"]).split()) < 20,
            "h3_near_copy_of_benign_or_parked_page": bool(near_harmless[k]),
            "h4_low_confidence_mirror_reasons": conf == "low" and bool(MIRROR.search(deepest or "")),
        }
        intent = any(v for f, v in flags.items() if f.startswith("i"))
        harm = any(v for f, v in flags.items() if f.startswith("h"))
        tier = "L1" if intent and not harm else "L3" if harm and not intent else "L2"
        out.append({"uuid": t["uuid"], "set": s, "tier": tier, "final_confidence": conf, "human_verdict": human,
                    "label_source": t.get("source") or "gap", "conflict": intent and harm, "flags": flags})
    OUT_LOCAL.write_text(json.dumps(out, indent=1))

    def counts(rows):
        return {"pages": len(rows), "tiers": dict(sorted(collections.Counter(r["tier"] for r in rows).items())),
                "conflicts_in_L2": sum(r["conflict"] for r in rows),
                "with_human_verdict_lookalike": sum(r["human_verdict"] == "lookalike" for r in rows),
                "final_confidence": dict(collections.Counter(r["final_confidence"] for r in rows)),
                "flags": {f: sum(r["flags"][f] for r in rows) for f in out[0]["flags"]}}
    summ = {"note": "Original labels unchanged; tiers are a sensitivity grouping only. Rules in lookalike_review.py.",
            "all": counts(out), "by_set": {s: counts([r for r in out if r["set"] == s])
                                           for s in ("train", "october", "other_pre_holdout", "gap")}}
    OUT.write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
