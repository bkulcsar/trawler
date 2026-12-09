"""What the gap adds for training run B, after the evaluation groups are reserved.

The A/B/C evaluation set: random gap pages with first_scan in [cut, HOLDOUT_START) whose group
(campaign) has no page before the cut. B adds the gap pages before the cut whose group is not in
the evaluation set. A uses the old pages only (first_scan before the gap). No holdout page is read.

Counts for each candidate cut: pages, scams by type, distinct phishing and lookalike campaigns
(groups), legitimate login or payment pages (password or card field) of a pack brand, and of the
brands of the phishing pages, label provenance (first = Haiku, deep = Sonnet, human) and language.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/b_counts.py --store data/gap.db

Output: data/research/bert/results/b-counts.json (counts only, no hostnames).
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
from common import DATA, HOLDOUT_START  # noqa: E402
from export import DBS  # noqa: E402
from gap import GAP_START  # noqa: E402
from trawler.classifier.records import arrays as rec_arrays, build  # noqa: E402
from trawler.pack import load as load_pack  # noqa: E402
from trawler.stages.filter import Filter  # noqa: E402

CUTS = ("2026-11-28T00:00:00Z", "2026-12-01T00:00:00Z", "2026-12-03T00:00:00Z")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    args = ap.parse_args()
    store = Path(args.store)
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    if db.execute("SELECT COUNT(*) FROM sites WHERE first_scan >= ?", (HOLDOUT_START,)).fetchone()[0]:
        sys.exit("the store has holdout pages: stop")
    recs = build(DBS + [store])
    rows, _, y, _, groups, rule, rnd = rec_arrays(recs)
    fs = np.array([r["first_scan"] for r in recs])
    raw = np.array([r["raw"] for r in recs])
    prov = np.array([r["source"] for r in recs])
    lang = np.array([(r["f"].get("language") or "unknown") for r in recs])
    login = np.array([bool(r["f"].get("password_field") or r["f"].get("card_field")) for r in recs])
    flt = Filter(load_pack("hu"))
    hosts = {}
    for store_path in DBS + [store]:
        c = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True)
        hosts.update(dict(c.execute("SELECT uuid, hostname FROM sites")))
    brand = []
    for r in recs:
        best = flt.matcher.match(hosts.get(r["uuid"], "")).best
        brand.append(best.brand if best else ("title" if r["f"].get("brand_in_title") else ""))
    brand = np.array(brand)
    legit = np.array([r["label"] == "legit" for r in recs])
    scam = np.array([r["label"] == "scam" for r in recs])

    def part(m: np.ndarray) -> dict:
        ph = m & (raw == "phishing")
        ph_brands = set(brand[ph]) - {"", "title"}
        brand_login = m & legit & login & (brand != "")
        return {
            "pages": int(m.sum()), "legit": int((m & legit).sum()), "scams": int((m & scam).sum()),
            "scams_by_type": dict(Counter(raw[m & scam])),
            "phishing_campaigns": len(set(groups[ph])), "lookalike_campaigns": len(set(groups[m & (raw == "lookalike")])),
            "scam_campaigns": len(set(groups[m & scam])),
            "phishing_with_pack_brand": int((ph & (brand != "") & (brand != "title")).sum()),
            "phishing_brands": len(ph_brands),
            "legit_login_or_payment_pages": int((m & legit & login).sum()),
            "legit_login_or_payment_with_brand": int(brand_login.sum()),
            "legit_login_or_payment_same_brand_as_phishing": int((brand_login & np.isin(brand, list(ph_brands))).sum()),
            "scam_label_provenance": dict(Counter(prov[m & scam])),
            "phishing_label_provenance": dict(Counter(prov[ph])),
            "scam_language": dict(Counter(lang[m & scam]).most_common(6)),
            "phishing_language": dict(Counter(lang[ph])),
            "random_pages": int((m & rnd).sum()),
        }

    old = fs < GAP_START
    out = {"A_old_pages": part(old), "cuts": {}}
    for cut in CUTS:
        seen = set(groups[fs < cut])
        ev = rnd & (fs >= cut) & (fs < HOLDOUT_START) & np.array([g not in seen for g in groups])
        ev_groups = set(groups[ev])
        new_tr = (fs >= GAP_START) & (fs < cut) & np.array([g not in ev_groups for g in groups])
        out["cuts"][cut] = {"evaluation": part(ev), "B_adds": part(new_tr),
                            "gap_pages_before_cut_in_eval_groups": int(((fs >= GAP_START) & (fs < cut) & ~new_tr).sum())}
    (DATA / "results" / "b-counts.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
