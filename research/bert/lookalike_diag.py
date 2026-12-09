"""The gap lookalike pages: the ones that production S3 drops against the ones it keeps.

For each eligible gap page with the label `lookalike` (no hostname in the output):
  - label: source, sample, Haiku and Sonnet categories and confidence, the brand that the
    labeler named, whether that brand is a pack brand, Sonnet's reasons (anonymized);
  - what production S3 had at scoring time: the brand-or-form rule and its parts, matcher
    result, title signs, form fields, domain age, text length; its probabilities, its route and
    the distance from the drop threshold;
  - whether the proposed research queries (COLLECTION-PLAN.md, stream 1 and 3) would find the page:
    a national brand hostname token of 6 or more characters in the hostname, a pack title phrase
    in the title, a request to an official brand domain during the scan.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/lookalike_diag.py --store data/gap.db
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_input import anonymize, brand_pattern, host_words  # noqa: E402
from gap import R, read_gap  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, route  # noqa: E402

FEATS = ("match_queued", "match_score", "match_rule", "match_lookalike", "brand_in_title", "intl_brand",
         "lure_in_title", "password_field", "card_field", "email_field", "phone_field", "name_field", "inputs",
         "form_other_host", "post_other_host", "domain_age_days", "apex_age_days", "tls_age_days", "text_len",
         "title_len", "in_tranco", "shared_host", "first_hop_other", "redirected", "n_domains")


def logit_gap(p: float, t: float) -> float:
    """Distance from the drop threshold in log-odds of P(legit): positive = above (dropped)."""
    lo = lambda x: math.log(max(x, 1e-12) / max(1 - x, 1e-12))
    return round(lo(p) - lo(t), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    args = ap.parse_args()
    from trawler.classifier import dataset
    from trawler.pack import load as load_pack
    from trawler.stages.filter import Filter
    from trawler.match.watchlist import Watchlist  # noqa: F401

    pack = load_pack("hu")
    flt = Filter(pack)
    brands = {b.id: b for b in pack.watchlist.brands}
    official = {d: b.id for b in pack.watchlist.brands for d in b.domains}
    names = {b.name.lower(): b.id for b in pack.watchlist.brands} | {b.id: b.id for b in pack.watchlist.brands}
    tokens = [(t, b.id) for b in pack.watchlist.brands if b.scope == "national" for t in b.long_tokens if len(t) >= 6]
    phrases = [(p, bid) for bid, items in pack.title_phrases.items() for p in items]
    brand_rx = brand_pattern()

    gap = read_gap()
    p = np.load(R / "prod-s3-gap-proba.npy")
    prod = json.loads((R / "prod-s3-gap.json").read_text())
    t = prod["thresholds"]
    rule = np.array([g["rule"] for g in gap])
    rt = route(p, rule, t)
    db = sqlite3.connect(f"file:{args.store}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    pages = {x.uuid: x for x in dataset.load([Path(args.store)], with_content=False)}
    out = []
    for i, g in enumerate(gap):
        if g["raw"] != "lookalike":
            continue
        lab = dict(db.execute("SELECT * FROM labels WHERE uuid = ?", (g["uuid"],)).fetchone())
        host = lab["hostname"]
        vs = [dict(v) for v in db.execute("SELECT level, model, category, confidence, brand, asks_for, reasons "
                                          "FROM verdicts WHERE hostname = ? ORDER BY level, id", (host,))]
        site = dict(db.execute("SELECT title FROM sites WHERE hostname = ?", (host,)).fetchone())
        snap = dataset.load_snapshot(Path(args.store), g["uuid"])
        hw = host_words("url: " + host)
        named = (lab.get("brand") or "").strip()
        named_id = names.get(named.lower(), "")
        req_official = sorted({official[d] for dom in (snap.domains or []) for d in official
                               if dom == d or dom.endswith("." + d)})
        title = site.get("title") or ""
        f = g["f"]
        drop_t = t["drop_brand"] if rule[i] else t["drop"]
        out.append({
            "page": f"lookalike {len(out) + 1}", "uuid8": g["uuid"][:8],
            "production_route": str(rt[i]),
            "p_legit": round(float(p[i, LEGIT]), 6), "p_scam": round(float(p[i, SCAM]), 6),
            "p_casino": round(float(p[i, CASINO]), 6),
            "drop_threshold": drop_t, "log_odds_above_drop_threshold": logit_gap(float(p[i, LEGIT]), drop_t),
            "brand_or_form_rule": bool(rule[i]),
            "features": {k: f.get(k) for k in FEATS},
            "label": {"category": lab["category"], "confidence": lab["confidence"], "source": lab["source"],
                      "sample": lab["sample"], "filter_reason": lab["filter_reason"],
                      "haiku": [lab["haiku_category"], lab["haiku_confidence"]],
                      "sonnet": [lab["sonnet_category"], lab["sonnet_confidence"]],
                      "brand_named_by_labeler_is_pack_brand": bool(named_id),
                      "brand_named_by_labeler_kind": ("pack brand" if named_id else
                                                      "international brand of the pack" if named.lower() in
                                                      [b.lower() for b in pack.intl_brands] else
                                                      "other" if named else "none")},
            "verdicts": [{"level": v["level"], "category": v["category"], "confidence": v["confidence"],
                          "asks_for": anonymize(v["asks_for"] or "", hw, brand_rx),
                          "reasons": anonymize(v["reasons"] or "", hw, brand_rx)[:600]} for v in vs],
            "would_find": {
                "hostname_token_query": sorted({bid for tok, bid in tokens if tok in host.lower()}),
                "title_phrase_query": sorted({bid for ph, bid in phrases if re.search(
                    (r"(?i)" if len(ph) > 3 else "") + r"\b" + re.escape(ph) + r"\b", title)}),
                "official_domain_request_query": req_official,
                "matcher_brand": (flt.matcher.match(host).best.brand if flt.matcher.match(host).best else ""),
            },
            "text_words": len((g["full"] or "").split()),
            "language": f.get("language"),
        })
    res = {"pages": len(out), "dropped_by_production": sum(o["production_route"] == "drop" for o in out),
           "thresholds": t, "cases": out}
    (R / "lookalike-diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for o in out:
        print(json.dumps({k: v for k, v in o.items() if k != "verdicts"}, ensure_ascii=False))
        for v in o["verdicts"]:
            print("   ", v["level"], v["category"], v["confidence"], "|", v["asks_for"][:120], "|", v["reasons"][:400])


if __name__ == "__main__":
    main()
