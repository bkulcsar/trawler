"""Export the shared dataset of the BERT research.

The same pages, labels, weights, groups, folds and time split as the S3 evaluation
(`python -m trawler.classifier evaluate`), so the results are comparable. Two input texts for
each page: `plain` (URL, title, description, brand, form, visible text) and `facts` (the same
with the facts of S3 as words). Output: data/research/bert/dataset.jsonl.gz (not published).

    research/.venv/Scripts/python research/bert/export.py
"""

from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from trawler.classifier import dataset, features
from trawler.classifier.records import arrays, build

from common import in_holdout  # noqa: E402  (research/bert is on sys.path when run as a script)
from trawler.evidence import page_text, path_of
from trawler.pack import load as load_pack
from trawler.stages.filter import Filter

DBS = [Path("data/backfill.db"), Path("data/labels.db")]
OUT = Path("data/research/bert/dataset.jsonl.gz")
FOLDS, SEED, TRAIN_SHARE = 5, 1, 0.7          # the defaults of the S3 evaluation
FREE_CA = ("let's encrypt", "zerossl", "google trust", "cloudflare", "buypass", "ssl.com free")
# The stores keep only the name of the issuing CA certificate: Let's Encrypt (E5, R10, YE1, YR2...)
# and Google Trust Services (WE1, WR2...) are free.
FREE_SHORT = re.compile(r"^(e|r|ye|yr|we|wr)\d+$")
ORG_VALIDATED = re.compile(r"\b(ov|ev)\b|organization|extended validation")


def age_words(days: float) -> str:
    if days is None or (isinstance(days, float) and math.isnan(days)):
        return "unknown"
    return ("under 7 days" if days < 7 else "under 30 days" if days < 30 else
            "under 1 year" if days < 365 else "older than 1 year")


def yes(v) -> str:
    return "unknown" if v is None or (isinstance(v, float) and math.isnan(v)) else ("yes" if v else "no")


def brand_line(host: str, f: dict, flt: Filter, brands: dict) -> str:
    best = flt.matcher.match(host).best
    if best:
        b = brands.get(best.brand)
        official = ", ".join(b.domains[:4]) if b else ""
        rel = "lookalike" if best.lookalike else "name in hostname"
        return f"brand: {b.name if b else best.brand} | official: {official} | relation: {rel}"
    if f.get("brand_in_title"):
        return "brand: named in the title | relation: not an official domain"
    return "brand: none"


def facts_line(f: dict, site: dict) -> str:
    days = f.get("domain_age_days")
    if days is None or math.isnan(days):
        days = f.get("apex_age_days")
    issuer = (site.get("tls_issuer") or "").lower()
    if not issuer:
        cert = "unknown"
    else:
        cert = ("free" if FREE_SHORT.match(issuer) or any(c in issuer for c in FREE_CA) else
                "paid organization-validated" if ORG_VALIDATED.search(issuer) else "paid")
    redirect = ("shortener" if f.get("first_hop_shortener") else "other site" if f.get("first_hop_other")
                else "none")
    return (f"site: domain age {age_words(days)}, certificate age {age_words(f.get('tls_age_days'))}, "
            f"{cert} certificate, shared hosting {yes(f.get('shared_host'))}, redirect {redirect}, "
            f"legal pages {yes(f.get('policy_links'))}, own email {yes(f.get('own_email'))}, "
            f"listed in top sites {yes(f.get('in_tranco'))}")


def main() -> None:
    recs = [r for r in build(DBS) if not in_holdout(r["first_scan"])]   # HOLDOUT.md: never exported
    rows, texts, y, w, groups, rule, rnd = arrays(recs)
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(GroupKFold(FOLDS, shuffle=True, random_state=SEED + 1).split(texts, y, groups)):
        fold[te] = k
    order = sorted(r["first_scan"] for r in recs)
    cut = order[int(len(order) * TRAIN_SHARE)]
    early = np.array([r["first_scan"] < cut for r in recs])
    seen = set(groups[early])
    late = ~early & rnd & np.array([g not in seen for g in groups])

    pack = load_pack("hu")
    flt = Filter(pack)
    brands = {b.id: b for b in flt.matcher.wl.brands}
    pages = {p.uuid: p for p in dataset.load(DBS, with_content=False)}
    by_name = {p.name: p for p in DBS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8") as h:
        for i, r in enumerate(recs):
            p = pages[r["uuid"]]
            snap = dataset.load_snapshot(by_name[p.store], p.uuid)
            pt = page_text(snap.html, p.hostname) if snap.html else None
            # The trust signs are not S3 features (feature version 2): read them from the page here.
            reg = p.site.get("registered_domain") or p.hostname
            f = dict(r["f"], **features.trust_features(pt.trust if pt else None, p.hostname, reg))
            inputs = (pt.inputs if pt else []) or []
            form_to = ("other host" if f.get("form_other_host") else "same site") if inputs else "no form"
            head = [f"url: {p.hostname}{path_of(p.site.get('url') or '')}",
                    f"title: {p.site.get('title') or ''}",
                    f"description: {(pt.description if pt else '') or 'none'}",
                    brand_line(p.hostname, f, flt, brands),
                    f"form: {', '.join(inputs[:12]) or 'none'} | posts to: {form_to}"]
            body = (pt.text if pt else "") or "(no saved page)"
            plain = "\n".join(head + ["---", body])
            facts = "\n".join(head + [facts_line(f, p.site), "---", body])
            h.write(json.dumps({
                "uuid": r["uuid"], "y": int(y[i]), "label": r["label"], "raw": r["raw"], "source": r["source"],
                "weight": float(w[i]), "group": int(groups[i]), "fold": int(fold[i]),
                "time": "train" if early[i] else ("test" if late[i] else "none"),
                "random": bool(rnd[i]), "rule": bool(rule[i]), "first_scan": r["first_scan"],
                "plain": plain, "facts": facts}, ensure_ascii=False) + "\n")
    print(f"{len(recs)} pages -> {OUT}; time split: train {int(early.sum())}, test {int(late.sum())}")


if __name__ == "__main__":
    main()
