"""Run 14 diagnostic: a "copied site" signal from the stored pages. No training, no new data.

The gap pages that block a 10% LLM budget are mostly copies of real organizations that are not in
the brand pack. They sit on unrelated hosts and keep the links of the real site. The LLM sees this
in the link list and knows the real organization. No model feature has it: S3 counts link domains
only, and BERT C sees no link hosts.

The signals are fixed here, before the counts:
  links_to_one_other_site   the most linked other registered domain has 3 or more links and at
                            least half of all links of the page (internal and external)
  names_that_site           links_to_one_other_site, and the label of that domain (4 or more
                            characters) is in the title or the visible text, and not in the own host
  ... and young domain      names_that_site, and the own domain is younger than 30 days

Counts on all 11,297 pages before the holdout (October stores and gap), by class and lookalike tier.
The signals were chosen after the gap residual pages were read, so the gap counts are descriptive;
the October counts are the fairer check.

Output: research/bert/summary/clone-signal.json (counts only).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/clone_signal.py
"""

from __future__ import annotations

import gzip
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import tldextract

sys.path.insert(0, str(Path(__file__).parent))
import s3_pp  # noqa: E402
from common import DATA  # noqa: E402
from trawler.evidence import page_text  # noqa: E402

R = DATA / "results"
STORES = ("data/backfill.db", "data/labels.db", "data/gap.db")
OUT = Path(__file__).parent / "summary" / "clone-signal.json"
EXTRACT = tldextract.TLDExtract(suffix_list_urls=())   # the bundled list: no network


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return re.sub(r"[^a-z0-9]", "", "".join(ch for ch in s if not unicodedata.combining(ch)))


def reg(host: str) -> str:
    e = EXTRACT(host)
    return f"{e.domain}.{e.suffix}" if e.suffix else e.domain


def signals(html: str | None, host: str, title: str, age: float) -> dict:
    out = {"links_to_one_other_site": False, "names_that_site": False, "names_that_site_young_domain": False}
    if not html:
        return out
    p = page_text(html, host)
    own = reg(host)
    by_reg = Counter()
    for h, n in p.links.items():
        r = reg(h)
        if r and r != own:
            by_reg[r] += n
    total = p.trust.internal_links + p.trust.external_links
    if not by_reg or total == 0:
        return out
    top, c = by_reg.most_common(1)[0]
    out["links_to_one_other_site"] = c >= 3 and c / total >= 0.5
    label = norm(top.split(".")[0])
    named = len(label) >= 4 and label in norm(title + " " + p.text) and label not in norm(host)
    out["names_that_site"] = out["links_to_one_other_site"] and named
    out["names_that_site_young_domain"] = out["names_that_site"] and age == age and age < 30
    return out


def main() -> None:
    d = s3_pp.prep()
    want = {u: k for k, u in enumerate(d["uuids"])}
    sig = [None] * len(want)
    for path in STORES:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        q = ("SELECT l.uuid, l.hostname, s.title, n.dom_gz FROM labels l JOIN sites s ON s.hostname = l.hostname "
             "LEFT JOIN snapshots n ON n.uuid = l.uuid")
        for u, host, title, dom in db.execute(q):
            k = want.get(u)
            if k is None or sig[k] is not None:
                continue
            html = gzip.decompress(dom).decode("utf-8", errors="replace") if dom else None
            a = d["rows"][k].get("domain_age_days")
            age = float(a) if a is not None else float("nan")
            sig[k] = signals(html, host, title or "", age)
    missing = sum(s is None for s in sig)
    sig = [s or {"links_to_one_other_site": False, "names_that_site": False, "names_that_site_young_domain": False}
           for s in sig]
    tiers = {t["uuid"]: t["tier"] for t in json.loads((R / "lookalike-review.json").read_text())}
    raw = d["raw"].astype(object).copy()
    for u, k in want.items():
        if raw[k] == "lookalike":
            raw[k] = f"lookalike {tiers.get(u, '?')}"
    n_oct = d["n_oct"]
    parts = {"october stores": np.arange(n_oct), "gap": np.arange(n_oct, len(raw))}
    res = {"note": __doc__.split("\n\n")[0], "pages_without_saved_page_row": missing, "counts": {}}
    classes = ["benign", "parked", "gambling", "other_scam", "phishing", "lookalike L1", "lookalike L2", "lookalike L3"]
    for part, ix in parts.items():
        res["counts"][part] = {}
        for key in ("links_to_one_other_site", "names_that_site", "names_that_site_young_domain"):
            has = np.array([sig[i][key] for i in ix])
            res["counts"][part][key] = {c: [int((has & (raw[ix] == c)).sum()), int((raw[ix] == c).sum())] for c in classes}
            scam = np.isin(raw[ix], ["other_scam", "phishing", "lookalike L1", "lookalike L2", "lookalike L3"])
            res["counts"][part][key]["share_of_flagged_that_are_scams"] = round(float((has & scam).sum() / max(has.sum(), 1)), 3)
            res["counts"][part][key]["flagged_pages_share"] = round(float(has.mean()), 4)
    # The gap residual pages of residual.py (by page number; no ids in this output).
    prv = json.loads((R / "residual-private.json").read_text())
    res["gap residual pages"] = {r["page"]: sig[want[r["uuid"]]] for r in prv["gap"]}
    res["october residual pages"] = {r["page"]: sig[want[r["uuid"]]] for r in prv["october"]}
    OUT.write_text(json.dumps(res, indent=1))
    # Per-page flags for residual.py (local only, aligned with the prep page order).
    np.save(R / "clone-signal-young.npy", np.array([s["names_that_site_young_domain"] for s in sig]))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
