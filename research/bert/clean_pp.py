"""Clean and audit the Hungarian PhreshPhish rows for training (R4).

Input: data/research/bert/phreshphish_hu.jsonl.gz (phreshphish.py). Output:
data/research/bert/phreshphish_hu_clean.jsonl.gz, for finetune.py --extra phreshphish_hu_clean.
The audit numbers go to data/research/bert/results/pp-audit.json.

Removed, in this order:
  empty       no saved page text, or less than MIN_BODY characters of it
  test        the registered domain, or (for scam rows) the kit title, is in our time test or in
              the 532 later pages; or the text is near one of these pages (cosine >= NEAR_EVAL):
              the evaluation pages must not leak into training
  ours        the same hostname as one of our labelled pages, or a near copy (cosine >= NEAR) of
              one of our training pages (the page is already in our data)
  duplicate   the same page text as an earlier row
  copies      more than MAX_COPIES rows of one registered domain, one kit title or one cluster of
              near copies (cosine >= NEAR): campaign variety, not copies of one kit
Near copies: cosine of TF-IDF character 4-grams of the page text (the first 4,000 characters).
The registered domain comes from the public suffix list with private domains, as in the brand
matcher; the kit title as in trawler.classifier.dataset (the S3 groups).

    research/.venv/Scripts/python research/bert/clean_pp.py
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tldextract
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, load  # noqa: E402
from trawler.classifier.dataset import KIT_TITLE_MIN, kit_title  # noqa: E402
from trawler.match.matcher import _PSL_CACHE  # noqa: E402

SRC = DATA / "phreshphish_hu.jsonl.gz"
OUT = DATA / "phreshphish_hu_clean.jsonl.gz"
AUDIT = DATA / "results" / "pp-audit.json"
MAX_COPIES = 2
MIN_BODY = 100        # characters of page text
NEAR = 0.9            # near copy (cosine)
NEAR_EVAL = 0.8       # stricter for the evaluation pages
WEIGHT = 1.0          # as a label of one LLM pass (Haiku only)
SEP = "\n---\n"

_extract = tldextract.TLDExtract(include_psl_private_domains=True, cache_dir=str(_PSL_CACHE),
                                 suffix_list_urls=())


def host(r: dict) -> str:
    return r["plain"].split("\n")[0].removeprefix("url: ").split("/")[0].lower()


def title(r: dict) -> str:
    return r["plain"].split("\n")[1].removeprefix("title: ")


def body(r: dict) -> str:
    return r["plain"].split(SEP, 1)[-1]


def reg(h: str) -> str:
    e = _extract(h)
    return e.top_domain_under_public_suffix or h


def kit(r: dict) -> str:
    t = kit_title(title(r))
    return t if r["label"] != "legit" and len(t) >= KIT_TITLE_MIN else ""


def near(rows: list[dict], ours: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: the highest cosine to our evaluation pages and to our training pages, and the
    cluster of its near copies in the PhreshPhish rows."""
    text = [body(r)[:4000] for r in rows]
    other = [body(r)[:4000] for r in ours]
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), min_df=2, sublinear_tf=True).fit(text + other)
    x, xo = v.transform(text), v.transform(other)
    s = cosine_similarity(x, xo)
    ev = np.array([r["time"] != "train" for r in ours])
    _, cluster = connected_components(csr_matrix(cosine_similarity(x) >= NEAR), directed=False)
    return s[:, ev].max(1), s[:, ~ev].max(1), cluster


def n_campaigns(rows: list[dict]) -> int:
    """Campaigns: the union of the registered domain, the kit title and the near-copy cluster."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for r in rows:
        keys = ["d:" + r["registered_domain"], f"c:{r['near_cluster']}"] + (["k:" + kit(r)] if kit(r) else [])
        for key in keys[1:]:
            a, b = find(key), find(keys[0])
            if a != b:
                parent[a] = b
    return len({find("d:" + r["registered_domain"]) for r in rows})


def main() -> None:
    ours = load()
    ev = [r for r in ours if r["time"] != "train"]    # the time test and the 532 later pages
    ev_regs = {reg(host(r)) for r in ev}
    ev_kits = {k for r in ev if (k := kit(r))}
    our_hosts = {host(r) for r in ours}

    rows = [json.loads(line) for line in gzip.open(SRC, "rt", encoding="utf-8")]
    near_ev, near_tr, cluster = near(rows, ours)
    kept, why, why_label = [], collections.Counter(), collections.Counter()
    seen_text, per_reg, per_kit, per_cl = set(), collections.Counter(), collections.Counter(), collections.Counter()
    for i, r in enumerate(rows):
        h, k = host(r), kit(r)
        rg = reg(h)
        digest = hashlib.sha1(body(r).encode()).hexdigest()
        if r["plain"].endswith(SEP + "(no saved page)") or len(body(r).strip()) < MIN_BODY:
            reason = "empty"
        elif rg in ev_regs or (k and k in ev_kits) or near_ev[i] >= NEAR_EVAL:
            reason = "test"
        elif h in our_hosts or near_tr[i] >= NEAR:
            reason = "ours"
        elif digest in seen_text:
            reason = "duplicate"
        elif per_reg[rg] >= MAX_COPIES or (k and per_kit[k] >= MAX_COPIES) or per_cl[cluster[i]] >= MAX_COPIES:
            reason = "copies"
        else:
            reason = ""
            seen_text.add(digest)
            per_reg[rg] += 1
            per_cl[cluster[i]] += 1
            if k:
                per_kit[k] += 1
            kept.append(dict(r, weight=WEIGHT, registered_domain=rg, near_cluster=int(cluster[i])))
        if reason:
            why[reason] += 1
            why_label[f"{reason}/{r['label']}"] += 1
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    labels = collections.Counter(r["label"] for r in kept)
    scam = [r for r in kept if r["label"] == "scam"]
    audit = {
        "rows": len(rows), "labels_all": dict(collections.Counter(r["label"] for r in rows)),
        "label_source": "PhreshPhish labels (phish / benign), not checked by Trawler",
        "pp_split_all": dict(collections.Counter(r["split"] for r in rows)),
        "date_range": [min(r["date"] for r in rows), max(r["date"] for r in rows)],
        "near_eval_max_cosine": round(float(near_ev.max()), 3),
        "near_eval_ge_0.5": int((near_ev >= 0.5).sum()),
        "near_clusters_all": int(len(set(cluster))),
        "removed": dict(why), "removed_by_label": dict(why_label),
        "kept": len(kept), "kept_labels": dict(labels),
        "kept_pp_split": dict(collections.Counter(r["split"] for r in kept)),
        "kept_scam_registered_domains": len({r["registered_domain"] for r in scam}),
        "kept_scam_kit_titles": len({kit(r) for r in scam if kit(r)}),
        "kept_scam_near_clusters": len({r["near_cluster"] for r in scam}),
        "kept_scam_campaigns": n_campaigns(scam),
        "kept_scam_targets": dict(collections.Counter(str(r["target"]) for r in scam).most_common()),
        "kept_body_chars_median": float(np.median([len(body(r)) for r in kept])),
    }
    AUDIT.write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} rows -> {len(kept)} kept ({dict(labels)}); removed: {dict(why)}; "
          f"{audit['kept_scam_campaigns']} scam campaigns -> {OUT}")


if __name__ == "__main__":
    main()
