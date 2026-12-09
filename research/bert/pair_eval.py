"""Evaluation of the paired single-model runs (pair.py): A against C2 (or C1), three seeds.

Definitions, fixed before any C2 score was read:
  - Sets: "October" = the time test (random pages of new groups, 1,896); "gap" = the eligible gap
    pages (3,204); "pooled" = both. "Brand search" (dataset time = none) is reported apart and is
    never pooled with random traffic. All are development benchmarks.
  - "Long" = A's tokenized `plain` input is longer than 512 tokens (A cuts it).
  - Decision = argmax of the 3 probabilities (standalone, no LLM).
  - Primary question: recall on long other-scam pages (Trawler's `other_scam`: investment, product
    and other scams). C2 is better if the pooled C2 − A difference is positive in all 3 seed
    pairs and false scam decisions on legitimate pages rise by no more than 0.2 points of the
    legitimate pages (mean of the pairs). "Inconclusive" if fewer than 20 long other-scam pages,
    or if the pair differences have mixed signs.
  - Same-brand legitimate login/payment pages: a password or card field, and a brand claim (c1.py)
    of a brand that some phishing page also claims. "Unresolved" if fewer than 20 pages.
  - Referral: the least-sure pages (lowest top probability) of each set at 1%, 5% and 10% go to
    the LLM; each is one call. Local misses and local false alarms are the errors not referred. A
    correction is credited only on pages with a human label, when the stored Sonnet (else Haiku)
    verdict equals it; LLM-labelled pages get no credit (their label is the reviewer's verdict).
  - Operating comparison: the gap only against production S3 (hu-2026-11 trained on the October
    pages, so October is not new for it); October against the frozen research S3 (time-train).
    LLM calls per 1,000 pages when each model's drop and casino limits are set, on the same
    pages, to the misses and false blocks of the reference. These limits are chosen on the
    evaluation pages: a ranking comparison, not a live result.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/pair_eval.py --arms A C2
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import models  # noqa: E402  (sets HF_HOME)
from common import DATA, arrays, load  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, route  # noqa: E402

PAIR, R = DATA / "pair", DATA / "results"
SEEDS = (1, 2, 3)
RATES = (0.01, 0.05, 0.10)
MIN_N = 20


def verdict_class(cat: str | None) -> int | None:
    if not cat:
        return None
    cat = cat.lower()
    if cat in ("phishing", "lookalike", "other_scam"):
        return SCAM
    if cat == "gambling":
        return CASINO
    if cat in ("benign", "parked"):
        return LEGIT
    return None


def human_pages(uuids: set[str]) -> dict:
    """uuid -> (human class, Sonnet class, Haiku class, screenshot saved) for human-labelled pages."""
    out = {}
    for f in ("data/backfill.db", "data/labels.db"):
        db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        shots = dict(db.execute("SELECT uuid, screenshot FROM snapshots").fetchall())
        for u, hv, sc, hc in db.execute("SELECT uuid, human_verdict, sonnet_category, haiku_category FROM labels "
                                        "WHERE human_verdict IS NOT NULL AND human_verdict != ''"):
            if u in uuids:
                out[u] = (verdict_class(hv), verdict_class(sc), verdict_class(hc), bool(shots.get(u)))
    return out


def standalone(p, y, raw, long_, legit_login_brand):
    pred = p.argmax(1)
    scam, legit = y == SCAM, y == LEGIT
    cat = {"long other_scam": scam & (raw == "other_scam") & long_,
           "short other_scam": scam & (raw == "other_scam") & ~long_,
           "phishing": scam & (raw == "phishing"), "lookalike": scam & (raw == "lookalike"),
           "all scams": scam}
    out = {k: [int((m & (pred == SCAM)).sum()), int(m.sum())] for k, m in cat.items()}
    out["false scam on legit"] = [int((legit & (pred == SCAM)).sum()), int(legit.sum())]
    out["false scam on legit, long"] = [int((legit & long_ & (pred == SCAM)).sum()), int((legit & long_).sum())]
    out["false scam on same-brand legit login/payment"] = [int((legit_login_brand & (pred == SCAM)).sum()),
                                                            int(legit_login_brand.sum())]
    out["false casino"] = [int(((y != CASINO) & (pred == CASINO)).sum()), int((y != CASINO).sum())]
    return out, cat


def referral(p, y, human: dict, uuids):
    pred = p.argmax(1)
    order = np.argsort(p.max(1), kind="stable")
    out = {}
    for r in RATES:
        k = int(round(r * len(y)))
        sent = np.zeros(len(y), bool)
        sent[order[:k]] = True
        miss = (y == SCAM) & (pred != SCAM)
        fa = (y == LEGIT) & (pred == SCAM)
        err_sent = (miss | fa) & sent
        credited = sum(1 for i in np.where(err_sent)[0] if uuids[i] in human and human[uuids[i]][0] is not None
                       and (human[uuids[i]][1] if human[uuids[i]][1] is not None else human[uuids[i]][2])
                       == human[uuids[i]][0])
        out[f"{int(r * 100)}%"] = {"calls": k, "calls_per_1000": round(1000 * k / len(y), 1),
                                   "local_misses": int((miss & ~sent).sum()),
                                   "local_false_alarms": int((fa & ~sent).sum()),
                                   "errors_sent_for_review": int(err_sent.sum()),
                                   "corrections_supported_by_human_label": int(credited)}
    return out


def matched(p, y, rule, ref_route):
    """LLM calls per 1,000 when the drop and casino limits give the misses and false blocks of the reference."""
    scam = y == SCAM
    ref_miss = int((scam & (ref_route == "drop")).sum())
    ref_brand_miss = int((scam & rule & (ref_route == "drop")).sum())
    ref_block = int(((ref_route == "casino") & (y != CASINO)).sum())
    best = None
    for td in np.unique(np.concatenate([p[:, LEGIT], [1.01]])):
        drop = p[:, LEGIT] >= td
        if (scam & drop).sum() <= ref_miss and (scam & rule & drop).sum() <= ref_brand_miss:
            best = td
            break
    tc_cands = np.unique(np.concatenate([p[~rule, CASINO], [1.01]]))
    tc = next(t for t in tc_cands if (((p[:, CASINO] >= t) & ~rule & ~(p[:, LEGIT] >= best)) & (y != CASINO)).sum() <= ref_block)
    rt = np.where(p[:, LEGIT] >= best, "drop", np.where((p[:, CASINO] >= tc) & ~rule, "casino", "llm"))
    return {"reference": {"misses": ref_miss, "brand_rule_misses": ref_brand_miss, "false_blocks": ref_block,
                          "llm_per_1000": round(1000 * float(np.mean(ref_route == "llm")), 1)},
            "model": {"misses": int((scam & (rt == "drop")).sum()),
                      "false_blocks": int(((rt == "casino") & (y != CASINO)).sum()),
                      "llm_per_1000": round(1000 * float(np.mean(rt == "llm")), 1)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs=2, default=["A", "C2"])
    args = ap.parse_args()
    base, cand = args.arms
    from transformers import AutoTokenizer

    rows = load()
    a = arrays(rows)
    with gzip.open(DATA / "gap" / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        gap = [json.loads(x) for x in h]
    with gzip.open(DATA / "c1" / "c1.jsonl.gz", "rt", encoding="utf-8") as h:
        c1 = {o["uuid"]: o for o in map(json.loads, h)}
    ph_brands = {o["brand"] for o in c1.values() if o["raw"] == "phishing" and o["brand"]}
    tok = AutoTokenizer.from_pretrained(models.local_path("mmbert-base"))
    n_tok = lambda texts: np.array([len(x) for x in tok(texts)["input_ids"]])

    sets = {}
    for name, idx in (("October", np.where(a["time"] == "test")[0]), ("brand search", np.where(a["time"] == "none")[0])):
        rs = [rows[i] for i in idx]
        sets[name] = {"rows": rs, "idx": idx, "key": "test" if name == "October" else "brand"}
    sets["gap"] = {"rows": gap, "idx": None, "key": "gap"}
    for s in sets.values():
        rs = s["rows"]
        s["y"] = np.array([r["y"] for r in rs])
        s["raw"] = np.array([r["raw"] for r in rs])
        s["rule"] = np.array([r["rule"] for r in rs])
        s["uuid"] = [r["uuid"] for r in rs]
        s["long"] = n_tok([r["plain"] for r in rs]) > 512
        s["llb"] = np.array([r["y"] == LEGIT and c1[r["uuid"]]["login"] and c1[r["uuid"]]["brand"] in ph_brands
                             for r in rs])
    human = human_pages({u for s in sets.values() for u in s["uuid"]})

    def probs(arm, seed, s):
        z = np.load(PAIR / f"{arm}-s{seed}.npz")
        if s["key"] == "test":
            assert np.array_equal(z["test_index"], s["idx"])
        if s["key"] == "brand":
            assert np.array_equal(z["brand_index"], s["idx"])
        if s["key"] == "gap":
            assert list(z["gap_uuid"]) == s["uuid"]
        return z[s["key"]]

    out = {"arms": [base, cand], "seeds": list(SEEDS), "definitions": __doc__, "sets": {}, "reproduction": {}}
    # Run A of seed s must give the stored finetune.py run of seed s again.
    for seed, tag in zip(SEEDS, ("", "-s2", "-s3")):
        f = R / f"ft-mmbert-base-plain-512{tag}-test.npy"
        if (PAIR / f"A-s{seed}.npz").exists() and f.exists():
            out["reproduction"][f"A-s{seed}"] = float(np.abs(np.load(PAIR / f"A-s{seed}.npz")["test"] - np.load(f)).max())

    for name in ("October", "gap", "pooled", "brand search"):
        parts = ["October", "gap"] if name == "pooled" else [name]
        cat_y = np.concatenate([sets[q]["y"] for q in parts])
        res = {"pages": int(len(cat_y)), "long_pages": int(np.concatenate([sets[q]["long"] for q in parts]).sum()),
               "human_labels": int(sum(u in human for q in parts for u in sets[q]["uuid"])), "seeds": {}}
        for seed in SEEDS:
            pr = {}
            for arm in (base, cand):
                if not (PAIR / f"{arm}-s{seed}.npz").exists():
                    break
                pr[arm] = np.concatenate([probs(arm, seed, sets[q]) for q in parts])
            if len(pr) < 2:
                continue
            y = cat_y
            raw = np.concatenate([sets[q]["raw"] for q in parts])
            lg = np.concatenate([sets[q]["long"] for q in parts])
            llb = np.concatenate([sets[q]["llb"] for q in parts])
            uu = [u for q in parts for u in sets[q]["uuid"]]
            sd = {}
            for arm in (base, cand):
                sd[arm], cats = standalone(pr[arm], y, raw, lg, llb)
                sd[arm + " referral"] = referral(pr[arm], y, human, uu)
            ca, cc = pr[base].argmax(1) == SCAM, pr[cand].argmax(1) == SCAM
            sd["paired"] = {k: {"recovered": int((m & ~ca & cc).sum()), "newly_missed": int((m & ca & ~cc).sum())}
                            for k, m in cats.items()}
            legit = y == LEGIT
            sd["paired"]["false scam on legit"] = {"new": int((legit & ~ca & cc).sum()), "removed": int((legit & ca & ~cc).sum())}
            res["seeds"][f"s{seed}"] = sd
        diffs = [v[cand]["long other_scam"][0] - v[base]["long other_scam"][0] for v in res["seeds"].values()]
        fdiff = [v[cand]["false scam on legit"][0] - v[base]["false scam on legit"][0] for v in res["seeds"].values()]
        if diffs:
            n_long = next(iter(res["seeds"].values()))[base]["long other_scam"][1]
            n_legit = next(iter(res["seeds"].values()))[base]["false scam on legit"][1]
            res["spread"] = {"long_other_scam_diff": diffs, "false_scam_diff": fdiff,
                             "long_other_scam_pages": n_long}
            if n_long < MIN_N or (min(diffs) <= 0 < max(diffs)) or (min(diffs) < 0 <= max(diffs)):
                verdict = "inconclusive"
            elif min(diffs) > 0 and np.mean(fdiff) <= 0.002 * n_legit:
                verdict = f"{cand} better"
            elif max(diffs) <= 0:
                verdict = f"{cand} not better"
            else:
                verdict = f"{cand} recovers more, but with more false alarms"
            res["primary_verdict"] = verdict
            llb_n = next(iter(res["seeds"].values()))[base]["false scam on same-brand legit login/payment"][1]
            res["same_brand_login_payment"] = "unresolved" if llb_n < MIN_N else f"{llb_n} pages"
        out["sets"][name] = res

    # Operating comparison (ranking at matched misses and false blocks).
    op = {}
    gp = np.load(R / "prod-s3-gap-proba.npy")
    prod_t = json.loads((R / "prod-s3-gap.json").read_text())["thresholds"]
    s = sets["gap"]
    ref = route(gp, s["rule"], prod_t)
    op["gap vs production S3"] = {f"{arm}-s{seed}": matched(probs(arm, seed, s), s["y"], s["rule"], ref)
                                  for arm in (base, cand) for seed in SEEDS if (PAIR / f"{arm}-s{seed}.npz").exists()}
    frozen = json.loads((Path(__file__).parent / "FROZEN-gap.json").read_text())["configurations"]["S3"]["thresholds"]
    import phase1
    d = phase1.Data()
    s = sets["October"]
    ref = route(d.s3[d.te], s["rule"], frozen)
    assert np.array_equal(d.te, s["idx"])
    op["October vs frozen research S3"] = {f"{arm}-s{seed}": matched(probs(arm, seed, s), s["y"], s["rule"], ref)
                                           for arm in (base, cand) for seed in SEEDS if (PAIR / f"{arm}-s{seed}.npz").exists()}
    out["operating"] = op

    # Independent human labels: time test and brand search apart.
    hl = {}
    for name in ("October", "brand search"):
        s = sets[name]
        ix = [i for i, u in enumerate(s["uuid"]) if u in human]
        hy = np.array([human[s["uuid"][i]][0] for i in ix])
        e = {"pages": len(ix), "scams": int(sum(h == SCAM for h in hy)),
             "screenshot_saved": int(sum(human[s["uuid"][i]][3] for i in ix)),
             "sonnet_verdict_stored": int(sum(human[s["uuid"][i]][1] is not None for i in ix)),
             "sonnet_agrees_with_human": int(sum(human[s["uuid"][i]][1] == human[s["uuid"][i]][0] for i in ix))}
        for arm in (base, cand):
            for seed in SEEDS:
                if (PAIR / f"{arm}-s{seed}.npz").exists():
                    pred = probs(arm, seed, s).argmax(1)
                    e[f"{arm}-s{seed}_agrees_with_human"] = int(sum(pred[i] == human[s["uuid"][i]][0] for i in ix))
        hl[name] = e
    out["human_labels"] = hl
    name = f"pair-eval-{base}-{cand}.json"
    (R / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "definitions"}, indent=1)[:6000])


if __name__ == "__main__":
    main()
