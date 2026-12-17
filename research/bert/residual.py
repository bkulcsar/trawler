"""Run 14: what stops a 10% LLM budget. Existing predictions only, no training, no new data.

Models (the same as `overlap.py --bert C`):
  gap      production S3 (hu-2026-11, one fit), S3-B4k (lambda 0.25, 3 seeds), BERT C (3 seeds)
  october  the time-split S3 (S3-0 seed 1), S3-B4k, BERT C
The target is production S3 in routed mode (its own thresholds): on the gap it sends 20.5% of the
pages to the LLM and drops 5 scams.

Parts:
  combos     simple routing policies with one or two models, at the real referral share, and the
             budget each policy needs to reach the missed-scam count of the target
  residual   every gap and October scam that a candidate misses at 10% (any seed) or that the target
             drops: status per seed at 10%, 12.5% and 15%, the budget at which the page would be
             referred, label provenance, the evidence each model reads, and collected evidence that
             no model reads
  lookalike  for the 85 lookalike pages: which S3 brand and form signals fire, by evidence tier, how
             often the same signals fire on legit pages, and how S3 scores the pages (out of fold)

Referral ("uncertainty", the rule of runs 10 to 13): the pages with the lowest top probability go to
the LLM, and the LLM decision counts as correct. Other pages keep the local argmax.

Outputs: research/bert/summary/residual.json (no hostnames, no page ids; campaigns are numbered),
data/research/bert/results/residual-private.json (page ids, for local review only).

    PYTHONPATH=. research/.venv/Scripts/python research/bert/residual.py
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import overlap  # noqa: E402
import pp_compare as pc  # noqa: E402
import pp_eval  # noqa: E402
import s3_pp  # noqa: E402
from common import DATA  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from trawler.classifier.model import LEGIT, SCAM, route  # noqa: E402

R = DATA / "results"
OUT = Path(__file__).parent / "summary" / "residual.json"
OUT_PRIVATE = R / "residual-private.json"
S3V = "S3-B4k-l0.25"
BUDGETS = (5.0, 10.0, 12.5, 15.0, 20.0)
SWEEP = np.arange(0.5, 40.01, 0.5)
TYPES = ("phishing", "lookalike", "other_scam")
GAP_DB = "data/gap.db"


# ------------------------------------------------------------------ referral policies

def n_of(b: float, n: int) -> int:
    return math.ceil(b / 100 * n)


def ref_uncertain(p: np.ndarray, b: float) -> np.ndarray:
    return pc.referred(p, b / 100)


def ref_scam_rank(p: np.ndarray, b: float) -> np.ndarray:
    ref = np.zeros(len(p), dtype=bool)
    ref[np.argsort(-p[:, SCAM], kind="stable")[:n_of(b, len(p))]] = True
    return ref


def with_rule(ref_fn, p: np.ndarray, forced: np.ndarray, b: float) -> np.ndarray:
    """The forced pages go to the LLM first; the policy fills the rest of the budget (the share can pass b)."""
    n = n_of(b, len(p))
    ref = forced.copy()
    if forced.sum() < n:
        rest = np.where(~forced)[0]
        ref[rest[np.where(ref_fn(p[rest], (n - forced.sum()) / len(rest) * 100))[0]]] = True
    return ref


FORCED: dict[tuple, np.ndarray] = {}   # (rule, set size) -> the pages of a post-hoc rule (see main)


def policy(name: str, pa: np.ndarray, pb: np.ndarray | None, b: float) -> tuple[np.ndarray, np.ndarray]:
    """(referred, local scam call) of one policy at budget b (percent)."""
    if name.startswith(("form rule + ", "copy rule + ")):
        forced = FORCED[(name.split()[0], len(pa))]
        pm = pa if pb is None else (pa + pb) / 2
        return with_rule(ref_uncertain, pm, forced, b), pm.argmax(1) == SCAM
    if pb is None:
        ref = ref_uncertain(pa, b) if name == "uncertain" else ref_scam_rank(pa, b)
        return ref, pa.argmax(1) == SCAM
    pm = (pa + pb) / 2
    if name == "mean, uncertain":
        return ref_uncertain(pm, b), pm.argmax(1) == SCAM
    if name == "mean, scam rank":
        return ref_scam_rank(pm, b), pm.argmax(1) == SCAM
    if name == "disagreement first":
        dis = pa.argmax(1) != pb.argmax(1)
        n = n_of(b, len(pa))
        ref = dis.copy()
        if dis.sum() < n:
            rest = np.where(~dis)[0]
            ref[rest[np.argsort(pm[rest].max(1), kind="stable")[:n - dis.sum()]]] = True
        return ref, pm.argmax(1) == SCAM
    if name == "either flags, half budget each":
        ref = ref_uncertain(pa, b / 2) | ref_uncertain(pb, b / 2)
        return ref, (pa.argmax(1) == SCAM) | (pb.argmax(1) == SCAM)
    raise ValueError(name)


SINGLE = ("uncertain", "scam rank", "form rule + uncertain", "copy rule + uncertain")
PAIR = ("mean, uncertain", "mean, scam rank", "disagreement first", "either flags, half budget each",
        "form rule + mean, uncertain", "copy rule + mean, uncertain")


def outcome(ref: np.ndarray, local: np.ndarray, s: dict) -> dict:
    scam, leg = s["y"] == SCAM, s["y"] == LEGIT
    caught = ref | local
    return {"referred_share": float(ref.mean()), "missed": scam & ~caught, "local_false_scam": leg & ~ref & local}


def evaluate(units: list, s: dict, target_missed: np.ndarray) -> dict:
    """units: list of (name, pa, pb) per seed (pb None for one model). Mean over the seeds."""
    res = {}
    raw = s["raw"]
    for b in BUDGETS:
        outs = [outcome(*policy(units[0][0], pa, pb, b), s) for _, pa, pb in units]
        miss = [o["missed"] for o in outs]
        rec = np.any([target_missed & ~m for m in miss], 0)
        new = np.any([~target_missed & m for m in miss], 0)
        res[f"{b:g}%"] = {
            "referred_share": round(float(np.mean([o["referred_share"] for o in outs])), 4),
            "missed_scams": round(float(np.mean([m.sum() for m in miss])), 2),
            "missed_by_type": {t: round(float(np.mean([(m & (raw == t)).sum() for m in miss])), 2) for t in TYPES},
            "local_false_scam_on_legit": round(float(np.mean([o["local_false_scam"].sum() for o in outs])), 2),
            "vs_target_recovered_distinct": int(rec.sum()), "vs_target_newly_missed_distinct": int(new.sum())}
    need = []
    for _, pa, pb in units:
        hit = None
        for b in SWEEP:
            if outcome(*policy(units[0][0], pa, pb, b), s)["missed"].sum() <= target_missed.sum():
                hit = float(b)
                break
        need.append(hit)
    res["budget_to_match_target_per_seed"] = need
    return res


def combos(s: dict, M: dict, ref_name: str, target_missed: np.ndarray) -> dict:
    out = {"target": f"{ref_name}, routed", "target_missed": int(target_missed.sum())}
    p_ref = M[ref_name][0][0]
    s3 = [p for p, _ in M[S3V]]
    bc = [p for p, _ in M["BERT C"]]
    for pol in SINGLE:
        out[f"{ref_name} | {pol}"] = evaluate([(pol, p_ref, None)], s, target_missed)
        out[f"S3-B4k | {pol}"] = evaluate([(pol, p, None) for p in s3], s, target_missed)
        out[f"BERT C | {pol}"] = evaluate([(pol, p, None) for p in bc], s, target_missed)
    for pol in PAIR:
        out[f"{ref_name} + BERT C | {pol}"] = evaluate([(pol, p_ref, p) for p in bc], s, target_missed)
        out[f"S3-B4k + BERT C | {pol}"] = evaluate([(pol, a, c) for a, c in zip(s3, bc)], s, target_missed)
    # The theoretical union: each model refers its own b% (up to 2b% LLM use in all): an upper bound.
    ub = {}
    for b in BUDGETS:
        m = []
        for a, c in zip(s3, bc):
            ca = ref_uncertain(a, b) | (a.argmax(1) == SCAM)
            cc = ref_uncertain(c, b) | (c.argmax(1) == SCAM)
            m.append(((s["y"] == SCAM) & ~(ca | cc)).sum())
        ub[f"{b:g}%"] = round(float(np.mean(m)), 2)
    out["upper bound: S3-B4k or BERT C catches (each at the budget, up to twice the LLM use)"] = ub
    return out


# ------------------------------------------------------------------ the residual pages

def ref_rank_pct(p: np.ndarray) -> np.ndarray:
    """The smallest budget (percent) at which each page is referred (uncertainty rule)."""
    order = np.argsort(p.max(1), kind="stable")
    rank = np.empty(len(p), dtype=int)
    rank[order] = np.arange(1, len(p) + 1)
    return rank / len(p) * 100


def status(p: np.ndarray, i: int, b: float) -> str:
    if ref_uncertain(p, b)[i]:
        return "LLM"
    return "local scam" if p[i].argmax() == SCAM else "missed"


def store_info(uuids: list[str]) -> dict:
    db = sqlite3.connect(f"file:{GAP_DB}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    info = {}
    for u in uuids:
        lab = db.execute("SELECT source, confidence, layers, human_verdict FROM labels WHERE uuid = ?", (u,)).fetchone()
        shot = db.execute("SELECT screenshot FROM snapshots WHERE uuid = ?", (u,)).fetchone()
        kit = db.execute("SELECT decision FROM decisions WHERE uuid = ? AND stage = 'kits'", (u,)).fetchone()
        layers = json.loads(lab["layers"]) if lab and lab["layers"] else []
        info[u] = {"label_source": lab["source"] if lab else "", "label_confidence": lab["confidence"] if lab else "",
                   "label_chain": [f"{x['layer']}: {x['category']} ({x['confidence']})" for x in layers],
                   "human_verdict": (lab["human_verdict"] or "") if lab else "",
                   "screenshot_stored": bool(shot and shot["screenshot"]), "kit_memory_decision": kit["decision"] if kit else ""}
    return info


def evidence(rec: dict, f: dict, tok) -> dict:
    plain = rec["plain"]
    head, _, body = plain.partition("\n---\n")
    lines = dict(line.split(": ", 1) for line in head.split("\n") if ": " in line)
    url = lines.get("url", "")
    n_tok = len(tok(plain, truncation=False)["input_ids"])
    return {
        "page_saved": bool(f.get("dom")), "visible_text_chars": int(f.get("text_len") or 0),
        "llm_text_chars": min(len(rec.get("full") or ""), 4000),
        "s3_text_head_reads_chars": min(int(f.get("text_len") or 0), 1500),
        "bert_tokens": n_tok, "bert_truncated": n_tok > 512,
        "url_has_path": "/" in url and url.split("/", 1)[1].strip("/") != "",
        "brand_line": lines.get("brand", "none").split(" | ")[0] != "none",
        "form_fields": int(f.get("inputs") or 0),
        "password_or_card_field": bool(f.get("password_field") or f.get("card_field")),
        "form_or_post_to_other_host": bool(f.get("form_other_host") or f.get("post_other_host")),
        "matcher_score": float(f.get("match_score") or 0), "matcher_lookalike": bool(f.get("match_lookalike")),
        "brand_in_title": bool(f.get("brand_in_title")), "intl_brand": bool(f.get("intl_brand")),
        "brand_or_form_rule": bool(rec.get("rule")),
        "domain_age_days": None if f.get("domain_age_days") is None or (isinstance(f.get("domain_age_days"), float) and math.isnan(f["domain_age_days"])) else float(f["domain_age_days"]),
        "redirect_from_other_host": bool(f.get("first_hop_other")), "in_tranco": bool(f.get("in_tranco")),
        "body_chars_in_bert_input": len(body)}


EVIDENCE_NOTE = {
    "S3": "hostname and registration numbers, brand matcher, title brand and lure words, domain and "
          "certificate age, TLS issuer, country, ASN, server, form flags, link and request counts, "
          "redirect flags; text head: title, description, the first 1,500 characters of visible text. "
          "No URL path, no trust signs, no screenshot.",
    "BERT C": "the 'plain' input, first 512 tokens: URL with path, title, description, brand line "
              "(claimed brand, official domain, relation), form line (fields, destination), visible text. "
              "No domain or certificate age, no ASN or country, no link hosts, no screenshot.",
    "reference label": "the batch LLM labeler (first layer, a second layer for unsure or sampled pages) "
                       "read the text evidence: hostname, URL path, domain age, certificate, country, "
                       "network, language, title, description, form fields and destinations, link "
                       "hosts, up to 4,000 characters of visible text. The batch requests have no image: "
                       "the gap labels were made without the screenshot.",
}


def residual(set_name: str, s: dict, M: dict, recs: list[dict], feats: list[dict], ref_name: str, tok) -> tuple[list, list]:
    scam = s["y"] == SCAM
    p_ref, t_ref = M[ref_name][0]
    ref_routed = route(p_ref, s["rule"], t_ref)
    target_caught = ref_routed != "drop"
    cand = {"S3-B4k": [p for p, _ in M[S3V]], "BERT C": [p for p, _ in M["BERT C"]]}
    miss10 = {k: np.array([~(ref_uncertain(p, 10) | (p.argmax(1) == SCAM)) for p in v]) for k, v in cand.items()}
    pick = scam & (~target_caught | miss10["S3-B4k"].any(0) | miss10["BERT C"].any(0))
    idx = np.where(pick)[0]
    uuids = [recs[i]["uuid"] for i in idx]
    st = store_info(uuids) if set_name == "gap" else {u: {} for u in uuids}
    camp = {g: f"K{n + 1:02d}" for n, g in enumerate(dict.fromkeys(s["group"][idx]))}
    ranks = {k: [ref_rank_pct(p) for p in v] for k, v in cand.items()}
    rank_ref = ref_rank_pct(p_ref)
    rows, private = [], []
    for n, i in enumerate(idx):
        maj = {k: int(miss10[k][:, i].sum()) for k in cand}
        if target_caught[i] and (maj["S3-B4k"] >= 2 or maj["BERT C"] >= 2):
            kind = "blocks the match: target catches, a candidate misses (2 or more seeds)"
        elif not target_caught[i] and (maj["S3-B4k"] <= 1 or maj["BERT C"] <= 1):
            kind = "recovered: target drops, a candidate catches (2 or more seeds)"
        elif not target_caught[i]:
            kind = "shared miss: target drops, both candidates miss"
        else:
            kind = "unstable: target catches, a candidate misses in 1 seed"
        row = {
            "page": f"{set_name[0].upper()}{n + 1:02d}", "kind": kind, "category": s["raw"][i],
            "lookalike_tier": s["tier"][i] or None, "campaign": camp[s["group"][i]],
            "campaign_scams_in_set": int((scam & (s["group"] == s["group"][i])).sum()),
            "campaign_seen_in_training": not bool(s["unseen"][i]),
            "target": {"routed": str(ref_routed[i]), "p_scam": round(float(p_ref[i, SCAM]), 4),
                       "referral_10%": status(p_ref, i, 10), "referred_from_budget_%": round(float(rank_ref[i]), 1)},
            **{k: {"status_10%": [status(p, i, 10) for p in v], "status_12.5%": [status(p, i, 12.5) for p in v],
                   "status_15%": [status(p, i, 15) for p in v],
                   "missed_seeds_10%": maj[k], "p_scam": [round(float(p[i, SCAM]), 4) for p in v],
                   "argmax": [["legit", "casino", "scam"][int(p[i].argmax())] for p in v],
                   "referred_from_budget_%": [round(float(r[i]), 1) for r in ranks[k]]}
               for k, v in cand.items()},
            "evidence": evidence(recs[i], feats[i], tok),
            **({k: v for k, v in st[uuids[n]].items()} if set_name == "gap" else {})}
        if set_name == "gap":
            row["screenshot_assessment"] = (
                "not needed for the reference label (made from text only); the visible text is thin, so "
                "the label rests on the hostname, form and metadata" if row["evidence"]["visible_text_chars"] < 200
                else "not needed for the reference label (made from text only)")
        rows.append(row)
        private.append({"page": row["page"], "uuid": uuids[n], "group": str(s["group"][i])})
    return rows, private


# ------------------------------------------------------------------ the lookalike diagnostic

SIGNALS = {
    "matcher score > 0": lambda f: (f.get("match_score") or 0) > 0,
    "matcher lookalike": lambda f: bool(f.get("match_lookalike")),
    "matcher queued": lambda f: bool(f.get("match_queued")),
    "brand in title": lambda f: bool(f.get("brand_in_title")),
    "international brand": lambda f: bool(f.get("intl_brand")),
    "password or card field": lambda f: bool(f.get("password_field") or f.get("card_field")),
    "form or POST to another host": lambda f: bool(f.get("form_other_host") or f.get("post_other_host")),
    "any form field": lambda f: (f.get("inputs") or 0) > 0,
    "thin text (< 200 characters)": lambda f: (f.get("text_len") or 0) < 200,
    "domain younger than 30 days": lambda f: (f.get("domain_age_days") or 1e9) < 30,
    "redirect from another host": lambda f: bool(f.get("first_hop_other")),
}


def lookalike_part(d: dict, sets: dict, M_gap: dict) -> dict:
    tiers = json.loads((R / "lookalike-review.json").read_text())
    by_uuid = {t["uuid"]: t for t in tiers}
    pos = {u: k for k, u in enumerate(d["uuids"])}
    rows, raw, rule = d["rows"], d["raw"], d["rule"]
    # S3 scores: October pages: the production-recipe out-of-fold scores (s3-v2 'oof'); gap: production S3.
    z = np.load(R / "s3-v2-predictions.npz", allow_pickle=True)
    prod = json.loads((R / "prod-s3-gap.json").read_text())
    p_all = np.concatenate([z["oof"], np.load(R / "prod-s3-gap-proba.npy")])
    routed = route(p_all, rule, prod["thresholds"])
    groups = {"lookalike L1": [], "lookalike L2": [], "lookalike L3": []}
    for u, t in by_uuid.items():
        groups[f"lookalike {t['tier']}"].append(pos[u])
    groups["phishing"] = list(np.where(raw == "phishing")[0])
    groups["other scams"] = list(np.where(raw == "other_scam")[0])
    groups["legit (benign and parked)"] = list(np.where(np.isin(raw, ("benign", "parked")))[0])
    out = {"note": "All 11,297 pages before the holdout (October stores and gap). S3 scores: out of fold "
                   "(production recipe) for October pages, production S3 for gap pages. Routed at the "
                   "production thresholds.", "signals_share": {}, "s3": {}}
    for g, ix in groups.items():
        ix = np.array(ix, dtype=int)
        out["signals_share"][g] = {"pages": len(ix), **{k: round(float(np.mean([fn(rows[i]) for i in ix])), 3)
                                                         for k, fn in SIGNALS.items()}}
        out["s3"][g] = {"pages": len(ix), "mean_p_scam": round(float(p_all[ix, SCAM].mean()), 3),
                        "standalone_scam": int((p_all[ix].argmax(1) == SCAM).sum()),
                        "routed_to_llm_or_kept": int((routed[ix] != "drop").sum()),
                        "brand_or_form_rule": int(rule[ix].sum())}
    # How specific is each signal? Share of pages with the signal that are lookalikes, scams, legit.
    leg = np.isin(raw, ("benign", "parked"))
    look = raw == "lookalike"
    out["signal_specificity"] = {}
    for k, fn in SIGNALS.items():
        has = np.array([fn(r) for r in rows])
        out["signal_specificity"][k] = {"pages_with_signal": int(has.sum()), "lookalike": int((has & look).sum()),
                                        "phishing_or_other_scam": int((has & np.isin(raw, ("phishing", "other_scam"))).sum()),
                                        "legit": int((has & leg).sum()), "casino": int((has & (raw == "gambling")).sum())}
    # Training exposure: lookalike pages in the time-train part and in the whole October store.
    tr_set = set(d["tr"].tolist())
    out["lookalike_pages_in_time_train"] = {tier: int(sum(1 for i in groups[f"lookalike {tier}"] if i in tr_set))
                                           for tier in ("L1", "L2", "L3")}
    # Evidence flags of the tier review, per tier.
    flags = {}
    for tier in ("L1", "L2", "L3"):
        ts = [t for t in tiers if t["tier"] == tier]
        keys = sorted({k for t in ts for k in (t["flags"] if isinstance(t["flags"], dict) else {})})
        flags[tier] = {"pages": len(ts), **{k: int(sum(bool(t["flags"].get(k)) for t in ts if isinstance(t["flags"], dict)))
                                            for k in keys}}
    out["tier_evidence_flags"] = flags
    # Gap scam AP by tier exclusion, for the three models of run 14 (original labels stay primary).
    s = sets["gap"]
    y = s["y"] == SCAM
    variants = {"original labels": np.ones(len(y), bool), "without L3": s["tier"] != "L3",
                "without L2 and L3": ~np.isin(s["tier"], ("L2", "L3"))}
    ap = {}
    for name, keep in variants.items():
        ap[name] = {"scams": int((y & keep).sum())}
        for m, runs in (("production S3", M_gap["production S3"]), ("S3-B4k", M_gap[S3V]), ("BERT C", M_gap["BERT C"])):
            ap[name][m] = round(float(np.mean([average_precision_score(y[keep], p[keep, SCAM]) for p, _ in runs])), 4)
    out["gap_scam_ap_by_tier_exclusion"] = ap
    # Lookalike recall by tier on the evaluation sets (majority of seeds), standalone / 10% / routed.
    rec = {}
    for set_name in ("gap", "october"):
        s = sets[set_name]
        M = M_gap if set_name == "gap" else overlap.models_for("october", S3V, s, "C")
        for tier in ("L1", "L2", "L3"):
            m = (s["raw"] == "lookalike") & (s["tier"] == tier)
            if not m.any():
                continue
            row = {"pages": int(m.sum())}
            for name, runs in M.items():
                for mode in ("standalone", "referral 10%", "routed"):
                    c = overlap.vote([overlap.caught_fn(mode)(p, s["rule"], t) for p, t in runs])["majority"]
                    row[f"{name} | {mode}"] = int((c & m).sum())
            rec[f"{set_name} {tier}"] = row
    out["lookalike_caught_by_tier"] = rec
    return out


def main() -> None:
    from transformers import AutoTokenizer
    sets = pc.eval_sets()
    d = s3_pp.prep()
    tok = AutoTokenizer.from_pretrained(DATA / "ckpt" / pc.run_name("C", 1))
    pos = {u: k for k, u in enumerate(d["uuids"])}
    gap = pp_eval.gap_pages()
    from common import load
    rows = load()
    oct_recs = [rows[i] for i in np.load(R / "ft-test-index.npy")]
    res = {"note": __doc__.split("\n\n")[0], "evidence_read_by_each_model": EVIDENCE_NOTE, "s3_variant": S3V}
    private = {}
    for set_name, recs, ref_name in (("gap", gap, "production S3"), ("october", oct_recs, "time-split S3")):
        s = sets[set_name]
        M = overlap.models_for(set_name, S3V, s, "C")
        p_ref, t_ref = M[ref_name][0]
        # Post-hoc form rule (found in the gap residual pages, so the gap result is descriptive only):
        # a password or card field, and a domain younger than 30 days or a form or POST to another host.
        f = [d["rows"][pos[r["uuid"]]] for r in recs]
        young = np.array([(lambda a: a == a and a < 30)(float(x.get("domain_age_days") if x.get("domain_age_days") is not None else "nan")) for x in f])
        cred = np.array([bool(x.get("password_field") or x.get("card_field")) for x in f])
        other = np.array([bool(x.get("form_other_host") or x.get("post_other_host")) for x in f])
        FORCED[("form", len(recs))] = cred & (young | other)
        # Post-hoc copy rule (clone_signal.py): most links go to one other site that the page names,
        # and the own domain is younger than 30 days.
        flags = np.load(R / "clone-signal-young.npy")
        FORCED[("copy", len(recs))] = np.array([bool(flags[pos[r["uuid"]]]) for r in recs])
        for rn in ("form", "copy"):
            res[f"{set_name} {rn} rule"] = {"pages_share": round(float(FORCED[(rn, len(recs))].mean()), 4),
                                            "scams": int((FORCED[(rn, len(recs))] & (s["y"] == SCAM)).sum())}
        target_missed = (s["y"] == SCAM) & (route(p_ref, s["rule"], t_ref) == "drop")
        res[f"{set_name} combos"] = combos(s, M, ref_name, target_missed)
        feats = [d["rows"][pos[r["uuid"]]] for r in recs]
        rws, prv = residual(set_name, s, M, recs, feats, ref_name, tok)
        res[f"{set_name} residual pages"] = rws
        private[set_name] = prv
        res[f"{set_name} target"] = {"model": ref_name, "routed_llm_share": round(float((route(p_ref, s["rule"], t_ref) == "llm").mean()), 4),
                                     "routed_missed_scams": int(target_missed.sum())}
        if set_name == "gap":
            M_gap = M
    res["lookalike"] = lookalike_part(d, sets, M_gap)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    OUT_PRIVATE.write_text(json.dumps(private, indent=1))
    print(f"wrote {OUT} and {OUT_PRIVATE}")


if __name__ == "__main__":
    main()
