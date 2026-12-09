"""Phase 2, run 2: the frozen October configurations on the gap pages (23 November to 8 December).

Three configurations, frozen before the gap data is read (FROZEN-gap.json):

    S3          S3 v2 trained on the 5,665 time-train pages, thresholds from its inner folds
                (the October reference: 35.9% of the time test to the LLM).
    cascade     S3 first; on the pages that S3 sends to the LLM, the 5 mmBERT-base `plain` fold
                models (geometric mean) decide again with their own thresholds (October: 31.4%).
    average     (S3 + mmBERT-base) / 2 with the thresholds of the averaged OOF scores (October: 35.3%).

Steps (each step refuses to run if an earlier one is missing):

    freeze      record the configurations, thresholds and file hashes (no gap data is read)
    replay      the October time test again: from the stored probabilities, and from the rebuilt
                fold models (finetune.py --fold k --tag rebuild --save)
    export      the gap pages of a backfill store: coverage, eligibility, model inputs
    score       S3 and the 5 fold models on the eligible gap pages (and S3 on the time test again)
    eval        the 3 configurations on the same gap pages, thresholds fixed

    PYTHONPATH=. research/.venv/Scripts/python research/bert/gap.py freeze
    PYTHONPATH=. research/.venv/Scripts/python research/bert/gap.py export --store data/gap.db

The gap ends before HOLDOUT_START: pages at or after it are never read (HOLDOUT.md).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, HOLDOUT_START, arrays, load  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, route  # noqa: E402

R = DATA / "results"
GAP = DATA / "gap"
FROZEN = Path(__file__).parent / "FROZEN-gap.json"
RUN = "mmbert-base-plain-512"
REBUILD = "mmbert-base-plain-512-rebuild"
CKPT = DATA / "ckpt"
GAP_START = "2026-11-23T02:17:12Z"      # after the last exported page (first_scan 2026-11-23T02:17:11Z)
OCTOBER = {"S3": 0.3592, "cascade": 0.3143, "average": 0.3528}   # README, "5 folds" table
BOOT = 2000
CONFIGS = ("S3", "cascade", "average")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def geo_mean(ps: list[np.ndarray]) -> np.ndarray:
    """The geometric mean of the fold models, normalized (oof.py)."""
    g = np.exp(np.mean([np.log(np.clip(p, 1e-12, 1.0)) for p in ps], 0))
    return g / g.sum(1, keepdims=True)


def october(run: str = RUN) -> dict:
    """The October probabilities: S3 (inner folds + time test) and BERT (OOF + geometric mean)."""
    a = arrays(load())
    y, rule = a["y"], a["rule"]
    tr = np.where(a["time"] == "train")[0]
    te = np.load(R / "ft-test-index.npy")
    z = np.load(R / "s3-v2-predictions.npz")
    assert np.array_equal(z["tr"], tr) and np.array_equal(np.sort(z["te"]), np.sort(te))
    s3 = np.zeros((len(y), 3))
    s3[z["tr"]], s3[z["te"]] = z["inner"], z["p_late"]
    bert = np.full((len(y), 3), np.nan)
    tests = []
    for k in range(5):
        bert[np.load(R / f"ft-{run}-f{k}-val-index.npy")] = np.load(R / f"ft-{run}-f{k}-val.npy")
        tests.append(np.load(R / f"ft-{run}-f{k}-test.npy"))
    assert not np.isnan(bert[tr]).any()
    bert[te] = geo_mean(tests)
    return {"y": y, "rule": rule, "tr": tr, "te": te, "s3": s3, "bert": bert, "group": a["group"]}


def thresholds(o: dict) -> dict:
    """The thresholds of the 3 configurations, from the training pages only (oof.py)."""
    y, rule, tr = o["y"], o["rule"], o["tr"]
    t3 = choose_thresholds(o["s3"][tr], y[tr], rule[tr])
    avg = (o["s3"] + o["bert"]) / 2
    t_avg = choose_thresholds(avg[tr], y[tr], rule[tr])
    llm_tr = tr[route(o["s3"][tr], rule[tr], t3) == "llm"]
    t_casc = choose_thresholds(o["bert"][llm_tr], y[llm_tr], rule[llm_tr], max_scam_loss=0.02)
    return {"S3": t3, "average": t_avg, "cascade_bert": t_casc}


def routes(s3: np.ndarray, bert: np.ndarray, rule: np.ndarray, t: dict) -> dict[str, np.ndarray]:
    """The final route of each page under each configuration, and the S3 route inside the cascade."""
    r3 = route(s3, rule, t["S3"])
    casc = np.where(r3 == "llm", route(bert, rule, t["cascade_bert"]), r3)
    avg = route((s3 + bert) / 2, rule, t["average"])
    return {"S3": r3, "cascade": casc, "average": avg}


# ---------------------------------------------------------------------------------------------- freeze

def freeze(_args) -> None:
    if FROZEN.exists():
        sys.exit(f"{FROZEN} exists: the configurations are frozen. Delete it only to start again.")
    o = october()
    t = thresholds(o)
    stored = json.loads((R / f"oof-{RUN}.json").read_text())
    assert t["S3"] == stored["S3"]["thresholds"] and t["average"] == stored["average"]["thresholds"]
    assert t["cascade_bert"] == stored["cascade"]["bert_thresholds"]
    files = [R / "s3-v2-predictions.npz", R / "ft-test-index.npy", DATA / "dataset.jsonl.gz",
             DATA / "fulltext.jsonl.gz"]
    for k in range(5):
        files += [R / f"ft-{RUN}-f{k}-{x}.npy" for x in ("val", "val-index", "test")]
    code = [Path(__file__).parent / n for n in ("finetune.py", "s3_ablation.py", "oof.py", "common.py", "export.py",
                                                  "fulltext.py")]
    code += [Path("trawler/classifier/model.py"), Path("trawler/classifier/features.py"),
             Path("trawler/classifier/records.py"), Path("trawler/classifier/dataset.py")]
    out = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rule": "Frozen before any gap page is read. The gap evaluation uses these thresholds unchanged.",
        "gap": {"start": GAP_START, "end_excluded": HOLDOUT_START,
                "eligible": "first_scan in [start, end), random language search, final label (not unsure, not "
                            "filter_sample), hostname not in the earlier stores, group without a page before start"},
        "configurations": {
            "S3": {"model": "S3 v2 (FunnelModel, feature version 2) fitted on the 5,665 time-train pages: "
                            "HistGradientBoosting (max_iter 300, learning_rate 0.06, max_leaf_nodes 15, "
                            "l2 1.0, balanced, random_state 1) over the S3 features + the 3 out-of-fold scores "
                            "of the 1,500-character text model (char_wb 3-5, hashing 2^20, TF-IDF sublinear, "
                            "LogisticRegression C 4 balanced; GroupKFold 5 seed 1). Reproduced by "
                            "s3_ablation.trees + fit_head('text') on (time-train, scored pages).",
                   "thresholds": t["S3"], "october_llm_share": OCTOBER["S3"]},
            "cascade": {"model": "S3 route first; on S3 'llm' pages the BERT route replaces it.",
                        "bert": "5 mmBERT-base fold models (finetune.py mmbert-base --fold k: plain form, 512 "
                                "tokens, 2 epochs, lr 5e-5, batch 16, micro 8, seed 1, 4 threads, S3 weights), "
                                "softmax, geometric mean of the 5, normalized",
                        "bert_thresholds": t["cascade_bert"], "s3_thresholds": t["S3"],
                        "threshold_rule": "choose_thresholds(max_scam_loss 0.02) on the OOF BERT scores of the "
                                          "time-train pages that S3 sends to the LLM",
                        "october_llm_share": OCTOBER["cascade"]},
            "average": {"model": "(S3 + BERT) / 2, the same S3 and BERT as above",
                        "thresholds": t["average"], "october_llm_share": OCTOBER["average"]},
        },
        "routing": "trawler.classifier.model.route: drop (LEGIT >= drop, or >= drop_brand on brand-rule pages), "
                   "then casino (CASINO >= casino, pages without the brand rule only), else llm",
        "sha256": {str(p).replace("\\", "/"): sha256(p) for p in files + code},
        "fold_models": "not saved in October; rebuilt with finetune.py --tag rebuild --save. Accepted only if the "
                       "rebuilt October probabilities give the same routes (replay).",
    }
    FROZEN.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"frozen -> {FROZEN}")


# ---------------------------------------------------------------------------------------------- replay

def summary(r: np.ndarray, y: np.ndarray) -> dict:
    scam = y == SCAM
    return {"pages": len(y), "llm": int((r == "llm").sum()), "llm_share": round(float(np.mean(r == "llm")), 4),
            "scams": int(scam.sum()), "scams_dropped": int((scam & (r == "drop")).sum()),
            "scams_casino": int((scam & (r == "casino")).sum()),
            "casino_auto": int((r == "casino").sum()), "casino_wrong": int(((r == "casino") & (y != CASINO)).sum()),
            "casino_wrong_legit": int(((r == "casino") & (y == LEGIT)).sum())}


def replay(_args) -> None:
    frozen = json.loads(FROZEN.read_text())
    t = {"S3": frozen["configurations"]["S3"]["thresholds"],
         "average": frozen["configurations"]["average"]["thresholds"],
         "cascade_bert": frozen["configurations"]["cascade"]["bert_thresholds"]}
    out = {}
    for name, run in (("stored", RUN), ("rebuilt", REBUILD)):
        if name == "rebuilt" and not all((R / f"ft-{REBUILD}-f{k}-test.npy").exists() for k in range(5)):
            print("rebuilt fold models: not complete yet")
            continue
        o = october(run)
        te, y, rule = o["te"], o["y"][o["te"]], o["rule"][o["te"]]
        rt = routes(o["s3"][te], o["bert"][te], rule, t)
        out[name] = {c: summary(rt[c], y) for c in CONFIGS}
        if name == "stored":
            for c in CONFIGS:
                assert out[name][c]["llm_share"] == OCTOBER[c], (c, out[name][c]["llm_share"])
            base = rt
        else:
            ref = october(RUN)
            diff = {"oof_max_abs": float(np.abs(o["bert"][o["tr"]] - ref["bert"][o["tr"]]).max()),
                    "test_max_abs": float(np.abs(o["bert"][te] - ref["bert"][te]).max())}
            t_new = thresholds(o)
            diff["thresholds_equal"] = t_new == t
            diff["route_changes"] = {c: int((rt[c] != base[c]).sum()) for c in CONFIGS}
            out["rebuilt_vs_stored"] = diff
        for c in CONFIGS:
            print(f"{name:8s} {c:8s} {out[name][c]}")
    if "rebuilt_vs_stored" in out:
        print("rebuilt vs stored:", out["rebuilt_vs_stored"])
    (R / "gap-replay.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- export

def coverage(store: Path) -> dict:
    """Sampling and label coverage of the gap store (counts only, no host names)."""
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    q = lambda sql: db.execute(sql).fetchall()  # noqa: E731
    tables = {r[0] for r in q("SELECT name FROM sqlite_master WHERE type = 'table'")}
    out = {"windows": dict(q("SELECT CASE WHEN done IS NULL THEN 'open' WHEN note = 'expired' THEN 'expired' "
                             "WHEN note = 'truncated' THEN 'truncated' ELSE 'searched' END, COUNT(*) FROM windows "
                             "GROUP BY 1")),
           "window_period": q("SELECT MIN(start_at), MAX(end_at) FROM windows")[0],
           "sites_by_state": dict(q("SELECT state, COUNT(*) FROM sites GROUP BY 1")),
           "sites_by_source": dict(q("SELECT source, COUNT(*) FROM sites GROUP BY 1")),
           "labels_by_category": dict(q("SELECT category, COUNT(*) FROM labels GROUP BY 1")),
           "labels_by_sample": dict(q("SELECT COALESCE(sample, ''), COUNT(*) FROM labels GROUP BY 1")),
           "open_jobs": q("SELECT COUNT(*) FROM jobs WHERE done IS NULL")[0][0]}
    if "verdicts" in tables:
        out["verdict_errors"] = q("SELECT COUNT(*) FROM verdicts WHERE COALESCE(error, '') != ''")[0][0]
    out["first_scan_range"] = q("SELECT MIN(first_scan), MAX(first_scan) FROM sites")[0]
    return out


def export_gap(args) -> None:
    if not FROZEN.exists():
        sys.exit("freeze first")
    from export import DBS, brand_line, path_of, page_text  # noqa: F401  (the same input form)
    from trawler import evidence
    from trawler.classifier import dataset, features
    from trawler.classifier.records import arrays as rec_arrays, build
    from trawler.pack import load as load_pack
    from trawler.stages.filter import Filter

    store = Path(args.store)
    GAP.mkdir(parents=True, exist_ok=True)
    cov = coverage(store)
    db = sqlite3.connect(f"file:{store}?mode=ro", uri=True)
    sealed = db.execute("SELECT COUNT(*) FROM sites WHERE first_scan >= ?", (HOLDOUT_START,)).fetchone()[0]
    if sealed:   # HOLDOUT.md: the holdout pages are not read (the grouping would read them)
        sys.exit(f"the store has {sealed} pages at or after {HOLDOUT_START}: use a store that ends before it")
    recs = build(DBS + [store])
    old = {r["uuid"] for r in build(DBS)}
    rows, _, y, _, groups, rule, rnd = rec_arrays(recs)
    fs = np.array([r["first_scan"] for r in recs])
    new = np.array([r["uuid"] not in old for r in recs])
    in_gap = new & (fs >= GAP_START) & (fs < HOLDOUT_START)
    seen = set(groups[fs < GAP_START])
    eligible = in_gap & rnd & np.array([g not in seen for g in groups])
    elig = {"new_pages_in_store": int(new.sum()), "in_gap": int(in_gap.sum()),
            "in_gap_random": int((in_gap & rnd).sum()),
            "in_gap_random_seen_group": int((in_gap & rnd & ~eligible).sum()),
            "eligible": int(eligible.sum()),
            "before_gap_new": int((new & (fs < GAP_START)).sum())}
    print("coverage:", json.dumps(cov, indent=1, default=str))
    print("eligibility:", elig)

    limit = evidence.TEXT_LIMIT          # the plain form: the default limit (export.py)
    evidence.TEXT_LIMIT = 10 ** 9        # the full text: no limit (fulltext.py); the limit is the last step
    flt = Filter(load_pack("hu"))
    brands = {b.id: b for b in flt.matcher.wl.brands}
    pages = {p.uuid: p for p in dataset.load(DBS + [store], with_content=False)}
    by_name = {p.name: p for p in DBS + [store]}

    def inputs(r: dict) -> tuple[str, str]:
        """The `plain` input (export.py) and the full text (fulltext.py) of one page."""
        p = pages[r["uuid"]]
        snap = dataset.load_snapshot(by_name[p.store], p.uuid)
        pt = page_text(snap.html, p.hostname) if snap.html else None
        reg = p.site.get("registered_domain") or p.hostname
        f = dict(r["f"], **features.trust_features(pt.trust if pt else None, p.hostname, reg))
        ins = (pt.inputs if pt else []) or []
        form_to = ("other host" if f.get("form_other_host") else "same site") if ins else "no form"
        head = [f"url: {p.hostname}{path_of(p.site.get('url') or '')}",
                f"title: {p.site.get('title') or ''}",
                f"description: {(pt.description if pt else '') or 'none'}",
                brand_line(p.hostname, f, flt, brands),
                f"form: {', '.join(ins[:12]) or 'none'} | posts to: {form_to}"]
        body = (pt.text[:limit] if pt else "") or "(no saved page)"
        return "\n".join(head + ["---", body]), (pt.text if pt else "")

    # The same input form: the code above gives the exported texts of 60 October pages exactly.
    plain_old = {r["uuid"]: r["plain"] for r in load()}
    full_old = {}
    with gzip.open(DATA / "fulltext.jsonl.gz", "rt", encoding="utf-8") as h:
        for line in h:
            x = json.loads(line)
            full_old[x["uuid"]] = x["text"]
    by_uuid = {r["uuid"]: r for r in recs}
    sample = np.random.default_rng(3).choice(sorted(plain_old), 60, replace=False)
    bad = sum(inputs(by_uuid[u]) != (plain_old[u], full_old[u]) for u in sample)
    print(f"input form check: {60 - bad} of 60 October pages give the same texts")
    if bad:
        sys.exit("the input form differs from the October export: stop")

    idx = np.where(eligible)[0]
    with gzip.open(GAP / "gap.jsonl.gz", "wt", encoding="utf-8") as h:
        for i in idx:
            r = recs[i]
            plain, full = inputs(r)
            h.write(json.dumps({
                "uuid": r["uuid"], "y": int(y[i]), "label": r["label"], "raw": r["raw"], "source": r["source"],
                "group": int(groups[i]), "rule": bool(rule[i]), "first_scan": r["first_scan"],
                "plain": plain, "full": full, "f": rows[i]}, ensure_ascii=False) + "\n")
    meta = {"store": str(store), "store_sha256": sha256(store), "coverage": cov, "eligibility": elig,
            "labels": dict(Counter(f"{recs[i]['label']}/{recs[i]['raw']}/{recs[i]['source']}" for i in idx))}
    (GAP / "gap-meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(f"{len(idx)} eligible gap pages -> {GAP / 'gap.jsonl.gz'}")


# ---------------------------------------------------------------------------------------------- score

def read_gap() -> list[dict]:
    with gzip.open(GAP / "gap.jsonl.gz", "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def accepted() -> None:
    """The rebuilt fold models are used only if they give the October routes (replay)."""
    path = R / "gap-replay.json"
    rep = json.loads(path.read_text()) if path.exists() else {}
    d = rep.get("rebuilt_vs_stored")
    if not d:
        sys.exit("replay the rebuilt fold models first")
    if not d["thresholds_equal"] or any(d["route_changes"].values()):
        sys.exit(f"the rebuilt fold models do not reproduce October: {d}. Resolve or document this first.")


def score(args) -> None:
    import phase1
    import s3_ablation as abl
    from export import DBS
    from sklearn.feature_extraction.text import HashingVectorizer
    from trawler.classifier.model import TEXT_FEATURES
    from trawler.classifier.records import arrays as rec_arrays, build

    accepted()
    gap = read_gap()
    n_gap = len(gap)
    # S3: the October model (fitted on the time-train pages), on the time test again and the gap pages.
    rows, _, y, w, groups, _, _ = rec_arrays(build(DBS))
    d = phase1.Data()
    assert np.array_equal(y, d.y)
    texts = abl.texts(1500)
    for g in gap:
        head = g["plain"].split("\n---\n", 1)[0].split("\n")
        desc = head[2].removeprefix("description: ")
        texts.append("\n".join([head[1].removeprefix("title: "), "" if desc == "none" else desc, g["full"][:1500]]))
    rows_all = list(rows) + [g["f"] for g in gap]
    y_all = np.concatenate([y, [g["y"] for g in gap]])
    w_all = np.concatenate([w, np.ones(n_gap)])
    groups_all = np.concatenate([groups, -1 - np.arange(n_gap)])
    gi = len(y) + np.arange(n_gap)
    H = np.concatenate([d.te, gi])
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=TEXT_FEATURES, alternate_sign=False,
                           dtype=np.float32)
    X = hv.transform(texts)
    oof, pred = abl.fit_head("text", X, y_all, w_all, groups_all, d.tr, H)
    p = abl.trees(rows_all, y_all, w_all, d.tr, H, [oof], [pred], True)
    s3_te, s3_gap = p[:len(d.te)], p[len(d.te):]
    same = np.array_equal(s3_te, d.s3[d.te])
    print(f"S3 on the time test: {'the same' if same else 'NOT the same'} as October "
          f"(max difference {np.abs(s3_te - d.s3[d.te]).max():.2e})")
    if not same:
        sys.exit("the S3 model does not reproduce October: stop")

    # BERT: the 5 rebuilt fold models, each first checked on 32 time-test pages against its own
    # October probabilities from the rebuild run (the saved weights load correctly).

    import finetune
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    rows_old = load()
    folds, secs = [], []
    check = d.te[:32]
    for k in range(5):
        path = CKPT / f"{REBUILD}-f{k}"
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32)
        texts_k = [rows_old[i]["plain"] for i in check] + [g["plain"] for g in gap]
        ids = tok(texts_k, truncation=True, max_length=512)["input_ids"]
        enc = {"input_ids": ids, "pad": tok.pad_token_id or 0}
        n_tokens = [len(x) for x in ids]
        ref = np.load(R / f"ft-{REBUILD}-f{k}-test.npy")[:32]
        got = finetune.predict(model, enc, np.arange(len(check)), n_tokens)
        diff = float(np.abs(got - ref).max())
        print(f"fold {k}: saved model vs rebuild run, 32 time-test pages: max difference {diff:.2e}")
        if diff > 1e-4:
            sys.exit(f"fold {k}: the saved model does not give the rebuild probabilities")
        t0 = time.time()
        folds.append(finetune.predict(model, enc, len(check) + np.arange(n_gap), n_tokens))
        secs.append((time.time() - t0) / max(n_gap, 1))
        del model
    bert_gap = geo_mean(folds)
    np.savez(GAP / "gap-probs.npz", s3=s3_gap, bert=bert_gap, **{f"fold{k}": f for k, f in enumerate(folds)},
             uuid=np.array([g["uuid"] for g in gap]))
    print(f"scores -> {GAP / 'gap-probs.npz'}; BERT {np.mean(secs):.3f} s/page per fold model on the Dev Box "
          f"({args.threads} threads)")


# ---------------------------------------------------------------------------------------------- eval

def ci(v: list[float]) -> list[float]:
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def evaluate(_args) -> None:
    import phase1

    frozen = json.loads(FROZEN.read_text())
    t = {"S3": frozen["configurations"]["S3"]["thresholds"],
         "average": frozen["configurations"]["average"]["thresholds"],
         "cascade_bert": frozen["configurations"]["cascade"]["bert_thresholds"]}
    gap = read_gap()
    z = np.load(GAP / "gap-probs.npz")
    assert list(z["uuid"]) == [g["uuid"] for g in gap]
    y = np.array([g["y"] for g in gap])
    rule = np.array([g["rule"] for g in gap])
    group = np.array([g["group"] for g in gap])
    s3, bert = z["s3"], z["bert"]
    rt = routes(s3, bert, rule, t)
    scam = y == SCAM
    n = len(y)
    by = {c: rt[c] != "llm" for c in CONFIGS}            # decided without the LLM
    out = {"pages": n, "scams": int(scam.sum()), "scam_campaigns": len(set(group[scam])),
           "casino_pages": int((y == CASINO).sum()), "brand_rule_scams": int((scam & rule).sum()),
           "configs": {}, "cases": []}
    for c in CONFIGS:
        sm = summary(rt[c], y)
        sm["scams_bypassed"] = sm["scams_dropped"] + sm["scams_casino"]
        sm["calls_saved_per_1000_vs_S3"] = round(1000 * (by[c].sum() - by["S3"].sum()) / n, 1)
        sm["scams_newly_missed_vs_S3"] = int((scam & by[c] & ~by["S3"]).sum())
        sm["scams_recovered_vs_S3"] = int((scam & ~by[c] & by["S3"]).sum())
        sm["brand_rule_scams_bypassed"] = int((scam & rule & by[c]).sum())
        out["configs"][c] = sm
    out["configs"]["cascade"]["scams_lost_at_bert_stage"] = int((scam & (rt["S3"] == "llm") & by["cascade"]).sum())
    out["configs"]["cascade"]["bert_stage_pages"] = int((rt["S3"] == "llm").sum())

    # Paired group bootstrap (whole campaigns / groups resampled, thresholds fixed).
    rng = np.random.default_rng(7)
    diffs = {f"{c} - S3": {"llm_share_points": [], "scams_bypassed": [], "false_casino": []}
             for c in ("cascade", "average")}
    for _ in range(BOOT):
        i = phase1.boot_idx(group, rng)
        for c in ("cascade", "average"):
            dd = diffs[f"{c} - S3"]
            dd["llm_share_points"].append(100 * (np.mean(rt[c][i] == "llm") - np.mean(rt["S3"][i] == "llm")))
            dd["scams_bypassed"].append(int((scam[i] & by[c][i]).sum() - (scam[i] & by["S3"][i]).sum()))
            dd["false_casino"].append(int(((rt[c][i] == "casino") & (y[i] != CASINO)).sum()
                                          - ((rt["S3"][i] == "casino") & (y[i] != CASINO)).sum()))
    out["bootstrap_95"] = {k: {m: ci(v) for m, v in dd.items()} for k, dd in diffs.items()}

    # The cases where a candidate and S3 disagree on a scam or on a casino decision (no host names).
    for i in np.where(scam | (y != CASINO) & np.any([rt[c] == "casino" for c in CONFIGS], 0))[0]:
        rs = {c: str(rt[c][i]) for c in CONFIGS}
        if len(set(rs.values())) == 1 and not (scam[i] and by["S3"][i]):
            continue
        g = gap[i]
        out["cases"].append({"uuid8": g["uuid"][:8], "label": g["label"], "raw": g["raw"], "source": g["source"],
                             "brand_rule": bool(rule[i]), "routes": rs,
                             "legit_s3": round(float(s3[i, LEGIT]), 6), "legit_bert": round(float(bert[i, LEGIT]), 6),
                             "casino_s3": round(float(s3[i, CASINO]), 4), "casino_bert": round(float(bert[i, CASINO]), 4)})
    (R / "gap-eval.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"pages {n}, scams {out['scams']} ({out['scam_campaigns']} campaigns), casino {out['casino_pages']}")
    for c in CONFIGS:
        print(f"  {c:8s} {out['configs'][c]}")
    print("bootstrap:", out["bootstrap_95"])
    for case in out["cases"]:
        print("  case:", case)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("freeze", "replay", "export", "score", "eval"))
    ap.add_argument("--store", help="export: the gap backfill store")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    {"freeze": freeze, "replay": replay, "export": export_gap, "score": score, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
