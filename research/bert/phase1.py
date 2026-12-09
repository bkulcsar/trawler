"""Phase 1 analyses of the BERT research, from the saved predictions (no new training).

    diagnose    the threshold transfer: prevalence and class weights, single models against the
                5-model geometric mean, thresholds fitted on held-out ensemble scores
                (cross-fitting on the time test), the noise of few scams, seed variation
    compare     the main comparisons against S3 on the time test: operating points, paired
                group bootstrap intervals, coverage-risk curves, categories, newly missed scams,
                human-labelled pages
    ab          the Hungarian PhreshPhish A/B pilot (A: Trawler only, B: plus the clean rows)
    final       the Phase 1 candidates side by side (needs s3_ablation.py eval first)

    research/.venv/Scripts/python research/bert/phase1.py diagnose
    research/.venv/Scripts/python research/bert/phase1.py compare
    research/.venv/Scripts/python research/bert/phase1.py ab

All the numbers are on the time test (now a development benchmark, see HOLDOUT.md). "False blocks"
are pages that the router labels casino automatically but that are not casino pages. Output:
data/research/bert/results/phase1-<command>.json. Scam hostnames stay out of the output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, arrays, load  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM, choose_thresholds, funnel_stats, route  # noqa: E402

R = DATA / "results"
BOOT = 2000
SCAM_CATS = ("phishing", "lookalike", "other_scam")


# ---------------------------------------------------------------- data

class Data:
    def __init__(self) -> None:
        rows = load()
        a = arrays(rows)
        self.rows = rows
        self.y, self.rule, self.group = a["y"], a["rule"], a["group"]
        self.raw = np.array([r["raw"] for r in rows])
        self.source = np.array([r["source"] for r in rows])
        self.w = a["weight"]
        self.tr = np.where(a["time"] == "train")[0]
        self.te = np.load(R / "ft-test-index.npy")
        z = np.load(R / "s3-v2-predictions.npz")
        assert np.array_equal(z["tr"], self.tr)
        self.s3 = np.zeros((len(rows), 3))
        self.s3[z["tr"]], self.s3[z["te"]] = z["inner"], z["p_late"]

    def folds(self, run: str) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """OOF probabilities, the 5 fold models' test probabilities, the 5 validation indexes."""
        p = np.full((len(self.y), 3), np.nan)
        tests, vals = [], []
        for k in range(5):
            v = np.load(R / f"ft-{run}-f{k}-val-index.npy")
            p[v] = np.load(R / f"ft-{run}-f{k}-val.npy")
            tests.append(np.load(R / f"ft-{run}-f{k}-test.npy"))
            vals.append(v)
        assert not np.isnan(p[self.tr]).any()
        return p, tests, vals

    def single(self, run: str) -> tuple[np.ndarray, np.ndarray]:
        """A single-split run: (validation index, validation proba) and the test proba."""
        return (np.load(R / f"ft-{run}-val-index.npy"), np.load(R / f"ft-{run}-val.npy")), np.load(R / f"ft-{run}-test.npy")


def geo(ps: list[np.ndarray]) -> np.ndarray:
    g = np.exp(np.mean([np.log(np.clip(p, 1e-12, 1.0)) for p in ps], 0))
    return g / g.sum(1, keepdims=True)


# ---------------------------------------------------------------- measures

def point(p: np.ndarray, y: np.ndarray, rule: np.ndarray, t: dict) -> dict:
    f = funnel_stats(p, y, rule, t)
    return {"llm": f["llm_share"], "lost": f["scams_lost"], "brand_lost": f["brand_scams_lost"],
            "false_blocks": f["casino_auto_wrong"], "casino_auto": f["casino_auto"], "scams": f["scams"]}


def oracle(p: np.ndarray, y: np.ndarray, rule: np.ndarray, lost: int) -> float:
    """The lowest LLM share with at most `lost` scams lost: thresholds from the test itself."""
    n = (y == SCAM).sum()
    return funnel_stats(p, y, rule, choose_thresholds(p, y, rule, max_scam_loss=(lost + 0.5) / n))["llm_share"]


def curve(p: np.ndarray, y: np.ndarray, rule: np.ndarray, t: dict) -> list[tuple[float, int]]:
    """Coverage-risk: one drop limit for all pages, the casino limit of t. For each number of scams
    lost (0 to 8): the lowest LLM share."""
    casino = (~rule) & (p[:, CASINO] >= t["casino"])
    scam_pl = np.sort(p[y == SCAM, LEGIT])[::-1]
    out = []
    for k in range(9):
        lim = np.nextafter(scam_pl[k], np.inf) if k < len(scam_pl) else 0.0
        drop = p[:, LEGIT] >= lim
        out.append((round(float(np.mean(~drop & ~casino)), 4), k))
    return out


def at_share(p: np.ndarray, y: np.ndarray, rule: np.ndarray, t: dict, share: float) -> int:
    """Scams lost when one drop limit sends `share` of the pages to the LLM (casino limit of t)."""
    casino = (~rule) & (p[:, CASINO] >= t["casino"])
    cand = np.sort(p[~casino, LEGIT])[::-1]      # drop the pages with the highest P(legit) first
    n_drop = max(0, int(round(len(p) * (1 - share))) - int(casino.sum()))
    if n_drop == 0:
        return 0
    lim = cand[min(n_drop, len(cand)) - 1]
    return int(((y == SCAM) & (p[:, LEGIT] >= lim)).sum())


def ap(p: np.ndarray, y: np.ndarray) -> float:
    return round(float(average_precision_score(y == SCAM, p[:, SCAM])), 4)


def boot_idx(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One resample of whole groups."""
    u, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(u))]
    pick = rng.integers(0, len(u), len(u))
    return np.concatenate([members[g] for g in pick])


def paired_boot(d: Data, cands: dict[str, tuple[np.ndarray, dict]], pairs: list[tuple[str, str]]) -> dict:
    """95% intervals (group bootstrap of the test pages, the thresholds fixed) of LLM share, scams
    lost, false blocks and scams lost at 25% LLM share (one drop limit), and of the paired differences."""
    rng = np.random.default_rng(7)
    te, y, rule = d.te, d.y[d.te], d.rule[d.te]
    probs = {n: p[te] if len(p) == len(d.y) else p for n, (p, _) in cands.items()}
    routes = {n: route(probs[n], rule, t) for n, (_, t) in cands.items()}
    scam, notcas = y == SCAM, y != CASINO
    stats = {n: [] for n in routes}
    diffs = {f"{a} - {b}": [] for a, b in pairs}
    for _ in range(BOOT):
        i = boot_idx(d.group[te], rng)
        v = {n: (np.mean(r[i] == "llm"), int((scam[i] & (r[i] == "drop")).sum()),
                 int(((r[i] == "casino") & notcas[i]).sum()),
                 at_share(probs[n][i], y[i], rule[i], cands[n][1], 0.25)) for n, r in routes.items()}
        for n in routes:
            stats[n].append(v[n])
        for a, b in pairs:
            diffs[f"{a} - {b}"].append(tuple(np.subtract(v[a], v[b])))

    def ci(x: list) -> dict:
        x = np.array(x, dtype=float)
        lo, hi = np.percentile(x, [2.5, 97.5], axis=0)
        return {k: [round(float(lo[j]), 4), round(float(hi[j]), 4)]
                for j, k in enumerate(("llm", "lost", "false_blocks", "lost_at_25"))}

    return {"single": {n: ci(v) for n, v in stats.items()}, "paired": {n: ci(v) for n, v in diffs.items()}}


def categories(d: Data, p: np.ndarray, t: dict) -> dict:
    """Per raw category of the time test: pages, and what the router does with them."""
    te = d.te
    pt, y, rule, raw = p[te] if len(p) == len(d.y) else p, d.y[te], d.rule[te], d.raw[te]
    r = route(pt, rule, t)
    out = {}
    for c in np.unique(raw):
        m = raw == c
        row = {"pages": int(m.sum()), "llm": int((r[m] == "llm").sum()), "drop": int((r[m] == "drop").sum()),
               "casino_auto": int((r[m] == "casino").sum())}
        if c in SCAM_CATS:   # AP of this kind of scam against all the non-scam pages
            keep = m | (y != SCAM)
            row["ap"] = round(float(average_precision_score(m[keep], pt[keep, SCAM])), 4)
            row["recall"] = round(1 - row["drop"] / row["pages"], 4)
        out[str(c)] = row
    return out


def missed_vs_s3(d: Data, p: np.ndarray, t: dict, t3: dict) -> list[dict]:
    """Test scams that the candidate drops but S3 sends to the LLM (no hostnames)."""
    te = d.te
    pt = p[te] if len(p) == len(d.y) else p
    rc, r3 = route(pt, d.rule[te], t), route(d.s3[te], d.rule[te], t3)
    out = []
    for j in np.where((d.y[te] == SCAM) & (rc == "drop") & (r3 != "drop"))[0]:
        i = te[j]
        out.append({"uuid": d.rows[i]["uuid"], "raw": str(d.raw[i]), "brand_rule": bool(d.rule[i]),
                    "label_source": str(d.source[i]), "p_legit": round(float(pt[j, LEGIT]), 6),
                    "s3_p_legit": round(float(d.s3[i, LEGIT]), 6)})
    return out


def describe(d: Data, name: str, p: np.ndarray, t: dict) -> dict:
    te = d.te
    pt = p[te] if len(p) == len(d.y) else p
    y, rule = d.y[te], d.rule[te]
    out = {"ap": ap(pt, y), **point(pt, y, rule, t), "oracle_llm_0_lost": oracle(pt, y, rule, 0),
           "oracle_llm_1_lost": oracle(pt, y, rule, 1), "curve": curve(pt, y, rule, t),
           "lost_at_share": {s: at_share(pt, y, rule, t, s) for s in (0.20, 0.25, 0.30, 0.35, 0.40)}}
    print(f"{name:28s} AP {out['ap']:.3f} | live LLM {out['llm']:.3f} lost {out['lost']}/{out['scams']} "
          f"brand {out['brand_lost']} false blocks {out['false_blocks']} | oracle 0 lost {out['oracle_llm_0_lost']:.3f}"
          f" 1 lost {out['oracle_llm_1_lost']:.3f} | lost at 25%/30%/35%: {out['lost_at_share'][0.25]}/"
          f"{out['lost_at_share'][0.30]}/{out['lost_at_share'][0.35]}")
    return out


# ---------------------------------------------------------------- commands

def diagnose(d: Data) -> dict:
    out: dict = {}
    y, tr, te = d.y, d.tr, d.te

    # 1. Prevalence and the class weights.
    def share(idx, weight=None):
        w = np.ones(len(idx)) if weight is None else weight
        return [round(float(w[y[idx] == c].sum() / w.sum()), 4) for c in (LEGIT, CASINO, SCAM)]
    counts = np.bincount(y[tr], minlength=3)
    class_w = len(tr) / (3 * counts)
    eff = class_w[y[tr]] * d.w[tr]
    rnd = np.array([r["random"] for r in d.rows])
    out["prevalence"] = {
        "train_pages": share(tr), "train_label_weighted": share(tr, d.w[tr]),
        "train_effective_in_loss": share(tr, eff),
        "test_pages": share(te), "train_random_pages": share(tr[rnd[tr]]),
        "order": "legit, casino, scam"}
    print("prevalence (legit, casino, scam):", out["prevalence"])

    # 2. Single fold models against the geometric mean, with the OOF thresholds.
    run = "mmbert-base-plain-512"
    oof, tests, vals = d.folds(run)
    t_oof = choose_thresholds(oof[tr], y[tr], d.rule[tr])
    yt, rt = y[te], d.rule[te]
    rows = {}
    for k, pk in enumerate(tests):
        t_own = choose_thresholds(oof[vals[k]], y[vals[k]], d.rule[vals[k]])
        rows[f"fold {k}, OOF thresholds"] = point(pk, yt, rt, t_oof)
        rows[f"fold {k}, own fold thresholds"] = point(pk, yt, rt, t_own)
        rows[f"fold {k}, oracle 0 / 1 lost"] = [oracle(pk, yt, rt, 0), oracle(pk, yt, rt, 1)]
    g, m = geo(tests), np.mean(tests, 0)
    rows["geometric mean, OOF thresholds"] = point(g, yt, rt, t_oof)
    rows["plain mean, OOF thresholds"] = point(m, yt, rt, t_oof)
    rows["geometric mean, oracle 0 / 1 lost"] = [oracle(g, yt, rt, 0), oracle(g, yt, rt, 1)]
    # Where the drop limit falls: the P(legit) quantiles of the test legit pages.
    rows["drop limit (OOF)"] = t_oof["drop"]
    rows["legit test pages at or above the drop limit: single models"] = [
        round(float(np.mean(pk[yt == LEGIT, LEGIT] >= t_oof["drop"])), 4) for pk in tests]
    rows["... geometric mean"] = round(float(np.mean(g[yt == LEGIT, LEGIT] >= t_oof["drop"])), 4)
    rows["... plain mean"] = round(float(np.mean(m[yt == LEGIT, LEGIT] >= t_oof["drop"])), 4)
    rows["OOF legit pages at or above the drop limit"] = round(float(np.mean(oof[tr][y[tr] == LEGIT, LEGIT] >= t_oof["drop"])), 4)
    out["single_vs_ensemble"] = rows
    for k, v in rows.items():
        print(f"  {k}: {v}")

    # 3. Prior correction (the loss saw `train_effective_in_loss`, the traffic has `test_pages`).
    prior_tr = np.array(out["prevalence"]["train_effective_in_loss"])
    prior_live = np.array(out["prevalence"]["train_pages"])

    def correct(p):
        q = p * (prior_live / prior_tr)
        return q / q.sum(1, keepdims=True)
    t_c = choose_thresholds(correct(oof[tr]), y[tr], d.rule[tr])
    out["prior_corrected"] = {"geometric mean": point(correct(g), yt, rt, t_c)}
    print("  prior corrected, geometric mean:", out["prior_corrected"])

    # 4. Thresholds fitted on held-out ensemble scores: cross-fitting on the time test (2 halves of
    #    the groups, 50 times). The same for S3, for a fair comparison.
    def crossfit(p):
        res = []
        for s in range(50):
            gk = GroupKFold(2, shuffle=True, random_state=s)
            llm = lost = fb = 0
            for a, b in gk.split(p, yt, d.group[te]):
                t = choose_thresholds(p[a], yt[a], rt[a])
                f = point(p[b], yt[b], rt[b], t)
                llm += f["llm"] * len(b)
                lost += f["lost"]
                fb += f["false_blocks"]
            res.append((llm / len(yt), lost, fb))
        r = np.array(res)
        return {"llm_mean": round(float(r[:, 0].mean()), 4), "llm_range": [round(float(r[:, 0].min()), 4), round(float(r[:, 0].max()), 4)],
                "lost_mean": round(float(r[:, 1].mean()), 2), "lost_range": [int(r[:, 1].min()), int(r[:, 1].max())],
                "false_blocks_mean": round(float(r[:, 2].mean()), 2)}
    out["crossfit_on_test"] = {"BERT geometric mean": crossfit(g), "S3": crossfit(d.s3[te])}
    print("  thresholds from held-out test halves:", out["crossfit_on_test"])

    # 5. The noise of few scams: group bootstrap of the OOF pages for the threshold choice.
    rng = np.random.default_rng(3)
    res = {"BERT": [], "S3": []}
    for _ in range(300):
        i = tr[boot_idx(d.group[tr], rng)]
        for name, p_tr, p_te in (("BERT", oof, g), ("S3", d.s3, d.s3[te])):
            f = point(p_te, yt, rt, choose_thresholds(p_tr[i], y[i], d.rule[i]))
            res[name].append((f["llm"], f["lost"]))
    out["threshold_bootstrap"] = {}
    for name, v in res.items():
        v = np.array(v)
        out["threshold_bootstrap"][name] = {
            "llm_p5_p50_p95": [round(float(x), 4) for x in np.percentile(v[:, 0], [5, 50, 95])],
            "lost_p5_p50_p95": [float(x) for x in np.percentile(v[:, 1], [5, 50, 95])]}
    print("  OOF-bootstrap of the thresholds:", out["threshold_bootstrap"])

    # 6. Seed variation of the single-split runs (thresholds from their own validation part).
    seeds = {}
    for model in ("mmbert-base", "mmbert-small"):
        for s in ("", "-s2", "-s3"):
            name = f"{model}-plain-512{s}"
            (vi, pv), pt = d.single(name)
            t = choose_thresholds(pv, y[vi], d.rule[vi])
            seeds[name] = {"val_scams": int((y[vi] == SCAM).sum()), "ap": ap(pt, yt), **point(pt, yt, rt, t),
                           "oracle_0": oracle(pt, yt, rt, 0), "oracle_1": oracle(pt, yt, rt, 1)}
            print(f"  {name:26s} {seeds[name]}")
    out["seeds"] = seeds
    return out


def compare(d: Data) -> dict:
    y, tr, te = d.y, d.tr, d.te
    yt, rt = y[te], d.rule[te]
    t3 = choose_thresholds(d.s3[tr], y[tr], d.rule[tr])
    oof, tests, _ = d.folds("mmbert-base-plain-512")
    g = geo(tests)
    t_b = choose_thresholds(oof[tr], y[tr], d.rule[tr])
    bert = oof.copy()
    bert[te] = g
    avg = (d.s3 + bert) / 2
    t_a = choose_thresholds(avg[tr], y[tr], d.rule[tr])
    # The cascade as one router: S3 first, then BERT on the S3 "llm" pages.
    llm_tr = tr[route(d.s3[tr], d.rule[tr], t3) == "llm"]
    t_c = choose_thresholds(bert[llm_tr], y[llm_tr], d.rule[llm_tr])

    out = {"S3 (production recipe)": describe(d, "S3 (production recipe)", d.s3, t3),
           "BERT 5 folds": describe(d, "BERT 5 folds", bert, t_b),
           "average": describe(d, "average", avg, t_a)}
    r3 = route(d.s3[te], rt, t3)
    final = np.where(r3 == "llm", route(g, rt, t_c), r3)
    out["cascade"] = {"llm": round(float(np.mean(final == "llm")), 4),
                      "lost": int(((yt == SCAM) & (final == "drop")).sum()),
                      "false_blocks": int(((final == "casino") & (yt != CASINO)).sum())}
    print("cascade", out["cascade"])

    cands = {"S3": (d.s3, t3), "BERT": (bert, t_b), "average": (avg, t_a)}
    out["bootstrap"] = paired_boot(d, cands, [("BERT", "S3"), ("average", "S3")])
    print("bootstrap", json.dumps(out["bootstrap"]["paired"]))
    out["categories"] = {n: categories(d, p, t) for n, (p, t) in cands.items()}
    out["newly_missed_vs_s3"] = {n: missed_vs_s3(d, p, t, t3) for n, (p, t) in cands.items() if n != "S3"}
    # The human-labelled test pages (held out from training and tuning).
    h = d.source[te] == "human"
    out["human_test_pages"] = {"pages": int(h.sum()), "scams": int(((yt == SCAM) & h).sum())}
    for n, (p, t) in cands.items():
        pt = p[te]
        r = route(pt, rt, t)
        out["human_test_pages"][n] = {"lost": int(((yt == SCAM) & h & (r == "drop")).sum()),
                                      "llm": int((h & (r == "llm")).sum())}
    print("human-labelled test pages", out["human_test_pages"])
    for n, c in out["categories"].items():
        print(n, c)
    return out


def ab(d: Data) -> dict:
    """A: mmbert-small, Trawler only (seed 1, and seeds 2 and 3 for the noise); B: plus the clean
    Hungarian PhreshPhish rows (seed 1). The same validation part, the same thresholds rule."""
    y, tr, te = d.y, d.tr, d.te
    yt, rt = y[te], d.rule[te]
    t3 = choose_thresholds(d.s3[tr], y[tr], d.rule[tr])
    out = {"S3 (production recipe)": describe(d, "S3 (production recipe)", d.s3, t3)}
    cands = {"S3": (d.s3[te], t3)}
    runs = {"A": "mmbert-small-plain-512", "A seed 2": "mmbert-small-plain-512-s2",
            "A seed 3": "mmbert-small-plain-512-s3", "B": "mmbert-small-plain-512+phreshphish_hu_clean"}
    for name, run in runs.items():
        (vi, pv), pt = d.single(run)
        if name == "B":
            va = np.load(R / f"ft-{runs['A']}-val-index.npy")
            assert np.array_equal(vi, va), "B must use the validation part of A"
        t = choose_thresholds(pv, y[vi], d.rule[vi])
        out[name] = describe(d, name, pt, t)
        out[name]["categories"] = categories(d, pt, t)
        out[name]["newly_missed_vs_s3"] = missed_vs_s3(d, pt, t, t3)
        cands[name] = (pt, t)
    out["bootstrap"] = paired_boot(d, cands, [("B", "A"), ("A", "S3"), ("B", "S3"), ("A seed 2", "A")])
    print("bootstrap", json.dumps(out["bootstrap"]["paired"]))
    out["categories_S3"] = categories(d, d.s3, t3)
    return out


def final(d: Data) -> dict:
    """The candidates of Phase 1 side by side, with paired intervals against S3 and BERT."""
    y, tr = d.y, d.tr
    t3 = choose_thresholds(d.s3[tr], y[tr], d.rule[tr])
    oof, tests, _ = d.folds("mmbert-base-plain-512")
    bert = oof.copy()
    bert[d.te] = geo(tests)
    z = np.load(DATA / "s3abl" / "probs.npz")
    cands = {"S3": d.s3, "BERT": bert, "text full alone": z["head textfull alone"],
             "S3 full + emb": z["S3 full + emb"], "average": (d.s3 + bert) / 2}
    cands = {n: (p, choose_thresholds(p[tr], y[tr], d.rule[tr])) for n, p in cands.items()}
    out = {n: describe(d, n, p, t) for n, (p, t) in cands.items()}
    out["bootstrap"] = paired_boot(d, cands, [("BERT", "S3"), ("text full alone", "S3"), ("text full alone", "BERT"),
                                              ("S3 full + emb", "S3"), ("average", "S3")])
    for k, v in out["bootstrap"]["paired"].items():
        print(f"  {k}: {v}")
    out["categories"] = {n: categories(d, p, t) for n, (p, t) in cands.items()}
    out["newly_missed_vs_s3"] = {n: missed_vs_s3(d, p, t, t3) for n, (p, t) in cands.items() if n != "S3"}
    return out


def main() -> None:
    cmd = sys.argv[1]
    d = Data()
    out = {"diagnose": diagnose, "compare": compare, "ab": ab, "final": final}[cmd](d)
    (R / f"phase1-{cmd}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
