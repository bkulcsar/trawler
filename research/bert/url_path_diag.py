"""URL-path diagnostic: did the BERT arms learn the PhreshPhish URL-path shortcut? Inference only.

In both international PhreshPhish subsets, most benign URLs have a path and most phishing URLs do
not (4k: 93% and 34%; 20k: 91% and 41%). The BERT input ("plain") starts with "url: host/path", so
arms B, C and D saw the full path in stage 1. Arm A (Trawler only) never saw PhreshPhish: it is the
control.

Models: the 12 final checkpoints (A, B, C, D x seeds 1-3; A1 = the locked rebuild-f2). The stage-1
directories keep only the encoder, so the stage-1 classifiers cannot be scored.

Pages and input variants (only the URL line changes):
  pp        PhreshPhish rows that no stage 1 trained on: the D held-out rows that are not in the
            training part of the 4k subset (397 rows). Original, and host only for path rows,
            host + "/index.html" for root rows.
  val       the fold-2 validation pages (development data). Path pages: host only.
  october   the October time test; gap: the gap pages. Path pages: host only.
  root set  root pages of October and gap (all scams, every legit page that any model calls scam,
            and 300 random legit pages): host + "/index.html" (a neutral path, secondary test).
The saved original probabilities are checked against a new forward pass on 32 pages per model.

    PYTHONPATH=. research/.venv/Scripts/python research/bert/url_path_diag.py score --threads 4
    ... url_path_diag.py summary
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pp_eval  # noqa: E402
from common import DATA, load  # noqa: E402
from pp_compare import run_name  # noqa: E402
from trawler.classifier.model import CASINO, LEGIT, SCAM  # noqa: E402

R = DATA / "results"
OUT = R / "url-path"
SUMMARY = Path(__file__).parent / "summary" / "url-path-diag.json"
ARMS, SEEDS = ("A", "B", "C", "D"), (1, 2, 3)
ADD = "/index.html"


def url_of(plain: str) -> str:
    return plain.split("\n", 1)[0].removeprefix("url: ")


def has_path(plain: str) -> bool:
    u = url_of(plain)
    return "/" in u and bool(u.split("/", 1)[1].strip("/"))


def with_url(plain: str, url: str) -> str:
    first, _, rest = plain.partition("\n")
    assert first.startswith("url: ")
    return f"url: {url}\n{rest}"


def host_only(plain: str) -> str:
    return with_url(plain, url_of(plain).split("/", 1)[0])


def add_path(plain: str) -> str:
    return with_url(plain, url_of(plain).split("/", 1)[0] + ADD)


def pp_rows() -> list[dict]:
    def rd(p):
        with gzip.open(p, "rt", encoding="utf-8") as h:
            return [json.loads(line) for line in h]
    d, i4 = rd(DATA / "phreshphish_intl_d.jsonl.gz"), rd(DATA / "phreshphish_intl.jsonl.gz")
    o = list(range(len(d)))
    random.Random(0).shuffle(o)                     # transfer.cmd_stage1: the same held-out rows for every seed
    o4 = list(range(len(i4)))
    random.Random(0).shuffle(o4)
    train4 = {r["uuid"] for r in i4} - {i4[k]["uuid"] for k in o4[:250]}
    return [d[k] for k in sorted(o[:500]) if d[k]["uuid"] not in train4]


def page_sets() -> dict:
    rows = load()
    te = np.load(R / "ft-test-index.npy")
    val = np.load(R / f"ft-{run_name('B', 1)}-val-index.npy")
    gap = pp_eval.gap_pages()
    pp = pp_rows()
    return {"pp": {"plain": [r["plain"] for r in pp], "y": np.array([r["y"] for r in pp])},
            "val": {"plain": [rows[i]["plain"] for i in val], "y": np.array([rows[i]["y"] for i in val]), "idx": val},
            "october": {"plain": [rows[i]["plain"] for i in te], "y": np.array([rows[i]["y"] for i in te]),
                        "raw": np.array([rows[i]["raw"] or "" for i in te]),
                        "group": np.array([rows[i]["group"] for i in te])},
            "gap": {"plain": [g["plain"] for g in gap], "y": np.array([g["y"] for g in gap]),
                    "raw": np.array([g["raw"] or "" for g in gap]), "group": np.array([g["group"] for g in gap])}}


def saved(run: str, name: str) -> np.ndarray:
    if name == "val":
        return np.load(R / f"ft-{run}-val.npy")
    if name == "october":
        return np.load(R / f"ft-{run}-test.npy")
    return pp_eval.gap_proba(run, pp_eval.gap_pages(), 4)


def root_set(S: dict) -> dict:
    """October + gap root pages: all scams, every legit page called scam by a model, 300 random legit."""
    out = {}
    rng = np.random.default_rng(0)
    for name in ("october", "gap"):
        s = S[name]
        root = np.array([not has_path(p) for p in s["plain"]])
        fp = np.zeros(len(s["y"]), dtype=bool)
        for arm in ARMS:
            for seed in SEEDS:
                fp |= (s["y"] == LEGIT) & (saved(run_name(arm, seed), name).argmax(1) == SCAM)
        legit_root = np.where(root & (s["y"] == LEGIT) & ~fp)[0]
        pick = root & ((s["y"] == SCAM) | fp)
        pick[rng.choice(legit_root, 300, replace=False)] = True
        out[name] = np.where(pick)[0]
    return out


def cmd_score(args) -> None:
    import finetune
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    S = page_sets()
    roots = root_set(S)
    for arm in ARMS:
        for seed in SEEDS:
            run = run_name(arm, seed)
            path = OUT / f"{arm}{seed}.npz"
            if path.exists():
                continue
            ck = DATA / "ckpt" / run
            tok = AutoTokenizer.from_pretrained(ck)
            model = AutoModelForSequenceClassification.from_pretrained(ck, dtype=torch.float32)

            def score(texts: list[str]) -> np.ndarray:
                if not texts:
                    return np.zeros((0, 3))
                ids = tok(texts, truncation=True, max_length=512)["input_ids"]
                return finetune.predict(model, {"input_ids": ids, "pad": tok.pad_token_id or 0},
                                        np.arange(len(ids)), [len(x) for x in ids])
            res, check = {}, {}
            for name in ("val", "october", "gap"):
                s = S[name]
                ref = saved(run, name)
                got = score(s["plain"][:32])
                check[name] = float(np.abs(got - ref[:32]).max())
                if check[name] > 1e-4:
                    sys.exit(f"{run} {name}: the checkpoint does not give its saved probabilities ({check[name]:.2e})")
                hp = np.where([has_path(p) for p in s["plain"]])[0]
                res[f"{name}_path_idx"] = hp
                res[f"{name}_host_only"] = score([host_only(s["plain"][i]) for i in hp])
                if name in roots:
                    ri = roots[name]
                    res[f"{name}_root_idx"] = ri
                    res[f"{name}_add_path"] = score([add_path(s["plain"][i]) for i in ri])
            pp = S["pp"]["plain"]
            res["pp_orig"] = score(pp)
            res["pp_variant"] = score([host_only(p) if has_path(p) else add_path(p) for p in pp])
            np.savez(path, **res, check=json.dumps(check))
            print(f"{arm}{seed}: done; check {check}", flush=True)


def cmd_summary(args) -> None:
    S = page_sets()
    out = {"note": "Inference only. Original URL against host only (path pages) and host + a neutral path "
                   "'/index.html' (root pages). Counts are pages; 'flips' are changes of the argmax decision.",
           "subset_path_share": {"4k": {"benign": 0.93, "phishing": 0.344}, "20k": {"benign": 0.91, "phishing": 0.409}},
           "pp_rows": {f"{a}_{b}": c for (a, b), c in Counter(
               ("phishing" if y == SCAM else "benign", "path" if has_path(p) else "root")
               for p, y in zip(S["pp"]["plain"], S["pp"]["y"])).items()},
           "models": {}}
    pp_path = np.array([has_path(p) for p in S["pp"]["plain"]])
    pp_y = S["pp"]["y"]
    for arm in ARMS:
        for seed in SEEDS:
            run = run_name(arm, seed)
            z = np.load(OUT / f"{arm}{seed}.npz")
            m = {}
            po, pv = z["pp_orig"], z["pp_variant"]
            for lab, cls in (("benign", LEGIT), ("phishing", SCAM)):
                for kind, mask in (("path_to_host_only", pp_path), ("root_to_added_path", ~pp_path)):
                    k = mask & (pp_y == cls)
                    m[f"pp_{lab}_{kind}"] = {
                        "rows": int(k.sum()),
                        "mean_p_scam": [round(float(po[k, SCAM].mean()), 4), round(float(pv[k, SCAM].mean()), 4)],
                        "called_scam": [int((po[k].argmax(1) == SCAM).sum()), int((pv[k].argmax(1) == SCAM).sum())]}
            m["pp_accuracy"] = [round(float(np.mean(np.where(po[:, SCAM] > po[:, LEGIT], SCAM, LEGIT) == pp_y)), 4),
                                round(float(np.mean(np.where(pv[:, SCAM] > pv[:, LEGIT], SCAM, LEGIT) == pp_y)), 4)]
            for name in ("val", "october", "gap"):
                s = S[name]
                ref = saved(run, name)
                hp = z[f"{name}_path_idx"]
                ho = z[f"{name}_host_only"]
                y = s["y"][hp]
                ro, rv = ref[hp].argmax(1), ho.argmax(1)
                leg, sc = y == LEGIT, y == SCAM
                e = {"path_pages": int(len(hp)), "legit": int(leg.sum()), "scams": int(sc.sum()),
                     "mean_p_scam_legit": [round(float(ref[hp][leg, SCAM].mean()), 4), round(float(ho[leg, SCAM].mean()), 4)],
                     "false_scam_on_legit": [int((leg & (ro == SCAM)).sum()), int((leg & (rv == SCAM)).sum())],
                     "scams_caught": [int((sc & (ro == SCAM)).sum()), int((sc & (rv == SCAM)).sum())],
                     "flips_to_scam": int(((ro != SCAM) & (rv == SCAM)).sum()),
                     "flips_from_scam": int(((ro == SCAM) & (rv != SCAM)).sum())}
                full = ref.argmax(1)
                root = np.array([not has_path(p) for p in s["plain"]])
                e["all_false_scam_on_legit_root_vs_path"] = [int(((s["y"] == LEGIT) & root & (full == SCAM)).sum()),
                                                             int(((s["y"] == LEGIT) & ~root & (full == SCAM)).sum())]
                if name != "val":
                    ph = (s["y"] == SCAM) & np.isin(s["raw"], ("phishing", "lookalike"))
                    e["missed_phish_lookalike_root_vs_path"] = [int((ph & root & (full != SCAM)).sum()),
                                                                int((ph & ~root & (full != SCAM)).sum())]
                    ri = z[f"{name}_root_idx"]
                    ap = z[f"{name}_add_path"]
                    yr = s["y"][ri]
                    rl, rs = yr == LEGIT, yr == SCAM
                    fo, fa = full[ri], ap.argmax(1)
                    e["root_add_path"] = {
                        "pages": int(len(ri)), "legit": int(rl.sum()), "scams": int(rs.sum()),
                        "mean_p_scam_legit": [round(float(ref[ri][rl, SCAM].mean()), 4), round(float(ap[rl, SCAM].mean()), 4)],
                        "mean_p_scam_scams": [round(float(ref[ri][rs, SCAM].mean()), 4), round(float(ap[rs, SCAM].mean()), 4)],
                        "false_scam_on_legit": [int((rl & (fo == SCAM)).sum()), int((rl & (fa == SCAM)).sum())],
                        "scams_caught": [int((rs & (fo == SCAM)).sum()), int((rs & (fa == SCAM)).sum())],
                        "false_casino_on_legit": [int((rl & (fo == CASINO)).sum()), int((rl & (fa == CASINO)).sum())]}
                m[name] = e
            out["models"][f"{arm}{seed}"] = m
    # Arm means: the shift of p(scam) on PhreshPhish rows, and of false scam calls on the Trawler sets.
    am = {}
    for arm in ARMS:
        ms = [out["models"][f"{arm}{s}"] for s in SEEDS]

        def mean(f):
            return round(float(np.mean([f(m) for m in ms])), 4)
        am[arm] = {
            "pp_benign_path_to_host_only_delta_p_scam": mean(lambda m: m["pp_benign_path_to_host_only"]["mean_p_scam"][1]
                                                         - m["pp_benign_path_to_host_only"]["mean_p_scam"][0]),
            "pp_phishing_path_to_host_only_delta_p_scam": mean(lambda m: m["pp_phishing_path_to_host_only"]["mean_p_scam"][1]
                                                           - m["pp_phishing_path_to_host_only"]["mean_p_scam"][0]),
            "pp_phishing_root_to_added_path_delta_p_scam": mean(lambda m: m["pp_phishing_root_to_added_path"]["mean_p_scam"][1]
                                                            - m["pp_phishing_root_to_added_path"]["mean_p_scam"][0]),
            "pp_benign_called_scam_host_only_minus_orig": mean(lambda m: m["pp_benign_path_to_host_only"]["called_scam"][1]
                                                           - m["pp_benign_path_to_host_only"]["called_scam"][0]),
            "pp_phishing_caught_added_path_minus_orig": mean(lambda m: m["pp_phishing_root_to_added_path"]["called_scam"][1]
                                                         - m["pp_phishing_root_to_added_path"]["called_scam"][0]),
            **{f"{n}_legit_path_delta_p_scam": mean(lambda m, n=n: m[n]["mean_p_scam_legit"][1] - m[n]["mean_p_scam_legit"][0])
               for n in ("val", "october", "gap")},
            **{f"{n}_false_scam_path_pages_host_only_minus_orig": mean(lambda m, n=n: m[n]["false_scam_on_legit"][1]
                                                                       - m[n]["false_scam_on_legit"][0])
               for n in ("val", "october", "gap")},
            **{f"{n}_root_legit_add_path_delta_p_scam": mean(lambda m, n=n: m[n]["root_add_path"]["mean_p_scam_legit"][1]
                                                             - m[n]["root_add_path"]["mean_p_scam_legit"][0])
               for n in ("october", "gap")},
            **{f"{n}_root_false_scam_add_path_minus_orig": mean(lambda m, n=n: m[n]["root_add_path"]["false_scam_on_legit"][1]
                                                                - m[n]["root_add_path"]["false_scam_on_legit"][0])
               for n in ("october", "gap")},
            **{f"{n}_root_scams_caught_add_path_minus_orig": mean(lambda m, n=n: m[n]["root_add_path"]["scams_caught"][1]
                                                                  - m[n]["root_add_path"]["scams_caught"][0])
               for n in ("october", "gap")}}
    out["arm_means"] = am
    SUMMARY.write_text(json.dumps(out, indent=1))
    print(json.dumps(am, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "summary"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"score": cmd_score, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
