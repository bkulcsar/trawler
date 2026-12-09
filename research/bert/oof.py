"""Join the 5 fold runs of finetune.py --fold and test them as live S3 is tested.

Out-of-fold (OOF) probabilities of all time-train pages give the thresholds, as the S3 inner
folds. The time-test probabilities are the geometric mean of the 5 fold models. Compared on the time test:

    S3          the S3 v2 reference (thresholds from its inner folds)
    BERT        the 5 fold models averaged, thresholds from their OOF probabilities
    average     (S3 + BERT) / 2, thresholds from the average of the two OOF probabilities
    cascade     S3 first; BERT decides again on the pages that S3 sends to the LLM (R6). The
                BERT thresholds come from the OOF pages that S3 sends to the LLM. cascade_0: the
                BERT stage may lose no scam of these OOF pages.

    research/.venv/Scripts/python research/bert/oof.py mmbert-base-plain-512
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, arrays, funnel, load, metrics  # noqa: E402
from trawler.classifier.model import choose_thresholds, route  # noqa: E402

R = DATA / "results"
S3 = R / "s3-v2-predictions.npz"


def best(p, y, rule) -> tuple[float, float]:
    """The LLM share at the thresholds of the test itself: no scam lost, and at most 1 lost."""
    return tuple(funnel(p, y, rule, thresholds=choose_thresholds(p, y, rule, max_scam_loss=k / 39))["all"]["llm_share"]
                 for k in (0.0, 1.5))


def line(name: str, p: np.ndarray, y, rule, t: dict) -> dict:
    f = funnel(p, y, rule, thresholds=t)["all"]
    m = metrics(p, y)
    b0, b1 = best(p, y, rule)
    print(f"{name:10s} scam AP {m['scam']['avg_precision']:.3f} AUC {m['scam']['auc']:.3f} | LLM {f['llm_share']:.3f} | "
          f"lost {f['scams_lost']}/{f['scams']} brand {f['brand_scams_lost']} | casino auto {f['casino_auto']} "
          f"wrong {f['casino_auto_wrong']} | best LLM, 0 lost {b0:.3f}, 1 lost {b1:.3f}")
    return {"metrics": m, "funnel": f, "best_llm_0_lost": b0, "best_llm_1_lost": b1, "thresholds": t}


def main() -> None:
    run = sys.argv[1]
    a = arrays(load())
    y, rule = a["y"], a["rule"]
    tr = np.where(a["time"] == "train")[0]
    z = np.load(S3)
    assert np.array_equal(z["tr"], tr)
    test = np.load(R / "ft-test-index.npy")
    assert np.array_equal(np.sort(z["te"]), np.sort(test))
    s3 = np.zeros((len(y), 3))
    s3[z["tr"]], s3[z["te"]] = z["inner"], z["p_late"]

    bert = np.full((len(y), 3), np.nan)
    tests = []
    for k in range(5):
        val = np.load(R / f"ft-{run}-f{k}-val-index.npy")
        bert[val] = np.load(R / f"ft-{run}-f{k}-val.npy")
        tests.append(np.load(R / f"ft-{run}-f{k}-test.npy"))
    assert not np.isnan(bert[tr]).any(), "a fold is missing"
    # The geometric mean (mean of the log probabilities) of the 5 fold models. The plain mean makes the
    # probabilities near 1.0 smaller, and the OOF thresholds (from single models) then drop too few
    # pages (time test: LLM share 44.7% with the plain mean, 36.7% with the geometric mean).
    g = np.exp(np.mean([np.log(np.clip(t, 1e-12, 1.0)) for t in tests], 0))
    bert[test] = g / g.sum(1, keepdims=True)

    yt, rt, ytr, rtr = y[test], rule[test], y[tr], rule[tr]
    out = {"run": run, "oof_train": {"metrics": metrics(bert[tr], ytr)}}
    print(f"{run}: OOF of {len(tr)} time-train pages, scam AP {out['oof_train']['metrics']['scam']['avg_precision']:.3f}"
          f" (S3 inner {metrics(s3[tr], ytr)['scam']['avg_precision']:.3f})")
    out["S3"] = line("S3", s3[test], yt, rt, choose_thresholds(s3[tr], ytr, rtr))
    out["BERT"] = line("BERT", bert[test], yt, rt, choose_thresholds(bert[tr], ytr, rtr))
    avg = (s3 + bert) / 2
    out["average"] = line("average", avg[test], yt, rt, choose_thresholds(avg[tr], ytr, rtr))

    # Cascade: S3 routes; on its "llm" pages, BERT may drop (or send to casino) again. The second
    # stage loses scams too, so also with no scam loss allowed in the BERT stage (max_scam_loss 0).
    t3 = out["S3"]["thresholds"]
    llm_tr = tr[route(s3[tr], rtr, t3) == "llm"]
    r3 = route(s3[test], rt, t3)
    scam = yt == 2
    for name, loss in (("cascade", 0.02), ("cascade_0", 0.0)):
        tb = choose_thresholds(bert[llm_tr], y[llm_tr], rule[llm_tr], max_scam_loss=loss)
        final = np.where(r3 == "llm", route(bert[test], rt, tb), r3)
        auto = final == "casino"
        c = out[name] = {"bert_thresholds": tb, "llm_share": float(np.mean(final == "llm")),
                         "s3_llm_share": float(np.mean(r3 == "llm")),
                         "scams_lost": int((scam & (final == "drop")).sum()),
                         "brand_scams_lost": int((scam & rt & (final == "drop")).sum()),
                         "casino_auto": int(auto.sum()), "casino_auto_wrong": int((auto & (yt != 1)).sum())}
        print(f"{name:10s} S3 LLM {c['s3_llm_share']:.3f} -> after BERT {c['llm_share']:.3f} | lost "
              f"{c['scams_lost']}/{int(scam.sum())} brand {c['brand_scams_lost']} | casino auto {c['casino_auto']} "
              f"wrong {c['casino_auto_wrong']}")
    (R / f"oof-{run}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
