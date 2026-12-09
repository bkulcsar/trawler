"""R5, quick check: an average of the S3 and the fine-tuned BERT probabilities on the time test.

S3: data/classifier/predictions.npz (inner = out-of-fold on the time-train pages, p_late = the time
test). BERT: the validation and test probabilities of finetune.py. The thresholds come from the
BERT validation pages only (S3 inner probabilities of the same pages are out-of-fold).
"best LLM": the LLM share at the thresholds of the test itself with no test scam lost (an upper
limit of the quality, the same rule for every model).

    research/.venv/Scripts/python research/bert/fuse.py mmbert-small-plain-512
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, arrays, funnel, load, metrics  # noqa: E402
from trawler.classifier.model import choose_thresholds  # noqa: E402

R = DATA / "results"


def main() -> None:
    run = sys.argv[1]
    a = arrays(load())
    z = np.load(sys.argv[2] if len(sys.argv) > 2 else "data/classifier/predictions.npz")
    tr, te = z["tr"], z["te"]
    val, test = np.load(R / f"ft-{run}-val-index.npy"), np.load(R / "ft-test-index.npy")
    assert np.array_equal(np.sort(te), np.sort(test)), "the time test differs"
    s3 = np.zeros((len(a["y"]), 3))
    s3[tr], s3[te] = z["inner"], z["p_late"]
    bert = np.zeros_like(s3)
    bert[val], bert[test] = np.load(R / f"ft-{run}-val.npy"), np.load(R / f"ft-{run}-test.npy")
    y, rule = a["y"], a["rule"]
    for name, wb in (("S3", 0.0), ("BERT", 1.0), ("avg 0.5", 0.5), ("avg 0.3 BERT", 0.3), ("avg 0.7 BERT", 0.7)):
        p = (1 - wb) * s3 + wb * bert
        t = choose_thresholds(p[val], y[val], rule[val])
        f = funnel(p[test], y[test], rule[test], thresholds=t)["all"]
        m = metrics(p[test], y[test])
        # The same rule for every model: the thresholds from the test itself, no test scam lost.
        o = funnel(p[test], y[test], rule[test],
                   thresholds=choose_thresholds(p[test], y[test], rule[test], max_scam_loss=0.0))["all"]
        o1 = funnel(p[test], y[test], rule[test],
                    thresholds=choose_thresholds(p[test], y[test], rule[test], max_scam_loss=1.5 / 39))["all"]
        print(f"{name:13s} scam AP {m['scam']['avg_precision']:.3f} AUC {m['scam']['auc']:.3f} | LLM "
              f"{f['llm_share']:.3f} | lost {f['scams_lost']}/{f['scams']} brand {f['brand_scams_lost']} | "
              f"casino auto {f['casino_auto']} wrong {f['casino_auto_wrong']} | best LLM, 0 lost {o['llm_share']:.3f}, 1 lost {o1['llm_share']:.3f}")


if __name__ == "__main__":
    main()
