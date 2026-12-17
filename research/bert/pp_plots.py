"""Coverage-risk curves from a pp_compare.py summary (phase 2, run 12).

Coverage = the share of pages that stays local (the most confident ones); the rest goes to the LLM.
Four small panels: rows October and gap, columns missed scams and error rate on the local pages.
Each arm: the mean over its three seeds (line) and the seed range (band). Production S3 on the gap.
Static PNG for the README; the numbers are in the summary JSON and in the README tables.

    research/.venv/Scripts/python research/bert/pp_plots.py --summary research/bert/summary/pp-compare-run12.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette, slots 1 to 5 in fixed order (validated: adjacent pairs, light mode).
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "S3": "#ee7fac"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent / "summary" / "pp-coverage-risk.png"))
    args = ap.parse_args()
    d = json.loads(Path(args.summary).read_text())
    arms = sorted({k[0] for k in d["models"]})
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for r, (k, title) in enumerate((("october", "October test (1,896 pages, 39 scams)"),
                                    ("gap", "Gap traffic (3,204 pages, 47 scams)"))):
        for c, (metric, ylab, scale) in enumerate((("missed_scams", "Missed scams on local pages", 1),
                                                   ("error_rate", "Error rate on local pages (%)", 100))):
            ax = axes[r, c]
            ends = []
            for arm in arms + (["S3"] if k == "gap" else []):
                if arm == "S3":
                    cr = d["production_s3_gap"]["coverage_risk"]
                    ys = np.array([cr[metric]]) * scale
                else:
                    crs = [d["models"][f"{arm}{s}"][k]["coverage_risk"] for s in (1, 2, 3)]
                    ys = np.array([cr[metric] for cr in crs]) * scale
                x = np.array(d["models"]["A1"][k]["coverage_risk"]["coverage"]) * 100
                mean = ys.mean(0)
                if len(ys) > 1:
                    ax.fill_between(x, ys.min(0), ys.max(0), color=COLORS[arm], alpha=0.12, linewidth=0)
                ax.plot(x, mean, color=COLORS[arm], linewidth=2, linestyle="--" if arm == "S3" else "-",
                        label="Production S3" if arm == "S3" else f"{arm} (mean of 3 seeds)")
                ends.append([mean[-1], arm])
            # Direct labels at the right end, pushed apart so that they do not collide.
            ends.sort()
            span = ax.get_ylim()[1] - ax.get_ylim()[0]
            last = -1e9
            for v, arm in ends:
                pos = max(v, last + 0.06 * span)
                ax.annotate("S3" if arm == "S3" else arm, (100, v), xytext=(102.5, pos), textcoords="data",
                            color=TEXT, fontsize=8, va="center",
                            arrowprops={"arrowstyle": "-", "color": COLORS[arm], "linewidth": 1})
                last = pos
            ax.set_xlim(50, 106)
            ax.set_xticks([50, 60, 70, 80, 90, 95, 100])
            ax.axvline(90, color=GRID, linewidth=1, zorder=0)
            ax.axvline(80, color=GRID, linewidth=1, zorder=0)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_xlabel("Coverage: pages decided locally (%)")
            ax.set_ylabel(ylab)
            ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.savefig(args.out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
