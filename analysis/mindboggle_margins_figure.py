"""Plot per-case exact margins and joint interval widths for Mindboggle-101."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figure(scores, target):
    """Render a two-panel summary of case-level margins and interval widths."""
    rows = pd.read_csv(scores).drop_duplicates(["case", "label"]).copy()
    rows["margin"] = 100 * (rows["exact_a"] - rows["exact_b"])
    rows["width"] = 100 * (rows["joint_hi"] - rows["joint_lo"])
    rows["label_name"] = rows["label"].str.replace(" cortex", "", regex=False).str.capitalize()
    order = ["Left", "Right"]
    colors = {"Left": "#136f79", "Right": "#bf602d"}

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 2.75), layout="constrained")
    for row, name in enumerate(order):
        subset = rows[rows["label_name"] == name]
        jitter = np.linspace(-0.10, 0.10, len(subset)) if len(subset) > 1 else np.zeros(1)
        left.scatter(subset["margin"], row + jitter, s=13, color=colors[name], alpha=0.72,
                     edgecolors="none", label=name)
        right.scatter(subset["margin"], subset["width"], s=13, color=colors[name], alpha=0.72,
                      edgecolors="none", label=name)

    left.axvline(0, color="#555555", linewidth=0.8)
    left.set_yticks([0, 1], order)
    left.set_ylim(-0.55, 1.55)
    left.set_xlabel("Exact Dice margin, SynthSeg minus FastSurfer (points)")
    left.set_title("A  Case-level exact margins", loc="left", fontsize=9.5)
    left.grid(axis="x", color="#d7dfe3", linewidth=0.6)
    left.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        left.spines[spine].set_visible(False)

    right.axvline(0, color="#555555", linewidth=0.8)
    right.axhline(0, color="#555555", linewidth=0.8)
    right.set_xlabel("Exact margin (points)")
    right.set_ylabel("Joint interval width (points)")
    right.set_title("B  Width of the retained-fraction interval", loc="left", fontsize=9.5)
    right.grid(color="#d7dfe3", linewidth=0.6)
    right.set_axisbelow(True)
    right.spines[["top", "right"]].set_visible(False)

    annotate = rows.loc[rows["margin"].idxmax()]
    left.annotate("Colin27", xy=(annotate["margin"], 0), xytext=(annotate["margin"] - 1, 0.42),
                  fontsize=7, ha="right", color="#333333",
                  arrowprops=dict(arrowstyle="-", color="#777777", linewidth=0.6))
    left.text(0.02, 0.98, "194/196 margins < 0", transform=left.transAxes, va="top", fontsize=7.5,
              color="#333333")
    right.text(0.02, 0.98, "10/1,568 joint signs certified", transform=right.transAxes, va="top",
               fontsize=7.5, color="#333333")

    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(target, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", default=Path("outputs/mindboggle_scores.csv"), type=Path)
    parser.add_argument("--target", default=Path("manuscript/figures/mindboggle_margins.pdf"), type=Path)
    args = parser.parse_args()
    make_figure(args.scores, args.target)


if __name__ == "__main__":
    main()
