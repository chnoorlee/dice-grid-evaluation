"""Draw the Medical Image Analysis graphical abstract from deterministic plots.

From the repository root, run `python analysis/graphical_abstract.py`.
The optional `--preview PATH` saves a 96-dpi rendering at the journal's display size.
Geometry and bounds examples are specified in manuscript/methods.tex. The CT
certification counts come from the KiTS19 released-model arm in outputs/summary.json.
"""

import argparse
from fractions import Fraction
import json
from math import ceil, floor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry import bounds, margin_bounds


ROOT = Path(__file__).resolve().parents[1]
INK = "#152B3A"
MUTED = "#465966"
RULE = "#CBD5DA"
TEAL = "#006C61"
RUST = "#A6432F"
WASH = "#EDF5F3"
COLORS = (INK, TEAL, RUST)
INTERVALS = ((0, 1), (-0.5, 1), (-0.25, 1.5))


def analytic_dice(first, second):
    overlap = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    return Fraction(2 * overlap / (first[1] - first[0] + second[1] - second[0])).limit_denominator()


def panel_text(ax, x, y, text, **kwargs):
    ax.text(x, y, text, transform=ax.transAxes, va="center", color=kwargs.pop("color", INK), **kwargs)


def draw_phase_example(ax):
    ax.set(xlim=(-0.86, 1.84), ylim=(0, 1))
    ax.axis("off")
    panel_text(ax, 0, 0.973, "Grid shifts can flip Dice order", weight="bold", fontsize=8.6)
    for label, interval, color, y in zip(("Ref", "A", "B"), INTERVALS, COLORS, (0.83, 0.73, 0.63)):
        ax.text(-0.73, y, label, va="center", color=color, weight="bold", fontsize=7.2)
        ax.hlines(y, *interval, color=color, lw=3.4)
    start = floor(min(left for left, _ in INTERVALS)) - 1
    stop = ceil(max(right for _, right in INTERVALS)) + 1
    for y, phase in ((0.44, Fraction(1, 8)), (0.27, Fraction(5, 8))):
        centers = np.arange(start, stop) + float(phase)
        visible = centers[(centers >= -0.55) & (centers <= 1.7)]
        ax.hlines(y, -0.55, 1.7, color=RULE, lw=0.7)
        ax.scatter(visible, np.full_like(visible, y), s=10, color=INK, zorder=3)
        for center in visible:
            ax.vlines(center, y + 0.016, 0.855, color=RULE, lw=0.65, zorder=0)
        occupied = [(left <= centers) & (centers < right) for left, right in INTERVALS]
        ref = occupied[0]
        scores = tuple(Fraction(2 * int((ref & mask).sum()), int(ref.sum() + mask.sum()))
                       for mask in occupied[1:])
        winner = 0 if scores[0] > scores[1] else 1
        panel_text(ax, 0.016, y - 0.064, f"Phase {phase}", fontsize=6.7, color=MUTED)
        panel_text(ax, 0.37, y - 0.064, f"A  {scores[0]}", color=TEAL,
                   weight="bold" if winner == 0 else "normal", fontsize=7.1)
        panel_text(ax, 0.67, y - 0.064, f"B  {scores[1]}", color=RUST,
                   weight="bold" if winner == 1 else "normal", fontsize=7.1)
    exact_a, exact_b = [analytic_dice(INTERVALS[0], candidate) for candidate in INTERVALS[1:]]
    panel_text(ax, 0.016, 0.046, "Geometric Dice", weight="bold", fontsize=7.1)
    panel_text(ax, 0.56, 0.046, f"A  {exact_a}", color=TEAL, fontsize=7.1)
    panel_text(ax, 0.80, 0.046, f"B  {exact_b}", color=RUST, fontsize=7.1)


def draw_margin_example(ax, counts):
    ax.set(xlim=(-0.19, 0.49), ylim=(0, 1))
    ax.axis("off")
    panel_text(ax, 0, 0.973, "Joint fractions tighten Dice bounds", weight="bold", fontsize=8.6)
    panel_text(ax, 0, 0.837, "Two-cell example", color=MUTED, fontsize=7.0)
    r, a, b, joint = (
        np.asarray(values) for values in ((0.5, 0.5), (0.75, 1), (0.75, 0), (0.75, 0))
    )
    lo_a, hi_a = bounds(r, a)
    lo_b, hi_b = bounds(r, b)
    marginal = lo_a - hi_b, hi_a - lo_b
    paired = margin_bounds(r, a, b, joint)
    ax.axvspan(0, 0.46, ymin=0.35, ymax=0.78, color=WASH, zorder=0)
    ax.vlines(0, 0.35, 0.78, color=MUTED, linewidth=0.8, linestyle="--")
    for (low, high), y, color in ((marginal, 0.70, MUTED), (paired, 0.51, TEAL)):
        ax.hlines(y, low, high, color=color, linewidth=2.4)
        ax.vlines((low, high), y - 0.028, y + 0.028, color=color, linewidth=1.2)
    panel_text(ax, 0, 0.70, "Marginals", fontsize=6.8, color=MUTED)
    panel_text(ax, 0, 0.51, "+ overlap", fontsize=6.8, color=TEAL)
    ax.text(0, 0.307, "0", ha="center", va="center", color=MUTED, fontsize=6.9)
    ax.text(0.23, 0.307, "A has higher Dice", ha="center", va="center", color=TEAL, fontsize=6.9)
    panel_text(ax, 0, 0.164, "KiTS19 released-model comparisons", color=MUTED, fontsize=7.0)
    before, after, total = counts
    panel_text(ax, 0, 0.046, f"{before:,} to {after:,} of {total:,} certified",
               color=INK, weight="bold", fontsize=7.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "outputs" / "summary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "submission")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    record = json.loads(args.summary.read_text(encoding="utf-8"))["by_cohort"]["kits_predictions"]["all"]
    counts = record["marg_certified"], record["joint_certified"], record["comparisons"]
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure = plt.figure(figsize=(13 / 2.54, 5.2 / 2.54), facecolor="white")
    left = figure.add_axes((0.042, 0.086, 0.423, 0.82))
    right = figure.add_axes((0.518, 0.086, 0.45, 0.82))
    figure.add_artist(plt.Line2D((0.491, 0.491), (0.10, 0.889), color=RULE, lw=0.75,
                                  transform=figure.transFigure))
    draw_phase_example(left)
    draw_margin_example(right, counts)
    stem = args.output / "graphical_abstract_WORKING"
    figure.savefig(stem.with_suffix(".pdf"),
                   metadata={"Title": "Dice comparison across evaluation grids",
                             "CreationDate": None})
    figure.savefig(stem.with_suffix(".tiff"), dpi=400, pil_kwargs={"compression": "tiff_lzw"})
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.preview, dpi=96)
    plt.close(figure)


if __name__ == "__main__":
    main()
