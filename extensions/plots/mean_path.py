"""Figure 12. Paths stop as soon as the aggregate interval settles the decision."""
import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def render(source, out, png=None):
    data = pd.read_csv(source, float_precision="round_trip")
    if (set(data.order) != {"width", "identifier"} or set(data.n) != {96}
            or set(data.tolerance) != {0.005} or data["mean"].nunique() != 1):
        raise ValueError("Expected the primary tolerance and both paired input-mask paths")
    ink, blue, shade, orange = "#162F44", "#0072B2", "#B9DDF0", "#BE5000"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.97), sharey=True)
    fig.subplots_adjust(left=0.091, right=0.977, top=0.765, bottom=0.209, wspace=0.125)
    for ax, key, title in zip(axes, ["width", "identifier"],
                              ["A   Widest interval first", "B   Identifier order"]):
        d = data[data.order == key]
        n, tol, target = int(d.n.iloc[0]), float(d.tolerance.iloc[0]), float(d["mean"].iloc[0])
        x = d.calls.to_numpy()
        lo, hi = d.lower.to_numpy(), d.upper.to_numpy()
        inside = (lo >= -tol - 1e-9) & (hi <= tol + 1e-9)
        if not (np.array_equal(x, np.arange(len(x))) and x[-1] <= n and
                (lo <= target).all() and (hi >= target).all() and inside[-1] and not inside[:-1].any()
                and (np.diff(lo) >= 0).all() and (np.diff(hi) <= 0).all()):
            raise ValueError("Inconsistent enclosure trajectory")
        ax.set_title(title, loc="left", fontsize=10.5, pad=7, weight="bold", color=ink)
        ax.set_xlim(0, n + 1)
        ax.set_ylim(-4.55, 4.55)
        ax.set_xticks(np.arange(0, n + 1, 16))
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.tick_params(length=2.8, color="#75899A", labelsize=8.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#91A5B5")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E7EEF3", lw=0.65)
        ax.fill_between(x, 100 * lo, 100 * hi, color=shade, step="post")
        for curve in (lo, hi):
            ax.step(x, 100 * curve, color=blue, where="post", lw=1.25)
        for edge in (-tol, tol):
            ax.axhline(100 * edge, color=orange, dashes=(4, 2.5), lw=1.1)
        ax.axhline(100 * target, color=ink, lw=0.85)
        end = int(x[-1])
        ax.vlines(end, 100 * lo[-1], 100 * hi[-1], color=blue, lw=2.4)
        ax.annotate(f"Stop at {end}", (end, 100 * hi[-1]), xytext=(min(end - 4, 81), 2.8),
                    ha="center", va="center", color=ink, weight="bold",
                    arrowprops=dict(arrowstyle="->", lw=0.95, color=ink, shrinkB=3))
        ax.set_xlabel("Scans recomputed", labelpad=4)
    axes[0].set_ylabel("Mean margin (Dice points)", labelpad=4)
    handles = [Patch(facecolor=shade, edgecolor=blue, label="Remaining interval"),
               Line2D([], [], color=orange, dashes=(4, 2.5), lw=1.1, label="Tolerance limits"),
               Line2D([], [], color=ink, lw=0.9, label="Full physical mean")]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(0.533, 1.005), fontsize=8.9)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    if png:
        fig.savefig(png, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_suffix(".csv"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--png", type=Path)
    render(**vars(parser.parse_args()))
