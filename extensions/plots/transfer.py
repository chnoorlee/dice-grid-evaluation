"""Recreate the transfer figure from numerical records (same order and seeds as analyses)."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

INK, BLUE, TEAL, VERMILION = "#162F44", "#0072B2", "#008665", "#D55E00"
LIGHT = "#D8E2E9"
ROOT = Path(__file__).resolve().parents[1]


def estimate(x, draw):
    ci = np.quantile(x[draw].mean(axis=1), [0.025, 0.975])
    return x.mean(), ci


def render(source, out, png=None):
    data = pd.read_csv(source, float_precision="round_trip")
    labels = ["ISLES, held out", "SOOP, primary", "SOOP, as released", "SOOP, brain mask"]
    order = ["ISLES", "SOOP", "raw", "brain"]
    if set(data["mode"]) != set(order) or data.duplicated(["mode", "case"]).any():
        raise ValueError("Cohort integrity")
    if list(data[data["mode"] == "raw"].case) != list(data[data["mode"] == "brain"].case):
        raise ValueError("Unpaired follow-up")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.25, 3.18), gridspec_kw={"width_ratios": [1, 1.31]}
    )
    fig.subplots_adjust(left=0.239, right=0.975, top=0.813, bottom=0.205, wspace=0.155)
    for ax, title in [(left, "A   Physical Dice"), (right, "B   Change in margin")]:
        ax.set_title(title, loc="left", weight="bold", fontsize=10.7, pad=21, color=INK)
        ax.set_ylim(-0.52, 3.52)
        ax.set_yticks([])
        for side in ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#94A6B1")
        ax.grid(axis="x", color="#ECF0F3", lw=0.65, zorder=0)
        ax.axhline(1.5, color="#91A5B5", lw=0.7, zorder=1)
        ax.tick_params(axis="x", length=3, pad=3, labelsize=8.7)
    left.set_xlim(0, 1)
    left.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    left.set_xlabel("Cohort mean", labelpad=4)
    right.set_xlabel("Nearest minus physical (points)", labelpad=4)
    right.axvline(0, color="#536B82", lw=0.95, ls=(0, (3, 2)), zorder=1)
    right.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for i, key in enumerate(order):
        frame = data.loc[data["mode"] == key]
        y = 3 - i
        n = len(frame)
        draw = np.random.default_rng(20261212 if key == "ISLES" else 20261213).integers(
            0, n, (10000, n)
        )
        left.text(
            -0.052,
            y + 0.075,
            labels[i],
            transform=left.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.7,
        )
        left.text(
            -0.052,
            y - 0.195,
            f"n = {n}",
            transform=left.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7.9,
            color="#526677",
        )
        for model, offset, color, marker in [("UW", 0.122, BLUE, "o"), ("PN", -0.122, TEAL, "s")]:
            x, ci = estimate(frame[model].to_numpy(), draw)
            left.plot(ci, [y + offset] * 2, color=color, lw=1.6, zorder=3)
            left.plot(
                x, y + offset, marker=marker, color=color, ms=5.3, mec="white", mew=0.45, zorder=4
            )
        p = frame.physical.to_numpy()
        s = frame.near.to_numpy()
        dx = 100 * (s - p)
        strict = (p * s < 0) & (np.minimum(np.abs(p), np.abs(s)) > 0.005 + 1e-9)
        jitter = np.random.default_rng(117 + i).uniform(-0.195, 0.195, n)
        right.scatter(
            dx[~strict], y + jitter[~strict], s=7, lw=0, color="#657E91", alpha=0.53, zorder=2
        )
        right.scatter(
            dx[strict],
            y + jitter[strict],
            marker="^",
            s=24,
            color=VERMILION,
            edgecolors="white",
            linewidths=0.38,
            zorder=3,
        )
        x, ci = estimate(dx, draw)
        right.plot(ci, [y] * 2, color="white", lw=4, zorder=4)
        right.plot(ci, [y] * 2, color=INK, lw=1.9, zorder=5)
        right.plot(x, y, marker="D", ms=4.7, mfc=INK, mec="white", mew=0.6, zorder=6)

    def key(symbol, color, name):
        return Line2D([], [], marker=symbol, color=color, ms=5, ls="none", label=name)

    for ax, handles in (
        (left, [key("o", BLUE, "U-W"), key("s", TEAL, "P-N")]),
        (
            right,
            [key(".", "#657E91", "Case"), key("^", VERMILION, "Reversal"), key("D", INK, "Mean")],
        ),
    ):
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.002),
            ncol=len(handles),
            frameon=False,
            fontsize=8.1,
            borderaxespad=0,
            columnspacing=0.9,
            handletextpad=0.28,
            handlelength=1,
        )
    fig.savefig(out, metadata={"CreationDate": None})
    if png:
        fig.savefig(png, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "plots/transfer.csv")
    p.add_argument("--out", type=Path, default=ROOT / "figures/transfer.pdf")
    p.add_argument("--png", type=Path)
    a = p.parse_args()
    render(a.source, a.out, a.png)
