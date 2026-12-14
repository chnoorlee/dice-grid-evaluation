"""Replot the hippocampal reversal panel from counts or the released ledger.

Run python plots/hippo.py from the LaTeX root. Pass --ledger followed by
the path to lattice/final/orders_ledger.csv to check the plotted counts.
The archive phases represent repeated evaluations, one record per comparison.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PHASES = ("0.125", "0.375", "0.625", "0.875")
INK, GRAY, RULE = "#162F44", "#5B7082", "#DBE4E9"
# "added" is the only strict category here because the continuous
# certificate count among reversals was zero.
ROWS = {
    "both": ("Both strict orders", "#305B9B"),
    "one_plus_deadband": ("Native order and band only", "#BD541F"),
    "added": ("Native order guaranteed", "#00796F"),
    "opposite_unresolved": ("Band reached, opposite open", GRAY),
}


def from_ledger(path):
    counts = {p: Counter() for p in PHASES}
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            identity = tuple(row[k] for k in ("case", "label", "A", "B", "phase"))
            if identity in ids or row["reversal"] not in {"0", "1"}:
                raise ValueError(f"Unexpected comparison {identity}")
            ids.add(identity)
            if row["reversal"] == "1":
                key = row["decomposition"]
                if key not in ROWS or row["eligible"] != "1":
                    raise ValueError(f"Unexpected reversal {identity} ({key})")
                counts[row["phase"]][key] += 1
    if len(ids) != 12_000:
        raise ValueError("Expected the complete 12,000-comparison ledger")
    return counts


def read_counts():
    with (HERE / "hippo_counts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if tuple(r["phase"] for r in rows) != PHASES:
        raise ValueError("Expected four diagonal phases in order")
    return {r["phase"]: Counter({k: int(r[k]) for k in ROWS}) for r in rows}


def plot(counts, pdf, png):
    totals = {k: sum(c[k] for c in counts.values()) for k in ROWS}
    if tuple(totals.values()) != (718, 288, 56, 2) or any(
        n < 0 for c in counts.values() for n in c.values()
    ):
        raise ValueError("Check the reversal row of Supplementary Table A7")
    n = sum(totals.values())
    fig = plt.figure(figsize=(6.35, 1.83), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 457), ylim=(132, 0))
    ax.set_axis_off()

    def label(x, y, text, *, size=9, bold=False, color=INK, align="left"):
        ax.text(
            x,
            y,
            text,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    x0, width = 149, 119
    label(2, 9, "Compatible outcomes", bold=True)
    label(x0, 9, "Share of reversals", bold=True)
    label(386, 9, "Count by diagonal shift", align="center", bold=True)
    centers = [335 + 34 * i for i in range(len(PHASES))]
    for i, x in enumerate(centers):
        label(x, 24, f"{2*i+1}/8", color=GRAY, align="center", size=8.5)
    for t in (0, 25, 50, 75):
        x = x0 + width * t / 100
        ax.plot([x, x], [31, 110], lw=0.6, color=RULE, zorder=0)
        label(x, 24, f"{t}%", color=GRAY, align="center", size=8.5)
    for y in (31, 111):
        ax.plot([2, 455], [y, y], color=RULE, lw=0.8)
    for i, (key, (name, color)) in enumerate(ROWS.items()):
        y = 41 + 20 * i
        label(2, y, name)
        fraction = totals[key] / n
        length = width * fraction
        ax.add_patch(Rectangle((x0, y - 5), length, 10, fc=color, lw=0))
        ax.text(
            x0 + length + 5,
            y,
            f"{totals[key]}  ({fraction:.1%})",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
        for x, phase in zip(centers, PHASES):
            group = counts[phase]
            ax.add_patch(
                Rectangle(
                    (x - 16.5, y - 9.5),
                    33,
                    19,
                    fc=color,
                    alpha=0.035 + 0.34 * group[key] / group.total(),
                    lw=0,
                )
            )
            label(x, y, str(group[key]), align="center")
    label(2, 122, "All strict reversals", bold=True)
    label(x0, 122, f"{n:,}", bold=True)
    for x, phase in zip(centers, PHASES):
        label(x, 122, str(counts[phase].total()), align="center", bold=True)
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    if png is not None:
        fig.savefig(png, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--pdf", type=Path, default=HERE.parent / "figures" / "hippo_decisions.pdf")
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    counts = read_counts()
    if args.ledger and from_ledger(args.ledger) != counts:
        raise ValueError("Aggregate counts disagree with the event ledger")
    args.pdf.parent.mkdir(exist_ok=True, parents=True)
    if args.png:
        args.png.parent.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        plot(counts, args.pdf, args.png)


if __name__ == "__main__":
    main()
