"""Numerical panels for the evaluation-grid manuscript. See BUILD.txt for inputs."""

import argparse
import csv
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
INK, SUB, RULE, SOFT = "#162F44", "#516B7B", "#CBD9E1", "#EDF2F5"
A, B, R, TEAL = "#305B9B", "#BD541F", "#526D7D", "#00796F"
WIDTH = 458
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
    }
)


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def label(ax, x, y, s, color=INK, size=8.7, weight="normal", align="left"):
    ax.text(x, y, s, color=color, ha=align, va="center", fontsize=size, weight=weight)


def segment(ax, x1, y1, x2, y2, color=RULE, width=0.7, **kw):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt", **kw)


def rect(ax, x, y, width, height, color, **kw):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, **kw))


def validate(condition, error):
    if not condition:
        raise ValueError(error)


def adrenal(source):
    """Exact and native columns are the physical and reference-center scores, respectively."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = {
            (r["exact_a"], r["exact_b"], r["native_a"], r["native_b"])
            for r in csv.DictReader(stream)
            if r["case"] == "amos_0132" and r["label"] == "left adrenal gland"
        }
    validate(len(rows) == 1, "Missing or inconsistent AMOS22 example")
    a, b, p, q = map(float, rows.pop())
    margins = (100 * (a - b), 100 * (p - q))
    validate(tuple(round(x, 2) for x in margins) == (1.40, -1.58), "Check case and panel labels")
    ax = canvas(67)
    segment(ax, 2, 1, 456, 1, SUB)
    for x, title in [
        (3, "Scoring rule"),
        (124, "TotalSegmentator"),
        (219, "Swin UNETR"),
        (305, "Difference (Dice points)"),
    ]:
        label(ax, x, 12, title, INK, 8.6, "bold")
    segment(ax, 2, 22, 456, 22)
    mid, unit = 372, 32
    for y, rule, s1, s2, gap, color in zip(
        (34, 54),
        ("Native cell overlap", "Reference centers"),
        (a, p),
        (b, q),
        margins,
        ("#006E82", "#B94929"),
    ):
        label(ax, 3, y, rule, size=9)
        for x, score in ((164, s1), (247, s2)):
            higher = score == max(s1, s2)
            label(
                ax,
                x,
                y,
                f"{score:.4f}",
                color if higher else SUB,
                9.5,
                "bold" if higher else "normal",
                "center",
            )
        end = mid + unit * gap
        rect(ax, min(mid, end), y - 4, abs(gap) * unit, 8, color)
        label(
            ax,
            end + (5 if gap > 0 else -5),
            y,
            f"{gap:+.2f}".replace("-", "−"),
            color,
            9.6,
            "bold",
            "left" if gap > 0 else "right",
        )
    segment(ax, mid, 24, mid, 64, INK, 0.85)
    return ax


def sampling():
    """The same physical coordinates are used for both lattices."""
    ax = canvas(153)
    sets = [(F(0), F(1)), (F(-1, 2), F(1)), (F(-1, 4), F(3, 2))]

    def xpos(x):
        return 157 + 91 * float(x)

    for x, t in [(4, "Centers"), (85, "Fixed intervals"), (350, "Dice"), (405, "Leader")]:
        label(ax, x, 8, t, INK, 9, "bold")
    segment(ax, 3, 18, 455, 18)
    segment(ax, 3, 85, 455, 85)
    for j, shift in enumerate((F(1, 8), F(5, 8))):
        y = 32 + j * 67
        points = [n + shift for n in (-1, 0, 1)]
        sample = [{k for k in points if lo <= k < hi} for lo, hi in sets]
        r, a, b = sample
        da, db = [F(2 * len(r & v), len(r) + len(v)) for v in (a, b)]
        validate((da, db) == [(1, F(2, 3)), (F(2, 3), 1)][j], "Incorrect sampled Dice")
        label(ax, 4, y + 15, rf"$n+{shift}$", INK, 9.3)
        for i, ((lo, hi), color, name) in enumerate(zip(sets, (R, A, B), "RAB")):
            line = y + 15 * i
            label(ax, 56, line, name, color, 9, "bold", "center")
            rect(ax, xpos(-1), line - 4.2, xpos(1.75) - xpos(-1), 8.4, SOFT)
            rect(ax, xpos(lo), line - 4.2, xpos(hi) - xpos(lo), 8.4, color)
            if i:
                label(ax, 361, line, str((da, db)[i - 1]), color, 10.0, "bold", "center")
        for point in points:
            x = xpos(point)
            segment(ax, x, y - 7, x, y + 37, "#92A7B3", 0.8)
            for i, picked in enumerate(sample):
                hit = point in picked
                ax.plot(
                    x,
                    y + i * 15,
                    "o",
                    ms=6.0,
                    mew=0.95,
                    mfc=INK if hit else "white",
                    mec="white" if hit else SUB,
                )
            label(ax, x, y + 45, f"{float(point):.3f}".replace("-", "−"), SUB, 8, align="center")
        label(ax, 422, y + 19, "A" if da > db else "B", A if da > db else B, 14, "bold", "center")
    return ax


def six_site_bounds():
    """All binary assignments for the stated two-cell example, in units of 1/21."""

    def masks(count):
        return [set(c) for c in combinations(range(6), count)]

    global_gaps, local_gaps, joint_gaps = [], [], []
    first = {0, 1, 2}
    for r, a, b in product(masks(4), masks(3), masks(2)):
        if len(a & b) != 1:
            continue
        margin = F(2 * len(r & a), 7) - F(2 * len(r & b), 6)
        global_gaps.append(21 * margin)
        if any(len(s & first) != 1 for s in (r, a, b)):
            continue
        local_gaps.append(21 * margin)
        if a & b & first:
            joint_gaps.append(21 * margin)
    bounds = [(min(g), max(g)) for g in (global_gaps, local_gaps, joint_gaps)]
    validate(bounds == [(-8, 12), (-2, 11), (4, 5)], "Six-site bounds have changed")
    return bounds


def archive():
    """Link the archive decision procedure to the computed six-site intervals."""
    ax = canvas(179)
    label(ax, 3, 8, "A", TEAL, 10.5, "bold")
    label(ax, 20, 8, "Can the record establish a strict order?", weight="bold", size=9.5)
    columns = [
        (3, "1   Bound the margin", "Use the retained fractions", "to bound the Dice difference."),
        (
            157,
            "2   Test the interval",
            "Certify A if L > δ or B if U < −δ.",
            "Otherwise check the lattice.",
        ),
        (322, "3   Test binary masks", "Seek a feasible triple with", "a different outcome."),
    ]
    for x, title, s1, s2 in columns:
        label(ax, x, 28, title, TEAL, 8.6, "bold")
        label(ax, x, 42, s1, size=8.15)
        label(ax, x, 54, s2, size=8.15)
    for x in (136, 299):
        ax.annotate(
            "",
            xy=(x + 13, 28),
            xytext=(x - 5, 28),
            arrowprops={"arrowstyle": "->", "color": SUB, "lw": 0.9},
        )
    segment(ax, 3, 68, 455, 68)
    label(ax, 3, 82, "B", TEAL, 10.5, "bold")
    label(ax, 20, 82, "Two cells with three sites each", weight="bold", size=9.5)
    label(ax, 3, 101, "Information retained", SUB, 8.6, "bold")
    label(ax, 280, 101, "Bounds on 21Δ", SUB, 8.6, "bold", "center")
    label(ax, 420, 101, "At δ = 0", SUB, 8.6, "bold", "center")

    def pos(t):
        return 261 + 8.4 * float(t)

    segment(ax, pos(0), 110, pos(0), 167, SUB, 0.85, ls="--")
    for i, ((lo, hi), title) in enumerate(
        zip(
            six_site_bounds(),
            (
                "Total sizes and shared count",
                "+ Counts of R, A and B per cell",
                "+ Shared site in the first cell",
            ),
        )
    ):
        y = 119 + i * 23
        color = TEAL if lo > 0 else SUB
        label(ax, 3, y, title, size=8.55)
        segment(ax, pos(lo), y, pos(hi), y, color, 2.45)
        for n, shift, align in ((lo, -6, "right"), (hi, 6, "left")):
            ax.plot(pos(n), y, "o", color=color, ms=4.7)
            label(ax, pos(n) + shift, y, str(n).replace("-", "−"), color, 9, "bold", align)
        label(ax, 420, y, "A leads" if lo > 0 else "Either leads", color, 8.4, "bold", "center")
    label(ax, pos(0), 174, "0", SUB, 8.0, align="center")
    return ax


def sites():
    """Compute the archived fractions and margins in half-site units."""
    ax = canvas(144)
    native = [set(range(i, i + 2)) for i in range(0, 8, 2)]
    archive_cells = [set(range(i, i + 4)) for i in (-1, 3, 7)]
    a, b = native[1:3]
    r, alt = a, {0, 4}

    def record(x):
        return [F(len(x & cell), 4) for cell in archive_cells]

    def margin(x):
        return F(2 * len(x & a), len(x) + len(a)) - F(2 * len(x & b), len(x) + len(b))

    validate(record(r) == record(alt) == [F(1, 4), F(1, 4), 0], "Reference records differ")
    validate([v for v in native if record(v) == record(r)] == [r], "Native reference is ambiguous")
    validate([v for v in native if record(v) == record(b)] == [b], "Native B is ambiguous")
    validate((margin(r), margin(alt)) == (1, F(-1, 2)), "Incorrect margin")

    def pos(t):
        return 113 + 45 * t

    label(ax, 3, 8, "Masks", weight="bold")
    label(ax, 191, 8, "Native sites", weight="bold", align="center")
    label(ax, 353, 8, "Fractions by cell", weight="bold", align="center")
    label(ax, 432, 8, "Margin", weight="bold", align="center")
    for k, t in enumerate(("I", "II", "III")):
        label(ax, 321 + k * 32, 25, t, SUB, 8.5, "bold", "center")
    for k in range(5):
        label(ax, pos(k), 25, str(k), SUB, 8, align="center")
    for i, (name, v, color) in enumerate(
        [("A", a, A), ("B", b, B), ("R  (binary)", r, R), ("R′  (split)", alt, TEAL)]
    ):
        y = 41 + i * 24
        label(ax, 3, y, name, color, 8.8, "bold")
        for n in range(4):
            rect(ax, pos(n), y - 6, 45, 12, SOFT, edgecolor=RULE, lw=0.7)
        for h in sorted(v):
            rect(ax, pos(h / 2), y - 6, 22.5, 12, color)
        for k, t in enumerate(record(v)):
            label(ax, 321 + k * 32, y, str(t), color, 9.2, "normal", "center")
        if i >= 2:
            gap = margin(v)
            label(
                ax,
                432,
                y,
                ("+" if gap > 0 else "") + str(gap).replace("-", "−"),
                A if gap > 0 else B,
                10,
                "bold",
                "center",
            )
    segment(ax, 3, 77, 455, 77)
    for t in (-0.5, 1.5, 3.5):
        x = pos(t)
        segment(ax, x, 31, x, 126, "white", 2.0)
        segment(ax, x, 31, x, 126, INK, 0.9, ls=(0, (3, 2)))
    for t, name in ((0.5, "I"), (2.5, "II"), (3.94, "III")):
        label(ax, pos(t), 134, name, SUB, 8.5, "bold", "center")
    label(ax, 4, 134, "Archive cell", SUB, 8)
    return ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amos", type=Path, default=HERE / "amos0132.csv")
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures")
    parser.add_argument("--png", type=Path, help="Optional directory for 300 dpi previews")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.png:
        args.png.mkdir(exist_ok=True, parents=True)
    for name, ax in (
        ("amos_margin", adrenal(args.amos)),
        ("sampling", sampling()),
        ("archive", archive()),
        ("binary_sites", sites()),
    ):
        fig = ax.figure
        fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None})
        if args.png:
            fig.savefig(args.png / f"{name}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
