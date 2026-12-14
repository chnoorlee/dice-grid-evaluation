"""Render the overview, cohort contrasts and FLARE22 replay from archived numbers."""

import argparse
import csv
import json
import zipfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import numpy as np

HERE = Path(__file__).resolve().parent
INK, BLUE, TEAL, RUST = "#162F44", "#0072B2", "#007F68", "#B54C0A"
TEXT, EDGE, LIGHT, BAND = "#476174", "#91A6B3", "#D7E1E8", "#E1F2F1"
RULES = ("center", "primary", "adrenal", "physical")
DELTA = 0.005 + 1e-9


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_archive(path):
    """Keep the original pointwise bootstrap limits. Extract no individual identifiers."""
    with zipfile.ZipFile(path) as z:

        def load(name):
            return json.loads(z.read(name))

        for name in ("mean_path", "transfer"):
            check(
                z.read(f"eval/results/{name}.csv") == (HERE / f"{name}.csv").read_bytes(),
                f"Different version of {name}",
            )
        panels = []
        for label, file in (("AMOS22", "amos_development"), ("FLARE22", "flare_external")):
            doc = load(f"ct/results/{file}.json")["native"]
            for group in ("pooled", "adrenal_pooled"):
                row = doc[group]
                # Pooled event counts and equal-organ means refer to different estimands.
                avg = doc["equal_organ"] if group == "pooled" else row
                shift = avg["center_minus_physical"]
                panels.append(
                    [
                        label,
                        group,
                        row["strict_reversals"],
                        row["physical_strict"],
                        shift["estimate"],
                        *shift["ci95"],
                    ]
                )
        stroke = load("eval/results/summary.json")
        for cohort in ("ISLES", "SOOP"):
            row = stroke[cohort]["primary"]
            panels.append([cohort, "scan", row["opposite"], row["eligible"], *row["shift"]])
        report = load("ct/results/aggregate.json")
        extra = load("ct/results/policy_addendum.json")["flare_exploratory"]
        base = load("ct/results/flare_external.json")["native"]
        policies = [
            base["decisions"]["never"],
            base["decisions"]["triage"],
            extra,
            base["decisions"]["always"],
        ]
        audit = []
        for key, policy in zip(RULES, policies, strict=True):
            row = report["summary"][key]
            omitted = [r[key] for r in report["omitted_scan"].values()]
            audit.append(
                dict(
                    rule=key,
                    pairs=policy["recomputed"],
                    reversals=policy["missed_reversals"],
                    mean=row["mean"],
                    in_band=row["loo_states"]["band"],
                    omit=omitted,
                )
            )
        return dict(contrasts=panels, flare=audit)


def labels(ax, x, y, text, size=8.6, color=INK, bold=False, ha="left", **kw):
    return ax.text(
        x,
        y,
        text,
        fontsize=size,
        ha=ha,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        clip_on=False,
        **kw,
    )


def canvas(height):
    fig = plt.figure(figsize=(7.28, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 728), ylim=(0, height * 100))
    ax.axis("off")
    return fig, ax


def line(ax, x1, y1, x2, y2, color=LIGHT, width=0.7, **kw):
    ax.plot([x1, x2], [y1, y2], color=color, lw=width, solid_capstyle="butt", **kw)


def mark(ax, x, y, color, shape="o", ms=6.3):
    ax.plot(x, y, shape, color=color, ms=ms, mec="white", mew=0.6, zorder=5)


def arrow(ax, left, right, y):
    ax.annotate(
        "",
        xy=(right, y),
        xytext=(left, y),
        arrowprops=dict(arrowstyle="-|>", lw=1, color=TEXT, shrinkA=0, shrinkB=0),
    )


def symbol(ax, y, kind):
    """Schematic cells, not patient images."""
    for i in range(4):
        for j in range(3):
            x0, y0 = 11 + 12 * i, y - 18 + 12 * j
            fc = "white"
            if kind == 1:
                fc = ("#FFFFFF", "#BAD6E7", "#67A5C8", "#286E9A")[
                    ((0, 1, 3, 2), (1, 3, 2, 0), (0, 2, 1, 0))[j][i]
                ]
            if kind == 2 and (i, j) in [(1, 2), (1, 1), (2, 1)]:
                fc = TEAL
            ax.add_patch(Rectangle((x0, y0), 12, 12, facecolor=fc, edgecolor=EDGE, lw=0.6))
            if kind == 0:
                ax.plot(x0 + 6, y0 + 6, ".", color=INK, ms=3, zorder=3)
            if kind == 2 and fc == TEAL:
                for k in (4, 8):
                    line(ax, x0 + k, y0, x0 + k, y0 + 12, "white", 0.35)
                    line(ax, x0, y0 + k, x0 + 12, y0 + k, "white", 0.35)
    if kind == 0:
        ax.add_patch(
            Polygon(
                [
                    (15, y - 9),
                    (30, y - 9),
                    (30, y - 15),
                    (49, y - 15),
                    (49, y + 8),
                    (37, y + 8),
                    (37, y + 14),
                    (15, y + 14),
                ],
                fc="#A5D6EB99",
                ec=BLUE,
                lw=1.3,
            )
        )


def overview():
    fig, ax = canvas(271 / 100)
    for x, t in [(9, "Available data"), (228, "Evaluation"), (435, "Margin (Dice points)")]:
        labels(ax, x, 253, t, 10.3, bold=True)
    line(ax, 8, 235, 719, 235, TEXT, 0.88)
    rows = [
        ("Native masks", "Known voxel grids", "Intersect native cells", "Sample voxel centers"),
        ("Coarse fractions", "Unknown positions", "Bound the margin", "Test binary masks"),
        ("Selective access", "Native masks", "Refine wide intervals", "Check the mean"),
    ]
    ys = (202, 136, 70)
    for i, (y, r) in enumerate(zip(ys, rows, strict=True)):
        symbol(ax, y, i)
        labels(ax, 71, y + 10, r[0], 9.25, bold=True)
        labels(ax, 71, y - 10, r[1], 8.45, TEXT)
        arrow(ax, 201, 219, y)
        labels(ax, 228, y + 10, r[2], 8.9)
        labels(ax, 228, y - 10, r[3], 8.9)
        arrow(ax, 366, 387, y)
        if i < 2:
            line(ax, 8, y - 33, 719, y - 33)
    x = lambda v: 594 + v * 58
    ax.add_patch(Rectangle((x(-0.5), 37), 58, 197, fc=BAND, ec="none", zorder=-1))
    for v in (-0.5, 0.5):
        line(ax, x(v), 37, x(v), 235, TEAL, 0.64, ls=(0, (3, 2)))
    line(ax, x(0), 37, x(0), 235, EDGE, 0.72)
    line(ax, x(-2), 37, x(2), 37, EDGE)
    for v in (-2, -1, 0, 1, 2):
        line(ax, x(v), 37, x(v), 33, EDGE)
        labels(ax, x(v), 20, str(v).replace("-", "−"), 8.5, ha="center")
    with (HERE / "amos0132.csv").open() as f:
        (case,) = csv.DictReader(f)
    check(case["case"] == "amos_0132" and case["label"] == "left adrenal gland", "Figure 1 case")
    for i, (name, key) in enumerate([("Physical", "exact"), ("Centers", "native")]):
        v = 100 * (float(case[key + "_a"]) - float(case[key + "_b"]))
        y = ys[0] + 11 - 22 * i
        labels(ax, 462, y, name, 8.35, ha="right")
        line(ax, x(0), y, x(v), y, [BLUE, RUST][i], 1.5)
        mark(ax, x(v), y, [BLUE, RUST][i], ["o", "s"][i])
    n_sites = 100  # Common foreground count in the analytic example
    for i, sign in enumerate([1, -1]):
        y = ys[1] + 11 - 22 * i
        labels(ax, 462, y, f"Ref. {i+1}", 8.35, ha="right")
        mark(ax, x(sign * 100 / n_sites), y, [BLUE, RUST][i], "D")
    with (HERE / "mean_path.csv").open() as f:
        path = {int(r["calls"]): r for r in csv.DictReader(f) if r["order"] == "width"}
    for i, calls in enumerate([40, 75]):
        r = path[calls]
        y = ys[2] + 11 - 22 * i
        labels(ax, 462, y, f"{calls} scans", 8.35, ha="right")
        lo, hi = [x(100 * float(r[k])) for k in ("lower", "upper")]
        color = [TEXT, TEAL][i]
        line(ax, lo, y, hi, y, color, 2.0)
        for xx in [lo, hi]:
            line(ax, xx, y - 5, xx, y + 5, color, 1.2)
    return fig


def contrasts(rows):
    fig, ax = canvas(2.76)
    labels(ax, 7, 256, "Cohort", 10.1, bold=True)
    labels(ax, 159, 256, "A   Strict reversals", 10.1, bold=True)
    labels(ax, 427, 256, "B   Change in mean margin (95% CI)", 10.1, bold=True)
    line(ax, 7, 239, 720, 239, TEXT, 0.85)
    line(ax, 7, 117, 720, 117, EDGE, 0.7)
    rate = lambda v: 262 + v * 16.4
    shift = lambda v: 427 + (v + 2.5) * 48.2
    for fn, ticks, a, b, title in [
        (rate, [0, 2, 4, 6, 8], 0, 8, "Reversals (%)"),
        (shift, [-2, -1, 0, 1, 2, 3], -2.5, 3.5, "Centers minus physical (Dice points)"),
    ]:
        for val in ticks:
            xx = fn(val)
            line(ax, xx, 50, xx, 238, EDGE if val == 0 else LIGHT, 0.7, zorder=-1)
            labels(ax, xx, 37, str(val).replace("-", "−"), 8.2, ha="center")
        line(ax, fn(a), 50, fn(b), 50, EDGE, 0.65)
        labels(ax, (fn(a) + fn(b)) / 2, 14, title, 8.3, ha="center")
    for y, row in zip([222, 194, 161, 133, 98, 67], rows, strict=True):
        name, group, n, d, value, lo, hi = row
        sub = group == "adrenal_pooled"
        ct = group != "scan"
        color = RUST if sub else BLUE if ct else TEAL
        symbol = "D" if sub else "o" if ct else "s"
        if sub:
            line(ax, 14, y + 10, 14, y, EDGE, 0.75)
            line(ax, 14, y, 23, y, EDGE, 0.75)
        labels(
            ax,
            28 if sub else 7,
            y,
            "Adrenals" if sub else name + ("   CT" if ct else "   MRI"),
            8.55 if sub else 9.2,
            TEXT if sub else INK,
            not sub,
        )
        labels(ax, 236, y, f"{n} / {d:,}", 8.95, ha="right")
        line(ax, rate(0), y, rate(100 * n / d), y, color, 1.1)
        mark(ax, rate(100 * n / d), y, color, symbol)
        line(ax, shift(100 * lo), y, shift(100 * hi), y, color, 1.6)
        for v in [lo, hi]:
            line(ax, shift(100 * v), y - 4, shift(100 * v), y + 4, color, 0.95)
        mark(ax, shift(100 * value), y, color, symbol, 4.9)
        text = f"{100*value:+.2f}  [{100*lo:.2f}, {100*hi:.2f}]".replace("-", "−")
        xpos = 638 if value > 0.02 else 717
        labels(
            ax,
            xpos,
            y,
            text,
            8,
            ha="right",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.65),
        )
    return fig


def replay(rows):
    fig, ax = canvas(2.72)
    x = lambda v: 232 + (v + 0.0145) * 15450
    for pos, title, align in [
        (8, "Strategy", "left"),
        (190, "Reversals", "center"),
        (272, "Mean Dice difference", "left"),
        (585, "Estimate", "center"),
        (679, "In band", "center"),
    ]:
        labels(ax, pos, 254, title, 9.6, bold=True, ha=align)
    labels(ax, 8, 233, "pairs recomputed", 8.05, TEXT)
    labels(ax, 190, 233, "remaining", 8.05, TEXT, ha="center")
    labels(ax, 585, 233, "50 scans", 8.05, TEXT, ha="center")
    labels(ax, 679, 233, "leave-one-out", 8.05, TEXT, ha="center")
    mark(ax, 283, 233, INK, "D", 6.0)
    labels(ax, 295, 233, "All 50 scans", 8.2)
    ax.plot(416, 233, "o", ms=4, color="#7D98AC")
    labels(ax, 427, 233, "One scan omitted", 8.2)
    line(ax, 7, 217, 720, 217, TEXT, 0.82)
    ax.add_patch(
        Rectangle((x(-0.005), 42), x(0.005) - x(-0.005), 175, fc=BAND, ec="none", zorder=-2)
    )
    for val in [-0.01, -0.005, 0, 0.005]:
        xx = x(val)
        if abs(val) == 0.005:
            line(ax, xx, 42, xx, 217, TEAL, 0.85, ls=(0, (3, 2)))
        else:
            line(ax, xx, 42, xx, 217, EDGE if val == 0 else LIGHT, 0.65)
        labels(ax, xx, 27, f"{val:.3f}".replace("-", "−") if val else "0", 8.4, ha="center")
    line(ax, x(-0.0145), 42, x(0.0056), 42, EDGE)
    labels(ax, 388, 10, "TotalSegmentator minus Swin UNETR", 8.35, ha="center")
    # Use the same vertical offset for an omitted scan under every policy.
    jitter = np.random.default_rng(124).permutation(np.linspace(-10, 10, 50))
    for i, (row, rule) in enumerate(
        zip(rows, ["Centers only", "Margin", "Margin or adrenal", "All pairs"], strict=True)
    ):
        y = 195 - i * 43.7
        labels(ax, 8, y + 8, rule, 8.75, bold=True)
        labels(ax, 8, y - 9, f"{row['pairs']} / 600", 8.4, TEXT)
        labels(ax, 190, y, str(row["reversals"]), 9.4, ha="center")
        vals = np.array(row["omit"])
        check(len(vals) == 50 and sum(abs(vals) <= DELTA) == row["in_band"], "Omission count")
        check(min(vals) >= -0.0145 and max(vals) <= 0.0056, "Range of omitted means")
        ax.scatter(x(vals), y + jitter, s=10, c="#607F96", alpha=0.6, lw=0, zorder=2)
        mark(ax, x(row["mean"]), y, INK, "D", 7.5)
        labels(ax, 585, y, f"{row['mean']:.5f}".replace("-", "−"), 8.3, ha="center", bold=True)
        labels(ax, 679, y, f"{row['in_band']} / 50", 9.1, ha="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="Check packaged values against External_validation.zip"
    )
    parser.add_argument("--out", type=Path, default=HERE.parent / "figures")
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    data = json.loads((HERE / "study.json").read_text(encoding="utf-8"))
    if args.archive:
        check(data == read_archive(args.archive), "Mismatch with validation package")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": INK,
            "font.size": 9,
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in [
        ("overview", overview()),
        ("cohorts", contrasts(data["contrasts"])),
        ("recompute", replay(data["flare"])),
    ]:
        fig.savefig(args.out / (name + ".pdf"), metadata={"CreationDate": None})
        if args.png:
            args.png.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.png / (name + ".png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
