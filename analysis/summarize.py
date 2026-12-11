"""Summarize paired grid comparisons and produce manuscript figures/tables."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import DEADBAND, FAMILY_2D, FAMILY_3D, PHASES, TOL


OUTPUTS = Path("outputs")
MANUSCRIPT = Path("manuscript")
DATASETS = {
    "kits19": "KiTS19 stress test",
    "hippocampus": "MSD hippocampus stress test",
    "kits_predictions": "KiTS19 predictions",
    "kvasir": "Kvasir-SEG predictions",
}
STRUCTURES = {"kidney": "Kidney", "tumor": "Tumor", "anterior": "Anterior", "posterior": "Posterior", "polyp": "Polyp"}
TEX_SPACING = {"2x": r"$2\times$", "2x-2x-4x": r"$(2,2,4)$", "8 px": "8 px", "16 px": "16 px"}
PLOT_ARMS = {"kits19": "KiTS19 stress", "hippocampus": "MSD stress",
             "kits_predictions": "KiTS19 models", "kvasir": "Kvasir-SEG models"}
DESIGN = {
    "kits19": (210, ("kidney", "tumor"), FAMILY_3D),
    "hippocampus": (260, ("anterior", "posterior"), FAMILY_3D),
    "kvasir": (100, ("polyp",), FAMILY_2D),
    "kits_predictions": (206, ("kidney", "tumor"), FAMILY_3D),
    "kvasir_edge": (100, ("polyp",), FAMILY_2D),
}
SCORE_FIELDS = [
    "reference_mass", "exact_a", "exact_b", "native_a", "native_b", "nn_a", "nn_b", "occ_a", "occ_b",
    "marg_lo", "marg_hi", "joint_lo", "joint_hi", "marg_cert", "joint_cert", "marg_cert_005",
    "joint_cert_005", "joint_only_cells", "cells",
]


def read_scores(dataset, directory=OUTPUTS, design=None):
    path = directory / f"{dataset}_scores.csv"
    df = pd.read_csv(path)
    count, labels, families = DESIGN[dataset] if design is None else design
    key = ["case", "label", "family", "phase"]
    if (set(df["dataset"]) != {dataset} or df[key].isna().any().any()
            or df["case"].nunique() != count or set(df["label"]) != set(labels)
            or set(df["family"]) != set(families) or set(df["phase"]) != set(PHASES)
            or len(df) != count * len(labels) * len(families) * len(PHASES)
            or df.duplicated(key).any()):
        raise ValueError(f"Incomplete or unexpected grid comparisons in {path}")
    if not np.isfinite(df[SCORE_FIELDS].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or invalid scores in {path}")
    return df


def describe(rows):
    delta = rows["exact_a"] - rows["exact_b"]
    center_delta = rows["nn_a"] - rows["nn_b"]
    native_delta = rows["native_a"] - rows["native_b"]
    eligible = delta.abs() > DEADBAND + TOL
    center_decision = center_delta.abs() > DEADBAND + TOL
    reversal = eligible & center_decision & (delta * center_delta < 0)
    native_reversal = eligible & (native_delta.abs() > DEADBAND + TOL) & (delta * native_delta < 0)
    both_signs = (rows.assign(center_delta=center_delta).groupby(["case", "label", "family"])["center_delta"]
                  .agg(["min", "max"]))
    phase_reversal = (both_signs["min"] < -DEADBAND - TOL) & (both_signs["max"] > DEADBAND + TOL)
    widths = rows["marg_hi"] - rows["marg_lo"]
    joint_widths = rows["joint_hi"] - rows["joint_lo"]
    centers = rows[["nn_a", "nn_b"]].to_numpy()
    natives = rows[["native_a", "native_b"]].to_numpy()
    exacts = rows[["exact_a", "exact_b"]].to_numpy()
    upper_estimates = rows[["occ_a", "occ_b"]].to_numpy()
    unit_rows = rows.drop_duplicates(["case", "label"])
    return {
        "cases": int(rows["case"].nunique()),
        "pairs": len(unit_rows),
        "comparisons": len(rows),
        "median_abs_error": float(np.median(np.abs(centers - exacts))),
        "mae_nn": float(np.abs(centers - exacts).mean()),
        "mae_native": float(np.abs(natives - exacts).mean()),
        "mae_min_overlap": float(np.abs(upper_estimates - exacts).mean()),
        "p95_abs_error": float(np.quantile(np.abs(centers - exacts), 0.95)),
        "max_abs_error": float(np.max(np.abs(centers - exacts))),
        "min_exact_a": float(unit_rows["exact_a"].min()),
        "min_exact_b": float(unit_rows["exact_b"].min()),
        "mean_exact_a": float(unit_rows["exact_a"].mean()),
        "mean_exact_b": float(unit_rows["exact_b"].mean()),
        "mean_exact_gap": float((unit_rows["exact_a"] - unit_rows["exact_b"]).mean()),
        "eligible": int(eligible.sum()),
        "strict_reversals": int(reversal.sum()),
        "native_strict_reversals": int(native_reversal.sum()),
        "center_deadband": int((eligible & ~center_decision).sum()),
        "phase_both_signs": int(phase_reversal.groupby(level=["case", "label"]).any().sum()),
        "marg_width_median": float(widths.median()),
        "joint_width_median": float(joint_widths.median()),
        "strictly_tighter": int((joint_widths < widths - TOL).sum()),
        "marg_certified": int((rows["marg_cert"] != 0).sum()),
        "joint_certified": int((rows["joint_cert"] != 0).sum()),
        "marg_certified_005": int((rows["marg_cert_005"] != 0).sum()),
        "joint_certified_005": int((rows["joint_cert_005"] != 0).sum()),
        "certificate_error": int(((rows["joint_cert"] != 0) & (rows["joint_cert"] * delta <= 0)).sum()),
        "joint_coverage_residual": float(np.maximum(rows["joint_lo"] - delta, delta - rows["joint_hi"]).clip(lower=0).max()),
        "joint_positive_cell_fraction": float((rows["joint_only_cells"] / rows["cells"]).median()),
    }


def rows_for_table(summaries):
    lines = []
    for item in summaries:
        n = item["comparisons"]
        eligible = item["eligible"]
        lines.append(
            f"{DATASETS[item['dataset']]} & {STRUCTURES[item['label']]} & {TEX_SPACING[item['family']]} & {item['cases']} & "
            f"{100*item['mae_nn']:.2f} & {item['strict_reversals']}/{eligible} & "
            f"{100*item['marg_certified']/n:.1f} & {100*item['joint_certified']/n:.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    (MANUSCRIPT / "table_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def phase_example(target):
    fig, ax = plt.subplots(figsize=(6.8, 2.45), layout="constrained")
    colors = ("#34495e", "#136f79", "#bf602d")
    for i, (label, low, high) in enumerate((("Reference", 0, 1), ("A", -0.5, 1), ("B", -0.25, 1.5))):
        y = 3.7 - i * 0.62
        ax.plot([low, high], [y, y], color=colors[i], linewidth=7, solid_capstyle="butt")
        ax.text(-0.68, y, label, ha="right", va="center", fontsize=10)
    for y, phase in ((1.56, 0.125), (0.80, 0.625)):
        coords = np.arange(-2, 3) + phase
        coords = coords[(coords > -0.7) & (coords < 1.85)]
        ax.hlines(y, -0.63, 1.82, linewidth=0.6, color="#9aa6b2")
        ax.scatter(coords, np.full(len(coords), y), color="#252b30", s=24, zorder=5)
        ax.text(-0.68, y, f"Centers at $n+{phase:g}$", ha="right", va="center", fontsize=9)
    ax.set(xlim=(-1.83, 1.86), ylim=(0.53, 4.05), yticks=[], xticks=(-0.5, 0, 0.5, 1, 1.5), xlabel="Position along the evaluation axis")
    ax.spines[["top", "left", "right"]].set_visible(False)
    fig.savefig(target)
    plt.close(fig)


def intervals_plot(summaries, target):
    items = list(reversed(summaries))
    fig, (width, cert) = plt.subplots(1, 2, figsize=(8.5, 0.27 * len(items) + 1.8), sharey=True, layout="constrained")
    yy = np.arange(len(items))
    names = [f"{PLOT_ARMS[r['dataset']]} / {STRUCTURES[r['label']]} / {TEX_SPACING[r['family']]}" for r in items]
    for ax in (width, cert):
        ax.grid(axis="x", color="#d7dfe3", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    colors = ("#64849c", "#00826f")
    for i, (key, cb) in enumerate((("marg", "Marginal occupancies"), ("joint", "With candidate overlap"))):
        y = yy + (i - 0.5) * 0.32
        width.barh(y, [100*r[f"{key}_width_median"] for r in items], height=0.30, color=colors[i], label=cb)
        cert.barh(y, [100*r[f"{key}_certified"]/r["comparisons"] for r in items], height=0.30, color=colors[i], label=cb)
    width.set_yticks(yy, names, fontsize=8.8)
    width.set_xlabel("Median interval width\n(Dice points)")
    cert.set_xlabel("Certified pair order (%)")
    cert.set_xlim(0, 100)
    handles, labels = width.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(target)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    summaries = []
    extra = {}
    inputs = {dataset: read_scores(dataset) for dataset in DESIGN}
    for dataset in DATASETS:
        df = inputs[dataset]
        for (label, family), rows in df.groupby(["label", "family"], sort=False):
            summaries.append(dict(dataset=dataset, label=label, family=family, **describe(rows)))
        unit = df.drop_duplicates(["case", "label"])
        extra[dataset] = {"all": describe(df), "structures": list(unit["label"].unique())}
        if dataset == "kits19":
            tumors = unit[unit["label"] == "tumor"]
            small, big = np.quantile(tumors["reference_mass"], [1 / 3, 2 / 3])
            extra[dataset]["tumor_tertiles_native_volume"] = [float(small), float(big)]
            for name, ids in (("small_tumor", tumors.loc[tumors["reference_mass"] <= small, "case"]),
                              ("large_tumor", tumors.loc[tumors["reference_mass"] > big, "case"])):
                extra[dataset][name] = describe(df[(df["label"] == "tumor") & df["case"].isin(ids)])
    removed = ["case_00015", "case_00037"]
    extra["kits_predictions"]["excluding_corrected_references"] = describe(
        inputs["kits_predictions"].loc[lambda df: ~df["case"].isin(removed)])
    for dataset in ("kits_predictions", "kvasir"):
        means = []
        for (label, family, phase), rows in inputs[dataset].groupby(["label", "family", "phase"], sort=False):
            means.append({
                "label": label, "family": family, "phase": phase,
                "exact_margin": float((rows["exact_a"] - rows["exact_b"]).mean()),
                "sampled_margin": float((rows["nn_a"] - rows["nn_b"]).mean()),
                "joint_lo": float(rows["joint_lo"].mean()), "joint_hi": float(rows["joint_hi"].mean()),
            })
        extra[dataset]["mean_case_margins"] = means
    sensitivity = {family: describe(rows) for family, rows in inputs["kvasir_edge"].groupby("family", sort=False)}
    report = {"by_grid_family": summaries, "by_cohort": extra, "kvasir_edge_sensitivity": sensitivity}
    (OUTPUTS / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(summaries).to_csv(OUTPUTS / "summary.csv", index=False)
    figures = MANUSCRIPT / "figures"
    figures.mkdir(exist_ok=True)
    rows_for_table(summaries)
    phase_example(figures / "phase_example.pdf")
    intervals_plot(summaries, figures / "intervals.pdf")


if __name__ == "__main__":
    main()
