"""Summarize the MSD Task01 external assessment and its per-grid results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import DEADBAND, FAMILY_3D, TOL, certify
from summarize import TEX_SPACING, describe, read_scores
from brats import COHORT_SIZE, LABELS, MANIFEST, MODELS

DISPLAY = {"whole tumor": "Whole tumour", "enhancing tumor": "Enhancing tumour"}


def paired_baseline(rows):
    unit = rows.drop_duplicates(["case", "label"])
    exact = unit["exact_a"] - unit["exact_b"]
    native = unit["native_a"] - unit["native_b"]
    eligible = exact.abs() > DEADBAND + TOL
    decided = native.abs() > DEADBAND + TOL
    return dict(contrasts=len(unit), eligible=int(eligible.sum()),
                reversals=int((eligible & decided & (exact * native < 0)).sum()),
                deadband=int((eligible & ~decided).sum()),
                mean_exact_a=float(unit["exact_a"].mean()), mean_exact_b=float(unit["exact_b"].mean()),
                mean_native_a=float(unit["native_a"].mean()), mean_native_b=float(unit["native_b"].mean()),
                mae_native=float(np.abs(unit[["native_a", "native_b"]].to_numpy()
                                        - unit[["exact_a", "exact_b"]].to_numpy()).mean()))


def empty_reference_sensitivity(rows):
    """Recompute each label after dropping cases with an empty reference."""
    groups = []
    for label in LABELS:
        label_rows = rows[rows["label"] == label]
        empty = sorted(label_rows.loc[label_rows["reference_mass"] == 0, "case"].unique())
        retained = label_rows[~label_rows["case"].isin(empty)]
        for family in FAMILY_3D:
            subset = retained[retained["family"] == family]
            if subset.empty:
                continue
            stats = describe(subset)
            groups.append(dict(label=label, family=family, empty_reference_cases=empty,
                               **{key: stats[key] for key in (
                                   "cases", "comparisons", "mae_nn", "p95_abs_error", "max_abs_error",
                                   "strict_reversals", "eligible", "marg_certified", "joint_certified")}))
    return groups


def summarize(outputs, table_path):
    rows = read_scores("brats", outputs, (COHORT_SIZE, tuple(LABELS), FAMILY_3D))
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        cases = {row["subject"] for row in csv.DictReader(stream) if row["role"] == "label"}
    geometry = json.loads((outputs / "brats_geometry.json").read_text(encoding="utf-8"))
    expected = {(case, role) for case in cases for role in ("reference", *MODELS)}
    if (set(rows["case"]) != cases or len(geometry) != len(expected)
            or {(item["case"], item["role"]) for item in geometry} != expected):
        raise ValueError("The score or geometry identifiers differ from the pinned cohort.")
    repeated = rows.groupby(["case", "label"])[["exact_a", "exact_b", "native_a", "native_b"]].nunique()
    if (repeated != 1).any().any():
        raise ValueError("Fixed comparisons changed geometric or reference-lattice Dice across phases.")
    gap = rows["exact_a"] - rows["exact_b"]
    ordered = np.column_stack([rows["marg_lo"], rows["joint_lo"], gap,
                               rows["joint_hi"], rows["marg_hi"]])
    if (np.diff(ordered, axis=1) < -TOL).any():
        raise ValueError("An interval fails nesting or leaves the geometric margin outside.")
    for kind in ("marg", "joint"):
        limits = rows[[f"{kind}_lo", f"{kind}_hi"]].to_numpy()
        for suffix, deadband in (("", 0.0), ("_005", DEADBAND)):
            if not np.array_equal(rows[f"{kind}_cert{suffix}"],
                                  [certify(interval, deadband) for interval in limits]):
                raise ValueError(f"An inconsistent {kind} sign certificate was recorded.")
    groups, per_grid, lines = [], [], []
    for (label, family), subset in rows.groupby(["label", "family"], sort=False):
        stats = describe(subset)
        if stats["certificate_error"] or stats["joint_coverage_residual"] > TOL:
            raise ValueError("Invalid sign certificate or interval in external results.")
        groups.append(dict(label=label, family=family, **stats))
        n = stats["comparisons"]
        lines.append(f"{DISPLAY.get(label, label.capitalize())} & {TEX_SPACING[family]} & "
                     f"{100*stats['mae_nn']:.2f} & {stats['strict_reversals']}/{stats['eligible']} & "
                     f"{100*stats['marg_width_median']:.2f} & {100*stats['joint_width_median']:.2f} & "
                     f"{stats['marg_certified']}/{n} & {stats['joint_certified']}/{n} \\\\")
    for (label, family, phase), subset in rows.groupby(["label", "family", "phase"], sort=False):
        per_grid.append(dict(label=label, family=family, phase=phase,
                             exact_mean=float((subset["exact_a"] - subset["exact_b"]).mean()),
                             center_mean=float((subset["nn_a"] - subset["nn_b"]).mean()),
                             marginal_mean_interval=[float(subset[k].mean()) for k in ("marg_lo", "marg_hi")],
                             joint_mean_interval=[float(subset[k].mean()) for k in ("joint_lo", "joint_hi")]))
    by_label = {label: paired_baseline(rows[rows["label"] == label]) for label in LABELS}
    report = dict(released=COHORT_SIZE, cohort=COHORT_SIZE, native=paired_baseline(rows),
                  native_by_label=by_label, by_label_and_family=groups,
                  empty_reference_sensitivity=empty_reference_sensitivity(rows),
                  means_by_grid=per_grid)
    (outputs / "brats_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    table_path.write_text("\n".join([*lines, r"\bottomrule"]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", default=Path("outputs"), type=Path)
    parser.add_argument("--table", default=Path("manuscript/table_brats.tex"), type=Path)
    args = parser.parse_args()
    summarize(args.outputs, args.table)


if __name__ == "__main__":
    main()
