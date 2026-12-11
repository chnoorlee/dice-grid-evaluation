"""Check prior hard-mask scores and count paired direction changes."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "revision_20261208"
MODELS = ("plain", "residual", "dense", "gated", "dilated", "se")
METHODS = ("nearest", "probability", "logit")
KEYS = ["case", "label", "family", "phase"]
TOL = 0.005 + 1e-9


def direction(gap):
    return (gap > TOL).astype(int) - (gap < -TOL).astype(int)


def check_archived_scores(scores):
    current = scores.set_index(KEYS).sort_index()
    previous = pd.read_csv(PREVIOUS / "results" / "MRI_centers.csv.gz", dtype={"phase": str})
    archived = previous.set_index(KEYS).sort_index()
    if len(current) != 25600 or not current.index.is_unique or not current.index.equals(archived.index):
        raise ValueError("The current and archived grids or cases differ")
    worst = 0.0
    for new, old in (("nearest", "nn"), ("native", "exact")):
        for model in MODELS:
            error = np.max(np.abs(current[f"{new}_{model}"] - archived[f"{old}_{model}"]))
            if not error < 1e-14:
                raise ValueError(f"Archived {model}/{new} fails reproduction, max error {error}")
            worst = max(worst, float(error))
    return {"prior_scores_checked": 25600 * len(MODELS) * 2, "maximum_absolute_error": worst}


def summarize_level(scores, level):
    metrics, overlaps = [], []
    unit_columns = ["case", "label"] if level == "volume_label" else []
    for family, grid in scores.groupby("family"):
        phase_records = []
        for left, right in itertools.combinations(MODELS, 2):
            record = grid[[*unit_columns, "phase"]].copy()
            record["pair"] = left + "/" + right
            for method in ("native", *METHODS):
                record[method] = direction(grid[f"{method}_{left}"] - grid[f"{method}_{right}"])
            phase_records.append(record)
        panel = pd.concat(phase_records, ignore_index=True)
        distinct_keys = [*unit_columns, "pair"]
        eligible = panel.native != 0
        reversed_by = {}
        for method in METHODS:
            sampled = panel[method]
            reverse = panel.native * sampled < 0
            reversed_by[method] = reverse
            metrics.append(dict(family=family, level=level, method=method, rows=len(panel),
                                native_eligible=int(eligible.sum()), native_neutral=int((~eligible).sum()),
                                both_eligible=int((eligible & (sampled != 0)).sum()),
                                eligible_to_neutral=int((eligible & (sampled == 0)).sum()),
                                native_eligible_units=len(panel.loc[eligible, distinct_keys].drop_duplicates()),
                                reversed_rows=int(reverse.sum()),
                                units_with_reversal=len(panel.loc[reverse, distinct_keys].drop_duplicates())))
        for first, second in itertools.combinations(METHODS, 2):
            one, two = reversed_by[first], reversed_by[second]
            overlaps.append(dict(family=family, level=level, first=first, second=second,
                                 both=int((one & two).sum()), first_only=int((one & ~two).sum()),
                                 second_only=int((~one & two).sum()),
                                 neither_native_eligible=int((eligible & ~one & ~two).sum())))
    return metrics, overlaps


def run(folder):
    scores = pd.read_csv(folder / "scores.csv.gz", dtype={"phase": str})
    audit = check_archived_scores(scores)
    values = [f"{method}_{model}" for method in ("native", *METHODS) for model in MODELS]
    matrix = scores[values].to_numpy()
    if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1:
        raise ValueError("Invalid Dice score")
    means = scores.groupby(["family", "phase"])[values].mean().reset_index()
    means.to_csv(folder / "cohort_means.csv", index=False)
    unit, unit_overlap = summarize_level(scores, "volume_label")
    cohort, cohort_overlap = summarize_level(means, "cohort")
    summary = pd.DataFrame(unit + cohort)
    summary.to_csv(folder / "summary.csv", index=False)
    pd.DataFrame(unit_overlap + cohort_overlap).to_csv(folder / "paired_overlap.csv", index=False)
    (folder / "prior_score_checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
