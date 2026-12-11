"""Replay the UltraCortex score audit without importing the study's evaluator.

A direct sum of physical box intersections verifies geometric Dice for the
axis-aligned sub-20 masks. The full CSV audit checks the fixed study design,
paired intervals, certificate fields, and reversal denominators. This is an
independent implementation check using the same inputs and outputs.
"""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
from math import isfinite
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = "sub-20_ses-1"
CASES = tuple(f"sub-{i}_ses-1" for i in (3, 9, 20, 29, 37, 44, 45, 46, 57, 69, 70, 73))
LABELS = {"left cortex": 3, "right cortex": 42}
MODELS = ("synthseg-v1", "synthseg-v2-robust")
FAMILIES = {"2x": (2, 2, 2), "2x-2x-4x": (2, 2, 4)}
PHASES = (0.125, 0.375, 0.625, 0.875)
DEADBAND = 0.005
TOL = 1e-9
DICE_ATOL = 1e-12
CHUNK_SIZE = 65_536


@dataclass(frozen=True)
class Lattice:
    values: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray


def load_ras(path: Path) -> Lattice:
    image = nib.as_closest_canonical(nib.load(path))
    directions = image.affine[:3, :3]
    spacing = np.diag(directions)
    if (
        len(image.shape) != 3
        or not np.isfinite(image.affine).all()
        or np.any(spacing <= 0)
        or not np.allclose(directions, np.diag(spacing), rtol=0, atol=1e-10)
    ):
        raise ValueError(
            f"The sub-20 oracle requires positive, world-aligned axes: {path}"
        )
    origin = image.affine[:3, 3] - spacing / 2
    return Lattice(np.asanyarray(image.dataobj), origin, spacing)


def direct_dice(reference: Lattice, candidate: Lattice, label: int) -> float:
    if np.any(reference.spacing > candidate.spacing):
        raise ValueError(
            "The oracle requires reference cells no larger than candidate cells."
        )
    ref_foreground = np.argwhere(reference.values == label)
    pred_foreground = candidate.values == label
    pred_shape = np.asarray(pred_foreground.shape)
    mass = ref_foreground.shape[0] * reference.spacing.prod()
    mass += np.count_nonzero(pred_foreground) * candidate.spacing.prod()
    if mass == 0:
        return 1.0

    intersection = 0.0
    # A reference voxel intersects up to two candidate intervals on each axis.
    # Explicitly enumerate the resulting eight candidate boxes per reference voxel.
    for start in range(0, len(ref_foreground), CHUNK_SIZE):
        ref_low = (
            reference.origin
            + ref_foreground[start : start + CHUNK_SIZE] * reference.spacing
        )
        base = np.floor((ref_low - candidate.origin) / candidate.spacing).astype(
            np.intp
        )
        for offset in product((0, 1), repeat=3):
            neighbors = base + offset
            inside = ((neighbors >= 0) & (neighbors < pred_shape)).all(axis=1)
            indices = neighbors[inside]
            foreground = pred_foreground[tuple(indices.T)]
            pred_low = candidate.origin + indices[foreground] * candidate.spacing
            ref_low_selected = ref_low[inside][foreground]
            left = np.maximum(ref_low_selected, pred_low)
            right = np.minimum(
                ref_low_selected + reference.spacing, pred_low + candidate.spacing
            )
            intersection += np.maximum(right - left, 0).prod(axis=1).sum()
    return float(2 * intersection / mass)


def sample_centres(lattice: Lattice, centres: list[np.ndarray]) -> np.ndarray:
    indices, valid = [], []
    for axis, points in enumerate(centres):
        node = np.floor((points - lattice.origin[axis]) / lattice.spacing[axis]).astype(
            np.intp
        )
        size = lattice.values.shape[axis]
        valid.append((node >= 0) & (node < size))
        indices.append(np.clip(node, 0, size - 1))
    return lattice.values[np.ix_(*indices)] * (
        valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]
    )


def centre_scores(
    grids: list[Lattice], multipliers: tuple[int, ...], phase: float
) -> dict[str, list[float]]:
    ref_origin = grids[0].origin
    spacing = grids[0].spacing * multipliers
    low = np.min([grid.origin for grid in grids], axis=0)
    high = np.max(
        [grid.origin + grid.spacing * np.asarray(grid.values.shape) for grid in grids],
        axis=0,
    )
    first = np.floor((low - ref_origin) / spacing - phase).astype(int)
    stop = np.ceil((high - ref_origin) / spacing - phase).astype(int)
    centres = [
        ref_origin[i] + (np.arange(first[i], stop[i]) + phase + 0.5) * spacing[i]
        for i in range(3)
    ]
    reference, *predictions = [sample_centres(grid, centres) for grid in grids]
    scores = {}
    for label, value in LABELS.items():
        ref_mask = reference == value
        ref_count = np.count_nonzero(ref_mask)
        scores[label] = []
        for predicted in predictions:
            pred_mask = predicted == value
            count = ref_count + np.count_nonzero(pred_mask)
            scores[label].append(
                2.0 * np.count_nonzero(ref_mask & pred_mask) / count if count else 1.0
            )
    return scores


def audit_sub20(
    rows: dict[tuple[str, str, str, float], dict[str, str]],
    inputs: Path,
    predictions: Path,
) -> None:
    paths = [
        inputs / "derivatives" / "manual_segmentation" / f"{CASE}_seg.nii",
        *(predictions / model / f"{CASE}.nii.gz" for model in MODELS),
    ]
    grids = [load_ras(path) for path in paths]
    direct = {
        label: [direct_dice(grids[0], prediction, value) for prediction in grids[1:]]
        for label, value in LABELS.items()
    }
    native = centre_scores(grids, (1, 1, 1), 0.0)
    fields = ("exact_a", "exact_b", "native_a", "native_b", "nn_a", "nn_b")
    max_diff = np.zeros(len(fields))
    for family, multipliers in FAMILIES.items():
        for phase in PHASES:
            coarse = centre_scores(grids, multipliers, phase)
            for label in LABELS:
                expected = np.array(direct[label] + native[label] + coarse[label])
                key = (CASE, label, family, phase)
                recorded = np.array([float(rows[key][field]) for field in fields])
                differences = np.abs(expected - recorded)
                if not np.all(differences <= DICE_ATOL):
                    raise ValueError(
                        f"Independent Dice calculation disagrees for {key}: {differences}"
                    )
                max_diff = np.maximum(max_diff, differences)
    print(
        f"{CASE} max absolute Dice errors: exact={max(max_diff[:2]):.3g}, "
        f"native={max(max_diff[2:4]):.3g}, coarse={max(max_diff[4:]):.3g}."
    )


def certificate(low: float, high: float, threshold: float) -> int:
    if low > threshold + TOL:
        return 1
    if high < -threshold - TOL:
        return -1
    return 0


def report_reversals(name: str, paired_margins: list[tuple[float, float]]) -> None:
    eligible = [
        (exact, sampled)
        for exact, sampled in paired_margins
        if abs(exact) > DEADBAND + TOL
    ]
    inside = sum(abs(sampled) <= DEADBAND + TOL for _, sampled in eligible)
    reversed_count = sum(
        abs(sampled) > DEADBAND + TOL and exact * sampled < 0
        for exact, sampled in eligible
    )
    print(
        f"{name}: {len(eligible)}/{len(paired_margins)} eligible, "
        f"{reversed_count} strict reversals, {inside} eligible sampled margins in the deadband."
    )


def audit_scores(path: Path) -> dict[tuple[str, str, str, float], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    rows = {(r["case"], r["label"], r["family"], float(r["phase"])): r for r in records}
    if len(rows) != len(records) or set(rows) != set(
        product(CASES, LABELS, FAMILIES, PHASES)
    ):
        raise ValueError(
            "Expected exactly one external score row per subject, label, spacing and phase."
        )

    native, coarse = {}, []
    joint_tighter = marginal_certified = joint_certified = 0
    for key, row in rows.items():
        fields = ("exact_a", "exact_b", "native_a", "native_b", "nn_a", "nn_b")
        dice = [float(row[field]) for field in fields]
        if row["dataset"] != "ultracortex" or not all(0 <= v <= 1 for v in dice):
            raise ValueError(f"Invalid Dice or dataset for {key}.")
        ea, eb, na, nb, ca, cb = dice
        fixed = (ea, eb, na, nb)
        if native.setdefault(key[:2], fixed) != fixed:
            raise ValueError(
                f"Exact or native Dice changed across comparison grids for {key}."
            )
        delta = ea - eb
        coarse.append((delta, ca - cb))
        ml, jl, jh, mh = [
            float(row[k]) for k in ("marg_lo", "joint_lo", "joint_hi", "marg_hi")
        ]
        if (
            not all(isfinite(v) and abs(v) <= 1 + TOL for v in (ml, jl, jh, mh))
            or not (ml - TOL <= jl <= delta + TOL and delta - TOL <= jh <= mh + TOL)
            or jl > jh + TOL
            or ml > mh + TOL
        ):
            raise ValueError(
                f"Invalid interval or exact margin outside bounds for {key}."
            )
        joint_tighter += (mh - ml) - (jh - jl) > TOL
        marginal_certified += certificate(ml, mh, 0.0) != 0
        joint_certified += certificate(jl, jh, 0.0) != 0
        for prefix, low, high in (("marg", ml, mh), ("joint", jl, jh)):
            for suffix, threshold in (("", 0.0), ("_005", DEADBAND)):
                if int(row[f"{prefix}_cert{suffix}"]) != certificate(
                    low, high, threshold
                ):
                    raise ValueError(
                        f"Incorrect {prefix}{suffix} certificate for {key}."
                    )

    report_reversals(
        "Native", [(ea - eb, na - nb) for ea, eb, na, nb in native.values()]
    )
    report_reversals("Coarse", coarse)
    print(
        f"{len(rows)} rows passed interval and certificate checks. Joint intervals narrowed in "
        f"{joint_tighter}/{len(rows)}. Marginal and joint sign certificates: "
        f"{marginal_certified}/{len(rows)} and {joint_certified}/{len(rows)}."
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "work" / "inputs" / "ultracortex"
    )
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "work" / "predictions"
    )
    parser.add_argument(
        "--scores", type=Path, default=ROOT / "outputs" / "ultracortex_scores.csv"
    )
    args = parser.parse_args()
    audit_sub20(audit_scores(args.scores), args.inputs, args.predictions)


if __name__ == "__main__":
    main()
