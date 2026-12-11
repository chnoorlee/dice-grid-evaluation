"""Recompute exact and center-sampled Dice for an anisotropic Mindboggle volume."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import nibabel as nib
import numpy as np


# The lexicographically first geometry-supported MMRR-21 scan, fixed on native
# geometry alone before running the direct calculation or reading its CSV scores.
CASE = "MMRR-21-1"
MODELS = ("synthseg-v1", "fastsurfer-vinn")
LEFT_DKT = (1002, 1003, *range(1005, 1032), 1034, 1035)
LABELS = {"left cortex": (LEFT_DKT, 3),
          "right cortex": (tuple(code + 1000 for code in LEFT_DKT), 42)}
FAMILIES = {"2x": (2, 2, 2), "2x-2x-4x": (2, 2, 4)}
PHASES = (0.125, 0.375, 0.625, 0.875)
DICE_ATOL = 1e-12
CHUNK_SIZE = 65_536


@dataclass(frozen=True)
class Lattice:
    values: np.ndarray
    edge: np.ndarray
    spacing: np.ndarray


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_grids(paths: list[Path]) -> list[Lattice]:
    """Verify signed world-axis alignment and orient like the reference."""
    images = [nib.load(path) for path in paths]
    ref_orientation = nib.orientations.io_orientation(images[0].affine)
    axes = ref_orientation[:, 0].astype(int)
    signs = ref_orientation[:, 1]
    grids = []
    for image in images:
        if len(image.shape) != 3 or not np.isfinite(image.affine).all():
            raise ValueError("Expected a three-dimensional image with a finite affine.")
        native_orientation = nib.orientations.io_orientation(image.affine)
        to_reference = nib.orientations.ornt_transform(native_orientation, ref_orientation)
        affine = image.affine @ nib.orientations.inv_ornt_aff(to_reference, image.shape)
        directed = affine[axes, :3] * signs[:, None]
        spacing = np.diag(directed)
        if not np.array_equal(directed, np.diag(spacing)) or np.any(spacing <= 0):
            raise ValueError("The direct check requires exactly aligned physical axes.")
        edge = affine[axes, 3] * signs - spacing / 2
        values = nib.orientations.apply_orientation(
            np.asanyarray(image.dataobj), to_reference
        )
        grids.append(Lattice(values, edge, spacing))
    return grids


def box_dice(ref: Lattice, pred: Lattice) -> float:
    """Sum intersections of positive reference and candidate voxel boxes."""
    voxels = np.argwhere(ref.values)
    candidate_shape = np.asarray(pred.values.shape)
    denominator = len(voxels) * ref.spacing.prod()
    denominator += np.count_nonzero(pred.values) * pred.spacing.prod()
    if not denominator:
        return 1.0
    # A reference interval may span more than two candidate cells on its 1.2-mm axis.
    offsets = list(product(*(range(1 + int(np.ceil(r / p)))
                             for r, p in zip(ref.spacing, pred.spacing, strict=True))))
    intersection = 0.0
    for start in range(0, len(voxels), CHUNK_SIZE):
        low = ref.edge + voxels[start : start + CHUNK_SIZE] * ref.spacing
        base = np.floor((low - pred.edge) / pred.spacing).astype(np.intp)
        for offset in offsets:
            indices = base + offset
            in_frame = ((indices >= 0) & (indices < candidate_shape)).all(axis=1)
            indices = indices[in_frame]
            positive = pred.values[tuple(indices.T)]
            ref_low = low[in_frame][positive]
            pred_low = pred.edge + indices[positive] * pred.spacing
            overlap = np.minimum(ref_low + ref.spacing, pred_low + pred.spacing)
            overlap -= np.maximum(ref_low, pred_low)
            intersection += np.maximum(overlap, 0).prod(axis=1).sum()
    return float(2 * intersection / denominator)


def center_dice(
    grids: list[Lattice], scale: tuple[int, ...], phase: float, edge_tolerance_mm: float = 0.0
) -> list[float]:
    """Index source labels directly at centers of the requested comparison lattice."""
    origin = grids[0].edge
    step = grids[0].spacing * scale
    low = np.min([grid.edge for grid in grids], axis=0)
    high = np.max([grid.edge + grid.spacing * grid.values.shape for grid in grids], axis=0)
    first = np.floor((low - origin - edge_tolerance_mm) / step - phase).astype(int)
    stop = np.ceil((high - origin + edge_tolerance_mm) / step - phase).astype(int)
    centers = [origin[i] + (np.arange(first[i], stop[i]) + phase + 0.5) * step[i]
               for i in range(3)]
    sampled = []
    for grid in grids:
        selections, valid = [], []
        for axis, points in enumerate(centers):
            displacement = points - grid.edge[axis]
            width = grid.spacing[axis]
            fractional_index = displacement / width
            if edge_tolerance_mm:
                nearest = np.rint(fractional_index)
                on_edge = np.abs(displacement - nearest * width) <= edge_tolerance_mm
                fractional_index = np.where(on_edge, nearest, fractional_index)
            index = np.floor(fractional_index).astype(np.intp)
            size = grid.values.shape[axis]
            valid.append((index >= 0) & (index < size))
            selections.append(np.clip(index, 0, size - 1))
        sampled.append(
            grid.values[np.ix_(*selections)]
            & valid[0][:, None, None] & valid[1][None, :, None] & valid[2][None, None, :]
        )
    reference, *predictions = sampled
    result = []
    for pred in predictions:
        denominator = np.count_nonzero(reference) + np.count_nonzero(pred)
        result.append(float(2 * np.count_nonzero(reference & pred) / denominator)
                      if denominator else 1.0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "predictions", "scores", "geometry"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    paths = [args.inputs / "MMRR-21_volumes" / CASE / "labels.DKT31.manual.nii.gz",
             *(args.predictions / model / f"{CASE}.nii.gz" for model in MODELS)]
    hashes = dict(zip(("reference", *MODELS), map(sha256, paths), strict=True))
    geometries = json.loads(args.geometry.read_text(encoding="utf-8"))
    pinned = {row["role"]: row["sha256"] for row in geometries if row["case"] == CASE}
    if hashes != pinned:
        raise ValueError(f"Unexpected reference or model bytes for {CASE}.")
    ref, *predictions = load_grids(paths)
    if any(np.array_equal(ref.spacing, pred.spacing) for pred in predictions):
        raise ValueError("The direct check must use genuinely different native spacings.")
    with args.scores.open(newline="", encoding="utf-8") as stream:
        records = [row for row in csv.DictReader(stream) if row["case"] == CASE]
    rows = {(r["label"], r["family"], float(r["phase"])): r for r in records}
    if len(rows) != len(records) or set(rows) != set(product(LABELS, FAMILIES, PHASES)):
        raise ValueError(f"Incomplete or duplicate published rows for {CASE}.")
    fields = ("exact_a", "exact_b", "native_a", "native_b", "nn_a", "nn_b")
    max_error = np.zeros(len(fields))
    for label, (reference_codes, prediction_code) in LABELS.items():
        grids = [Lattice(np.isin(ref.values, reference_codes), ref.edge, ref.spacing),
                 *(Lattice(pred.values == prediction_code, pred.edge, pred.spacing)
                   for pred in predictions)]
        exact = [box_dice(grids[0], pred) for pred in grids[1:]]
        native = center_dice(grids, (1, 1, 1), 0.0)
        for family, scale in FAMILIES.items():
            for phase in PHASES:
                observed = exact + native + center_dice(grids, scale, phase)
                row = rows[(label, family, phase)]
                difference = np.abs(np.asarray(observed) - [float(row[key]) for key in fields])
                if not np.all(difference <= DICE_ATOL):
                    raise ValueError(f"{label}/{family}/{phase} disagrees with CSV: {difference}.")
                max_error = np.maximum(max_error, difference)
    print(json.dumps({
        "case": CASE,
        "selection_rule": "Lexicographically first geometry-supported MMRR-21 scan",
        "verification": "Independent box intersections and direct center indexing",
        "score_sha256": sha256(args.scores),
        "geometry_sha256": sha256(args.geometry),
        "mask_sha256": hashes,
        "spacings_mm": [grid.spacing.tolist() for grid in [ref, *predictions]],
        "n_exact_scores": 4,
        "n_reference_grid_scores": 4,
        "n_coarse_scores": 32,
        "absolute_tolerance": DICE_ATOL,
        "max_absolute_error": dict(zip(fields, max_error.tolist(), strict=True)),
        "status": "pass",
    }, indent=2))


if __name__ == "__main__":
    main()
