"""Evaluate frozen native hard masks at reference spacing and by physical overlap."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

from audit import PRIVATE, RESULTS, digest, json_text, require
from run import checked_cases

from evaluate import DEADBAND, TOL, crop, enclosing_grid
from geometry import center_dice, exact_dice, intersect_cells, sample
from ultracortex import align_lattice, reference_frame

# Codes in the order FLARE22 reference, TotalSegmentator Dataset297, BTCV.
STRUCTURES = {
    "spleen": (3, 1, 1),
    "right kidney": (2, 2, 2),
    "left kidney": (13, 3, 3),
    "gallbladder": (9, 4, 4),
    "esophagus": (10, 15, 5),
    "liver": (1, 5, 6),
    "stomach": (11, 6, 7),
    "aorta": (5, 52, 8),
    "inferior vena cava": (6, 63, 9),
    "pancreas": (4, 7, 11),
    "right adrenal gland": (7, 8, 12),
    "left adrenal gland": (8, 9, 13),
}
EDGE_TOL = 1e-10
BAND = DEADBAND + TOL


def index_sample(grid, origin, step, shape):
    """Check the edge-search sampler using cell indices from division."""
    indices = []
    for j, n in enumerate(shape):
        r = origin[j] - grid.origin[j] + (np.arange(n) + 0.5) * step[j]
        ix = np.floor((r + EDGE_TOL) / grid.spacing[j]).astype(int)
        valid = (ix >= 0) & (ix < grid.shape[j])
        indices.append((np.flatnonzero(valid), ix[valid]))
    dst, src = zip(*indices, strict=True)
    result = np.zeros(shape, dtype=bool)
    result[np.ix_(*dst)] = grid.mask[np.ix_(*src)]
    return result


def mass(grid):
    return float(np.count_nonzero(grid.mask) * np.prod(grid.spacing))


def metrics(grids, full_shape):
    ref, a, b = grids
    t0 = perf_counter()
    physical = [exact_dice(ref, other) for other in (a, b)]
    t1 = perf_counter()
    step = np.asarray(ref.spacing)
    origin, shape = enclosing_grid(grids, step, 0.0)
    sampled = [sample(g, origin, step, shape, edge_tolerance_mm=EDGE_TOL) for g in grids]
    native = [center_dice(sampled[0], z) for z in sampled[1:]]
    t2 = perf_counter()

    # Only the sensitivity analysis clips evaluation to reference bounds.
    offset = np.rint(origin / step).astype(int)
    fov = tuple(slice(max(0, -k), max(0, n - k)) for k, n in zip(offset, full_shape, strict=True))
    require(np.count_nonzero(sampled[0][fov]) == np.count_nonzero(ref.mask), "Lost reference voxels")
    clipped = [center_dice(sampled[0][fov], z[fov]) for z in sampled[1:]]
    for g, mask in zip(grids, sampled, strict=True):
        require(np.array_equal(mask, index_sample(g, origin, step, shape)), "Center verification failed")
    verified = [2 * intersect_cells(ref, g).mass / (mass(ref) + mass(g)) for g in (a, b)]
    difference = float(np.max(np.abs(np.subtract(physical, verified))))
    require(difference < 1e-9, "Cell refinement disagrees with physical Dice")
    p, c = (float(x - y) for x, y in (physical, native))
    return dict(reference_mass=mass(ref), exact_a=physical[0], exact_b=physical[1],
                native_a=native[0], native_b=native[1], fov_a=clipped[0], fov_b=clipped[1],
                exact_margin=p, native_margin=c, center_minus_physical=c - p,
                exact_eligible=abs(p) > BAND, native_reversal=abs(p) > BAND and abs(c) > BAND and p * c < 0,
                native_neutral=abs(p) > BAND and abs(c) <= BAND,
                verify_physical_error=difference, verify_centers=True,
                physical_s=t1 - t0, center_s=t2 - t1)


def volumes(row, lock):
    case = row["case"]
    ref_path = PRIVATE / row["label_path"]
    require(row["label_sha256"] == digest(ref_path), f"Reference changed for {case}")
    ref = nib.load(ref_path)
    basis, edge = reference_frame(ref)
    info, grids = {}, []
    for role, limit in (("reference", 13), ("totalseg", 117), ("swin", 13)):
        if role == "reference":
            path = ref_path
            image = ref
        else:
            path = PRIVATE / role / f"{case}.nii.gz"
            record = json.loads((PRIVATE / role / f"{case}.json").read_text())
            expected = dict(case=case, input_sha256=row["sha256"], mask_sha256=digest(path), lock_sha256=lock)
            require(record == expected, f"Bad receipt in {case} {role}")
            image = nib.load(path)
        x, origin, step, residual = align_lattice(image, basis, edge)
        require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= limit and np.array_equal(x, np.rint(x)),
                f"Unexpected labels in {case} {role}")
        if role == "reference":
            require(np.max(np.abs(origin)) <= 1e-10, "Reference origin not aligned")
            origin = np.zeros(3)
        info[role] = dict(sha256=digest(path), native_shape=image.shape, affine=image.affine.tolist(),
                          aligned_shape=x.shape, aligned_origin=origin.tolist(), aligned_spacing=step.tolist(),
                          residual_mm=residual, unit=image.header.get_xyzt_units()[0])
        grids.append((x, step, origin))
    require(np.max(np.abs(grids[1][1] - grids[2][1])) > 0.005, "Predictions have same spacing")
    return info, grids


def score(item):
    row, lock = item
    case = row["case"]
    info, arrays = volumes(row, lock)
    rows = []
    for name, codes in STRUCTURES.items():
        grids = [crop(x == code, step, origin) for (x, step, origin), code in zip(arrays, codes, strict=True)]
        counts = [int(np.count_nonzero(g.mask)) for g in grids]
        result = dict(dataset="FLARE22", case=case, label=name, reference_count=counts[0],
                      totalseg_count=counts[1], swin_count=counts[2], scored=bool(counts[0]))
        if counts[0]:
            result.update(metrics(grids, arrays[0][0].shape))
        rows.append(result)
    print(case, sum(int(r["scored"]) for r in rows), "scored", flush=True)
    return case, info, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=5, type=int)
    options = parser.parse_args()
    cases, lock = checked_cases()
    geometries, scores = {}, []
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for case, info, rows in pool.map(score, [(r, lock) for r in cases]):
            geometries[case] = info
            scores.extend(rows)
    require(len(geometries) == 50 and len(scores) == 600, "Incomplete cohort")
    (RESULTS / "geometries.json").write_text(json_text(geometries))
    with (RESULTS / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=max(scores, key=len).keys())
        writer.writeheader()
        writer.writerows(scores)
    receipt = dict(run_lock_sha256=lock, score_sha256=digest(Path(__file__)),
                   csv_sha256=digest(RESULTS / "scores.csv"), geometry_sha256=digest(RESULTS / "geometries.json"))
    (RESULTS / "score_receipt.json").write_text(json_text(receipt))
    print("Scored", sum(r["scored"] for r in scores), "out of", len(scores), flush=True)


if __name__ == "__main__":
    main()
