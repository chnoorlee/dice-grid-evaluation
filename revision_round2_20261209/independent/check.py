"""Independent midpoint integration and numerator/denominator audit of three oblique cases."""

import csv
import hashlib
import itertools
import json
import tarfile
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads
from scipy.ndimage import affine_transform


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CASES = ("Afterthought-1", "Twins-2-1", "Twins-2-2")
MODELS = ("synthseg-v1", "fastsurfer-vinn")
DKT_LEFT = (1002, 1003, *range(1005, 1032), 1034, 1035)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def checked_extract(archive, wanted, target):
    """Keep only the requested members after comparison with existing SHA-256 receipts."""
    seen = set()
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            short_name, digest = wanted[name]
            contents = stream.extractfile(member).read()
            if hashlib.sha256(contents).hexdigest() != digest or name in seen:
                raise ValueError(f"Archive digest or uniqueness check failed: {name}")
            (target / short_name).write_bytes(contents)
            seen.add(name)
    if set(wanted) != seen:
        raise ValueError(f"Missing archive members: {set(wanted) - seen}")


def fetch_inputs(target):
    raw = {}
    for row in read_csv(ROOT / "data/mindboggle_inputs.csv"):
        if row["subject"] in CASES:
            local = row["subject"] + "-" + row["role"] + ".nii.gz"
            raw[row["relative_path"]] = (local, row["sha256"])
    checked_extract(ROOT / "work_v2/mindboggle_raw/Extra-18_volumes.tar.gz", raw, target)
    results = ROOT / "outputs/mindboggle_run"
    checks = {name.removeprefix("./"): digest for digest, name in (
        line.split() for line in (results / "predictions.sha256").read_text().splitlines()
    )}
    preds = {}
    for case, model in itertools.product(CASES, MODELS):
        name = f"{model}/{case}.nii.gz"
        preds[name] = (f"{case}-{model}.nii.gz", checks[name])
    checked_extract(results / "mindboggle_native_predictions.tar.gz", preds, target)
    return {name: digest for name, (_, digest) in (raw | preds).items()}


@njit(parallel=True)
def foreground_midpoints(centers, pred, offsets):
    """Count candidate-positive subcell centers in each manual-positive cell."""
    hits = np.empty(len(centers), dtype=np.int32)
    for n in prange(len(centers)):
        x, y, z = centers[n]
        count = 0
        for q in range(len(offsets)):
            i = int(np.floor(x + offsets[q, 0] + 0.5))
            j = int(np.floor(y + offsets[q, 1] + 0.5))
            k = int(np.floor(z + offsets[q, 2] + 0.5))
            if 0 <= i < pred.shape[0] and 0 <= j < pred.shape[1] and 0 <= k < pred.shape[2]:
                count += pred[i, j, k]
        hits[n] = count
    return hits


def nn_volume(mask, dest_shape, dest_to_source):
    # grid-constant permits the half-cell border of finite foreground masks.
    return affine_transform(mask, dest_to_source[:3, :3], dest_to_source[:3, 3],
                            output_shape=dest_shape, order=0, prefilter=False, mode="grid-constant")


def dice(a, b):
    return 2 * np.count_nonzero(a & b) / (np.count_nonzero(a) + np.count_nonzero(b))


def grid_receipt(im):
    q, qc = im.get_qform(coded=True)
    s, sc = im.get_sform(coded=True)
    corners = np.array(list(itertools.product(*[(0, d-1) for d in im.shape[:3]])))
    delta = None
    if int(qc) and int(sc):
        delta = float(np.linalg.norm(
            nib.affines.apply_affine(q, corners) - nib.affines.apply_affine(s, corners), axis=1
        ).max())
    return dict(shape=list(im.shape), units=im.header.get_xyzt_units()[0],
                qform_code=int(qc), sform_code=int(sc), qform_sform_max_corner_distance=delta,
                active_affine=im.affine.tolist())


def compare(case, side, model, ref, pred, ref_aff, pred_aff):
    transform = np.linalg.solve(pred_aff, ref_aff)
    sampled = nn_volume(pred, ref.shape, transform)
    reverse_sampled = nn_volume(ref, pred.shape, np.linalg.inv(transform))
    on_reference = dice(ref, sampled)
    on_prediction = dice(pred, reverse_sampled)
    ref_vol = abs(np.linalg.det(ref_aff[:3, :3]))
    ratio = abs(np.linalg.det(pred_aff[:3, :3])) / ref_vol
    denom = np.count_nonzero(ref) + ratio * np.count_nonzero(pred)
    pts = np.ascontiguousarray(nib.affines.apply_affine(transform, np.argwhere(ref)))
    central_hit = foreground_midpoints(pts, pred, np.zeros((1, 3))).astype(bool)
    if central_hit.sum() != np.count_nonzero(sampled & ref):
        raise RuntimeError("Reference-grid center count differs between SciPy and direct lookup")
    center_native = 2 * central_hit.sum() / denom
    row = dict(case=case, hemisphere=side, model=model, reference_cells=len(pts),
               prediction_cells=int(pred.sum()), reference_center_predicted_cells=int(sampled.sum()),
               reference_cell_volume=ref_vol, prediction_cell_volume=ratio * ref_vol,
               center_tp_cells=int(central_hit.sum()), center_dice=on_reference,
               prediction_lattice_center_dice=on_prediction, center_tp_native_denominator=center_native,
               dice_difference_from_denominator=on_reference - center_native)
    for scale in (4, 8, 16):
        x = (np.arange(scale) + 0.5) / scale - 0.5
        offsets = np.array(list(itertools.product(x, repeat=3))) @ transform[:3, :3].T
        hits = foreground_midpoints(pts, pred, np.ascontiguousarray(offsets))
        frac = hits.astype(float) / len(offsets)
        row[f"midpoint_{scale}_dice"] = 2 * frac.sum() / denom
    row["center_hit_lost_fractional_cells"] = np.sum(1 - frac[central_hit])
    row["center_miss_recovered_fractional_cells"] = np.sum(frac[~central_hit])
    row["dice_difference_from_intersection"] = center_native - row["midpoint_16_dice"]
    row["manual_foreground_cells_crossing_prediction_boundary_at_16"] = int(
        np.count_nonzero((frac > 0) & (frac < 1))
    )
    return row


def main():
    set_num_threads(min(8, get_num_threads()))
    rows, grids = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        hashes = fetch_inputs(folder)
        for case in CASES:
            images = {role: nib.load(folder / f"{case}-{role}.nii.gz")
                      for role in ("label", "image", *MODELS)}
            ref_im = images["label"]
            ref_labels = np.asarray(ref_im.dataobj)
            grids[case] = {k: grid_receipt(im) for k, im in images.items()}
            for model in MODELS:
                pred_im = images[model]
                pred_labels = np.asarray(pred_im.dataobj)
                for side, code, offset in (("left", 3, 0), ("right", 42, 1000)):
                    ref = np.ascontiguousarray(np.isin(ref_labels, np.array(DKT_LEFT) + offset))
                    pred = np.ascontiguousarray(pred_labels == code)
                    row = compare(case, side, model, ref, pred, ref_im.affine, pred_im.affine)
                    rows.append(row)
                    print(case, side, model, row["center_dice"], row["midpoint_16_dice"], flush=True)
    with (OUT / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "headers.json").write_text(json.dumps(grids, indent=2) + "\n")
    (OUT / "verified_inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
